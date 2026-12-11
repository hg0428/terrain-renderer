//! Bindless texture and sampler tables: group 0 of every pipeline (decision 0003).
//!
//! - Slot 0 of each table is a fixed placeholder (magenta 1×1 texture, linear sampler), so a
//!   zero handle is visible rather than undefined.
//! - Freed slots are refilled with the placeholder at once and become reusable only after every
//!   submission made before the free has completed on the GPU.
//! - Only the prefix up to the highest slot ever used is bound (partially bound arrays). A small
//!   read-only storage buffer carries the bound lengths (wgpu forbids uniform buffers next to
//!   binding arrays), and the prelude clamps every index to them, so an out-of-range or stale
//!   index reads the placeholder instead of unbound memory.
//! - The bind group is rebuilt only when a table changed, at most once per encoder (tables are
//!   snapshotted when an encoder is created). Rebuild cost grows with distinct bound textures:
//!   0.1 ms at 1k, 2.4 ms at 16k, 20 ms at 65k on the M3 Max (`cargo bench -p gpu`).

use std::num::NonZeroU32;
use std::time::Instant;

use wgpu::util::DeviceExt;

use crate::error::{Error, Result};

/// Index of a texture in the 2D texture table. Pass it to shaders as a `u32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId(pub(crate) u32);

/// Index of a sampler in the sampler table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SamplerId(pub(crate) u32);

impl TextureId {
    /// The placeholder texture (magenta) every table starts with.
    pub const PLACEHOLDER: TextureId = TextureId(0);
    /// The slot index, for the prelude's `tex` arguments.
    pub fn index(self) -> u32 {
        self.0
    }
}

impl SamplerId {
    /// The placeholder sampler (linear, clamp to edge).
    pub const PLACEHOLDER: SamplerId = SamplerId(0);
    /// The slot index, for the prelude's `smp` arguments.
    pub fn index(self) -> u32 {
        self.0
    }
}

/// Declared capacities of the tables. Capacity is nearly free; bound slots are what cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableLimits {
    /// Slots in the 2D texture table, placeholder included. Default 16384.
    pub textures_2d: u32,
    /// Slots in the sampler table, placeholder included. Default 256.
    pub samplers: u32,
}

impl Default for TableLimits {
    fn default() -> Self {
        Self { textures_2d: 16_384, samplers: 256 }
    }
}

/// Table usage and rebuild cost, for frame reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TableStats {
    /// Slots held by textures (placeholder excluded).
    pub textures_live: u32,
    /// Length of the bound prefix (placeholder and freed slots included).
    pub textures_bound: u32,
    /// Slots held by samplers (placeholder excluded).
    pub samplers_live: u32,
    /// Length of the bound sampler prefix (placeholder and freed slots included).
    pub samplers_bound: u32,
    /// Times the tables' bind group has been rebuilt.
    pub rebuilds: u64,
    /// CPU time of the latest rebuild, in milliseconds.
    pub last_rebuild_ms: f64,
}

/// One table's slots. Generic so the bookkeeping is testable without a GPU.
pub(crate) struct SlotTable<T: Clone> {
    name: &'static str,
    capacity: u32,
    /// Bound prefix; `entries[0]` is the placeholder.
    entries: Vec<T>,
    live: Vec<bool>,
    placeholder: T,
    /// Reusable now.
    free: Vec<u32>,
    /// (slot, submissions made when it was freed): reusable once that many have completed.
    retiring: Vec<(u32, u64)>,
}

impl<T: Clone> SlotTable<T> {
    pub(crate) fn new(name: &'static str, capacity: u32, placeholder: T) -> Self {
        Self {
            name,
            capacity,
            entries: vec![placeholder.clone()],
            live: vec![true],
            placeholder,
            free: Vec::new(),
            retiring: Vec::new(),
        }
    }

    fn reclaim(&mut self, completed: u64) {
        let free = &mut self.free;
        self.retiring.retain(|&(slot, stamp)| {
            if completed >= stamp {
                free.push(slot);
                false
            } else {
                true
            }
        });
    }

    /// Puts `value` in a slot. Prefers the lowest reusable slot, to keep the bound prefix short.
    pub(crate) fn insert(&mut self, value: T, completed: u64) -> Result<u32> {
        self.reclaim(completed);
        let slot = if let Some(pos) = self.free.iter().enumerate().min_by_key(|(_, s)| **s).map(|(i, _)| i) {
            self.free.swap_remove(pos)
        } else if (self.entries.len() as u32) < self.capacity {
            self.entries.push(self.placeholder.clone());
            self.live.push(false);
            self.entries.len() as u32 - 1
        } else {
            return Err(Error::TableFull { table: self.name, capacity: self.capacity });
        };
        self.entries[slot as usize] = value;
        self.live[slot as usize] = true;
        Ok(slot)
    }

    /// Frees `slot`. `submitted` is the number of submissions made so far.
    ///
    /// Freeing the placeholder or a free slot is a bug inside `gpu` (the public API frees each
    /// slot once, on drop): debug builds panic, release builds log it and ignore the call.
    pub(crate) fn remove(&mut self, slot: u32, submitted: u64) {
        let i = slot as usize;
        if slot == 0 || !self.live.get(i).copied().unwrap_or(false) {
            debug_assert!(false, "slot {slot} of '{}' freed twice (or the placeholder)", self.name);
            log::error!("gpu bug: slot {slot} of '{}' freed twice (or the placeholder); ignored", self.name);
            return;
        }
        self.entries[i] = self.placeholder.clone();
        self.live[i] = false;
        self.retiring.push((slot, submitted));
    }

    pub(crate) fn bound(&self) -> &[T] {
        &self.entries
    }

    /// Slots held by callers (the placeholder is not counted).
    pub(crate) fn live_count(&self) -> u32 {
        self.live[1..].iter().filter(|l| **l).count() as u32
    }
}

pub(crate) struct Tables {
    pub(crate) textures: SlotTable<wgpu::TextureView>,
    pub(crate) samplers: SlotTable<wgpu::Sampler>,
    pub(crate) layout: wgpu::BindGroupLayout,
    current: Option<wgpu::BindGroup>,
    dirty: bool,
    stats: TableStats,
    /// Keeps the placeholder texture alive.
    _placeholder_texture: wgpu::Texture,
}

impl Tables {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, limits: TableLimits) -> Self {
        let visibility = wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu tables (group 0)"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: NonZeroU32::new(limits.textures_2d),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: NonZeroU32::new(limits.samplers),
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility,
                    // Storage, not uniform: wgpu forbids uniform buffers in a group with binding
                    // arrays (Vulkan update-after-bind).
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let placeholder_texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("gpu table placeholder (magenta)"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[255, 0, 255, 255],
        );
        let placeholder_view = placeholder_texture.create_view(&Default::default());
        let placeholder_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gpu table placeholder sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Self {
            textures: SlotTable::new("textures_2d", limits.textures_2d, placeholder_view),
            samplers: SlotTable::new("samplers", limits.samplers, placeholder_sampler),
            layout,
            current: None,
            dirty: true,
            stats: TableStats::default(),
            _placeholder_texture: placeholder_texture,
        }
    }

    pub(crate) fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// The current bind group, rebuilt first if anything changed.
    pub(crate) fn snapshot(&mut self, device: &wgpu::Device) -> wgpu::BindGroup {
        match &self.current {
            Some(group) if !self.dirty => group.clone(),
            _ => self.rebuild(device),
        }
    }

    fn rebuild(&mut self, device: &wgpu::Device) -> wgpu::BindGroup {
        {
            let start = Instant::now();
            let views: Vec<&wgpu::TextureView> = self.textures.bound().iter().collect();
            let samplers: Vec<&wgpu::Sampler> = self.samplers.bound().iter().collect();
            let lengths = [views.len() as u32, samplers.len() as u32, 0, 0];
            // A new buffer each rebuild: older encoders still bind the previous one. On a lost
            // device the mapping fails; keep the previous bind group (nothing will run anyway).
            let Some(info) = crate::resource::init_buffer(device, "gpu table lengths", wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&lengths))
            else {
                if let Some(group) = &self.current {
                    return group.clone();
                }
                return device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("gpu tables (lost device)"), layout: &self.layout, entries: &[] });
            };
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gpu tables (group 0)"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&views) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::SamplerArray(&samplers) },
                    wgpu::BindGroupEntry { binding: 2, resource: info.as_entire_binding() },
                ],
            });
            self.stats.rebuilds += 1;
            self.stats.last_rebuild_ms = start.elapsed().as_secs_f64() * 1e3;
            self.current = Some(group.clone());
            self.dirty = false;
            group
        }
    }

    pub(crate) fn stats(&self) -> TableStats {
        TableStats {
            textures_live: self.textures.live_count(),
            textures_bound: self.textures.bound().len() as u32,
            samplers_live: self.samplers.live_count(),
            samplers_bound: self.samplers.bound().len() as u32,
            ..self.stats
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_zero_is_the_placeholder_and_never_handed_out() {
        let mut t = SlotTable::new("t", 8, 'p');
        assert_eq!(t.insert('a', 0).unwrap(), 1);
        assert_eq!(t.insert('b', 0).unwrap(), 2);
        assert_eq!(t.bound(), &['p', 'a', 'b']);
    }

    #[test]
    fn freed_slots_wait_for_submissions_then_get_reused_lowest_first() {
        let mut t = SlotTable::new("t", 8, 'p');
        let a = t.insert('a', 0).unwrap();
        let b = t.insert('b', 0).unwrap();
        let _c = t.insert('c', 0).unwrap();
        // Freed after 5 submissions: in-flight work may still reference them.
        t.remove(b, 5);
        t.remove(a, 5);
        assert_eq!(t.bound()[a as usize], 'p', "freed slot shows the placeholder at once");
        // Only 4 completed: no reuse; a new slot is appended.
        assert_eq!(t.insert('d', 4).unwrap(), 4);
        // All 5 completed: the lowest freed slot comes back first.
        assert_eq!(t.insert('e', 5).unwrap(), a);
        assert_eq!(t.insert('f', 5).unwrap(), b);
        // c, d, e, f.
        assert_eq!(t.live_count(), 4);
    }

    #[test]
    fn full_table_reports_its_name_and_capacity() {
        let mut t = SlotTable::new("tiny", 3, 'p');
        t.insert('a', 0).unwrap();
        t.insert('b', 0).unwrap();
        assert_eq!(t.insert('c', 0), Err(Error::TableFull { table: "tiny", capacity: 3 }));
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "freed twice")]
    fn double_free_panics_in_debug_builds() {
        let mut t = SlotTable::new("t", 4, 'p');
        let a = t.insert('a', 0).unwrap();
        t.remove(a, 0);
        t.remove(a, 0);
    }
}
