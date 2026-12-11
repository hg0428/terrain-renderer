use std::collections::HashMap;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use lod::{Budget, TileKey};
use render_core::FeatureError;
use render_core::gpu::{
    Buffer, BufferDesc, BufferUsage, Device, Encoder, MemoryPool, StepMode, VertexAttribute,
    VertexFormat, VertexLayout,
};
use render_core::precision::{FrameView, GpuPos};

use crate::{EdgeMask, ElevationAsset, Layout, Patch, patch_indices};

pub(crate) const POOL: MemoryPool = MemoryPool("terrain_mesh");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: GpuPos,
    radial: [f32; 3],
    elevation: f32,
}

const ATTRS: [VertexAttribute; 4] = [
    VertexAttribute {
        location: 0,
        format: VertexFormat::Sint32x3,
        offset: 0,
    },
    VertexAttribute {
        location: 1,
        format: VertexFormat::Uint32x3,
        offset: 12,
    },
    VertexAttribute {
        location: 2,
        format: VertexFormat::Float32x3,
        offset: 24,
    },
    VertexAttribute {
        location: 3,
        format: VertexFormat::Float32,
        offset: 36,
    },
];
pub(crate) const VERTEX_LAYOUT: [VertexLayout<'static>; 1] = [VertexLayout {
    stride: size_of::<Vertex>() as u64,
    step: StepMode::Vertex,
    attributes: &ATTRS,
}];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DrawParams {
    pub(crate) frame: FrameView,
    pub(crate) view: u32,
    pub(crate) light: u32,
    pub(crate) cascade: u32,
    pub(crate) diagnostic_level: u32,
}

const _: () = assert!(size_of::<DrawParams>() == 96);

#[derive(Clone, Copy, Debug)]
struct Slot {
    index: u32,
    last_use: u64,
}

#[derive(Clone, Debug)]
struct IndexPattern {
    slot: u32,
    range: Range<u32>,
    last_use: u64,
}

pub(crate) struct Meshes {
    pub(crate) vertices: Buffer,
    pub(crate) indices: Buffer,
    patterns: HashMap<EdgeMask, IndexPattern>,
    free_patterns: Vec<u32>,
    indices_per_pattern: u32,
    layout: Layout,
    /// Updated in submitted(), so an abandoned encode cannot publish an unwritten slot.
    resident: HashMap<TileKey, Slot>,
    free: Vec<u32>,
    pending: Vec<(TileKey, Slot)>,
    staging: Vec<Vertex>,
    vertices_per_tile: usize,
}

impl Meshes {
    pub(crate) fn new(
        device: &Device,
        asset: &ElevationAsset,
        budget: u64,
        selection: Budget,
    ) -> Result<Self, FeatureError> {
        let layout = asset.layout();
        let vertices_per_tile = layout.patch_len();
        let tile_bytes = (vertices_per_tile * size_of::<Vertex>()) as u64;

        // Edge topology is shared through fixed-size pattern slots. The largest possible
        // working set is bounded both by the combinations representable in this dyadic grid
        // and by the number of patches the caller's draw/triangle budget can select.
        let quads = u64::from(layout.quads());
        let indices_per_pattern = quads * quads * 6;
        let pattern_bytes = indices_per_pattern * size_of::<u32>() as u64;
        let difference_count = u64::from(layout.quads().trailing_zeros()) + 1;
        let combinations = difference_count.pow(4);
        let triangles_per_tile = 2 * quads * quads;
        let tiles_by_triangles = (selection.draw.triangles / triangles_per_tile).max(1);
        let tiles_by_draws = selection.draw.draws.max(1);
        let pattern_count = combinations
            .min(tiles_by_draws)
            .min(tiles_by_triangles)
            .max(1);
        let index_bytes = pattern_count * pattern_bytes;
        let max_buffer = device.caps().limits.max_buffer_size;
        let capacity = (budget.saturating_sub(index_bytes).min(max_buffer) / tile_bytes)
            .min(i32::MAX as u64 / vertices_per_tile as u64)
            .min(asset.tile_count() as u64) as u32;
        if capacity < asset.roots().len() as u32 {
            return Err(format!("terrain_mesh budget must hold the six coarse patches and {index_bytes} bytes of transition indices").into());
        }
        let vertices = device.create_buffer(&BufferDesc {
            label: "terrain vertex slots",
            size: u64::from(capacity) * tile_bytes,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            pool: POOL,
        })?;
        let indices = device.create_buffer(&BufferDesc {
            label: "terrain transition indices",
            size: index_bytes,
            usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
            pool: POOL,
        })?;
        let mut resident = HashMap::with_capacity(capacity as usize);
        let mut staging = Vec::with_capacity(vertices_per_tile);
        for (i, &key) in asset.roots().iter().enumerate() {
            staging.clear();
            encode_patch(asset.root(key.face()), &mut staging)?;
            device.write_buffer(
                &vertices,
                i as u64 * tile_bytes,
                bytemuck::cast_slice(&staging),
            );
            resident.insert(
                key,
                Slot {
                    index: i as u32,
                    last_use: 0,
                },
            );
        }
        staging.clear();
        Ok(Self {
            vertices,
            indices,
            patterns: HashMap::new(),
            free_patterns: (0..pattern_count as u32).rev().collect(),
            indices_per_pattern: indices_per_pattern as u32,
            layout,
            resident,
            free: ((asset.roots().len() as u32)..capacity).rev().collect(),
            pending: Vec::new(),
            staging,
            vertices_per_tile,
        })
    }

    pub(crate) fn contains(&self, key: TileKey) -> bool {
        self.resident.contains_key(&key)
    }

    pub(crate) fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub(crate) fn resident_deepest(&self) -> u8 {
        self.resident
            .keys()
            .map(|key| key.level())
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn buffers_bytes(&self) -> u64 {
        self.vertices.size() + self.indices.size()
    }

    pub(crate) fn tile_bytes(&self) -> u64 {
        (self.vertices_per_tile * size_of::<Vertex>()) as u64
    }

    /// Generates or reuses every edge topology needed by the current cut. Queue writes are
    /// ordered after earlier submissions and before this frame's commands, so a least-recently
    /// used slot can be rewritten without waiting for renderer frames in flight to drain.
    pub(crate) fn prepare_indices(
        &mut self,
        device: &Device,
        masks: impl IntoIterator<Item = EdgeMask>,
        frame: u64,
    ) -> Result<(), FeatureError> {
        for mask in masks {
            if let Some(pattern) = self.patterns.get_mut(&mask) {
                pattern.last_use = frame;
                continue;
            }
            let slot = self
                .free_patterns
                .pop()
                .or_else(|| self.evict_pattern(frame))
                .ok_or(
                    "terrain transition index cache cannot hold this frame's edge topologies; increase terrain_mesh or reduce the selection budget",
                )?;
            let indices = patch_indices(self.layout, mask);
            debug_assert!(indices.len() <= self.indices_per_pattern as usize);
            let first = slot * self.indices_per_pattern;
            device.write_buffer(
                &self.indices,
                u64::from(first) * size_of::<u32>() as u64,
                bytemuck::cast_slice(&indices),
            );
            self.patterns.insert(
                mask,
                IndexPattern {
                    slot,
                    range: first..first + indices.len() as u32,
                    last_use: frame,
                },
            );
        }
        Ok(())
    }

    fn evict_pattern(&mut self, frame: u64) -> Option<u32> {
        let candidate = self
            .patterns
            .iter()
            .filter(|(_, pattern)| pattern.last_use < frame)
            .min_by_key(|(_, pattern)| (pattern.last_use, pattern.slot))
            .map(|(&mask, _)| mask)?;
        let pattern = self
            .patterns
            .remove(&candidate)
            .expect("selected an existing terrain index pattern");
        Some(pattern.slot)
    }

    pub(crate) fn index_range(&self, mask: EdgeMask) -> Range<u32> {
        self.patterns
            .get(&mask)
            .expect("terrain draw uses a transition index pattern prepared this frame")
            .range
            .clone()
    }

    pub(crate) fn base_vertex(&self, key: TileKey) -> Option<i32> {
        self.resident
            .get(&key)
            .map(|s| (s.index as usize * self.vertices_per_tile) as i32)
    }

    pub(crate) fn touch_path(&mut self, mut key: TileKey, frame: u64) {
        loop {
            if let Some(slot) = self.resident.get_mut(&key) {
                slot.last_use = frame;
            }
            let Some(parent) = key.parent() else { break };
            key = parent;
        }
    }

    pub(crate) fn abandon_unsubmitted(&mut self) {
        for (_, slot) in self.pending.drain(..) {
            self.free.push(slot.index);
        }
        self.staging.clear();
    }

    pub(crate) fn stage(&mut self, patch: Patch<'_>, frame: u64) -> Result<bool, FeatureError> {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                let candidate = self
                    .resident
                    .iter()
                    .filter(|(key, slot)| key.level() != 0 && slot.last_use < frame)
                    .min_by_key(|(key, slot)| (slot.last_use, **key))
                    .map(|(&key, _)| key);
                let Some(candidate) = candidate else {
                    return Ok(false);
                };
                self.resident
                    .remove(&candidate)
                    .expect("selected an existing terrain slot")
                    .index
            }
        };
        let mark = self.staging.len();
        if let Err(err) = encode_patch(patch, &mut self.staging) {
            self.staging.truncate(mark);
            self.free.push(slot);
            return Err(err);
        }
        self.pending.push((
            patch.key(),
            Slot {
                index: slot,
                last_use: frame,
            },
        ));
        Ok(true)
    }

    pub(crate) fn upload(&self, encoder: &mut Encoder) -> Result<(), FeatureError> {
        for ((_, slot), vertices) in self
            .pending
            .iter()
            .zip(self.staging.chunks_exact(self.vertices_per_tile))
        {
            encoder.upload(
                &self.vertices,
                u64::from(slot.index) * self.tile_bytes(),
                bytemuck::cast_slice(vertices),
            )?;
        }
        Ok(())
    }

    pub(crate) fn commit(&mut self) {
        self.resident.extend(self.pending.drain(..));
        self.staging.clear();
    }
}

fn encode_patch(patch: Patch<'_>, target: &mut Vec<Vertex>) -> Result<(), FeatureError> {
    let layout = patch.layout();
    let side = layout.quads() + 1;
    for (i, &elevation) in patch.heights().iter().enumerate() {
        let i = i as u32;
        let radial = patch
            .key()
            .sample(i % side, i / side, layout.quads())
            .ok_or("invalid cooked vertex coordinates")?;
        let position = GpuPos::from_f64(radial * (layout.radius() + f64::from(elevation)))?;
        target.push(Vertex {
            position,
            radial: radial.as_vec3().to_array(),
            elevation,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::{Arc, mpsc};
    use std::time::{SystemTime, UNIX_EPOCH};

    use host::StdIo;
    use lod::{DrawCost, Edge};
    use render_core::gpu::DeviceDesc;

    use super::*;

    struct Temp(PathBuf);

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn root_only_asset(layout: Layout) -> (ElevationAsset, Temp) {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temporary = Temp(std::env::temp_dir().join(format!(
            "terrain-index-patterns-{}-{stamp}",
            std::process::id()
        )));
        std::fs::create_dir(&temporary.0).unwrap();
        let directory = temporary.0.join("elevation");
        crate::cook::bake(&directory, layout, 0, |_| 0.0, |_| false).unwrap();
        let (tx, rx) = mpsc::sync_channel(1);
        ElevationAsset::load(Arc::new(StdIo), directory, move |asset| {
            tx.send(asset).unwrap();
        });
        (rx.recv().unwrap().unwrap(), temporary)
    }

    #[test]
    fn transition_index_patterns_are_bounded_reused_and_evict_only_old_frames() {
        let device = Device::new(&DeviceDesc::default()).unwrap();
        let layout = Layout::new(1_000.0, 2).unwrap();
        let (asset, _temporary) = root_only_asset(layout);
        let selection = Budget {
            draw: DrawCost {
                draws: 2,
                triangles: 16,
            },
            checks: 8,
            requests: 0,
        };
        let mut meshes = Meshes::new(&device, &asset, 4_096, selection).unwrap();
        assert_eq!(meshes.free_patterns.len(), 2);

        let unstitched = EdgeMask::default();
        let min_u = unstitched.with(Edge::MinU);
        let max_u = unstitched.with(Edge::MaxU);
        meshes.prepare_indices(&device, [unstitched], 1).unwrap();
        meshes.prepare_indices(&device, [min_u], 2).unwrap();
        assert_eq!(meshes.patterns.len(), 2);

        // A frame may not evict a topology it has already prepared or reused. In production
        // the selection-budget sizing makes this unreachable; the error is the safety net.
        let error = meshes
            .prepare_indices(&device, [unstitched, min_u, max_u], 3)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot hold this frame's edge topologies")
        );

        // On a later frame the least-recently used old topology can be replaced. Every mask
        // needed by that frame remains prepared and keeps the exact length of its topology.
        meshes.prepare_indices(&device, [min_u, max_u], 4).unwrap();
        assert!(!meshes.patterns.contains_key(&unstitched));
        for mask in [min_u, max_u] {
            let range = meshes.index_range(mask);
            assert_eq!(
                range.end - range.start,
                patch_indices(layout, mask).len() as u32
            );
            assert!(range.start % meshes.indices_per_pattern == 0);
        }
        assert_ne!(
            meshes.index_range(min_u).start,
            meshes.index_range(max_u).start
        );
    }
}
