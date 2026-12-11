//! Command recording: encoders, render and compute passes, uploads and copies.

use std::ops::Range;

use crate::binding::{BindingSet, MAX_PASS_SETS};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::pipeline::{ComputePipeline, RenderPipeline};
use crate::resource::{Buffer, Texture, TextureView};
use crate::timer::TimerFrame;

const STAGING_CHUNK: u64 = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load<T> {
    Clear(T),
    /// Keep the previous contents.
    Load,
}

#[derive(Clone)]
pub struct ColorAttachment<'a> {
    pub view: &'a TextureView,
    pub load: Load<[f64; 4]>,
    pub store: bool,
}

#[derive(Clone)]
pub struct DepthAttachment<'a> {
    pub view: &'a TextureView,
    pub load: Load<f32>,
    pub store: bool,
}

#[derive(Clone)]
pub struct RenderPassDesc<'a> {
    pub label: &'a str,
    pub color: &'a [ColorAttachment<'a>],
    pub depth: Option<DepthAttachment<'a>>,
    /// Time this pass on the GPU (when the device's timing is enabled).
    pub timed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexFormat {
    U16,
    U32,
}

/// Records GPU work. Tables are snapshotted at creation: textures and samplers created later
/// are not visible to this encoder's passes (their ids read the placeholder).
pub struct Encoder {
    raw: wgpu::CommandEncoder,
    device: Device,
    tables: wgpu::BindGroup,
    belt: Option<wgpu::util::StagingBelt>,
    timing: Option<TimerFrame>,
}

impl Device {
    pub fn encoder(&self, label: &str) -> Encoder {
        let tables = self.shared.tables.lock().expect("tables poisoned").snapshot(self.raw());
        Encoder {
            raw: self.raw().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) }),
            device: self.clone(),
            tables,
            belt: None,
            timing: None,
        }
    }
}

impl Encoder {
    pub fn render_pass<'e>(&'e mut self, desc: &RenderPassDesc) -> RenderPass<'e> {
        if desc.timed && self.timing.is_none() {
            self.timing = self.device.shared.timers.lock().expect("timers poisoned").acquire(self.device.raw());
        }
        let pair = if desc.timed { self.timing.as_mut().and_then(|t| t.next_pair(desc.label)) } else { None };
        let color: Vec<Option<wgpu::RenderPassColorAttachment>> = desc
            .color
            .iter()
            .map(|c| {
                Some(wgpu::RenderPassColorAttachment {
                    view: &c.view.raw,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: match c.load {
                            Load::Clear([r, g, b, a]) => wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                            Load::Load => wgpu::LoadOp::Load,
                        },
                        store: if c.store { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard },
                    },
                })
            })
            .collect();
        let depth = desc.depth.as_ref().map(|d| wgpu::RenderPassDepthStencilAttachment {
            view: &d.view.raw,
            depth_ops: Some(wgpu::Operations {
                load: match d.load {
                    Load::Clear(v) => wgpu::LoadOp::Clear(v),
                    Load::Load => wgpu::LoadOp::Load,
                },
                store: if d.store { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard },
            }),
            stencil_ops: None,
        });
        let Encoder { raw, timing, tables, .. } = self;
        let timestamp_writes = match (pair, timing.as_ref()) {
            (Some((b, e)), Some(t)) => Some(wgpu::RenderPassTimestampWrites {
                query_set: &t.query_set,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: Some(e),
            }),
            _ => None,
        };
        let pass = raw.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(desc.label),
            color_attachments: &color,
            depth_stencil_attachment: depth,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        RenderPass { raw: pass, tables: tables.clone() }
    }

    pub fn compute_pass<'e>(&'e mut self, label: &str, timed: bool) -> ComputePass<'e> {
        if timed && self.timing.is_none() {
            self.timing = self.device.shared.timers.lock().expect("timers poisoned").acquire(self.device.raw());
        }
        let pair = if timed { self.timing.as_mut().and_then(|t| t.next_pair(label)) } else { None };
        let Encoder { raw, timing, tables, .. } = self;
        let timestamp_writes = match (pair, timing.as_ref()) {
            (Some((b, e)), Some(t)) => Some(wgpu::ComputePassTimestampWrites {
                query_set: &t.query_set,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: Some(e),
            }),
            _ => None,
        };
        let pass = raw.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes });
        ComputePass { raw: pass, tables: tables.clone() }
    }

    /// Copies `data` into `dst` at this point in the command stream, through a staging belt.
    /// (`Device::write_buffer` is simpler when the write may happen before all of the next
    /// submission's commands.)
    pub fn upload(&mut self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        let Some(size) = wgpu::BufferSize::new(data.len() as u64) else { return Ok(()) };
        if !offset.is_multiple_of(4) || !data.len().is_multiple_of(4) {
            return Err(Error::Invalid("upload offset and size must be multiples of 4".into()));
        }
        if offset + data.len() as u64 > dst.size() {
            return Err(Error::Invalid(format!("upload of {} bytes at {offset} overruns a {}-byte buffer", data.len(), dst.size())));
        }
        let belt = self.belt.get_or_insert_with(|| {
            self.device
                .shared
                .belts
                .lock()
                .expect("belts poisoned")
                .pop()
                .unwrap_or_else(|| wgpu::util::StagingBelt::new(self.device.raw().clone(), STAGING_CHUNK))
        });
        belt.write_buffer(&mut self.raw, dst.raw(), offset, size).copy_from_slice(data);
        Ok(())
    }

    pub fn copy_buffer(&mut self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
        self.raw.copy_buffer_to_buffer(src.raw(), src_offset, dst.raw(), dst_offset, size);
    }

    /// Copies mip `mip` of a 2D texture into `dst` with rows padded to 256 bytes. Returns the
    /// padded row pitch in bytes.
    pub fn copy_texture_to_buffer(&mut self, src: &Texture, mip: u32, dst: &Buffer) -> Result<u32> {
        let (w, h) = ((src.inner.width >> mip).max(1), (src.inner.height >> mip).max(1));
        let row = (w * src.format().bytes_per_texel()).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        if (row as u64) * (h as u64) > dst.size() {
            return Err(Error::Invalid(format!("texture copy needs {} bytes, buffer has {}", row as u64 * h as u64, dst.size())));
        }
        self.raw.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: src.raw(), mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: dst.raw(),
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        Ok(row)
    }

    pub(crate) fn finish(mut self) -> (wgpu::CommandBuffer, Option<wgpu::util::StagingBelt>, Option<TimerFrame>) {
        if let Some(t) = &self.timing {
            t.resolve(&mut self.raw);
        }
        if let Some(b) = &mut self.belt {
            b.finish();
        }
        (self.raw.finish(), self.belt, self.timing)
    }

    #[cfg(feature = "interop")]
    pub(crate) fn raw_mut(&mut self) -> &mut wgpu::CommandEncoder {
        &mut self.raw
    }
}

/// A render pass. Setting a pipeline also binds the tables as group 0.
pub struct RenderPass<'e> {
    raw: wgpu::RenderPass<'e>,
    tables: wgpu::BindGroup,
}

impl RenderPass<'_> {
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.raw.set_pipeline(&pipeline.raw);
        self.raw.set_bind_group(0, &self.tables, &[]);
    }

    /// Binds a pass set as group `index` (1 or 2).
    pub fn set_binding_set(&mut self, index: u32, set: &BindingSet) {
        assert!((1..=MAX_PASS_SETS as u32).contains(&index), "pass sets are groups 1..={MAX_PASS_SETS}");
        self.raw.set_bind_group(index, &set.raw, &[]);
    }

    pub fn set_immediates(&mut self, offset: u32, data: &[u8]) {
        self.raw.set_immediates(offset, data);
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &Buffer, offset: u64) {
        self.raw.set_vertex_buffer(slot, buffer.raw().slice(offset..));
    }

    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) {
        let f = match format {
            IndexFormat::U16 => wgpu::IndexFormat::Uint16,
            IndexFormat::U32 => wgpu::IndexFormat::Uint32,
        };
        self.raw.set_index_buffer(buffer.raw().slice(offset..), f);
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.raw.set_viewport(x, y, w, h, 0.0, 1.0);
    }

    pub fn set_scissor(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.raw.set_scissor_rect(x, y, w, h);
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.raw.draw(vertices, instances);
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.raw.draw_indexed(indices, base_vertex, instances);
    }

    pub fn draw_indirect(&mut self, args: &Buffer, offset: u64) {
        self.raw.draw_indirect(args.raw(), offset);
    }

    pub fn draw_indexed_indirect(&mut self, args: &Buffer, offset: u64) {
        self.raw.draw_indexed_indirect(args.raw(), offset);
    }

    pub fn multi_draw_indexed_indirect(&mut self, args: &Buffer, offset: u64, count: u32) {
        self.raw.multi_draw_indexed_indirect(args.raw(), offset, count);
    }
}

/// A compute pass. Setting a pipeline also binds the tables as group 0.
pub struct ComputePass<'e> {
    raw: wgpu::ComputePass<'e>,
    tables: wgpu::BindGroup,
}

impl ComputePass<'_> {
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        self.raw.set_pipeline(&pipeline.raw);
        self.raw.set_bind_group(0, &self.tables, &[]);
    }

    pub fn set_binding_set(&mut self, index: u32, set: &BindingSet) {
        assert!((1..=MAX_PASS_SETS as u32).contains(&index), "pass sets are groups 1..={MAX_PASS_SETS}");
        self.raw.set_bind_group(index, &set.raw, &[]);
    }

    pub fn set_immediates(&mut self, offset: u32, data: &[u8]) {
        self.raw.set_immediates(offset, data);
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.raw.dispatch_workgroups(x, y, z);
    }

    pub fn dispatch_indirect(&mut self, args: &Buffer, offset: u64) {
        self.raw.dispatch_workgroups_indirect(args.raw(), offset);
    }
}
