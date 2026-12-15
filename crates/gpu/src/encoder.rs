//! Command recording: encoders, render and compute passes, uploads and copies.

use std::ops::Range;

use crate::binding::{BindingSet, MAX_PASS_SETS};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::pipeline::{ComputePipeline, RenderPipeline};
use crate::resource::{Buffer, Texture, TextureView};
use crate::timer::{Label, TimerFrame};


/// Most colour attachments a render pass may have.
pub const MAX_COLOR_ATTACHMENTS: usize = 8;

/// What an attachment holds when a render pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load<T> {
    /// Clear to this value (RGBA for colour, depth for depth).
    Clear(T),
    /// Keep the previous contents.
    Load,
}

/// One colour target of a render pass.
#[derive(Clone, Debug)]
pub struct ColorAttachment<'a> {
    /// The target. Its texture needs `RENDER_TARGET`.
    pub view: &'a TextureView,
    /// Clear colour (linear RGBA, also for sRGB targets) or keep.
    pub load: Load<[f64; 4]>,
    /// Keep the results after the pass; `false` discards them.
    pub store: bool,
}

/// The depth target of a render pass (no stencil).
#[derive(Clone, Debug)]
pub struct DepthAttachment<'a> {
    /// The target: a depth format with `RENDER_TARGET`.
    pub view: &'a TextureView,
    /// Clear depth (0..=1) or keep.
    pub load: Load<f32>,
    /// Keep the depth after the pass; `false` discards it.
    pub store: bool,
}

/// Describes a render pass for `Encoder::render_pass`.
#[derive(Clone, Debug)]
pub struct RenderPassDesc<'a> {
    /// Debug label; also the pass's name in `PassTime`.
    pub label: &'a str,
    /// Colour targets, `@location(i)` in the fragment shader. At most
    /// `MAX_COLOR_ATTACHMENTS`; extra ones are ignored and reported through `take_errors`.
    pub color: &'a [ColorAttachment<'a>],
    /// Optional depth target.
    pub depth: Option<DepthAttachment<'a>>,
    /// Time this pass on the GPU (when the device's timing is enabled).
    pub timed: bool,
}

/// Element type of an index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexFormat {
    /// 16-bit indices.
    U16,
    /// 32-bit indices.
    U32,
}

/// Records GPU work. Tables are snapshotted at creation: textures and samplers created later
/// are not visible to this encoder's passes (their ids read the placeholder).
///
/// Nothing runs until it is passed to `Device::submit`; dropping it discards the work.
pub struct Encoder {
    pub(crate) raw: wgpu::CommandEncoder,
    pub(crate) recorded_blas: bool,
    device: Device,
    tables: wgpu::BindGroup,
    belt: Option<crate::staging::Belt>,
    timing: Option<TimerFrame>,
    label: Label,
}

impl std::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Encoder")
            .field("label", &self.label)
            .field("timed", &self.timing.is_some())
            .field("uploads", &self.belt.is_some())
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Starts recording. Snapshots the bindless tables, rebuilding their bind group first if
    /// a texture or sampler was created or dropped since the last encoder.
    pub fn encoder(&self, label: &str) -> Encoder {
        let tables = crate::sync::lock(&self.shared.tables).snapshot(self.raw());
        Encoder {
            raw: self.raw().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) }),
            recorded_blas: false,
            device: self.clone(),
            tables,
            belt: None,
            timing: None,
            label: Label::new(label),
        }
    }
}

impl Encoder {
    /// Begins a render pass; it ends when the returned `RenderPass` drops. With `desc.timed`,
    /// the pass is timed if the device's timing allows (`PassTime`); up to 32 timed passes per
    /// encoder, later ones go untimed.
    pub fn render_pass<'e>(&'e mut self, desc: &RenderPassDesc) -> RenderPass<'e> {
        if desc.timed && self.timing.is_none() {
            self.timing = crate::sync::lock(&self.device.shared.timers).acquire(self.device.raw());
        }
        let pair = if desc.timed { self.timing.as_mut().and_then(|t| t.next_pair(desc.label)) } else { None };
        // At most 8 colour attachments (WebGPU's limit): a fixed array, so no allocation.
        if desc.color.len() > MAX_COLOR_ATTACHMENTS {
            self.device.report_misuse(format!("render pass '{}': {} colour attachments (at most {MAX_COLOR_ATTACHMENTS}); extra ones ignored", desc.label, desc.color.len()));
        }
        let mut color: [Option<wgpu::RenderPassColorAttachment>; MAX_COLOR_ATTACHMENTS] = Default::default();
        let count = desc.color.len().min(MAX_COLOR_ATTACHMENTS);
        for (slot, c) in color.iter_mut().zip(desc.color) {
            *slot = Some(wgpu::RenderPassColorAttachment {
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
            });
        }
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
        let Encoder { raw, timing, tables, device, .. } = self;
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
            color_attachments: &color[..count],
            depth_stencil_attachment: depth,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        RenderPass { raw: pass, tables: tables.clone(), device }
    }

    /// Begins a compute pass; it ends when the returned `ComputePass` drops. `timed` works as
    /// `RenderPassDesc::timed`.
    pub fn compute_pass<'e>(&'e mut self, label: &str, timed: bool) -> ComputePass<'e> {
        if timed && self.timing.is_none() {
            self.timing = crate::sync::lock(&self.device.shared.timers).acquire(self.device.raw());
        }
        let pair = if timed { self.timing.as_mut().and_then(|t| t.next_pair(label)) } else { None };
        let Encoder { raw, timing, tables, device, .. } = self;
        let timestamp_writes = match (pair, timing.as_ref()) {
            (Some((b, e)), Some(t)) => Some(wgpu::ComputePassTimestampWrites {
                query_set: &t.query_set,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: Some(e),
            }),
            _ => None,
        };
        let pass = raw.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes });
        ComputePass { raw: pass, tables: tables.clone(), device }
    }

    /// Copies `data` into `dst` at this point in the command stream, through a staging belt.
    /// (`Device::write_buffer` is simpler when the write may happen before all of the next
    /// submission's commands.) `dst` needs `COPY_DST`. Fails with `Error::Invalid` if `offset`
    /// or `data.len()` is not a multiple of 4 or the write overruns `dst`, `Error::OverBudget`
    /// if a new staging chunk would exceed `MemoryPool::STAGING`'s budget, or
    /// `Error::DeviceLost`.
    pub fn upload(&mut self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.device.alive()?;
        if !offset.is_multiple_of(4) || !data.len().is_multiple_of(4) {
            return Err(Error::Invalid("upload offset and size must be multiples of 4".into()));
        }
        if offset + data.len() as u64 > dst.size() {
            return Err(Error::Invalid(format!("upload of {} bytes at {offset} overruns a {}-byte buffer", data.len(), dst.size())));
        }
        let shared = &self.device.shared;
        let belt = self.belt.get_or_insert_with(|| crate::sync::lock(&shared.belts).pop().unwrap_or_default());
        belt.write(&shared.device, &shared.staging, &shared.memory, &mut self.raw, dst.raw(), offset, data)
    }

    /// Copies `size` bytes from `src` at `src_offset` to `dst` at `dst_offset`. `src` needs
    /// `COPY_SRC`, `dst` needs `COPY_DST`, and offsets and size must be multiples of 4; a
    /// violation is reported by `take_errors` (wgpu validation).
    pub fn copy_buffer(&mut self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
        self.raw.copy_buffer_to_buffer(src.raw(), src_offset, dst.raw(), dst_offset, size);
    }

    /// Copies mip 0 of a 2D texture into a same-size, same-format 2D texture.
    /// `src` needs `COPY_SRC` and `dst` needs `COPY_DST`.
    pub fn copy_texture(&mut self, src: &Texture, dst: &Texture) -> Result<()> {
        if !src.usage().contains(crate::TextureUsage::COPY_SRC) {
            return Err(Error::Invalid("copy_texture: source has no COPY_SRC usage".into()));
        }
        if !dst.usage().contains(crate::TextureUsage::COPY_DST) {
            return Err(Error::Invalid("copy_texture: destination has no COPY_DST usage".into()));
        }
        if src.inner.width != dst.inner.width
            || src.inner.height != dst.inner.height
            || src.format() != dst.format()
        {
            return Err(Error::Invalid("copy_texture: size or format mismatch".into()));
        }
        self.raw.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: src.raw(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: dst.raw(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: src.inner.width,
                height: src.inner.height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Copies mip `mip` of a 2D texture into `dst` with rows padded to 256 bytes. Returns the
    /// padded row pitch in bytes. `src` needs `COPY_SRC` and `dst` `COPY_DST`. A `dst` smaller
    /// than pitch × rows is `Error::Invalid`.
    pub fn copy_texture_to_buffer(&mut self, src: &Texture, mip: u32, dst: &Buffer) -> Result<u32> {
        self.copy_texture_layer_to_buffer(src, mip, 0, dst)
    }

    /// As `copy_texture_to_buffer`, for one array layer (or cube face, or D3 slice).
    pub fn copy_texture_layer_to_buffer(&mut self, src: &Texture, mip: u32, layer: u32, dst: &Buffer) -> Result<u32> {
        if !src.usage().contains(crate::TextureUsage::COPY_SRC) {
            return Err(Error::Invalid("copy_texture_to_buffer: the texture has no COPY_SRC usage".into()));
        }
        if !dst.usage().contains(crate::BufferUsage::COPY_DST) {
            return Err(Error::Invalid("copy_texture_to_buffer: the destination buffer has no COPY_DST usage".into()));
        }
        if mip >= src.inner.mip_levels {
            return Err(Error::Invalid(format!("copy_texture_to_buffer: mip {mip} of a texture with {} levels", src.inner.mip_levels)));
        }
        let layers = if src.inner.dimension == crate::TextureDimension::D3 { (src.inner.depth_or_layers >> mip).max(1) } else { src.inner.depth_or_layers };
        if layer >= layers {
            return Err(Error::Invalid(format!("copy_texture_to_buffer: layer {layer} of {layers}")));
        }
        let (w, h) = ((src.inner.width >> mip).max(1), (src.inner.height >> mip).max(1));
        let row = (w * src.format().bytes_per_texel()).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        if (row as u64) * (h as u64) > dst.size() {
            return Err(Error::Invalid(format!("texture copy needs {} bytes, buffer has {}", row as u64 * h as u64, dst.size())));
        }
        self.raw.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: src.raw(), mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: dst.raw(),
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        Ok(row)
    }

    pub(crate) fn finish(mut self) -> (wgpu::CommandBuffer, Option<crate::staging::Belt>, Option<TimerFrame>, Label) {
        if let Some(t) = &self.timing {
            t.resolve(&mut self.raw);
        }
        if let Some(b) = &mut self.belt {
            b.finish();
        }
        (self.raw.finish(), self.belt, self.timing, self.label)
    }

    #[cfg(feature = "interop")]
    pub(crate) fn raw_mut(&mut self) -> &mut wgpu::CommandEncoder {
        &mut self.raw
    }
}

/// A render pass. Setting a pipeline also binds the tables as group 0.
///
/// Recording calls return nothing: misuse (wrong usage, out-of-range offsets, draws without a
/// pipeline) is a wgpu validation error, and `gpu`'s own checks are logged and ignored; both come
/// back from `Device::take_errors`.
pub struct RenderPass<'e> {
    raw: wgpu::RenderPass<'e>,
    tables: wgpu::BindGroup,
    device: &'e Device,
}

impl std::fmt::Debug for RenderPass<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderPass").finish_non_exhaustive()
    }
}

impl RenderPass<'_> {
    /// Sets the pipeline and binds the tables as group 0.
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        self.raw.set_pipeline(&pipeline.raw);
        self.raw.set_bind_group(0, &self.tables, &[]);
    }

    /// Binds a pass set as group `index` (1 or 2). Any other index is ignored and reported
    /// through `Device::take_errors`.
    pub fn set_binding_set(&mut self, index: u32, set: &BindingSet) {
        if !(1..=MAX_PASS_SETS as u32).contains(&index) {
            self.device.report_misuse(format!("set_binding_set({index}): pass sets are groups 1..={MAX_PASS_SETS}; call ignored"));
            return;
        }
        self.raw.set_bind_group(index, &set.raw, &[]);
    }

    /// Sets `data` at byte `offset` of the pipeline's immediates (`var<immediate>` in WGSL).
    /// Offset and length must be multiples of 4 and fit the pipeline's `immediate_size`.
    pub fn set_immediates(&mut self, offset: u32, data: &[u8]) {
        self.raw.set_immediates(offset, data);
    }

    /// Binds `buffer` from byte `offset` to its end as vertex buffer `slot` (the pipeline's
    /// `vertex_buffers[slot]`). The buffer needs `VERTEX`.
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &Buffer, offset: u64) {
        // wgpu panics on a slice past the end instead of reporting it (README, errors as values).
        if offset > buffer.size() {
            self.device.report_misuse(format!("set_vertex_buffer: offset {offset} is past the end of a {}-byte buffer; call ignored", buffer.size()));
            return;
        }
        self.raw.set_vertex_buffer(slot, buffer.raw().slice(offset..));
    }

    /// Binds `buffer` from byte `offset` to its end as the index buffer. The buffer needs
    /// `INDEX`; `offset` must be a multiple of the index size.
    pub fn set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat) {
        let f = match format {
            IndexFormat::U16 => wgpu::IndexFormat::Uint16,
            IndexFormat::U32 => wgpu::IndexFormat::Uint32,
        };
        if offset > buffer.size() {
            self.device.report_misuse(format!("set_index_buffer: offset {offset} is past the end of a {}-byte buffer; call ignored", buffer.size()));
            return;
        }
        self.raw.set_index_buffer(buffer.raw().slice(offset..), f);
    }

    /// Sets the viewport in pixels, origin top-left, depth range 0..=1.
    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.raw.set_viewport(x, y, w, h, 0.0, 1.0);
    }

    /// Sets the scissor rectangle in pixels, origin top-left. It must lie inside the targets.
    pub fn set_scissor(&mut self, x: u32, y: u32, w: u32, h: u32) {
        self.raw.set_scissor_rect(x, y, w, h);
    }

    /// Draws `vertices` without an index buffer, for each of `instances`.
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.raw.draw(vertices, instances);
    }

    /// Draws `indices` of the index buffer, adding `base_vertex` to each index, for each of
    /// `instances`.
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.raw.draw_indexed(indices, base_vertex, instances);
    }

    /// Draws with arguments read from `args` at byte `offset` (four `u32`s: vertex count,
    /// instance count, first vertex, first instance). `args` needs `INDIRECT`; `offset` must be a
    /// multiple of 4. A non-zero first instance needs `Features::INDIRECT_FIRST_INSTANCE`.
    pub fn draw_indirect(&mut self, args: &Buffer, offset: u64) {
        self.raw.draw_indirect(args.raw(), offset);
    }

    /// Indexed draw with arguments read from `args` at byte `offset` (five 32-bit values: index
    /// count, instance count, first index, base vertex (`i32`), first instance). Requirements as
    /// for `draw_indirect`.
    pub fn draw_indexed_indirect(&mut self, args: &Buffer, offset: u64) {
        self.raw.draw_indexed_indirect(args.raw(), offset);
    }

    /// `count` indexed indirect draws whose 20-byte argument records sit back to back in `args`
    /// from byte `offset`.
    pub fn multi_draw_indexed_indirect(&mut self, args: &Buffer, offset: u64, count: u32) {
        self.raw.multi_draw_indexed_indirect(args.raw(), offset, count);
    }
}

/// A compute pass. Setting a pipeline also binds the tables as group 0.
///
/// Misuse is reported through `Device::take_errors`, as for `RenderPass`.
pub struct ComputePass<'e> {
    raw: wgpu::ComputePass<'e>,
    tables: wgpu::BindGroup,
    device: &'e Device,
}

impl std::fmt::Debug for ComputePass<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputePass").finish_non_exhaustive()
    }
}

impl ComputePass<'_> {
    /// Sets the pipeline and binds the tables as group 0.
    pub fn set_pipeline(&mut self, pipeline: &ComputePipeline) {
        self.raw.set_pipeline(&pipeline.raw);
        self.raw.set_bind_group(0, &self.tables, &[]);
    }

    /// Binds a pass set as group `index` (1 or 2). Any other index is ignored and reported
    /// through `Device::take_errors`.
    pub fn set_binding_set(&mut self, index: u32, set: &BindingSet) {
        if !(1..=MAX_PASS_SETS as u32).contains(&index) {
            self.device.report_misuse(format!("set_binding_set({index}): pass sets are groups 1..={MAX_PASS_SETS}; call ignored"));
            return;
        }
        self.raw.set_bind_group(index, &set.raw, &[]);
    }

    /// Sets `data` at byte `offset` of the pipeline's immediates (see
    /// `RenderPass::set_immediates`).
    pub fn set_immediates(&mut self, offset: u32, data: &[u8]) {
        self.raw.set_immediates(offset, data);
    }

    /// Dispatches `x × y × z` workgroups, each count at most
    /// `Limits::max_compute_workgroups_per_dimension`.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.raw.dispatch_workgroups(x, y, z);
    }

    /// Dispatches with the workgroup counts read from `args` at byte `offset` (three `u32`s).
    /// `args` needs `INDIRECT`; `offset` must be a multiple of 4.
    pub fn dispatch_indirect(&mut self, args: &Buffer, offset: u64) {
        self.raw.dispatch_workgroups_indirect(args.raw(), offset);
    }
}
