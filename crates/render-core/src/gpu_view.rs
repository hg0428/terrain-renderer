//! The per-frame view and frame constants every feature binds (group 1, decision 0008).
//!
//! The renderer fills one buffer of [`GpuView`] (one entry per view in the frame) and one
//! [`GpuFrame`] each frame, in a transfer pass declared before any feature's (through `gpu`'s
//! staging belt: `queue.write_buffer` would allocate inside wgpu every frame). Pipelines list
//! [`RegisterContext::view_layout`](crate::RegisterContext) as their first pass set, so it binds
//! as group 1; passes bind [`BuildContext::view_set`](crate::BuildContext). A pass knows its
//! view by index (an immediate, or the pass itself).
//!
//! WGSL declarations: [`WGSL`]. Layouts are checked against it by a test.

use bytemuck::{Pod, Zeroable};
use gpu::{Binding, BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Buffer, BufferDesc, BufferUsage, Device, MemoryPool};

use crate::feature::FrameInfo;
use crate::view::ViewInfo;

/// One view, as shaders see it. Matrices are column-major; render space is the camera at the
/// origin with world-frame axes (decision 0004).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuView {
    /// Render space → clip space.
    pub clip_from_render: [[f32; 4]; 4],
    /// Clip space → render space.
    pub render_from_clip: [[f32; 4]; 4],
    /// Render space → view space (camera axes, looking down −z).
    pub view_from_render: [[f32; 4]; 4],
    /// View space → clip space.
    pub clip_from_view: [[f32; 4]; 4],
    /// Last frame's render space → last frame's clip space (`ViewInfo::previous_clip_from_render`),
    /// for positions converted through last frame's frame views; `clip_from_render` without history.
    pub previous_clip_from_render: [[f32; 4]; 4],
    /// This frame's render space → last frame's clip space, for points at rest in the root
    /// (`ViewInfo::reproject_clip_from_render`); `clip_from_render` without history.
    pub reproject_clip_from_render: [[f32; 4]; 4],
    /// Viewport in the host target: x, y, width, height (pixels).
    pub viewport: [f32; 4],
    /// Render size: width, height, 1 / width, 1 / height.
    pub render_size: [f32; 4],
    /// Pre-exposure, previous pre-exposure, EV100, 0.
    pub exposure: [f32; 4],
    /// Sub-pixel jitter this frame (xy) and last frame (zw), in pixels. Zero until TAA.
    pub jitter: [f32; 4],
    /// Temporal index, view history flags (`VIEW_*` in [`WGSL`]), layer mask, the view's slot.
    pub ids: [u32; 4],
    /// The view's seed for this frame (decision 0007 §2): derived from the frame seed and the
    /// view's slot, so a view's noise doesn't depend on which other views share the batch.
    pub seed: [u32; 4],
}

/// Frame constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuFrame {
    /// The frame seed's words and the frame number's low and high words.
    pub seed: [u32; 4],
    /// Local time in [0, 4096) s (decision 0007 §1), seconds since last frame, and 0, 0.
    pub time: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuView>() == 480);
const _: () = assert!(std::mem::size_of::<GpuView>().is_multiple_of(16));
const _: () = assert!(std::mem::size_of::<GpuFrame>() == 32);

// View history flags in `GpuView::ids[1]`, mirrored by the WGSL constants below.
const VIEW_HISTORY_VALID: u32 = 1;
const VIEW_PREVIOUS_EQUALS_CURRENT: u32 = 2;

/// Bit-for-bit matrix equality. `-0.0` and `+0.0` are deliberately different here: motion's
/// exact-zero path is a bitwise input-equality guarantee, not a numerical comparison.
fn mat4_bits_eq(a: glam::Mat4, b: glam::Mat4) -> bool {
    a.to_cols_array().map(f32::to_bits) == b.to_cols_array().map(f32::to_bits)
}

/// WGSL for [`GpuView`] and [`GpuFrame`] and their bindings in group 1.
pub const WGSL: &str = r#"
const VIEW_HISTORY_VALID: u32 = 1u;
const VIEW_PREVIOUS_EQUALS_CURRENT: u32 = 2u;

struct View {
    clip_from_render: mat4x4f,
    render_from_clip: mat4x4f,
    view_from_render: mat4x4f,
    clip_from_view: mat4x4f,
    previous_clip_from_render: mat4x4f,
    reproject_clip_from_render: mat4x4f,
    viewport: vec4f,
    render_size: vec4f,
    exposure: vec4f,
    jitter: vec4f,
    ids: vec4u,
    seed: vec4u,
}

struct Frame {
    seed: vec4u,
    time: vec4f,
}

@group(1) @binding(0) var<storage, read> views: array<View>;
@group(1) @binding(1) var<uniform> frame: Frame;
"#;

const TAG_VIEW: u32 = determinism::tag("render-core view");

/// The group-1 layout, buffers and set. Rebuilt on device loss; the views buffer grows.
pub(crate) struct ViewBindings {
    pub(crate) layout: BindingLayout,
    pub(crate) set: BindingSet,
    views: Buffer,
    frame: Buffer,
    capacity: usize,
    scratch: Vec<GpuView>,
    constants: GpuFrame,
    previous_time: Option<f64>,
}

impl ViewBindings {
    pub(crate) fn new(device: &Device) -> gpu::Result<Self> {
        let layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "render-core views",
            entries: &[BindingKind::Storage { read_only: true }, BindingKind::Uniform],
        })?;
        let frame = device.create_buffer(&BufferDesc {
            label: "render-core frame",
            size: std::mem::size_of::<GpuFrame>() as u64,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        let capacity = 4;
        let views = Self::views_buffer(device, capacity)?;
        let set = device.create_binding_set(&layout, &[Binding::Buffer(&views), Binding::Buffer(&frame)])?;
        Ok(ViewBindings {
            layout,
            set,
            views,
            frame,
            capacity,
            scratch: Vec::with_capacity(capacity),
            constants: GpuFrame::zeroed(),
            previous_time: None,
        })
    }

    fn views_buffer(device: &Device, capacity: usize) -> gpu::Result<Buffer> {
        device.create_buffer(&BufferDesc {
            label: "render-core views",
            size: (capacity * std::mem::size_of::<GpuView>()) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
    }

    /// Fills this frame's views and constants on the CPU, growing the views buffer (and
    /// remaking the set) when the frame has more views than ever before. [`Self::upload`]
    /// records the copy.
    pub(crate) fn fill(&mut self, device: &Device, frame: &FrameInfo, views: &[ViewInfo]) -> gpu::Result<()> {
        if views.len() > self.capacity {
            let capacity = views.len().next_power_of_two();
            self.views = Self::views_buffer(device, capacity)?;
            self.set = device.create_binding_set(&self.layout, &[Binding::Buffer(&self.views), Binding::Buffer(&self.frame)])?;
            self.capacity = capacity;
            self.scratch.reserve(capacity);
        }
        self.scratch.clear();
        for v in views {
            let has_history = v.previous_clip_from_render.is_some() && v.reproject_clip_from_render.is_some();
            let previous = v.previous_clip_from_render.unwrap_or(v.view_projection);
            let reproject = v.reproject_clip_from_render.unwrap_or(v.view_projection);
            let mut flags = if has_history { VIEW_HISTORY_VALID } else { 0 };
            if mat4_bits_eq(previous, v.view_projection) {
                flags |= VIEW_PREVIOUS_EQUALS_CURRENT;
            }
            let (w, h) = (v.render_size.0 as f32, v.render_size.1 as f32);
            self.scratch.push(GpuView {
                clip_from_render: v.view_projection.to_cols_array_2d(),
                render_from_clip: v.view_projection.inverse().to_cols_array_2d(),
                view_from_render: v.view.to_cols_array_2d(),
                clip_from_view: v.projection.to_cols_array_2d(),
                previous_clip_from_render: previous.to_cols_array_2d(),
                reproject_clip_from_render: reproject.to_cols_array_2d(),
                viewport: [v.viewport.x as f32, v.viewport.y as f32, v.viewport.width as f32, v.viewport.height as f32],
                render_size: [w, h, 1.0 / w, 1.0 / h],
                exposure: [v.pre_exposure, v.previous_pre_exposure, v.camera.ev100, 0.0],
                jitter: [v.jitter[0], v.jitter[1], v.previous_jitter[0], v.previous_jitter[1]],
                ids: [v.temporal_index, flags, v.layers, v.id.index()],
                seed: frame.seed.random(TAG_VIEW, v.id.index(), 0),
            });
        }
        let [lo, hi] = frame.seed.words();
        let dt = self.previous_time.map_or(0.0, |p| (frame.time.seconds() - p) as f32);
        self.previous_time = Some(frame.time.seconds());
        self.constants = GpuFrame { seed: [lo, hi, frame.number as u32, (frame.number >> 32) as u32], time: [frame.time.local(), dt, 0.0, 0.0] };
        Ok(())
    }

    /// The buffers the upload pass writes.
    pub(crate) fn buffers(&self) -> [&Buffer; 2] {
        [&self.views, &self.frame]
    }

    /// Records the copies of what [`Self::fill`] prepared.
    pub(crate) fn upload(&self, encoder: &mut gpu::Encoder) -> gpu::Result<()> {
        if !self.scratch.is_empty() {
            encoder.upload(&self.views, 0, bytemuck::cast_slice(&self.scratch))?;
        }
        encoder.upload(&self.frame, 0, bytemuck::bytes_of(&self.constants))
    }
}
