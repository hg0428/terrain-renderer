//! Shared by the mesh integration tests.

#![allow(dead_code)]

use render_core::gpu::*;
use render_core::graph::{BufferAccess, FrameGraph, Import, PassBinding, PassContext};
use render_core::shaders::compose::Link;
use render_core::*;

/// Copies view 0's HDR colour into a storage buffer the test reads back.
pub struct Capture {
    pub out: Buffer,
    size: (u32, u32),
    layout: Option<BindingLayout>,
    pipeline: Option<ComputePipeline>,
    color: Option<render_core::graph::TextureRes>,
    out_res: Option<render_core::graph::BufferRes>,
}

impl Capture {
    /// Captures view 0's colour (`size` texels) into `out` (16 bytes a texel, `STORAGE`).
    pub fn new(out: Buffer, size: (u32, u32)) -> Self {
        Capture {
            out,
            size,
            layout: None,
            pipeline: None,
            color: None,
            out_res: None,
        }
    }
}

impl RenderFeature for Capture {
    fn name(&self) -> &'static str {
        "capture"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> std::result::Result<(), FeatureError> {
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "capture",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
                BindingKind::Storage { read_only: false },
            ],
        })?;
        ctx.shaders.add(
            "test::capture",
            "@group(1) @binding(0) var color: texture_2d<f32>;
             @group(1) @binding(1) var<storage, read_write> out: array<vec4f>;
             @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
                 let size = textureDimensions(color);
                 if id.x < size.x && id.y < size.y { out[id.y * size.x + id.x] = textureLoad(color, id.xy, 0); }
             }",
        );
        let shader = ctx
            .shaders
            .shader(ctx.device, "capture", &Link::new("test::capture"))?;
        self.pipeline = Some(ctx.device.create_compute_pipeline(&ComputePipelineDesc {
            label: "capture",
            shader: &shader,
            entry: "main",
            sets: &[&layout],
            immediate_size: 0,
        })?);
        self.layout = Some(layout);
        ctx.build_in(&[Phase::Post]);
        Ok(())
    }
    fn build(
        &mut self,
        graph: &mut FrameGraph,
        ctx: &BuildContext,
    ) -> std::result::Result<(), FeatureError> {
        let color = ctx.view_targets[0].color;
        let out = graph.import_buffer(&self.out, Import::READ_WRITE);
        graph
            .compute_pass("capture", ctx.owner(0))
            .sample(color)
            .buffer(out, BufferAccess::StorageWrite)
            .side_effects()
            .finish()?;
        self.color = Some(color);
        self.out_res = Some(out);
        Ok(())
    }
    fn execute(&self, _: u32, ctx: &mut PassContext) -> std::result::Result<(), FeatureError> {
        let set = ctx.binding_set(
            self.layout.as_ref().unwrap(),
            [
                PassBinding::SampledTexture(self.color.unwrap()),
                PassBinding::Buffer(self.out_res.unwrap()),
            ],
        )?;
        let cp = ctx.compute()?;
        cp.set_pipeline(self.pipeline.as_ref().unwrap());
        cp.set_binding_set(1, &set);
        cp.dispatch(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
        Ok(())
    }
}

/// Copies view 0's motion into a storage buffer as the two f16 channels bit-packed exactly as
/// the target stores them. The target is read as floats and re-packed with `pack2x16float`;
/// every value in it is already exactly representable in f16, so the bits round-trip.
pub struct MotionCapture {
    pub out: Buffer,
    size: (u32, u32),
    layout: Option<BindingLayout>,
    pipeline: Option<ComputePipeline>,
    motion: Option<render_core::graph::TextureRes>,
    out_res: Option<render_core::graph::BufferRes>,
}

impl MotionCapture {
    /// Captures view 0's motion (`size` texels) into `out` (4 bytes a texel, `STORAGE`).
    pub fn new(out: Buffer, size: (u32, u32)) -> Self {
        MotionCapture {
            out,
            size,
            layout: None,
            pipeline: None,
            motion: None,
            out_res: None,
        }
    }
}

impl RenderFeature for MotionCapture {
    fn name(&self) -> &'static str {
        "motion capture"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> std::result::Result<(), FeatureError> {
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "motion capture",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
                BindingKind::Storage { read_only: false },
            ],
        })?;
        ctx.shaders.add(
            "test::motion_capture",
            "@group(1) @binding(0) var motion: texture_2d<f32>;
             @group(1) @binding(1) var<storage, read_write> out: array<u32>;
             @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
                 let size = textureDimensions(motion);
                 if id.x < size.x && id.y < size.y {
                     let m = textureLoad(motion, id.xy, 0);
                     out[id.y * size.x + id.x] = pack2x16float(m.xy);
                 }
             }",
        );
        let shader = ctx.shaders.shader(
            ctx.device,
            "motion capture",
            &Link::new("test::motion_capture"),
        )?;
        self.pipeline = Some(ctx.device.create_compute_pipeline(&ComputePipelineDesc {
            label: "motion capture",
            shader: &shader,
            entry: "main",
            sets: &[&layout],
            immediate_size: 0,
        })?);
        self.layout = Some(layout);
        ctx.build_in(&[Phase::Post]);
        Ok(())
    }
    fn build(
        &mut self,
        graph: &mut FrameGraph,
        ctx: &BuildContext,
    ) -> std::result::Result<(), FeatureError> {
        let motion = ctx.view_targets[0].motion;
        let out = graph.import_buffer(&self.out, Import::READ_WRITE);
        graph
            .compute_pass("motion capture", ctx.owner(0))
            .sample(motion)
            .buffer(out, BufferAccess::StorageWrite)
            .side_effects()
            .finish()?;
        self.motion = Some(motion);
        self.out_res = Some(out);
        Ok(())
    }
    fn execute(&self, _: u32, ctx: &mut PassContext) -> std::result::Result<(), FeatureError> {
        let set = ctx.binding_set(
            self.layout.as_ref().unwrap(),
            [
                PassBinding::SampledTexture(self.motion.unwrap()),
                PassBinding::Buffer(self.out_res.unwrap()),
            ],
        )?;
        let cp = ctx.compute()?;
        cp.set_pipeline(self.pipeline.as_ref().unwrap());
        cp.set_binding_set(1, &set);
        cp.dispatch(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
        Ok(())
    }
}

/// The two motion channels in one captured word (`x` in the low f16 bits, `y` in the high).
pub fn unpack_motion(word: u32) -> glam::Vec2 {
    glam::Vec2::new(
        half::f16::from_bits(word as u16).to_f32(),
        half::f16::from_bits((word >> 16) as u16).to_f32(),
    )
}

/// A small explicit hash for bit-exactness tests (FNV-1a; no dependency, stable across runs).
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
