//! Screen-space ambient occlusion (GTAO) running in [`Phase::DepthHelpers`].
//!
//! Computes horizon-based occlusion at half resolution from the reversed-Z depth buffer,
//! then runs a depth-aware bilateral upsample into a full-resolution `R8Unorm` indirect
//! visibility texture (`1.0` = unoccluded) published on the frame-graph blackboard via
//! [`IndirectOcclusion`] so opaque shading passes attenuate indirect light only — never
//! direct sunlight.

use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend, ColorTarget, Format,
    Primitive, RenderPipeline, RenderPipelineDesc, SampleKind, TextureDimension,
};
use render_core::graph::{Attach, FrameGraph, PassBinding, PassContext, TextureInfo, TextureRes};
use render_core::shaders::compose::Link;
use render_core::{
    BuildContext, FeatureError, IndirectOcclusion, MAX_OCCLUSION_VIEWS, Phase, RegisterContext,
    RenderFeature,
};

#[derive(Clone, Copy)]
enum SsaoPass {
    Trace {
        view: u32,
        depth: TextureRes,
    },
    Upsample {
        view: u32,
        depth: TextureRes,
        ao: TextureRes,
    },
}

/// Half-resolution GTAO with bilateral full-resolution indirect visibility upsample.
pub struct Ssao {
    /// Occlusion strength in `[0, 1]`. Default `0.14`.
    pub strength: f32,
    trace_layout: Option<BindingLayout>,
    upsample_layout: Option<BindingLayout>,
    trace_pipeline: Option<RenderPipeline>,
    upsample_pipeline: Option<RenderPipeline>,
    view_set: Option<BindingSet>,
    passes: Vec<SsaoPass>,
}

impl Default for Ssao {
    fn default() -> Self {
        Self::new(0.14)
    }
}

impl Ssao {
    /// Creates an SSAO feature with the given occlusion strength (`0.0` = off, `1.0` = full).
    pub fn new(strength: f32) -> Self {
        Self {
            strength: strength.clamp(0.0, 1.0),
            trace_layout: None,
            upsample_layout: None,
            trace_pipeline: None,
            upsample_pipeline: None,
            view_set: None,
            passes: Vec::new(),
        }
    }
}

impl RenderFeature for Ssao {
    fn name(&self) -> &'static str {
        "ssao"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("post::ssao", include_str!("ssao.wesl"));

        let trace_layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "ssao trace",
            entries: &[BindingKind::Texture {
                sample: SampleKind::Depth,
                dimension: TextureDimension::D2,
            }],
        })?;
        let upsample_layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "ssao upsample",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Depth,
                    dimension: TextureDimension::D2,
                },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
            ],
        })?;

        let trace_shader = ctx.shaders.shader(
            ctx.device,
            "ssao trace",
            &Link::new("post::ssao")
                .feature("trace", true)
                .feature("upsample", false),
        )?;
        let upsample_shader = ctx.shaders.shader(
            ctx.device,
            "ssao upsample",
            &Link::new("post::ssao")
                .feature("trace", false)
                .feature("upsample", true),
        )?;

        let trace_pipeline = ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "ssao trace",
            shader: &trace_shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs_trace"),
            vertex_buffers: &[],
            targets: &[ColorTarget {
                format: Format::R8Unorm,
                blend: Blend::Replace,
            }],
            depth: None,
            primitive: Primitive {
                cull: render_core::gpu::Cull::None,
                ..Primitive::default()
            },
            sets: &[ctx.view_layout, &trace_layout],
            immediate_size: 8,
        })?;

        let upsample_pipeline = ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "ssao upsample",
            shader: &upsample_shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs_upsample"),
            vertex_buffers: &[],
            targets: &[ColorTarget {
                format: Format::R8Unorm,
                blend: Blend::Replace,
            }],
            depth: None,
            primitive: Primitive {
                cull: render_core::gpu::Cull::None,
                ..Primitive::default()
            },
            sets: &[ctx.view_layout, &upsample_layout],
            immediate_size: 8,
        })?;

        self.trace_layout = Some(trace_layout);
        self.upsample_layout = Some(upsample_layout);
        self.trace_pipeline = Some(trace_pipeline);
        self.upsample_pipeline = Some(upsample_pipeline);
        ctx.build_in(&[Phase::DepthHelpers]);
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.view_set = Some(ctx.view_set.clone());
        self.passes.clear();
        if self.strength <= 0.0 {
            return Ok(());
        }
        let mut occlusion = IndirectOcclusion::default();
        for (i, (view, vt)) in ctx
            .views
            .iter()
            .zip(ctx.view_targets)
            .take(MAX_OCCLUSION_VIEWS)
            .enumerate()
        {
            let (w, h) = view.render_size;
            let ao_half = graph.create_texture(TextureInfo::d2(
                "ssao half",
                w.div_ceil(2).max(1),
                h.div_ceil(2).max(1),
                Format::R8Unorm,
            ));
            let ao_full = graph.create_texture(TextureInfo::d2(
                "ssao full",
                w.max(1),
                h.max(1),
                Format::R8Unorm,
            ));
            let trace_idx = self.passes.len() as u32;
            self.passes.push(SsaoPass::Trace {
                view: i as u32,
                depth: vt.depth,
            });
            graph
                .render_pass("ssao trace", ctx.owner(trace_idx))
                .sample(vt.depth)
                .color(ao_half, Attach::Keep)
                .finish()?;

            let upsample_idx = self.passes.len() as u32;
            self.passes.push(SsaoPass::Upsample {
                view: i as u32,
                depth: vt.depth,
                ao: ao_half,
            });
            graph
                .render_pass("ssao upsample", ctx.owner(upsample_idx))
                .sample(vt.depth)
                .sample(ao_half)
                .color(ao_full, Attach::Keep)
                .finish()?;

            occlusion.views[i] = Some(ao_full);
        }
        graph.blackboard().insert(occlusion);
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let p = self.passes.get(pass as usize).ok_or("ssao: unknown pass")?;
        let view_set = self.view_set.as_ref().ok_or("ssao: not built")?;
        match *p {
            SsaoPass::Trace { view, depth } => {
                let layout = self.trace_layout.as_ref().ok_or("ssao: not registered")?;
                let pipeline = self.trace_pipeline.as_ref().ok_or("ssao: not registered")?;
                let set = ctx.binding_set(layout, [PassBinding::SampledTexture(depth)])?;
                let mut imm = [0u8; 8];
                imm[0..4].copy_from_slice(&view.to_le_bytes());
                imm[4..8].copy_from_slice(&self.strength.to_le_bytes());
                let rp = ctx.render()?;
                rp.set_pipeline(pipeline);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &set);
                rp.set_immediates(0, &imm);
                rp.draw(0..3, 0..1);
                Ok(())
            }
            SsaoPass::Upsample { view, depth, ao } => {
                let layout = self.upsample_layout.as_ref().ok_or("ssao: not registered")?;
                let pipeline = self.upsample_pipeline.as_ref().ok_or("ssao: not registered")?;
                let set = ctx.binding_set(
                    layout,
                    [
                        PassBinding::SampledTexture(depth),
                        PassBinding::SampledTexture(ao),
                    ],
                )?;
                let mut imm = [0u8; 8];
                imm[0..4].copy_from_slice(&view.to_le_bytes());
                imm[4..8].copy_from_slice(&self.strength.to_le_bytes());
                let rp = ctx.render()?;
                rp.set_pipeline(pipeline);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &set);
                rp.set_immediates(0, &imm);
                rp.draw(0..3, 0..1);
                Ok(())
            }
        }
    }
}
