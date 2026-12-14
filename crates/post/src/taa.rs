//! Temporal anti-aliasing (TAA): resolves sub-pixel jittered HDR colour using motion vectors
//! and a per-view `FrameGraph` history pair (`Phase::Post`).

use render_core::gpu::{
    AddressMode, Binding, BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend,
    ColorTarget, Filter, Primitive, RenderPipeline, RenderPipelineDesc, SampleKind, SamplerDesc,
    TextureDimension,
};
use render_core::graph::{
    Attach, FrameGraph, PassBinding, PassContext, PersistentKey, TextureAccess, TextureInfo,
    TextureRes,
};
use render_core::shaders::compose::Link;
use render_core::{
    BuildContext, FeatureError, Phase, RegisterContext, RenderFeature, ViewTargets,
};

const HISTORY_KEY: PersistentKey = PersistentKey("post::taa::history");

#[derive(Clone, Copy)]
enum TaaPass {
    Resolve {
        view: u32,
        color: TextureRes,
        depth: TextureRes,
        motion: TextureRes,
        hist_prev: TextureRes,
        hist_valid: bool,
    },
    Copy {
        src: TextureRes,
        dst: TextureRes,
    },
}

/// Temporal anti-aliasing feature running in [`Phase::Post`].
///
/// Reads each view's HDR colour, depth and motion targets together with the previous frame's
/// resolved history, writes the new resolved frame to history, and copies it back to
/// `ViewTargets::color` for downstream post passes (bloom, tonemap).
pub struct Taa {
    layout: Option<BindingLayout>,
    sampler_set: Option<BindingSet>,
    pipeline: Option<RenderPipeline>,
    view_set: Option<BindingSet>,
    passes: Vec<TaaPass>,
}

impl Default for Taa {
    fn default() -> Self {
        Self::new()
    }
}

impl Taa {
    /// Creates a new temporal anti-aliasing feature.
    pub fn new() -> Self {
        Self {
            layout: None,
            sampler_set: None,
            pipeline: None,
            view_set: None,
            passes: Vec::new(),
        }
    }
}

impl RenderFeature for Taa {
    fn name(&self) -> &'static str {
        "taa"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("post::taa", include_str!("taa.wesl"));
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "taa",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
                BindingKind::Texture {
                    sample: SampleKind::Depth,
                    dimension: TextureDimension::D2,
                },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D2,
                },
            ],
        })?;
        let sampler_layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "taa sampler",
            entries: &[BindingKind::Sampler { filtering: true }],
        })?;
        let sampler = ctx.device.create_sampler(&SamplerDesc {
            label: "taa linear",
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Filter::Nearest,
            address: AddressMode::Clamp,
            anisotropy: 1,
        })?;
        let sampler_set = ctx
            .device
            .create_binding_set(&sampler_layout, &[Binding::Sampler(&sampler)])?;
        let shader = ctx.shaders.shader(ctx.device, "taa", &Link::new("post::taa"))?;
        let pipeline = ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "taa",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[ColorTarget {
                format: ViewTargets::COLOR,
                blend: Blend::Replace,
            }],
            depth: None,
            primitive: Primitive {
                cull: render_core::gpu::Cull::None,
                ..Primitive::default()
            },
            sets: &[ctx.view_layout, &layout, &sampler_layout],
            immediate_size: 8,
        })?;
        self.layout = Some(layout);
        self.sampler_set = Some(sampler_set);
        self.pipeline = Some(pipeline);
        ctx.build_in(&[Phase::Post]);
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.view_set = Some(ctx.view_set.clone());
        self.passes.clear();
        for (i, (view, vt)) in ctx.views.iter().zip(ctx.view_targets).enumerate() {
            let (w, h) = view.render_size;
            let mut hist_info = TextureInfo::d2("taa history", w, h, ViewTargets::COLOR);
            hist_info.usage = render_core::gpu::TextureUsage::SAMPLED
                | render_core::gpu::TextureUsage::RENDER_TARGET
                | render_core::gpu::TextureUsage::COPY_SRC;
            let hist = graph.history_texture(HISTORY_KEY, view.scope(), hist_info);
            let resolve_idx = self.passes.len() as u32;
            self.passes.push(TaaPass::Resolve {
                view: i as u32,
                color: vt.color,
                depth: vt.depth,
                motion: vt.motion,
                hist_prev: hist.prev,
                hist_valid: hist.prev_valid,
            });
            graph
                .render_pass("taa resolve", ctx.owner(resolve_idx))
                .sample(vt.color)
                .sample(vt.depth)
                .sample(vt.motion)
                .sample(hist.prev)
                .color(hist.next, Attach::Keep)
                .finish()?;

            let copy_idx = self.passes.len() as u32;
            self.passes.push(TaaPass::Copy {
                src: hist.next,
                dst: vt.color,
            });
            graph
                .transfer_pass("taa copy", ctx.owner(copy_idx))
                .texture(hist.next, TextureAccess::CopySrc)
                .texture(vt.color, TextureAccess::CopyDst)
                .finish()?;
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let p = self.passes.get(pass as usize).ok_or("taa: unknown pass")?;
        match *p {
            TaaPass::Resolve {
                view,
                color,
                depth,
                motion,
                hist_prev,
                hist_valid,
            } => {
                let layout = self.layout.as_ref().ok_or("taa: not registered")?;
                let sampler_set = self.sampler_set.as_ref().ok_or("taa: not registered")?;
                let pipeline = self.pipeline.as_ref().ok_or("taa: not registered")?;
                let view_set = self.view_set.as_ref().ok_or("taa: not built")?;
                let set = ctx.binding_set(
                    layout,
                    [
                        PassBinding::SampledTexture(color),
                        PassBinding::SampledTexture(depth),
                        PassBinding::SampledTexture(motion),
                        PassBinding::SampledTexture(hist_prev),
                    ],
                )?;
                let mut imm = [0u8; 8];
                imm[0..4].copy_from_slice(&view.to_le_bytes());
                imm[4..8].copy_from_slice(&(u32::from(hist_valid)).to_le_bytes());
                let rp = ctx.render()?;
                rp.set_pipeline(pipeline);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &set);
                rp.set_binding_set(3, sampler_set);
                rp.set_immediates(0, &imm);
                rp.draw(0..3, 0..1);
                Ok(())
            }
            TaaPass::Copy { src, dst } => {
                let src_tex = ctx.texture(src)?;
                let dst_tex = ctx.texture(dst)?;
                ctx.encoder()?.copy_texture(src_tex, dst_tex)?;
                Ok(())
            }
        }
    }
}
