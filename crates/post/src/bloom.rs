//! Dual-filter HDR bloom running in [`Phase::Post`].
//!
//! Uses a 5-level Jimenez 13-tap downsample pyramid (with Karis firefly suppression and soft-knee
//! threshold on mip 0) and a 9-tap tent upsample chain blended additively into `ViewTargets::color`.

use render_core::gpu::{
    AddressMode, Binding, BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend,
    ColorTarget, Filter, Primitive, RenderPipeline, RenderPipelineDesc, SampleKind, SamplerDesc,
    TextureDimension,
};
use render_core::graph::{Attach, FrameGraph, PassBinding, PassContext, TextureInfo, TextureRes};
use render_core::shaders::compose::Link;
use render_core::{
    BuildContext, FeatureError, Phase, RegisterContext, RenderFeature, ViewTargets,
};

const MIP_COUNT: usize = 4;

/// Tuning parameters for [`Bloom`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomSettings {
    /// Additive blend weight into the HDR colour buffer. Keep subtle (`0.02–0.05`) for
    /// photographic daylight scenes.
    pub intensity: f32,
    /// Pre-exposed HDR luminance threshold where bloom begins.
    pub threshold: f32,
    /// Soft knee width around `threshold`.
    pub knee: f32,
    /// Tent filter radius in source texels during upsampling.
    pub filter_radius: f32,
}

impl Default for BloomSettings {
    fn default() -> Self {
        Self {
            intensity: 0.032,
            threshold: 1.0,
            knee: 0.5,
            filter_radius: 1.0,
        }
    }
}

#[derive(Clone, Copy)]
enum BloomKind {
    Prefilter,
    Downsample,
    Upsample,
}

#[derive(Clone, Copy)]
struct BloomPass {
    kind: BloomKind,
    src: TextureRes,
    immediates: [f32; 4],
}

/// Dual-filter HDR bloom feature running in [`Phase::Post`].
pub struct Bloom {
    /// Active bloom settings.
    pub settings: BloomSettings,
    layout: Option<BindingLayout>,
    sampler_set: Option<BindingSet>,
    prefilter_pipeline: Option<RenderPipeline>,
    downsample_pipeline: Option<RenderPipeline>,
    upsample_pipeline: Option<RenderPipeline>,
    view_set: Option<BindingSet>,
    passes: Vec<BloomPass>,
}

impl Default for Bloom {
    fn default() -> Self {
        Self::new(BloomSettings::default())
    }
}

impl Bloom {
    /// Creates a bloom feature with the given settings.
    pub fn new(settings: BloomSettings) -> Self {
        Self {
            settings,
            layout: None,
            sampler_set: None,
            prefilter_pipeline: None,
            downsample_pipeline: None,
            upsample_pipeline: None,
            view_set: None,
            passes: Vec::new(),
        }
    }
}

impl RenderFeature for Bloom {
    fn name(&self) -> &'static str {
        "bloom"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("post::bloom", include_str!("bloom.wesl"));

        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "bloom",
            entries: &[BindingKind::Texture {
                sample: SampleKind::Float { filterable: true },
                dimension: TextureDimension::D2,
            }],
        })?;
        let sampler_layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "bloom sampler",
            entries: &[BindingKind::Sampler { filtering: true }],
        })?;
        let sampler = ctx.device.create_sampler(&SamplerDesc {
            label: "bloom linear",
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Filter::Nearest,
            address: AddressMode::Clamp,
            anisotropy: 1,
        })?;
        let sampler_set = ctx
            .device
            .create_binding_set(&sampler_layout, &[Binding::Sampler(&sampler)])?;

        let make_pipeline = |ctx: &mut RegisterContext,
                             label: &'static str,
                             flag: &'static str,
                             entry: &'static str,
                             blend: Blend|
         -> Result<RenderPipeline, FeatureError> {
            let link = Link::new("post::bloom")
                .feature("prefilter", flag == "prefilter")
                .feature("downsample", flag == "downsample")
                .feature("upsample", flag == "upsample");
            let shader = ctx.shaders.shader(ctx.device, label, &link)?;
            Ok(ctx.device.create_render_pipeline(&RenderPipelineDesc {
                label,
                shader: &shader,
                vertex_entry: "vs",
                fragment_entry: Some(entry),
                vertex_buffers: &[],
                targets: &[ColorTarget {
                    format: ViewTargets::COLOR,
                    blend,
                }],
                depth: None,
                primitive: Primitive {
                    cull: render_core::gpu::Cull::None,
                    ..Primitive::default()
                },
                sets: &[ctx.view_layout, &layout, &sampler_layout],
                immediate_size: 16,
            })?)
        };

        self.prefilter_pipeline = Some(make_pipeline(
            ctx,
            "bloom prefilter",
            "prefilter",
            "fs_prefilter",
            Blend::Replace,
        )?);
        self.downsample_pipeline = Some(make_pipeline(
            ctx,
            "bloom downsample",
            "downsample",
            "fs_downsample",
            Blend::Replace,
        )?);
        self.upsample_pipeline = Some(make_pipeline(
            ctx,
            "bloom upsample",
            "upsample",
            "fs_upsample",
            Blend::Additive,
        )?);
        self.layout = Some(layout);
        self.sampler_set = Some(sampler_set);
        ctx.build_in(&[Phase::Post]);
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.view_set = Some(ctx.view_set.clone());
        self.passes.clear();
        if self.settings.intensity <= 0.0 {
            return Ok(());
        }
        for (view, vt) in ctx.views.iter().zip(ctx.view_targets) {
            let (mut w, mut h) = view.render_size;
            let mut mips = Vec::with_capacity(MIP_COUNT);
            let mut dims = Vec::with_capacity(MIP_COUNT);
            for level in 0..MIP_COUNT {
                w = (w / 2).max(1);
                h = (h / 2).max(1);
                let label = match level {
                    0 => "bloom mip 0",
                    1 => "bloom mip 1",
                    2 => "bloom mip 2",
                    3 => "bloom mip 3",
                    _ => "bloom mip 4",
                };
                mips.push(graph.create_texture(TextureInfo::d2(label, w, h, ViewTargets::COLOR)));
                dims.push((w, h));
            }

            // Downsample chain: full -> mip 0 -> ... -> mip N-1.
            let mut prev_tex = vt.color;
            let mut prev_dim = view.render_size;
            for level in 0..MIP_COUNT {
                let kind = if level == 0 {
                    BloomKind::Prefilter
                } else {
                    BloomKind::Downsample
                };
                let idx = self.passes.len() as u32;
                self.passes.push(BloomPass {
                    kind,
                    src: prev_tex,
                    immediates: [
                        1.0 / prev_dim.0.max(1) as f32,
                        1.0 / prev_dim.1.max(1) as f32,
                        self.settings.threshold,
                        self.settings.knee,
                    ],
                });
                let name = if level == 0 {
                    "bloom prefilter"
                } else {
                    "bloom downsample"
                };
                graph
                    .render_pass(name, ctx.owner(idx))
                    .sample(prev_tex)
                    .color(mips[level], Attach::Keep)
                    .finish()?;
                prev_tex = mips[level];
                prev_dim = dims[level];
            }

            // Upsample chain: mip N-1 -> ... -> mip 0 -> full HDR colour.
            for level in (1..MIP_COUNT).rev() {
                let idx = self.passes.len() as u32;
                self.passes.push(BloomPass {
                    kind: BloomKind::Upsample,
                    src: mips[level],
                    immediates: [
                        1.0 / dims[level].0.max(1) as f32,
                        1.0 / dims[level].1.max(1) as f32,
                        self.settings.filter_radius,
                        1.0,
                    ],
                });
                graph
                    .render_pass("bloom upsample", ctx.owner(idx))
                    .sample(mips[level])
                    .color(mips[level - 1], Attach::Keep)
                    .finish()?;
            }

            let idx = self.passes.len() as u32;
            self.passes.push(BloomPass {
                kind: BloomKind::Upsample,
                src: mips[0],
                immediates: [
                    1.0 / dims[0].0.max(1) as f32,
                    1.0 / dims[0].1.max(1) as f32,
                    self.settings.filter_radius,
                    self.settings.intensity,
                ],
            });
            graph
                .render_pass("bloom composite", ctx.owner(idx))
                .sample(mips[0])
                .color(vt.color, Attach::Keep)
                .finish()?;
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let p = self.passes.get(pass as usize).ok_or("bloom: unknown pass")?;
        let layout = self.layout.as_ref().ok_or("bloom: not registered")?;
        let sampler_set = self.sampler_set.as_ref().ok_or("bloom: not registered")?;
        let pipeline = match p.kind {
            BloomKind::Prefilter => self.prefilter_pipeline.as_ref(),
            BloomKind::Downsample => self.downsample_pipeline.as_ref(),
            BloomKind::Upsample => self.upsample_pipeline.as_ref(),
        }
        .ok_or("bloom: not registered")?;
        let view_set = self.view_set.as_ref().ok_or("bloom: not built")?;
        let set = ctx.binding_set(layout, [PassBinding::SampledTexture(p.src)])?;
        let rp = ctx.render()?;
        rp.set_pipeline(pipeline);
        rp.set_binding_set(1, view_set);
        rp.set_binding_set(2, &set);
        rp.set_binding_set(3, sampler_set);
        rp.set_immediates(0, bytemuck::bytes_of(&p.immediates));
        rp.draw(0..3, 0..1);
        Ok(())
    }
}
