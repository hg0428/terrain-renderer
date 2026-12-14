//! Tonemapping: the output stage that writes each view's HDR colour into its target.

use std::collections::HashMap;

use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, ColorTarget, Format, Primitive, RenderPipeline, RenderPipelineDesc, SampleKind,
    TextureDimension,
};
use render_core::graph::{Attach, FrameGraph, PassBinding, PassContext};
use render_core::shaders::color::tonemap::Operator;
use render_core::shaders::compose::Link;
use render_core::{BuildContext, FeatureError, Phase, PrepareContext, RegisterContext, RenderFeature, ViewId};

/// How a view's colour becomes display values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Display {
    /// The tone curve, or `None` to write the pre-exposed linear values unchanged (for float
    /// targets read by tools or sensors).
    pub operator: Option<Operator>,
    /// Contrast Adaptive Sharpening strength in `[0, 1]`. `0.0` disables sharpening.
    pub sharpen: f32,
    /// Display-linear contrast power (`1.0` = neutral).
    pub contrast: f32,
    /// Display-linear saturation multiplier (`1.0` = neutral).
    pub saturation: f32,
}

impl Default for Display {
    /// Khronos PBR Neutral: keeps base colours faithful up to its knee, which suits a physically
    /// based pipeline judged against photographs.
    fn default() -> Self {
        Display {
            operator: Some(Operator::KhronosPbrNeutral),
            sharpen: 0.0,
            contrast: 1.0,
            saturation: 1.0,
        }
    }
}

impl Display {
    /// Graded daylight preset using the ACES-fitted curve, sharpening, contrast and saturation.
    /// Use `Display::default()` to compare images without these grading adjustments.
    pub fn photographic() -> Self {
        Display {
            operator: Some(Operator::AcesFitted),
            sharpen: 0.55,
            contrast: 1.09,
            saturation: 1.28,
        }
    }
}

/// Pipelines are made per (target format, operator); `encode` follows from the format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    format: Format,
    operator: Option<Operator>,
}

/// The output feature: for every view, reads `ViewTargets::color` and writes the view's
/// viewport of its target (decision 0008 §5).
///
/// Targets in an sRGB format get linear values (the hardware encodes). 8-bit unorm targets
/// get sRGB-encoded values, which is what displays and PNGs expect. Float targets get the
/// tone-mapped linear values.
///
/// Every pipeline is made in `register` (decision 0005 §5): one per target format it serves
/// and display operator. A view whose target has another format is an error.
#[derive(Debug)]
pub struct Tonemap {
    /// Used by views without their own setting.
    pub default: Display,
    formats: Vec<Format>,
    per_view: HashMap<ViewId, Display>,
    layout: Option<BindingLayout>,
    pipelines: HashMap<Key, RenderPipeline>,
    /// This frame: the pipeline key and display grading per view.
    frame: Vec<(Key, Display)>,
    colors: Vec<render_core::graph::TextureRes>,
    viewports: Vec<render_core::Viewport>,
    view_set: Option<BindingSet>,
}

impl Tonemap {
    /// Serves targets of `formats` (typically the surface format, plus `Rgba8Unorm` for
    /// screenshots), with `default` for every view.
    pub fn new(formats: &[Format], default: Display) -> Self {
        Tonemap {
            default,
            formats: formats.to_vec(),
            per_view: HashMap::new(),
            layout: None,
            pipelines: HashMap::new(),
            frame: Vec::new(),
            colors: Vec::new(),
            viewports: Vec::new(),
            view_set: None,
        }
    }

    /// Sets one view's display, or `None` to use the default.
    pub fn set_view(&mut self, view: ViewId, display: Option<Display>) {
        match display {
            Some(d) => self.per_view.insert(view, d),
            None => self.per_view.remove(&view),
        };
    }

    fn link(key: Key) -> Link {
        let encode = matches!(key.format, Format::Rgba8Unorm | Format::Bgra8Unorm);
        let mut link = Link::new("post::tonemap").feature("encode", encode);
        for (flag, op) in [
            ("reinhard", Operator::ReinhardLuminance),
            ("aces", Operator::AcesFitted),
            ("neutral", Operator::KhronosPbrNeutral),
            ("boring", Operator::SomewhatBoringDisplayTransform),
            ("agx", Operator::Agx),
            ("exponential", Operator::Exponential),
        ] {
            link = link.feature(flag, key.operator == Some(op));
        }
        link
    }
}

impl RenderFeature for Tonemap {
    fn name(&self) -> &'static str {
        "tonemap"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("post::tonemap", include_str!("tonemap.wesl"));
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "tonemap",
            entries: &[BindingKind::Texture { sample: SampleKind::Float { filterable: false }, dimension: TextureDimension::D2 }],
        })?;
        self.pipelines.clear();
        let operators = std::iter::once(None).chain(Operator::ALL.into_iter().map(Some));
        for format in self.formats.clone() {
            for operator in operators.clone() {
                let key = Key { format, operator };
                let shader = ctx.shaders.shader(ctx.device, "tonemap", &Tonemap::link(key))?;
                let pipeline = ctx.device.create_render_pipeline(&RenderPipelineDesc {
                    label: "tonemap",
                    shader: &shader,
                    vertex_entry: "vs",
                    fragment_entry: Some("fs"),
                    vertex_buffers: &[],
                    targets: &[ColorTarget { format, blend: render_core::gpu::Blend::Replace }],
                    depth: None,
                    primitive: Primitive { cull: render_core::gpu::Cull::None, ..Primitive::default() },
                    sets: &[ctx.view_layout, &layout],
                    immediate_size: 16,
                })?;
                self.pipelines.insert(key, pipeline);
            }
        }
        self.layout = Some(layout);
        ctx.build_in(&[Phase::Output]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        self.frame.clear();
        for (i, view) in ctx.views.iter().enumerate() {
            let display = self.per_view.get(&view.id).copied().unwrap_or(self.default);
            let key = Key { format: view.format, operator: display.operator };
            if !self.pipelines.contains_key(&key) {
                return Err(format!("view {i}: its target is {:?}, which this Tonemap wasn't created for (Tonemap::new formats: {:?})", view.format, self.formats).into());
            }
            self.frame.push((key, display));
        }
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        self.view_set = Some(ctx.view_set.clone());
        for (i, (vt, &target)) in ctx.view_targets.iter().zip(ctx.targets).enumerate() {
            graph.render_pass("tonemap", ctx.owner(i as u32)).sample(vt.color).color(target, Attach::Keep).finish()?;
        }
        self.colors.clear();
        self.colors.extend(ctx.view_targets.iter().map(|vt| vt.color));
        self.viewports.clear();
        self.viewports.extend(ctx.views.iter().map(|v| v.viewport));
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let i = pass as usize;
        let (key, display) = self.frame.get(i).ok_or("tonemap: no such view")?;
        let pipeline = self.pipelines.get(key).ok_or("tonemap: pipeline missing")?;
        let layout = self.layout.as_ref().ok_or("tonemap: not registered")?;
        let set = ctx.binding_set(layout, [PassBinding::SampledTexture(self.colors[i])])?;
        let vp = self.viewports[i];
        let mut imm = [0u8; 16];
        imm[0..4].copy_from_slice(&pass.to_le_bytes());
        imm[4..8].copy_from_slice(&display.sharpen.clamp(0.0, 1.0).to_le_bytes());
        imm[8..12].copy_from_slice(&display.contrast.max(0.1).to_le_bytes());
        imm[12..16].copy_from_slice(&display.saturation.max(0.0).to_le_bytes());
        let rp = ctx.render()?;
        rp.set_viewport(vp.x as f32, vp.y as f32, vp.width as f32, vp.height as f32);
        rp.set_scissor(vp.x, vp.y, vp.width, vp.height);
        rp.set_pipeline(pipeline);
        rp.set_binding_set(1, self.view_set.as_ref().ok_or("tonemap: not built")?);
        rp.set_binding_set(2, &set);
        rp.set_immediates(0, &imm);
        rp.draw(0..3, 0..1);
        Ok(())
    }
}
