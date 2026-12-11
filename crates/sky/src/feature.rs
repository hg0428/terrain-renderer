//! The [`Sky`] render feature.

use bytemuck::{Pod, Zeroable, bytes_of};
use lighting::{AtmosphereAmbient, GROUP2_ENTRIES, LightingFrame};
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend, ColorTarget, ComputePipeline,
    ComputePipelineDesc, Format, Primitive, RenderPipeline, RenderPipelineDesc, SampleKind,
    StorageAccess, TextureDimension,
};
use render_core::graph::{
    Attach, BufferAccess, FrameGraph, PassBinding, PassContext, TextureAccess, TextureInfo,
    TextureRes,
};
use render_core::shaders::compose::Link;
use render_core::{BuildContext, FeatureError, Phase, RegisterContext, RenderFeature, ViewTargets};

/// Sky-view table size: azimuth × nonlinear shell-zenith rows. This is higher than Hillaire's
/// ground-only 192×108 because the same table must also resolve the thin orbital limb; the
/// adaptive zenith map and fourth-root luminance encoding make that affordable.
const SKY_VIEW_SIZE: (u32, u32) = (384, 216);
/// Screen-space aerial volume in pixels across the view, independent of output resolution.
/// Horizontal variation is smoother than vertical/horizon variation, so the volume is anisotropic.
/// 96 expm1-spaced slices resolve both close ground-clamped paths and long grazing paths.
const AERIAL_SIZE: (u32, u32) = (48, 128);
const AERIAL_SLICES: u32 = 96;
/// Fibonacci directions for the atmosphere's band-2 SH. Order 2 does not need more.
const SH_DIRECTIONS: u32 = 128;

/// The largest marching count the feature accepts. This is a guard against accidental
/// frame-time explosions, not a quality target: production defaults are far below it.
pub const MAX_RAYMARCH_STEPS: u32 = 1024;

/// Quality settings of [`Sky`].
///
/// The counts are midpoint samples of `lighting::atmosphere::atmosphere_raymarch` inside the
/// sky-view table and the aerial volume, per transmitted directional light. They are baked once
/// per frame, not per pixel. Changing them never recompiles a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkySettings {
    /// Samples along each sky-view texel. 32 is the production baseline the conformance suite
    /// measures; fewer steps are a debugging lever.
    pub background_steps: u32,
    /// Midpoint samples in one aerial-volume slice interval. Intervals are short by design,
    /// so 2 is the production baseline; far larger counts mostly waste time.
    pub aerial_steps: u32,
}

impl Default for SkySettings {
    fn default() -> Self {
        SkySettings {
            background_steps: 32,
            aerial_steps: 2,
        }
    }
}

impl SkySettings {
    fn validate(self) -> Result<(), FeatureError> {
        for (name, steps) in [
            ("background_steps", self.background_steps),
            ("aerial_steps", self.aerial_steps),
        ] {
            if steps == 0 || steps > MAX_RAYMARCH_STEPS {
                return Err(format!(
                    "sky: {name} must be in 1..={MAX_RAYMARCH_STEPS}, got {steps}"
                )
                .into());
            }
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SkyDraw {
    view: u32,
    slices: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SkyBakeParams {
    view_count: u32,
    steps: u32,
    slices: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ShParams {
    view: u32,
    slot: u32,
    sampler: u32,
    dirs: u32,
}

const _: () = assert!(size_of::<SkyDraw>() == 8);
const _: () = assert!(size_of::<SkyBakeParams>() == 12);
const _: () = assert!(size_of::<ShParams>() == 16);

#[derive(Debug)]
struct Gpu {
    copy_layout: BindingLayout,
    input_layout: BindingLayout,
    lighting_layout: BindingLayout,
    sky_bake_layout: BindingLayout,
    aerial_bake_layout: BindingLayout,
    sh_layout: BindingLayout,
    empty_set: BindingSet,
    copy: RenderPipeline,
    composite: RenderPipeline,
    sky_view: ComputePipeline,
    aerial: ComputePipeline,
    project: ComputePipeline,
}

#[derive(Clone, Copy, Debug)]
struct SkyTables {
    sky_light: TextureRes,
    sky_trans: TextureRes,
    aerial_light: TextureRes,
    aerial_trans: TextureRes,
    views: u32,
}

#[derive(Clone, Copy, Debug)]
enum SkyPass {
    SkyView {
        light: TextureRes,
        trans: TextureRes,
    },
    Aerial {
        light: TextureRes,
        trans: TextureRes,
    },
    Ambient {
        sky: TextureRes,
        atmospheres: render_core::graph::BufferRes,
        environments: render_core::graph::BufferRes,
        view: u32,
        slot: u32,
        sampler: u32,
    },
    Copy {
        source: TextureRes,
        motion: TextureRes,
    },
    Composite {
        view: u32,
        input: TextureRes,
        depth: TextureRes,
        motion: TextureRes,
        tables: SkyTables,
    },
}

/// Atmosphere-driven sky background and aerial perspective.
///
/// Add [`lighting::Lighting`] before or after this feature (phase order, not registration order,
/// supplies its blackboard data), then add `Sky`. Every view using this feature also needs an
/// opaque-phase writer of the standard colour and depth targets; terrain, meshes and Explorer's
/// fixtures all provide one. That is the same standard-target ownership rule the output passes
/// already rely on: the first writer clears the targets, while later screen-space passes read
/// defined contents.
///
/// Register Lighting before Sky. In Upload the feature bakes the sky-view table, the aerial
/// volume and, for each [`lighting::Radiance::Atmosphere`] environment, that environment's
/// band-2 SH (no sun disc). In Sky it copies the opaque colour and motion, then composites.
/// Surface motion passes through; sky pixels reproject their ray at infinity. The composite
/// draws the sun discs. Same-frame skylight needs Lighting registered first, so the SH write
/// happens in Upload before opaque reads it.
#[derive(Debug)]
pub struct Sky {
    settings: SkySettings,
    gpu: Option<Gpu>,
    lighting: Option<LightingFrame>,
    view_set: Option<BindingSet>,
    tables: Option<SkyTables>,
    passes: Vec<SkyPass>,
}

impl Default for Sky {
    fn default() -> Self {
        Self::new()
    }
}

impl Sky {
    /// A feature with production-default quality.
    pub fn new() -> Self {
        Sky {
            settings: SkySettings::default(),
            gpu: None,
            lighting: None,
            view_set: None,
            tables: None,
            passes: Vec::new(),
        }
    }

    /// The current quality settings.
    pub fn settings(&self) -> SkySettings {
        self.settings
    }

    /// Changes quality settings. Validation happens in `prepare`, so an invalid value fails the
    /// frame with a clear feature error instead of being clamped into a different renderer.
    pub fn set_settings(&mut self, settings: SkySettings) {
        self.settings = settings;
    }

    fn append_pass(&mut self, pass: SkyPass, ctx: &BuildContext) -> render_core::graph::PassOwner {
        let owner = ctx.owner(self.passes.len() as u32);
        self.passes.push(pass);
        owner
    }

    /// Sky-view table, aerial volume, and one SH write per atmosphere environment.
    fn declare_bakes(
        &mut self,
        graph: &mut FrameGraph,
        ctx: &BuildContext,
        lighting: LightingFrame,
    ) -> Result<(), FeatureError> {
        let views = ctx.views.len() as u32;
        if views == 0 {
            self.tables = None;
            return Ok(());
        }
        let sky_light = graph.create_texture(
            TextureInfo::d2(
                "sky view",
                SKY_VIEW_SIZE.0,
                SKY_VIEW_SIZE.1,
                Format::Rgba16Float,
            )
            .array(views),
        );
        let sky_trans = graph.create_texture(
            TextureInfo::d2(
                "sky view transmittance",
                SKY_VIEW_SIZE.0,
                SKY_VIEW_SIZE.1,
                Format::Rgba16Float,
            )
            .array(views),
        );
        let aerial_layers = views * AERIAL_SLICES;
        let aerial_light = graph.create_texture(
            TextureInfo::d2(
                "sky aerial",
                AERIAL_SIZE.0,
                AERIAL_SIZE.1,
                Format::Rgba16Float,
            )
            .array(aerial_layers),
        );
        let aerial_trans = graph.create_texture(
            TextureInfo::d2(
                "sky aerial transmittance",
                AERIAL_SIZE.0,
                AERIAL_SIZE.1,
                Format::Rgba16Float,
            )
            .array(aerial_layers),
        );
        self.tables = Some(SkyTables {
            sky_light,
            sky_trans,
            aerial_light,
            aerial_trans,
            views,
        });

        let owner = self.append_pass(
            SkyPass::SkyView {
                light: sky_light,
                trans: sky_trans,
            },
            ctx,
        );
        lighting
            .declare(
                graph
                    .compute_pass("sky view", owner)
                    .texture(sky_light, TextureAccess::StorageWrite)
                    .texture(sky_trans, TextureAccess::StorageWrite),
            )
            .finish()?;
        let owner = self.append_pass(
            SkyPass::Aerial {
                light: aerial_light,
                trans: aerial_trans,
            },
            ctx,
        );
        lighting
            .declare(
                graph
                    .compute_pass("sky aerial", owner)
                    .texture(aerial_light, TextureAccess::StorageWrite)
                    .texture(aerial_trans, TextureAccess::StorageWrite),
            )
            .finish()?;

        let ambient = graph
            .blackboard()
            .get::<AtmosphereAmbient>()
            .unwrap_or_default();
        for i in 0..ambient.count as usize {
            let (slot, view) = ambient.entries[i];
            if view >= views {
                continue;
            }
            let owner = self.append_pass(
                SkyPass::Ambient {
                    sky: sky_light,
                    atmospheres: lighting.atmospheres,
                    environments: lighting.environments,
                    view,
                    slot,
                    sampler: ambient.sampler,
                },
                ctx,
            );
            graph
                .compute_pass("sky ambient", owner)
                .sample(sky_light)
                .buffer(lighting.atmospheres, BufferAccess::StorageRead)
                .buffer(lighting.environments, BufferAccess::StorageWrite)
                .finish()?;
        }
        Ok(())
    }

    fn dispatch_bake(
        &self,
        ctx: &mut PassContext,
        gpu: &Gpu,
        view_set: &BindingSet,
        lighting: LightingFrame,
        pipeline: &ComputePipeline,
        layout: &BindingLayout,
        light: TextureRes,
        trans: TextureRes,
        steps: u32,
        size: (u32, u32),
        _aerial: bool,
    ) -> Result<(), FeatureError> {
        let views = self.tables.map(|t| t.views).unwrap_or(0);
        let params = SkyBakeParams {
            view_count: views,
            steps,
            slices: AERIAL_SLICES,
        };
        let set = ctx.binding_set(
            layout,
            [
                PassBinding::StorageTexture(light),
                PassBinding::StorageTexture(trans),
            ],
        )?;
        let lighting_set = ctx.binding_set(&gpu.lighting_layout, lighting.bindings())?;
        let cp = ctx.compute()?;
        cp.set_pipeline(pipeline);
        cp.set_binding_set(1, view_set);
        cp.set_binding_set(2, &lighting_set);
        cp.set_binding_set(3, &set);
        cp.set_immediates(0, bytes_of(&params));
        let z = views;
        cp.dispatch(size.0.div_ceil(8), size.1.div_ceil(8), z.max(1));
        Ok(())
    }
}

impl RenderFeature for Sky {
    fn name(&self) -> &'static str {
        "sky"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders
            .add("lighting::lights", lighting::gpu::LIGHTS_WGSL);
        ctx.shaders
            .add("lighting::atmosphere", lighting::gpu::ATMOSPHERE_WGSL);
        ctx.shaders.add("sky::map", include_str!("sky_map.wesl"));
        ctx.shaders.add("sky::bake", include_str!("sky_bake.wesl"));
        ctx.shaders.add("sky::sh", include_str!("sky_sh.wesl"));
        ctx.shaders.add("sky::copy", include_str!("copy.wesl"));
        ctx.shaders.add("sky::sky", include_str!("sky.wesl"));

        let device = ctx.device;
        let colour = BindingKind::Texture {
            sample: SampleKind::Float { filterable: false },
            dimension: TextureDimension::D2,
        };
        let depth = BindingKind::Texture {
            sample: SampleKind::Depth,
            dimension: TextureDimension::D2,
        };
        let lut = BindingKind::Texture {
            sample: SampleKind::Float { filterable: true },
            dimension: TextureDimension::D2Array,
        };
        let storage = BindingKind::StorageTexture {
            format: Format::Rgba16Float,
            access: StorageAccess::WriteOnly,
            dimension: TextureDimension::D2Array,
        };
        let copy_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "sky copy input",
            entries: &[colour, colour],
        })?;
        let input_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "sky composite input",
            entries: &[colour, depth, colour, lut, lut, lut, lut],
        })?;
        let sky_bake_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "sky view bake",
            entries: &[storage, storage],
        })?;
        let aerial_bake_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "sky aerial bake",
            entries: &[storage, storage],
        })?;
        let sh_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "sky ambient",
            entries: &[
                lut,
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
            ],
        })?;
        let lighting_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "sky lighting",
            entries: &GROUP2_ENTRIES,
        })?;
        let empty_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "sky empty",
            entries: &[],
        })?;
        let empty_set = device.create_binding_set(&empty_layout, &[])?;

        let copy_shader = ctx
            .shaders
            .shader(device, "sky copy", &Link::new("sky::copy"))?;
        let copy = device.create_render_pipeline(&RenderPipelineDesc {
            label: "sky copy",
            shader: &copy_shader,
            vertex_entry: "copy_vs",
            fragment_entry: Some("copy_fs"),
            vertex_buffers: &[],
            targets: &[
                ColorTarget {
                    format: ViewTargets::COLOR,
                    blend: Blend::Replace,
                },
                ColorTarget {
                    format: ViewTargets::MOTION,
                    blend: Blend::Replace,
                },
            ],
            depth: None,
            primitive: Primitive {
                cull: render_core::gpu::Cull::None,
                ..Primitive::default()
            },
            sets: &[ctx.view_layout, &empty_layout, &copy_layout],
            immediate_size: 0,
        })?;

        let shader = ctx.shaders.shader(device, "sky", &Link::new("sky::sky"))?;
        let composite = device.create_render_pipeline(&RenderPipelineDesc {
            label: "sky composite",
            shader: &shader,
            vertex_entry: "sky_vs",
            fragment_entry: Some("sky_fs"),
            vertex_buffers: &[],
            targets: &[
                ColorTarget {
                    format: ViewTargets::COLOR,
                    blend: Blend::Replace,
                },
                ColorTarget {
                    format: ViewTargets::MOTION,
                    blend: Blend::Replace,
                },
            ],
            depth: None,
            primitive: Primitive {
                cull: render_core::gpu::Cull::None,
                ..Primitive::default()
            },
            sets: &[ctx.view_layout, &lighting_layout, &input_layout],
            immediate_size: std::mem::size_of::<SkyDraw>() as u32,
        })?;
        let bake_shader = ctx
            .shaders
            .shader(device, "sky bake", &Link::new("sky::bake"))?;
        let sky_view = device.create_compute_pipeline(&ComputePipelineDesc {
            label: "sky view",
            shader: &bake_shader,
            entry: "sky_view",
            sets: &[ctx.view_layout, &lighting_layout, &sky_bake_layout],
            immediate_size: size_of::<SkyBakeParams>() as u32,
        })?;
        let aerial = device.create_compute_pipeline(&ComputePipelineDesc {
            label: "sky aerial",
            shader: &bake_shader,
            entry: "aerial",
            sets: &[ctx.view_layout, &lighting_layout, &aerial_bake_layout],
            immediate_size: size_of::<SkyBakeParams>() as u32,
        })?;
        let sh_shader = ctx
            .shaders
            .shader(device, "sky ambient", &Link::new("sky::sh"))?;
        let project = device.create_compute_pipeline(&ComputePipelineDesc {
            label: "sky ambient",
            shader: &sh_shader,
            entry: "project_sky",
            sets: &[&sh_layout],
            immediate_size: size_of::<ShParams>() as u32,
        })?;
        self.gpu = Some(Gpu {
            copy_layout,
            input_layout,
            lighting_layout,
            sky_bake_layout,
            aerial_bake_layout,
            sh_layout,
            empty_set,
            copy,
            composite,
            sky_view,
            aerial,
            project,
        });
        ctx.build_in(&[Phase::Upload, Phase::Sky]);
        Ok(())
    }

    fn prepare(&mut self, _: &mut render_core::PrepareContext) -> Result<(), FeatureError> {
        self.settings.validate()
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        if ctx.phase == Phase::Upload {
            self.passes.clear();
            self.tables = None;
            self.view_set = Some(ctx.view_set.clone());
            if let Some(lighting) = graph.blackboard().get::<LightingFrame>() {
                self.lighting = Some(lighting);
                self.declare_bakes(graph, ctx, lighting)?;
            }
            return Ok(());
        }
        if ctx.phase != Phase::Sky {
            return Ok(());
        }
        self.view_set = Some(ctx.view_set.clone());
        if self.tables.is_none() {
            let lighting = graph
                .blackboard()
                .get::<LightingFrame>()
                .ok_or("sky needs the Lighting feature")?;
            self.lighting = Some(lighting);
            self.declare_bakes(graph, ctx, lighting)?;
        }
        let lighting = self.lighting.ok_or("sky needs the Lighting feature")?;
        let Some(tables) = self.tables else {
            return Ok(());
        };
        for (view, target) in ctx.view_targets.iter().enumerate() {
            let (width, height) = ctx.views[view].render_size;
            let input = graph.create_texture(TextureInfo::d2(
                "sky opaque input",
                width,
                height,
                ViewTargets::COLOR,
            ));
            let motion = graph.create_texture(TextureInfo::d2(
                "sky motion input",
                width,
                height,
                ViewTargets::MOTION,
            ));

            let owner = self.append_pass(
                SkyPass::Copy {
                    source: target.color,
                    motion: target.motion,
                },
                ctx,
            );
            graph
                .render_pass("sky opaque input copy", owner)
                .sample(target.color)
                .sample(target.motion)
                .color(input, Attach::Clear([0.0; 4]))
                .color(motion, Attach::Clear([0.0; 4]))
                .finish()?;

            let owner = self.append_pass(
                SkyPass::Composite {
                    view: view as u32,
                    input,
                    depth: target.depth,
                    motion,
                    tables,
                },
                ctx,
            );
            let pass = graph
                .render_pass("sky atmosphere composite", owner)
                .sample(input)
                .sample(target.depth)
                .sample(motion)
                .sample(tables.sky_light)
                .sample(tables.sky_trans)
                .sample(tables.aerial_light)
                .sample(tables.aerial_trans)
                .color(target.color, Attach::Keep)
                .color(target.motion, Attach::Keep);
            lighting.declare(pass).finish()?;
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("sky: not registered")?;
        let pass_kind = *self.passes.get(pass as usize).ok_or("sky: unknown pass")?;
        let view_set = self.view_set.as_ref().ok_or("sky: not built")?;
        let lighting = self.lighting.ok_or("sky needs the Lighting feature")?;
        match pass_kind {
            SkyPass::SkyView { light, trans } => {
                self.dispatch_bake(
                    ctx,
                    gpu,
                    view_set,
                    lighting,
                    &gpu.sky_view,
                    &gpu.sky_bake_layout,
                    light,
                    trans,
                    self.settings.background_steps,
                    SKY_VIEW_SIZE,
                    false,
                )?;
            }
            SkyPass::Aerial { light, trans } => {
                self.dispatch_bake(
                    ctx,
                    gpu,
                    view_set,
                    lighting,
                    &gpu.aerial,
                    &gpu.aerial_bake_layout,
                    light,
                    trans,
                    self.settings.aerial_steps,
                    AERIAL_SIZE,
                    true,
                )?;
            }
            SkyPass::Ambient {
                sky,
                atmospheres,
                environments,
                view,
                slot,
                sampler,
            } => {
                let set = ctx.binding_set(
                    &gpu.sh_layout,
                    [
                        PassBinding::SampledTexture(sky),
                        PassBinding::Buffer(atmospheres),
                        PassBinding::Buffer(environments),
                    ],
                )?;
                let params = ShParams {
                    view,
                    slot,
                    sampler,
                    dirs: SH_DIRECTIONS,
                };
                let cp = ctx.compute()?;
                cp.set_pipeline(&gpu.project);
                cp.set_binding_set(1, &set);
                cp.set_immediates(0, bytes_of(&params));
                cp.dispatch(1, 1, 1);
            }
            SkyPass::Copy { source, motion } => {
                let input_set = ctx.binding_set(
                    &gpu.copy_layout,
                    [
                        PassBinding::SampledTexture(source),
                        PassBinding::SampledTexture(motion),
                    ],
                )?;
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.copy);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &gpu.empty_set);
                rp.set_binding_set(3, &input_set);
                rp.draw(0..3, 0..1);
            }
            SkyPass::Composite {
                view,
                input,
                depth,
                motion,
                tables,
            } => {
                let lighting_set = ctx.binding_set(&gpu.lighting_layout, lighting.bindings())?;
                let input_set = ctx.binding_set(
                    &gpu.input_layout,
                    [
                        PassBinding::SampledTexture(input),
                        PassBinding::SampledTexture(depth),
                        PassBinding::SampledTexture(motion),
                        PassBinding::SampledTexture(tables.sky_light),
                        PassBinding::SampledTexture(tables.sky_trans),
                        PassBinding::SampledTexture(tables.aerial_light),
                        PassBinding::SampledTexture(tables.aerial_trans),
                    ],
                )?;
                let draw = SkyDraw {
                    view,
                    slices: AERIAL_SLICES,
                };
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.composite);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &lighting_set);
                rp.set_binding_set(3, &input_set);
                rp.set_immediates(0, bytes_of(&draw));
                rp.draw(0..3, 0..1);
            }
        }
        Ok(())
    }
}
