//! Explorer's diagnostic fixtures, installed as a regular engine feature.

use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use glam::{
    Mat4, Vec3,
    camera::rh::{proj::directx, view},
};
use gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Blend, Buffer, BufferDesc,
    BufferUsage, ColorTarget, Compare, Cull, DepthState, Device, Format, IndexFormat, MemoryPool,
    Primitive, RenderPass, RenderPipeline, RenderPipelineDesc, SampleKind, Shader, StepMode,
    TextureDimension, VertexAttribute, VertexFormat, VertexLayout,
};
#[cfg(test)]
use gpu::{TextureDesc, TextureUsage};
use render_core::determinism::{Seed, SimTime};
use render_core::graph::{
    Attach, BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext, TextureInfo,
    TextureRes,
};
use render_core::precision::{GpuPos, Pose, PrecisionError};
use render_core::{
    BuildContext, FeatureError, FeatureId, FrameDesc, Phase, PrepareContext, RegisterContext,
    RenderFeature, Renderer, RendererDesc, SpaceDesc, SpaceId, SpaceMotion, Target, ViewDesc,
    ViewId, ViewTargets,
};

use crate::camera::Camera;
use crate::scene::{Lighting, MeshKind, Object, Scene};

pub const CAPTURE_FORMAT: Format = Format::Rgba8UnormSrgb;
const DEPTH_FORMAT: Format = ViewTargets::DEPTH;
const SHADOW_SIZE: u32 = 1536;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    sun_view_projection: [[f32; 4]; 4],
    sun_direction: [f32; 4],
    sun_radiance: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    sky_ground: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance {
    translation: [f32; 4],
    scale: [f32; 4],
    color_roughness: [f32; 4],
    metallic: [f32; 4],
    origin: GpuPos,
    padding: [u32; 2],
}

impl TryFrom<&Object> for Instance {
    type Error = PrecisionError;

    fn try_from(object: &Object) -> Result<Self, Self::Error> {
        Ok(Self {
            translation: Vec3::from(object.position).extend(0.0).to_array(),
            scale: Vec3::from(object.scale).extend(0.0).to_array(),
            color_roughness: Vec3::from(object.material.base_color)
                .extend(object.material.roughness)
                .to_array(),
            metallic: [object.material.metallic, 0.0, 0.0, 0.0],
            origin: GpuPos::from_f64(Vec3::from(object.position).as_dvec3())?,
            padding: [0; 2],
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
}

const VERTEX_ATTRIBUTES: [VertexAttribute; 2] = [
    VertexAttribute {
        location: 0,
        format: VertexFormat::Float32x3,
        offset: 0,
    },
    VertexAttribute {
        location: 1,
        format: VertexFormat::Float32x3,
        offset: std::mem::offset_of!(Vertex, normal) as u64,
    },
];
const MESH_LAYOUT: [VertexLayout<'static>; 1] = [VertexLayout {
    stride: std::mem::size_of::<Vertex>() as u64,
    step: StepMode::Vertex,
    attributes: &VERTEX_ATTRIBUTES,
}];

struct Mesh {
    vertices: Buffer,
    indices: Buffer,
    index_count: u32,
}

impl Mesh {
    fn upload(
        device: &Device,
        label: &str,
        vertices: &[Vertex],
        indices: &[u32],
    ) -> gpu::Result<Self> {
        let buffer = |contents: &[u8], usage| {
            device.create_buffer_init(
                &BufferDesc {
                    label,
                    size: contents.len() as u64,
                    usage,
                    pool: MemoryPool::BUFFERS,
                },
                contents,
            )
        };
        Ok(Self {
            vertices: buffer(cast_slice(vertices), BufferUsage::VERTEX)?,
            indices: buffer(cast_slice(indices), BufferUsage::INDEX)?,
            index_count: indices.len() as u32,
        })
    }

    fn plane(device: &Device) -> gpu::Result<Self> {
        let vertices = [
            [-1.0, 0.0, -1.0],
            [-1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
        ]
        .map(|position| Vertex {
            position,
            normal: Vec3::Y.to_array(),
        });
        Self::upload(device, "explorer plane", &vertices, &[0, 1, 2, 2, 1, 3])
    }

    fn sphere(device: &Device) -> gpu::Result<Self> {
        const SLICES: u32 = 64;
        const STACKS: u32 = 32;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for row in 0..=STACKS {
            let theta = std::f32::consts::PI * row as f32 / STACKS as f32;
            let (r, y) = theta.sin_cos();
            for column in 0..=SLICES {
                let phi = std::f32::consts::TAU * column as f32 / SLICES as f32;
                let (s, c) = phi.sin_cos();
                let position = [r * c, y, r * s];
                vertices.push(Vertex {
                    position,
                    normal: position,
                });
                if row < STACKS && column < SLICES {
                    let left = row * (SLICES + 1) + column;
                    let below = left + SLICES + 1;
                    indices.extend_from_slice(&[left, left + 1, below, below, left + 1, below + 1]);
                }
            }
        }
        Self::upload(device, "explorer sphere", &vertices, &indices)
    }

    fn draw(&self, pass: &mut RenderPass<'_>, instance: u32) {
        pass.set_vertex_buffer(0, &self.vertices, 0);
        pass.set_index_buffer(&self.indices, 0, IndexFormat::U32);
        pass.draw_indexed(0..self.index_count, 0, instance..instance + 1);
    }
}

struct Draw {
    mesh: MeshKind,
    casts_shadow: bool,
    show_in_empty_scene: bool,
}

#[derive(Clone, Copy)]
pub struct Frame {
    pub camera: Camera,
    pub light_turn: f32,
    pub exposure_stops: f32,
    pub empty: bool,
    pub shadows: bool,
}

impl Frame {
    pub fn from_scene(scene: &Scene, empty: bool, shadows: bool) -> Self {
        Self {
            camera: Camera::from_preset(scene.camera),
            light_turn: 0.0,
            exposure_stops: 0.0,
            empty,
            shadows,
        }
    }
}

/// Camera-dependent constants for a fixture draw. Its geometry stays in the sandbox space.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewDraw {
    index: u32,
    origin: GpuPos,
}

struct FixtureData {
    instances: Vec<Instance>,
    draws: Vec<Draw>,
    lighting: Lighting,
    shadow_center: Vec3,
    shadow_radius: f32,
}

impl FixtureData {
    fn new(scene: &Scene) -> Result<Self, FeatureError> {
        let mut instances: Vec<_> = scene
            .objects
            .iter()
            .map(Instance::try_from)
            .collect::<Result<_, _>>()?;
        if instances.is_empty() {
            // A sky-only scene still needs a bindable storage buffer.
            instances.push(Instance::zeroed());
        }
        let draws = scene
            .objects
            .iter()
            .map(|o| Draw {
                mesh: o.mesh,
                casts_shadow: o.casts_shadow,
                show_in_empty_scene: o.show_in_empty_scene,
            })
            .collect();
        let (shadow_center, shadow_radius) = shadow_bounds(&scene.objects);
        Ok(Self {
            instances,
            draws,
            lighting: scene.lighting,
            shadow_center,
            shadow_radius,
        })
    }

    fn upload(&self, device: &Device) -> gpu::Result<Buffer> {
        let data = cast_slice(&self.instances);
        device.create_buffer_init(
            &BufferDesc {
                label: "explorer objects",
                size: data.len() as u64,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            data,
        )
    }

    fn globals(&self, light_turn: f32) -> Globals {
        let lighting = self.lighting;
        let sun_direction =
            Mat4::from_rotation_y(light_turn).transform_vector3(lighting.sun_direction.into());
        let up = if sun_direction.y.abs() > 0.98 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let radius = self.shadow_radius;
        let light_view = view::look_at_mat4(
            self.shadow_center + sun_direction * radius * 2.0,
            self.shadow_center,
            up,
        );
        let light_projection =
            directx::orthographic(-radius, radius, -radius, radius, 0.0, radius * 4.0);
        Globals {
            sun_view_projection: (light_projection * light_view).to_cols_array_2d(),
            sun_direction: sun_direction.extend(0.0).to_array(),
            sun_radiance: Vec3::from(lighting.sun_radiance).extend(0.0).to_array(),
            sky_zenith: Vec3::from(lighting.sky_zenith).extend(0.0).to_array(),
            sky_horizon: Vec3::from(lighting.sky_horizon).extend(0.0).to_array(),
            sky_ground: Vec3::from(lighting.sky_ground).extend(0.0).to_array(),
        }
    }
}

struct FixtureGpu {
    globals: Buffer,
    scene_layout: BindingLayout,
    objects: Buffer,
    shadowed_layout: BindingLayout,
    shadow: RenderPipeline,
    material: RenderPipeline,
    material_shadowed: RenderPipeline,
    sky: RenderPipeline,
    plane: Mesh,
    sphere: Mesh,
}

impl FixtureGpu {
    fn new(ctx: &mut RegisterContext, data: &FixtureData) -> Result<Self, FeatureError> {
        let device = ctx.device;
        ctx.shaders
            .add("explorer::fixtures", include_str!("preview.wesl"));
        let link = render_core::shaders::compose::Link::new("explorer::fixtures");
        let shader = ctx.shaders.shader(device, "explorer fixtures", &link)?;
        let scene_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "explorer scene",
            entries: &[
                BindingKind::Uniform,
                BindingKind::Storage { read_only: true },
            ],
        })?;
        let shadowed_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "explorer shadowed scene",
            entries: &[
                BindingKind::Uniform,
                BindingKind::Storage { read_only: true },
                BindingKind::Texture {
                    sample: SampleKind::Depth,
                    dimension: TextureDimension::D2,
                },
            ],
        })?;
        let globals = device.create_buffer(&BufferDesc {
            label: "explorer lighting",
            size: std::mem::size_of::<Globals>() as u64,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        let objects = data.upload(device)?;
        let sets = [ctx.view_layout, &scene_layout];
        let shadow = device.create_render_pipeline(&RenderPipelineDesc {
            label: "explorer shadow depth",
            shader: &shader,
            vertex_entry: "shadow_vs",
            fragment_entry: None,
            vertex_buffers: &MESH_LAYOUT,
            targets: &[],
            depth: Some(DepthState {
                format: DEPTH_FORMAT,
                write: true,
                compare: Compare::Less,
            }),
            primitive: Primitive {
                cull: Cull::None,
                ..Default::default()
            },
            sets: &sets,
            immediate_size: 0,
        })?;
        let material = material_pipeline(device, &shader, &sets, "material_fs")?;
        let material_shadowed = material_pipeline(
            device,
            &shader,
            &[ctx.view_layout, &shadowed_layout],
            "material_shadowed_fs",
        )?;
        let sky = device.create_render_pipeline(&RenderPipelineDesc {
            label: "explorer sky",
            shader: &shader,
            vertex_entry: "sky_vs",
            fragment_entry: Some("sky_fs"),
            vertex_buffers: &[],
            targets: &[HDR_TARGET],
            depth: Some(DepthState {
                format: DEPTH_FORMAT,
                write: false,
                compare: Compare::Equal,
            }),
            primitive: Primitive {
                cull: Cull::None,
                ..Default::default()
            },
            sets: &sets,
            immediate_size: VIEW_DRAW_SIZE,
        })?;
        Ok(Self {
            globals,
            scene_layout,
            objects,
            shadowed_layout,
            shadow,
            material,
            material_shadowed,
            sky,
            plane: Mesh::plane(device)?,
            sphere: Mesh::sphere(device)?,
        })
    }
}

const HDR_TARGET: ColorTarget = ColorTarget {
    format: ViewTargets::COLOR,
    blend: Blend::Replace,
};
const VIEW_DRAW_SIZE: u32 = std::mem::size_of::<ViewDraw>() as u32;

fn material_pipeline(
    device: &Device,
    shader: &Shader,
    sets: &[&BindingLayout],
    fragment_entry: &'static str,
) -> gpu::Result<RenderPipeline> {
    device.create_render_pipeline(&RenderPipelineDesc {
        label: "explorer opaque fixtures",
        shader,
        vertex_entry: "material_vs",
        fragment_entry: Some(fragment_entry),
        vertex_buffers: &MESH_LAYOUT,
        targets: &[HDR_TARGET],
        depth: Some(DepthState {
            format: DEPTH_FORMAT,
            write: true,
            compare: Compare::Greater,
        }),
        primitive: Primitive {
            cull: Cull::Back,
            ..Default::default()
        },
        sets,
        immediate_size: VIEW_DRAW_SIZE,
    })
}

#[derive(Clone, Copy)]
enum FixturePass {
    Upload,
    Shadow,
    Opaque {
        view: usize,
        shadow: Option<TextureRes>,
    },
    Sky(usize),
}

struct FixtureFeature {
    data: FixtureData,
    gpu: Option<FixtureGpu>,
    light_turn: f32,
    empty: bool,
    shadows: bool,
    globals: Globals,
    views: Vec<ViewDraw>,
    view_set: Option<BindingSet>,
    passes: Vec<FixturePass>,
    scene_resources: Option<(BufferRes, BufferRes)>,
    shadow_resource: Option<TextureRes>,
}

impl FixtureFeature {
    fn new(data: FixtureData) -> Self {
        Self {
            data,
            gpu: None,
            light_turn: 0.0,
            empty: false,
            shadows: true,
            globals: Globals::zeroed(),
            views: Vec::new(),
            view_set: None,
            passes: Vec::new(),
            scene_resources: None,
            shadow_resource: None,
        }
    }

    fn append_pass(
        &mut self,
        pass: FixturePass,
        ctx: &BuildContext,
    ) -> render_core::graph::PassOwner {
        let owner = ctx.owner(self.passes.len() as u32);
        self.passes.push(pass);
        owner
    }

    fn draw_objects(&self, gpu: &FixtureGpu, pass: &mut RenderPass<'_>, shadow_pass: bool) {
        for (index, draw) in self.data.draws.iter().enumerate() {
            if (self.empty && !draw.show_in_empty_scene) || (shadow_pass && !draw.casts_shadow) {
                continue;
            }
            let mesh = match draw.mesh {
                MeshKind::Plane => &gpu.plane,
                MeshKind::Sphere => &gpu.sphere,
            };
            mesh.draw(pass, index as u32);
        }
    }
}

impl RenderFeature for FixtureFeature {
    fn name(&self) -> &'static str {
        "explorer fixtures"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        self.gpu = None;
        self.view_set = None;
        self.gpu = Some(FixtureGpu::new(ctx, &self.data)?);
        ctx.build_in(&[Phase::Upload, Phase::Shadows, Phase::Opaque, Phase::Sky]);
        Ok(())
    }

    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError> {
        self.globals = self.data.globals(self.light_turn);
        self.views.clear();
        for view in ctx.views {
            self.views.push(ViewDraw {
                index: view.index,
                origin: GpuPos::from_f64(view.camera_in_root)?,
            });
        }
        Ok(())
    }

    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        match ctx.phase {
            Phase::Upload => {
                self.passes.clear();
                self.shadow_resource = None;
                self.view_set = Some(ctx.view_set.clone());
                let gpu = self.gpu.as_ref().ok_or("fixtures are not registered")?;
                let globals = graph.import_buffer(&gpu.globals, Import::READ_WRITE);
                let objects = graph.import_buffer(&gpu.objects, Import::READ);
                self.scene_resources = Some((globals, objects));
                let owner = self.append_pass(FixturePass::Upload, ctx);
                graph
                    .transfer_pass("explorer lights upload", owner)
                    .buffer(globals, BufferAccess::CopyDst)
                    .finish()?;
            }
            Phase::Shadows if self.shadows && !ctx.views.is_empty() => {
                let (globals, objects) =
                    self.scene_resources.ok_or("fixture buffers not declared")?;
                let shadow = graph.create_texture(TextureInfo::d2(
                    "explorer shadow depth",
                    SHADOW_SIZE,
                    SHADOW_SIZE,
                    DEPTH_FORMAT,
                ));
                self.shadow_resource = Some(shadow);
                let owner = self.append_pass(FixturePass::Shadow, ctx);
                graph
                    .render_pass("explorer shadows", owner)
                    .buffer(globals, BufferAccess::Uniform)
                    .buffer(objects, BufferAccess::StorageRead)
                    .depth(shadow, Attach::Clear(1.0))
                    .finish()?;
            }
            Phase::Opaque => {
                let (globals, objects) =
                    self.scene_resources.ok_or("fixture buffers not declared")?;
                let shadow = self.shadow_resource;
                for (view, target) in ctx.view_targets.iter().enumerate() {
                    let owner = self.append_pass(FixturePass::Opaque { view, shadow }, ctx);
                    let pass = graph
                        .render_pass("explorer opaque fixtures", owner)
                        .buffer(globals, BufferAccess::Uniform)
                        .buffer(objects, BufferAccess::StorageRead)
                        .color(target.color, Attach::Clear([0.0; 4]))
                        .depth(target.depth, Attach::Clear(0.0));
                    match shadow {
                        Some(shadow) => pass.sample(shadow).finish()?,
                        None => pass.finish()?,
                    };
                }
            }
            Phase::Sky => {
                let (globals, objects) =
                    self.scene_resources.ok_or("fixture buffers not declared")?;
                for (view, target) in ctx.view_targets.iter().enumerate() {
                    let owner = self.append_pass(FixturePass::Sky(view), ctx);
                    graph
                        .render_pass("explorer sky", owner)
                        .buffer(globals, BufferAccess::Uniform)
                        .buffer(objects, BufferAccess::StorageRead)
                        .color(target.color, Attach::Keep)
                        .depth(target.depth, Attach::Keep)
                        .finish()?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("fixtures are not registered")?;
        let view_set = self.view_set.as_ref().ok_or("no fixture views")?;
        let (globals, objects) = self.scene_resources.ok_or("fixture buffers not declared")?;
        let scene_bindings = [PassBinding::Buffer(globals), PassBinding::Buffer(objects)];
        match *self
            .passes
            .get(pass as usize)
            .ok_or("unknown fixture pass")?
        {
            FixturePass::Upload => {
                ctx.encoder()?
                    .upload(&gpu.globals, 0, bytes_of(&self.globals))?
            }
            FixturePass::Shadow => {
                let set = ctx.binding_set(&gpu.scene_layout, scene_bindings)?;
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.shadow);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &set);
                self.draw_objects(gpu, rp, true);
            }
            FixturePass::Opaque { view, shadow } => {
                let (pipeline, set) = match shadow {
                    Some(shadow) => (
                        &gpu.material_shadowed,
                        ctx.binding_set(
                            &gpu.shadowed_layout,
                            [
                                scene_bindings[0],
                                scene_bindings[1],
                                PassBinding::SampledTexture(shadow),
                            ],
                        )?,
                    ),
                    None => (
                        &gpu.material,
                        ctx.binding_set(&gpu.scene_layout, scene_bindings)?,
                    ),
                };
                let rp = ctx.render()?;
                rp.set_pipeline(pipeline);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &set);
                rp.set_immediates(0, bytes_of(&self.views[view]));
                self.draw_objects(gpu, rp, false);
            }
            FixturePass::Sky(view) => {
                let set = ctx.binding_set(&gpu.scene_layout, scene_bindings)?;
                let rp = ctx.render()?;
                rp.set_pipeline(&gpu.sky);
                rp.set_binding_set(1, view_set);
                rp.set_binding_set(2, &set);
                rp.set_immediates(0, bytes_of(&self.views[view]));
                rp.draw(0..3, 0..1);
            }
        }
        Ok(())
    }
}

enum RenderContent {
    Fixtures(FeatureId<FixtureFeature>),
    Planet {
        terrain: FeatureId<terrain::PlanetTerrain>,
        lights: lighting::LightQueue,
        sun: lighting::LightId,
        star: SpaceId,
        atmosphere: lighting::AtmosphereId,
        base_light: lighting::DirectionalLight,
        axis: glam::DVec3,
        sun_direction: glam::DVec3,
        exposure_ev100: f32,
        applied: (f32, bool),
    },
}

pub struct PreviewRenderer {
    core: Renderer,
    content: RenderContent,
    space: SpaceId,
    window_view: ViewId,
    capture_view: ViewId,
}

impl PreviewRenderer {
    pub fn new(device: &Device, scene: &Scene, formats: &[Format]) -> Result<Self, FeatureError> {
        let mut core = Renderer::new(device, RendererDesc::default())?;
        let space = Self::create_space(&core, "sandbox");
        let fixtures = core.add_feature(FixtureFeature::new(FixtureData::new(scene)?))?;
        let display = post::Display {
            operator: Some(post::Operator::Exponential),
        };
        Self::finish(
            core,
            RenderContent::Fixtures(fixtures),
            space,
            formats,
            display,
        )
    }

    pub fn for_planet(
        device: &Device,
        scene: &crate::planet::PlanetScene,
        formats: &[Format],
        shadows: bool,
    ) -> Result<Self, FeatureError> {
        let mut core = Renderer::new(
            device,
            RendererDesc {
                host: scene.host.clone(),
                ..Default::default()
            },
        )?;
        let space = Self::create_space(&core, "planet");
        let star = core.queue().create_space(SpaceDesc {
            label: "planet sun".into(),
            parent: Some(space),
            motion: SpaceMotion::Driven(scene.sun_pose(0.0)),
        });
        let lighting = lighting::Lighting::new();
        let lights = lighting.queue();
        let base_light = scene.sun(star);
        let mut initial = base_light;
        if !shadows {
            initial.shadows = None;
        }
        let sun = lights.create(initial);
        let atmosphere = lights.create_atmosphere(scene.atmosphere(space));
        // Skylight for shadowed terrain. The sky feature writes this environment's SH each
        // frame, without the sun disc. Lighting is registered first so opaque sees it this frame.
        let sky_light = lights.create_environment(lighting::EnvironmentDesc {
            space,
            radiance: lighting::Radiance::Atmosphere,
            intensity: 1.0,
        });
        lights.set_default_environment(Some(sky_light));
        core.add_feature(lighting)?;
        core.add_feature(sky::Sky::new())?;
        let mut terrain = terrain::PlanetTerrain::new(
            space,
            scene.asset.clone(),
            scene.settings,
        );
        terrain.diagnostic_levels = scene.diagnostic_levels;
        let terrain = core.add_feature(terrain)?;
        let content = RenderContent::Planet {
            terrain,
            lights,
            sun,
            star,
            atmosphere,
            base_light,
            axis: scene.up(),
            sun_direction: scene.sun_direction(),
            exposure_ev100: scene.exposure_ev100(),
            applied: (0.0, shadows),
        };
        Self::finish(core, content, space, formats, post::Display::default())
    }

    fn create_space(core: &Renderer, label: &str) -> SpaceId {
        core.queue().create_space(SpaceDesc {
            label: label.into(),
            parent: None,
            motion: SpaceMotion::Fixed(Pose::WORLD),
        })
    }

    fn finish(
        mut core: Renderer,
        content: RenderContent,
        space: SpaceId,
        formats: &[Format],
        display: post::Display,
    ) -> Result<Self, FeatureError> {
        let queue = core.queue();
        let window_view = queue.create_view();
        let capture_view = queue.create_view();
        if let RenderContent::Planet {
            lights, atmosphere, ..
        } = &content
        {
            lights.set_view_atmosphere(window_view, Some(*atmosphere));
            lights.set_view_atmosphere(capture_view, Some(*atmosphere));
        }
        core.add_feature(post::Tonemap::new(formats, display))?;
        Ok(Self {
            core,
            content,
            space,
            window_view,
            capture_view,
        })
    }

    pub fn gpu_time(&self, frame: u64) -> Option<f64> {
        self.core.gpu_time(frame)
    }

    pub fn set_profiling(&mut self, on: bool) {
        self.core.set_profiling(on);
    }

    pub fn pass_times(&mut self, out: &mut Vec<render_core::graph::PassTime>) {
        self.core.pass_times(out);
    }

    pub fn terrain_report(&self) -> Option<terrain::TerrainReport> {
        let RenderContent::Planet { terrain, .. } = self.content else {
            return None;
        };
        self.core
            .feature(terrain)
            .map(terrain::PlanetTerrain::report)
    }

    pub fn toggle_terrain_diagnostic(&mut self) {
        if let RenderContent::Planet { terrain, .. } = self.content
            && let Some(feature) = self.core.feature_mut(terrain)
        {
            feature.diagnostic_levels = !feature.diagnostic_levels;
        }
    }

    pub fn reload(&mut self, scene: &Scene) -> Result<(), FeatureError> {
        let RenderContent::Fixtures(id) = self.content else {
            return Err("fixture reload needs a sandbox scene".into());
        };
        let data = FixtureData::new(scene)?;
        let device = self.core.device().clone();
        let fixtures = self.core.feature_mut(id).ok_or("fixture feature missing")?;
        let gpu = fixtures.gpu.as_mut().ok_or("fixtures are not registered")?;
        gpu.objects = data.upload(&device)?;
        fixtures.data = data;
        self.reset_history();
        Ok(())
    }

    pub fn reset_history(&self) {
        let queue = self.core.queue();
        queue.reset_view_history(self.window_view);
        queue.reset_view_history(self.capture_view);
    }

    pub fn render(
        &mut self,
        target: Target<'_>,
        time: SimTime,
        frame: Frame,
    ) -> Result<render_core::FrameReport, FeatureError> {
        let view = match target {
            Target::Surface(_) => self.window_view,
            Target::Texture(_) => self.capture_view,
        };
        let ev100 = match &mut self.content {
            RenderContent::Fixtures(id) => {
                let fixtures = self
                    .core
                    .feature_mut(*id)
                    .ok_or("fixture feature missing")?;
                fixtures.light_turn = frame.light_turn;
                fixtures.empty = frame.empty;
                fixtures.shadows = frame.shadows;
                -(1.2_f32.log2() + fixtures.data.lighting.exposure.log2() + frame.exposure_stops)
            }
            RenderContent::Planet {
                lights,
                sun,
                star,
                base_light,
                axis,
                sun_direction,
                exposure_ev100,
                applied,
                ..
            } => {
                if *applied != (frame.light_turn, frame.shadows) {
                    if applied.0 != frame.light_turn {
                        let turn = glam::DQuat::from_axis_angle(*axis, f64::from(frame.light_turn));
                        self.core.queue().set_space_pose(
                            *star,
                            Pose {
                                position: turn * *sun_direction * crate::planet::SUN_DISTANCE_M,
                                rotation: glam::DQuat::IDENTITY,
                            },
                        );
                    }
                    if applied.1 != frame.shadows {
                        let mut light = *base_light;
                        if !frame.shadows {
                            light.shadows = None;
                        }
                        lights.set(*sun, light);
                    }
                    *applied = (frame.light_turn, frame.shadows);
                }
                *exposure_ev100 - frame.exposure_stops
            }
        };
        let camera = frame.camera.engine_camera(self.space, ev100);
        let report = self.core.render(&FrameDesc {
            time,
            seed: Seed(0),
            views: &[ViewDesc {
                view,
                camera,
                target,
                viewport: None,
                layers: !0,
            }],
        })?;
        let mut errors = self.core.take_update_errors();
        errors.extend(self.core.take_gpu_errors());
        if !errors.is_empty() {
            return Err(errors.join("\n").into());
        }
        Ok(report)
    }

    #[cfg(test)]
    pub fn capture(
        &mut self,
        size: (u32, u32),
        time: SimTime,
        frame: Frame,
    ) -> Result<Vec<u8>, FeatureError> {
        let target = self.core.device().create_texture(&TextureDesc::d2(
            "explorer capture",
            size.0,
            size.1,
            CAPTURE_FORMAT,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            MemoryPool::TARGETS,
        ))?;
        self.render(Target::Texture(&target), time, frame)?;
        Ok(self.core.device().read_texture_rgba8(&target)?)
    }
}

fn shadow_bounds(objects: &[Object]) -> (Vec3, f32) {
    let mut low = Vec3::splat(f32::INFINITY);
    let mut high = Vec3::splat(f32::NEG_INFINITY);
    for object in objects.iter().filter(|object| object.casts_shadow) {
        let position = Vec3::from(object.position);
        let extent = Vec3::from(object.scale);
        low = low.min(position - extent);
        high = high.max(position + extent);
    }
    if !low.is_finite() {
        return (Vec3::ZERO, 2.0);
    }
    ((low + high) * 0.5, (high - low).length() * 0.5 + 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu::{DeviceDesc, Error};

    #[test]
    fn fixed_captures_are_repeatable_and_show_fixture_and_shadow_changes() {
        let mut scene = Scene::load(None).unwrap();
        let device = match Device::new(&DeviceDesc::default()) {
            Ok(device) => device,
            Err(error @ (Error::NoAdapter(_) | Error::MissingFeatures { .. })) => {
                eprintln!("SKIPPED Explorer GPU test: {error}");
                return;
            }
            Err(error) => panic!("Explorer GPU test could not start: {error}"),
        };
        println!("Explorer test on {}", device.caps().adapter.name);
        let mut renderer = PreviewRenderer::new(&device, &scene, &[CAPTURE_FORMAT]).unwrap();
        let size = (320, 180);
        let view = Frame::from_scene(&scene, false, true);
        let reference = renderer.capture(size, SimTime(0.0), view).unwrap();
        assert_eq!(
            reference,
            renderer.capture(size, SimTime(0.0), view).unwrap()
        );
        assert_eq!(reference.len(), 320 * 180 * 4);
        let (reference_pixels, _) = reference.as_chunks::<4>();
        assert!(reference_pixels.iter().all(|pixel| pixel[3] == 255));

        let different_pixels = |image: &[u8]| {
            image
                .as_chunks::<4>()
                .0
                .iter()
                .zip(reference_pixels)
                .filter(|(a, b)| a != b)
                .count()
        };
        let empty = renderer
            .capture(
                size,
                SimTime(0.0),
                Frame {
                    empty: true,
                    ..view
                },
            )
            .unwrap();
        assert!(
            different_pixels(&empty) > 1_000,
            "the material fixtures should be visible"
        );
        let unshadowed = renderer
            .capture(
                size,
                SimTime(0.0),
                Frame {
                    shadows: false,
                    ..view
                },
            )
            .unwrap();
        assert!(
            different_pixels(&unshadowed) > 150,
            "the material fixtures should cast visible shadows"
        );

        let resized = renderer.capture((257, 143), SimTime(0.0), view).unwrap();
        assert_eq!(resized.len(), 257 * 143 * 4);
        assert_eq!(
            reference,
            renderer.capture(size, SimTime(0.0), view).unwrap()
        );

        let original_position = scene.objects[0].position;
        scene.objects[0].position[0] = f32::MAX;
        assert!(renderer.reload(&scene).is_err());
        assert_eq!(
            reference,
            renderer.capture(size, SimTime(0.0), view).unwrap()
        );
        scene.objects[0].position = original_position;

        scene.objects.retain(|object| object.show_in_empty_scene);
        renderer.reload(&scene).unwrap();
        assert_eq!(empty, renderer.capture(size, SimTime(0.0), view).unwrap());
    }
}
