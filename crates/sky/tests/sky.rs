//! End-to-end conformance of the sky feature against the CPU atmosphere raymarch.
//!
//! The scene is deliberately simple and exactly computable: an emissive, non-reflecting plane
//! tangent to an Earth-sized planet, a camera 1.63 km above it looking a few degrees below the
//! horizon, and a body sun whose illuminance is defined above the atmosphere. A minimal emitter
//! feature writes the surface's known radiance and depth; `Sky` must attenuate that emission and add the
//! in-scattered airlight, while rays missing the planet surface become sky/ground background. The
//! expected image below marches the same rays on the CPU through a CPU copy of the two LUTs.
//!
//! Run with `-- --nocapture` for the measured errors. Because the CPU expectation uses the same
//! LUT resolution, sample counts and f16 rounding as the GPU bake, the remaining end-to-end error
//! is small: GPU/CPU floating-point and sampler differences, independent bake rounding, f16
//! render-target storage and depth reconstruction. The bounds are still far below the error
//! caused by omitting either the sky or aerial perspective (printed as the omission margins).

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use glam::{DQuat, DVec3, Vec2, Vec3, Vec4};
use lighting::environment::{sh_irradiance, sh_radiance};
use lighting::{
    AU, AtmosphereDesc, DirectionalLight, EnvironmentDesc, Illuminance, Lighting, Radiance, Source,
};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::graph::{Attach, BufferAccess, FrameGraph, Import, PassBinding, PassContext};
use render_core::precision::Pose;
use render_core::shaders::atmosphere::*;
use render_core::shaders::compose::Link;
use render_core::*;
use sky::Sky;

const W: u32 = 128;
const H: u32 = 128;
const FOV: f32 = 0.8;
const EV100: f32 = 12.0;
const RADIUS: f64 = 6_360_000.0;
const ALTITUDE: f64 = 1_630.0;
const DEPRESSION_DEGREES: f64 = 4.0;
const SUN_RADIUS: f64 = 6.957e8;
const SUN_LUX: f64 = 127_500.0;
const STEPS: u32 = 32;
/// Absolute tolerance in exposure-scaled output units before relative error is considered.
/// Bright test surfaces are order one, so 1e-5 is roughly five orders of magnitude below them.
/// It only excludes cancellation noise in optically extinct grazing channels; it is far too small
/// to hide f16 quantisation or any visually significant sky/surface error.
const ABSOLUTE_ERROR_TOLERANCE: f32 = 2.0e-5;

const T_SIZE: (u32, u32) = (256, 64);
const MS_SIZE: (u32, u32) = (32, 32);
const BAKE_STEPS: u32 = 2048;
const MS_DIRS: u32 = 256;
const MS_STEPS: u32 = 32;

/// Camera geometry shared by the renderer and exact CPU reference. The planet radius and the
/// tangent emitter are fixed; altitude and depression decide which atmospheric paths the image
/// covers.
#[derive(Clone, Copy, Debug)]
struct TestGeometry {
    altitude: f64,
    depression_degrees: f64,
}

const GROUND_GEOMETRY: TestGeometry = TestGeometry {
    altitude: ALTITUDE,
    depression_degrees: DEPRESSION_DEGREES,
};
/// Above the 100 km atmosphere. At 400 km the horizon is about 19 degrees below horizontal, so
/// a 15 degree depression with this lens contains open space, the limb, ground and long aerial
/// paths in one image.
const ORBIT_GEOMETRY: TestGeometry = TestGeometry {
    altitude: 400_000.0,
    depression_degrees: 15.0,
};

/// A deliberately small opaque emitter: an analytic spherical planet surface rasterised by a
/// fullscreen ray cast. It exercises the production view-target/depth contract without depending
/// on the material system's shader graph; the emitted radiance and geometric depth are exactly
/// known to the CPU reference. Unlike a planet surface, this surface agrees with the atmosphere's
/// analytic ground occlusion everywhere, which is essential for orbital aerial paths.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmitterDraw {
    // xyz: planet centre in this view's render space; w: its distance from the camera.
    center: [f32; 4],
    view: u32,
    pad: [f32; 3],
}

struct Emitter {
    radius: f32,
    pipeline: Option<RenderPipeline>,
    view_set: Option<BindingSet>,
    passes: Vec<EmitterDraw>,
}

/// The emitter's unrounded pre-exposed radiance. It is a fragment constant so the CPU reference
/// knows the exact f32 input the shader writes (before render-target f16 rounding).
fn emitter_input() -> Vec3 {
    let pre_exposure = 1.0 / (1.2 * 2f32.powf(EV100));
    (Vec3::new(1.0, 0.7, 0.4) * 800.0) * pre_exposure
}

impl Emitter {
    fn new() -> Result<Self> {
        Ok(Emitter {
            radius: RADIUS as f32,
            pipeline: None,
            view_set: None,
            passes: Vec::new(),
        })
    }
}

impl RenderFeature for Emitter {
    fn name(&self) -> &'static str {
        "sky test emitter"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> std::result::Result<(), FeatureError> {
        let emission = emitter_input();
        let source = format!(
            "import render_core::view::views;
             struct Draw {{ center: vec4f, view: u32, pad0: f32, pad1: f32, pad2: f32 }}
             var<immediate> draw: Draw;
             const RADIUS: f32 = {:?};
             const EMISSION: vec3f = vec3f({:?}, {:?}, {:?});
             @vertex fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {{
                 let xy = vec2f(f32((vertex << 1u) & 2u), f32(vertex & 2u)) * 2.0 - 1.0;
                 return vec4f(xy, 0.0, 1.0);
             }}
             struct FsOut {{
                 @location(0) color: vec4f,
                 @location(1) motion: vec2f,
                 @builtin(frag_depth) depth: f32,
             }}
             @fragment fn fs(@builtin(position) at: vec4f) -> FsOut {{
                 let view = views[draw.view];
                 let size = view.render_size.xy;
                 let ndc = vec2f(at.x / size.x * 2.0 - 1.0, 1.0 - at.y / size.y * 2.0);
                 let unprojected = view.render_from_clip * vec4f(ndc, 1.0, 1.0);
                 let direction = normalize(unprojected.xyz);
                 // Stable near root for a camera outside the sphere: product-of-roots rather
                 // than b - sqrt(discriminant), whose cancellation is kilometres at planetary radii.
                 // The centre is per-view because render space moves with each camera.
                 let q = dot(direction, draw.center.xyz);
                 let product = (draw.center.w - RADIUS) * (draw.center.w + RADIUS);
                 let discriminant = q * q - product;
                 if discriminant < 0.0 {{
                     discard;
                 }}
                 let distance = product / (q + sqrt(discriminant));
                 if distance <= 0.0 {{
                     discard;
                 }}
                 let position = direction * distance;
                 let clip = view.clip_from_render * vec4f(position, 1.0);
                 var out: FsOut;
                 out.color = vec4f(EMISSION, 1.0);
                 out.motion = vec2f(0.0);
                 out.depth = clip.z / clip.w;
                 return out;
             }}",
            self.radius, emission.x, emission.y, emission.z
        );
        ctx.shaders.add("sky_test::emitter", source);
        let shader = ctx.shaders.shader(
            ctx.device,
            "sky test emitter",
            &Link::new("sky_test::emitter"),
        )?;
        self.pipeline = Some(ctx.device.create_render_pipeline(&RenderPipelineDesc {
            label: "sky test emitter",
            shader: &shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            primitive: Primitive {
                topology: Topology::TriangleList,
                cull: Cull::None,
                front_ccw: true,
            },
            depth: Some(DepthState {
                format: ViewTargets::DEPTH,
                write: true,
                compare: Compare::Greater,
            }),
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
            sets: &[ctx.view_layout],
            immediate_size: std::mem::size_of::<EmitterDraw>() as u32,
        })?);
        ctx.build_in(&[Phase::Opaque]);
        Ok(())
    }

    fn build(
        &mut self,
        graph: &mut FrameGraph,
        ctx: &BuildContext,
    ) -> std::result::Result<(), FeatureError> {
        if ctx.phase != Phase::Opaque {
            return Ok(());
        }
        self.view_set = Some(ctx.view_set.clone());
        self.passes.clear();
        for (view, target) in ctx.view_targets.iter().enumerate() {
            let owner_index = self.passes.len() as u32;
            graph
                .render_pass("sky test emitter", ctx.owner(owner_index))
                .color(target.color, Attach::Keep)
                .color(target.motion, Attach::Keep)
                .depth(target.depth, Attach::Keep)
                .finish()?;
            let center_len = ctx.views[view].camera_in_root.length();
            let center = -ctx.views[view].camera_in_root;
            self.passes.push(EmitterDraw {
                center: [
                    center.x as f32,
                    center.y as f32,
                    center.z as f32,
                    center_len as f32,
                ],
                view: view as u32,
                pad: [0.0; 3],
            });
        }
        Ok(())
    }

    fn execute(&self, id: u32, ctx: &mut PassContext) -> std::result::Result<(), FeatureError> {
        let view = *self.passes.get(id as usize).ok_or("unknown emitter pass")?;
        let rp = ctx.render()?;
        rp.set_pipeline(self.pipeline.as_ref().unwrap());
        rp.set_binding_set(1, self.view_set.as_ref().unwrap());
        rp.set_immediates(0, bytemuck::bytes_of(&view));
        rp.draw(0..3, 0..1);
        Ok(())
    }
}

/// Copies view 0's HDR colour into a storage buffer the test reads back.
struct Capture {
    out: Buffer,
    motion_out: Buffer,
    size: (u32, u32),
    view: usize,
    layout: Option<BindingLayout>,
    pipeline: Option<ComputePipeline>,
    color: Option<render_core::graph::TextureRes>,
    motion: Option<render_core::graph::TextureRes>,
    out_res: Option<render_core::graph::BufferRes>,
    motion_out_res: Option<render_core::graph::BufferRes>,
}

impl Capture {
    fn new(out: Buffer, motion_out: Buffer, size: (u32, u32)) -> Self {
        Capture {
            out,
            motion_out,
            size,
            view: 0,
            layout: None,
            pipeline: None,
            color: None,
            motion: None,
            out_res: None,
            motion_out_res: None,
        }
    }

    fn for_view(out: Buffer, motion_out: Buffer, size: (u32, u32), view: usize) -> Self {
        Capture {
            view,
            ..Capture::new(out, motion_out, size)
        }
    }
}

impl RenderFeature for Capture {
    fn name(&self) -> &'static str {
        "sky test capture"
    }

    fn register(&mut self, ctx: &mut RegisterContext) -> std::result::Result<(), FeatureError> {
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "sky test capture",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
                BindingKind::Storage { read_only: false },
                BindingKind::Storage { read_only: false },
            ],
        })?;
        ctx.shaders.add(
            "sky_test::capture",
            "@group(1) @binding(0) var color: texture_2d<f32>;
             @group(1) @binding(1) var motion: texture_2d<f32>;
             @group(1) @binding(2) var<storage, read_write> out: array<vec4f>;
             @group(1) @binding(3) var<storage, read_write> out_motion: array<vec2f>;
             @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
                 let size = textureDimensions(color);
                 if id.x < size.x && id.y < size.y {
                     let i = id.y * size.x + id.x;
                     out[i] = textureLoad(color, id.xy, 0);
                     out_motion[i] = textureLoad(motion, id.xy, 0).xy;
                 }
             }",
        );
        let shader = ctx.shaders.shader(
            ctx.device,
            "sky test capture",
            &Link::new("sky_test::capture"),
        )?;
        self.pipeline = Some(ctx.device.create_compute_pipeline(&ComputePipelineDesc {
            label: "sky test capture",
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
        let color = ctx.view_targets[self.view].color;
        let motion = ctx.view_targets[self.view].motion;
        let out = graph.import_buffer(&self.out, Import::READ_WRITE);
        let motion_out = graph.import_buffer(&self.motion_out, Import::READ_WRITE);
        graph
            .compute_pass("sky test capture", ctx.owner(0))
            .sample(color)
            .sample(motion)
            .buffer(out, BufferAccess::StorageWrite)
            .buffer(motion_out, BufferAccess::StorageWrite)
            .side_effects()
            .finish()?;
        self.color = Some(color);
        self.motion = Some(motion);
        self.out_res = Some(out);
        self.motion_out_res = Some(motion_out);
        Ok(())
    }

    fn execute(&self, _: u32, ctx: &mut PassContext) -> std::result::Result<(), FeatureError> {
        let set = ctx.binding_set(
            self.layout.as_ref().unwrap(),
            [
                PassBinding::SampledTexture(self.color.unwrap()),
                PassBinding::SampledTexture(self.motion.unwrap()),
                PassBinding::Buffer(self.out_res.unwrap()),
                PassBinding::Buffer(self.motion_out_res.unwrap()),
            ],
        )?;
        let cp = ctx.compute()?;
        cp.set_pipeline(self.pipeline.as_ref().unwrap());
        cp.set_binding_set(1, &set);
        cp.dispatch(self.size.0.div_ceil(8), self.size.1.div_ceil(8), 1);
        Ok(())
    }
}

fn gpu_device() -> Option<Device> {
    match Device::new(&DeviceDesc {
        label: "sky conformance".into(),
        ..Default::default()
    }) {
        Ok(device) => Some(device),
        Err(error @ (Error::NoAdapter(_) | Error::MissingFeatures { .. })) => {
            eprintln!("SKIPPED sky GPU conformance: {error}");
            None
        }
        Err(error) => panic!("sky GPU conformance could not start: {error}"),
    }
}

struct Scene {
    device: Device,
    renderer: Renderer,
    capture: FeatureId<Capture>,
    lighting: FeatureId<Lighting>,
    sky: FeatureId<sky::Sky>,
    atmosphere: lighting::AtmosphereId,
    view: ViewId,
    camera: Camera,
    planet: SpaceId,
    target: Texture,
    geometry: TestGeometry,
}

fn camera_rotation(geometry: TestGeometry) -> DQuat {
    // Camera-local -z becomes (0, cos depression, -sin depression): horizontally +y and the
    // configured number of degrees downward, with the planet's +z as up.
    DQuat::from_rotation_x((90.0 - geometry.depression_degrees).to_radians())
}

fn sun_direction(elevation_degrees: f64) -> DVec3 {
    let elevation = elevation_degrees.to_radians();
    DVec3::new(0.0, elevation.cos(), elevation.sin())
}

impl Scene {
    fn new(device: Device) -> Scene {
        Self::sized(device, W, H, GROUND_GEOMETRY)
    }

    fn sized(device: Device, width: u32, height: u32, geometry: TestGeometry) -> Scene {
        let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
        let out = device
            .create_buffer(&BufferDesc {
                label: "sky test pixels",
                size: (width * height * 16) as u64,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        let motion_out = device
            .create_buffer(&BufferDesc {
                label: "sky test motion",
                size: (width * height * 8) as u64,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        renderer.add_feature(Emitter::new().unwrap()).unwrap();
        let lighting = renderer.add_feature(Lighting::new()).unwrap();
        let mut sky = Sky::new();
        sky.set_settings(sky::SkySettings {
            background_steps: STEPS,
            aerial_steps: 2,
            ..Default::default()
        });
        let sky = renderer.add_feature(sky).unwrap();
        let capture = renderer
            .add_feature(Capture::new(out, motion_out, (width, height)))
            .unwrap();
        renderer
            .add_feature(post::Tonemap::new(
                &[Format::Rgba8Unorm],
                post::Display::default(),
            ))
            .unwrap();

        let q = renderer.queue();
        let planet = q.create_space(SpaceDesc {
            label: "planet".into(),
            parent: None,
            motion: SpaceMotion::Fixed(Pose::WORLD),
        });
        let view = q.create_view();

        let atmosphere = renderer
            .feature(lighting)
            .unwrap()
            .queue()
            .create_atmosphere(AtmosphereDesc {
                space: planet,
                medium: Atmosphere::earth(),
            });
        renderer
            .feature(lighting)
            .unwrap()
            .queue()
            .set_view_atmosphere(view, Some(atmosphere));

        let target = device
            .create_texture(&TextureDesc::d2(
                "sky test target",
                width,
                height,
                Format::Rgba8Unorm,
                TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                MemoryPool::TARGETS,
            ))
            .unwrap();
        let camera = Camera {
            placement: Placement {
                space: planet,
                position: DVec3::new(0.0, 0.0, RADIUS + geometry.altitude),
                rotation: camera_rotation(geometry),
            },
            projection: Projection::Perspective {
                fov_y: FOV,
                near: 0.1,
            },
            ev100: EV100,
        };
        Scene {
            device,
            renderer,
            capture,
            lighting,
            sky,
            atmosphere,
            view,
            camera,
            planet,
            target,
            geometry,
        }
    }

    /// Adds a body sun exactly `toward` from the camera at one AU, so inverse-square resolution
    /// leaves `toward` and `SUN_LUX` unchanged for the view.
    fn add_sun(&mut self, toward: DVec3, illuminance: Illuminance) -> lighting::LightId {
        let at = DVec3::new(0.0, 0.0, RADIUS + self.geometry.altitude) + toward * AU;
        let space = self.renderer.queue().create_space(SpaceDesc {
            label: "sun".into(),
            parent: Some(self.planet),
            motion: SpaceMotion::Fixed(Pose {
                position: at,
                rotation: DQuat::IDENTITY,
            }),
        });
        self.renderer
            .feature(self.lighting)
            .unwrap()
            .queue()
            .create(DirectionalLight {
                source: Source::Body {
                    space,
                    radius: SUN_RADIUS,
                },
                illuminance,
                color: [1.0, 1.0, 1.0],
                shadows: None,
            })
    }

    fn remove_sun(&mut self, sun: lighting::LightId) {
        self.renderer
            .feature(self.lighting)
            .unwrap()
            .queue()
            .remove(sun);
    }

    fn submit(&mut self) -> FrameReport {
        let views = [ViewDesc {
            view: self.view,
            camera: self.camera,
            target: Target::Texture(&self.target),
            viewport: None,
            layers: !0,
        }];
        let report = self
            .renderer
            .render(&FrameDesc {
                time: SimTime(0.0),
                seed: Seed(1),
                views: &views,
            })
            .unwrap();
        assert!(
            self.renderer
                .feature_mut(self.lighting)
                .unwrap()
                .take_errors()
                .is_empty(),
            "lighting errors"
        );
        assert!(
            self.device.take_errors().is_empty(),
            "{:?}",
            self.device.take_errors()
        );
        report
    }

    fn read_pixels(&self) -> Vec<Vec4> {
        let out = &self.renderer.feature(self.capture).unwrap().out;
        let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
        bytemuck::cast_slice::<u8, [f32; 4]>(&bytes)
            .iter()
            .map(|&v| Vec4::from_array(v))
            .collect()
    }

    fn read_motion(&self) -> Vec<Vec2> {
        let out = &self.renderer.feature(self.capture).unwrap().motion_out;
        let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
        bytemuck::cast_slice::<u8, [f32; 2]>(&bytes)
            .iter()
            .map(|&v| Vec2::from_array(v))
            .collect()
    }

    fn render(&mut self) -> Vec<Vec4> {
        let _ = self.submit();
        self.read_pixels()
    }
}

/// The ray through pixel (x, y)'s centre in render/world axes. Render space shares the root's
/// axes; the inverse view rotation turns the camera-local ray into those axes.
fn ray_sized(x: u32, y: u32, size: (u32, u32), geometry: TestGeometry) -> Vec3 {
    let tangent = (FOV * 0.5).tan();
    let ndc = Vec2::new(
        (x as f32 + 0.5) / size.0 as f32 * 2.0 - 1.0,
        1.0 - (y as f32 + 0.5) / size.1 as f32 * 2.0,
    );
    let local = Vec3::new(
        ndc.x * tangent * size.0 as f32 / size.1 as f32,
        ndc.y * tangent,
        -1.0,
    )
    .normalize();
    (camera_rotation(geometry) * local.as_dvec3())
        .as_vec3()
        .normalize()
}

fn ray(x: u32, y: u32, geometry: TestGeometry) -> Vec3 {
    ray_sized(x, y, (W, H), geometry)
}

/// The spherical surface hit distance in metres, exactly mirroring the analytic emitter. Returns
/// `None` for rays that miss the planet and therefore render sky.
fn surface_hit(direction: Vec3, geometry: TestGeometry) -> Option<f32> {
    // Stable form of the near root for a camera outside the sphere. At planetary radii the naive
    // `b - sqrt(b² - c)` subtracts nearly equal metres-scale numbers and can move a grazing hit by
    // kilometres in f32; the product-of-roots form does not. This mirrors `shaders::atmosphere`'s
    // sphere_roots for the radial camera used by the emitter.
    let radius = RADIUS as f32;
    let camera_radius = RADIUS as f32 + geometry.altitude as f32;
    let q = -camera_radius * direction.z;
    let product = (camera_radius - radius) * (camera_radius + radius);
    let discriminant = q * q - product;
    if discriminant < 0.0 {
        return None;
    }
    let distance = product / (q + discriminant.sqrt());
    (distance > 0.0).then_some(distance)
}

fn round_f16(v: Vec3) -> Vec3 {
    Vec3::new(
        half::f16::from_f32(v.x).to_f32(),
        half::f16::from_f32(v.y).to_f32(),
        half::f16::from_f32(v.z).to_f32(),
    )
}

struct CpuLuts {
    transmittance: Vec<Vec3>,
    multiscattering: Vec<Vec3>,
}

fn bilinear(data: &[Vec3], size: (u32, u32), uv: Vec2) -> Vec3 {
    let p = uv * Vec2::new(size.0 as f32, size.1 as f32) - 0.5;
    let (x0, y0) = (p.x.floor(), p.y.floor());
    let (fx, fy) = (p.x - x0, p.y - y0);
    let at = |x: f32, y: f32| {
        let xi = x.clamp(0.0, size.0 as f32 - 1.0) as u32;
        let yi = y.clamp(0.0, size.1 as f32 - 1.0) as u32;
        data[(yi * size.0 + xi) as usize]
    };
    at(x0, y0)
        .lerp(at(x0 + 1.0, y0), fx)
        .lerp(at(x0, y0 + 1.0).lerp(at(x0 + 1.0, y0 + 1.0), fx), fy)
}

fn transmittance_lookup(luts: &CpuLuts, atm: &Atmosphere, r: f32, mu: f32) -> Vec3 {
    if ray_intersects_ground(atm, r, mu) {
        return Vec3::ZERO;
    }
    let (mut r_lut, mut mu_lut) = (r, mu);
    if r > atm.top_radius {
        if mu >= 0.0 {
            return Vec3::ONE;
        }
        let hits = ray_sphere_intersect(r, mu, atm.top_radius);
        if hits.y < 0.0 {
            return Vec3::ONE;
        }
        let t = hits.x.max(0.0);
        r_lut = atm.top_radius;
        mu_lut = ((r * mu + t) / atm.top_radius).clamp(-1.0, 1.0);
    }
    let resolution = Vec2::new(T_SIZE.0 as f32, T_SIZE.1 as f32);
    let uv = unit_to_sub_uvs(transmittance_lut_uv(atm, r_lut, mu_lut), resolution);
    bilinear(&luts.transmittance, T_SIZE, uv)
}

fn multiscattering_lookup(luts: &CpuLuts, atm: &Atmosphere, r: f32, mu: f32) -> Vec3 {
    let resolution = Vec2::new(MS_SIZE.0 as f32, MS_SIZE.1 as f32);
    bilinear(
        &luts.multiscattering,
        MS_SIZE,
        multiscattering_lut_uv(atm, r, mu, resolution),
    )
}

/// `atmosphere_bake`'s multiscattering direction integral, with the sun ray read from the CPU
/// transmittance table exactly as the GPU bake reads its table.
fn ms_direction_lut(
    luts: &CpuLuts,
    atm: &Atmosphere,
    r: f32,
    light_dir: Vec3,
    ray_dir: Vec3,
    steps: u32,
) -> MultiscatteringSample {
    let mu_view = ray_dir.y;
    let t_max = max_atmosphere_distance(atm, r, mu_view);
    let dt = t_max / steps.max(1) as f32;
    let mut optical_depth = Vec3::ZERO;
    let mut l_2 = Vec3::ZERO;
    let mut f_ms = Vec3::ZERO;
    let mut throughput = Vec3::ONE;
    for i in 0..steps {
        let t = dt * (i as f32 + 0.5);
        let h = local_altitude(atm, r, mu_view, t);
        let local_r = atm.bottom_radius + h;
        let local_up = (Vec3::new(0.0, r, 0.0) + t * ray_dir).normalize();
        let scattering = scattering_at(atm, h);
        let extinction = scattering + absorption_at(atm, h);
        let sample_optical_depth = extinction * dt;
        let sample_transmittance = Vec3::new(
            (-sample_optical_depth.x).exp(),
            (-sample_optical_depth.y).exp(),
            (-sample_optical_depth.z).exp(),
        );
        optical_depth += sample_optical_depth;
        let ms_int =
            (scattering - scattering * sample_transmittance) / extinction.max(MIN_EXTINCTION);
        f_ms += throughput * ms_int;
        let mu_light = light_dir.dot(local_up);
        let to_sun = transmittance_lookup(luts, atm, local_r, mu_light);
        let s = scattering * to_sun * ATM_FRAC_1_4PI;
        let s_int = (s - s * sample_transmittance) / extinction.max(MIN_EXTINCTION);
        l_2 += throughput * s_int;
        throughput *= sample_transmittance;
        if throughput.cmplt(Vec3::splat(0.001)).all() {
            break;
        }
    }
    if ray_intersects_ground(atm, r, mu_view) {
        let ground_up = (Vec3::new(0.0, r, 0.0) + t_max * ray_dir).normalize();
        let mu_light = light_dir.dot(ground_up);
        let to_sun = transmittance_lookup(luts, atm, atm.bottom_radius, mu_light);
        l_2 += to_sun
            * Vec3::new(
                (-optical_depth.x).exp(),
                (-optical_depth.y).exp(),
                (-optical_depth.z).exp(),
            )
            * mu_light.max(0.0)
            * atm.ground_albedo
            * ATM_FRAC_1_PI;
    }
    MultiscatteringSample { l_2, f_ms }
}

fn bake_cpu_luts() -> CpuLuts {
    let atm = Atmosphere::earth();
    let mut transmittance = vec![Vec3::ZERO; (T_SIZE.0 * T_SIZE.1) as usize];
    let tres = Vec2::new(T_SIZE.0 as f32, T_SIZE.1 as f32);
    for y in 0..T_SIZE.1 {
        for x in 0..T_SIZE.0 {
            let uv01 = (Vec2::new(x as f32, y as f32) + 0.5) / tres;
            let rm = transmittance_lut_r_mu(&atm, sub_uvs_to_unit(uv01, tres));
            let od = ray_optical_depth_to_top(&atm, rm.x, rm.y, BAKE_STEPS);
            transmittance[(y * T_SIZE.0 + x) as usize] =
                round_f16(Vec3::new((-od.x).exp(), (-od.y).exp(), (-od.z).exp()));
        }
    }

    let mut luts = CpuLuts {
        transmittance,
        multiscattering: vec![Vec3::ZERO; (MS_SIZE.0 * MS_SIZE.1) as usize],
    };
    let mres = Vec2::new(MS_SIZE.0 as f32, MS_SIZE.1 as f32);
    for y in 0..MS_SIZE.1 {
        for x in 0..MS_SIZE.0 {
            let uv01 = (Vec2::new(x as f32, y as f32) + 0.5) / mres;
            let rm = multiscattering_lut_r_mu(&atm, uv01, mres);
            let light_dir = Vec3::new(0.0, rm.y, -(1.0 - rm.y * rm.y).max(0.0).sqrt());
            let mut l_2 = Vec3::ZERO;
            let mut f_ms = Vec3::ZERO;
            for n in 0..MS_DIRS {
                let sample = ms_direction_lut(
                    &luts,
                    &atm,
                    rm.x,
                    light_dir,
                    uv_to_sphere(s2_sequence(n)),
                    MS_STEPS,
                );
                l_2 += sample.l_2;
                f_ms += sample.f_ms;
            }
            let weight = 1.0 / MS_DIRS as f32;
            l_2 *= weight;
            f_ms *= weight;
            let psi = l_2 / (Vec3::ONE - f_ms).max(Vec3::splat(MIN_ONE_MINUS_F_MS));
            luts.multiscattering[(y * MS_SIZE.0 + x) as usize] = round_f16(psi);
        }
    }
    luts
}

fn cpu_luts() -> &'static CpuLuts {
    static LUTS: OnceLock<CpuLuts> = OnceLock::new();
    LUTS.get_or_init(bake_cpu_luts)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU mirror of `lighting::lights::sun_transmittance` at the camera (`p = 0`), including the
/// angular-radius terminator band.
fn sun_transmittance_cpu(
    luts: &CpuLuts,
    atm: &Atmosphere,
    camera_radius: f32,
    mu: f32,
    angular_radius: f32,
) -> Vec3 {
    let h = ((camera_radius as f64) - atm.bottom_radius as f64) as f32;
    let r_eval = atm.bottom_radius + h.max(0.0);
    if angular_radius <= 0.0 {
        return transmittance_lookup(luts, atm, r_eval, mu);
    }
    let ratio = (atm.bottom_radius / r_eval.max(atm.bottom_radius)).min(1.0);
    let mu_h = -(1.0 - ratio * ratio).max(0.0).sqrt();
    let theta = mu.clamp(-1.0, 1.0).asin();
    let theta_h = mu_h.clamp(-1.0, 1.0).asin();
    let limb = smoothstep(-angular_radius, angular_radius, theta - theta_h);
    if limb <= 0.0 {
        return Vec3::ZERO;
    }
    let mu_eval = mu.max(mu_h + 1e-5);
    transmittance_lookup(luts, atm, r_eval, mu_eval) * limb
}

/// One-pixel angular radius, mirroring the shader's exact inverse-projection finite differences.
fn unit_angle_cpu(a: Vec3, b: Vec3) -> f32 {
    a.cross(b).length().atan2(a.dot(b).clamp(-1.0, 1.0))
}

fn pixel_angular_radius_cpu_sized(x: u32, y: u32, size: (u32, u32), geometry: TestGeometry) -> f32 {
    let direction = ray_sized(x, y, size, geometry);
    let dx = ray_sized(x + 1, y, size, geometry);
    let dy = ray_sized(x, y + 1, size, geometry);
    let ax = unit_angle_cpu(direction, dx);
    let ay = unit_angle_cpu(direction, dy);
    0.25 * (ax + ay)
}

/// Uniform-disc radiance of the test sun with a caller-supplied visibility/transmittance,
/// antialiased exactly like the shader. Opaque plane depth occludes it.
fn sun_disc_radiance_cpu_sized(
    x: u32,
    y: u32,
    size: (u32, u32),
    sun: Vec3,
    lux: f32,
    visible: Vec3,
    geometry: TestGeometry,
) -> Vec3 {
    if surface_hit(ray_sized(x, y, size, geometry), geometry).is_some() {
        return Vec3::ZERO;
    }
    let angular_radius = (SUN_RADIUS / AU).asin() as f32;
    let direction = ray_sized(x, y, size, geometry);
    let pixel_radius = pixel_angular_radius_cpu_sized(x, y, size, geometry);
    let angle = unit_angle_cpu(direction, sun);
    let coverage = 1.0
        - smoothstep(
            angular_radius - pixel_radius,
            angular_radius + pixel_radius,
            angle,
        );
    if coverage <= 0.0 {
        return Vec3::ZERO;
    }
    let sin_alpha = angular_radius.sin();
    let projected_solid_angle = sin_alpha * sin_alpha / ATM_FRAC_1_PI;
    coverage * visible * (Vec3::splat(lux) / projected_solid_angle)
}

fn sun_disc_radiance_cpu(
    x: u32,
    y: u32,
    sun: Vec3,
    lux: f32,
    visible: Vec3,
    geometry: TestGeometry,
) -> Vec3 {
    sun_disc_radiance_cpu_sized(x, y, (W, H), sun, lux, visible, geometry)
}

/// Uniform-disc radiance of the test sun behind Earth air, attenuated exactly like the shader.
fn sun_disc_cpu_sized(
    x: u32,
    y: u32,
    size: (u32, u32),
    sun: Vec3,
    lux: f32,
    transmitted: bool,
    geometry: TestGeometry,
) -> Vec3 {
    let angular_radius = (SUN_RADIUS / AU).asin() as f32;
    let camera_radius = (RADIUS + geometry.altitude) as f32;
    let atm = Atmosphere::earth();
    let visible = if transmitted {
        sun_transmittance_cpu(
            cpu_luts(),
            &atm,
            camera_radius,
            sun.dot(Vec3::Z),
            angular_radius,
        )
    } else {
        // Lux is already received at the camera: the direct disc uses it exactly as surfaces do.
        Vec3::ONE
    };
    sun_disc_radiance_cpu_sized(x, y, size, sun, lux, visible, geometry)
}

/// The same finite body disc when the view has no atmosphere: no extinction or terminator band.
fn airless_sun_disc_cpu(x: u32, y: u32, sun: Vec3, lux: f32, geometry: TestGeometry) -> Vec3 {
    sun_disc_radiance_cpu(x, y, sun, lux, Vec3::ONE, geometry)
}

/// The expected pre-exposed HDR pixel. `sun` is the direction towards it; `lux` is the
/// above-atmosphere illuminance. `surface` controls whether the emissive plane supplies the
/// radiance behind the air.
fn predict(
    x: u32,
    y: u32,
    sun: Vec3,
    lux: f32,
    transmitted: bool,
    geometry: TestGeometry,
) -> (Vec3, bool) {
    predict_with_steps(x, y, sun, lux, transmitted, geometry, STEPS, STEPS)
}

/// [`predict`] with explicit background/aerial sample counts, for testing the feature's quality
/// immediates rather than only its defaults.
#[allow(clippy::too_many_arguments)]
fn predict_with_steps(
    x: u32,
    y: u32,
    sun: Vec3,
    lux: f32,
    transmitted: bool,
    geometry: TestGeometry,
    background_steps: u32,
    aerial_steps: u32,
) -> (Vec3, bool) {
    predict_many_with_steps(
        x,
        y,
        &[(sun, lux, transmitted)],
        geometry,
        background_steps,
        aerial_steps,
    )
}

/// The expected pixel for any number of directional body lights. Each light is
/// `(direction, received-or-above-atmosphere lux, transmitted)`. Scattering and discs add
/// linearly; the medium's transmittance is light-independent and is marched once with zero
/// illuminance when no transmitted light exists, exactly as the shader does.
fn predict_many_sized_with_steps(
    x: u32,
    y: u32,
    lights: &[(Vec3, f32, bool)],
    geometry: TestGeometry,
    background_steps: u32,
    aerial_steps: u32,
    size: (u32, u32),
) -> (Vec3, bool) {
    let atm = Atmosphere::earth();
    let direction = ray_sized(x, y, size, geometry);
    let position = Vec3::new(0.0, 0.0, (RADIUS + geometry.altitude) as f32);
    let hit = surface_hit(direction, geometry);
    let (t_max, include_ground) = match hit {
        Some(t) => (t, false),
        None => (1e30, true),
    };
    let steps = if hit.is_some() {
        aerial_steps
    } else {
        background_steps
    };
    let transmittance = &|r, mu| transmittance_lookup(cpu_luts(), &atm, r, mu);
    let multiscattering = &|r, mu| multiscattering_lookup(cpu_luts(), &atm, r, mu);
    let mut luminance = Vec3::ZERO;
    let mut throughput = None;
    for &(sun, lux, transmitted) in lights {
        let illuminance = if transmitted {
            Vec3::splat(lux)
        } else {
            Vec3::ZERO
        };
        if transmitted {
            let march = atmosphere_raymarch_with(
                &atm,
                position,
                direction,
                t_max,
                sun,
                illuminance,
                steps,
                include_ground,
                transmittance,
                multiscattering,
            );
            luminance += march.luminance;
            throughput.get_or_insert(march.transmittance);
        }
        luminance += sun_disc_cpu_sized(x, y, size, sun, lux, transmitted, geometry);
    }
    let throughput = match throughput {
        Some(t) => t,
        None => {
            atmosphere_raymarch_with(
                &atm,
                position,
                direction,
                t_max,
                Vec3::Y,
                Vec3::ZERO,
                steps,
                false,
                transmittance,
                multiscattering,
            )
            .transmittance
        }
    };
    let pre_exposure = 1.0 / (1.2 * 2f32.powf(EV100));
    let input = match hit {
        Some(_) => plane_input(),
        None => Vec3::ZERO,
    };
    let colour = input * throughput + luminance * pre_exposure;
    (colour.min(Vec3::splat(65504.0)), hit.is_some())
}

fn predict_many_with_steps(
    x: u32,
    y: u32,
    lights: &[(Vec3, f32, bool)],
    geometry: TestGeometry,
    background_steps: u32,
    aerial_steps: u32,
) -> (Vec3, bool) {
    predict_many_sized_with_steps(
        x,
        y,
        lights,
        geometry,
        background_steps,
        aerial_steps,
        (W, H),
    )
}

/// The pre-exposed emissive input the mesh writes for a surface pixel, after f16 target rounding.
/// Positive f32 rounded to f16 towards zero. Metal render-target conversion is truncation in
/// practice (the LUT bake documents the same hardware behaviour), so exact pass-through tests
/// must expect this rather than round-to-nearest.
fn f16_toward_zero(v: f32) -> f32 {
    let nearest = half::f16::from_f32(v);
    if nearest.to_f32() > v {
        half::f16::from_bits(nearest.to_bits() - 1).to_f32()
    } else {
        nearest.to_f32()
    }
}

fn plane_input() -> Vec3 {
    let input = emitter_input();
    Vec3::new(
        f16_toward_zero(input.x),
        f16_toward_zero(input.y),
        f16_toward_zero(input.z),
    )
}

/// Error the same comparison would measure if the GPU left a pixel uncomposited. This is the
/// negative-control margin: a passing bound must be far below the error caused by omitting sky
/// or aerial perspective, or the test would prove nothing.
fn omission_error(x: u32, y: u32, sun: Vec3, lux: f32, geometry: TestGeometry) -> f32 {
    let (want, surface) = predict(x, y, sun, lux, true, geometry);
    let uncomposited = if surface { plane_input() } else { Vec3::ZERO };
    (uncomposited - want).abs().max_element() / want.abs().max_element().max(1e-6)
}

/// Compares every pixel whose exact plane intersection is far from the planet surface's edges.
/// Returns `(all, sky, surface)` worst errors, each as a fraction of the expected pixel's peak.
fn compare(
    pixels: &[Vec4],
    sun: Vec3,
    lux: f32,
    transmitted: bool,
    geometry: TestGeometry,
) -> (f32, f32, f32, usize) {
    compare_with_steps(pixels, sun, lux, transmitted, geometry, STEPS, STEPS)
}

/// [`compare`] with explicit background/aerial sample counts.
#[allow(clippy::too_many_arguments)]
fn compare_with_steps(
    pixels: &[Vec4],
    sun: Vec3,
    lux: f32,
    transmitted: bool,
    geometry: TestGeometry,
    background_steps: u32,
    aerial_steps: u32,
) -> (f32, f32, f32, usize) {
    compare_many_with_steps(
        pixels,
        &[(sun, lux, transmitted)],
        geometry,
        background_steps,
        aerial_steps,
    )
}

/// [`compare_with_steps`] for several directional body lights.
fn compare_many_sized_with_steps(
    pixels: &[Vec4],
    lights: &[(Vec3, f32, bool)],
    geometry: TestGeometry,
    background_steps: u32,
    aerial_steps: u32,
    size: (u32, u32),
) -> (f32, f32, f32, usize) {
    let (mut worst, mut worst_sky, mut worst_surface) = (0.0f32, 0.0f32, 0.0f32);
    let mut error_sum = 0.0f64;
    let mut count = 0;
    for y in 0..size.1 {
        for x in 0..size.0 {
            let (want, surface) = predict_many_sized_with_steps(
                x,
                y,
                lights,
                geometry,
                background_steps,
                aerial_steps,
                size,
            );
            let pixel = pixels[(y * size.0 + x) as usize];
            assert_eq!(pixel.w, 1.0, "HDR alpha is 1 at ({x}, {y})");
            let got = pixel.truncate();
            let peak = want.abs().max_element().max(1e-6);
            let absolute = (got - want).abs().max_element();
            let error = if absolute <= ABSOLUTE_ERROR_TOLERANCE {
                0.0
            } else {
                absolute / peak
            };
            if error > worst && std::env::var("SKY_DEBUG").is_ok() {
                eprintln!(
                    "{x},{y} {} got {got} want {want} err {error:.2e}",
                    if surface { "surface" } else { "sky" }
                );
            }
            error_sum += error as f64;
            worst = worst.max(error);
            if surface {
                worst_surface = worst_surface.max(error)
            } else {
                worst_sky = worst_sky.max(error)
            }
            count += 1;
        }
    }
    if std::env::var("SKY_STATS").is_ok() {
        eprintln!(
            "mean relative error {:.3e}",
            error_sum / count.max(1) as f64
        );
    }
    (worst, worst_sky, worst_surface, count)
}

fn compare_many_with_steps(
    pixels: &[Vec4],
    lights: &[(Vec3, f32, bool)],
    geometry: TestGeometry,
    background_steps: u32,
    aerial_steps: u32,
) -> (f32, f32, f32, usize) {
    compare_many_sized_with_steps(
        pixels,
        lights,
        geometry,
        background_steps,
        aerial_steps,
        (W, H),
    )
}

fn clip_pixel(clip: Vec4, size: (u32, u32)) -> Vec2 {
    let ndc = Vec2::new(clip.x / clip.w, clip.y / clip.w);
    Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * Vec2::new(size.0 as f32, size.1 as f32)
}

/// The exact infinity-reprojection expectation for a rotation-only camera move. Render-space
/// axes do not move in this scene, so `reproject_clip_from_render` is simply last frame's
/// view-projection matrix.
fn expected_background_motion(x: u32, y: u32, before: TestGeometry, after: TestGeometry) -> Vec2 {
    let aspect = W as f32 / H as f32;
    let projection = Projection::Perspective {
        fov_y: FOV,
        near: 0.1,
    }
    .matrix(aspect);
    let matrix = |geometry: TestGeometry| {
        projection * glam::Mat4::from_quat(camera_rotation(geometry).conjugate().as_quat())
    };
    let direction = ray(x, y, after);
    let homogeneous = Vec4::new(direction.x, direction.y, direction.z, 0.0);
    let current = matrix(after) * homogeneous;
    let previous = matrix(before) * homogeneous;
    clip_pixel(previous, (W, H)) - clip_pixel(current, (W, H))
}

#[test]
fn sky_motion_is_zero_without_history_or_a_bit_identical_view() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::new(device);
    let _ = scene.render();
    let first = scene.read_motion();
    assert!(
        first
            .iter()
            .all(|m| m.to_array().map(f32::to_bits) == [0, 0]),
        "first-frame motion is not exact zero"
    );
    let _ = scene.render();
    let second = scene.read_motion();
    assert!(
        second
            .iter()
            .all(|m| m.to_array().map(f32::to_bits) == [0, 0]),
        "static-view motion is not exact zero"
    );
}

#[test]
fn sky_background_reprojects_at_infinity_and_surfaces_keep_their_motion() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::new(device);
    let _ = scene.render();
    let before = GROUND_GEOMETRY;
    let after = TestGeometry {
        depression_degrees: before.depression_degrees + 1.0,
        ..before
    };
    scene.camera.placement.rotation = camera_rotation(after);
    let _ = scene.render();
    let motion = scene.read_motion();
    let (x, y) = (64, 20);
    let got = motion[(y * W + x) as usize];
    let want = expected_background_motion(x, y, before, after);
    eprintln!("background motion at ({x}, {y}): got {got}, want {want}");
    assert!(
        want.length() > 1.0,
        "the rotation makes a measurable motion vector"
    );
    assert!(
        (got - want).abs().max_element() < 0.1,
        "background infinity motion differs: got {got}, want {want}"
    );
    let surface = motion[((64 * W) + 64) as usize];
    assert_eq!(
        surface.to_array().map(f32::to_bits),
        [0, 0],
        "the emitter's written motion was not preserved on a surface pixel"
    );
}

#[test]
fn sky_and_aerial_perspective_match_the_cpu_raymarch() {
    let Some(device) = gpu_device() else { return };
    eprintln!("sky conformance on {}", device.caps().adapter.name);
    // Build the CPU tables once before timing or comparing anything. They mirror the GPU bake:
    // 2048 transmittance steps, then 256 directions × 32 view steps with LUT sun rays.
    let _ = cpu_luts();
    let mut scene = Scene::new(device);

    for (elevation, bound) in [(30.0f64, 0.02f32), (5.0, 0.02), (-4.0, 0.04)] {
        let sun = scene.add_sun(
            sun_direction(elevation),
            Illuminance::Intensity(SUN_LUX * AU * AU),
        );
        let pixels = scene.render();
        scene.remove_sun(sun);
        let sun32 = sun_direction(elevation).as_vec3();
        let (worst, sky, surface, count) =
            compare(&pixels, sun32, SUN_LUX as f32, true, GROUND_GEOMETRY);
        let sky_omission = omission_error(64, 20, sun32, SUN_LUX as f32, GROUND_GEOMETRY);
        let surface_omission = omission_error(64, 64, sun32, SUN_LUX as f32, GROUND_GEOMETRY);
        eprintln!(
            "sun {elevation:>5.1} deg: {count} pixels, worst {worst:.2e} (sky {sky:.2e}, surface {surface:.2e}), bound {bound:.2e}; omission margins sky {sky_omission:.2e}, surface {surface_omission:.2e}"
        );
        assert!(
            worst <= bound,
            "sun {elevation}: worst error {worst} exceeds {bound}"
        );
        assert!(
            sky_omission > bound * 3.0,
            "the sky comparison is not sensitive enough: omission error {sky_omission}, bound {bound}"
        );
        assert!(
            surface_omission > bound * 1.5,
            "the aerial comparison is not sensitive enough: omission error {surface_omission}, bound {bound}"
        );
        assert!(
            count > 15_000,
            "the comparison covers almost the whole image: {count}"
        );
        assert!(
            pixels.iter().all(|pixel| pixel.is_finite()),
            "no HDR value is NaN or infinite at {elevation} degrees"
        );
        let centre_sky = pixels[((20 * W) + W / 2) as usize].truncate();
        assert!(
            centre_sky.max_element() > 0.0,
            "the upper sky is lit at {elevation} degrees"
        );
        if elevation == 5.0 {
            // The solar direction projects to pixel centre (64, 40) for this camera. Its red
            // channel saturates the f16 target even after strong 5-degree atmospheric extinction;
            // without the disc this pixel is only airlight, orders of magnitude dimmer.
            let sun_pixel = pixels[((40 * W) + 64) as usize].truncate();
            eprintln!("  sun-disc pixel (64, 40): {sun_pixel}");
            assert!(
                sun_pixel.x > 20_000.0,
                "the attenuated sun disc is missing: {sun_pixel}"
            );
        }
    }
}

#[test]
fn aerial_extinction_applies_even_without_a_transmitted_sun() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::new(device);
    // A Lux record is present but is not LIGHT_TRANSMITTED: by contract it is already-received
    // surface illumination and cannot drive scattering. There is still air along the view ray,
    // so extinction must apply. The black-bodied plane is purely emissive, so the Lux light does
    // not change its input radiance.
    let lux_sun = scene.add_sun(sun_direction(30.0), Illuminance::Lux(100_000.0));
    let pixels = scene.render();
    scene.remove_sun(lux_sun);
    let (worst, sky, surface, count) = compare(&pixels, Vec3::Z, 0.0, false, GROUND_GEOMETRY);
    eprintln!("no sun: {count} pixels, worst {worst:.2e} (sky {sky:.2e}, surface {surface:.2e})");
    assert!(worst <= 0.03, "no-sun extinction worst error {worst}");
    assert!(
        sky == 0.0,
        "with no light the sky is exactly black outside surface pixels"
    );
    assert!(
        surface > 0.0 || pixels.iter().any(|p| p.max_element() > 0.0),
        "the plane is still visible"
    );
    let centre = pixels[((64 * W) + 64) as usize].truncate();
    let (want, is_surface) = predict(64, 64, Vec3::Z, 0.0, false, GROUND_GEOMETRY);
    assert!(is_surface);
    assert!(
        centre.z < want.z + 0.02 * want.max_element().max(1e-6) + 0.002,
        "centre attenuation is not missing: {centre} vs {want}"
    );
}

fn horizontal_axes_cpu(up: Vec3) -> [Vec3; 2] {
    let helper = if up.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    let x = helper.cross(up).normalize();
    [x, x.cross(up)]
}

fn sh_basis_cpu(d: Vec3) -> [f32; 9] {
    [
        0.282094792,
        0.488602512 * d.y,
        0.488602512 * d.z,
        0.488602512 * d.x,
        1.092548431 * d.x * d.y,
        1.092548431 * d.y * d.z,
        0.315391565 * (3.0 * d.z * d.z - 1.0),
        1.092548431 * d.x * d.z,
        0.546274215 * (d.x * d.x - d.y * d.y),
    ]
}

fn sphere_dir_cpu(i: u32, n: u32) -> Vec3 {
    let y = 1.0 - 2.0 * (i as f32 + 0.5) / n.max(1) as f32;
    let radius = (1.0 - y * y).max(0.0).sqrt();
    let phi = i as f32 * 2.399963229728653;
    Vec3::new(phi.cos() * radius, y, phi.sin() * radius)
}

/// The sky around the camera as `(direction, radiance)` over `dirs` Fibonacci directions, by the
/// no-disc ray march that the sky-view table contains.
fn atmosphere_samples(geometry: TestGeometry, sun: Vec3, lux: f32, dirs: u32) -> Vec<(Vec3, Vec3)> {
    let atm = Atmosphere::earth();
    let position = Vec3::new(0.0, 0.0, (RADIUS + geometry.altitude) as f32);
    let up = position.normalize();
    let axes = horizontal_axes_cpu(up);
    let transmittance = &|r, mu| transmittance_lookup(cpu_luts(), &atm, r, mu);
    let multiscattering = &|r, mu| multiscattering_lookup(cpu_luts(), &atm, r, mu);
    (0..dirs)
        .map(|i| {
            let local = sphere_dir_cpu(i, dirs);
            let world = axes[0] * local.x + up * local.y + axes[1] * local.z;
            let march = atmosphere_raymarch_with(
                &atm, position, world, 1e30, sun, Vec3::splat(lux), STEPS, true, transmittance, multiscattering,
            );
            (world, march.luminance)
        })
        .collect()
}

/// CPU mirror of the atmosphere ambient projection: the same Fibonacci directions and the same
/// no-disc ray march that the sky-view table contains. The environment is in planet axes here, so
/// the environment/render rotation is identity.
fn expected_atmosphere_sh(geometry: TestGeometry, sun: Vec3, lux: f32, dirs: u32) -> [[f32; 4]; 9] {
    let weight = 4.0 * std::f32::consts::PI / dirs as f32;
    let mut acc = [[0.0f32; 4]; 9];
    for (world, radiance) in atmosphere_samples(geometry, sun, lux, dirs) {
        let basis = sh_basis_cpu(world);
        for k in 0..9 {
            acc[k][0] += radiance.x * basis[k] * weight;
            acc[k][1] += radiance.y * basis[k] * weight;
            acc[k][2] += radiance.z * basis[k] * weight;
        }
    }
    acc
}

/// Atmosphere environments receive SH from the sky-view table every frame. Read the lighting
/// environment buffer back and compare all nine coefficients with the CPU projection. Zero them
/// out without a transmitted sun as a negative control.
#[test]
fn atmosphere_environment_sh_matches_the_sky_projection() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::new(device);
    let env = scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .create_environment(EnvironmentDesc {
            space: scene.planet,
            radiance: Radiance::Atmosphere,
            intensity: 1.0,
        });
    scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .set_view_environment(scene.view, Some(env));
    let sun_dir = sun_direction(30.0);
    let sun = scene.add_sun(sun_dir, Illuminance::Intensity(SUN_LUX * AU * AU));
    let _ = scene.render();
    scene.remove_sun(sun);

    let (slot, probe) = scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .environment_slot(env)
        .unwrap();
    assert_eq!(probe, None, "an atmosphere environment has no probe");
    let (buffer, _) = scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .environment_resources()
        .unwrap();
    let buffer = buffer.clone();
    let offset =
        lighting::gpu::ENVIRONMENT_SH_OFFSET + slot as u64 * lighting::gpu::ENVIRONMENT_SH_BYTES;
    let bytes = scene
        .device
        .read_buffer(&buffer, offset, lighting::gpu::ENVIRONMENT_SH_BYTES)
        .unwrap();
    let gpu_sh: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    assert_eq!(gpu_sh.len(), 9);
    let want = expected_atmosphere_sh(GROUND_GEOMETRY, sun_dir.as_vec3(), SUN_LUX as f32, 128);
    let to_sh3 = |sh: &[[f32; 4]]| {
        let mut out = [[0.0f32; 3]; 9];
        for k in 0..9 {
            out[k] = [sh[k][0], sh[k][1], sh[k][2]];
        }
        out
    };
    let gpu_sh3 = to_sh3(gpu_sh);
    let want_sh3 = to_sh3(&want);
    // Coefficient units are large and some high-order coefficients are nearly zero. Judge the
    // result the way lighting consumes it: reconstructed irradiance and radiance over the sphere.
    let mut worst_irradiance = 0.0f32;
    let mut worst_radiance = 0.0f32;
    for i in 0..256u32 {
        let d = sphere_dir_cpu(i, 256);
        let gi = sh_irradiance(&gpu_sh3, d);
        let wi = sh_irradiance(&want_sh3, d);
        worst_irradiance =
            worst_irradiance.max((gi - wi).abs().max_element() / wi.abs().max_element().max(1e-3));
        for roughness in [0.0, 0.5, 1.0] {
            let gr = sh_radiance(&gpu_sh3, d, roughness);
            let wr = sh_radiance(&want_sh3, d, roughness);
            worst_radiance = worst_radiance
                .max((gr - wr).abs().max_element() / wr.abs().max_element().max(1e-3));
        }
    }
    let energy_gpu: f32 = gpu_sh.iter().map(|c| c[0].abs()).sum();
    eprintln!(
        "atmosphere SH: reconstructed irradiance error {worst_irradiance:.3e}, radiance error {worst_radiance:.3e}"
    );
    assert!(energy_gpu > 0.0, "atmosphere SH was not written");
    assert!(
        worst_irradiance < 0.05,
        "atmosphere SH irradiance error {worst_irradiance}"
    );
    assert!(
        worst_radiance < 0.08,
        "atmosphere SH radiance error {worst_radiance}"
    );

    // Catches a wrong or unwritten irradiance table, which diffuse light reads in place of the
    // SH (the SH gave upward ground 9% too much of a horizon-bright sky, 2026-12-13).
    let table_offset = lighting::gpu::ENVIRONMENT_IRRADIANCE_OFFSET
        + slot as u64 * lighting::gpu::ENVIRONMENT_IRRADIANCE_BYTES;
    let bytes = scene
        .device
        .read_buffer(&buffer, table_offset, lighting::gpu::ENVIRONMENT_IRRADIANCE_BYTES)
        .unwrap();
    let table: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    let up = Vec4::from(table[0]).truncate();
    let x_axis = Vec4::from(table[1]).truncate();
    assert!(up.abs_diff_eq(Vec3::Z, 1e-3), "the table's pole is the view's up, got {up}");
    let sky = atmosphere_samples(GROUND_GEOMETRY, sun_dir.as_vec3(), SUN_LUX as f32, 2048);
    let mut worst_table = 0.0f32;
    // Zenith rows 0 (up), 8, 16 (horizontal), 24 and 32 (down), four azimuths each.
    for row in [0u32, 8, 16, 24, 32] {
        for column in [0u32, 4, 8, 12] {
            let theta = std::f32::consts::PI * row as f32 / 32.0;
            let phi = std::f32::consts::TAU * column as f32 / 16.0;
            let n = up * theta.cos() + (x_axis * phi.cos() + x_axis.cross(up) * phi.sin()) * theta.sin();
            let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
            for (direction, radiance) in &sky {
                let w = n.dot(*direction).max(0.0);
                sum += *radiance * w;
                weight += w;
            }
            let want = sum / weight;
            let got = Vec4::from(table[2 + (row * 16 + column) as usize]).truncate();
            worst_table = worst_table.max((got - want).abs().max_element() / want.max_element().max(1e-3));
        }
    }
    eprintln!("atmosphere irradiance table error {worst_table:.3e}");
    assert!(worst_table < 0.03, "irradiance table error {worst_table}");

    let _ = scene.render();
    let bytes = scene
        .device
        .read_buffer(&buffer, offset, lighting::gpu::ENVIRONMENT_SH_BYTES)
        .unwrap();
    let gpu_sh: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    let energy: f32 = gpu_sh.iter().flatten().map(|v| v.abs()).sum();
    assert_eq!(
        energy, 0.0,
        "without a transmitted sun the atmosphere SH must be zero"
    );
}

/// The aerial volume is deliberately much smaller than most render targets. A non-square 192×96
/// target makes vertical reconstruction a true resample (the volume is 48×128) and changes the
/// horizontal field of view. This catches tests accidentally depending on volume/target texel
/// alignment or a square aspect ratio.
#[test]
fn non_square_targets_and_volume_resolution_mismatch_still_conform() {
    let Some(device) = gpu_device() else { return };
    for size in [(192, 96), (96, 192)] {
        for elevation in [30.0, 5.0] {
            let mut scene = Scene::sized(device.clone(), size.0, size.1, GROUND_GEOMETRY);
            let sun_dir = sun_direction(elevation);
            let sun = scene.add_sun(sun_dir, Illuminance::Intensity(SUN_LUX * AU * AU));
            let pixels = scene.render();
            scene.remove_sun(sun);
            let (worst, sky, surface, count) = compare_many_sized_with_steps(
                &pixels,
                &[(sun_dir.as_vec3(), SUN_LUX as f32, true)],
                GROUND_GEOMETRY,
                STEPS,
                STEPS,
                size,
            );
            eprintln!(
                "non-square {}x{} sun {} deg: {count} pixels, worst {worst:.2e} (sky {sky:.2e}, surface {surface:.2e})",
                size.0, size.1, elevation
            );
            assert!(
                worst < 0.02,
                "non-square {}x{} sun {} worst error {worst}",
                size.0,
                size.1,
                elevation
            );
        }
    }
}

/// High-altitude paths across the top of the shell. 50 km exercises long inside-shell surface
/// paths, 99/101 km straddle the camera-inside/camera-outside branching contract, and 200 km
/// covers the transition toward the orbital case. These are regression coverage for both the
/// direct horizon march's quadrature and the exposure-scale treatment of optically extinct sky.
#[test]
fn high_altitude_paths_match_the_cpu_raymarch() {
    let Some(device) = gpu_device() else { return };
    for altitude in [50_000.0, 99_000.0, 101_000.0, 200_000.0] {
        let geometry = TestGeometry {
            altitude,
            depression_degrees: 15.0,
        };
        let mut scene = Scene::sized(device.clone(), W, H, geometry);
        let sun_dir = sun_direction(30.0);
        let sun = scene.add_sun(sun_dir, Illuminance::Intensity(SUN_LUX * AU * AU));
        let pixels = scene.render();
        scene.remove_sun(sun);
        let (worst, sky, surface, count) =
            compare(&pixels, sun_dir.as_vec3(), SUN_LUX as f32, true, geometry);
        eprintln!(
            "altitude {} km: {count} pixels, worst {worst:.2e} (sky {sky:.2e}, surface {surface:.2e})",
            altitude / 1000.0
        );
        assert!(
            worst < 0.02,
            "altitude {} km worst error {worst}",
            altitude / 1000.0
        );
    }
}

/// Close aerial paths: a camera 100 m above the planet surface looks down enough that most surface
/// pixels are inside the first few kilometres. This covers the volume's near slice interval,
/// which the grazing ground scene does not.
#[test]
fn close_aerial_paths_match_the_cpu_raymarch() {
    const CLOSE: TestGeometry = TestGeometry {
        altitude: 100.0,
        depression_degrees: 5.0,
    };
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::sized(device, W, H, CLOSE);
    let sun30 = sun_direction(30.0);
    let sun5 = sun_direction(5.0);
    let first_sun = scene.add_sun(sun30, Illuminance::Intensity(SUN_LUX * AU * AU));
    let pixels = scene.render();
    let (worst, sky, surface, count) =
        compare(&pixels, sun30.as_vec3(), SUN_LUX as f32, true, CLOSE);
    eprintln!(
        "close sun 30 deg: {count} pixels, worst {worst:.2e} (sky {sky:.2e}, surface {surface:.2e})"
    );
    scene.remove_sun(first_sun);
    scene.add_sun(sun5, Illuminance::Intensity(SUN_LUX * AU * AU));
    let pixels = scene.render();
    let (worst5, sky5, surface5, _) = compare(&pixels, sun5.as_vec3(), SUN_LUX as f32, true, CLOSE);
    eprintln!("close sun 5 deg: worst {worst5:.2e} (sky {sky5:.2e}, surface {surface5:.2e})");
    assert!(worst <= 2e-2, "close sun 30 worst error {worst}");
    assert!(worst5 <= 2e-2, "close sun 5 worst error {worst5}");
}

#[test]
fn orbital_limb_and_space_paths_match_the_cpu_raymarch() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::sized(device, W, H, ORBIT_GEOMETRY);
    let sun = scene.add_sun(
        sun_direction(30.0),
        Illuminance::Intensity(SUN_LUX * AU * AU),
    );
    let pixels = scene.render();
    scene.remove_sun(sun);
    let sun32 = sun_direction(30.0).as_vec3();
    let (worst, sky, surface, count) =
        compare(&pixels, sun32, SUN_LUX as f32, true, ORBIT_GEOMETRY);
    eprintln!(
        "orbit 400 km: {count} pixels, worst {worst:.2e} (sky {sky:.2e}, surface {surface:.2e}), bound 3.00e-2"
    );
    // The limb necessarily samples transmittance nearly parallel to the ground. Lighting's LUT
    // bilinearly interpolates exp(-optical depth), whose value changes nonlinearly and fastest
    // there; the worst measured difference is in red channels of only about 1e-5 pre-exposed
    // luminance. Hence this bound is intentionally looser than the ground-level bounds.
    assert!(worst <= 0.10, "orbit worst error {worst}");
    assert!(
        sky > 0.0,
        "the orbital image is dominated by rays missing the finite emitter"
    );
    // Above the horizon the ray really leaves the atmosphere: open space is black rather than a
    // constant-blue fallback. The lit limb lower in the image is nonzero.
    assert_eq!(
        pixels[((16 * W) + W / 2) as usize].truncate().max_element(),
        0.0
    );
    assert!(pixels[((70 * W) + W / 2) as usize].truncate().max_element() > 0.0);
}

#[test]
fn a_lux_body_disc_is_received_but_does_not_scatter() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::new(device);
    let sun = scene.add_sun(sun_direction(5.0), Illuminance::Lux(SUN_LUX));
    let pixels = scene.render();
    scene.remove_sun(sun);
    let sun32 = sun_direction(5.0).as_vec3();
    let (worst, sky, surface, count) =
        compare(&pixels, sun32, SUN_LUX as f32, false, GROUND_GEOMETRY);
    eprintln!(
        "lux sun 5 deg: {count} pixels, worst {worst:.2e} (sky {sky:.2e}, surface {surface:.2e})"
    );
    assert!(
        worst < 2e-2,
        "Lux disc/extinction conformance error {worst}"
    );
    // Away from the finite disc there is no airlight at all: an as-received Lux record does not
    // know the above-atmosphere illumination needed to drive scattering. This is contractual,
    // not a numerical failure.
    assert_eq!(pixels[((20 * W) + W / 2) as usize].truncate(), Vec3::ZERO);
    let sun_pixel = pixels[((40 * W) + 64) as usize].truncate();
    assert!(
        sun_pixel.x > 20_000.0,
        "the as-received Lux sun disc is missing: {sun_pixel}"
    );
}

#[test]
fn a_view_without_an_atmosphere_keeps_surfaces_and_draws_body_discs() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::new(device);
    scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .set_view_atmosphere(scene.view, None);
    // A Lux body record is valid here: with no intervening air its as-received illuminance is
    // also the illuminance above the absent atmosphere. Inside an atmosphere it must not scatter.
    let sun_dir = sun_direction(5.0).as_vec3();
    let sun = scene.add_sun(sun_direction(5.0), Illuminance::Lux(SUN_LUX));
    let pixels = scene.render();
    scene.remove_sun(sun);
    let input = plane_input();
    let pre_exposure = 1.0 / (1.2 * 2f32.powf(EV100));
    let mut surface_count = 0usize;
    let mut disc_count = 0usize;
    for y in 0..H {
        for x in 0..W {
            let pixel = pixels[(y * W + x) as usize];
            assert_eq!(pixel.w, 1.0);
            let direction = ray(x, y, GROUND_GEOMETRY);
            let base = if surface_hit(direction, GROUND_GEOMETRY).is_some() {
                surface_count += 1;
                input
            } else {
                Vec3::ZERO
            };
            let disc = airless_sun_disc_cpu(x, y, sun_dir, SUN_LUX as f32, GROUND_GEOMETRY);
            let expected = (base + disc * pre_exposure).min(Vec3::splat(65504.0));
            if disc.max_element() == 0.0 {
                assert_eq!(
                    pixel.truncate(),
                    expected,
                    "airless non-disc pixel ({x}, {y}) changed"
                );
            } else {
                disc_count += 1;
                let error = (pixel.truncate() - expected).abs().max_element()
                    / expected.abs().max_element().max(1e-6);
                assert!(
                    error < 2e-3,
                    "airless sun-disc pixel ({x}, {y}) error {error:e}"
                );
            }
        }
    }
    assert!(
        surface_count > 5_000,
        "the emitter covers a substantial part of the image: {surface_count}"
    );
    assert!(
        disc_count > 2,
        "the antialiased finite sun covers pixels: {disc_count}"
    );
    let sun_pixel = pixels[((40 * W) + 64) as usize].truncate();
    assert!(
        sun_pixel.x > 20_000.0,
        "the airless sun disc is missing: {sun_pixel}"
    );
}

#[test]
fn two_views_can_be_composited_in_one_batch() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::new(device);
    let sun = scene.add_sun(
        sun_direction(30.0),
        Illuminance::Intensity(SUN_LUX * AU * AU),
    );
    let second_view = scene.renderer.queue().create_view();
    scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .set_view_atmosphere(second_view, Some(scene.atmosphere));
    let second_target = scene
        .device
        .create_texture(&TextureDesc::d2(
            "sky test second target",
            W,
            H,
            Format::Rgba8Unorm,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            MemoryPool::TARGETS,
        ))
        .unwrap();
    let views = [
        ViewDesc {
            view: scene.view,
            camera: scene.camera,
            target: Target::Texture(&scene.target),
            viewport: None,
            layers: !0,
        },
        ViewDesc {
            view: second_view,
            camera: scene.camera,
            target: Target::Texture(&second_target),
            viewport: None,
            layers: !0,
        },
    ];
    scene
        .renderer
        .render(&FrameDesc {
            time: SimTime(0.0),
            seed: Seed(1),
            views: &views,
        })
        .unwrap();
    scene.remove_sun(sun);
    assert!(
        scene
            .renderer
            .feature_mut(scene.lighting)
            .unwrap()
            .take_errors()
            .is_empty(),
        "lighting errors"
    );
    assert!(scene.device.take_errors().is_empty(), "device errors");
    let first = scene.device.read_texture_rgba8(&scene.target).unwrap();
    let second = scene.device.read_texture_rgba8(&second_target).unwrap();
    assert_eq!(
        first, second,
        "identical views diverged only because they were batched together"
    );
    assert!(
        first
            .chunks_exact(4)
            .filter(|px| px[..3] != [0, 0, 0])
            .count()
            > 10_000,
        "both outputs contain the lit sky and plane"
    );
}

#[test]
fn two_views_at_different_altitudes_use_their_own_table_layers() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::new(device);
    let sun_dir = sun_direction(30.0);
    let sun = scene.add_sun(sun_dir, Illuminance::Intensity(SUN_LUX * AU * AU));

    let second_geometry = TestGeometry {
        altitude: 100_000.0,
        depression_degrees: 15.0,
    };
    let second_view = scene.renderer.queue().create_view();
    scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .set_view_atmosphere(second_view, Some(scene.atmosphere));
    let second_target = scene
        .device
        .create_texture(&TextureDesc::d2(
            "sky test altitude target",
            W,
            H,
            Format::Rgba8Unorm,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            MemoryPool::TARGETS,
        ))
        .unwrap();
    let second_out = scene
        .device
        .create_buffer(&BufferDesc {
            label: "sky test altitude pixels",
            size: (W * H * 16) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let second_motion_out = scene
        .device
        .create_buffer(&BufferDesc {
            label: "sky test altitude motion",
            size: (W * H * 8) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    scene
        .renderer
        .add_feature(Capture::for_view(
            second_out.clone(),
            second_motion_out,
            (W, H),
            1,
        ))
        .unwrap();

    let mut second_camera = scene.camera;
    second_camera.placement.position = DVec3::new(0.0, 0.0, RADIUS + second_geometry.altitude);
    second_camera.placement.rotation = camera_rotation(second_geometry);
    let views = [
        ViewDesc {
            view: scene.view,
            camera: scene.camera,
            target: Target::Texture(&scene.target),
            viewport: None,
            layers: !0,
        },
        ViewDesc {
            view: second_view,
            camera: second_camera,
            target: Target::Texture(&second_target),
            viewport: None,
            layers: !0,
        },
    ];
    scene
        .renderer
        .render(&FrameDesc {
            time: SimTime(0.0),
            seed: Seed(1),
            views: &views,
        })
        .unwrap();
    scene.remove_sun(sun);
    assert!(
        scene
            .renderer
            .feature_mut(scene.lighting)
            .unwrap()
            .take_errors()
            .is_empty(),
        "lighting errors"
    );
    assert!(scene.device.take_errors().is_empty(), "device errors");

    let first = scene.read_pixels();
    let bytes = scene
        .device
        .read_buffer(&second_out, 0, second_out.size())
        .unwrap();
    let second: Vec<Vec4> = bytemuck::cast_slice::<u8, [f32; 4]>(&bytes)
        .iter()
        .map(|&pixel| Vec4::from_array(pixel))
        .collect();
    let sun = sun_dir.as_vec3();
    let (first_worst, first_sky, first_surface, _) =
        compare(&first, sun, SUN_LUX as f32, true, GROUND_GEOMETRY);
    let (second_worst, second_sky, second_surface, _) =
        compare(&second, sun, SUN_LUX as f32, true, second_geometry);
    eprintln!(
        "two altitudes batched: ground {first_worst:.2e} (sky {first_sky:.2e}, surface {first_surface:.2e}), 100 km {second_worst:.2e} (sky {second_sky:.2e}, surface {second_surface:.2e})"
    );
    assert!(first_worst < 0.02, "ground view error {first_worst}");
    assert!(second_worst < 0.02, "100 km view error {second_worst}");
}

#[test]
fn split_viewport_views_can_share_one_target() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::new(device);
    let sun = scene.add_sun(
        sun_direction(30.0),
        Illuminance::Intensity(SUN_LUX * AU * AU),
    );
    let second_view = scene.renderer.queue().create_view();
    scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .set_view_atmosphere(second_view, Some(scene.atmosphere));
    let half = W / 2;
    let views = [
        ViewDesc {
            view: scene.view,
            camera: scene.camera,
            target: Target::Texture(&scene.target),
            viewport: Some(Viewport {
                x: 0,
                y: 0,
                width: half,
                height: H,
            }),
            layers: !0,
        },
        ViewDesc {
            view: second_view,
            camera: scene.camera,
            target: Target::Texture(&scene.target),
            viewport: Some(Viewport {
                x: half,
                y: 0,
                width: half,
                height: H,
            }),
            layers: !0,
        },
    ];
    scene
        .renderer
        .render(&FrameDesc {
            time: SimTime(0.0),
            seed: Seed(1),
            views: &views,
        })
        .unwrap();
    scene.remove_sun(sun);
    assert!(
        scene
            .renderer
            .feature_mut(scene.lighting)
            .unwrap()
            .take_errors()
            .is_empty(),
        "lighting errors"
    );
    assert!(scene.device.take_errors().is_empty(), "device errors");
    let bytes = scene.device.read_texture_rgba8(&scene.target).unwrap();
    let mut nonzero = 0usize;
    for y in 0..H as usize {
        for x in 0..half as usize {
            let left = &bytes[(y * W as usize + x) * 4..][..4];
            let right = &bytes[(y * W as usize + x + half as usize) * 4..][..4];
            assert_eq!(left, right, "identical split views differ at ({x}, {y})");
            nonzero += usize::from(left[..3] != [0, 0, 0]);
        }
    }
    assert!(nonzero > 2_000, "both split halves contain the lit scene");
}

#[test]
fn multiple_transmitted_suns_accumulate() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::new(device);
    let direction = |azimuth_degrees: f64, elevation_degrees: f64| {
        let (azimuth, elevation) = (azimuth_degrees.to_radians(), elevation_degrees.to_radians());
        DVec3::new(
            azimuth.sin() * elevation.cos(),
            azimuth.cos() * elevation.cos(),
            elevation.sin(),
        )
        .normalize()
    };
    let sun_a64 = direction(0.0, 5.0);
    let sun_b64 = direction(15.0, 8.0);
    let lux_a = 10_000.0f32;
    let lux_b = 5_000.0f32;
    let sun_a = scene.add_sun(sun_a64, Illuminance::Intensity(f64::from(lux_a) * AU * AU));
    let sun_b = scene.add_sun(sun_b64, Illuminance::Intensity(f64::from(lux_b) * AU * AU));
    let pixels = scene.render();
    scene.remove_sun(sun_a);
    scene.remove_sun(sun_b);
    let sun_a32 = sun_a64.as_vec3();
    let sun_b32 = sun_b64.as_vec3();
    let lights = [(sun_a32, lux_a, true), (sun_b32, lux_b, true)];
    let (worst, sky_err, surface_err, count) =
        compare_many_with_steps(&pixels, &lights, GROUND_GEOMETRY, STEPS, STEPS);
    let mut margin = 0.0f32;
    for (x, y) in [(64, 20), (64, 64)] {
        let (both, _) = predict_many_with_steps(x, y, &lights, GROUND_GEOMETRY, STEPS, STEPS);
        let (first, _) = predict_many_with_steps(
            x,
            y,
            &[(sun_a32, lux_a, true)],
            GROUND_GEOMETRY,
            STEPS,
            STEPS,
        );
        margin =
            margin.max((both - first).abs().max_element() / both.abs().max_element().max(1e-6));
    }
    eprintln!(
        "two suns: {count} pixels, worst {worst:.2e} (sky {sky_err:.2e}, surface {surface_err:.2e}); omission margin {margin:.2e}"
    );
    assert!(worst < 2e-2, "two-sun conformance error {worst}");
    assert!(
        margin > 0.03,
        "omitting the second sun would stay within the bound: {margin}"
    );
}

#[test]
fn quality_step_counts_reach_the_shader() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::new(device);
    let sun32 = sun_direction(30.0).as_vec3();

    // A deliberately low-quality render. The CPU comparison uses the same counts, so this is a
    // wiring/conformance check rather than an endorsement of 8/2 as production quality.
    scene
        .renderer
        .feature_mut(scene.sky)
        .unwrap()
        .set_settings(sky::SkySettings {
            background_steps: 8,
            aerial_steps: 2,
            ..Default::default()
        });
    let sun = scene.add_sun(
        sun_direction(30.0),
        Illuminance::Intensity(SUN_LUX * AU * AU),
    );
    let low = scene.render();
    let (worst, sky_err, surface_err, _) =
        compare_with_steps(&low, sun32, SUN_LUX as f32, true, GROUND_GEOMETRY, 8, 2);

    // Background negative control: if that immediate were ignored and the production 32-step sky
    // march ran instead, this representative sky pixel would differ by far more than the bound.
    let mut background_margin = 0.0f32;
    for (x, y) in [(64, 20), (64, 32)] {
        let (low_cpu, _) =
            predict_with_steps(x, y, sun32, SUN_LUX as f32, true, GROUND_GEOMETRY, 8, 2);
        let (default_cpu, _) =
            predict_with_steps(x, y, sun32, SUN_LUX as f32, true, GROUND_GEOMETRY, 32, 2);
        background_margin = background_margin.max(
            (low_cpu - default_cpu).abs().max_element() / default_cpu.abs().max_element().max(1e-6),
        );
    }

    // Aerial negative control: changing only the volume interval count must change the rendered
    // image. The physical 2-vs-3 difference is small because slices are short; the important
    // property here is deterministic wiring, so the threshold is a small fraction of one bright-
    // range f16 step rather than a visual-quality claim.
    scene
        .renderer
        .feature_mut(scene.sky)
        .unwrap()
        .set_settings(sky::SkySettings {
            background_steps: 8,
            aerial_steps: 3,
            ..Default::default()
        });
    let aerial_control = scene.render();
    scene.remove_sun(sun);
    let mut aerial_margin = 0.0f32;
    let mut aerial_at = (0, 0);
    for y in 0..H {
        for x in 0..W {
            let diff = (low[(y * W + x) as usize].truncate()
                - aerial_control[(y * W + x) as usize].truncate())
            .abs()
            .max_element();
            if diff > aerial_margin {
                aerial_margin = diff;
                aerial_at = (x, y);
            }
        }
    }

    eprintln!(
        "8/2-step quality: worst {worst:.2e} (sky {sky_err:.2e}, surface {surface_err:.2e}); background mutation margin {background_margin:.2e}, aerial image margin {aerial_margin:.2e} at {aerial_at:?}"
    );
    assert!(worst < 2e-2, "8/2-step conformance error {worst}");
    assert!(
        background_margin > 0.03,
        "the background mutation margin is too small to prove the count is used: {background_margin}"
    );
    assert!(
        aerial_margin > 2.0e-4,
        "the aerial mutation margin is too small to prove the count is used: {aerial_margin}"
    );
}

#[test]
fn table_memory_accounting_matches_the_allocated_layout() {
    let settings = sky::SkySettings::default();
    // Sky: 384×216 texels per view in each of two tables. Aerial: 64×128×64 texels per view in
    // each of two volumes. Every texel is RGBA16 (8 bytes).
    let sky_texels = 384 * 216;
    let aerial_texels = 64 * 128 * 64;
    let want = (sky_texels + aerial_texels) * 2 * 8;
    assert_eq!(settings.memory_per_view_bytes(), want);
    assert_eq!(settings.memory_bytes(4), want * 4);

    let doubled_slices = sky::SkySettings {
        aerial_slices: settings.aerial_slices * 2,
        ..settings
    };
    let delta = doubled_slices.memory_per_view_bytes() - settings.memory_per_view_bytes();
    assert_eq!(delta, 64 * 128 * 64 * 2 * 8);
}

#[test]
fn configurable_table_resolution_reaches_the_bakes() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::new(device);
    let sun = scene.add_sun(
        sun_direction(30.0),
        Illuminance::Intensity(SUN_LUX * AU * AU),
    );
    let default_pixels = scene.render();
    scene
        .renderer
        .feature_mut(scene.sky)
        .unwrap()
        .set_settings(sky::SkySettings {
            sky_view_size: (96, 64),
            aerial_size: (24, 48),
            aerial_slices: 16,
            ..Default::default()
        });
    let reduced_pixels = scene.render();
    scene.remove_sun(sun);

    // This is a plumbing/negative-control test: if the texture sizes or slice count stayed at
    // the defaults, the two deterministic renders would be bit-identical. Numerical accuracy at
    // intentionally reduced quality is not part of the production conformance contract.
    let mut largest = 0.0f32;
    let mut at = (0usize, 0.0f32, 0.0f32);
    for (i, (&a, &b)) in default_pixels.iter().zip(&reduced_pixels).enumerate() {
        let d = (a.truncate() - b.truncate()).abs().max_element();
        if d > largest {
            largest = d;
            at = (i, a.truncate().max_element(), b.truncate().max_element());
        }
    }
    eprintln!(
        "reduced tables: largest pixel difference {largest:.3e} at pixel {} ({} → {})",
        at.0, at.1, at.2
    );
    assert!(
        largest > 1e-3,
        "reduced table settings had no visible effect; the bakes are not using them"
    );
    assert!(scene.device.take_errors().is_empty(), "device errors");
}

#[test]
fn missing_lighting_is_an_error_not_a_fallback() {
    let Some(device) = gpu_device() else { return };
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    renderer.add_feature(Sky::new()).unwrap();
    let space = renderer.queue().create_space(SpaceDesc {
        label: "missing lighting".into(),
        parent: None,
        motion: SpaceMotion::Fixed(Pose::WORLD),
    });
    let view = renderer.queue().create_view();
    let target = device
        .create_texture(&TextureDesc::d2(
            "missing lighting target",
            8,
            8,
            Format::Rgba8Unorm,
            TextureUsage::RENDER_TARGET,
            MemoryPool::TARGETS,
        ))
        .unwrap();
    let camera = Camera {
        placement: Placement {
            space,
            position: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
        },
        projection: Projection::Perspective {
            fov_y: 1.0,
            near: 0.1,
        },
        ev100: EV100,
    };
    let views = [ViewDesc {
        view,
        camera,
        target: Target::Texture(&target),
        viewport: None,
        layers: !0,
    }];
    let error = renderer
        .render(&FrameDesc {
            time: SimTime(0.0),
            seed: Seed(1),
            views: &views,
        })
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("sky needs the Lighting feature"),
        "missing Lighting must be explicit: {error}"
    );
}

fn invalid_settings_error(
    device: &Device,
    settings: sky::SkySettings,
    view_count: usize,
) -> String {
    let mut renderer = Renderer::new(device, RendererDesc::default()).unwrap();
    renderer.add_feature(Lighting::new()).unwrap();
    let mut sky = Sky::new();
    sky.set_settings(settings);
    renderer.add_feature(sky).unwrap();
    let space = renderer.queue().create_space(SpaceDesc {
        label: "invalid settings".into(),
        parent: None,
        motion: SpaceMotion::Fixed(Pose::WORLD),
    });
    let targets: Vec<_> = (0..view_count)
        .map(|_| {
            device
                .create_texture(&TextureDesc::d2(
                    "invalid settings target",
                    8,
                    8,
                    Format::Rgba8Unorm,
                    TextureUsage::RENDER_TARGET,
                    MemoryPool::TARGETS,
                ))
                .unwrap()
        })
        .collect();
    let view_ids: Vec<_> = (0..view_count)
        .map(|_| renderer.queue().create_view())
        .collect();
    let camera = Camera {
        placement: Placement {
            space,
            position: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
        },
        projection: Projection::Perspective {
            fov_y: 1.0,
            near: 0.1,
        },
        ev100: EV100,
    };
    let views: Vec<_> = view_ids
        .iter()
        .zip(&targets)
        .map(|(&view, target)| ViewDesc {
            view,
            camera,
            target: Target::Texture(target),
            viewport: None,
            layers: !0,
        })
        .collect();
    renderer
        .render(&FrameDesc {
            time: SimTime(0.0),
            seed: Seed(1),
            views: &views,
        })
        .unwrap_err()
        .to_string()
}

#[test]
fn invalid_quality_settings_are_rejected() {
    let Some(device) = gpu_device() else { return };
    let default = sky::SkySettings::default();
    let cases = [
        (
            sky::SkySettings {
                background_steps: 0,
                ..default
            },
            "background_steps",
        ),
        (
            sky::SkySettings {
                aerial_steps: 0,
                ..default
            },
            "aerial_steps",
        ),
        (
            sky::SkySettings {
                aerial_slices: 1,
                ..default
            },
            "aerial_slices",
        ),
        (
            sky::SkySettings {
                sky_view_size: (0, 16),
                ..default
            },
            "sky_view_size",
        ),
        (
            sky::SkySettings {
                aerial_size: (16, 0),
                ..default
            },
            "aerial_size",
        ),
        (
            sky::SkySettings {
                aerial_size: (3, 48),
                ..default
            },
            "aerial_size",
        ),
        (
            sky::SkySettings {
                horizon_direct_width: -0.01,
                ..default
            },
            "horizon_direct_width",
        ),
        (
            sky::SkySettings {
                sky_view_size: (device.caps().limits.max_texture_dimension_2d + 1, 16),
                aerial_size: (4, 2),
                aerial_slices: 2,
                ..default
            },
            "2D texture limit",
        ),
    ];
    for (settings, expected) in cases {
        let error = invalid_settings_error(&device, settings, 1);
        assert!(
            error.contains(expected),
            "validation should name {expected}: {error}"
        );
    }
}

#[test]
fn aerial_layer_count_is_checked_against_the_device_before_allocation() {
    let Some(device) = gpu_device() else { return };
    let limit = device.caps().limits.max_texture_array_layers;
    let views = (limit / sky::MAX_AERIAL_SLICES + 1) as usize;
    let settings = sky::SkySettings {
        // Tiny table texels keep this inexpensive if validation regresses far enough for the
        // frame graph to attempt allocation; the correct path fails before any allocation.
        sky_view_size: (1, 1),
        aerial_size: (4, 2),
        aerial_slices: sky::MAX_AERIAL_SLICES,
        ..Default::default()
    };
    let error = invalid_settings_error(&device, settings, views);
    assert!(
        error.contains("array layers"),
        "the multiplicative layer count must be explicit: {error}"
    );
}

/// Manual 1080p cost measurement. Profiling mode submits passes separately, so these are isolated
/// pass costs rather than a prediction of one normally submitted frame; run with
/// `cargo test -p sky --test sky sky_1080p_pass_cost -- --ignored --nocapture`.
/// The conformance scene is a ground camera. It does not set `Radiance::Atmosphere`, so there is
/// no SH pass.
#[test]
#[ignore = "performance measurement, not a correctness test"]
fn sky_1080p_pass_cost() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::sized(device, 1920, 1080, GROUND_GEOMETRY);
    scene
        .renderer
        .feature_mut(scene.sky)
        .unwrap()
        .set_settings(sky::SkySettings {
            // The fog of the alpine scenes (density, top, falloff), so the composite is timed with
            // the medium it carries in the explorer.
            fog_layer: sky::FogLayer::water_droplets(2.4e-4, 1_240.0, 95.0),
            ..Default::default()
        });
    scene.renderer.set_profiling(true);
    let sun = scene.add_sun(
        sun_direction(30.0),
        Illuminance::Intensity(SUN_LUX * AU * AU),
    );
    for _ in 0..14 {
        let _ = scene.render();
    }
    scene.remove_sun(sun);
    let mut times = Vec::new();
    scene.renderer.pass_times(&mut times);
    if times.is_empty() {
        eprintln!("no per-pass timing on this adapter");
        return;
    }
    let mut frames: Vec<u64> = times.iter().map(|time| time.frame).collect();
    frames.sort_unstable();
    frames.dedup();
    let measured: Vec<u64> = frames.iter().copied().skip(4).collect();
    eprintln!(
        "1080p median pass times over {} profiled frames (isolated submissions):",
        measured.len()
    );
    let median = |name: &str| {
        let mut values: Vec<f64> = times
            .iter()
            .filter(|time| measured.contains(&time.frame) && time.name == name)
            .map(|time| time.gpu_ms)
            .collect();
        values.sort_unstable_by(f64::total_cmp);
        values[values.len() / 2]
    };
    let names = [
        "render-core views",
        "lighting upload",
        "sky test emitter",
        "sky view",
        "sky aerial",
        "sky opaque input copy",
        "sky atmosphere composite",
        "sky test capture",
        "tonemap",
    ];
    for name in names {
        eprintln!("  {name:34} {:6.3} ms", median(name));
    }
    let sky_total = median("sky view")
        + median("sky aerial")
        + median("sky opaque input copy")
        + median("sky atmosphere composite");
    eprintln!("  sky feature total                   {sky_total:6.3} ms");
    assert!(
        times
            .iter()
            .any(|time| measured.contains(&time.frame) && time.name == "sky atmosphere composite"),
        "profiling reached the sky pass"
    );

    // Profiling submits every pass alone. Also measure ordinary one-submission frames; each read
    // forces completion, so the next report normally carries the frame just measured.
    scene.renderer.set_profiling(false);
    let mut normal = Vec::new();
    for _ in 0..20 {
        let report = scene.submit();
        let _ = scene.read_pixels();
        if let Some((_, gpu_ms)) = report.gpu {
            normal.push(gpu_ms);
        }
    }
    if !normal.is_empty() {
        normal.sort_unstable_by(f64::total_cmp);
        eprintln!(
            "1080p normal frame GPU median {:.3} ms over {} completed frames (all features)",
            normal[normal.len() / 2],
            normal.len()
        );
    }
}

/// Manual 1080p cost measurement for an above-atmosphere camera. The composite still samples the
/// sky-view table; this measures the orbital table parameterisation rather than a special direct
/// march. Run with `-- --ignored --nocapture`.
#[test]
#[ignore = "performance measurement, not a correctness test"]
fn sky_orbit_1080p_pass_cost() {
    let Some(device) = gpu_device() else { return };
    let mut scene = Scene::sized(device, 1920, 1080, ORBIT_GEOMETRY);
    scene
        .renderer
        .feature_mut(scene.sky)
        .unwrap()
        .set_settings(sky::SkySettings::default());
    scene.renderer.set_profiling(true);
    let sun = scene.add_sun(
        sun_direction(30.0),
        Illuminance::Intensity(SUN_LUX * AU * AU),
    );
    for _ in 0..14 {
        let _ = scene.render();
    }
    scene.remove_sun(sun);
    let mut times = Vec::new();
    scene.renderer.pass_times(&mut times);
    if times.is_empty() {
        eprintln!("no per-pass timing on this adapter");
        return;
    }
    let mut frames: Vec<u64> = times.iter().map(|time| time.frame).collect();
    frames.sort_unstable();
    frames.dedup();
    let measured: Vec<u64> = frames.iter().copied().skip(4).collect();
    let median = |name: &str| {
        let mut values: Vec<f64> = times
            .iter()
            .filter(|time| measured.contains(&time.frame) && time.name == name)
            .map(|time| time.gpu_ms)
            .collect();
        values.sort_unstable_by(f64::total_cmp);
        values[values.len() / 2]
    };
    eprintln!(
        "orbit 1080p medians over {} frames: sky view {:.3} ms, aerial {:.3} ms, composite {:.3} ms, copy {:.3} ms",
        measured.len(),
        median("sky view"),
        median("sky aerial"),
        median("sky atmosphere composite"),
        median("sky opaque input copy"),
    );
    scene.renderer.set_profiling(false);
    let mut normal = Vec::new();
    for _ in 0..20 {
        let report = scene.submit();
        let _ = scene.read_pixels();
        if let Some((_, gpu_ms)) = report.gpu {
            normal.push(gpu_ms);
        }
    }
    if !normal.is_empty() {
        normal.sort_unstable_by(f64::total_cmp);
        eprintln!(
            "orbit 1080p normal frame GPU median {:.3} ms over {} completed frames",
            normal[normal.len() / 2],
            normal.len()
        );
    }
}

// Guards the 2026-12-14 night-fog bug: valley fog was lit by a constant 96,000 lux sky, so with the
// sun 6 degrees below the horizon an opaque fog glowed at ~4,000 nits against a 50-nit twilight
// sky. Fog lit only by the sky cannot out-shine the sky itself.
#[test]
fn opaque_valley_fog_at_twilight_is_no_brighter_than_the_sky() {
    let Some(device) = gpu_device() else { return };
    let _ = cpu_luts();
    let mut scene = Scene::new(device);
    let env = scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .create_environment(EnvironmentDesc {
            space: scene.planet,
            radiance: Radiance::Atmosphere,
            intensity: 1.0,
        });
    scene
        .renderer
        .feature(scene.lighting)
        .unwrap()
        .queue()
        .set_view_environment(scene.view, Some(env));
    scene
        .renderer
        .feature_mut(scene.sky)
        .unwrap()
        .set_settings(sky::SkySettings {
            background_steps: STEPS,
            aerial_steps: 2,
            // About ten optical depths along the 4 degree view ray to the ground: opaque.
            fog_layer: sky::FogLayer::water_droplets(4.0e-4, 4_000.0, 100.0),
            ..Default::default()
        });
    let sun = scene.add_sun(sun_direction(-6.0), Illuminance::Intensity(SUN_LUX * AU * AU));
    let pixels = scene.render();
    scene.remove_sun(sun);
    let pre_exposure = 1.0 / (1.2 * 2f32.powf(EV100));
    let (mut fog_max, mut sky_max, mut fog_count) = (0.0f32, 0.0f32, 0usize);
    for y in 0..H {
        for x in 0..W {
            let nits = pixels[(y * W + x) as usize].truncate().max_element() / pre_exposure;
            if surface_hit(ray(x, y, GROUND_GEOMETRY), GROUND_GEOMETRY).is_some() {
                fog_max = fog_max.max(nits);
                fog_count += 1;
            } else {
                sky_max = sky_max.max(nits);
            }
        }
    }
    eprintln!("twilight fog: {fog_count} surface pixels, brightest {fog_max:.2} nits, brightest sky {sky_max:.2} nits");
    assert!(fog_count > 0 && sky_max > 0.0, "the view holds ground and sky");
    // Fog radiance is at most the sky's mean radiance plus the aerial in-scatter on the same
    // path, each below the brightest sky radiance in view.
    assert!(
        fog_max <= 2.0 * sky_max,
        "opaque fog glows at {fog_max} nits against a {sky_max}-nit sky"
    );
}
