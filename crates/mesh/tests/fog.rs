//! The fog layer (`lighting::fog`) in the sky composite against the reference path tracer, on a
//! black plane tangent to an Earth-sized planet. The plane reflects nothing, so what is compared
//! is the medium alone: the fog's own inscatter, plus the atmosphere's, as the camera sees it.
//! Each case is rendered with and without fog in both pipelines; the fog-only radiance is the
//! difference. The tracer runs single-scattering (`max_bounces` 0: one gather per collision)
//! and full, so the multiple-scattering share is measured, and the raster is read against both.
//!
//! Run with `-- --nocapture` for the per-region numbers.

use glam::{DQuat, DVec3, Vec2, Vec3};
use lighting::{AtmosphereDesc, DirectionalLight, FogLayer, Illuminance, Lighting, Source, AU, SUN_INTENSITY_CD};
use material::{Materials, OpenPbr};
use mesh::{MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::graph::FrameGraph;
use render_core::precision::Pose;
use render_core::shaders::atmosphere::Atmosphere;
use render_core::*;
use trace::{PathSettings, PathTracer, TraceAnchor, TraceGeometry, TraceMode};

mod common;
use common::Capture;

const W: u32 = 96;
const H: u32 = 96;
const FOV: f32 = 1.2;
const EV100: f32 = 14.0;
const R: f64 = 6_360_000.0;
const SUN_RADIUS: f64 = 6.957e8;
/// The plane's side. Beyond 10 km the fog is opaque at the densities below, and the planet's
/// drop under the flat plane (8 m at 10 km) is small against the fog's scale.
const PLANE: f32 = 60_000.0;

/// `trace::hit` for one flat black material (the plane): no reflection, so no surface radiance.
const HIT: &str = r#"
import shaders::surface::{Dual3, SurfaceInput, dual2_const, dual3_footprint};
import material::rock::RockMicroRelief;
import material::openpbr::{OpenPbrParams, openpbr_evaluate};
import trace::geometry::{TraceSurface, trace_constant};

fn w(i: u32) -> f32 { return bitcast<f32>(trace_constant(i)); }
fn w3(i: u32) -> vec3f { return vec3f(w(i), w(i + 1u), w(i + 2u)); }

fn params() -> OpenPbrParams {
    return OpenPbrParams(
        w3(0u), w(3u), w3(4u), w(7u), w3(8u), w(11u), w3(12u), w(15u), w3(16u), w(19u),
        w(20u), w(21u), w(22u), w(23u), w(24u), w(25u), w(26u), w(27u), w(28u), w(29u), w(30u), w(31u), w(32u), w(33u), w(34u), w(35u),
        vec4f(w(36u), w(37u), w(38u), w(39u)), vec2f(w(40u), w(41u)),
        trace_constant(42u), trace_constant(43u), trace_constant(44u), trace_constant(45u), trace_constant(46u), trace_constant(47u),
    );
}

fn trace_hit_surface(primitive: u32, bary: vec2f, p: Dual3, ng: vec3f, v: vec3f, instance: u32) -> TraceSurface {
    let uv = dual2_const(vec2f(0.0));
    let input = SurfaceInput(p, ng, vec4f(1.0, 0.0, 0.0, 1.0), uv, uv, vec4f(1.0), true, dual3_footprint(p), v, 0u, 0u, primitive);
    return TraceSurface(openpbr_evaluate(input, params()), 1.0, RockMicroRelief(0.0, 1.0, 0.5, 0.0, vec3f(0.0, 0.0, 1.0)));
}

fn trace_hit_vertex_normals(primitive: u32, instance: u32) -> mat3x3f {
    return mat3x3f(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, 1.0));
}
"#;

struct FlatHit;

impl RenderFeature for FlatHit {
    fn name(&self) -> &'static str {
        "flat hit"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> std::result::Result<(), FeatureError> {
        ctx.shaders.add("trace::hit", HIT);
        ctx.build_in(&[Phase::Post]);
        Ok(())
    }
    fn build(&mut self, _: &mut FrameGraph, _: &BuildContext) -> std::result::Result<(), FeatureError> {
        Ok(())
    }
    fn execute(&self, _: u32, _: &mut render_core::graph::PassContext) -> std::result::Result<(), FeatureError> {
        Ok(())
    }
}

fn black() -> OpenPbr {
    OpenPbr { base_color: Vec3::ZERO, specular_weight: 0.0, base_diffuse_roughness: 0.0, ..Default::default() }
}

/// One view of the plane: where the camera is and which way it looks.
#[derive(Clone, Copy)]
struct Shot {
    /// Camera altitude above the plane, m.
    altitude: f64,
    /// Angle of the view axis below the horizontal, radians.
    depression: f64,
    /// Azimuth of the view axis from the sun's, radians (0 looks toward the sun).
    azimuth: f64,
    /// The sun's elevation, radians.
    sun_elevation: f64,
}

impl Shot {
    fn forward(&self) -> DVec3 {
        // The sun lies toward +x.
        DVec3::new(self.depression.cos() * self.azimuth.cos(), self.depression.cos() * self.azimuth.sin(), -self.depression.sin())
    }
    fn rotation(&self) -> DQuat {
        // Camera axes: right, up (the planet's up as far as it can be), and back (the camera looks along -z).
        let forward = self.forward();
        let right = forward.cross(DVec3::Z).normalize();
        let up = right.cross(forward);
        DQuat::from_mat3(&glam::DMat3::from_cols(right, up, -forward))
    }
    /// The world direction of the ray through pixel (x, y).
    fn ray(&self, x: u32, y: u32) -> Vec3 {
        let t = (FOV * 0.5).tan();
        let ndc = Vec2::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
        let camera = Vec3::new(ndc.x * t, ndc.y * t, -1.0).normalize();
        (self.rotation().as_quat() * camera).normalize()
    }
}

struct Rig {
    device: Device,
    renderer: Renderer,
    target: Texture,
    capture: FeatureId<Capture>,
    lighting: FeatureId<Lighting>,
    tracer: Option<FeatureId<PathTracer>>,
    view: ViewId,
    camera: Camera,
}

fn rig(shot: Shot, fog: FogLayer, max_bounces: Option<u32>) -> Rig {
    rig_flags(shot, fog, max_bounces.unwrap_or(0), false, false, max_bounces.is_some())
}

fn rig_flags(shot: Shot, fog: FogLayer, max_bounces: u32, no_sun: bool, no_sky: bool, traced: bool) -> Rig {
    let max_bounces = traced.then_some(max_bounces);
    let device = Device::new(&DeviceDesc { label: "fog".into(), ..Default::default() }).expect("a GPU");
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    let out = device.create_buffer(&BufferDesc { label: "capture", size: (W * H * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let materials = renderer.add_feature(Materials::new()).unwrap();
    let lighting = renderer.add_feature(Lighting::new()).unwrap();
    let meshes = renderer.add_feature(Meshes::new()).unwrap();
    let mut sky = sky::Sky::new();
    sky.set_settings(sky::SkySettings { fog_layer: fog, ..Default::default() });
    renderer.add_feature(sky).unwrap();
    let tracer = max_bounces.map(|max_bounces| {
        renderer.add_feature(FlatHit).unwrap();
        let mut tracer = PathTracer::new(PathSettings { samples_per_frame: 32, target_samples: 1024, max_bounces, no_sun, no_sky, ..Default::default() });
        tracer.set_fog_layer(fog);
        renderer.add_feature(tracer).unwrap()
    });
    let capture = renderer.add_feature(Capture::new(out, (W, H))).unwrap();
    renderer.add_feature(post::Tonemap::new(&[Format::Rgba8Unorm], post::Display::default())).unwrap();
    let q = renderer.queue();
    let planet = q.create_space(SpaceDesc { label: "planet".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let view = q.create_view();
    let m = renderer.feature(materials).unwrap().queue().create(black());
    let ground = MeshData::plane(PLANE, 8);
    let gq = renderer.feature(meshes).unwrap().queue();
    let plane = gq.create_mesh(ground.clone());
    gq.create_instance(MeshInstance {
        mesh: plane,
        material: m,
        placement: Placement { space: planet, position: DVec3::new(0.0, 0.0, R), rotation: DQuat::IDENTITY },
        scale: Vec3::ONE,
        cast_shadows: false,
    });
    let lq = renderer.feature(lighting).unwrap().queue();
    let atmosphere = lq.create_atmosphere(AtmosphereDesc { space: planet, medium: Atmosphere::earth() });
    lq.set_view_atmosphere(view, Some(atmosphere));
    // A sun on the +x side at the shot's elevation, 1 AU away from the camera.
    let toward = DVec3::new(shot.sun_elevation.cos(), 0.0, shot.sun_elevation.sin());
    let at = DVec3::new(0.0, 0.0, R + shot.altitude) + toward * AU;
    let sun_space = q.create_space(SpaceDesc { label: "sun".into(), parent: Some(planet), motion: SpaceMotion::Fixed(Pose { position: at, rotation: DQuat::IDENTITY }) });
    lq.create(DirectionalLight {
        source: Source::Body { space: sun_space, radius: SUN_RADIUS },
        illuminance: Illuminance::Intensity(SUN_INTENSITY_CD),
        color: [1.0; 3],
        shadows: None,
    });
    let target = device.create_texture(&TextureDesc::d2("target", W, H, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap();
    let camera = Camera {
        placement: Placement { space: planet, position: DVec3::new(0.0, 0.0, R + shot.altitude), rotation: shot.rotation() },
        projection: Projection::Perspective { fov_y: FOV, near: 0.1 },
        ev100: EV100,
    };
    let rig = Rig { device, renderer, target, capture, lighting, tracer, view, camera };
    if let Some(id) = rig.tracer {
        // The plane in render space: the camera at the origin, the plane `altitude` below it.
        let z = -(shot.altitude as f32);
        let vertices: Vec<[f32; 3]> = ground.vertices.iter().map(|v| [v.position[0], v.position[1], v.position[2] + z]).collect();
        let buffer = |label, bytes: &[u8], usage| {
            let b = rig.device.create_buffer(&BufferDesc { label, size: bytes.len() as u64, usage: usage | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS }).unwrap();
            rig.device.write_buffer(&b, 0, bytes);
            b
        };
        let gpu = black().gpu();
        let words: &[u32] = bytemuck::cast_slice(bytemuck::bytes_of(&gpu));
        let geometry = TraceGeometry {
            vertices: buffer("vertices", bytemuck::cast_slice(&vertices), BufferUsage::BLAS_INPUT | BufferUsage::STORAGE),
            indices: buffer("indices", bytemuck::cast_slice(&ground.indices), BufferUsage::BLAS_INPUT | BufferUsage::STORAGE),
            attributes: buffer("attributes", &[0u8; 16], BufferUsage::STORAGE),
            constants: buffer("material", bytemuck::cast_slice(words), BufferUsage::STORAGE),
            vertex_count: vertices.len() as u32,
            triangle_count: ground.indices.len() as u32 / 3,
            view: 0,
            generation: 1,
            ranges: vec![],
            anchor: TraceAnchor { camera: [0.0, 0.0, R + shot.altitude], root_rotation: [0.0, 0.0, 0.0, 1.0] },
            mode: TraceMode::Match,
            absent_skirt: 0,
            absent_far: 0,
            buffer_bytes: 0,
        };
        let mut renderer = rig.renderer;
        renderer.feature_mut(id).unwrap().set_geometry(geometry);
        return Rig { renderer, ..rig };
    }
    rig
}

impl Rig {
    fn frame(&mut self, t: f64) {
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        self.renderer.render(&FrameDesc { time: SimTime(t), seed: Seed(1), views: &views }).unwrap();
        let errors = self.renderer.feature_mut(self.lighting).unwrap().take_errors();
        assert!(errors.is_empty(), "lighting: {errors:?}");
        assert!(self.device.take_errors().is_empty());
    }

    /// The composite's radiance in nits per pixel, the mean of `frames` frames (the fog march's
    /// jitter changes every frame, as it does for the explorer's temporal resolve).
    fn raster(&mut self, frames: u32) -> Vec<Vec3> {
        let pre = 1.0 / (1.2 * 2f32.powf(EV100));
        let mut sum = vec![Vec3::ZERO; (W * H) as usize];
        for f in 0..frames {
            self.frame(f as f64);
            let out = &self.renderer.feature(self.capture).unwrap().out;
            let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
            for (s, p) in sum.iter_mut().zip(bytemuck::cast_slice::<u8, [f32; 4]>(&bytes)) {
                *s += Vec3::new(p[0], p[1], p[2]) / pre / frames as f32;
            }
        }
        sum
    }

    /// The path tracer's mean radiance in nits per pixel.
    fn traced(&mut self) -> Vec<Vec3> {
        let id = self.tracer.expect("a traced rig");
        for f in 0..400 {
            self.frame(f as f64);
            if self.renderer.feature(id).unwrap().converged() {
                break;
            }
        }
        let tracer = self.renderer.feature(id).unwrap();
        assert!(tracer.converged(), "the tracer reached its sample count");
        tracer.read_mean(&self.device).unwrap().mean.iter().map(|m| Vec3::from(*m)).collect()
    }
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Pixel regions of one shot: the plane at 0 to 1.5 km, 1.5 to 4 km and 4 to 15 km from the
/// camera, and the sky from 1.5 to 10 degrees and above 10 degrees of elevation. Rays that meet
/// the plane farther than 15 km, or within 1.5 degrees of the horizon, are left out: past 15 km
/// the flat plane is 18 m above the planet's surface and the plane ends at 30 km, so the raster's
/// analytic ground and the tracer's escaping rays differ for reasons unrelated to the fog.
const REGIONS: [&str; 5] = ["plane <1.5 km", "plane 1.5-4 km", "plane 4-15 km", "sky 1.5-10 deg", "sky >10 deg"];

fn region(shot: Shot, x: u32, y: u32) -> Option<usize> {
    let d = shot.ray(x, y);
    let elevation = d.z.asin().to_degrees();
    if d.z < 0.0 {
        let distance = shot.altitude as f32 / -d.z;
        if distance > 15_000.0 {
            None
        } else if distance < 1_500.0 {
            Some(0)
        } else if distance < 4_000.0 {
            Some(1)
        } else {
            Some(2)
        }
    } else if elevation < 1.5 {
        None
    } else if elevation < 10.0 {
        Some(3)
    } else {
        Some(4)
    }
}

/// Mean luminance of `image` over each region (NaN where the region is empty), and the pixel counts.
fn region_means(shot: Shot, image: &[Vec3]) -> ([f32; 5], [usize; 5]) {
    let (mut sum, mut count) = ([0.0f32; 5], [0usize; 5]);
    for y in 0..H {
        for x in 0..W {
            if let Some(r) = region(shot, x, y) {
                sum[r] += luminance(image[(y * W + x) as usize]);
                count[r] += 1;
            }
        }
    }
    let mut mean = [f32::NAN; 5];
    for r in 0..5 {
        if count[r] > 0 {
            mean[r] = sum[r] / count[r] as f32;
        }
    }
    (mean, count)
}

fn fog_only(with: &[Vec3], without: &[Vec3]) -> Vec<Vec3> {
    with.iter().zip(without).map(|(a, b)| *a - *b).collect()
}

/// One shot against the tracer: prints and returns the fog-only radiance per region as
/// `[raster, tracer single scattering, tracer full]`.
fn compare(name: &str, shot: Shot, fog: FogLayer) -> ([[f32; 5]; 3], [usize; 5]) {
    let none = FogLayer::none();
    let raster = fog_only(&rig(shot, fog, None).raster(8), &rig(shot, none, None).raster(1));
    let single = fog_only(&rig(shot, fog, Some(0)).traced(), &rig(shot, none, Some(0)).traced());
    let full = fog_only(&rig(shot, fog, Some(24)).traced(), &rig(shot, none, Some(0)).traced());
    let (r, count) = region_means(shot, &raster);
    let (s, _) = region_means(shot, &single);
    let (f, _) = region_means(shot, &full);
    eprintln!("{name}");
    for i in 0..5 {
        if count[i] > 0 {
            eprintln!(
                "  {:15} {:4} px  fog-only nits: raster {:10.2}  tracer single {:10.2}  tracer full {:10.2}  | raster/full {:5.2}  single/full {:5.2}",
                REGIONS[i], count[i], r[i], s[i], f[i], r[i] / f[i], s[i] / f[i]
            );
        }
    }
    ([r, s, f], count)
}

#[test]
fn raster_fog_against_the_path_tracer() {
    // A layer a few hundred metres deep with a vertical optical depth of 0.3 and a horizontal
    // visibility of about 4 km: the regime of the explorer's valley fog, with the camera above it.
    let fog = FogLayer::water_droplets(1.0e-3, 300.0, 60.0);
    let degrees = f64::to_radians;
    for (label, sun, azimuth) in [("sun 30 deg, looking toward it", 30.0, 0.0), ("sun 30 deg, looking away", 30.0, 180.0), ("sun 4 deg, looking toward it", 4.0, 0.0), ("sun 4 deg, looking away", 4.0, 180.0), ("sun -2 deg, looking away", -2.0, 180.0)] {
        let shot = Shot { altitude: 600.0, depression: degrees(14.0), azimuth: degrees(azimuth), sun_elevation: degrees(sun) };
        compare(label, shot, fog);
    }
}


#[test]
fn tmp_terms() {
    let var = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let fog = FogLayer::water_droplets(var("FOG_SIGMA", 1.0e-3) as f32, 300.0, 60.0);
    let shot = Shot { altitude: var("FOG_ALT", 600.0), depression: var("FOG_DEP", 14.0).to_radians(), azimuth: var("FOG_AZ", 0.0).to_radians(), sun_elevation: var("FOG_SUN", 30.0).to_radians() };
    let (bounces, no_sun, no_sky) = (var("FOG_BOUNCES", 0.0) as u32, var("FOG_NOSUN", 0.0) > 0.0, var("FOG_NOSKY", 0.0) > 0.0);
    let none = FogLayer::none();
    let mk = |f: FogLayer| {
        let mut r = rig_flags(shot, f, bounces, no_sun, no_sky, true);
        r.traced()
    };
    let traced = fog_only(&mk(fog), &mk(none));
    let raster = fog_only(&rig(shot, fog, None).raster(8), &rig(shot, none, None).raster(1));
    if var("FOG_COL", 0.0) > 0.0 {
        for y in (30..44).step_by(1) {
            let i = (y * W + W / 2) as usize;
            let d = shot.ray(W / 2, y);
            eprintln!("COL y {y:3} elev {:6.2} deg  raster {:9.1} tracer {:9.1}", d.z.asin().to_degrees(), luminance(raster[i]), luminance(traced[i]));
        }
    }
    let (a, count) = region_means(shot, &raster);
    let (b, _) = region_means(shot, &traced);
    for i in 0..5 { if count[i] > 0 { eprintln!("TERMS {:15} raster {:10.2} tracer {:10.2} ratio {:5.2}", REGIONS[i], a[i], b[i], a[i] / b[i]); } }
}
