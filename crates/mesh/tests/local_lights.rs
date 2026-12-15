//! Local lights (sphere, spot, rectangle), unshadowed: the raster's direct light against the
//! reference path tracer and against closed forms. A plane under a camera looking straight down;
//! the lights hang above it. The path tracer traces the same plane (a test-local `trace::hit`
//! module builds the surface with the real `openpbr_evaluate` from the material's own 192 bytes), with no
//! sky, no sun, no bounces: only next-event estimation of the local lights, so what is compared is the
//! raster's light evaluation (`lighting::local`, `lights.wesl`) against exact `layered_reflection`
//! sampled over the light.
//!
//! Each case prints per-case mean and max relative luminance error over the lit pixels, where
//! "lit" is chosen from the raster's own (noise-free) image, never from the tracer's samples.

use glam::{DQuat, DVec3, Vec2, Vec3};
use lighting::{Intensity, LightId, Lighting, Luminance, RectLight, SphereLight, SpotLight};
use material::{Materials, OpenPbr};
use mesh::{MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::graph::FrameGraph;
use render_core::precision::Pose;
use render_core::*;
use trace::{PathSettings, PathTracer, TraceAnchor, TraceGeometry, TraceMode, TraceRange};

mod common;
use common::Capture;

const W: u32 = 128;
const H: u32 = 128;
const FOV: f32 = 1.0;
/// The camera's height above the plane (world z); the plane is z = 0.
const HEIGHT: f64 = 10.0;
const EV100: f32 = 15.0;

fn pre_exposure() -> f32 {
    1.0 / (1.2 * 2f32.powf(EV100))
}

/// A `trace::hit` for one flat surface: `constants` holds the material's `OpenPbrGpu` (192 bytes, 48
/// words, field order `OpenPbrParams`), evaluated by the same `openpbr_evaluate` the mesh shader calls.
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

/// Registers `trace::hit` ahead of the path tracer, which refuses to register without it.
struct PlaneHit;

impl RenderFeature for PlaneHit {
    fn name(&self) -> &'static str {
        "plane hit"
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

struct Rig {
    device: Device,
    renderer: Renderer,
    target: Texture,
    capture: FeatureId<Capture>,
    lighting: FeatureId<Lighting>,
    tracer: Option<FeatureId<PathTracer>>,
    view: ViewId,
    camera: Camera,
    world: SpaceId,
}

/// A plane of `material` under the camera. `traced` adds the path tracer over the same plane.
fn rig(material: &OpenPbr, traced: bool) -> Rig {
    rig_with_settings(material, traced.then_some(PathSettings {
        samples_per_frame: 256, target_samples: 8192, max_bounces: 0, no_sky: true, no_sun: true, ..Default::default()
    }))
}

fn rig_with_settings(material: &OpenPbr, settings: Option<PathSettings>) -> Rig {
    rig_at(material, settings, Eye::down())
}

/// Where the camera stands and what it looks at (world axes, z up). The frame's up is the world's.
#[derive(Clone, Copy)]
struct Eye {
    position: DVec3,
    target: DVec3,
}

impl Eye {
    /// The default rig: `HEIGHT` above the origin, looking straight down.
    fn down() -> Eye {
        Eye { position: DVec3::new(0.0, 0.0, HEIGHT), target: DVec3::ZERO }
    }

    /// A grazing view of the plane: 1 m up, 24 m back along −y, aimed at the mirror image of a light
    /// at z = 1.5 over the origin, 14.4 m out, where the view's cosine is 0.10.
    fn grazing() -> Eye {
        Eye { position: DVec3::new(0.0, -24.0, 1.0), target: DVec3::new(0.0, -14.4, 0.0) }
    }

    /// The orientation: local −z forward, +y up.
    fn rotation(&self) -> DQuat {
        let forward = (self.target - self.position).normalize();
        let right = forward.cross(DVec3::Z).normalize_or(DVec3::X);
        let up = right.cross(forward);
        DQuat::from_mat3(&glam::DMat3::from_cols(right, up, -forward))
    }
}

fn rig_at(material: &OpenPbr, settings: Option<PathSettings>, eye: Eye) -> Rig {
    let device = Device::new(&DeviceDesc { label: "local lights".into(), ..Default::default() }).expect("a GPU");
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    let out = device.create_buffer(&BufferDesc { label: "capture", size: (W * H * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let materials = renderer.add_feature(Materials::new()).unwrap();
    let lighting = renderer.add_feature(Lighting::new()).unwrap();
    let meshes = renderer.add_feature(Meshes::new()).unwrap();
    let tracer = settings.map(|settings| {
        renderer.add_feature(PlaneHit).unwrap();
        renderer.add_feature(PathTracer::new(settings)).unwrap()
    });
    let capture = renderer.add_feature(Capture::new(out, (W, H))).unwrap();
    renderer.add_feature(post::Tonemap::new(&[Format::Rgba8Unorm], post::Display::default())).unwrap();
    let q = renderer.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let view = q.create_view();
    let m = renderer.feature(materials).unwrap().queue().create(material.clone());
    let gq = renderer.feature(meshes).unwrap().queue();
    let plane = gq.create_mesh(MeshData::plane(40.0, 8));
    let at = |p: DVec3| Placement { space: world, position: p, rotation: DQuat::IDENTITY };
    gq.create_instance(MeshInstance { mesh: plane, material: m, placement: at(DVec3::ZERO), scale: Vec3::ONE, cast_shadows: true });
    let target = device.create_texture(&TextureDesc::d2("target", W, H, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap();
    let camera = Camera { placement: Placement { space: world, position: eye.position, rotation: eye.rotation() }, projection: Projection::Perspective { fov_y: FOV, near: 0.1 }, ev100: EV100 };
    let rig = Rig { device, renderer, target, capture, lighting, tracer, view, camera, world };
    if let Some(id) = rig.tracer {
        // The plane in render space (the camera is the origin, the axes the world's): 40 m square, facing +z.
        let (c, z) = (eye.position, -(eye.position.z as f32));
        let (cx, cy) = (c.x as f32, c.y as f32);
        let vertices: [[f32; 3]; 4] = [[-20.0 - cx, -20.0 - cy, z], [20.0 - cx, -20.0 - cy, z], [20.0 - cx, 20.0 - cy, z], [-20.0 - cx, 20.0 - cy, z]];
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let buffer = |label, bytes: &[u8], usage| {
            let b = rig.device.create_buffer(&BufferDesc { label, size: bytes.len() as u64, usage: usage | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS }).unwrap();
            rig.device.write_buffer(&b, 0, bytes);
            b
        };
        let gpu = material.gpu();
        let words: &[u32] = bytemuck::cast_slice(bytemuck::bytes_of(&gpu));
        assert_eq!(words.len(), 48);
        let geometry = TraceGeometry {
            vertices: buffer("plane vertices", bytemuck::cast_slice(&vertices), BufferUsage::BLAS_INPUT | BufferUsage::STORAGE),
            indices: buffer("plane indices", bytemuck::cast_slice(&indices), BufferUsage::BLAS_INPUT | BufferUsage::STORAGE),
            attributes: buffer("plane attributes", &[0u8; 16], BufferUsage::STORAGE),
            constants: buffer("plane material", bytemuck::cast_slice(words), BufferUsage::STORAGE),
            vertex_count: 4,
            triangle_count: 2,
            view: 0,
            generation: 1,
            ranges: vec![TraceRange { first_vertex: 0, vertex_count: 4, first_index: 0, index_count: 6 }],
            anchor: TraceAnchor { camera: [eye.position.x, eye.position.y, eye.position.z], root_rotation: [0.0, 0.0, 0.0, 1.0] },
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
    fn lights(&self) -> lighting::LightQueue {
        self.renderer.feature(self.lighting).unwrap().queue()
    }

    fn frame(&mut self, t: f64) {
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        self.renderer.render(&FrameDesc { time: SimTime(t), seed: Seed(1), views: &views }).unwrap();
        let errors = self.renderer.feature_mut(self.lighting).unwrap().take_errors();
        assert!(errors.is_empty(), "lighting: {errors:?}");
        assert!(self.device.take_errors().is_empty());
    }

    /// The raster's radiance in nits (the pre-exposure divided out), per pixel.
    fn raster(&mut self) -> Vec<Vec3> {
        self.frame(0.0);
        let out = &self.renderer.feature(self.capture).unwrap().out;
        let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
        bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).iter().map(|p| Vec3::new(p[0], p[1], p[2]) / pre_exposure()).collect()
    }

    /// The path tracer's mean radiance in nits and its luminance standard error, per pixel, after
    /// the target sample count.
    fn traced(&mut self) -> (Vec<Vec3>, Vec<f32>, u32) {
        let id = self.tracer.expect("a traced rig");
        for frame in 0..600 {
            self.frame(frame as f64);
            if self.renderer.feature(id).unwrap().converged() {
                break;
            }
        }
        let tracer = self.renderer.feature(id).unwrap();
        assert!(tracer.converged(), "the tracer reached its sample count");
        let coverage = tracer.read_coverage(&self.device).unwrap();
        assert!(coverage.traced as f32 > 0.99 * coverage.raster as f32, "the traced plane covers the raster's: {coverage:?}");
        let image = tracer.read_mean(&self.device).unwrap();
        (image.mean.iter().map(|m| Vec3::from(*m)).collect(), image.std_error, image.samples)
    }
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// The ray through pixel (x, y)'s centre, render axes (camera at the origin, looking along −z).
fn ray(x: u32, y: u32) -> Vec3 {
    let t = (FOV * 0.5).tan();
    let ndc = Vec2::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
    Vec3::new(ndc.x * t * W as f32 / H as f32, ndc.y * t, -1.0).normalize()
}

/// Where pixel (x, y) meets the plane, in world coordinates (z = 0).
fn plane_point(x: u32, y: u32) -> Vec3 {
    let d = ray(x, y);
    let p = d * (-(HEIGHT as f32) / d.z);
    Vec3::new(p.x, p.y, 0.0)
}

/// Statistics over the pixels where the raster's own luminance is above `floor` of its maximum.
#[derive(Debug)]
struct Compared {
    pixels: usize,
    mean_rel: f32,
    max_rel: f32,
    /// Mean of the tracer's standard error over its mean: what sampling alone would show.
    mean_noise: f32,
    /// The largest |raster − traced| in units of the tracer's standard error.
    max_sigmas: f32,
    /// Σ raster / Σ traced − 1 over the lit pixels: the bias, which the per-pixel means hide.
    sum_ratio: f32,
}

fn compare(raster: &[Vec3], traced: &[Vec3], std_error: &[f32], floor: f32) -> Compared {
    let peak = raster.iter().map(|c| luminance(*c)).fold(0.0, f32::max);
    let (mut n, mut sum, mut max_rel, mut noise, mut max_sigmas) = (0usize, 0.0f64, 0.0f32, 0.0f64, 0.0f32);
    let (mut sum_r, mut sum_t) = (0.0f64, 0.0f64);
    for i in 0..raster.len() {
        let (r, t) = (luminance(raster[i]), luminance(traced[i]));
        if r <= 0.0 || r < floor * peak {
            continue;
        }
        let rel = (r - t).abs() / t;
        sum_r += r as f64;
        sum_t += t as f64;
        n += 1;
        sum += rel as f64;
        noise += (std_error[i] / t) as f64;
        max_rel = max_rel.max(rel);
        max_sigmas = max_sigmas.max((r - t).abs() / std_error[i].max(1e-9));
    }
    Compared { pixels: n, mean_rel: (sum / n as f64) as f32, max_rel, mean_noise: (noise / n as f64) as f32, max_sigmas, sum_ratio: (sum_r / sum_t - 1.0) as f32 }
}

/// Renders the rig's lights both ways and compares them over the lit pixels.
fn raster_against_tracer(material: &OpenPbr, add: impl Fn(&lighting::LightQueue, SpaceId) -> Vec<LightId>, floor: f32) -> Compared {
    raster_against_tracer_at(material, add, floor, Eye::down())
}

fn raster_against_tracer_at(material: &OpenPbr, add: impl Fn(&lighting::LightQueue, SpaceId) -> Vec<LightId>, floor: f32, eye: Eye) -> Compared {
    let mut r = rig_at(material, None, eye);
    add(&r.lights(), r.world);
    let raster = r.raster();
    let mut t = rig_at(material, Some(PathSettings {
        samples_per_frame: 256, target_samples: 8192, max_bounces: 0, no_sky: true, no_sun: true, ..Default::default()
    }), eye);
    add(&t.lights(), t.world);
    let (traced, std_error, samples) = t.traced();
    let c = compare(&raster, &traced, &std_error, floor);
    eprintln!("{} lit pixels, {samples} paths per pixel: mean relative error {:.4}, max {:.4}, sum {:+.4}; tracer noise {:.4} of the value; worst {:.1} sigma", c.pixels, c.mean_rel, c.max_rel, c.sum_ratio, c.mean_noise, c.max_sigmas);
    c
}

fn white_lambertian() -> OpenPbr {
    // No dielectric reflection at all (IOR modulated to 1) and no Oren-Nayar roughness: Lambert.
    OpenPbr { base_color: Vec3::ONE, specular_weight: 0.0, base_diffuse_roughness: 0.0, ..Default::default() }
}

// At the bounce ceiling MIS used to assign most of the furnace to a BSDF draw that never ran.
#[test]
fn uniform_sky_returns_unit_radiance_with_and_without_a_bounce() {
    let device = Device::new(&DeviceDesc::default()).unwrap();
    if !device.caps().features.contains(Features::RAY_QUERY) {
        return;
    }
    for max_bounces in [0, 1] {
        let mut t = rig_with_settings(&white_lambertian(), Some(PathSettings {
            samples_per_frame: 16, target_samples: 64, max_bounces, no_sun: true, ..Default::default()
        }));
        let lights = t.lights();
        let env = lights.create_environment(lighting::EnvironmentDesc::uniform(t.world, [1.0; 3]));
        lights.set_default_environment(Some(env));
        let (image, error, _) = t.traced();
        let mean = image.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / image.len() as f64;
        let se = error.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>().sqrt() / image.len() as f64;
        eprintln!("uniform sky, {max_bounces} bounces: {mean:.6} ± {se:.6} nits (one standard error)");
        assert!(se > 0.0 && se < 0.003 && (mean - 1.0).abs() < 5.0 * se + 0.0005);
        // Same environment slot, different radiance: the proposal and the history must restart.
        lights.set_environment(env, lighting::EnvironmentDesc::uniform(t.world, [0.0; 3]));
        t.frame(100.0);
        let tracer = t.renderer.feature(t.tracer.unwrap()).unwrap();
        assert_eq!((tracer.report().samples, tracer.report().restarts), (16, 1));
        assert!(tracer.read_mean(&t.device).unwrap().mean.iter().all(|&rgb| rgb == [0.0; 3]));
    }
}

// A large finite disc catches E/Ω in place of E/(π sin² α); overlapping discs also exercise MIS.
#[test]
fn coincident_discs_preserve_normal_illuminance() {
    if !Device::new(&DeviceDesc::default()).unwrap().caps().features.contains(Features::RAY_QUERY) {
        return;
    }
    let mut t = rig_with_settings(&white_lambertian(), Some(PathSettings {
        samples_per_frame: 16, target_samples: 64, max_bounces: 1, ..Default::default()
    }));
    let star = t.renderer.queue().create_space(SpaceDesc {
        label: "finite discs".into(),
        parent: Some(t.world),
        motion: SpaceMotion::Fixed(Pose::new(DVec3::Z * (HEIGHT + 1000.0), DQuat::IDENTITY)),
    });
    let lights = t.lights();
    for radius in [500.0, 250.0] {
        lights.create(lighting::DirectionalLight {
            source: lighting::Source::Body { space: star, radius },
            illuminance: lighting::Illuminance::Lux(std::f64::consts::PI),
            color: [1.0; 3],
            shadows: None,
        });
    }
    lights.set_default_environment(Some(lights.create_environment(lighting::EnvironmentDesc::uniform(t.world, [1.0; 3]))));
    let (image, error, _) = t.traced();
    let mean = image.iter().map(|&c| f64::from(luminance(c))).sum::<f64>() / image.len() as f64;
    let se = error.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>().sqrt() / image.len() as f64;
    eprintln!("two discs and uniform sky: {mean:.6} ± {se:.6} nits (one standard error)");
    assert!(se > 0.0 && se < 0.003 && (mean - 3.0).abs() < 5.0 * se + 0.0005);
}

fn sphere(space: SpaceId, position: DVec3, radius: f64, intensity: Intensity) -> SphereLight {
    SphereLight { space, position, radius, intensity, color: [1.0; 3], range: None, shadows: None }
}

// Measures the units end to end: a 1000 cd light 2 m above a white Lambertian plane is 250 lx
// directly below, so (1/π) · 250 = 79.58 nits there, and I cosθ / d² everywhere else; the raster
// and the path tracer must both reproduce it. Radius 0.2 must give the same numbers, because a
// uniform sphere wholly above the horizon is exactly its point light (the form factor is
// sin²σ cos θ, and sin²σ = r²/d² cancels the sphere's luminance I / (π r²)).
fn check_units(radius: f64) {
    // With a bounce the material's ray finds a sphere and shares the estimate with the sampled
    // connection; a point light is no strategy to share and must be untouched.
    for max_bounces in [0, 1] {
        check_units_with(radius, max_bounces);
    }
}

fn check_units_with(radius: f64, max_bounces: u32) {
    let m = white_lambertian();
    let light = |q: &lighting::LightQueue, world| {
        vec![q.create(sphere(world, DVec3::new(0.0, 0.0, 2.0), radius, Intensity::Candela(1000.0)))]
    };
    let mut r = rig(&m, false);
    light(&r.lights(), r.world);
    let raster = r.raster();
    let mut t = rig_with_settings(&m, Some(PathSettings {
        samples_per_frame: if max_bounces == 0 { 256 } else { 32 }, target_samples: 8192, max_bounces, no_sky: true, no_sun: true, ..Default::default()
    }));
    light(&t.lights(), t.world);
    let (traced, std_error, _) = t.traced();
    let expected = |x: u32, y: u32| {
        let p = plane_point(x, y);
        let d2 = p.length_squared() + 4.0;
        let cos = 2.0 / d2.sqrt();
        1000.0 * cos / d2 / std::f32::consts::PI
    };
    let centre = expected(W / 2, H / 2);
    // 250 lx / π, 79.577 nits, at the plane point below the light; the centre pixel is half a pixel off it.
    assert!((centre / 79.577 - 1.0).abs() < 3e-3, "the closed form at the centre: {centre}");
    let (mut worst_raster, mut worst_traced) = (0.0f32, 0.0f32);
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            let want = expected(x, y);
            worst_raster = worst_raster.max((luminance(raster[i]) - want).abs() / want);
            // The tracer's own noise: 0 for a point light, a few tenths of a percent for a sphere.
            worst_traced = worst_traced.max(((luminance(traced[i]) - want).abs() - 4.0 * std_error[i]).max(0.0) / want);
        }
    }
    eprintln!("radius {radius}, {max_bounces} bounces: nits below the light {:.3} (raster) {:.3} (traced) vs {centre:.3}; worst raster error {worst_raster:.2e}, worst traced error beyond 4σ {worst_traced:.2e}", luminance(raster[(H / 2 * W + W / 2) as usize]), luminance(traced[(H / 2 * W + W / 2) as usize]));
    // The mirror tolerance of lit_scene.rs: one f16 step plus 1e-4, in a pixel with f16 coordinates.
    assert!(worst_raster < 0.01, "the raster reproduces I cosθ/d²: {worst_raster}");
    assert!(worst_traced < 0.01, "the tracer reproduces I cosθ/d²: {worst_traced}");
}

#[test]
fn a_point_light_gives_i_cos_over_d_squared_in_raster_and_tracer() {
    check_units(0.0);
}

#[test]
fn a_sphere_light_wholly_above_the_horizon_gives_the_same_as_its_point() {
    check_units(0.2);
}

// Guards the range window: a light with a 4 m range 2 m above the plane gives I cosθ/d² times
// (1 − (d/4)⁴)² at each point, in the raster and in the tracer.
#[test]
fn the_range_window_dims_a_light_the_same_way_in_both_renderers() {
    let m = white_lambertian();
    let add = |q: &lighting::LightQueue, world| {
        let mut l = sphere(world, DVec3::new(0.0, 0.0, 2.0), 0.0, Intensity::Candela(1000.0));
        l.range = Some(4.0);
        vec![q.create(l)]
    };
    let mut r = rig(&m, false);
    add(&r.lights(), r.world);
    let raster = r.raster();
    let mut worst = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let p = plane_point(x, y);
            let d2 = p.length_squared() + 4.0;
            let d = d2.sqrt();
            let window = if d < 4.0 { (1.0 - (d / 4.0).powi(4)).powi(2) } else { 0.0 };
            let want = 1000.0 * (2.0 / d) / d2 / std::f32::consts::PI * window;
            let got = luminance(raster[(y * W + x) as usize]);
            if want > 1.0 {
                worst = worst.max((got - want).abs() / want);
            } else {
                assert!(got < 1.0, "outside the window nothing arrives: {got} at ({x}, {y})");
            }
        }
    }
    eprintln!("window: worst relative error {worst:.2e}");
    assert!(worst < 0.01, "the window matches the closed form: {worst}");
    let mut t = rig(&m, true);
    add(&t.lights(), t.world);
    let (traced, std_error, _) = t.traced();
    let c = compare(&r.raster(), &traced, &std_error, 0.05);
    // A point light has no sampling noise, so the tracer's σ is 0 and only the 1% mirror tolerance
    // of lit_scene.rs applies. The remaining 0.1% mean is the tracer's 0.5 px Gaussian pixel filter
    // against the raster's single sample at the pixel centre.
    assert!(c.mean_rel < 0.005 && c.max_rel < 0.01, "{c:?}");
}

fn rough_plane() -> OpenPbr {
    OpenPbr { base_color: Vec3::splat(0.5), specular_roughness: 0.5, ..Default::default() }
}

fn smooth_plane() -> OpenPbr {
    OpenPbr { base_color: Vec3::splat(0.5), specular_roughness: 0.2, ..Default::default() }
}

// Measures the sphere's specular widening (the sun's `sqrt(angular radius)` roughness floor) against
// exact sampling of the sphere, on a rough plane where it hardly matters (α = 0.25 vs σ = 0.1).
#[test]
fn a_sphere_light_over_a_rough_plane_matches_the_tracer() {
    for radius in [0.0, 0.2] {
        let c = raster_against_tracer(&rough_plane(), |q, w| vec![q.create(sphere(w, DVec3::new(0.0, 0.0, 2.0), radius, Intensity::Candela(1000.0)))], 0.05);
        eprintln!("rough plane, sphere radius {radius}: mean {:.4}, max {:.4}", c.mean_rel, c.max_rel);
        assert!(c.mean_rel < 0.02, "radius {radius}: {c:?}");
    }
}

// Measures the same widening where it decides the look: roughness 0.2 (α = 0.04) under a 0.2 m
// sphere 2 m up (σ = 0.1 rad), so the highlight is the sphere's reflection and the floor sets its width.
#[test]
fn a_sphere_light_over_a_smooth_plane_matches_the_tracer() {
    let c = raster_against_tracer(&smooth_plane(), |q, w| vec![q.create(sphere(w, DVec3::new(0.0, 0.0, 2.0), 0.2, Intensity::Candela(1000.0)))], 0.05);
    eprintln!("smooth plane, sphere radius 0.2: mean {:.4}, max {:.4}", c.mean_rel, c.max_rel);
    // A regression bound, not an accuracy claim: measured max 0.168 and mean 0.006 on 2026-12-13 with
    // the widening `sqrt(α² + (σ/2)²)`; the sun's floor gave max 0.459, a floor of σ/2 gave 0.387.
    // The residual is the hot spot's flanks: a disc's response has a flat top, a widened GGX has not.
    assert!(c.mean_rel < 0.02 && c.max_rel < 0.25, "{c:?}");
}

// Guards the spot's cone: the raster and the tracer apply one falloff, and outside the outer
// half-angle nothing arrives.
#[test]
fn a_spot_light_matches_the_tracer_inside_and_outside_its_cone() {
    let add = |q: &lighting::LightQueue, world| {
        let light = sphere(world, DVec3::new(0.0, 0.0, 2.0), 0.0, Intensity::Candela(1000.0));
        vec![q.create(SpotLight { light, direction: DVec3::NEG_Z, inner: 0.3, outer: 0.7 })]
    };
    let c = raster_against_tracer(&rough_plane(), add, 0.05);
    eprintln!("spot: mean {:.4}, max {:.4}", c.mean_rel, c.max_rel);
    // Pixels under 5% of the peak are the cone's fringe, where the tracer's 0.5 px pixel filter moves a
    // steep gradient by more than the value itself; the profile there agrees to a pixel.
    assert!(c.mean_rel < 0.01 && c.max_rel < 0.05, "{c:?}");
    // Outside the outer half-angle (0.7 rad: 1.61 m out at 2 m up) the raster adds nothing.
    let mut r = rig(&rough_plane(), false);
    add(&r.lights(), r.world);
    let raster = r.raster();
    for y in 0..H {
        for x in 0..W {
            let p = plane_point(x, y);
            if p.truncate().length() > 2.0 * 0.7f32.tan() + 0.05 {
                assert_eq!(luminance(raster[(y * W + x) as usize]), 0.0, "outside the cone at ({x}, {y})");
            }
        }
    }
}

fn rect(world: SpaceId, luminance: Luminance, width: f64, height: f64) -> RectLight {
    // Local +Z is the normal it emits toward: turned to face down at the plane.
    RectLight {
        space: world,
        position: DVec3::new(0.0, 0.0, 1.5),
        rotation: DQuat::from_rotation_x(std::f64::consts::PI),
        width,
        height,
        luminance,
        color: [1.0; 3],
        range: None,
        shadows: None,
    }
}

fn rect_case(material: &OpenPbr, name: &str) -> Compared {
    let c = raster_against_tracer(material, |q, w| vec![q.create(rect(w, Luminance::CdPerM2(2000.0), 2.0, 1.0))], 0.05);
    eprintln!("rect over {name}: mean {:.4}, max {:.4}", c.mean_rel, c.max_rel);
    c
}

// Measures the rectangle's per-lobe polygon integral (exact cosine lobes, fitted LTC for GGX)
// against exact sampling of the rectangle, over a rough plane.
#[test]
fn a_rect_light_over_a_rough_plane_matches_the_tracer() {
    let c = rect_case(&rough_plane(), "a rough plane");
    // Regression bound: measured mean 0.006, max 0.029 (tracer noise 0.006) on 2026-12-13.
    assert!(c.mean_rel < 0.02 && c.max_rel < 0.1, "{c:?}");
}

// The same over a smooth plane (roughness 0.2), where the GGX lobe's fit decides the highlight.
#[test]
fn a_rect_light_over_a_smooth_plane_matches_the_tracer() {
    let c = rect_case(&smooth_plane(), "a smooth plane");
    // Regression bound: measured mean 0.006, max 0.068 on 2026-12-13.
    assert!(c.mean_rel < 0.02 && c.max_rel < 0.2, "{c:?}");
}

// The same over a coated plane: the coat's lobe and the base's both get area light from the one
// polygon.
#[test]
fn a_rect_light_over_a_coated_plane_matches_the_tracer() {
    let coated = OpenPbr { base_color: Vec3::new(0.6, 0.2, 0.1), specular_roughness: 0.5, coat_weight: 1.0, coat_roughness: 0.2, ..Default::default() };
    let c = rect_case(&coated, "a coated plane");
    // Regression bound: measured mean 0.010, max 0.152 on 2026-12-13.
    assert!(c.mean_rel < 0.03 && c.max_rel < 0.3, "{c:?}");
}

/// A specular-only dielectric plane (no base colour), perceptual roughness `roughness`.
fn glossy(roughness: f32) -> OpenPbr {
    OpenPbr { base_color: Vec3::ZERO, specular_roughness: roughness, ..Default::default() }
}

// The rectangle's GGX lobes at a grazing view (cos θ_v 0.10 at the highlight), where the fitted
// transform's shape is weakest: a smooth plane (α 0.04) and a sharper one (α 0.01).
#[test]
fn a_rect_light_over_a_grazing_smooth_plane_matches_the_tracer() {
    for (roughness, mean, max) in [(0.2, 0.0, 0.0), (0.1, 0.0, 0.0)] {
        let c = raster_against_tracer_at(&glossy(roughness), |q, w| vec![q.create(rect(w, Luminance::CdPerM2(2000.0), 2.0, 1.0))], 0.05, Eye::grazing());
        eprintln!("grazing rect, roughness {roughness}: mean {:.4}, max {:.4}", c.mean_rel, c.max_rel);
        assert!(c.mean_rel < mean && c.max_rel < max, "roughness {roughness}: {c:?}");
    }
}

// The units of a rectangle: 2000 cd/m² over 2 m² is 4000 cd on its axis, so a Lambertian plane
// 1.5 m below its centre gets, to first order, 4000 / 1.5² lx; the exact value is the polygon's
// form factor, which the tracer computes by sampling.
#[test]
fn a_rect_lights_lumens_are_its_luminance_times_pi_times_area() {
    let m = white_lambertian();
    let by_luminance = |q: &lighting::LightQueue, w| vec![q.create(rect(w, Luminance::CdPerM2(2000.0), 2.0, 1.0))];
    // L = Φ / (π A): 2000 cd/m² over 2 m² is 4000 π lm.
    let by_lumens = |q: &lighting::LightQueue, w| vec![q.create(rect(w, Luminance::Lumens(4000.0 * std::f64::consts::PI), 2.0, 1.0))];
    let mut a = rig(&m, false);
    by_luminance(&a.lights(), a.world);
    let mut b = rig(&m, false);
    by_lumens(&b.lights(), b.world);
    let (pa, pb) = (a.raster(), b.raster());
    assert_eq!(pa, pb, "lumens and luminance describe the same light");
    let centre = luminance(pa[(H / 2 * W + W / 2) as usize]);
    // Far-field estimate 4000 / 1.5² / π; the rectangle is not small, so the real value is lower.
    assert!(centre > 0.0 && centre < 4000.0 / 2.25 / std::f32::consts::PI * 1.01, "{centre}");
}

// A sphere reaching to 0.5 m above the plane (radius 1.5 at 2 m, sin²σ = 0.56 straight below)
// is still wholly above every plane point's horizon, so the point-light closed form holds exactly;
// a small radius cannot show an error in the sphere's cone sampling or its form factor.
#[test]
fn a_large_sphere_light_wholly_above_the_horizon_still_gives_i_cos_over_d_squared() {
    check_units(1.5);
}

/// Radiance in nits of a white Lambertian plane at `p` (z = 0) under a rectangle facing down at
/// z = 1.5 with luminance `l` and corners (±w/2, ±h/2, 1.5): Lambert's polygon formula,
/// E = (L/2) Σ θ_i (n_i · ẑ) for the edges' subtended angles and plane normals, over π.
fn rect_polygon_radiance(l: f64, w: f64, h: f64, p: Vec3) -> f32 {
    let corners = [(-w / 2.0, -h / 2.0), (w / 2.0, -h / 2.0), (w / 2.0, h / 2.0), (-w / 2.0, h / 2.0)];
    let v: Vec<DVec3> = corners.iter().map(|&(x, y)| (DVec3::new(x - p.x as f64, y - p.y as f64, 1.5)).normalize()).collect();
    let mut sum = 0.0;
    for i in 0..4 {
        let (a, b) = (v[i], v[(i + 1) % 4]);
        sum += a.dot(b).clamp(-1.0, 1.0).acos() * a.cross(b).normalize().z;
    }
    (0.5 * l * sum.abs() / std::f64::consts::PI) as f32
}

// Independent of both renderers' own rectangle code: the polygon formula at every lit pixel, for
// the 2 × 1 m rectangle of the other tests (raster 1%, tracer 1% beyond 4σ), and a 400 m
// rectangle that fills the sky above the plane, where a white Lambertian plane returns L times
// the rectangle's form factor (a white furnace to within the horizon the plate leaves out).
#[test]
fn a_rect_lights_irradiance_is_lamberts_polygon_formula_and_fills_a_furnace() {
    let m = white_lambertian();
    // Without and with a material bounce: the bounce ray finds the rectangle and the two strategies
    // share the estimate by the power heuristic, which must not move the mean.
    for (max_bounces, l, w, h, floor) in [(0, 2000.0, 2.0, 1.0, 0.05f32), (1, 2000.0, 2.0, 1.0, 0.05), (0, 1000.0, 400.0, 400.0, 0.5), (1, 1000.0, 400.0, 400.0, 0.5)] {
        let add = |q: &lighting::LightQueue, world| vec![q.create(rect(world, Luminance::CdPerM2(l), w, h))];
        let mut r = rig(&m, false);
        add(&r.lights(), r.world);
        let raster = r.raster();
        // Fewer paths per dispatch with a bounce: a long dispatch on a busy GPU is killed silently.
        let mut t = rig_with_settings(&m, Some(PathSettings {
            samples_per_frame: if max_bounces == 0 { 256 } else { 32 }, target_samples: 8192, max_bounces, no_sky: true, no_sun: true, ..Default::default()
        }));
        add(&t.lights(), t.world);
        let (traced, std_error, _) = t.traced();
        let peak = raster.iter().map(|p| luminance(*p)).fold(0.0f32, f32::max);
        let (mut worst_raster, mut worst_traced, mut n) = (0.0f32, 0.0f32, 0);
        let (mut sum_traced, mut sum_want, mut sum_var, mut sum_noise) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let want = rect_polygon_radiance(l, w, h, plane_point(x, y));
                if want < floor * peak {
                    continue;
                }
                n += 1;
                sum_traced += luminance(traced[i]) as f64;
                sum_want += want as f64;
                sum_var += (std_error[i] as f64).powi(2);
                sum_noise += (std_error[i] / want) as f64;
                worst_raster = worst_raster.max((luminance(raster[i]) - want).abs() / want);
                worst_traced = worst_traced.max(((luminance(traced[i]) - want).abs() - 4.0 * std_error[i]).max(0.0) / want);
            }
        }
        let centre = rect_polygon_radiance(l, w, h, plane_point(W / 2, H / 2));
        eprintln!("rect {w} x {h} m, L {l}, {max_bounces} bounces: mean per-pixel standard error {:.4} of the value (8192 paths); {n} pixels, centre {centre:.2} nits ({:.4} of L), worst raster error {worst_raster:.2e}, worst traced beyond 4σ {worst_traced:.2e}", sum_noise / n as f64, centre as f64 / l);
        assert!(worst_raster < 0.01, "raster against the polygon formula: {worst_raster}");
        // Sampling a 400 m rectangle by area puts most paths where the cosine is zero, so each
        // pixel's error is about 50% of its value and its standard error is itself unreliable; the
        // mean over all pixels is what must agree (4 σ of that mean plus 0.5%).
        let mean_bias = sum_traced / sum_want - 1.0;
        let allowed = 4.0 * sum_var.sqrt() / sum_want + 0.005;
        eprintln!("  tracer mean over those pixels {mean_bias:+.4} of the formula (allowed ±{allowed:.4})");
        assert!(mean_bias.abs() < allowed, "tracer mean against the polygon formula: {mean_bias} allowed {allowed}");
        if w < 100.0 {
            assert!(worst_traced < 0.01, "tracer against the polygon formula: {worst_traced}");
        }
        if w > 100.0 {
            assert!(centre as f64 > 0.98 * l, "the plate fills the sky: {centre}");
        }
    }
}

/// Writes one frame of each canonical scene, raster (RGB nits) and traced (RGB nits and the
/// luminance standard error), as raw little-endian f32 into the folder in `LOCAL_LIGHTS_DUMP`, for
/// `lab/mitsuba-crosscheck`. Run: `LOCAL_LIGHTS_DUMP=dir cargo test --release -p mesh --test
/// local_lights -- --ignored dump_the_mitsuba_scenes`.
#[test]
#[ignore = "feeds lab/mitsuba-crosscheck; needs LOCAL_LIGHTS_DUMP"]
fn dump_the_mitsuba_scenes() {
    let dir = std::path::PathBuf::from(std::env::var("LOCAL_LIGHTS_DUMP").expect("LOCAL_LIGHTS_DUMP"));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, data: Vec<f32>| std::fs::write(dir.join(name), bytemuck::cast_slice::<f32, u8>(&data)).unwrap();
    let local = PathSettings { samples_per_frame: 256, target_samples: 8192, max_bounces: 0, no_sky: true, no_sun: true, ..Default::default() };
    let sun_settings = PathSettings { no_sun: false, ..local };
    let sky = PathSettings { samples_per_frame: 16, target_samples: 256, max_bounces: 0, no_sun: true, ..Default::default() };
    let metal = OpenPbr { base_color: Vec3::splat(0.9), base_metalness: 1.0, specular_roughness: 0.5, ..Default::default() };
    type Add = Box<dyn Fn(&Rig)>;
    let sphere_light: fn() -> Add = || Box::new(|r: &Rig| { r.lights().create(sphere(r.world, DVec3::new(0.0, 0.0, 2.0), 0.2, Intensity::Candela(1000.0))); });
    let rect_light: fn() -> Add = || Box::new(|r: &Rig| { r.lights().create(rect(r.world, Luminance::CdPerM2(2000.0), 2.0, 1.0)); });
    let furnace: fn() -> Add = || Box::new(|r: &Rig| {
        let lights = r.lights();
        lights.set_default_environment(Some(lights.create_environment(lighting::EnvironmentDesc::uniform(r.world, [1.0; 3]))));
    });
    // A finite sun: a sphere of radius 20 m 1000 m away, 35 degrees above the horizon towards +x,
    // of illuminance 1000 lx (a disc of angular radius 1.15 degrees).
    let sun: fn() -> Add = || Box::new(|r: &Rig| {
        let el = 35f64.to_radians();
        let star = r.renderer.queue().create_space(SpaceDesc {
            label: "sun".into(),
            parent: Some(r.world),
            motion: SpaceMotion::Fixed(Pose::new(DVec3::new(el.cos(), 0.0, el.sin()) * 1000.0, DQuat::IDENTITY)),
        });
        r.lights().create(lighting::DirectionalLight { source: lighting::Source::Body { space: star, radius: 20.0 }, illuminance: lighting::Illuminance::Lux(1000.0), color: [1.0; 3], shadows: None });
    });
    let grazing_sun: fn() -> Add = || Box::new(|r: &Rig| {
        // 6 degrees above the horizon towards +y: the mirror of the grazing camera's view, so the plane
        // shows the sun's reflection at cos θ_v about 0.10.
        let el = 6f64.to_radians();
        let star = r.renderer.queue().create_space(SpaceDesc {
            label: "sun".into(),
            parent: Some(r.world),
            motion: SpaceMotion::Fixed(Pose::new(DVec3::new(0.0, el.cos(), el.sin()) * 1000.0, DQuat::IDENTITY)),
        });
        r.lights().create(lighting::DirectionalLight { source: lighting::Source::Body { space: star, radius: 20.0 }, illuminance: lighting::Illuminance::Lux(1000.0), color: [1.0; 3], shadows: None });
    });
    let scenes: Vec<(&str, OpenPbr, PathSettings, Add)> = vec![
        ("lambert-sphere", white_lambertian(), local, sphere_light()),
        ("rough-sphere", rough_plane(), local, sphere_light()),
        ("smooth-rect", smooth_plane(), local, rect_light()),
        ("spec-sphere", OpenPbr { base_color: Vec3::ZERO, ..rough_plane() }, local, sphere_light()),
        ("spec-rect", OpenPbr { base_color: Vec3::ZERO, ..smooth_plane() }, local, rect_light()),
        ("furnace", white_lambertian(), sky, furnace()),
        ("ggx-sun", metal, sun_settings, sun()),
        ("graze-rect", glossy(0.2), local, rect_light()),
        ("graze-rect-sharp", glossy(0.1), local, rect_light()),
        ("graze-sun", glossy(0.2), sun_settings, grazing_sun()),
    ];
    for (name, material, settings, add) in scenes {
        let eye = if name.starts_with("graze") { Eye::grazing() } else { Eye::down() };
        let mut r = rig_at(&material, None, eye);
        add(&r);
        write(&format!("{name}.raster.f32"), r.raster().iter().flat_map(|c| c.to_array()).collect());
        let mut t = rig_at(&material, Some(settings), eye);
        add(&t);
        let (traced, se, samples) = t.traced();
        eprintln!("{name}: {samples} paths per pixel");
        write(&format!("{name}.traced.f32"), traced.iter().zip(&se).flat_map(|(c, s)| [c.x, c.y, c.z, *s]).collect());
    }
}
