//! Local light shadows: the raster's perspective-face virtual shadow maps against the reference
//! path tracer. A tessellated sphere hangs between a light and a white Lambertian plane, and the
//! same triangles are the raster's caster and the tracer's occluder. Only direct light from the
//! one light (no sky, no sun, no bounces), so what is compared is the shadow itself.
//!
//! Pixels are classified by the raster's own images, never by the tracer's samples: the ratio of
//! the shadowed raster to the same raster without shadows is the visibility, and "lit", "penumbra"
//! and "umbra" are bands of it. The occluder's own pixels (and the plane behind it) are left out,
//! because the tracer's surface shader here has one flat normal for every triangle.

use glam::{DQuat, DVec3, Vec2, Vec3};
use lighting::{DirectionalLight, Illuminance, Intensity, LightId, Source, LightShadows, Lighting, Luminance, RectLight, SphereLight, SpotLight};
use material::{Materials, OpenPbr};
use mesh::{MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::graph::FrameGraph;
use render_core::precision::Pose;
use render_core::*;
use trace::{PathSettings, PathTracer, TraceAnchor, TraceGeometry, TraceMode};

mod common;
use common::Capture;

const W: u32 = 128;
const H: u32 = 128;
const FOV: f32 = 1.0;
/// The camera's height above the plane (world z); the plane is z = 0.
const HEIGHT: f64 = 10.0;
const EV100: f32 = 15.0;
/// Segments of the occluder's tessellation: the raster draws these triangles and the tracer
/// intersects them.
const SEGMENTS: u32 = 48;

fn pre_exposure() -> f32 {
    1.0 / (1.2 * 2f32.powf(EV100))
}

/// `trace::hit` for flat surfaces of one material: `constants` holds the material's `OpenPbrGpu`
/// (192 bytes, 48 words), evaluated by the same `openpbr_evaluate` the mesh shader calls. Every
/// vertex normal is +z (right for the plane, wrong for the occluder, whose pixels are left out).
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

/// Where the occluder is: a sphere of this radius at this world position.
#[derive(Clone, Copy)]
struct Occluder {
    center: DVec3,
    radius: f32,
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
    meshes: FeatureId<Meshes>,
    /// The occluder's mesh, material and instance, to move it.
    ball: (mesh::MeshId, material::MaterialId, mesh::InstanceId),
}

/// A plane and an occluder under the camera. `traced` adds the path tracer over the same triangles.
fn rig(material: &OpenPbr, occluder: Occluder, traced: bool) -> Rig {
    rig_on(material, occluder, traced, MeshData::plane(40.0, 8))
}

/// [`rig`] on a given ground mesh (in the plane z = 0's place, 40 m across).
fn rig_on(material: &OpenPbr, occluder: Occluder, traced: bool, ground: MeshData) -> Rig {
    let device = Device::new(&DeviceDesc { label: "local shadows".into(), ..Default::default() }).expect("a GPU");
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    let out = device.create_buffer(&BufferDesc { label: "capture", size: (W * H * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let materials = renderer.add_feature(Materials::new()).unwrap();
    let lighting = renderer.add_feature(Lighting::new()).unwrap();
    let meshes = renderer.add_feature(Meshes::new()).unwrap();
    let tracer = traced.then(|| {
        renderer.add_feature(FlatHit).unwrap();
        renderer.add_feature(PathTracer::new(PathSettings { samples_per_frame: 256, target_samples: 8192, max_bounces: 0, no_sky: true, no_sun: true, ..Default::default() })).unwrap()
    });
    let capture = renderer.add_feature(Capture::new(out, (W, H))).unwrap();
    renderer.add_feature(post::Tonemap::new(&[Format::Rgba8Unorm], post::Display::default())).unwrap();
    let q = renderer.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let view = q.create_view();
    let m = renderer.feature(materials).unwrap().queue().create(material.clone());
    let gq = renderer.feature(meshes).unwrap().queue();
    let plane = gq.create_mesh(ground.clone());
    let ball = gq.create_mesh(MeshData::sphere(occluder.radius, SEGMENTS));
    let at = |p: DVec3| Placement { space: world, position: p, rotation: DQuat::IDENTITY };
    gq.create_instance(MeshInstance { mesh: plane, material: m, placement: at(DVec3::ZERO), scale: Vec3::ONE, cast_shadows: true });
    let ball_instance = gq.create_instance(MeshInstance { mesh: ball, material: m, placement: at(occluder.center), scale: Vec3::ONE, cast_shadows: true });
    let target = device.create_texture(&TextureDesc::d2("target", W, H, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap();
    let camera = Camera { placement: at(DVec3::new(0.0, 0.0, HEIGHT)), projection: Projection::Perspective { fov_y: FOV, near: 0.1 }, ev100: EV100 };
    let rig = Rig { device, renderer, target, capture, lighting, tracer, view, camera, world, meshes, ball: (ball, m, ball_instance) };
    if let Some(id) = rig.tracer {
        // The plane and the sphere in render space (the camera is the origin).
        let shift = Vec3::new(0.0, 0.0, -(HEIGHT as f32));
        let z = -(HEIGHT as f32);
        let mut vertices: Vec<[f32; 3]> = ground.vertices.iter().map(|v| [v.position[0], v.position[1], v.position[2] + z]).collect();
        let mut indices: Vec<u32> = ground.indices.clone();
        let data = MeshData::sphere(occluder.radius, SEGMENTS);
        let first = vertices.len() as u32;
        let center = occluder.center.as_vec3() + shift;
        vertices.extend(data.vertices.iter().map(|v| (Vec3::from(v.position) + center).to_array()));
        indices.extend(data.indices.iter().map(|i| first + i));
        let buffer = |label, bytes: &[u8], usage| {
            let b = rig.device.create_buffer(&BufferDesc { label, size: bytes.len() as u64, usage: usage | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS }).unwrap();
            rig.device.write_buffer(&b, 0, bytes);
            b
        };
        let gpu = material.gpu();
        let words: &[u32] = bytemuck::cast_slice(bytemuck::bytes_of(&gpu));
        assert_eq!(words.len(), 48);
        let geometry = TraceGeometry {
            vertices: buffer("vertices", bytemuck::cast_slice(&vertices), BufferUsage::BLAS_INPUT | BufferUsage::STORAGE),
            indices: buffer("indices", bytemuck::cast_slice(&indices), BufferUsage::BLAS_INPUT | BufferUsage::STORAGE),
            attributes: buffer("attributes", &[0u8; 16], BufferUsage::STORAGE),
            constants: buffer("material", bytemuck::cast_slice(words), BufferUsage::STORAGE),
            vertex_count: vertices.len() as u32,
            triangle_count: indices.len() as u32 / 3,
            view: 0,
            generation: 1,
            ranges: vec![],
            anchor: TraceAnchor { camera: [0.0, 0.0, HEIGHT], root_rotation: [0.0, 0.0, 0.0, 1.0] },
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

    /// Times every cached page was dropped so far.
    fn resets(&self) -> u32 {
        self.renderer.feature(self.lighting).unwrap().virtual_shadow_stats(&self.device).unwrap().unwrap().resets
    }

    /// Pages drawn in the last frame by each planned map: the sun's clipmap first, then the faces
    /// of each lamp, in the order the lights were created.
    fn drawn(&self) -> Vec<u32> {
        self.renderer.feature(self.lighting).unwrap().virtual_shadow_map_drawn(&self.device).unwrap()
    }

    fn stats(&self) -> lighting::vsm::VsmStats {
        self.renderer.feature(self.lighting).unwrap().virtual_shadow_stats(&self.device).unwrap().unwrap()
    }

    /// Pages asked for in the last frame by each planned map, in the order of `drawn`.
    fn requested(&self) -> Vec<u32> {
        self.renderer.feature(self.lighting).unwrap().virtual_shadow_map_requested(&self.device).unwrap()
    }

    /// Renders until a frame draws no page at all (the pages every map asks for are drawn).
    fn settle(&mut self) {
        for _ in 0..12 {
            self.raster(1);
            if self.drawn().iter().all(|&n| n == 0) {
                return;
            }
        }
        panic!("pages were still being drawn after 12 frames: {:?}", self.drawn());
    }

    /// Moves the occluder to world position `to`.
    fn move_occluder(&self, to: DVec3) {
        let (mesh, material, instance) = self.ball;
        let placement = Placement { space: self.world, position: to, rotation: DQuat::IDENTITY };
        self.renderer.feature(self.meshes).unwrap().queue().set_instance(instance, MeshInstance { mesh, material, placement, scale: Vec3::ONE, cast_shadows: true });
    }

    /// Renders a frame and returns what `lighting` reported (`frame` asserts there is nothing).
    fn frame_reports(&mut self, t: f64) -> Vec<String> {
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        self.renderer.render(&FrameDesc { time: SimTime(t), seed: Seed(1), views: &views }).unwrap();
        self.renderer.feature_mut(self.lighting).unwrap().take_errors()
    }

    fn frame(&mut self, t: f64) {
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        self.renderer.render(&FrameDesc { time: SimTime(t), seed: Seed(1), views: &views }).unwrap();
        let errors = self.renderer.feature_mut(self.lighting).unwrap().take_errors();
        assert!(errors.is_empty(), "lighting: {errors:?}");
        assert!(self.device.take_errors().is_empty());
    }

    /// The raster's radiance in nits (the pre-exposure divided out), per pixel, after `frames`.
    fn raster(&mut self, frames: u32) -> Vec<Vec3> {
        for f in 0..frames {
            self.frame(f as f64);
        }
        let out = &self.renderer.feature(self.capture).unwrap().out;
        let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
        bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).iter().map(|p| Vec3::new(p[0], p[1], p[2]) / pre_exposure()).collect()
    }

    /// The path tracer's mean radiance in nits, per pixel, after the target sample count.
    fn traced(&mut self) -> Vec<Vec3> {
        let id = self.tracer.expect("a traced rig");
        for frame in 0..200 {
            self.frame(frame as f64);
            if self.renderer.feature(id).unwrap().converged() {
                break;
            }
        }
        let tracer = self.renderer.feature(id).unwrap();
        assert!(tracer.converged(), "the tracer reached its sample count");
        let image = tracer.read_mean(&self.device).unwrap();
        image.mean.iter().map(|m| Vec3::from(*m)).collect()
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

/// Whether pixel (x, y) sees the occluder, or a plane point the occluder hides: left out of every
/// comparison, with the margin of a pixel's footprint at the occluder's distance.
fn is_occluded_view(x: u32, y: u32, o: Occluder) -> bool {
    let d = ray(x, y);
    let c = o.center.as_vec3() - Vec3::new(0.0, 0.0, HEIGHT as f32);
    let miss = (c - d * c.dot(d)).length();
    let footprint = c.length() * (FOV / H as f32) * 2.0;
    miss < o.radius + footprint
}

fn white_lambertian() -> OpenPbr {
    OpenPbr { base_color: Vec3::ONE, specular_weight: 0.0, base_diffuse_roughness: 0.0, ..Default::default() }
}

/// What a case's three bands of the raster's visibility hold, against the tracer's.
#[derive(Debug, Default)]
struct Bands {
    /// Pixels in each band: lit (visibility above 0.98), penumbra, umbra (below 0.02).
    pixels: [usize; 3],
    /// Mean |raster − tracer| visibility in each band (visibility: shadowed over unshadowed).
    mean_error: [f32; 3],
    /// The largest |raster − tracer| visibility in each band.
    max_error: [f32; 3],
    /// The largest over every compared pixel, whatever its band: a pixel the raster leaks light
    /// into is "lit" by the raster's own classification, and only this bound sees it.
    worst: f32,
    /// Visibility (raster, tracer) of each compared pixel of the middle row, in pixel order.
    row: Vec<[f32; 2]>,
}

/// Renders the case three ways, shadowed and unshadowed in the raster and (always shadowed) in
/// the path tracer, and measures the raster's visibility against the tracer's. `add` creates the
/// light, shadowed or not.
fn compare(occluder: Occluder, add: impl Fn(&lighting::LightQueue, SpaceId, Option<LightShadows>) -> LightId) -> Bands {
    compare_with(lighting::VirtualShadowConfig::default(), occluder, add)
}

/// [`compare`] with the shadow maps configured as `config` (the raster's only).
fn compare_with(config: lighting::VirtualShadowConfig, occluder: Occluder, add: impl Fn(&lighting::LightQueue, SpaceId, Option<LightShadows>) -> LightId) -> Bands {
    compare_on(MeshData::plane(40.0, 8), config, occluder, add)
}

/// [`compare_with`] on a given ground mesh.
fn compare_on(ground: MeshData, config: lighting::VirtualShadowConfig, occluder: Occluder, add: impl Fn(&lighting::LightQueue, SpaceId, Option<LightShadows>) -> LightId) -> Bands {
    let m = white_lambertian();
    let mut lit = rig_on(&m, occluder, false, ground.clone());
    add(&lit.lights(), lit.world, None);
    let unshadowed = lit.raster(2);
    let mut r = rig_on(&m, occluder, false, ground.clone());
    r.renderer.feature_mut(r.lighting).unwrap().set_virtual_shadows(config).unwrap();
    add(&r.lights(), r.world, Some(LightShadows::default()));
    let first = r.raster(1);
    // A second frame draws nothing new: the pages are cached; the look must not change.
    let raster = r.raster(1);
    let drift = first.iter().zip(&raster).map(|(a, b)| (luminance(*a) - luminance(*b)).abs()).fold(0.0, f32::max);
    assert!(drift < 1e-3, "cached pages look as freshly drawn ones: {drift}");
    let mut t = rig_on(&m, occluder, true, ground);
    add(&t.lights(), t.world, None);
    let traced = t.traced();
    // Pixels under 5% of the unshadowed peak are a cone's fringe, where the tracer's pixel filter
    // moves a steep gradient by more than the value (the floor `local_lights.rs` uses too).
    let floor = 0.05 * unshadowed.iter().map(|c| luminance(*c)).fold(0.0, f32::max);
    let mut bands = Bands::default();
    let mut sum = [0.0f64; 3];
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            let full = luminance(unshadowed[i]);
            if full < floor || is_occluded_view(x, y, occluder) {
                continue;
            }
            let v = luminance(raster[i]) / full;
            let reference = luminance(traced[i]) / full;
            let band = if v > 0.98 { 0 } else if v < 0.02 { 2 } else { 1 };
            let e = (v - reference).abs();
            bands.pixels[band] += 1;
            sum[band] += e as f64;
            bands.max_error[band] = bands.max_error[band].max(e);
            bands.worst = bands.worst.max(e);
            if y == H / 2 {
                bands.row.push([v, reference]);
            }
        }
    }
    for b in 0..3 {
        bands.mean_error[b] = (sum[b] / bands.pixels[b].max(1) as f64) as f32;
    }
    let row: Vec<String> = bands.row.iter().step_by(3).map(|r| format!("{:.2}/{:.2}", r[0], r[1])).collect();
    eprintln!("middle row, raster/tracer visibility every third pixel: {}", row.join(" "));
    eprintln!("lit {} px: mean {:.4} max {:.4}; penumbra {} px: mean {:.4} max {:.4}; umbra {} px: mean {:.4} max {:.4}; worst pixel {:.4}", bands.pixels[0], bands.mean_error[0], bands.max_error[0], bands.pixels[1], bands.mean_error[1], bands.max_error[1], bands.pixels[2], bands.mean_error[2], bands.max_error[2], bands.worst);
    bands
}

fn sphere_light(space: SpaceId, position: DVec3, radius: f64, shadows: Option<LightShadows>) -> SphereLight {
    SphereLight { space, position, radius, intensity: Intensity::Candela(1000.0), color: [1.0; 3], range: None, shadows }
}

/// The bounds every case holds, measured on 2026-12-13 over the four comparison cases (lit mean
/// ≤ 0.002, umbra max ≤ 0.029, penumbra mean ≤ 0.044, penumbra max ≤ 0.174, worst pixel 0.174). The largest differences are in
/// the penumbra's tails: the filter is a disc with a hard edge and the light's true penumbra is
/// an S-curve with long tails, a model difference the sun's lookup has too. Light leaking
/// through a seam or a missing page has the raster call the pixel lit where the tracer has it
/// dark, a difference near 1 that only the bound over every pixel (`worst`) sees; without the
/// faces' guard band the sphere case's penumbra maximum is 0.54.
fn assert_matches_tracer(bands: &Bands) {
    assert!(bands.pixels.iter().all(|&n| n > 50), "every band has pixels: {bands:?}");
    assert!(bands.mean_error[0] < 0.005, "the lit plane: {bands:?}");
    assert!(bands.max_error[2] < 0.05, "the umbra stays dark: {bands:?}");
    assert!(bands.mean_error[1] < 0.08 && bands.max_error[1] < 0.25, "the penumbra: {bands:?}");
    assert!(bands.worst < 0.4, "no pixel leaks light or is missing a shadow: {bands:?}");
}

/// A 40 m ground of 16 by 16 flat-shaded cells whose corners are up to 0.12 m off the plane
/// (a fixed hash), the facets a terrain cut has: each cell's two triangles tilt a few degrees.
fn faceted_ground(cells: u32, height: impl Fn(usize, Vec3) -> f32) -> MeshData {
    let mut raised = MeshData::plane(40.0, cells);
    for (i, v) in raised.vertices.iter_mut().enumerate() {
        v.position[2] = height(i, Vec3::from(v.position));
    }
    // One vertex per corner of each triangle, with the triangle's own normal: the raster shades
    // the facet and the tracer (which has only the triangles) sees the same surface.
    let mut m = MeshData::default();
    for t in raised.indices.chunks(3) {
        let p = [0, 1, 2].map(|k| Vec3::from(raised.vertices[t[k] as usize].position));
        let normal = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        for k in 0..3 {
            let mut v = raised.vertices[t[k] as usize];
            v.normal = normal.into();
            m.indices.push(m.vertices.len() as u32);
            m.vertices.push(v);
        }
    }
    m
}

// Guards the lookup against shadowing a lit surface with itself where facets graze a low lamp:
// a lamp 0.2 m up lights a ground whose cells tilt a few degrees. (This case, and the bowl below,
// passed with the fault that read 0.7 to 0.9 over whole lit facets of the saentis dusk view,
// 185,342 pixels in the penumbra band against 35,876 before the blocker search climbed levels:
// they pin the behaviour on flat-shaded geometry, not the terrain's own page pass, which could
// not be run after its data was deleted.)
#[test]
fn a_low_lamp_over_faceted_ground_shadows_only_where_the_tracer_does() {
    let occluder = Occluder { center: DVec3::new(17.0, 17.0, 0.3), radius: 0.2 };
    let bands = compare_on(faceted_ground(16, |i, _| ((i as u32).wrapping_mul(2654435761) >> 8 & 0xffff) as f32 / 65535.0 * 0.24 - 0.12), lighting::VirtualShadowConfig::default(), occluder, |q, world, shadows| q.create(sphere_light(world, DVec3::new(0.0, 0.0, 0.2), 0.05, shadows)));
    assert!(bands.pixels[0] > 100, "the ground is lit: {bands:?}");
    // The tracer's own noise at 8,192 samples is about 0.015 here.
    assert!(bands.mean_error[0] < 0.03 && bands.worst < 0.15, "the facets are not self-shadowed beyond the tracer's own: {bands:?}");
}

// Guards the spot light's one perspective face: a spot 6 m up, aimed 31° off the vertical at a
// sphere's shadow, lights the plane as the path tracer does outside the shadow and leaves the
// umbra dark, and the penumbra (a 0.2 m radius light) has the width of exact sampling.
#[test]
fn a_spot_light_casts_the_sphere_shadow_the_tracer_does() {
    let occluder = Occluder { center: DVec3::new(1.2, 0.0, 4.0), radius: 0.5 };
    let bands = compare(occluder, |q, world, shadows| {
        let light = sphere_light(world, DVec3::new(0.0, 0.0, 6.0), 0.2, shadows);
        q.create(SpotLight { light, direction: DVec3::new(3.6, 0.0, -6.0), inner: 0.4, outer: 0.75 })
    });
    assert_matches_tracer(&bands);
}

// Guards the six faces of a sphere light: the sphere's shadow here straddles the border between
// the −z face and the +x face (45° from the vertical, x = 4 m on the plane 4 m below the light),
// so a lookup at the border must read texels of its own face, not leak light.
#[test]
fn a_sphere_light_casts_a_shadow_across_a_cube_face_border() {
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let bands = compare(occluder, |q, world, shadows| q.create(sphere_light(world, DVec3::new(0.0, 0.0, 4.0), 0.4, shadows)));
    assert_matches_tracer(&bands);
}

// Guards the cube faces of a spot wider than 45°: a 69° half-angle cone aimed down is covered by
// the faces it reaches (five of the six), and its shadow crosses their border as the sphere's does.
#[test]
fn a_wide_spot_light_casts_a_shadow_across_the_faces_its_cone_reaches() {
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let bands = compare(occluder, |q, world, shadows| {
        let light = sphere_light(world, DVec3::new(0.0, 0.0, 4.0), 0.4, shadows);
        q.create(SpotLight { light, direction: DVec3::NEG_Z, inner: 0.6, outer: 1.2 })
    });
    assert_matches_tracer(&bands);
}

fn panel(world: SpaceId, width: f64, height: f64, shadows: Option<LightShadows>) -> RectLight {
    RectLight {
        space: world,
        position: DVec3::new(0.0, 0.0, 4.0),
        rotation: DQuat::from_rotation_x(std::f64::consts::PI),
        width,
        height,
        luminance: Luminance::CdPerM2(2000.0 * 0.64 / (width * height)),
        color: [1.0; 3],
        range: None,
        shadows,
    }
}

// Guards the five faces of a rectangle light: the same shadow under a 0.8 m square panel facing
// down, penumbra from the disc of the panel's area seen from the receiver.
#[test]
fn a_rect_light_casts_a_shadow_across_a_face_border() {
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let bands = compare(occluder, |q, world, shadows| q.create(panel(world, 0.8, 0.8, shadows)));
    assert_matches_tracer(&bands);
}

// Guards the rectangle's penumbra size for a panel that is not square: a 1.6 × 0.4 m panel (4:1,
// the area of the square, its long side along the shadow's radial direction) is softened by one
// disc of the equal projected area, so across the short side the penumbra is too wide and along
// the long one too narrow. Measured 2026-12-14: penumbra mean 0.10, max 0.27, umbra max 0.14
// (the half-diagonal's disc: 0.145, 0.38). The bounds are the isotropic filter's limit, not tuned.
#[test]
fn a_four_to_one_panel_is_softened_by_the_disc_of_its_area() {
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let bands = compare(occluder, |q, world, shadows| q.create(panel(world, 1.6, 0.4, shadows)));
    eprintln!("4:1 panel: {bands:?}");
    assert!(bands.pixels.iter().all(|&n| n > 50), "every band has pixels: {bands:?}");
    assert!(bands.mean_error[1] < 0.12 && bands.max_error[2] < 0.2 && bands.worst < 0.3, "the penumbra: {bands:?}");
}

/// The largest luminance difference between two images, over the larger one's peak.
fn worst_difference(a: &[Vec3], b: &[Vec3]) -> f32 {
    let peak = a.iter().chain(b).map(|c| luminance(*c)).fold(0.0, f32::max);
    a.iter().zip(b).map(|(x, y)| (luminance(*x) - luminance(*y)).abs()).fold(0.0, f32::max) / peak
}

// Guards the cached pages of a face: a caster that moved is drawn again where it was and where
// it is (`face_rects`), so a warm cache gives the image a cold start gives. The shadow moves
// from one side of the light to the other, across several faces of the cube.
#[test]
fn a_moved_caster_redraws_the_faces_it_shadowed_and_now_shadows() {
    let m = white_lambertian();
    let (a, b) = (DVec3::new(2.5, 0.0, 1.5), DVec3::new(-2.5, 1.0, 1.5));
    let light = |q: &lighting::LightQueue, world| q.create(sphere_light(world, DVec3::new(0.0, 0.0, 4.0), 0.4, Some(LightShadows::default())));
    let mut warm = rig(&m, Occluder { center: a, radius: 0.5 }, false);
    light(&warm.lights(), warm.world);
    let before = warm.raster(2);
    let resets = warm.resets();
    warm.move_occluder(b);
    let moved = warm.raster(1);
    assert_eq!(warm.resets(), resets, "the move invalidated pages, it did not drop them all");
    let mut cold = rig(&m, Occluder { center: b, radius: 0.5 }, false);
    light(&cold.lights(), cold.world);
    let fresh = cold.raster(2);
    let (changed, stale) = (worst_difference(&before, &moved), worst_difference(&moved, &fresh));
    eprintln!("the move changed the image by {changed:.3} of its peak; warm against cold: {stale:.2e}");
    assert!(changed > 0.1, "the shadow moved: {changed}");
    assert!(stale < 1e-3, "no stale page is left: {stale}");
}

// Guards the moved-space invalidation for faces: a light in a space that moves past still
// casters (a lamp on a vehicle) has its faces fixed to that space, so the casters move in them.
// A warm cache after the move gives the image of the same light placed in the world.
#[test]
fn a_light_in_a_space_that_moved_past_still_casters_redraws_its_faces() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let shift = DVec3::new(-1.5, 1.0, 0.0);
    let lamp = |q: &lighting::LightQueue, space, position| q.create(sphere_light(space, position, 0.4, Some(LightShadows::default())));
    let mut warm = rig(&m, occluder, false);
    let lamp_space = warm.renderer.queue().create_space(SpaceDesc { label: "lamp".into(), parent: Some(warm.world), motion: SpaceMotion::Driven(Pose::WORLD) });
    lamp(&warm.lights(), lamp_space, DVec3::new(0.0, 0.0, 4.0));
    let before = warm.raster(2);
    let resets = warm.resets();
    warm.renderer.queue().set_space_motion(lamp_space, SpaceMotion::Driven(Pose::new(shift, DQuat::IDENTITY)));
    let moved = warm.raster(1);
    assert_eq!(warm.resets(), resets, "the move invalidated pages, it did not drop them all");
    let mut cold = rig(&m, occluder, false);
    lamp(&cold.lights(), cold.world, DVec3::new(0.0, 0.0, 4.0) + shift);
    let fresh = cold.raster(2);
    let (changed, stale) = (worst_difference(&before, &moved), worst_difference(&moved, &fresh));
    eprintln!("the move changed the image by {changed:.3} of its peak; warm against cold: {stale:.2e}");
    assert!(changed > 0.1, "the shadow moved: {changed}");
    assert!(stale < 1e-3, "no stale page is left: {stale}");
}

// Guards the cache key of a face against rounding noise: a lamp space that turns and moves by
// amounts with no exact binary form, every frame, is the same light in its own space, so none of
// the sun's or the lamp's pages may be dropped (the light's place and axes are re-derived each
// frame through the root, and a key that compared them bit for bit would reset every frame).
#[test]
fn a_lamp_space_that_turns_every_frame_does_not_reset_the_page_cache() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let mut warm = rig(&m, occluder, false);
    let lamp_space = warm.renderer.queue().create_space(SpaceDesc { label: "lamp".into(), parent: Some(warm.world), motion: SpaceMotion::Driven(Pose::WORLD) });
    warm.lights().create(sphere_light(lamp_space, DVec3::new(0.1, 0.2, 4.0), 0.4, Some(LightShadows::default())));
    warm.raster(2);
    let resets = warm.resets();
    for k in 1..=4 {
        let k = k as f64;
        let pose = Pose::new(DVec3::new(-0.37 * k, 0.21 * k, 0.013 * k), DQuat::from_rotation_z(0.3 * k) * DQuat::from_rotation_x(0.011 * k));
        warm.renderer.queue().set_space_motion(lamp_space, SpaceMotion::Driven(pose));
        warm.raster(1);
        assert_eq!(warm.resets(), resets, "frame {k}: the lamp is unchanged in its own space");
    }
}

fn sun(world: SpaceId) -> DirectionalLight {
    sun_toward(world, DVec3::new(0.4, 0.2, 0.9))
}

fn sun_toward(world: SpaceId, toward: DVec3) -> DirectionalLight {
    DirectionalLight {
        source: Source::Direction { space: world, toward: toward.normalize() },
        illuminance: Illuminance::Lux(100_000.0),
        color: [1.0; 3],
        shadows: Some(LightShadows::default()),
    }
}

// Guards the in-place redraw of a moving local light: a lamp that moves within its own space
// every frame redraws its own faces where they are (no page released, no reset), draws exactly
// the pages its pixels ask for, never draws the sun's pages, and looks like a cold start with
// the lamp where it ended.
#[test]
fn a_lamp_moving_in_its_space_redraws_its_requested_pages_in_place() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let at = |k: f64| DVec3::new(0.2 * k, 0.1 * k, 4.0);
    let mut warm = rig(&m, occluder, false);
    warm.lights().create(sun(warm.world));
    let lamp = warm.lights().create(sphere_light(warm.world, at(0.0), 0.4, Some(LightShadows::default())));
    warm.settle();
    let before = warm.stats();
    for k in 1..=4 {
        warm.lights().set(lamp, sphere_light(warm.world, at(k as f64), 0.4, Some(LightShadows::default())));
        warm.raster(1);
        let (drawn, requested, stats) = (warm.drawn(), warm.requested(), warm.stats());
        eprintln!("frame {k}: sun drew {} pages, the lamp's faces {:?}; requested {:?}", drawn[0], &drawn[1..], &requested[1..]);
        assert_eq!(drawn[0], 0, "frame {k}: the sun's pages are untouched");
        assert_eq!(drawn[1..], requested[1..], "frame {k}: each face draws the pages its pixels ask for, no more");
        assert!(drawn[1..].iter().sum::<u32>() > 0, "frame {k}: the lamp's faces are drawn again");
        assert_eq!((stats.resets, stats.released), (before.resets, before.released), "frame {k}: no reset and no page released");
        assert_eq!(stats.redrawn, before.redrawn + 6 * k as u32, "frame {k}: the six faces are redrawn in place");
    }
    let moved = warm.raster(1);
    let mut cold = rig(&m, occluder, false);
    cold.lights().create(sun(cold.world));
    cold.lights().create(sphere_light(cold.world, at(4.0), 0.4, Some(LightShadows::default())));
    cold.settle();
    let fresh = cold.raster(1);
    let stale = worst_difference(&moved, &fresh);
    eprintln!("warm against cold: {stale:.2e}");
    assert!(stale < 1e-3, "no stale page is left: {stale}");
}

// Guards the in-place redraw of a face whose space moves relative to the casters: a lamp whose
// shadow anchor is the world (so its pages are fixed to the casters) in a space that moves every
// frame has its place in the anchor change, and a lamp in its own anchor (the default) sees the
// casters move instead. Both redraw in place with nothing released or reset, draw what their
// pixels ask for and look like a cold start with the lamp where it ended.
#[test]
fn a_lamp_whose_space_moves_every_frame_redraws_its_requested_pages_in_place() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let pose = |k: f64| Pose::new(DVec3::new(0.2 * k, -0.1 * k, 0.0), DQuat::from_rotation_z(0.05 * k));
    for anchored_in_world in [true, false] {
        let mut warm = rig(&m, occluder, false);
        let lamp_space = warm.renderer.queue().create_space(SpaceDesc { label: "lamp".into(), parent: Some(warm.world), motion: SpaceMotion::Driven(Pose::WORLD) });
        let shadows = LightShadows { anchor: anchored_in_world.then_some(warm.world), ..Default::default() };
        warm.lights().create(sphere_light(lamp_space, DVec3::new(0.0, 0.0, 4.0), 0.4, Some(shadows)));
        warm.settle();
        let before = warm.stats();
        for k in 1..=4 {
            warm.renderer.queue().set_space_motion(lamp_space, SpaceMotion::Driven(pose(k as f64)));
            warm.raster(1);
            let (drawn, requested, stats) = (warm.drawn(), warm.requested(), warm.stats());
            eprintln!("world anchor {anchored_in_world}, frame {k}: drew {drawn:?}, requested {requested:?}");
            assert_eq!(drawn, requested, "frame {k}: each face draws the pages its pixels ask for");
            assert!(drawn.iter().sum::<u32>() > 0, "frame {k}: the faces are drawn again");
            assert_eq!((stats.resets, stats.released), (before.resets, before.released), "frame {k}: no reset and no page released");
        }
        let moved = warm.raster(1);
        let mut cold = rig(&m, occluder, false);
        let cold_space = cold.renderer.queue().create_space(SpaceDesc { label: "lamp".into(), parent: Some(cold.world), motion: SpaceMotion::Driven(pose(4.0)) });
        let shadows = LightShadows { anchor: anchored_in_world.then_some(cold.world), ..Default::default() };
        cold.lights().create(sphere_light(cold_space, DVec3::new(0.0, 0.0, 4.0), 0.4, Some(shadows)));
        cold.settle();
        let stale = worst_difference(&moved, &cold.raster(1));
        eprintln!("warm against cold: {stale:.2e}");
        assert!(stale < 1e-3, "world anchor {anchored_in_world}: no stale page is left: {stale}");
    }
}

// Guards the per-map page cache against a map coming and going: adding a lamp draws only the
// lamp's faces, removing it draws nothing, and the sun's pages are never reset. After each the
// image equals a cold start with the same lights.
#[test]
fn adding_and_removing_a_lamp_leaves_the_sun_cached() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let mut warm = rig(&m, occluder, false);
    warm.lights().create(sun(warm.world));
    warm.settle();
    let resets = warm.resets();
    let lamp = warm.lights().create(sphere_light(warm.world, DVec3::new(0.0, 0.0, 4.0), 0.4, Some(LightShadows::default())));
    let added = warm.raster(1);
    let drawn = warm.drawn();
    eprintln!("added: sun drew {} pages, the lamp's faces {:?}", drawn[0], &drawn[1..]);
    assert_eq!(drawn[0], 0, "the sun's pages are untouched by a new lamp");
    assert!(drawn[1..].iter().sum::<u32>() > 0, "the lamp's faces are drawn");
    assert_eq!(warm.resets(), resets, "adding a lamp is no global reset");
    let mut cold = rig(&m, occluder, false);
    cold.lights().create(sun(cold.world));
    cold.lights().create(sphere_light(cold.world, DVec3::new(0.0, 0.0, 4.0), 0.4, Some(LightShadows::default())));
    cold.settle();
    let stale_added = worst_difference(&added, &cold.raster(1));
    warm.lights().remove(lamp);
    let removed = warm.raster(1);
    assert_eq!(warm.drawn(), [0], "removing a lamp draws nothing");
    assert_eq!(warm.resets(), resets, "removing a lamp is no global reset");
    let mut sun_only = rig(&m, occluder, false);
    sun_only.lights().create(sun(sun_only.world));
    sun_only.settle();
    let stale_removed = worst_difference(&removed, &sun_only.raster(1));
    eprintln!("warm against cold: added {stale_added:.2e}, removed {stale_removed:.2e}");
    assert!(stale_added < 1e-3 && stale_removed < 1e-3, "no stale page is left: {stale_added}, {stale_removed}");
}

// Guards the page-table allocator: with a table that holds exactly the sun and two sphere lights,
// removing one lamp and adding another takes the freed run (a table with no contiguous gap would
// have to place every map again and reset every page), so the sun's pages and the other lamp's
// stay cached, and the new lamp draws as a cold start would.
#[test]
fn a_new_lamp_takes_the_entries_a_removed_one_freed() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let tight = lighting::VirtualShadowConfig { page_table_entries: 262_144 + 2 * 6 * lighting::vsm::face_entries(lighting::VirtualShadowConfig::default().face_levels), ..Default::default() };
    let lamp = |world, x| sphere_light(world, DVec3::new(x, 0.0, 4.0), 0.4, Some(LightShadows::default()));
    let mut warm = rig(&m, occluder, false);
    warm.renderer.feature_mut(warm.lighting).unwrap().set_virtual_shadows(tight).unwrap();
    warm.lights().create(sun(warm.world));
    let (a, _b) = (warm.lights().create(lamp(warm.world, -1.5)), warm.lights().create(lamp(warm.world, 1.5)));
    warm.settle();
    let resets = warm.resets();
    warm.lights().remove(a);
    warm.raster(1);
    warm.lights().create(lamp(warm.world, 0.0));
    let swapped = warm.raster(1);
    let drawn = warm.drawn();
    eprintln!("swapped: {drawn:?}");
    assert_eq!(warm.resets(), resets, "the new lamp fits the freed run: no global reset");
    assert_eq!(drawn.iter().filter(|&&n| n > 0).count(), 5, "only the new lamp's faces draw (a sphere's faces on a 128 px plane: five hold pixels)");
    let mut cold = rig(&m, occluder, false);
    cold.renderer.feature_mut(cold.lighting).unwrap().set_virtual_shadows(tight).unwrap();
    cold.lights().create(sun(cold.world));
    cold.lights().create(lamp(cold.world, 1.5));
    cold.lights().create(lamp(cold.world, 0.0));
    cold.settle();
    let stale = worst_difference(&swapped, &cold.raster(1));
    assert!(stale < 1e-3, "no stale page is left: {stale}");
}

// Guards the time-of-day path: a sun that turns a little every frame keeps every page where it
// is and draws each resident page again along the exact new direction (no reset, no frame with a
// missing or coarser page, no page left along the old direction), and the image equals a cold
// start with the sun at that direction at every step. Measured: pages drawn per frame.
#[test]
fn a_turning_sun_redraws_its_resident_pages_in_place() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let toward = |k: f64| DVec3::new(0.4 + 0.02 * k, 0.2, 0.9);
    let mut warm = rig(&m, occluder, false);
    let id = warm.lights().create(sun_toward(warm.world, toward(0.0)));
    warm.settle();
    let resets = warm.resets();
    for k in 1..=5 {
        warm.lights().set(id, sun_toward(warm.world, toward(k as f64)));
        let turned = warm.raster(1);
        let stats = warm.renderer.feature(warm.lighting).unwrap().virtual_shadow_stats(&warm.device).unwrap().unwrap();
        let drawn = warm.drawn()[0];
        eprintln!("step {k}: drew {drawn} pages; requested {}, resident {}, pending {}, overflow {}", stats.requested, stats.resident, stats.pending, stats.overflow);
        assert_eq!(warm.resets(), resets, "step {k}: no reset");
        assert_eq!((stats.pending, stats.overflow), (0, 0), "step {k}: nothing waits and nothing is coarsened");
        assert!(drawn > 0 && drawn == stats.requested, "step {k}: every requested page is drawn again: {drawn} of {}", stats.requested);
        let mut cold = rig(&m, occluder, false);
        cold.lights().create(sun_toward(cold.world, toward(k as f64)));
        cold.settle();
        let stale = worst_difference(&turned, &cold.raster(1));
        assert!(stale < 1e-3, "step {k}: the warm image is the cold one: {stale}");
    }
}

// Guards the reach of a face's penumbra: a 0.8 m radius light 8 m above the plane and a 1 m ball
// 3 m below it give a penumbra 5/3 of the light's radius wide (1.3 m), 17% of the distance along
// the axis, where a face's tail used to end at 9% (the coarsest level's filter reach) and, once
// the pixel's own level was finer, where the blocker search stopped. Measured before the change
// (2026-12-14): lit mean 0.057 (the tail read as lit), penumbra mean 0.155 and max 0.350, and
// with a lod bias of -3 (a frame eight times as wide) lit mean 0.076 and max 0.38. Now measured:
// lit mean 0.003, penumbra mean 0.032, max 0.140, the same at both resolutions.
#[test]
fn a_wide_penumbra_reaches_as_far_as_the_tracers() {
    let occluder = Occluder { center: DVec3::new(0.8, 0.0, 5.0), radius: 1.0 };
    let light = |q: &lighting::LightQueue, world, shadows| q.create(sphere_light(world, DVec3::new(0.0, 0.0, 8.0), 0.8, shadows));
    // The second run has the pixel's level three finer, as in a frame eight times as wide.
    for lod_bias in [0.0, -3.0] {
        let bands = compare_with(lighting::VirtualShadowConfig { lod_bias, ..Default::default() }, occluder, light);
        assert!(bands.pixels[0] > 100 && bands.pixels[1] > 100, "lit and penumbra pixels: {bands:?}");
        assert!(bands.mean_error[0] < 0.01, "lod bias {lod_bias}: the tail is not read as lit: {bands:?}");
        assert!(bands.mean_error[1] < 0.06 && bands.worst < 0.25, "lod bias {lod_bias}: the penumbra profile: {bands:?}");
    }
}

/// Evaluates `light_volume_visibility` of the view's first local light at points of a medium
/// (render space, metres from the camera), so a test can read the visibility a fog sample would
/// get. No lit pass calls it for a local light today (the sky's fog is lit by the sun only).
struct VolumeProbe {
    points: Buffer,
    out: Buffer,
    gpu: Option<(BindingLayout, BindingLayout, ComputePipeline)>,
    view_set: Option<BindingSet>,
    lighting: Option<lighting::LightingFrame>,
    resources: Option<(render_core::graph::BufferRes, render_core::graph::BufferRes)>,
}

const PROBE: &str = r#"
import lighting::lights::{light_records, light_range, light_volume_visibility};
@group(3) @binding(0) var<storage, read_write> probe_out: array<f32>;
@group(3) @binding(1) var<storage, read> probe_points: array<vec4f>;
@compute @workgroup_size(64) fn probe(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&probe_points) { return; }
    let r = light_range(0u);
    probe_out[id.x] = light_volume_visibility(light_records[r.x + r.y], probe_points[id.x].xyz);
}
"#;

impl RenderFeature for VolumeProbe {
    fn name(&self) -> &'static str {
        "volume probe"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> std::result::Result<(), FeatureError> {
        lighting::gpu::add_modules(ctx.shaders);
        ctx.shaders.add("probe::volume", PROBE);
        ctx.build_in(&[Phase::Post]);
        let rw = BindingKind::Storage { read_only: false };
        let ro = BindingKind::Storage { read_only: true };
        let lighting_layout = ctx.device.create_binding_layout(&BindingLayoutDesc { label: "probe lighting", entries: &lighting::GROUP2_ENTRIES })?;
        let probe_layout = ctx.device.create_binding_layout(&BindingLayoutDesc { label: "probe", entries: &[rw, ro] })?;
        let shader = ctx.shaders.shader(ctx.device, "probe", &render_core::shaders::compose::Link::new("probe::volume"))?;
        let pipeline = ctx.device.create_compute_pipeline(&ComputePipelineDesc { label: "probe", shader: &shader, entry: "probe", sets: &[ctx.view_layout, &lighting_layout, &probe_layout], immediate_size: 0 })?;
        self.gpu = Some((lighting_layout, probe_layout, pipeline));
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> std::result::Result<(), FeatureError> {
        use render_core::graph::{BufferAccess, Import};
        if ctx.phase != Phase::Post {
            return Ok(());
        }
        let lighting = graph.blackboard().get::<lighting::LightingFrame>().ok_or("the probe needs lighting")?;
        let (out, points) = (graph.import_buffer(&self.out, Import::READ_WRITE), graph.import_buffer(&self.points, Import::READ_WRITE));
        self.view_set = Some(ctx.view_set.clone());
        self.lighting = Some(lighting);
        self.resources = Some((out, points));
        lighting.declare(graph.compute_pass("volume probe", ctx.owner(0)).buffer(out, BufferAccess::StorageWrite).buffer(points, BufferAccess::StorageRead)).finish()?;
        Ok(())
    }
    fn execute(&self, _: u32, ctx: &mut render_core::graph::PassContext) -> std::result::Result<(), FeatureError> {
        use render_core::graph::PassBinding;
        let (lighting_layout, probe_layout, pipeline) = self.gpu.as_ref().ok_or("not registered")?;
        let (out, points) = self.resources.ok_or("not built")?;
        let lighting_set = ctx.binding_set(lighting_layout, self.lighting.ok_or("not built")?.bindings())?;
        let set = ctx.binding_set(probe_layout, [PassBinding::Buffer(out), PassBinding::Buffer(points)])?;
        let view_set = self.view_set.as_ref().ok_or("not built")?;
        let cp = ctx.compute()?;
        cp.set_pipeline(pipeline);
        cp.set_binding_set(1, view_set);
        cp.set_binding_set(2, &lighting_set);
        cp.set_binding_set(3, &set);
        cp.dispatch(1, 1, 1);
        Ok(())
    }
}

// Guards `light_volume_visibility` for a local light's faces: one tap per medium sample through
// the face its point lies in. Points on the far side of the ball from a sphere light read dark
// (the umbra), points between the light and the ball, beside the shadow and in the other faces
// read lit. The sun's version of this reads the one clipmap. (No lit pass calls it for a local
// light yet; this is the function alone.)
#[test]
fn a_medium_point_behind_the_ball_is_in_a_local_lights_shadow() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let mut r = rig(&m, occluder, false);
    let device = r.device.clone();
    let make = |n: u64| device.create_buffer(&BufferDesc { label: "probe", size: n, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    // Light at (0, 0, 4); the ball's shadow runs along (1, 0, -1) beyond it.
    let at = |p: [f64; 3]| [p[0] as f32, p[1] as f32, p[2] as f32 - HEIGHT as f32, 0.0];
    let points = [
        ("behind the ball, on the shadow axis", [3.4, 0.0, 0.6], 0.0),
        ("behind the ball, a little off axis", [3.2, 0.1, 0.8], 0.0),
        ("between the light and the ball", [1.25, 0.0, 2.75], 1.0),
        ("beside the shadow", [3.4, 1.5, 0.6], 1.0),
        ("the other side of the light", [-3.4, 0.0, 0.6], 1.0),
        ("in the +y face", [0.0, 3.4, 0.6], 1.0),
        ("above the light, in the +z face", [0.0, 0.5, 6.0], 1.0),
    ];
    let probe = VolumeProbe { points: make(16 * points.len() as u64), out: make(4 * points.len() as u64), gpu: None, view_set: None, lighting: None, resources: None };
    let (points_buffer, out_buffer) = (probe.points.clone(), probe.out.clone());
    r.renderer.add_feature(probe).unwrap();
    let data: Vec<[f32; 4]> = points.iter().map(|p| at(p.1)).collect();
    device.write_buffer(&points_buffer, 0, bytemuck::cast_slice(&data));
    r.lights().create(sphere_light(r.world, DVec3::new(0.0, 0.0, 4.0), 0.4, Some(LightShadows::default())));
    r.settle();
    let bytes = device.read_buffer(&out_buffer, 0, 4 * points.len() as u64).unwrap();
    let seen: &[f32] = bytemuck::cast_slice(&bytes);
    for ((what, _, expected), got) in points.iter().zip(seen) {
        eprintln!("{what}: visibility {got:.3}");
        assert!((got - expected).abs() < 0.1, "{what}: expected {expected}, got {got}");
    }
}

// Guards the allocator's fallback for a fragmented page table: a table that holds four sphere
// lights is filled with them, two that are not neighbours go, and a sun that fits the free
// entries in all but in no one run of them arrives. Every map is then placed again from entry 0
// and every page dropped, once, with nothing lost: the image equals a cold start with the lights
// that are left and the sun.
#[test]
fn a_sun_that_fits_no_gap_resets_the_table_once_and_looks_as_a_cold_start() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let lamp_entries = 6 * lighting::vsm::face_entries(lighting::VirtualShadowConfig::default().face_levels);
    let tight = lighting::VirtualShadowConfig { page_table_entries: 4 * lamp_entries, ..Default::default() };
    let lamp = |world, x| sphere_light(world, DVec3::new(x, 0.0, 4.0), 0.4, Some(LightShadows::default()));
    let mut warm = rig(&m, occluder, false);
    warm.renderer.feature_mut(warm.lighting).unwrap().set_virtual_shadows(tight).unwrap();
    let ids: Vec<LightId> = [-3.0, -1.0, 1.0, 3.0].map(|x| warm.lights().create(lamp(warm.world, x))).to_vec();
    warm.settle();
    let resets = warm.stats().resets;
    warm.lights().remove(ids[0]);
    warm.lights().remove(ids[2]);
    warm.lights().create(sun(warm.world));
    let after = warm.raster(1);
    assert_eq!(warm.stats().resets, resets + 1, "no gap holds the sun: one global reset");
    assert_eq!(warm.raster(1).len(), after.len());
    assert_eq!(warm.stats().resets, resets + 1, "and only one");
    let mut cold = rig(&m, occluder, false);
    cold.renderer.feature_mut(cold.lighting).unwrap().set_virtual_shadows(tight).unwrap();
    cold.lights().create(sun(cold.world));
    cold.lights().create(lamp(cold.world, -1.0));
    cold.lights().create(lamp(cold.world, 3.0));
    cold.settle();
    let stale = worst_difference(&after, &cold.raster(1));
    eprintln!("warm against cold: {stale:.2e}");
    assert!(stale < 1e-3, "no stale page is left: {stale}");
}

// Guards the in-place redraw with two suns: each turns every frame, each clipmap keeps its pages,
// draws exactly the pages its pixels ask for (neither map's pages are drawn along the other's
// direction), and the image is the cold start's.
#[test]
fn two_turning_suns_each_redraw_their_requested_pages_in_place() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let (a, b) = (|k: f64| DVec3::new(0.4 + 0.02 * k, 0.2, 0.9), |k: f64| DVec3::new(-0.5, 0.3 - 0.015 * k, 0.8));
    let mut warm = rig(&m, occluder, false);
    let (first, second) = (warm.lights().create(sun_toward(warm.world, a(0.0))), warm.lights().create(sun_toward(warm.world, b(0.0))));
    warm.settle();
    let before = warm.stats();
    for k in 1..=4 {
        warm.lights().set(first, sun_toward(warm.world, a(k as f64)));
        warm.lights().set(second, sun_toward(warm.world, b(k as f64)));
        let turned = warm.raster(1);
        let (drawn, requested, stats) = (warm.drawn(), warm.requested(), warm.stats());
        eprintln!("step {k}: drew {drawn:?}, requested {requested:?}, pending {}, overflow {}", stats.pending, stats.overflow);
        assert_eq!(drawn, requested, "step {k}: each sun draws the pages its pixels ask for");
        assert!(drawn.iter().all(|&n| n > 0), "step {k}: both suns are drawn again: {drawn:?}");
        assert_eq!((stats.resets, stats.released, stats.pending, stats.overflow), (before.resets, before.released, 0, 0), "step {k}: nothing reset, released, deferred or coarsened");
        assert_eq!(stats.redrawn, before.redrawn + 2 * k as u32);
        let mut cold = rig(&m, occluder, false);
        cold.lights().create(sun_toward(cold.world, a(k as f64)));
        cold.lights().create(sun_toward(cold.world, b(k as f64)));
        cold.settle();
        let stale = worst_difference(&turned, &cold.raster(1));
        assert!(stale < 1e-3, "step {k}: the warm image is the cold one: {stale}");
    }
}

// Measures pool pressure: a frame whose pixels are eight times as fine (a lod bias of -4) asks the
// sun for 746 pages and the pool has 256. The level bias rises a quarter level per frame while
// requests overflow (1.5 after six frames here) and holds there once they fit, with nothing
// overflowing and no frame-to-frame flapping; every pixel is coarsened by the same amount (one
// bias for all, so no hole in the finest level) and the umbra of the full-size pool's image
// stays dark (1 of 140 pixels leaks). A pool smaller than the coarse levels' own pages around
// the camera (75 for the sun) cannot be helped by any bias: they alone overflow it.
#[test]
fn a_pool_that_is_too_small_coarsens_every_pixel_evenly_and_leaves_no_hole() {
    let m = white_lambertian();
    let occluder = Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 };
    let mut full = rig(&m, occluder, false);
    full.renderer.feature_mut(full.lighting).unwrap().set_virtual_shadows(lighting::VirtualShadowConfig { lod_bias: -4.0, ..Default::default() }).unwrap();
    full.lights().create(sun(full.world));
    full.settle();
    let reference = full.raster(1);
    let small = lighting::VirtualShadowConfig { pool_size: 2048, lod_bias: -4.0, ..Default::default() };
    let mut r = rig(&m, occluder, false);
    r.renderer.feature_mut(r.lighting).unwrap().set_virtual_shadows(small).unwrap();
    r.lights().create(sun(r.world));
    let (mut last, mut biases) = (0.0, Vec::new());
    for frame in 0..24 {
        r.raster(1);
        let s = r.stats();
        eprintln!("frame {frame}: bias {:.2}, overflow {}, requested {}, resident {}, free {}", s.level_bias, s.overflow, s.requested, s.resident, s.free);
        assert!(s.level_bias <= 4.0 && s.resident <= 256, "the bias is capped and the pool is not overfull: {s:?}");
        if s.overflow > 0 {
            assert!(s.level_bias >= last, "frame {frame}: the bias never falls while pages overflow: {} after {last}", s.level_bias);
        }
        last = s.level_bias;
        biases.push(s.level_bias);
    }
    let s = r.stats();
    assert_eq!(s.overflow, 0, "the pages fit once the level is coarse enough: {s:?}");
    assert!(biases[12..].iter().all(|&b| b == biases[23]) && biases[23] < 4.0, "the bias holds: {biases:?}");
    eprintln!("settled: bias {:.2}, overflow {}, requested {}", s.level_bias, s.overflow, s.requested);
    let image = r.raster(1);
    // Pixels the full pool has in shadow (under 5% of its lit plane) stay dark in the small pool's image.
    let lit = reference.iter().map(|c| luminance(*c)).fold(0.0, f32::max);
    let (mut dark, mut leaked) = (0, 0);
    for (a, b) in reference.iter().zip(&image) {
        if luminance(*a) < 0.05 * lit {
            dark += 1;
            leaked += (luminance(*b) > 0.3 * lit) as usize;
        }
    }
    eprintln!("{dark} pixels dark in the full pool's image, {leaked} lit above 30% in the small pool's");
    assert!(dark > 100 && leaked * 20 < dark, "the umbra has no hole: {leaked} of {dark}");
}

// Guards the same against a smooth concave ground, whose facets all tilt toward the lamp: a
// bowl 1.2 m deep at its rim, lamp 0.5 m above its bottom. Nothing blocks the lamp anywhere.
#[test]
fn a_lamp_in_a_bowl_lights_all_of_it() {
    let occluder = Occluder { center: DVec3::new(0.0, 0.0, 30.0), radius: 0.1 };
    let bowl = faceted_ground(32, |_, p| 0.003 * (p.x * p.x + p.y * p.y));
    let bands = compare_on(bowl, lighting::VirtualShadowConfig::default(), occluder, |q, world, shadows| q.create(sphere_light(world, DVec3::new(0.0, 0.0, 0.5), 0.05, shadows)));
    assert!(bands.pixels[0] > 100 && bands.mean_error[0] < 0.03 && bands.worst < 0.15, "{bands:?}");
}

// Guards the caster-change list against overflowing into a reset: six shadowed lamps are 36
// faces of 12 levels, so each changed caster sphere needs up to 432 page rectangles and 40 balls
// moved at once (80 spheres, old and new) need 34,560, past the 8,192 the list holds. That used to
// drop every page of every light (a hitch with many lights and streaming casters); the
// rectangles of each level are merged instead. No reset, and the image is a cold start's.
#[test]
fn many_casters_changing_at_once_among_many_lamps_reset_nothing() {
    let m = white_lambertian();
    let balls = |shift: f64| -> Vec<DVec3> { (0..40).map(|i| DVec3::new(-9.0 + 2.0 * (i % 10) as f64 + shift, -3.0 + 2.0 * (i / 10) as f64, 0.2)).collect() };
    let setup = |shift: f64| {
        let r = rig(&m, Occluder { center: DVec3::new(0.0, 6.0, 8.0), radius: 0.1 }, false);
        for k in 0..6 {
            r.lights().create(sphere_light(r.world, DVec3::new(-5.0 + 2.0 * k as f64, 0.0, 3.0), 0.2, Some(LightShadows::default())));
        }
        let q = r.renderer.feature(r.meshes).unwrap().queue();
        let mesh = q.create_mesh(MeshData::sphere(0.15, 12));
        let ids: Vec<_> = balls(shift).iter().map(|&p| q.create_instance(MeshInstance { mesh, material: r.ball.1, placement: Placement { space: r.world, position: p, rotation: DQuat::IDENTITY }, scale: Vec3::ONE, cast_shadows: true })).collect();
        (r, mesh, ids)
    };
    let (mut warm, mesh, ids) = setup(0.0);
    warm.settle();
    let resets = warm.stats().resets;
    let q = warm.renderer.feature(warm.meshes).unwrap().queue();
    for (id, p) in ids.iter().zip(balls(0.4)) {
        q.set_instance(*id, MeshInstance { mesh, material: warm.ball.1, placement: Placement { space: warm.world, position: p, rotation: DQuat::IDENTITY }, scale: Vec3::ONE, cast_shadows: true });
    }
    let moved = warm.raster(1);
    let stats = warm.stats();
    eprintln!("resets {} -> {}, entries in use {}, redrawn pages {:?}", resets, stats.resets, stats.entries, warm.drawn().iter().sum::<u32>());
    assert_eq!(stats.resets, resets, "forty moved casters merged their rectangles: {:?}", stats.reset_causes);
    let (mut cold, ..) = setup(0.4);
    cold.settle();
    let stale = worst_difference(&moved, &cold.raster(1));
    eprintln!("warm against cold: {stale:.2e}");
    assert!(stale < 1e-3, "no stale page is left: {stale}");
}

// Guards the report of a light left unshadowed: a lamp that does not fit the page table is
// reported when it first goes without shadows, not at every frame it stays so (the dusk view with
// 33 lights repeated it 25,024 times in 1,088 frames); the lamps that fit keep their cached pages
// all the while, and a lamp that is removed and added again is reported again.
#[test]
fn a_lamp_left_unshadowed_is_reported_once() {
    let m = white_lambertian();
    let one = 6 * lighting::vsm::face_entries(lighting::VirtualShadowConfig::default().face_levels);
    let mut r = rig(&m, Occluder { center: DVec3::new(2.5, 0.0, 1.5), radius: 0.5 }, false);
    r.renderer.feature_mut(r.lighting).unwrap().set_virtual_shadows(lighting::VirtualShadowConfig { page_table_entries: one, ..Default::default() }).unwrap();
    let kept = r.lights().create(sphere_light(r.world, DVec3::new(-2.0, 0.0, 4.0), 0.3, Some(LightShadows::default())));
    let left_out = r.lights().create(sphere_light(r.world, DVec3::new(2.0, 0.0, 4.0), 0.3, Some(LightShadows::default())));
    let mut reports = Vec::new();
    for t in 0..8 {
        reports.extend(r.frame_reports(t as f64));
    }
    assert_eq!(reports.len(), 1, "{reports:?}");
    assert!(reports[0].contains("unshadowed") && reports[0].contains(&format!("{left_out:?}")), "{reports:?}");
    let resets = r.stats().resets;
    assert_eq!(resets, 1, "the lamp that does not fit disturbed no map (only the first frame resets)");
    // The lamp that fits goes, the other now fits and is not reported.
    r.lights().remove(kept);
    let reports: Vec<String> = (8..12).flat_map(|t| r.frame_reports(t as f64)).collect();
    assert!(reports.is_empty(), "{reports:?}");
}
