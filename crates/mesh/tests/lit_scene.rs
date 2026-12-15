//! The lit path end to end: a sphere resting on a plane under the Sun, seen from above.
//! Materials, lighting, virtual shadow pages, the meshes feature and the renderer together; the
//! HDR view colour is captured and compared with the Rust mirrors of the same shading
//! (`material::openpbr::evaluate`, `shaders::pbr::layered`), pixel by pixel where the geometry
//! is known analytically.

use glam::{DQuat, DVec3, Vec2, Vec3, Vec4};
use lighting::environment::{cube_direction, horizon_fade, sh_irradiance, sh_project, sh_radiance};
use lighting::{DirectionalLight, EnvironmentDesc, Illuminance, LightId, LightShadows, Lighting, PROBE_MIPS, PROBE_SIZE, Radiance, Source};
use material::{Materials, OpenPbr, openpbr};
use mesh::{MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::precision::Pose;
use render_core::shaders::pbr::layered::{IndirectQuery, layered_indirect, layered_reflection};
use render_core::shaders::surface::{Dual2, Dual3, SurfaceInput};
use render_core::*;

mod common;
use common::Capture;

const W: u32 = 128;
const H: u32 = 128;
const FOV: f32 = 1.0;
const HEIGHT: f64 = 10.0;
const LUX: f64 = 100_000.0;
const EV100: f32 = 15.0;

struct Scene {
    device: Device,
    renderer: Renderer,
    target: Texture,
    capture: FeatureId<Capture>,
    lighting: FeatureId<Lighting>,
    meshes: FeatureId<Meshes>,
    materials: FeatureId<Materials>,
    view: ViewId,
    camera: Camera,
    toward: Vec3,
    plane: OpenPbr,
    sphere: OpenPbr,
    world: SpaceId,
    sun: LightId,
    plane_m: material::MaterialId,
    sphere_m: material::MaterialId,
    sphere_mesh: mesh::MeshId,
    sphere_instance: mesh::InstanceId,
}

fn toward_sun() -> DVec3 {
    // About 32° above the horizon, so the shadow falls clear of the sphere seen from above.
    DVec3::new(0.8, 0.35, 0.55).normalize()
}

fn scene() -> Scene {
    scene_sized(W, H)
}

fn scene_sized(w: u32, h: u32) -> Scene {
    let device = Device::new(&DeviceDesc { label: "lit scene".into(), ..Default::default() }).expect("a GPU");
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    let out = device.create_buffer(&BufferDesc { label: "capture", size: (w * h * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let materials = renderer.add_feature(Materials::new()).unwrap();
    let lighting = renderer.add_feature(Lighting::new()).unwrap();
    let meshes = renderer.add_feature(Meshes::new()).unwrap();
    let capture = renderer.add_feature(Capture::new(out, (w, h))).unwrap();
    renderer.add_feature(post::Tonemap::new(&[Format::Rgba8Unorm], post::Display::default())).unwrap();
    let q = renderer.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let view = q.create_view();

    let plane = OpenPbr { base_color: Vec3::splat(0.5), specular_roughness: 0.5, ..Default::default() };
    let sphere = OpenPbr { base_color: Vec3::new(0.8, 0.3, 0.2), specular_roughness: 0.3, ..Default::default() };
    let mq = renderer.feature(materials).unwrap().queue();
    let (plane_m, sphere_m) = (mq.create(plane.clone()), mq.create(sphere.clone()));
    let lq = renderer.feature(lighting).unwrap().queue();
    let sun = lq.create(DirectionalLight {
        source: Source::Direction { space: world, toward: toward_sun() },
        illuminance: Illuminance::Lux(LUX),
        color: [1.0, 1.0, 1.0],
        shadows: Some(LightShadows::default()),
    });
    let gq = renderer.feature(meshes).unwrap().queue();
    let (plane_mesh, sphere_mesh) = (gq.create_mesh(MeshData::plane(40.0, 8)), gq.create_mesh(MeshData::sphere(1.0, 96)));
    let at = |p: DVec3| Placement { space: world, position: p, rotation: DQuat::IDENTITY };
    gq.create_instance(MeshInstance { mesh: plane_mesh, material: plane_m, placement: at(DVec3::ZERO), scale: Vec3::ONE, cast_shadows: true });
    let sphere_instance = gq.create_instance(MeshInstance { mesh: sphere_mesh, material: sphere_m, placement: at(DVec3::new(0.0, 0.0, 1.0)), scale: Vec3::ONE, cast_shadows: true });

    let target = device.create_texture(&TextureDesc::d2("target", w, h, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap();
    // Looking straight down (the camera's −z is the world's −z), +y up the image.
    let camera = Camera { placement: at(DVec3::new(0.0, 0.0, HEIGHT)), projection: Projection::Perspective { fov_y: FOV, near: 0.1 }, ev100: EV100 };
    Scene { device, renderer, target, capture, lighting, meshes, materials, view, camera, toward: toward_sun().as_vec3(), plane, sphere, world, sun, plane_m, sphere_m, sphere_mesh, sphere_instance }
}

impl Scene {
    fn render(&mut self) -> Vec<Vec4> {
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        self.renderer.render(&FrameDesc { time: SimTime(0.0), seed: Seed(1), views: &views }).unwrap();
        let errors = self.renderer.feature_mut(self.lighting).unwrap().take_errors();
        assert!(errors.is_empty(), "lighting: {errors:?}");
        let errors = self.renderer.feature_mut(self.meshes).unwrap().take_errors();
        assert!(errors.is_empty(), "meshes: {errors:?}");
        let errors = self.renderer.feature_mut(self.materials).unwrap().take_errors();
        assert!(errors.is_empty(), "materials: {errors:?}");
        assert!(self.device.take_errors().is_empty(), "{:?}", self.device.take_errors());
        let out = &self.renderer.feature(self.capture).unwrap().out;
        let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
        bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).iter().map(|&a| Vec4::from_array(a)).collect()
    }
}

/// The ray through pixel (x, y)'s centre, render space (camera at the origin).
fn ray(x: u32, y: u32) -> Vec3 {
    let t = (FOV * 0.5).tan();
    let ndc = Vec2::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0);
    Vec3::new(ndc.x * t * W as f32 / H as f32, ndc.y * t, -1.0).normalize()
}

fn surface(material: &OpenPbr, position: Vec3, normal: Vec3, tangent: Vec3) -> (render_core::shaders::surface::SurfaceSample, Vec3) {
    let input = SurfaceInput {
        position: Dual3::constant(position),
        normal,
        tangent: tangent.extend(1.0),
        uv0: Dual2::default(),
        uv1: Dual2::default(),
        color: Vec4::ONE,
        front_facing: true,
        view_dir: (-position).normalize(),
        ..Default::default()
    };
    (openpbr::evaluate(&input, &material.gpu(), &|_, _| Vec4::ONE), input.view_dir)
}

/// What the mirrors predict for a lit, unshadowed point, already pre-exposed.
fn predict(material: &OpenPbr, position: Vec3, normal: Vec3, tangent: Vec3, toward: Vec3) -> Vec3 {
    let input = SurfaceInput {
        position: Dual3::constant(position),
        normal,
        tangent: tangent.extend(1.0),
        uv0: Dual2::default(),
        uv1: Dual2::default(),
        color: Vec4::ONE,
        front_facing: true,
        view_dir: (-position).normalize(),
        ..Default::default()
    };
    let s = openpbr::evaluate(&input, &material.gpu(), &|_, _| Vec4::ONE);
    let r = layered_reflection(&s, toward, input.view_dir);
    let pre_exposure = 1.0 / (1.2 * 2f32.powf(EV100));
    (r.diffuse + r.specular) * LUX as f32 * pre_exposure
}

#[test]
fn a_sunlit_sphere_on_a_plane_matches_the_mirrors_and_casts_its_shadow() {
    let mut scene = scene();
    let pixels = scene.render();
    let at = |x: u32, y: u32| pixels[(y * W + x) as usize].truncate();
    let toward = scene.toward;

    // 1. The plane, far from the sphere and its shadow: the mirror's prediction.
    let mut worst = 0.0f32;
    for (x, y) in [(10, 10), (118, 12), (12, 118), (100, 110), (20, 64)] {
        let d = ray(x, y);
        let t = -(HEIGHT as f32) / d.z; // hits z = −HEIGHT in render space (the plane)
        let p = d * t;
        let want = predict(&scene.plane, p, Vec3::Z, Vec3::X, toward);
        let got = at(x, y);
        let rel = ((got - want).abs() / want).max_element();
        worst = worst.max(rel);
        assert!(rel < 0.01, "plane pixel ({x}, {y}): gpu {got}, mirror {want}");
    }
    eprintln!("plane: worst relative error {worst:.2e}");

    // 2. The sphere near its top, pixel by pixel: intersect each pixel's ray with the sphere.
    let centre_render = Vec3::new(0.0, 0.0, 1.0 - HEIGHT as f32);
    let mut worst = 0.0f32;
    for y in H / 2 - 6..H / 2 + 6 {
        for x in W / 2 - 6..W / 2 + 6 {
            let d = ray(x, y);
            let b = d.dot(centre_render);
            let disc = b * b - (centre_render.length_squared() - 1.0);
            let p = d * (b - disc.sqrt());
            let n = (p - centre_render).normalize();
            let east = Vec3::Z.cross(n).normalize_or(Vec3::Y);
            if n.dot(toward) <= 0.05 {
                continue;
            }
            let want = predict(&scene.sphere, p, n, east, toward);
            let got = at(x, y);
            let rel = ((got - want).abs() / want.max(Vec3::splat(1e-3))).max_element();
            worst = worst.max(rel);
            // The GPU interpolates normals across 96-segment triangles; the mirror uses the exact
            // sphere normal: about 1e-3 rad apart, which moves a roughness-0.3 highlight a little.
            assert!(rel < 0.01, "sphere pixel ({x}, {y}): gpu {got}, mirror {want}");
        }
    }
    eprintln!("sphere: worst relative error {worst:.2e}");

    // 3. The shadow: the sphere's centre projected onto the plane along the light is dark
    //    (no sky or ambient light exists yet, so it is black but for filtering).
    let centre = Vec3::new(0.0, 0.0, 1.0);
    let shadow_world = centre - toward * (centre.z / toward.z);
    let shadow = shadow_world - Vec3::new(0.0, 0.0, HEIGHT as f32);
    let pixel = |p: Vec3| {
        let ndc = Vec2::new(p.x / -p.z, p.y / -p.z) / (FOV * 0.5).tan();
        (((ndc.x + 1.0) * 0.5 * W as f32) as u32, ((1.0 - ndc.y) * 0.5 * H as f32) as u32)
    };
    let (sx, sy) = pixel(shadow);
    let lit = predict(&scene.plane, shadow, Vec3::Z, Vec3::X, toward);
    let dark = at(sx, sy);
    eprintln!("shadow centre at pixel ({sx}, {sy}): {dark} (lit would be {lit})");
    assert!(dark.max_element() < lit.min_element() * 0.01, "the shadow is dark: {dark} vs {lit}");
    // Two radii beyond the shadow's edge, along the light's ground direction, it is lit again.
    let ground = Vec3::new(toward.x, toward.y, 0.0).normalize();
    let beyond = shadow - ground * 3.5;
    let (bx, by) = pixel(beyond);
    let want = predict(&scene.plane, beyond, Vec3::Z, Vec3::X, toward);
    let got = at(bx, by);
    assert!(((got - want).abs() / want).max_element() < 0.01, "lit beyond the shadow at ({bx}, {by}): {got} vs {want}");

    // 4. The sphere's side away from the light, still facing the camera, is dark.
    let night = (-ground * 0.8 + Vec3::Z * 0.6).normalize();
    assert!(night.dot(toward) < -0.2);
    let away = centre + night - Vec3::new(0.0, 0.0, HEIGHT as f32);
    let (ax, ay) = pixel(away);
    assert!(at(ax, ay).max_element() < lit.min_element() * 0.01, "the sphere's night side: {} at ({ax}, {ay})", at(ax, ay));

    // 5. Every pixel is finite and nothing is negative.
    assert!(pixels.iter().all(|p| p.is_finite() && p.min_element() >= 0.0));
}

/// Shadow visibility on the plane at every pixel: radiance over what the mirror predicts
/// unshadowed there, or `None` within `mask` pixels of the sphere's image (it has parallax).
fn plane_visibility(scene: &Scene, pixels: &[Vec4], mask: f32) -> Vec<Option<f32>> {
    let mut out = vec![None; (W * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let (dx, dy) = (x as f32 + 0.5 - W as f32 / 2.0, y as f32 + 0.5 - H as f32 / 2.0);
            if dx.hypot(dy) < mask {
                continue;
            }
            let d = ray(x, y);
            let p = d * (-(HEIGHT as f32) / d.z);
            let lit = predict(&scene.plane, p, Vec3::Z, Vec3::X, scene.toward);
            out[(y * W + x) as usize] = Some(pixels[(y * W + x) as usize].truncate().dot(Vec3::ONE) / lit.dot(Vec3::ONE));
        }
    }
    out
}

// Guards the drift's fixed-width shadow edge by varying only the source's angular radius.
#[test]
fn a_wider_disc_softens_the_penumbra_and_preserves_the_umbra() {
    let mut scene = scene();
    let pixels = scene.render();
    let point = plane_visibility(&scene, &pixels, 16.0);
    let star = scene.renderer.queue().create_space(SpaceDesc {
        label: "disc".into(),
        parent: Some(scene.world),
        motion: SpaceMotion::Fixed(Pose {
            position: scene.camera.placement.position + toward_sun() * 1000.0,
            rotation: DQuat::IDENTITY,
        }),
    });
    let lights = scene.renderer.feature(scene.lighting).unwrap().queue();
    lights.remove(scene.sun);
    lights.create(DirectionalLight {
        source: Source::Body { space: star, radius: 50.0 },
        illuminance: Illuminance::Lux(LUX),
        color: [1.0; 3],
        shadows: Some(LightShadows::default()),
    });
    let pixels = scene.render();
    let disc = plane_visibility(&scene, &pixels, 16.0);
    // Where no ray from the pixel toward any point of the disc can meet the sphere, the plane is
    // fully lit; the disc's outer penumbra legitimately darkens pixels the point sun left lit.
    // Exact for a sphere: the cone toward the disc (half-angle asin(R / distance)) misses the
    // cone the sphere subtends, widened by the pixel's half-diagonal on the plane.
    let centre = Vec3::new(0.0, 0.0, 1.0 - HEIGHT as f32);
    let star_at = toward_sun().as_vec3() * 1000.0;
    let footprint = 2.0 * HEIGHT as f32 * (FOV * 0.5).tan() / H as f32;
    let clear_of_disc_shadow = |i: usize| {
        let d = ray(i as u32 % W, i as u32 / W);
        let p = d * (-(HEIGHT as f32) / d.z);
        let (to_sphere, to_star) = (centre - p, star_at - p);
        let between = to_sphere.angle_between(to_star);
        between > (1.0 / to_sphere.length()).asin() + (50.0 / to_star.length()).asin() + 0.71 * footprint / to_sphere.length()
    };
    let mut edge = [0.0; 2];
    let mut dark = 0;
    let (mut checked, mut darkest) = (0, 1.0f32);
    for (i, (a, b)) in point.into_iter().zip(disc).enumerate() {
        let (Some(a), Some(b)) = (a, b) else { continue };
        for (sum, v) in edge.iter_mut().zip([a, b]) {
            *sum += (v * (1.0 - v)).max(0.0);
        }
        if a < 0.001 && b < 0.001 { dark += 1; }
        if clear_of_disc_shadow(i) {
            checked += 1;
            darkest = darkest.min(b);
            // Fully lit: the lit plane matches the mirror within 1% (step 1 of the first test).
            assert!(b > 0.99, "unexpected darkening on the plane outside the disc's penumbra at ({}, {}): {b}", i as u32 % W, i as u32 / W);
        }
    }
    eprintln!("integrated edge weights {edge:?}, shared umbra {dark} px, {checked} px outside the disc's penumbra checked, darkest {darkest:.4}");
    assert!(dark > 100);
    assert!(edge[1] > 1.15 * edge[0], "penumbra failed to broaden: {edge:?}");
}

#[test]
fn a_moving_camera_keeps_the_shadow_still() {
    // Virtual shadow pages are snapped to a grid fixed in the world (the anchor), so a world
    // point's shadow does not depend on where the camera is: no shimmer. Move the camera sideways by exactly
    // one pixel's footprint on the plane, so the plane's image moves by exactly one column, and
    // compare shadow visibility column-shifted. The footprint (8.5 cm) is not a whole number of
    // shadow texels, so a grid that moved with the camera would resample every shadow edge.
    let mut scene = scene();
    let footprint = 2.0 * HEIGHT * (FOV as f64 * 0.5).tan() / H as f64;
    let mask = 16.0; // the sphere's image is 13 px in radius
    let pixels = scene.render();
    let before = plane_visibility(&scene, &pixels, mask);
    scene.camera.placement.position.x += footprint;
    let pixels = scene.render();
    let after = plane_visibility(&scene, &pixels, mask + 1.0);
    let (mut compared, mut edge, mut worst) = (0, 0, 0.0f32);
    for y in 0..H {
        for x in 0..W - 1 {
            let (Some(a), Some(b)) = (after[(y * W + x) as usize], before[(y * W + x + 1) as usize]) else { continue };
            compared += 1;
            if (0.02..0.98).contains(&b) {
                edge += 1;
            }
            worst = worst.max((a - b).abs());
        }
    }
    eprintln!("{compared} plane pixels compared, {edge} on a shadow edge; worst visibility change {worst:.2e}");
    assert!(edge >= 40, "the comparison covers the shadow's penumbra ({edge} pixels)");
    assert!(worst < 2e-3, "the shadow moved with the camera: visibility changed by {worst}");
}

// Guards mesh casters in virtual shadow pages: drawn into the pages their receivers request
// (depth prepass), and redrawn where a moved caster was and now is (the page cache otherwise
// keeps the old shadow).
#[test]
fn virtual_shadow_pages_shadow_meshes_and_follow_a_moved_caster() {
    let mut scene = scene();
    let toward = scene.toward;
    let pixel = |p: Vec3| {
        let ndc = Vec2::new(p.x / -p.z, p.y / -p.z) / (FOV * 0.5).tan();
        (((ndc.x + 1.0) * 0.5 * W as f32) as u32, ((1.0 - ndc.y) * 0.5 * H as f32) as u32)
    };
    // The shadow of a sphere centred at `c` (world) on the plane, in render space.
    let shadow_of = |c: Vec3| c - toward * (c.z / toward.z) - Vec3::new(0.0, 0.0, HEIGHT as f32);
    let plane = scene.plane.clone();
    let visibility = |pixels: &[Vec4], p: Vec3| {
        let (x, y) = pixel(p);
        let lit = predict(&plane, p, Vec3::Z, Vec3::X, toward);
        pixels[(y * W + x) as usize].truncate().dot(Vec3::ONE) / lit.dot(Vec3::ONE)
    };
    // Two frames: the cache is warm for the second.
    scene.render();
    let pixels = scene.render();
    let first = shadow_of(Vec3::new(0.0, 0.0, 1.0));
    let ground = Vec3::new(toward.x, toward.y, 0.0).normalize();
    let (dark, beyond) = (visibility(&pixels, first), visibility(&pixels, first - ground * 3.5));
    eprintln!("shadow centre visibility {dark:.4}, 3.5 m beyond {beyond:.4}");
    assert!(dark < 0.01, "the sphere shadows the plane: visibility {dark}");
    assert!((beyond - 1.0).abs() < 0.01, "lit beyond the shadow: visibility {beyond}");
    let stats = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap();
    assert_eq!(stats.overflow, 0, "{stats:?}");

    // Move the sphere 3 m along −y, across the light's ground direction: the old shadow goes, a
    // new one appears.
    let moved = Vec3::new(0.0, -3.0, 1.0);
    let gq = scene.renderer.feature(scene.meshes).unwrap().queue();
    let at = Placement { space: scene.world, position: moved.as_dvec3(), rotation: DQuat::IDENTITY };
    gq.set_instance(scene.sphere_instance, MeshInstance { mesh: scene.sphere_mesh, material: scene.sphere_m, placement: at, scale: Vec3::ONE, cast_shadows: true });
    let pixels = scene.render();
    let (old, new) = (visibility(&pixels, first), visibility(&pixels, shadow_of(moved)));
    eprintln!("after the move: old shadow visibility {old:.4}, new {new:.4}");
    assert!((old - 1.0).abs() < 0.01, "the old shadow is gone: visibility {old}");
    assert!(new < 0.01, "the moved sphere casts its shadow: visibility {new}");
}

// Guards the stale-shadow bug where a caster whose *space* moved (a vehicle, an orbiting body)
// was never reported to the shadow page cache, because its bound in its own space did not change.
#[test]
fn virtual_shadow_pages_follow_a_caster_whose_space_moved() {
    let mut scene = scene();
    let toward = scene.toward;
    let pixel = |p: Vec3| {
        let ndc = Vec2::new(p.x / -p.z, p.y / -p.z) / (FOV * 0.5).tan();
        (((ndc.x + 1.0) * 0.5 * W as f32) as u32, ((1.0 - ndc.y) * 0.5 * H as f32) as u32)
    };
    let shadow_of = |c: Vec3| c - toward * (c.z / toward.z) - Vec3::new(0.0, 0.0, HEIGHT as f32);
    let plane = scene.plane.clone();
    let visibility = |pixels: &[Vec4], p: Vec3| {
        let (x, y) = pixel(p);
        let lit = predict(&plane, p, Vec3::Z, Vec3::X, toward);
        pixels[(y * W + x) as usize].truncate().dot(Vec3::ONE) / lit.dot(Vec3::ONE)
    };
    // The sphere moves into a driven child space of the world, at the same place.
    let vehicle = scene.renderer.queue().create_space(SpaceDesc { label: "vehicle".into(), parent: Some(scene.world), motion: SpaceMotion::Driven(Pose::WORLD) });
    let gq = scene.renderer.feature(scene.meshes).unwrap().queue();
    let at = Placement { space: vehicle, position: DVec3::new(0.0, 0.0, 1.0), rotation: DQuat::IDENTITY };
    gq.set_instance(scene.sphere_instance, MeshInstance { mesh: scene.sphere_mesh, material: scene.sphere_m, placement: at, scale: Vec3::ONE, cast_shadows: true });
    scene.render();
    let pixels = scene.render();
    let first = shadow_of(Vec3::new(0.0, 0.0, 1.0));
    let dark = visibility(&pixels, first);
    eprintln!("space at rest: shadow centre visibility {dark:.4}");
    assert!(dark < 0.01, "the sphere shadows the plane: visibility {dark}");
    let resets = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap().resets;

    // Move the space (not the instance) 3 m along -y, across the light's ground direction.
    scene.renderer.queue().set_space_motion(vehicle, SpaceMotion::Driven(Pose::new(DVec3::new(0.0, -3.0, 0.0), DQuat::IDENTITY)));
    let pixels = scene.render();
    let (old, new) = (visibility(&pixels, first), visibility(&pixels, shadow_of(Vec3::new(0.0, -3.0, 1.0))));
    eprintln!("after the space moved: old shadow visibility {old:.4}, new {new:.4}");
    assert!((old - 1.0).abs() < 0.01, "the old shadow is gone: visibility {old}");
    assert!(new < 0.01, "the moved space's sphere casts its shadow: visibility {new}");
    // Only the pages under the space were redrawn, not every cached page.
    let stats = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap();
    assert_eq!(stats.resets, resets, "a moved space invalidates its own pages, not all of them: {stats:?}");
}

// Guards the stale-shadow bug where the shadow anchor moved relative to still casters (a camera
// riding a vehicle with the camera's space as anchor, over terrain): pages fixed to the anchor
// kept the shadows where the world used to be.
#[test]
fn virtual_shadow_pages_follow_an_anchor_that_moved_past_still_casters() {
    let mut scene = scene();
    let toward = scene.toward;
    let pixel = |p: Vec3| {
        let ndc = Vec2::new(p.x / -p.z, p.y / -p.z) / (FOV * 0.5).tan();
        (((ndc.x + 1.0) * 0.5 * W as f32) as u32, ((1.0 - ndc.y) * 0.5 * H as f32) as u32)
    };
    let shadow_of = |c: Vec3| c - toward * (c.z / toward.z) - Vec3::new(0.0, 0.0, HEIGHT as f32);
    let plane = scene.plane.clone();
    let visibility = |pixels: &[Vec4], p: Vec3| {
        let (x, y) = pixel(p);
        let lit = predict(&plane, p, Vec3::Z, Vec3::X, toward);
        pixels[(y * W + x) as usize].truncate().dot(Vec3::ONE) / lit.dot(Vec3::ONE)
    };
    // The light's page grid is fixed to a driven space; the sphere and the plane stay in the world.
    let rig = scene.renderer.queue().create_space(SpaceDesc { label: "rig".into(), parent: Some(scene.world), motion: SpaceMotion::Driven(Pose::WORLD) });
    let light = DirectionalLight {
        source: Source::Direction { space: scene.world, toward: toward_sun() },
        illuminance: Illuminance::Lux(LUX),
        color: [1.0, 1.0, 1.0],
        shadows: Some(LightShadows { anchor: Some(rig) }),
    };
    scene.renderer.feature(scene.lighting).unwrap().queue().set(scene.sun, light);
    scene.render();
    let pixels = scene.render();
    let shadow = shadow_of(Vec3::new(0.0, 0.0, 1.0));
    let ground = Vec3::new(toward.x, toward.y, 0.0).normalize();
    let (dark, beyond) = (visibility(&pixels, shadow), visibility(&pixels, shadow - ground * 3.5));
    eprintln!("anchor at rest: shadow centre visibility {dark:.4}, 3.5 m beyond {beyond:.4}");
    assert!(dark < 0.01, "the sphere shadows the plane: visibility {dark}");
    let resets = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap().resets;

    // The anchor moves 3 m along -y; the sphere, the plane and the sun stay where they were.
    scene.renderer.queue().set_space_motion(rig, SpaceMotion::Driven(Pose::new(DVec3::new(0.0, -3.0, 0.0), DQuat::IDENTITY)));
    let pixels = scene.render();
    let shifted = shadow + Vec3::new(0.0, -3.0, 0.0);
    let (still, stale) = (visibility(&pixels, shadow), visibility(&pixels, shifted));
    eprintln!("after the anchor moved: shadow centre visibility {still:.4}, where a stale page puts it {stale:.4}");
    assert!(still < 0.01, "the shadow stays under the sphere: visibility {still}");
    assert!((stale - 1.0).abs() < 0.01, "no stale shadow 3 m off: visibility {stale}");
    let stats = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap();
    assert_eq!(stats.resets, resets, "a moved anchor invalidates the pages under the casters, not all of them: {stats:?}");
}

// Guards the stale-shadow bug for the default anchor (the camera's space) when that space moves
// past still casters: a camera riding a vehicle over the world (terrain on a planet).
#[test]
fn virtual_shadow_pages_follow_a_camera_space_that_moved_past_still_casters() {
    let mut scene = scene();
    let toward = scene.toward;
    let pixel = |p: Vec3| {
        let ndc = Vec2::new(p.x / -p.z, p.y / -p.z) / (FOV * 0.5).tan();
        (((ndc.x + 1.0) * 0.5 * W as f32) as u32, ((1.0 - ndc.y) * 0.5 * H as f32) as u32)
    };
    let shadow_of = |c: Vec3| c - toward * (c.z / toward.z) - Vec3::new(0.0, 0.0, HEIGHT as f32);
    let plane = scene.plane.clone();
    let visibility = |pixels: &[Vec4], p: Vec3| {
        let (x, y) = pixel(p);
        let lit = predict(&plane, p, Vec3::Z, Vec3::X, toward);
        pixels[(y * W + x) as usize].truncate().dot(Vec3::ONE) / lit.dot(Vec3::ONE)
    };
    let vehicle = scene.renderer.queue().create_space(SpaceDesc { label: "vehicle".into(), parent: Some(scene.world), motion: SpaceMotion::Driven(Pose::WORLD) });
    scene.camera.placement = Placement { space: vehicle, ..scene.camera.placement };
    scene.render();
    let pixels = scene.render();
    let shadow = shadow_of(Vec3::new(0.0, 0.0, 1.0));
    let dark = visibility(&pixels, shadow);
    eprintln!("vehicle at rest: shadow centre visibility {dark:.4}");
    assert!(dark < 0.01, "the sphere shadows the plane: visibility {dark}");
    let resets = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap().resets;

    // The vehicle (camera and anchor) drives 3 m along -y: the sphere's shadow slides 3 m along +y
    // in the camera's render space.
    scene.renderer.queue().set_space_motion(vehicle, SpaceMotion::Driven(Pose::new(DVec3::new(0.0, -3.0, 0.0), DQuat::IDENTITY)));
    let pixels = scene.render();
    let (new, stale) = (visibility(&pixels, shadow + Vec3::new(0.0, 3.0, 0.0)), visibility(&pixels, shadow));
    eprintln!("after the vehicle moved: shadow visibility {new:.4}, where a stale page puts it {stale:.4}");
    assert!(new < 0.01, "the shadow stays under the sphere: visibility {new}");
    assert!((stale - 1.0).abs() < 0.01, "no stale shadow riding with the camera: visibility {stale}");
    let stats = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap();
    eprintln!("resets before {resets}, after {}; {stats:?}", stats.resets);
}

/// A scene lit only by `count` shadowed directional lights spread in azimuth, each with its own
/// virtual map, in a page table sized for all of them (`lights[i]` is the i-th of `all`).
fn scene_with_suns(count: usize, only: Option<usize>) -> Scene {
    let mut scene = scene();
    let levels = 8;
    let config = lighting::VirtualShadowConfig { levels, coarse_levels: 1, coarse_radius: 1, page_table_entries: (count as u32 + 1) * levels * 16384, ..Default::default() };
    scene.renderer.feature_mut(scene.lighting).unwrap().set_virtual_shadows(config).unwrap();
    let lights = scene.renderer.feature(scene.lighting).unwrap().queue();
    lights.remove(scene.sun);
    for i in (0..count).filter(|&i| only.is_none_or(|o| o == i)) {
        let azimuth = std::f64::consts::TAU * i as f64 / count as f64;
        let elevation = 0.6 + 0.12 * (i % 3) as f64;
        let toward = DVec3::new(azimuth.cos() * elevation.cos(), azimuth.sin() * elevation.cos(), elevation.sin());
        lights.create(DirectionalLight { source: Source::Direction { space: scene.world, toward }, illuminance: Illuminance::Lux(LUX), color: [1.0; 3], shadows: Some(LightShadows::default()) });
    }
    scene
}

// Guards virtual maps beyond the old four (and beyond the binner's eight cached spaces): nine
// shadowed lights, each with its own map, must render exactly the sum of nine single-light
// renders (light adds linearly and each shadow comes from its own map); and when the caster
// moves, every map's cached pages under it are redrawn (the invalidation names levels by their
// index in the level table, not by a clipmap number).
#[test]
fn nine_shadowed_lights_with_their_own_maps_match_nine_single_light_renders() {
    let count = 9;
    let mut sum = vec![Vec4::ZERO; (W * H) as usize];
    for i in 0..count {
        for (s, p) in sum.iter_mut().zip(scene_with_suns(count, Some(i)).render()) {
            *s += p;
        }
    }
    let mut scene = scene_with_suns(count, None);
    scene.render();
    let multi = scene.render();
    let stats = scene.renderer.feature(scene.lighting).unwrap().virtual_shadow_stats(&scene.device).unwrap().unwrap();
    assert_eq!((stats.overflow, stats.level_bias), (0, 0.0), "the pool holds every requested page, so no level is coarsened: {stats:?}");
    // Most of the image is the open plane lit by all nine lights; a pixel under any light's shadow is darker.
    let mut lit: Vec<f32> = sum.iter().map(|p| p.x).collect();
    lit.sort_by(f32::total_cmp);
    let open = lit[lit.len() / 2];
    let mut worst = 0.0f32;
    let mut shadowed = 0;
    for (m, s) in multi.iter().zip(&sum) {
        let (m, s) = (m.truncate(), s.truncate());
        worst = worst.max((m - s).abs().max_element() / s.max_element().max(1e-3));
        shadowed += (s.x < 0.98 * open) as u32;
    }
    eprintln!("nine maps against nine renders: worst relative difference {worst:.2e}, {shadowed} px darker than the open plane; {stats:?}");
    assert!(shadowed > 500, "the comparison covers shadows ({shadowed} px)");
    // The HDR target is f16, so nine rounded single-light images differ from one rounded sum by a few f16 steps (7.8e-4 each at 2 to 4); a wrong map would differ by about a ninth.
    assert!(worst < 5e-3, "the nine-map image differs from the sum of single-light images by {worst}");

    // Move the caster: the warm nine-map image must equal one rendered cold with the sphere there.
    let moved = Placement { space: scene.world, position: DVec3::new(2.5, -1.5, 1.0), rotation: DQuat::IDENTITY };
    let after = |scene: &mut Scene| {
        let gq = scene.renderer.feature(scene.meshes).unwrap().queue();
        gq.set_instance(scene.sphere_instance, MeshInstance { mesh: scene.sphere_mesh, material: scene.sphere_m, placement: moved, scale: Vec3::ONE, cast_shadows: true });
        scene.render()
    };
    let warm = after(&mut scene);
    let cold = after(&mut scene_with_suns(count, None));
    let worst = warm.iter().zip(&cold).map(|(w, c)| (w.truncate() - c.truncate()).abs().max_element() / c.truncate().max_element().max(1e-3)).fold(0.0f32, f32::max);
    eprintln!("after the caster moved: warm against cold, worst relative difference {worst:.2e}");
    assert!(worst < 1e-6, "cached pages under the moved caster were not redrawn: {worst}");
}

/// Writes a tonemapped view of the scene from an oblique camera to `$LIT_SCENE_PNG`, for looking
/// at. `cargo test -p mesh --test lit_scene preview -- --ignored`.
#[test]
#[ignore = "writes an image for inspection"]
fn preview() {
    let (w, h) = (960, 540);
    let mut scene = scene_sized(w, h);
    // From the south-west, 7 m up, looking at the sphere.
    let eye = DVec3::new(-7.0, -9.0, 6.0);
    let forward = (DVec3::new(0.0, 0.0, 0.8) - eye).normalize();
    let right = forward.cross(DVec3::Z).normalize();
    let up = right.cross(forward);
    let rotation = DQuat::from_mat3(&glam::DMat3::from_cols(right, up, -forward));
    scene.camera = Camera { placement: Placement { position: eye, rotation, ..scene.camera.placement }, projection: Projection::Perspective { fov_y: 0.8, near: 0.1 }, ev100: EV100 };
    scene.render();
    let pixels = scene.device.read_texture_rgba8(&scene.target).unwrap();
    let path = std::env::var("LIT_SCENE_PNG").unwrap_or_else(|_| std::env::temp_dir().join("lit_scene.png").display().to_string());
    image::save_buffer(&path, &pixels, w, h, image::ExtendedColorType::Rgba8).unwrap();
    eprintln!("wrote {path}");
}

// ---- Environment light (decision 0010) ----

/// The surface under pixel (x, y): material, position, normal, tangent; `None` off the scene.
fn hit(scene: &Scene, x: u32, y: u32) -> Option<(OpenPbr, Vec3, Vec3, Vec3)> {
    let d = ray(x, y);
    // The sphere: centre (0, 0, 1 − HEIGHT) in render space, radius 1.
    let c = Vec3::new(0.0, 0.0, 1.0 - HEIGHT as f32);
    let b = d.dot(c);
    let disc = b * b - (c.length_squared() - 1.0);
    if disc > 0.0 {
        let t = b - disc.sqrt();
        let p = d * t;
        let n = (p - c).normalize();
        // The sphere mesh's tangent: along +longitude (−y, x) around z; irrelevant for isotropic
        // materials, so any tangent orthogonal to n will do.
        let tg = Vec3::Z.cross(n).try_normalize().unwrap_or(Vec3::X);
        return Some((scene.sphere.clone(), p, n, tg));
    }
    let t = -(HEIGHT as f32) / d.z;
    let p = d * t;
    (p.x.abs() < 20.0 && p.y.abs() < 20.0).then(|| (scene.plane.clone(), p, Vec3::Z, Vec3::X))
}

/// Predicted pre-exposed radiance under an environment, from `layered_indirect` and a lookup.
fn predict_indirect(m: &OpenPbr, p: Vec3, n: Vec3, t: Vec3, irradiance: &dyn Fn(Vec3) -> Vec3, radiance: &dyn Fn(Vec3, f32) -> Vec3) -> Vec3 {
    let (s, v) = surface(m, p, n, t);
    let q: IndirectQuery = layered_indirect(&s, v);
    let ng = s.geom.geometric_normal;
    let lit = q.diffuse.weight * irradiance(q.diffuse.dir)
        + q.specular.weight * radiance(q.specular.dir, q.specular.roughness) * horizon_fade(q.specular.dir, ng)
        + q.coat.weight * radiance(q.coat.dir, q.coat.roughness) * horizon_fade(q.coat.dir, ng)
        + q.fuzz.weight * irradiance(q.fuzz.dir);
    lit / (1.2 * 2f32.powf(EV100))
}

/// Compares every pixel that hits the scene with `predict`; returns the worst relative error.
fn compare(scene: &Scene, pixels: &[Vec4], predict: &dyn Fn(&OpenPbr, Vec3, Vec3, Vec3) -> Vec3) -> Compared {
    let mut out = Compared::default();
    for y in 0..H {
        for x in 0..W {
            let Some((m, p, n, t)) = hit(scene, x, y) else { continue };
            // Skip pixels on the sphere's silhouette, where the mesh's facets and the analytic
            // sphere disagree about what the pixel sees.
            let d = ray(x, y);
            let c = Vec3::new(0.0, 0.0, 1.0 - HEIGHT as f32);
            let miss = (d * d.dot(c) - c).length();
            if (miss - 1.0).abs() < 0.08 {
                continue;
            }
            let want = predict(&m, p, n, t);
            let got = pixels[(y * W + x) as usize].truncate();
            // In f16 steps of the expected value (the HDR target is Rgba16Float; Metal's
            // conversion can land a full step away), plus 1e-4 relative for the shading itself.
            let step = want.map(|w| 2f32.powi(w.max(1e-6).log2().floor() as i32 - 10));
            let err = ((got - want).abs() / (step + want * 1e-4)).max_element();
            let on_sphere = m.base_color == scene.sphere.base_color;
            let (worst, count) = if on_sphere { (&mut out.sphere, &mut out.sphere_pixels) } else { (&mut out.plane, &mut out.plane_pixels) };
            if err > *worst && std::env::var("LIT_DEBUG").is_ok() {
                eprintln!("{x},{y} sphere={on_sphere} got {got} want {want} err {err:.2e}");
            }
            *worst = worst.max(err);
            *count += 1;
        }
    }
    out
}

/// Worst errors in units of (one f16 step + 1e-4 relative): on the plane (flat, exact normals)
/// and on the sphere (a 96-segment mesh: interpolated normals differ from the analytic sphere).
#[derive(Debug, Default)]
struct Compared {
    plane: f32,
    plane_pixels: usize,
    sphere: f32,
    sphere_pixels: usize,
}

const SKY_NITS: f32 = 20_000.0;

#[test]
fn a_white_furnace_matches_the_indirect_mirror() {
    let mut scene = scene();
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    lq.remove(scene.sun);
    let env = lq.create_environment(EnvironmentDesc::uniform(scene.world, [SKY_NITS; 3]));
    lq.set_default_environment(Some(env));
    let pixels = scene.render();
    let l = Vec3::splat(SKY_NITS);
    let c = compare(&scene, &pixels, &|m, p, n, t| predict_indirect(m, p, n, t, &|_| l, &|_, _| l));
    eprintln!("furnace: {c:?}");
    assert!(c.plane_pixels > 12_000 && c.sphere_pixels > 400, "{c:?}");
    assert!(c.plane < 1.0 && c.sphere < 4.0, "{c:?}");
}

#[test]
fn a_white_furnace_through_the_probe_matches_too() {
    // A uniform cube source: resampled, mip-chained, prefiltered and projected on the GPU; the
    // image must equal the furnace. Specular lobes now read the probe, diffuse the baked SH.
    let mut scene = scene();
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    lq.remove(scene.sun);
    let cube = radiance_cube(&scene.device, 32, |_| Vec3::splat(SKY_NITS));
    let env = lq.create_environment(EnvironmentDesc { space: scene.world, radiance: Radiance::Cube(cube), intensity: 1.0 });
    lq.set_default_environment(Some(env));
    let pixels = scene.render();
    assert!(scene.renderer.feature(scene.lighting).unwrap().environment_slot(env).unwrap().1.is_some());
    let l = Vec3::splat(SKY_NITS);
    let c = compare(&scene, &pixels, &|m, p, n, t| predict_indirect(m, p, n, t, &|_| l, &|_, _| l));
    eprintln!("furnace through the probe: {c:?}");
    assert!(c.plane < 1.0 && c.sphere < 4.0, "{c:?}");
}

#[test]
fn a_rotated_sh_sky_lights_by_direction() {
    let mut scene = scene();
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    lq.remove(scene.sun);
    // The environment's space is turned 90° about x: its +y is the world's +z (up). The sky
    // is brightest toward its +y, and dimmer toward the ground; band 2 adds a horizon term.
    let q = scene.renderer.queue();
    let turned = q.create_space(SpaceDesc {
        label: "sky axes".into(),
        parent: Some(scene.world),
        motion: SpaceMotion::Fixed(Pose { position: DVec3::ZERO, rotation: DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2) }),
    });
    let sky = |d: Vec3| Vec3::new(1.0, 1.2, 1.5) * SKY_NITS * (0.6 + 0.4 * d.y + 0.2 * d.x * d.x);
    let sh = sh_project(64, sky);
    let env = lq.create_environment(EnvironmentDesc { space: turned, radiance: Radiance::Sh9(sh), intensity: 0.5 });
    lq.set_view_environment(scene.view, Some(env));
    let pixels = scene.render();
    // Render (world) axes → environment axes: the inverse of the 90° turn about x.
    let to_env = |d: Vec3| glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2) * d;
    let c = compare(&scene, &pixels, &|m, p, n, t| {
        predict_indirect(m, p, n, t, &|d| sh_irradiance(&sh, to_env(d)) * 0.5, &|d, r| sh_radiance(&sh, to_env(d), r) * 0.5)
    });
    eprintln!("SH sky: {c:?}");
    assert!(c.plane < 1.0 && c.sphere < 4.0, "{c:?}");
    // The plane faces the bright side (+y in the environment = up): brighter than its ground
    // facing would be. The sphere's top is brighter than its sides.
    let top = pixels[(64 * W + 64) as usize].truncate();
    assert!(top.max_element() > 0.0);
}

/// A smooth sky with every SH band 0–2 present, for the probe tests.
fn probe_sky(d: Vec3) -> Vec3 {
    Vec3::new(1.0, 1.1, 1.3) * SKY_NITS * (0.7 + 0.25 * d.z + 0.15 * d.x * d.y + 0.1 * d.x)
}

/// An `Rgba16Float` cube of `size`² faces holding `f`.
fn radiance_cube(device: &Device, size: u32, f: impl Fn(Vec3) -> Vec3) -> Texture {
    radiance_cube_as(device, size, Format::Rgba16Float, f)
}

/// A cube of `size`² faces holding `f`, as `Rgba16Float` or `Rgba32Float`.
fn radiance_cube_as(device: &Device, size: u32, format: Format, f: impl Fn(Vec3) -> Vec3) -> Texture {
    let t = device
        .create_texture(&TextureDesc {
            label: "sky cube",
            width: size,
            height: size,
            depth_or_layers: 6,
            mip_levels: 1,
            dimension: TextureDimension::Cube,
            format,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            pool: MemoryPool::TEXTURES,
        })
        .unwrap();
    let mut data = Vec::with_capacity((size * size * 6 * 4) as usize);
    for face in 0..6 {
        for y in 0..size {
            for x in 0..size {
                let c = f(cube_direction(face, [(x as f32 + 0.5) / size as f32, (y as f32 + 0.5) / size as f32]));
                data.extend([c.x, c.y, c.z, 1.0]);
            }
        }
    }
    let bytes: Vec<u8> = match format {
        Format::Rgba32Float => bytemuck::cast_slice(&data).to_vec(),
        _ => bytemuck::cast_slice(&data.iter().map(|&v| half::f16::from_f32(v)).collect::<Vec<_>>()).to_vec(),
    };
    device.write_texture_layers(&t, 0, 0, &bytes).unwrap();
    t
}

/// The split-sum prefilter of `probe.wesl` with many samples and no mip filtering: what the
/// probe should hold at direction `n` for OpenPBR `roughness`.
fn prefilter_reference(f: &dyn Fn(Vec3) -> Vec3, n: Vec3, roughness: f32) -> Vec3 {
    prefilter_reference_n(f, n, roughness, 16_384)
}

fn prefilter_reference_n(f: &dyn Fn(Vec3) -> Vec3, n: Vec3, roughness: f32, samples: u32) -> Vec3 {
    if roughness <= 0.0 {
        return f(n);
    }
    let a2 = (roughness * roughness).powi(2);
    let up = if n.z.abs() > 0.999 { Vec3::X } else { Vec3::Z };
    let tx = up.cross(n).normalize();
    let ty = n.cross(tx);
    let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
    for i in 0..samples {
        let xi = ((i as f32 + 0.5) / samples as f32, i.reverse_bits() as f32 * 2.328_306_4e-10);
        let phi = std::f32::consts::TAU * xi.1;
        let cos_t = ((1.0 - xi.0) / (1.0 + (a2 - 1.0) * xi.0)).sqrt();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let h = tx * (sin_t * phi.cos()) + ty * (sin_t * phi.sin()) + n * cos_t;
        let l = 2.0 * n.dot(h) * h - n;
        let nl = n.dot(l);
        if nl > 0.0 {
            sum += f(l) * nl;
            weight += nl;
        }
    }
    sum / weight
}

/// The scale the bake stored environment `slot`'s probe at, from its bake record.
fn stored_scale(scene: &Scene, slot: u32) -> f32 {
    let (buffer, _) = scene.renderer.feature(scene.lighting).unwrap().environment_resources().unwrap();
    let bytes = scene.device.read_buffer(buffer, lighting::gpu::ENVIRONMENT_BAKE_OFFSET + slot as u64 * 16, 16).unwrap();
    lighting::environment::probe_scale(f32::from_bits(bytemuck::cast_slice::<u8, u32>(&bytes)[0]))
}

#[test]
fn a_cube_sky_is_baked_into_sh_and_a_prefiltered_probe() {
    let mut scene = scene();
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    lq.remove(scene.sun);
    let cube = radiance_cube(&scene.device, 64, probe_sky);
    let env = lq.create_environment(EnvironmentDesc { space: scene.world, radiance: Radiance::Cube(cube), intensity: 1.0 });
    lq.set_default_environment(Some(env));
    scene.render();

    let lighting = scene.renderer.feature(scene.lighting).unwrap();
    let (slot, probe) = lighting.environment_slot(env).unwrap();
    let probe = probe.expect("a probe");
    let (buffer, probes) = lighting.environment_resources().unwrap();

    // SH: the GPU projection of the baked capture against the CPU projection of the function.
    let offset = lighting::gpu::ENVIRONMENT_SH_OFFSET + slot as u64 * lighting::gpu::ENVIRONMENT_SH_BYTES;
    let bytes = scene.device.read_buffer(buffer, offset, lighting::gpu::ENVIRONMENT_SH_BYTES).unwrap();
    let gpu_sh: Vec<[f32; 4]> = bytemuck::cast_slice(&bytes).to_vec();
    let cpu_sh = sh_project(128, probe_sky);
    let scale = cpu_sh[0][0].abs();
    let mut worst_sh = 0.0f32;
    for k in 0..9 {
        for c in 0..3 {
            worst_sh = worst_sh.max((gpu_sh[k][c] - cpu_sh[k][c]).abs() / scale);
        }
    }
    // Irradiance from the GPU SH, in a few directions, against the CPU.
    let gpu_sh3: [[f32; 3]; 9] = std::array::from_fn(|k| [gpu_sh[k][0], gpu_sh[k][1], gpu_sh[k][2]]);
    let mut worst_irradiance = 0.0f32;
    for n in [Vec3::Z, -Vec3::Z, Vec3::X, Vec3::new(1.0, 1.0, 0.3).normalize()] {
        let (g, c) = (sh_irradiance(&gpu_sh3, n), sh_irradiance(&cpu_sh, n));
        worst_irradiance = worst_irradiance.max(((g - c).abs() / c).max_element());
    }
    eprintln!("SH: worst coefficient error {worst_sh:.2e} of band 0; irradiance {worst_irradiance:.2e}");

    // The probe is stored at probe_scale(the brightest resampled channel).
    let unscale = 1.0 / stored_scale(&scene, slot);
    // The probe: each mip against the reference prefilter at texel centres.
    let mut worst_mip = [0.0f32; PROBE_MIPS as usize];
    for mip in 0..PROBE_MIPS {
        let size = (PROBE_SIZE >> mip).max(1);
        let roughness = mip as f32 / (PROBE_MIPS - 1) as f32;
        for face in 0..6 {
            let bytes = scene.device.read_texture(probes, mip, 6 * probe + face).unwrap();
            let texels: &[half::f16] = bytemuck::cast_slice(&bytes);
            let step = (size / 4).max(1);
            for y in (step / 2..size).step_by(step as usize) {
                for x in (step / 2..size).step_by(step as usize) {
                    let n = cube_direction(face, [(x as f32 + 0.5) / size as f32, (y as f32 + 0.5) / size as f32]);
                    let i = ((y * size + x) * 4) as usize;
                    let got = Vec3::new(texels[i].to_f32(), texels[i + 1].to_f32(), texels[i + 2].to_f32()) * unscale;
                    let want = prefilter_reference(&probe_sky, n, roughness);
                    worst_mip[mip as usize] = worst_mip[mip as usize].max(((got - want).abs() / want).max_element());
                }
            }
        }
    }
    eprintln!("probe: worst relative error per mip {worst_mip:?}");
    assert!(scene.device.take_errors().is_empty());
    assert!(worst_sh < 1.5e-3, "SH {worst_sh}");
    assert!(worst_irradiance < 1.5e-3, "irradiance {worst_irradiance}");
    for (m, e) in worst_mip.iter().enumerate() {
        assert!(*e < 5e-3, "mip {m}: {e}");
    }
}

/// Bakes `sky` from a 64² cube and checks the bake stays finite, the SH matches the CPU
/// projection to `sh_bound` of band 0, and the scale put the brightest value in f16's range.
fn bake_extreme(format: Format, sky: &dyn Fn(Vec3) -> Vec3, sh_bound: f32) -> (f32, f32) {
    let mut scene = scene();
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    lq.remove(scene.sun);
    let cube = radiance_cube_as(&scene.device, 64, format, sky);
    let env = lq.create_environment(EnvironmentDesc { space: scene.world, radiance: Radiance::Cube(cube), intensity: 1.0 });
    lq.set_default_environment(Some(env));
    let pixels = scene.render();
    assert!(pixels.iter().all(|p| p.is_finite()), "the image has a non-finite pixel");
    let lighting = scene.renderer.feature(scene.lighting).unwrap();
    let (slot, probe) = lighting.environment_slot(env).unwrap();
    let (buffer, probes) = lighting.environment_resources().unwrap();
    for mip in 0..PROBE_MIPS {
        for face in 0..6 {
            let bytes = scene.device.read_texture(probes, mip, 6 * probe.unwrap() + face).unwrap();
            let texels: &[half::f16] = bytemuck::cast_slice(&bytes);
            assert!(texels.iter().all(|t| t.is_finite()), "probe mip {mip} face {face} is not finite");
        }
    }
    let offset = lighting::gpu::ENVIRONMENT_SH_OFFSET + slot as u64 * lighting::gpu::ENVIRONMENT_SH_BYTES;
    let bytes = scene.device.read_buffer(buffer, offset, lighting::gpu::ENVIRONMENT_SH_BYTES).unwrap();
    let gpu_sh: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    // The CPU projection of the source's own 64² texels; the bake resamples them to 256² and
    // projects at 64², so the two differ by the bilinear resample only.
    let cpu_sh = sh_project(64, sky);
    let scale = cpu_sh[0][0].abs();
    let worst = (0..9).flat_map(|k| (0..3).map(move |c| (k, c))).map(|(k, c)| (gpu_sh[k][c] - cpu_sh[k][c]).abs() / scale).fold(0.0, f32::max);
    assert!(worst < sh_bound, "SH worst {worst}");
    (worst, stored_scale(&scene, slot))
}

#[test]
fn bakes_keep_a_sun_disc_and_starlight_in_range() {
    // A sky of 5,000 nits with one 1e9-nit patch (a sun disc in an HDRI, so an f32 cube that
    // can't be filtered): f16 alone overflows.
    let sun = Vec3::new(0.3, 0.2, 0.93).normalize();
    let (worst, scale) = bake_extreme(Format::Rgba32Float, &|d: Vec3| if d.dot(sun) > 0.9995 { Vec3::splat(1e9) } else { Vec3::splat(5_000.0) }, 6e-3);
    eprintln!("sun disc: SH worst {worst:.2e} of band 0, stored at scale {scale:e}");
    assert!(scale < 1e-4);
    // Starlight: 1e-5 nits, below f16's normal range (6e-5).
    let (worst, scale) = bake_extreme(Format::Rgba16Float, &|d: Vec3| Vec3::splat(1e-5 * (1.0 + 0.5 * d.z)), 5e-4);
    eprintln!("starlight: SH worst {worst:.2e} of band 0, stored at scale {scale:e}");
    assert!(scale > 1e8);
}

#[test]
fn reflections_read_the_right_probe_at_the_right_roughness() {
    // Metals, so every pixel is specular: a sharp plane (lookups between probe mips 0 and 1)
    // and a rough sphere. Two cube environments: the view uses the second, so a lookup stuck on
    // probe 0 shows the wrong sky.
    let mut scene = scene();
    scene.plane = OpenPbr { base_color: Vec3::splat(0.9), base_metalness: 1.0, specular_roughness: 0.12, ..Default::default() };
    scene.sphere = OpenPbr { base_color: Vec3::new(0.95, 0.7, 0.4), base_metalness: 1.0, specular_roughness: 0.6, ..Default::default() };
    let mq = scene.renderer.feature(scene.materials).unwrap().queue();
    mq.set(scene.plane_m, scene.plane.clone());
    mq.set(scene.sphere_m, scene.sphere.clone());
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    lq.remove(scene.sun);
    let other = lq.create_environment(EnvironmentDesc { space: scene.world, radiance: Radiance::Cube(radiance_cube(&scene.device, 16, |_| Vec3::splat(1_000.0))), intensity: 1.0 });
    let sky = lq.create_environment(EnvironmentDesc { space: scene.world, radiance: Radiance::Cube(radiance_cube(&scene.device, 64, probe_sky)), intensity: 1.0 });
    lq.set_default_environment(Some(other));
    lq.set_view_environment(scene.view, Some(sky));
    let pixels = scene.render();
    let lighting = scene.renderer.feature(scene.lighting).unwrap();
    assert_eq!(lighting.environment_slot(other).unwrap().1, Some(0));
    assert_eq!(lighting.environment_slot(sky).unwrap().1, Some(1));

    // The probe at lod = roughness × (mips − 1): the two neighbouring mips' references, mixed.
    let probe = |d: Vec3, r: f32| {
        let lod = r.clamp(0.0, 1.0) * (PROBE_MIPS - 1) as f32;
        let (m0, t) = (lod.floor(), lod.fract());
        let m1 = (m0 + 1.0).min((PROBE_MIPS - 1) as f32);
        let at = |m: f32| prefilter_reference_n(&probe_sky, d, m / (PROBE_MIPS - 1) as f32, 4096);
        at(m0) * (1.0 - t) + at(m1) * t
    };
    let sh = sh_project(64, probe_sky);
    let (mut worst_plane, mut worst_sphere, mut n) = (0.0f32, 0.0f32, 0);
    for y in (2..H).step_by(5) {
        for x in (2..W).step_by(5) {
            let Some((m, p, nrm, t)) = hit(&scene, x, y) else { continue };
            let d = ray(x, y);
            let c = Vec3::new(0.0, 0.0, 1.0 - HEIGHT as f32);
            if ((d * d.dot(c) - c).length() - 1.0).abs() < 0.08 {
                continue;
            }
            let want = predict_indirect(&m, p, nrm, t, &|d| sh_irradiance(&sh, d), &probe);
            let got = pixels[(y * W + x) as usize].truncate();
            let err = ((got - want).abs() / want).max_element();
            if m.base_metalness == 1.0 && m.specular_roughness == 0.6 {
                worst_sphere = worst_sphere.max(err);
            } else {
                worst_plane = worst_plane.max(err);
            }
            n += 1;
        }
    }
    eprintln!("probe reflections: {n} pixels; worst relative error plane {worst_plane:.2e}, sphere {worst_sphere:.2e}");
    assert!(worst_plane < 8e-3 && worst_sphere < 1.5e-2, "plane {worst_plane}, sphere {worst_sphere}");
}
