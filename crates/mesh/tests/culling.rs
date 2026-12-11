//! Culling never changes pixels (decision 0012). In deterministic mode a scene is rendered
//! with frustum culling on and off, through the multi-draw path and the per-mesh fallback; all
//! four images must be bit-identical, while the statistics show culling removed most draws.
//!
//! The scene is built to catch the classic mistakes:
//! - instances behind the camera and off to the sides;
//! - a tall caster outside the camera frustum whose shadow falls inside it (culling shadow
//!   casters with the camera's frustum drops that shadow);
//! - half the instances in a second space 10,000 km from the world origin and rotated, so
//!   placement goes through the frame table;
//! - non-uniform scale and rotation (the bounding sphere's transform).

use glam::{DQuat, DVec3, Vec3, Vec4};
use lighting::{CascadeConfig, DirectionalLight, Illuminance, Lighting, Source};
use material::{Materials, OpenPbr};
use mesh::{DrawStatistics, InstanceId, MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::precision::Pose;
use render_core::*;

mod common;
use common::Capture;

const W: u32 = 160;
const H: u32 = 120;
const FAR_AWAY: f64 = 1.0e7;

struct Scene {
    device: Device,
    renderer: Renderer,
    target: Texture,
    capture: FeatureId<Capture>,
    meshes: FeatureId<Meshes>,
    view: ViewId,
    camera: Camera,
    column: InstanceId,
    column_instance: MeshInstance,
    instances: u32,
}

fn rotation(i: u32) -> DQuat {
    let a = i as f64 * 0.7;
    DQuat::from_euler(glam::EulerRot::ZXY, a, a * 0.31, a * 0.17)
}

fn scene() -> Scene {
    let device = Device::new(&DeviceDesc { label: "culling".into(), ..Default::default() }).expect("a GPU");
    let mut renderer = Renderer::new(&device, RendererDesc { mode: Mode::Deterministic, ..Default::default() }).unwrap();
    let out = device.create_buffer(&BufferDesc { label: "capture", size: (W * H * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let materials = renderer.add_feature(Materials::new()).unwrap();
    let lighting = renderer.add_feature(Lighting::new()).unwrap();
    let meshes = renderer.add_feature(Meshes::new()).unwrap();
    let capture = renderer.add_feature(Capture::new(out, (W, H))).unwrap();
    renderer.add_feature(post::Tonemap::new(&[Format::Rgba8Unorm], post::Display::default())).unwrap();
    renderer.feature_mut(meshes).unwrap().set_statistics(true);

    let q = renderer.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let ship_pose = Pose::new(DVec3::new(FAR_AWAY, 3.0, 0.0), DQuat::from_rotation_z(0.6) * DQuat::from_rotation_x(0.2));
    let ship = q.create_space(SpaceDesc { label: "ship".into(), parent: Some(world), motion: SpaceMotion::Fixed(ship_pose) });
    let view = q.create_view();

    let mq = renderer.feature(materials).unwrap().queue();
    let ground_m = mq.create(OpenPbr { base_color: Vec3::splat(0.5), specular_roughness: 0.6, ..Default::default() });
    let box_m = mq.create(OpenPbr { base_color: Vec3::new(0.8, 0.4, 0.2), specular_roughness: 0.4, ..Default::default() });
    let lq = renderer.feature(lighting).unwrap().queue();
    let shadows = CascadeConfig { count: 3, near: 0.1, first_far: 15.0, max_distance: 150.0, map_size: 2048, caster_reach: 120.0, ..Default::default() };
    // A low sun from −x: shadows stretch toward +x.
    lq.create(DirectionalLight {
        source: Source::Direction { space: world, toward: DVec3::new(-0.9, 0.15, 0.4).normalize() },
        illuminance: Illuminance::Lux(100_000.0),
        color: [1.0, 1.0, 1.0],
        shadows: Some(shadows),
    });

    let gq = renderer.feature(meshes).unwrap().queue();
    let ground = gq.create_mesh(MeshData::plane(40.0, 4));
    let cube = gq.create_mesh(MeshData::cuboid(Vec3::splat(0.5)));
    let ball = gq.create_mesh(MeshData::sphere(0.6, 24));
    let centre = DVec3::new(FAR_AWAY, 0.0, 0.0);
    let in_world = |p: DVec3, r: DQuat| Placement { space: world, position: p, rotation: r };
    let mut instances = 0;
    // The ground: a 40 m plane stretched to 400 m × 400 m.
    gq.create_instance(MeshInstance { mesh: ground, material: ground_m, placement: in_world(centre, DQuat::IDENTITY), scale: Vec3::new(10.0, 10.0, 1.0), cast_shadows: false });
    instances += 1;
    // A 21 × 21 grid around the camera, 9 m apart: most of it behind or beside the view.
    for j in -10..=10 {
        for i in -10..=10 {
            let k = ((j + 10) * 21 + i + 10) as u32;
            let at = centre + DVec3::new(i as f64 * 9.0, j as f64 * 9.0, 0.0);
            let mesh = if k.is_multiple_of(3) { ball } else { cube };
            let scale = Vec3::new(1.0 + (k % 4) as f32 * 0.5, 1.0, 1.0 + (k % 5) as f32 * 0.6);
            let world_pos = at + DVec3::new(0.0, 0.0, scale.z as f64 * 0.5);
            let placement = if k.is_multiple_of(2) {
                in_world(world_pos, rotation(k))
            } else {
                // The same spot through the far, rotated ship space.
                Placement { space: ship, position: ship_pose.to_local(world_pos), rotation: ship_pose.rotation.inverse() * rotation(k) }
            };
            gq.create_instance(MeshInstance { mesh, material: box_m, placement, scale, cast_shadows: !k.is_multiple_of(7) });
            instances += 1;
        }
    }
    // A 40 m column 75 m to the camera's left: its bounding sphere (35 m) is clear of the view,
    // and its 90 m shadow reaches across it.
    let column_instance = MeshInstance {
        mesh: cube,
        material: box_m,
        placement: in_world(centre + DVec3::new(-75.0, 28.0, 20.0), DQuat::IDENTITY),
        scale: Vec3::new(2.0, 2.0, 40.0),
        cast_shadows: true,
    };
    let column = gq.create_instance(column_instance);
    instances += 1;

    let target = device.create_texture(&TextureDesc::d2("target", W, H, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap();
    // 2 m up, looking along +y and a little down: the camera's −z turned to +y, pitched 12°.
    let camera = Camera {
        placement: in_world(centre + DVec3::new(0.0, -4.0, 2.0), DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2 - 0.21)),
        projection: Projection::Perspective { fov_y: 0.9, near: 0.1 },
        ev100: 15.0,
    };
    Scene { device, renderer, target, capture, meshes, view, camera, column, column_instance, instances }
}

impl Scene {
    /// Renders two frames (statistics need one frame to size their buffer) and returns the
    /// colour and what was drawn.
    fn render(&mut self, frustum: bool, first_instance: bool) -> (Vec<Vec4>, DrawStatistics) {
        let meshes = self.renderer.feature_mut(self.meshes).unwrap();
        meshes.set_frustum_culling(frustum);
        meshes.set_first_instance(Some(first_instance));
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        for _ in 0..2 {
            self.renderer.render(&FrameDesc { time: SimTime(0.0), seed: Seed(1), views: &views }).unwrap();
        }
        let errors = self.renderer.feature_mut(self.meshes).unwrap().take_errors();
        assert!(errors.is_empty(), "meshes: {errors:?}");
        assert!(self.device.take_errors().is_empty());
        let stats = self.renderer.feature(self.meshes).unwrap().read_statistics(&self.device).unwrap().expect("statistics");
        let out = &self.renderer.feature(self.capture).unwrap().out;
        let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
        (bytemuck::cast_slice::<u8, [f32; 4]>(&bytes).iter().map(|&a| Vec4::from_array(a)).collect(), stats)
    }
}

fn differing(a: &[Vec4], b: &[Vec4]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_array().map(f32::to_bits) != y.to_array().map(f32::to_bits)).count()
}

#[test]
fn culling_changes_no_pixels() {
    let mut s = scene();
    let (culled, stats) = s.render(true, true);
    let (all, stats_all) = s.render(false, true);
    let (culled_fallback, stats_fallback) = s.render(true, false);
    let (all_fallback, _) = s.render(false, false);
    eprintln!("culled: {stats:?}\nunculled camera view: {:?}", stats_all.views);

    // Culling did cull: most of the grid is behind or beside the camera.
    assert_eq!(stats.instances, s.instances);
    assert_eq!(stats_all.views, vec![s.instances], "without frustum culling every instance is drawn");
    assert!(stats.views[0] > 20 && stats.views[0] < s.instances / 2, "camera view drew {} of {}", stats.views[0], s.instances);
    assert!(!stats.shadow_views.is_empty());
    let casters = stats_all.shadow_views[0];
    assert!(stats.shadow_views.iter().all(|&n| n < casters), "every cascade culls some casters: {:?} of {casters}", stats.shadow_views);
    assert_eq!(stats, stats_fallback, "both draw paths cull the same");

    // And changed nothing.
    let lit = culled.iter().filter(|p| p.x > 0.0).count();
    assert!(lit > (W * H / 2) as usize, "the view should show the scene: {lit} lit pixels");
    assert_eq!(differing(&culled, &all), 0, "culling changed pixels");
    assert_eq!(differing(&culled, &culled_fallback), 0, "the fallback draw path changed pixels");
    assert_eq!(differing(&culled, &all_fallback), 0);
}

#[test]
fn a_caster_outside_the_view_still_shadows_it() {
    let mut s = scene();
    let (with, stats_with) = s.render(true, true);
    let gq = s.renderer.feature(s.meshes).unwrap().queue();
    gq.remove_instance(s.column);
    let (without, stats_without) = s.render(true, true);
    // The column is not in the camera view...
    assert_eq!(stats_with.views[0], stats_without.views[0], "the column must be outside the camera's frustum");
    // ...but is drawn into the shadow map, and its shadow is in the image.
    let shadow_draws = |s: &DrawStatistics| s.shadow_views.iter().sum::<u32>();
    assert!(shadow_draws(&stats_with) > shadow_draws(&stats_without), "the column should be drawn into some cascade");
    let changed = differing(&with, &without);
    let darker = with.iter().zip(&without).filter(|(a, b)| a.x < b.x * 0.5).count();
    eprintln!("column: {changed} pixels changed, {darker} at least twice as dark");
    assert!(darker > 50, "the column's shadow should fall in view: {darker} pixels darkened");
    // Put it back: the scene is the same as before.
    s.renderer.feature(s.meshes).unwrap().queue().create_instance(s.column_instance);
    let (again, _) = s.render(true, true);
    assert_eq!(differing(&with, &again), 0);
}

/// CPU cost of recording the draws with 200 meshes (decision 0012 §7): one multi-draw per view
/// against one indirect draw per mesh per view. Reported, not bounded: it depends on the machine.
#[test]
fn recording_two_hundred_meshes() {
    let mut s = scene();
    let gq = s.renderer.feature(s.meshes).unwrap().queue();
    // 200 more meshes, five instances each, spread around the camera.
    let template = s.column_instance;
    for k in 0..200u32 {
        let mesh = gq.create_mesh(MeshData::cuboid(Vec3::new(0.3 + (k % 7) as f32 * 0.05, 0.4, 0.5)));
        for i in 0..5u32 {
            let a = (k * 5 + i) as f64 * 0.37;
            let at = DVec3::new(FAR_AWAY + a.cos() * (10.0 + a), a.sin() * (10.0 + a), 0.5);
            gq.create_instance(MeshInstance { mesh, placement: Placement { position: at, ..template.placement }, scale: Vec3::ONE, ..template });
        }
    }
    let mut measure = |first_instance: bool| {
        let meshes = s.renderer.feature_mut(s.meshes).unwrap();
        meshes.set_first_instance(Some(first_instance));
        let views = [ViewDesc { view: s.view, camera: s.camera, target: Target::Texture(&s.target), viewport: None, layers: !0 }];
        let mut record = Vec::new();
        for frame in 0..20 {
            let report = s.renderer.render(&FrameDesc { time: SimTime(0.0), seed: Seed(1), views: &views }).unwrap();
            if frame >= 5 {
                record.push(report.cpu.record);
            }
        }
        record.sort_by(f64::total_cmp);
        let stats = s.renderer.feature(s.meshes).unwrap().read_statistics(&s.device).unwrap().unwrap();
        (record[record.len() / 2], stats)
    };
    let (multi, stats) = measure(true);
    let (fallback, _) = measure(false);
    eprintln!(
        "{} instances, 203 meshes, {} cull views: median CPU record {multi:.3} ms with multi-draw, {fallback:.3} ms with a draw per mesh (whole frame, every feature)",
        stats.instances,
        1 + stats.shadow_views.len()
    );
    assert!(s.device.take_errors().is_empty());
}
