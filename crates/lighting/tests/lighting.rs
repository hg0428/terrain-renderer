//! The lighting feature through the renderer: lights resolve per view in physical units.

use glam::{DQuat, DVec3};
use lighting::*;
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::{Device, DeviceDesc, Format, MemoryPool, TextureDesc, TextureUsage};
use render_core::precision::Pose;
use render_core::*;

fn setup() -> (Device, render_core::gpu::Texture) {
    let device = Device::new(&DeviceDesc { label: "lighting test".into(), ..Default::default() }).expect("a GPU with bindless support");
    let out = device.create_texture(&TextureDesc::d2("out", 8, 8, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    (device, out)
}

#[test]
fn the_sun_resolves_from_where_the_camera_is() {
    let (device, out) = setup();
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let lights = r.add_feature(Lighting::new()).unwrap();
    let lq = r.feature(lights).unwrap().queue();
    let q = r.queue();
    let sun = q.create_space(SpaceDesc { label: "sun".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    // A planet 1 AU out along +x, turning about +z.
    let planet = q.create_space(SpaceDesc {
        label: "planet".into(),
        parent: Some(sun),
        motion: SpaceMotion::Spin { position: DVec3::new(AU, 0.0, 0.0), pole: DQuat::IDENTITY, rate: 7.292e-5, phase: 0.0 },
    });
    let sunlight = lq.create(DirectionalLight::sun(sun));
    // A lamp fixed in the planet's frame, pointing along the planet's +y.
    let lamp = lq.create(DirectionalLight { source: Source::Direction { space: planet, toward: DVec3::Y }, illuminance: Illuminance::Lux(500.0), color: [1.0, 0.9, 0.8], shadows: None });
    let view = q.create_view();
    let camera = |space| Camera { placement: Placement { space, position: DVec3::new(-6.371e6, 0.0, 0.0), rotation: DQuat::IDENTITY }, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: 15.0 };
    let render = |r: &mut Renderer, t: f64| {
        let views = [ViewDesc { view, camera: camera(planet), target: Target::Texture(&out), viewport: None, layers: !0 }];
        r.render(&FrameDesc { time: SimTime(t), seed: Seed(1), views: &views }).unwrap();
    };

    // t = 0: the planet's axes are the world's. The camera is on the side facing the sun.
    render(&mut r, 0.0);
    let l = r.feature(lights).unwrap().view_lights();
    assert_eq!(l.len(), 2);
    let s = l.iter().find(|x| x.light == sunlight).unwrap();
    let to_sun = DVec3::new(-AU + 6.371e6, 0.0, 0.0).normalize();
    assert!((s.toward.as_dvec3() - to_sun).length() < 1e-6, "{:?}", s.toward);
    let expected = SUN_INTENSITY_CD / (AU - 6.371e6).powi(2);
    assert!((s.illuminance as f64 / expected - 1.0).abs() < 1e-6 && (s.illuminance - 127_510.0).abs() < 50.0, "{}", s.illuminance);
    assert!((s.angular_radius - 4.65e-3).abs() < 1e-5, "{}", s.angular_radius);
    assert!(s.vsm.is_some(), "the shadowed sun has a virtual shadow clipmap in this view");
    let lamp_now = l.iter().find(|x| x.light == lamp).unwrap();
    assert!((lamp_now.toward - glam::Vec3::Y).length() < 1e-6);

    // A quarter turn later the lamp has turned with the planet; the sun hasn't moved.
    let quarter = std::f64::consts::FRAC_PI_2 / 7.292e-5;
    render(&mut r, quarter);
    let l = r.feature(lights).unwrap().view_lights();
    let lamp_now = l.iter().find(|x| x.light == lamp).unwrap();
    assert!((lamp_now.toward - glam::Vec3::NEG_X).length() < 1e-5, "{:?}", lamp_now.toward);

    // Changes and removals apply next frame; bad ones are reported, not fatal.
    lq.remove(lamp);
    lq.set(lamp, DirectionalLight::sun(sun)); // removed in the same batch: rejected
    render(&mut r, quarter + 1.0);
    assert_eq!(r.feature(lights).unwrap().view_lights().len(), 1);
    let errors = r.feature_mut(lights).unwrap().take_errors();
    assert_eq!(errors.len(), 1, "{errors:?}");

    // A lux-only light pointing nowhere is skipped for the view, with a reason.
    lq.create(DirectionalLight { source: Source::Direction { space: planet, toward: DVec3::ZERO }, illuminance: Illuminance::Lux(1.0), color: [1.0; 3], shadows: None });
    render(&mut r, quarter + 2.0);
    assert_eq!(r.feature(lights).unwrap().view_lights().len(), 1);
    assert!(r.feature_mut(lights).unwrap().take_errors()[0].contains("zero"));
}

/// Guards the removal of the four-clipmap limit: six shadowed lights each get a virtual map in
/// one view, and when the page-table budget holds only five the sixth alone is reported unshadowed.
#[test]
fn shadowed_lights_are_limited_by_the_page_table_budget_not_a_count() {
    let (device, out) = setup();
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let lights = r.add_feature(Lighting::new()).unwrap();
    let lq = r.feature(lights).unwrap().queue();
    let q = r.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let ids: Vec<_> = (0..6)
        .map(|i| {
            let toward = DVec3::new(0.2 + 0.1 * i as f64, 0.3, 1.0);
            lq.create(DirectionalLight { source: Source::Direction { space: world, toward }, illuminance: Illuminance::Lux(1000.0), color: [1.0; 3], shadows: Some(LightShadows::default()) })
        })
        .collect();
    let view = q.create_view();
    let camera = Camera { placement: Placement { space: world, position: DVec3::new(0.0, 0.0, 2.0), rotation: DQuat::IDENTITY }, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: 15.0 };
    let levels = 2;
    let per_map = levels * 16384;
    let mut config = VirtualShadowConfig { levels, page_table_entries: 6 * per_map, ..Default::default() };
    r.feature_mut(lights).unwrap().set_virtual_shadows(config).unwrap();
    let render = |r: &mut Renderer, t: f64| {
        let views = [ViewDesc { view, camera, target: Target::Texture(&out), viewport: None, layers: !0 }];
        r.render(&FrameDesc { time: SimTime(t), seed: Seed(1), views: &views }).unwrap();
    };
    render(&mut r, 0.0);
    let resolved = r.feature(lights).unwrap().view_lights();
    assert_eq!(resolved.len(), 6);
    assert!(resolved.iter().all(|l| l.vsm.is_some()), "every light has a map: {:?}", resolved.iter().map(|l| l.vsm).collect::<Vec<_>>());
    let mut slots: Vec<_> = resolved.iter().filter_map(|l| l.vsm).collect();
    slots.sort_unstable();
    assert_eq!(slots, [0, 1, 2, 3, 4, 5]);
    assert!(r.feature_mut(lights).unwrap().take_errors().is_empty());

    config.page_table_entries = 5 * per_map;
    r.feature_mut(lights).unwrap().set_virtual_shadows(config).unwrap();
    render(&mut r, 1.0);
    let resolved = r.feature(lights).unwrap().view_lights();
    assert_eq!(resolved.iter().filter(|l| l.vsm.is_some()).count(), 5);
    let unshadowed = resolved.iter().find(|l| l.vsm.is_none()).expect("one light doesn't fit").light;
    assert_eq!(unshadowed, ids[5], "the light that finds the table full is the last planned");
    let errors = r.feature_mut(lights).unwrap().take_errors();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("page table is full"), "{errors:?}");
}

fn sphere(space: SpaceId, position: DVec3, intensity: Intensity) -> SphereLight {
    SphereLight { space, position, radius: 0.1, intensity, color: [1.0; 3], range: None, shadows: None }
}

// Guards the page-table budget for local lights: a sphere light takes six faces, a narrow spot
// one, a rectangle five (`face_entries` each at the default levels), all or none of a
// light's faces, and the light that doesn't fit is the one reported.
#[test]
fn local_lights_take_their_faces_from_the_page_table_budget() {
    let (device, out) = setup();
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let lights = r.add_feature(Lighting::new()).unwrap();
    let lq = r.feature(lights).unwrap().queue();
    let q = r.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let shadowed = Some(LightShadows::default());
    let at = DVec3::new(0.0, 0.0, 3.0);
    let bulb = lq.create(SphereLight { shadows: shadowed, ..sphere(world, at, Intensity::Candela(100.0)) });
    let spot = lq.create(SpotLight { light: SphereLight { shadows: shadowed, ..sphere(world, at, Intensity::Candela(100.0)) }, direction: DVec3::NEG_Z, inner: 0.3, outer: 0.7 });
    let panel = lq.create(RectLight { space: world, position: at, rotation: DQuat::IDENTITY, width: 1.0, height: 1.0, luminance: Luminance::CdPerM2(100.0), color: [1.0; 3], range: None, shadows: shadowed });
    let view = q.create_view();
    let camera = Camera { placement: Placement { space: world, position: DVec3::ZERO, rotation: DQuat::IDENTITY }, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: 15.0 };
    let face = lighting::vsm::face_entries(VirtualShadowConfig::default().face_levels);
    let mut config = VirtualShadowConfig { page_table_entries: (6 + 1 + 5) * face, ..Default::default() };
    r.feature_mut(lights).unwrap().set_virtual_shadows(config).unwrap();
    let render = |r: &mut Renderer, t: f64| {
        let views = [ViewDesc { view, camera, target: Target::Texture(&out), viewport: None, layers: !0 }];
        r.render(&FrameDesc { time: SimTime(t), seed: Seed(1), views: &views }).unwrap();
    };
    render(&mut r, 0.0);
    let resolved = r.feature(lights).unwrap().view_lights();
    let first = |id| resolved.iter().find(|l| l.light == id).unwrap().vsm;
    assert_eq!([first(bulb), first(spot), first(panel)], [Some(0), Some(6), Some(7)], "six faces, one, then five");
    assert!(r.feature_mut(lights).unwrap().take_errors().is_empty());

    config.page_table_entries -= 1;
    r.feature_mut(lights).unwrap().set_virtual_shadows(config).unwrap();
    render(&mut r, 1.0);
    let resolved = r.feature(lights).unwrap().view_lights();
    assert_eq!(resolved.iter().find(|l| l.light == panel).unwrap().vsm, None, "five faces don't fit in the entries left");
    assert_eq!(resolved.iter().filter(|l| l.vsm.is_some()).count(), 2);
    let errors = r.feature_mut(lights).unwrap().take_errors();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("page table is full") && errors[0].contains("5 faces"), "{errors:?}");
}

// Measures the lumens conversions: the spot's closed-form solid angle against numeric integration
// of its smoothstep falloff, the sphere's 4π, the rectangle's π·A, and the range formula per kind.
#[test]
fn lumens_become_candela_by_the_lights_own_solid_angle() {
    let device = setup().0;
    let r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let space = r.queue().create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let spot = SpotLight { light: sphere(space, DVec3::ZERO, Intensity::Lumens(100.0)), direction: DVec3::Z, inner: 0.3, outer: 0.9 };
    let (ci, co) = (spot.inner.cos(), spot.outer.cos());
    // ∫ falloff dΩ = 2π ∫ smoothstep((c − co) / (ci − co)) dc over [co, 1], by 100,000 midpoint steps.
    let n = 100_000;
    let integral = (0..n)
        .map(|i| {
            let c = co + (1.0 - co) * (i as f64 + 0.5) / n as f64;
            let t = ((c - co) / (ci - co)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .sum::<f64>()
        * (1.0 - co)
        / n as f64
        * std::f64::consts::TAU;
    assert!((spot.solid_angle() / integral - 1.0).abs() < 1e-6, "{} vs {integral}", spot.solid_angle());
    assert!((spot.candela() * integral / 100.0 - 1.0).abs() < 1e-6);
    let ball = sphere(space, DVec3::ZERO, Intensity::Lumens(4.0 * std::f64::consts::PI * 80.0));
    assert!((ball.candela() - 80.0).abs() < 1e-9);
    let rect = RectLight { space, position: DVec3::ZERO, rotation: DQuat::IDENTITY, width: 2.0, height: 0.5, luminance: Luminance::Lumens(std::f64::consts::PI * 300.0), color: [1.0; 3], range: None, shadows: None };
    assert!((rect.cd_per_m2() - 300.0).abs() < 1e-9, "L = Φ / (π A)");
    // The default range is where E = I / d² falls to 1e-3 lx, whatever the kind.
    assert!((LightDesc::from(ball).range().unwrap() - (80.0f64 / 1e-3).sqrt()).abs() < 1e-9);
    assert!((LightDesc::from(rect).range().unwrap() - (300.0f64 * 1.0 / 1e-3).sqrt()).abs() < 1e-9);
    let ranged = SphereLight { range: Some(7.0), ..ball };
    assert_eq!(LightDesc::from(ranged).range(), Some(7.0));
}

// Guards the record layout and the per-view order the shaders' ranges describe: directional
// records first, then local ones, whatever order the lights were made in; and a local light's
// place is formed in f64 so a light 1 m from the camera is 1 m away even 10⁹ m from the origin.
#[test]
fn a_views_records_are_its_directional_lights_then_its_local_ones() {
    let (device, out) = setup();
    let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
    let lights = r.add_feature(Lighting::new()).unwrap();
    let lq = r.feature(lights).unwrap().queue();
    let q = r.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let far = DVec3::new(1.0e9, 0.0, 0.0);
    let bulb = lq.create(sphere(world, far + DVec3::new(0.0, 1.0, 0.0), Intensity::Candela(50.0)));
    lq.create(DirectionalLight { source: Source::Direction { space: world, toward: DVec3::Z }, illuminance: Illuminance::Lux(10.0), color: [1.0; 3], shadows: None });
    let panel = lq.create(RectLight { space: world, position: far + DVec3::new(0.0, 0.0, 2.0), rotation: DQuat::from_rotation_x(std::f64::consts::PI), width: 1.0, height: 1.0, luminance: Luminance::CdPerM2(100.0), color: [1.0; 3], range: None, shadows: None });
    let view = q.create_view();
    let camera = Camera { placement: Placement { space: world, position: far, rotation: DQuat::IDENTITY }, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: 15.0 };
    let views = [ViewDesc { view, camera, target: Target::Texture(&out), viewport: None, layers: !0 }];
    r.render(&FrameDesc { time: SimTime(0.0), seed: Seed(1), views: &views }).unwrap();
    let records = r.feature(lights).unwrap().records().to_vec();
    let kinds: Vec<u32> = records.iter().map(|x| x.kind).collect();
    assert_eq!(kinds, [lighting::gpu::LIGHT_DIRECTIONAL, lighting::gpu::LIGHT_SPHERE, lighting::gpu::LIGHT_RECT]);
    assert_eq!(records[1].toward, [0.0, 1.0, 0.0], "exact, not rounded at 1e9");
    assert_eq!(records[1].illuminance, [50.0; 3]);
    assert_eq!(records[2].toward, [0.0, 0.0, 2.0]);
    assert!(records[2].axis.iter().zip([0.0, 0.0, -1.0]).all(|(a, b)| (a - b).abs() < 1e-6), "turned to face down: {:?}", records[2].axis);
    assert_eq!(records[2].half_extent, [0.5, 0.5]);
    let resolved = r.feature(lights).unwrap().view_lights();
    assert!(resolved.iter().all(|l| l.local.is_some() == (l.light == bulb || l.light == panel)));
    assert!(r.feature_mut(lights).unwrap().take_errors().is_empty());

    // A shadowed local light is accepted (it gets perspective faces: `local_shadows` in
    // mesh's tests draws them); nonsense is refused, and said once.
    lq.create(SphereLight { shadows: Some(LightShadows::default()), ..sphere(world, far, Intensity::Candela(1.0)) });
    lq.create(sphere(world, far, Intensity::Candela(-1.0)));
    r.render(&FrameDesc { time: SimTime(1.0), seed: Seed(1), views: &views }).unwrap();
    let errors = r.feature_mut(lights).unwrap().take_errors();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("intensity"), "{errors:?}");
    r.render(&FrameDesc { time: SimTime(2.0), seed: Seed(1), views: &views }).unwrap();
    assert!(r.feature_mut(lights).unwrap().take_errors().is_empty(), "reported once, not every frame");
}
