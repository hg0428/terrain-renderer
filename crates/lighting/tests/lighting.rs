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
    assert_eq!(s.cascades.map(|c| c.count), Some(4));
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
