//! Sunlight through the atmosphere, end to end (decision 0011 §4): a white plane on an
//! Earth-sized planet, lit by a `Source::Body` sun whose illuminance is given above the
//! atmosphere (`Illuminance::Intensity`). The GPU bakes the transmittance table, shades every
//! pixel with the per-pixel transmittance of `lighting::lights::sun_transmittance`, and the HDR
//! colour is compared with the CPU mirror (`layered_reflection` × lux × exact transmittance ×
//! pre-exposure). If the `LIGHT_TRANSMITTED` multiplication in `light_surface` were removed, the
//! zenith case alone would come out ~20 % bright — far outside the tolerance — so these tests
//! fail without the feature they check.

use glam::{DQuat, DVec3, Vec2, Vec3, Vec4};
use lighting::environment::{horizon_fade, sh_irradiance, sh_radiance};
use lighting::{
    AU, AtmosphereDesc, DirectionalLight, EnvironmentDesc, Illuminance, Lighting, Radiance,
    SUN_INTENSITY_CD, Source,
};
use material::{Materials, OpenPbr, openpbr};
use mesh::{MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::precision::Pose;
use render_core::shaders::atmosphere::{Atmosphere, sun_transmittance};
use render_core::shaders::pbr::layered::{IndirectQuery, layered_indirect, layered_reflection};
use render_core::shaders::surface::{Dual2, Dual3, SurfaceInput};
use render_core::*;

mod common;
use common::Capture;

const W: u32 = 128;
const H: u32 = 128;
const FOV: f32 = 1.0;
const EV100: f32 = 15.0;
/// Earth's radius (the bottom of `Atmosphere::earth`); the plane is tangent to the surface.
const R: f64 = 6_360_000.0;
/// The camera's altitude: the plane is 10 m below it.
const HEIGHT: f64 = 10.0;
/// The plane tilts about +y, toward the sun's azimuth, so its normal faces a sun sitting exactly
/// on the horizon (the terminator cases need `dot(n, l) > 0` or the light is culled geometrically).
const TILT: f64 = 0.02;
const SUN_RADIUS: f64 = 6.957e8;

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
    planet: SpaceId,
}

/// The unit direction toward the sun for each case, planet axes (+z is up at the plane).
fn sun_direction(elevation: f64) -> DVec3 {
    DVec3::new(elevation.cos(), 0.0, elevation.sin())
}

impl Scene {
    fn new() -> Scene {
        let device = Device::new(&DeviceDesc {
            label: "atmosphere scene".into(),
            ..Default::default()
        })
        .expect("a GPU");
        let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
        let out = device
            .create_buffer(&BufferDesc {
                label: "capture",
                size: (W * H * 16) as u64,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
                pool: MemoryPool::BUFFERS,
            })
            .unwrap();
        let materials = renderer.add_feature(Materials::new()).unwrap();
        let lighting = renderer.add_feature(Lighting::new()).unwrap();
        let meshes = renderer.add_feature(Meshes::new()).unwrap();
        let capture = renderer.add_feature(Capture::new(out, (W, H))).unwrap();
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

        // A flat white diffuse plane, tangent to the surface at (0, 0, R), tilted TILT toward +x.
        let white = OpenPbr {
            base_color: Vec3::splat(0.9),
            specular_roughness: 0.5,
            ..Default::default()
        };
        let mq = renderer.feature(materials).unwrap().queue();
        let white_m = mq.create(white);
        let gq = renderer.feature(meshes).unwrap().queue();
        let plane = gq.create_mesh(MeshData::plane(40.0, 8));
        gq.create_instance(MeshInstance {
            mesh: plane,
            material: white_m,
            placement: Placement {
                space: planet,
                position: DVec3::new(0.0, 0.0, R),
                rotation: DQuat::from_rotation_y(TILT),
            },
            scale: Vec3::ONE,
            cast_shadows: false,
        });

        // Earth's air, seen through this view.
        let lq = renderer.feature(lighting).unwrap().queue();
        let atmosphere = lq.create_atmosphere(AtmosphereDesc {
            space: planet,
            medium: Atmosphere::earth(),
        });
        lq.set_view_atmosphere(view, Some(atmosphere));

        let target = device
            .create_texture(&TextureDesc::d2(
                "target",
                W,
                H,
                Format::Rgba8Unorm,
                TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                MemoryPool::TARGETS,
            ))
            .unwrap();
        let camera = Camera {
            placement: Placement {
                space: planet,
                position: DVec3::new(0.0, 0.0, R + HEIGHT),
                rotation: DQuat::IDENTITY,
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
            target,
            capture,
            lighting,
            meshes,
            materials,
            view,
            camera,
            planet,
        }
    }

    /// Adds a sun whose direction toward it and distance are exactly `toward` and 1 AU at the
    /// camera: the body sits at camera + AU · toward, so `resolve` finds `toward` exactly.
    fn add_sun(&mut self, toward: DVec3, illuminance: Illuminance) -> lighting::LightId {
        let q = self.renderer.queue();
        let at = DVec3::new(0.0, 0.0, R + HEIGHT) + toward * AU;
        let space = q.create_space(SpaceDesc {
            label: "sun".into(),
            parent: Some(self.planet),
            motion: SpaceMotion::Fixed(Pose {
                position: at,
                rotation: DQuat::IDENTITY,
            }),
        });
        let lq = self.renderer.feature(self.lighting).unwrap().queue();
        lq.create(DirectionalLight {
            source: Source::Body {
                space,
                radius: SUN_RADIUS,
            },
            illuminance,
            color: [1.0, 1.0, 1.0],
            shadows: None,
        })
    }

    fn render(&mut self) -> Vec<Vec4> {
        let views = [ViewDesc {
            view: self.view,
            camera: self.camera,
            target: Target::Texture(&self.target),
            viewport: None,
            layers: !0,
        }];
        self.renderer
            .render(&FrameDesc {
                time: SimTime(0.0),
                seed: Seed(1),
                views: &views,
            })
            .unwrap();
        let errors = self
            .renderer
            .feature_mut(self.lighting)
            .unwrap()
            .take_errors();
        assert!(errors.is_empty(), "lighting: {errors:?}");
        let errors = self
            .renderer
            .feature_mut(self.meshes)
            .unwrap()
            .take_errors();
        assert!(errors.is_empty(), "meshes: {errors:?}");
        let errors = self
            .renderer
            .feature_mut(self.materials)
            .unwrap()
            .take_errors();
        assert!(errors.is_empty(), "materials: {errors:?}");
        assert!(
            self.device.take_errors().is_empty(),
            "{:?}",
            self.device.take_errors()
        );
        let out = &self.renderer.feature(self.capture).unwrap().out;
        let bytes = self.device.read_buffer(out, 0, out.size()).unwrap();
        bytemuck::cast_slice::<u8, [f32; 4]>(&bytes)
            .iter()
            .map(|&a| Vec4::from_array(a))
            .collect()
    }
}

/// The ray through pixel (x, y)'s centre, render space (the camera at the origin, looking −z).
fn ray(x: u32, y: u32) -> Vec3 {
    let t = (FOV * 0.5).tan();
    let ndc = Vec2::new(
        (x as f32 + 0.5) / W as f32 * 2.0 - 1.0,
        1.0 - (y as f32 + 0.5) / H as f32 * 2.0,
    );
    Vec3::new(ndc.x * t * W as f32 / H as f32, ndc.y * t, -1.0).normalize()
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The plane's surface point, normal and tangent under pixel (x, y), in render space.
fn hit(x: u32, y: u32) -> (Vec3, Vec3, Vec3) {
    let d = ray(x, y);
    let (sin, cos) = (TILT.sin() as f32, TILT.cos() as f32);
    let n = Vec3::new(sin, 0.0, cos);
    let tangent = Vec3::new(cos, 0.0, -sin);
    // The tangent point below the camera; the plane is tilted about it.
    let p0 = Vec3::new(0.0, 0.0, -(HEIGHT as f32));
    let t = p0.dot(n) / d.dot(n);
    (d * t, n, tangent)
}

/// What `lighting::lights::sun_transmittance` computes at `p` (render space), with the exact
/// optical depth of the CPU mirror in place of the LUT tap. Also returns the limb factor.
fn transmittance_mirror(p: Vec3, toward: Vec3, angular_radius: f64) -> (Vec3, f64) {
    let atm = Atmosphere::earth();
    // The camera's place in the atmosphere, exact: up +z, r = R + HEIGHT, h = HEIGHT.
    let (up, r, h) = (glam::DVec3::Z, R + HEIGHT, HEIGHT);
    let pd = p.as_dvec3();
    let from_center = up * r + pd;
    let r_p = from_center.length();
    let dr = (2.0 * r * up.dot(pd) + pd.dot(pd)) / (r_p + r);
    let h_p = (h + dr).max(0.0);
    let r_eval = atm.bottom_radius as f64 + h_p;
    let up_p = from_center / r_p;
    let mu = toward.as_dvec3().dot(up_p);
    let rb = atm.bottom_radius as f64;
    let at = |mu: f64| -> Vec3 { sun_transmittance(&atm, r_eval as f32, mu as f32, 2048) };
    if angular_radius > 0.0 {
        let ratio = (rb / r_eval.max(rb)).min(1.0);
        let mu_h = -(1.0 - ratio * ratio).max(0.0).sqrt();
        let theta = mu.clamp(-1.0, 1.0).asin();
        let theta_h = mu_h.clamp(-1.0, 1.0).asin();
        let limb = smoothstep(-angular_radius, angular_radius, theta - theta_h);
        if limb <= 0.0 {
            return (Vec3::ZERO, 0.0);
        }
        let mu_eval = mu.max(mu_h + 1e-5);
        (at(mu_eval) * limb as f32, limb)
    } else {
        (at(mu), 1.0)
    }
}

/// The expected pre-exposed HDR pixel: reflectance × lux × transmittance × pre-exposure.
fn predict(x: u32, y: u32, toward: Vec3, lux: f64, attenuate: bool) -> Vec3 {
    let (p, n, tangent) = hit(x, y);
    let input = SurfaceInput {
        position: Dual3::constant(p),
        normal: n,
        tangent: tangent.extend(1.0),
        uv0: Dual2::default(),
        uv1: Dual2::default(),
        color: Vec4::ONE,
        front_facing: true,
        view_dir: (-p).normalize(),
        ..Default::default()
    };
    let white = OpenPbr {
        base_color: Vec3::splat(0.9),
        specular_roughness: 0.5,
        ..Default::default()
    };
    let s = openpbr::evaluate(&input, &white.gpu(), &|_, _| Vec4::ONE);
    let r = layered_reflection(&s, toward, input.view_dir);
    let angular_radius = (SUN_RADIUS / AU).asin();
    let t = if attenuate {
        transmittance_mirror(p, toward, angular_radius).0
    } else {
        Vec3::ONE
    };
    let pre_exposure = 1.0 / (1.2 * 2f32.powf(EV100));
    (r.diffuse + r.specular) * t * (lux as f32) * pre_exposure
}

/// OpenPBR indirect lighting under a caller-supplied environment lookup, already pre-exposed.
/// This is the same mirror structure as the generic environment tests; here the SH coefficients
/// are read back after the sky feature wrote them.
fn predict_indirect(
    p: Vec3,
    n: Vec3,
    tangent: Vec3,
    irradiance: &dyn Fn(Vec3) -> Vec3,
    radiance: &dyn Fn(Vec3, f32) -> Vec3,
) -> Vec3 {
    let input = SurfaceInput {
        position: Dual3::constant(p),
        normal: n,
        tangent: tangent.extend(1.0),
        uv0: Dual2::default(),
        uv1: Dual2::default(),
        color: Vec4::ONE,
        front_facing: true,
        view_dir: (-p).normalize(),
        ..Default::default()
    };
    let white = OpenPbr {
        base_color: Vec3::splat(0.9),
        specular_roughness: 0.5,
        ..Default::default()
    };
    let s = openpbr::evaluate(&input, &white.gpu(), &|_, _| Vec4::ONE);
    let q: IndirectQuery = layered_indirect(&s, input.view_dir);
    let ng = s.geom.geometric_normal;
    let lit = q.diffuse.weight * irradiance(q.diffuse.dir)
        + q.specular.weight
            * radiance(q.specular.dir, q.specular.roughness)
            * horizon_fade(q.specular.dir, ng)
        + q.coat.weight * radiance(q.coat.dir, q.coat.roughness) * horizon_fade(q.coat.dir, ng)
        + q.fuzz.weight * irradiance(q.fuzz.dir);
    lit / (1.2 * 2f32.powf(EV100))
}

/// Sample pixels spread over the plane, away from the edges.
const PIXELS: [(u32, u32); 5] = [(64, 64), (32, 32), (96, 96), (20, 100), (100, 20)];

/// Renders one sun configuration and returns the worst per-pixel relative error against the
/// mirror, plus the centre pixel.
fn case(
    scene: &mut Scene,
    toward: DVec3,
    illuminance: Illuminance,
    attenuate: bool,
) -> (f32, Vec3, Vec3) {
    let sun = scene.add_sun(toward, illuminance);
    let pixels = scene.render();
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    lq.remove(sun);
    let lux = match illuminance {
        Illuminance::Intensity(cd) => cd / (AU * AU),
        Illuminance::Lux(lux) => lux,
        _ => unreachable!("the test uses only Lux and Intensity"),
    };
    let l = toward.as_vec3();
    let mut worst = 0.0f32;
    for &(x, y) in &PIXELS {
        let want = predict(x, y, l, lux, attenuate);
        let got = pixels[(y * W + x) as usize].truncate();
        for c in 0..3 {
            if want[c] > 1e-9 {
                worst = worst.max((got[c] - want[c]).abs() / want[c]);
            }
        }
    }
    (
        worst,
        pixels[(64 * W + 64) as usize].truncate(),
        predict(64, 64, l, lux, attenuate),
    )
}

#[test]
fn sun_transmittance_attenuates_and_reddens() {
    let mut scene = Scene::new();

    // Zenith: mu ≈ 1. The mirror within 2 %; without attenuation the pixel would be ~20 % bright
    // (Earth's zenith transmittance is about 0.9 / 0.83 / 0.7), so the check cannot pass by
    // accident.
    let (worst, centre, want) = case(
        &mut scene,
        sun_direction(std::f64::consts::FRAC_PI_2),
        Illuminance::Intensity(SUN_INTENSITY_CD),
        true,
    );
    eprintln!("zenith: centre {centre}, mirror {want}, worst relative error {worst:.2e}");
    assert!(worst < 0.02, "zenith: worst relative error {worst}");
    assert!(centre.max_element() > 0.0);

    // 5° elevation: strong reddening (blue crosses far more air than red) and a quantitative
    // match within 3 %.
    let elevation = 5.0f64.to_radians();
    let (worst, centre, want) = case(
        &mut scene,
        sun_direction(elevation),
        Illuminance::Intensity(SUN_INTENSITY_CD),
        true,
    );
    eprintln!("5 deg: centre {centre}, mirror {want}, worst relative error {worst:.2e}");
    assert!(worst < 0.03, "low sun: worst relative error {worst}");
    assert!(
        centre.x > centre.y && centre.y > centre.z,
        "low sun should redden: {centre}"
    );
    assert!(
        centre.z / centre.x < 0.5,
        "blue is attenuated far more than red: {centre}"
    );

    // The terminator, on the tilted plane: the sun's centre exactly on the geometric horizon.
    // Half the disc is visible (the mirror computes the exact limb factor), so the pixel is
    // positive and near 0.5 × the horizon transmittance.
    let (worst, centre, want) = case(
        &mut scene,
        sun_direction(0.0),
        Illuminance::Intensity(SUN_INTENSITY_CD),
        true,
    );
    let (_, limb) = transmittance_mirror(hit(64, 64).0, Vec3::X, (SUN_RADIUS / AU).asin());
    eprintln!(
        "terminator: centre {centre}, mirror {want}, limb {limb:.3}, worst relative error {worst:.2e}"
    );
    assert!(
        centre.max_element() > 0.0,
        "half the disc is visible: {centre}"
    );
    assert!(
        (0.35..=0.65).contains(&limb),
        "the disc is about half visible: limb {limb}"
    );
    assert!(worst < 0.05, "terminator: worst relative error {worst}");

    // Two angular radii below the horizon the disc is fully occluded: exactly black.
    let ar = (SUN_RADIUS / AU).asin();
    let (worst, centre, want) = case(
        &mut scene,
        sun_direction(-2.0 * ar),
        Illuminance::Intensity(SUN_INTENSITY_CD),
        true,
    );
    eprintln!("below terminator: centre {centre}, mirror {want} (worst {worst:.2e})");
    assert_eq!(
        centre,
        Vec3::ZERO,
        "past the terminator the sun is exactly gone"
    );
    assert_eq!(want, Vec3::ZERO, "the mirror agrees");
}

#[test]
fn lux_light_ignores_atmosphere() {
    let mut scene = Scene::new();
    // The same view, the same atmosphere, but the illuminance is as received (lux): it is never
    // attenuated, even at 5° where the transmitted sun loses most of its blue.
    let elevation = 5.0f64.to_radians();
    let (worst, centre, want) = case(
        &mut scene,
        sun_direction(elevation),
        Illuminance::Lux(100_000.0),
        false,
    );
    eprintln!("lux at 5 deg: centre {centre}, mirror {want}, worst relative error {worst:.2e}");
    assert!(worst < 0.02, "lux sun: worst relative error {worst}");
    // Unattenuated sunlight is white: the channels keep the reflectance's ratios, no reddening.
    assert!(
        centre.z / centre.x > 0.8,
        "no reddening without transmittance: {centre}"
    );
}

#[test]
fn atmosphere_environment_lights_a_mesh_in_the_same_frame() {
    let mut scene = Scene::new();
    // The sky feature is deliberately registered only here: ordinary mesh rendering must not
    // depend on it, while this test exercises the production Lighting → Sky → mesh ordering.
    scene.renderer.add_feature(sky::Sky::new()).unwrap();
    let lq = scene.renderer.feature(scene.lighting).unwrap().queue();
    let environment = lq.create_environment(EnvironmentDesc {
        space: scene.planet,
        radiance: Radiance::Atmosphere,
        intensity: 1.0,
    });
    lq.set_view_environment(scene.view, Some(environment));

    // A 30° transmitted sun gives the sky-view table a clearly nonzero day-time radiance. The
    // same sun's direct term is included in the mirror, so the check is quantitative rather
    // than merely "the output is not black".
    let toward_d = sun_direction(30.0f64.to_radians());
    let sun = scene.add_sun(toward_d, Illuminance::Intensity(SUN_INTENSITY_CD));
    let pixels = scene.render();
    lq.remove(sun);

    // Read the coefficients the sky projection wrote in this frame. The mesh mirror below uses
    // exactly these coefficients, so a stale/zero upload or wrong buffer offset cannot pass.
    let lighting = scene.renderer.feature(scene.lighting).unwrap();
    let (slot, probe) = lighting.environment_slot(environment).unwrap();
    assert_eq!(probe, None, "an atmosphere environment has no probe");
    let (environments, _) = lighting.environment_resources().unwrap();
    let offset = lighting::gpu::ENVIRONMENT_SH_OFFSET
        + u64::from(slot) * lighting::gpu::ENVIRONMENT_SH_BYTES;
    let bytes = scene
        .device
        .read_buffer(environments, offset, lighting::gpu::ENVIRONMENT_SH_BYTES)
        .unwrap();
    let rows: &[[f32; 4]] = bytemuck::cast_slice(&bytes);
    assert_eq!(rows.len(), 9);
    let sh: [[f32; 3]; 9] = core::array::from_fn(|i| [rows[i][0], rows[i][1], rows[i][2]]);
    assert!(
        sh[0].iter().copied().fold(0.0f32, f32::max) > 0.0,
        "the sky projection wrote no environment light: {sh:?}"
    );

    let toward = toward_d.as_vec3();
    let lux = (SUN_INTENSITY_CD / (AU * AU)) as f32;
    let irradiance = |d: Vec3| sh_irradiance(&sh, d);
    let radiance = |d: Vec3, roughness: f32| sh_radiance(&sh, d, roughness);
    let mut worst = 0.0f32;
    let mut ambient_fraction = 0.0f32;
    for &(x, y) in &PIXELS {
        let (p, n, tangent) = hit(x, y);
        let direct = predict(x, y, toward, f64::from(lux), true);
        let ambient = predict_indirect(p, n, tangent, &irradiance, &radiance);
        let want = direct + ambient;
        let got = pixels[(y * W + x) as usize].truncate();
        let rel = ((got - want).abs() / want.max(Vec3::splat(1e-6))).max_element();
        worst = worst.max(rel);
        ambient_fraction = ambient_fraction.max(ambient.length() / want.length().max(1e-6));
        if std::env::var("LIT_DEBUG").is_ok() {
            eprintln!(
                "{x},{y} got {got} want {want} direct {direct} ambient {ambient} rel {rel:.2e}"
            );
        }
    }
    eprintln!(
        "atmosphere environment on a lit mesh: worst relative error {worst:.2e}, ambient fraction {ambient_fraction:.2e}, sh0 {:?}",
        sh[0]
    );
    // This is an integration test, not a second numerical conformance test of the sky tables:
    // 5% absorbs the small aerial-perspective term over the 10 m camera-plane path and the
    // half-float/SH filtering already covered precisely in the sky and lighting suites.
    assert!(worst < 0.05, "atmosphere environment mesh error {worst}");
    assert!(
        ambient_fraction > 0.01,
        "ambient light is too small a fraction of the checked pixels to prove integration: {ambient_fraction}"
    );
}
