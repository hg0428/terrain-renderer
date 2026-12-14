use glam::Vec3;
use valley_fog::medium::{LIGHT_X, LIGHT_Y, LIGHT_Z};
use valley_fog::reference::{IntegratorSettings, medium_lighting_at};
use valley_fog::scene::DemoScene;

#[test]
fn realtime_configuration_is_the_frozen_candidate() {
    let s = IntegratorSettings::realtime();
    assert_eq!(s.volume_resolution_divisor, 4);
    assert_eq!(s.fog_step_length, 128.0);
    assert_eq!(s.max_fog_steps, 320);
    assert_eq!(s.lowres_edge_optical_depth, 0.5);
    assert_eq!(s.lowres_edge_luminance, 0.015);
    assert_eq!(s.air_step_length, 1000.0);
    assert_eq!(s.max_air_steps, 40);
    assert_eq!(s.shadow_steps, 4);
    assert_eq!(s.ambient_steps, 2);
    assert_eq!(s.surface_shadow_steps, 64);
    assert_eq!(s.surface_ambient_steps, 16);
    assert!(!s.exact_volume_terrain_visibility);
    assert_eq!(s.exposure, 2.2e-5);
    assert!(s.use_baked_lighting);
    assert_eq!(s.valley_strengths, [1.0, 0.0]);
    assert_eq!((LIGHT_X, LIGHT_Y, LIGHT_Z), (256, 48, 256));

    let r = IntegratorSettings::reference();
    assert_eq!(r.fog_step_length, 9.0);
    assert_eq!(r.max_fog_steps, 5000);
    assert!(!r.use_baked_lighting);
    assert_eq!(r.surface_shadow_steps, 1024);
    assert_eq!(r.surface_ambient_steps, 256);
}

#[test]
fn baked_lighting_optical_depth_combines_valley_strengths_linearly() {
    let scene = DemoScene::new();
    let mut a = IntegratorSettings::realtime();
    a.valley_strengths = [1.0, 0.0];
    let mut b = a;
    b.valley_strengths = [0.0, 1.0];
    let mut mix = a;
    mix.valley_strengths = [0.35, 0.65];
    // A dense point in the main basin, well inside the lighting grid.
    let p = Vec3::new(-10_300.0, 1_500.0, -900.0);
    let la = medium_lighting_at(&scene, &a, p);
    let lb = medium_lighting_at(&scene, &b, p);
    let lm = medium_lighting_at(&scene, &mix, p);
    // The aerosol term is present in every sample; subtract it before checking the linear combination.
    let aerosol_sun =
        valley_fog::medium::aerosol_optical_depth(p.y, scene.sun_direction.y, 24_000.0);
    let aerosol_up = valley_fog::medium::aerosol_optical_depth(p.y, 1.0, 2_500.0);
    let expected_sun =
        aerosol_sun + 0.35 * (la.tau_shadow - aerosol_sun) + 0.65 * (lb.tau_shadow - aerosol_sun);
    let expected_up =
        aerosol_up + 0.35 * (la.tau_up - aerosol_up) + 0.65 * (lb.tau_up - aerosol_up);
    assert!(
        (lm.tau_shadow - expected_sun).abs() < 2e-5,
        "{} vs {}",
        lm.tau_shadow,
        expected_sun
    );
    assert!(
        (lm.tau_up - expected_up).abs() < 2e-5,
        "{} vs {}",
        lm.tau_up,
        expected_up
    );
}

#[test]
fn sun_shadow_map_matches_exact_oracle_in_dense_volume_samples() {
    let scene = DemoScene::new();
    let settings = IntegratorSettings::realtime();
    let mut count = 0usize;
    let mut false_dark = 0usize;
    let mut false_light = 0usize;
    let mut abs_error = 0.0f32;
    // Same dense validation region used by lightscan: main basin, inversion interior.
    for iz in 0..10 {
        for iy in 0..7 {
            for ix in 0..10 {
                let p = Vec3::new(
                    -12_500.0 + (ix as f32 + 0.5) / 10.0 * 4_000.0,
                    1_350.0 + (iy as f32 + 0.5) / 7.0 * 800.0,
                    -1_500.0 + (iz as f32 + 0.5) / 10.0 * 4_000.0,
                );
                if scene.density.sample(p)[0] < 0.01 {
                    continue;
                }
                let q = p + Vec3::Y * 0.35;
                let exact = if scene.heightfield.occluded_exact(
                    q,
                    scene.sun_direction,
                    0.0,
                    settings.terrain_shadow_distance,
                ) {
                    0.0
                } else {
                    1.0
                };
                let shadow = scene.sun_shadow.visibility_at(q);
                count += 1;
                abs_error += (shadow - exact).abs();
                if exact > 0.5 && shadow < 0.5 {
                    false_dark += 1;
                }
                if exact < 0.5 && shadow > 0.5 {
                    false_light += 1;
                }
            }
        }
    }
    assert!(
        count > 500,
        "expected dense validation samples, got {count}"
    );
    let mean_abs = abs_error / count as f32;
    assert!(mean_abs < 0.005, "mean visibility error {mean_abs}");
    assert_eq!(false_dark, 0, "false-dark samples in fixed audit set");
    assert_eq!(false_light, 0, "false-light samples in fixed audit set");
}

#[test]
fn scene_fields_are_finite_and_conservatively_bounded() {
    let scene = DemoScene::new();
    assert_eq!(scene.sun_shadow.resolution, 2048);
    assert!(scene.density.data.iter().all(|v| v.to_f32().is_finite()));
    assert!(scene.lighting.data.iter().all(|v| v.to_f32().is_finite()));
    assert!(
        scene
            .sun_shadow
            .depth
            .iter()
            .all(|v| v.is_finite() || *v == f32::INFINITY)
    );
    let max_density = scene
        .density
        .data
        .iter()
        .map(|v| v.to_f32())
        .fold(0.0f32, f32::max);
    assert!(
        max_density > 0.5 && max_density <= 1.66,
        "unexpected unit density max {max_density}"
    );
    let max_tau = scene
        .lighting
        .data
        .iter()
        .map(|v| v.to_f32())
        .fold(0.0f32, f32::max);
    assert!(
        max_tau > 0.0 && max_tau < 20.0,
        "nonfinite/absurd optical-depth bake {max_tau}"
    );
}
