//! CPU checks of the `shaders::atmosphere` mirror: optical depth against independent closed forms
//! and an f64 integrator, the LUT parameterizations' round trips, the airless and orbital cases,
//! phase normalisation and the multiple-scattering term. The GPU-vs-mirror comparison is in
//! `tools/conformance/tests/atmosphere.rs`.
//!
//! Run with `-- --nocapture` to see the measured numbers.

use glam::{Vec2, Vec3};
use shaders::atmosphere::*;
use std::f64::consts::PI;

/// Independent f64 reference: density profiles and the ray geometry written from scratch (no
/// call into the mirror), integrated with a fine midpoint rule.
struct Ref {
    rs: [f64; 3],
    hr: f64,
    ms: [f64; 3],
    hm: f64,
    ma: [f64; 3],
    az: [f64; 3],
    ac: f64,
    aw: f64,
    bottom: f64,
    top: f64,
}

impl Ref {
    fn new(a: &Atmosphere) -> Ref {
        let f = |v: Vec3| [v.x as f64, v.y as f64, v.z as f64];
        Ref {
            rs: f(a.rayleigh_scattering),
            hr: a.rayleigh_scale_height as f64,
            ms: f(a.mie_scattering),
            hm: a.mie_scale_height as f64,
            ma: f(a.mie_absorption),
            az: f(a.absorber_absorption),
            ac: a.absorber_center as f64,
            aw: a.absorber_width as f64,
            bottom: a.bottom_radius as f64,
            top: a.top_radius as f64,
        }
    }

    fn extinction(&self, r: f64) -> [f64; 3] {
        let h = (r - self.bottom).max(0.0);
        if r > self.top {
            return [0.0; 3];
        }
        let dr = if self.hr > 0.0 { (-h / self.hr).exp() } else { 0.0 };
        let dm = if self.hm > 0.0 { (-h / self.hm).exp() } else { 0.0 };
        let da = if self.aw > 0.0 { (1.0 - (h - self.ac).abs() / (0.5 * self.aw)).max(0.0) } else { 0.0 };
        std::array::from_fn(|i| dr * self.rs[i] + dm * (self.ms[i] + self.ma[i]) + da * self.az[i])
    }

    /// Length of the ray inside the shell, from `r` (inside it) with cosine `mu`: to the top, or
    /// to the ground when it hits it.
    fn path(&self, r: f64, mu: f64) -> f64 {
        let b = -r * mu;
        let disc_ground = r * r * (mu * mu - 1.0) + self.bottom * self.bottom;
        if mu < 0.0 && disc_ground >= 0.0 {
            return b - disc_ground.sqrt();
        }
        b + (r * r * (mu * mu - 1.0) + self.top * self.top).sqrt()
    }

    fn optical_depth(&self, r: f64, mu: f64) -> [f64; 3] {
        let len = self.path(r, mu);
        let n = 200_000;
        let dt = len / n as f64;
        let mut od = [0.0; 3];
        for i in 0..n {
            let t = (i as f64 + 0.5) * dt;
            let rt = (t * t + 2.0 * r * mu * t + r * r).sqrt();
            let e = self.extinction(rt);
            for c in 0..3 {
                od[c] += e[c] * dt;
            }
        }
        od
    }
}

/// Relative error with a floor of 1e-6 on the reference (optical depths are 0 for zero-length paths).
fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-6)
}

fn earth() -> Atmosphere {
    Atmosphere::earth()
}

#[test]
fn gpu_layout_is_96_bytes_and_round_trips_the_fields() {
    let g = earth().to_gpu();
    assert_eq!(std::mem::size_of_val(&g), 96);
    let f = g.as_f32s();
    assert_eq!(f[0..3], [5.802e-6, 13.558e-6, 33.100e-6]);
    assert_eq!(f[3], 8_000.0);
    assert_eq!(f[11], 0.8);
    assert_eq!(f[15], 25_000.0);
    assert_eq!(f[19], 30_000.0);
    assert_eq!(f[20], 6_360_000.0);
    assert_eq!(f[21], 6_460_000.0);
}

#[test]
fn earth_zenith_transmittance_matches_the_closed_form() {
    let a = earth();
    let l = (a.top_radius - a.bottom_radius) as f64;
    // Vertical optical depth of an exponential profile is beta H (1 - exp(-L / H)); the ozone
    // tent (peak 1, full width w, wholly inside the shell) integrates to w / 2.
    let expo = |h: f64| h * (1.0 - (-l / h).exp());
    let (hr, hm) = (a.rayleigh_scale_height as f64, a.mie_scale_height as f64);
    let (er, em, ea) = (expo(hr), expo(hm), 0.5 * a.absorber_width as f64);
    let r = a.bottom_radius;
    println!("Earth zenith from sea level, closed form vs mirror (rgb), steps 8 .. 1024:");
    for steps in [8u32, 40, 256, 1024] {
        let t = transmittance_to_top(&a, r, 1.0, steps);
        let mut worst: f64 = 0.0;
        for c in 0..3 {
            let od = a.rayleigh_scattering[c] as f64 * er + (a.mie_scattering[c] + a.mie_absorption[c]) as f64 * em + a.absorber_absorption[c] as f64 * ea;
            let want = (-od).exp();
            worst = worst.max(rel(t[c] as f64, want));
        }
        println!("  steps {steps:>5}: T = {:?}, worst relative error {worst:.3e}", t);
        if steps >= 256 {
            assert!(worst < 1e-3, "steps {steps}: {worst}");
        }
    }
    // Hand check: sea-level zenith Rayleigh optical depth in blue is about 0.11 (known: 0.1 for
    // 450 nm), transmittance in the 0.3 .. 1 range for every channel.
    let t = transmittance_to_top(&a, r, 1.0, 1024);
    assert!(t.min_element() > 0.3 && t.max_element() < 1.0, "{t:?}");
    assert!(t.x > t.y && t.y > t.z, "red passes more than green than blue: {t:?}");
}

#[test]
fn oblique_horizontal_and_ground_paths_match_an_f64_integrator() {
    let a = earth();
    let rf = Ref::new(&a);
    // (altitude m, mu): inside the atmosphere, grazing, horizontal, below the horizon (hits the ground).
    let cases = [(0.0, 0.5), (0.0, 0.1), (0.0, 0.0), (0.0, -0.3), (1_000.0, 0.0), (1_000.0, -0.05), (10_000.0, -0.2), (50_000.0, 0.02), (99_000.0, -0.5), (30_000.0, 1.0)];
    let mut worst: f64 = 0.0;
    for (h, mu) in cases {
        let r = a.bottom_radius + h;
        let want = rf.optical_depth(r as f64, mu as f64);
        let got = ray_optical_depth(&a, r, mu, 4096);
        let hits = ray_intersects_ground(&a, r, mu);
        let mut e: f64 = 0.0;
        for c in 0..3 {
            e = e.max(rel(got[c] as f64, want[c]));
        }
        println!("  h {h:>8.0} m  mu {mu:>6.2}  ground {hits:<5}  od {got:?}  vs f64 {want:.4?}  rel {e:.2e}");
        worst = worst.max(e);
        assert!(got.is_finite());
        if mu < 0.0 && (r as f64 * r as f64) * (mu as f64 * mu as f64 - 1.0) + (a.bottom_radius as f64).powi(2) >= 0.0 {
            assert!(hits);
            // Bevy's convention: transmittance is to the ground, not 0; sun shadowing is separate.
            let t = transmittance_to_top(&a, r, mu, 256);
            assert!(t.min_element() > 0.0 && t.max_element() <= 1.0);
            assert_eq!(sun_transmittance(&a, r, mu, 64), Vec3::ZERO);
        } else {
            assert!(!hits);
        }
    }
    println!("worst relative optical depth error (4096 steps): {worst:.3e}");
    assert!(worst < 1e-3);
    // A horizontal ray from the ground sees more than the zenith, by a lot.
    let h = ray_optical_depth(&a, a.bottom_radius, 0.0, 2048);
    let z = ray_optical_depth(&a, a.bottom_radius, 1.0, 2048);
    println!("horizon / zenith optical depth (rgb): {:?}", h / z);
    assert!((h / z).min_element() > 20.0);
}

#[test]
fn midpoint_rule_converges_second_order() {
    let a = earth();
    // Zenith: smooth integrand, so the rule's order shows once steps are well below the 8 km scale
    // height (100 km / 64 = 1.6 km).
    let want = Ref::new(&a).optical_depth(a.bottom_radius as f64, 1.0);
    let e = |n: u32| rel(ray_optical_depth(&a, a.bottom_radius, 1.0, n).z as f64, want[2]);
    let (e16, e32, e64, e128) = (e(16), e(32), e(64), e(128));
    println!("zenith midpoint error at 16/32/64/128 steps: {e16:.2e} {e32:.2e} {e64:.2e} {e128:.2e}; ratio 64->128 {:.2}", e64 / e128);
    assert!(e32 < e16 && e64 < e32 && e128 < e64);
    assert!(e64 / e128 > 3.0 && e64 / e128 < 5.0, "second order halves the step, quarters the error");
    // An oblique ray from the ground (480 km long) with uniform steps is much coarser: this is the
    // reason a LUT bake wants more steps (or non-uniform ones) near the horizon.
    let want = Ref::new(&a).optical_depth(a.bottom_radius as f64, 0.2);
    for n in [40u32, 256, 1024] {
        println!("  mu 0.2 from the ground, {n:>4} steps: relative error {:.2e}", rel(ray_optical_depth(&a, a.bottom_radius, 0.2, n).z as f64, want[2]));
    }
    assert!(rel(ray_optical_depth(&a, a.bottom_radius, 0.2, 1024).z as f64, want[2]) < 1e-3);
}

#[test]
fn transmittance_lut_round_trips() {
    let a = earth();
    // uv -> (r, mu) -> uv. The returned r is an f32 near 6.4e6 m: it has 0.5 m resolution, which
    // moves the horizon distance rho = sqrt((r - R)(r + R)) and so v by about r ulp(r) / (rho H) =
    // 2.8 / rho in v units (rho in m): 1e-5 needs rho >= 2.8e5 m, i.e. v >= 0.25, and the LUT's
    // lowest rows (altitude < 10 m) cannot be recovered at all. That is a property of passing
    // r in f32, not of the mapping (Bevy has it too); the bound below is that quantisation, with
    // 1e-5 where the mapping allows it.
    let n = 64;
    let report = |v_lo: f32, bound: f32| {
        let mut worst_uv: f32 = 0.0;
        let mut worst_at = Vec2::ZERO;
        for j in 0..=n {
            for i in 0..=n {
                let uv = Vec2::new(i as f32 / n as f32, v_lo + (1.0 - v_lo) * j as f32 / n as f32);
                let rm = transmittance_lut_r_mu(&a, uv);
                assert!(rm.x >= a.bottom_radius && rm.x <= a.top_radius * 1.000001 && (-1.0..=1.0).contains(&rm.y), "{uv:?} {rm:?}");
                let back = transmittance_lut_uv(&a, rm.x, rm.y);
                let e = (back - uv).abs().max_element();
                if e > worst_uv {
                    worst_uv = e;
                    worst_at = uv;
                }
            }
        }
        println!("transmittance LUT uv -> (r, mu) -> uv, v in [{v_lo}, 1]: worst error {worst_uv:.2e} at {worst_at:?} (bound {bound:e})");
        assert!(worst_uv < bound, "{worst_uv} at {worst_at:?}");
    };
    report(0.25, 1e-5);
    report(0.05, 1e-4);

    // Other direction: (r, mu) -> uv -> (r, mu). r within a metre, mu relative to its sensitivity.
    let mut worst_r: f32 = 0.0;
    let mut worst_mu: f32 = 0.0;
    for ih in 0..40 {
        let h = [0.0, 10.0, 100.0, 1e3, 8e3, 2e4, 5e4, 1e5][ih % 8] * (1.0 + (ih / 8) as f32 * 0.07);
        let r = (a.bottom_radius + h).min(a.top_radius);
        let rho_max_cos = -(1.0 - (a.bottom_radius / r).powi(2)).max(0.0).sqrt();
        for k in 0..=100 {
            // Above the horizon only (below it the LUT covers the ground rays: same uv set).
            let mu = rho_max_cos + (1.0 - rho_max_cos) * k as f32 / 100.0;
            // At the top boundary an upward ray has distance 0 to the top for every mu: that is a
            // single texel (u = 0) in Bruneton's mapping, so mu is not recoverable there.
            if r >= a.top_radius && mu > 0.0 {
                continue;
            }
            let uv = transmittance_lut_uv(&a, r, mu);
            let rm = transmittance_lut_r_mu(&a, uv);
            worst_r = worst_r.max((rm.x - r).abs());
            if h >= 1e3 {
                worst_mu = worst_mu.max((rm.y - mu).abs());
            }
        }
    }
    println!("(r, mu) -> uv -> (r, mu): worst |dr| {worst_r:.2e} m, worst |dmu| (h >= 1 km) {worst_mu:.2e}");
    assert!(worst_r < 1.0 && worst_mu < 1e-4, "{worst_r} {worst_mu}");

    // Corners: zenith at the ground is uv (0, 0); horizon at the top is (1, 1).
    let z = transmittance_lut_uv(&a, a.bottom_radius, 1.0);
    assert!(z.abs().max_element() < 1e-6, "{z:?}");
    let h = transmittance_lut_uv(&a, a.top_radius, -(1.0 - (a.bottom_radius / a.top_radius).powi(2)).sqrt());
    assert!((h - Vec2::ONE).abs().max_element() < 1e-4, "{h:?}");
}

#[test]
fn sub_uv_mapping_is_an_exact_inverse_and_hits_texel_centres() {
    for res in [Vec2::new(32.0, 32.0), Vec2::new(400.0, 200.0), Vec2::new(256.0, 128.0)] {
        for i in 0..=20 {
            let u = Vec2::splat(i as f32 / 20.0);
            let back = sub_uvs_to_unit(unit_to_sub_uvs(u, res), res);
            assert!((back - u).abs().max_element() < 2e-6, "{back:?} {u:?}");
        }
        // Texel i's centre is unit i / (n - 1).
        for i in [0.0f32, 1.0, 7.0, res.x - 1.0] {
            let uv = Vec2::splat((i + 0.5) / res.x.max(res.y));
            let _ = uv;
            let unit = sub_uvs_to_unit(Vec2::new((i + 0.5) / res.x, (i + 0.5) / res.y), res);
            assert!((unit.x - i / (res.x - 1.0)).abs() < 1e-5);
        }
    }
}

#[test]
fn multiscattering_and_sky_view_lut_round_trip() {
    let a = earth();
    let res = Vec2::new(32.0, 32.0);
    let mut worst: f32 = 0.0;
    for j in 0..=20 {
        for i in 0..=20 {
            let uv = Vec2::new(i as f32 / 20.0, j as f32 / 20.0);
            let uv = unit_to_sub_uvs(uv, res);
            let rm = multiscattering_lut_r_mu(&a, uv, res);
            worst = worst.max((multiscattering_lut_uv(&a, rm.x, rm.y, res) - uv).abs().max_element());
        }
    }
    println!("multiscattering LUT uv round trip: worst error {worst:.2e}");
    assert!(worst < 1e-5);

    // Sky view, on the ground, in the air and from orbit.
    let res = Vec2::new(400.0, 200.0);
    for h in [0.0f32, 2.0, 1.5e3, 5e4, 1e5, 3e5, 4e7] {
        let r = a.bottom_radius + h;
        let mut worst: f32 = 0.0;
        let mut worst_zen: f32 = 0.0;
        for j in 0..=40 {
            for i in 0..=40 {
                // Texel-centre uv, avoiding the horizon row itself (v = 0.5), where the mapping's
                // derivative is unbounded: a zenith error of 1 ulp (1e-7) is 1e-4 in v there.
                let uv = Vec2::new(i as f32 / 40.0, j as f32 / 40.0);
                if (uv.y - 0.5).abs() < 0.02 {
                    continue;
                }
                let uv = unit_to_sub_uvs(uv, res);
                let za = sky_view_lut_zenith_azimuth(&a, r, uv, res);
                let back = sky_view_lut_uv(&a, r, za.x, za.y, res);
                worst = worst.max((back - uv).abs().max_element());
                // zenith -> uv -> zenith
                let again = sky_view_lut_zenith_azimuth(&a, r, back, res);
                worst_zen = worst_zen.max((again.x - za.x).abs());
            }
        }
        println!("sky view uv round trip at h = {h:>9.0} m: uv error {worst:.2e}, zenith error {worst_zen:.2e} rad");
        assert!(worst < 1e-5 && worst_zen < 1e-4, "h {h}: {worst} {worst_zen}");
    }
    // Direction conversions.
    for (z, az) in [(0.3f32, 1.0f32), (1.6, -2.5), (3.0, 0.0), (2.0, 3.0)] {
        let d = zenith_azimuth_to_dir(z, az);
        assert!((d.length() - 1.0).abs() < 1e-6);
        let back = dir_to_zenith_azimuth(d);
        assert!((back - Vec2::new(z, az)).abs().max_element() < 2e-6, "{back:?}");
    }
    // The horizon is at pi/2 on the ground and dips below with height.
    assert!((horizon_zenith(&a, a.bottom_radius) - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
    assert!(horizon_zenith(&a, a.bottom_radius + 1e5) > horizon_zenith(&a, a.bottom_radius + 1e3));
}

#[test]
fn airless_planet_is_transparent_and_finite() {
    let a = Atmosphere::none(1.737e6);
    for r in [a.bottom_radius, a.bottom_radius * 1.5, a.bottom_radius * 10.0] {
        for mu in [-1.0f32, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0] {
            let t = transmittance_to_top(&a, r, mu, 32);
            assert_eq!(t, Vec3::ONE, "r {r} mu {mu}");
            assert_eq!(ray_optical_depth(&a, r, mu, 32), Vec3::ZERO);
            let uv = transmittance_lut_uv(&a, r, mu);
            assert!(uv.is_finite(), "{uv:?}");
        }
    }
    for h in [0.0f32, 10.0, 1e5] {
        assert_eq!(extinction_at(&a, h), Vec3::ZERO);
        assert_eq!(scattering_at(&a, h), Vec3::ZERO);
        assert_eq!(scattering_phase_at(&a, h, 0.3), Vec3::ZERO);
        assert_eq!(absorption_at(&a, h), Vec3::ZERO);
    }
    let uv = Vec2::new(0.3, 0.7);
    assert!(transmittance_lut_r_mu(&a, uv).is_finite());
    let psi = multiscattering_psi(&a, a.bottom_radius, 0.5, 8, 8, 8);
    assert!(psi.is_finite(), "{psi:?}");
    // psi is multiplied by the local scattering coefficient, which is 0: no multiple scattering.
    assert_eq!(psi * scattering_at(&a, 0.0), Vec3::ZERO);
    let res = Vec2::new(32.0, 32.0);
    assert!(multiscattering_lut_uv(&a, a.bottom_radius, 0.2, res).is_finite());
    assert!(sky_view_lut_uv(&a, a.bottom_radius, 1.0, 0.5, Vec2::new(400.0, 200.0)).is_finite());
    assert!(sky_view_lut_zenith_azimuth(&a, a.bottom_radius, Vec2::new(0.4, 0.6), Vec2::new(400.0, 200.0)).is_finite());
}

#[test]
fn orbital_viewer_intersections_and_transmittance() {
    let a = earth();
    let r = a.bottom_radius + 1.0e6; // 1000 km up
    // Looking straight down: enters the atmosphere after r - top, hits the ground after r - bottom.
    let s = ray_segment(&a, r, -1.0);
    assert!((s.start - (r - a.top_radius)).abs() < 1.0, "{s:?}");
    assert!((s.end - (r - a.bottom_radius)).abs() < 1.0, "{s:?}");
    let hits = ray_sphere_intersect(r, -1.0, a.top_radius);
    assert!((hits.x - (r - a.top_radius)).abs() < 1.0 && (hits.y - (r + a.top_radius)).abs() < 1.0, "{hits:?}");
    // Looking away: no segment, transmittance 1.
    let away = ray_segment(&a, r, 0.3);
    assert_eq!(away, RaySegment { start: 0.0, end: 0.0 });
    assert_eq!(transmittance_to_top(&a, r, 0.3, 64), Vec3::ONE);
    // Sideways ray that misses the atmosphere: mu such that the closest approach is above top.
    // Closest approach r sqrt(1 - mu^2) for a ray going slightly downwards.
    let miss_mu = -(1.0 - ((a.top_radius * 1.01) / r).powi(2)).max(0.0).sqrt();
    let miss = ray_segment(&a, r, miss_mu);
    assert_eq!((miss.start, miss.end), (0.0, 0.0), "{miss:?}");
    assert_eq!(transmittance_to_top(&a, r, miss_mu, 64), Vec3::ONE);
    // Grazing ray whose closest approach is 10 km above the ground: passes the whole atmosphere
    // tangentially, so it is attenuated (but does not touch the ground).
    let graze_mu = -(1.0 - ((a.bottom_radius + 10_000.0) / r).powi(2)).sqrt();
    assert!(!ray_intersects_ground(&a, r, graze_mu));
    let graze = ray_segment(&a, r, graze_mu);
    assert!(graze.end > graze.start);
    let t = transmittance_to_top(&a, r, graze_mu, 2048);
    println!("orbit (1000 km), ray grazing 10 km above the ground: segment {graze:?}, T = {t:?}");
    assert!(t.max_element() < 1.0 && t.min_element() >= 0.0 && t.is_finite());
    // Compare with the f64 integrator (it needs the viewer in the shell; start at the entry point).
    let rf = Ref::new(&a);
    let entry = graze.start;
    let r_entry = local_radius(r, graze_mu, entry);
    let mu_entry = (r * graze_mu + entry) / r_entry;
    let od = rf.optical_depth(r_entry as f64, mu_entry as f64);
    let got = ray_optical_depth(&a, r, graze_mu, 4096);
    for c in 0..3 {
        assert!(rel(got[c] as f64, od[c]) < 2e-2, "channel {c}: {} vs {}", got[c], od[c]);
    }
    // A ray that hits the ground from orbit ends at the ground.
    let down = ray_optical_depth(&a, r, -1.0, 512);
    let zenith_od = ray_optical_depth(&a, a.top_radius - 1.0, -1.0, 512);
    for c in 0..3 {
        assert!(rel(down[c] as f64, zenith_od[c] as f64) < 2e-3, "{down:?} {zenith_od:?}");
    }
    // Brute-force the viewer-outside LUT clamp: uv is finite and r is clamped.
    assert!(transmittance_lut_uv(&a, r, -0.9).is_finite());
}

#[test]
fn ray_sphere_and_boundary_distances() {
    let a = earth();
    // From the ground, zenith: 100 km to the top; downward, no distance to the ground.
    assert!((distance_to_top_atmosphere_boundary(&a, a.bottom_radius, 1.0) - 100_000.0).abs() < 2.0);
    assert!((distance_to_bottom_atmosphere_boundary(&a, a.bottom_radius + 5000.0, -1.0) - 5000.0).abs() < 2.0);
    // Horizontal from the ground: sqrt(top^2 - bottom^2).
    let want = ((a.top_radius as f64).powi(2) - (a.bottom_radius as f64).powi(2)).sqrt();
    assert!((distance_to_top_atmosphere_boundary(&a, a.bottom_radius, 0.0) as f64 - want).abs() < 200.0);
    assert!(!ray_intersects_ground(&a, a.bottom_radius, 0.0));
    assert!(ray_intersects_ground(&a, a.bottom_radius + 10.0, -0.01));
    assert!(!ray_intersects_ground(&a, a.bottom_radius + 10.0, 0.5));
    let behind = ray_sphere_intersect(1e7, 1.0, 6e6);
    assert!((behind - Vec2::new(-1.6e7, -4e6)).abs().max_element() < 1.0, "{behind:?}");
    assert_eq!(ray_sphere_intersect(1e7, 0.0, 6e6), Vec2::splat(-1.0));
    assert!((local_radius(6.36e6, 0.0, 1e5) - (6.36e6f32.powi(2) + 1e10).sqrt()).abs() < 2.0);
}

#[test]
fn phase_functions_are_normalised() {
    // Integral over the sphere is 2 pi * integral over cos in [-1, 1].
    let n = 20_000;
    let integrate = |f: &dyn Fn(f32) -> f32| -> f64 {
        let mut s = 0.0;
        for i in 0..n {
            let c = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
            s += f(c as f32) as f64;
        }
        s * 2.0 / n as f64 * 2.0 * PI
    };
    let ray = integrate(&rayleigh_phase);
    let iso = integrate(&|_| isotropic_phase());
    let mie0 = integrate(&|c| mie_phase(0.0, c));
    let mie8 = integrate(&|c| mie_phase(0.8, c));
    let mie_back = integrate(&|c| mie_phase(-0.5, c));
    println!("phase integrals: rayleigh {ray:.6} isotropic {iso:.6} mie g=0 {mie0:.6} g=0.8 {mie8:.6} g=-0.5 {mie_back:.6}");
    for v in [ray, iso, mie0, mie8, mie_back] {
        assert!((v - 1.0).abs() < 2e-4, "{v}");
    }
    assert!(mie_phase(0.8, 1.0) > mie_phase(0.8, -1.0) * 100.0, "forward scattering for g > 0");
    assert!(mie_phase(-0.5, -1.0) > mie_phase(-0.5, 1.0));
    assert!((rayleigh_phase(0.3) - rayleigh_phase(-0.3)).abs() < 1e-9);
}

#[test]
fn densities_and_coefficients() {
    let a = earth();
    assert_eq!(rayleigh_density(&a, 0.0), 1.0);
    assert!((rayleigh_density(&a, 8_000.0) - (-1.0f32).exp()).abs() < 1e-6);
    assert_eq!(rayleigh_density(&a, 100_001.0), 0.0, "zero above the top");
    assert_eq!(rayleigh_density(&a, -50.0), 1.0, "below the ground is the ground");
    assert_eq!(absorber_density(&a, 25_000.0), 1.0);
    assert_eq!(absorber_density(&a, 10_000.0), 0.0);
    assert!((absorber_density(&a, 17_500.0) - 0.5).abs() < 1e-6);
    // Extinction = scattering + absorption; the Earth Mie term has single-scattering albedo 0.9.
    let h = 3_000.0;
    assert!(((extinction_at(&a, h) - scattering_at(&a, h) - absorption_at(&a, h)).abs()).max_element() < 1e-12);
    let m = a.mie_scattering.x / (a.mie_scattering.x + a.mie_absorption.x);
    assert!((m - 0.9).abs() < 1e-3);
}

#[test]
fn mars_like_atmosphere_is_thin_dusty_and_finite() {
    let a = Atmosphere::mars();
    let z = ray_optical_depth(&a, a.bottom_radius, 1.0, 512);
    let e = ray_optical_depth(&earth(), earth().bottom_radius, 1.0, 512);
    println!("zenith optical depth: Mars {z:?}, Earth {e:?}");
    assert!(z.is_finite() && z.min_element() > 0.0);
    // Dusty: red scatters least (dust is bluish-grey here per Table 1: blue extinction is lowest
    // in absorption terms), so just check the dust dominates the Rayleigh part.
    let dust_only = a.mie_scattering.x + a.mie_absorption.x;
    assert!(dust_only > 50.0 * a.rayleigh_scattering.x);
    let uv = transmittance_lut_uv(&a, a.bottom_radius + 3_000.0, 0.2);
    assert!(uv.is_finite());
}

#[test]
fn multiscattering_is_finite_non_negative_and_of_hillaires_order() {
    let a = earth();
    println!("psi_ms (rgb) for Earth, dirs 64, steps 20, sun steps 40:");
    let mut max_psi: f32 = 0.0;
    let mut checked = 0;
    for h in [0.0f32, 1_000.0, 10_000.0, 50_000.0, 99_000.0] {
        for mu in [-0.1f32, 0.0, 0.2, 0.6, 1.0] {
            let r = a.bottom_radius + h;
            let psi = multiscattering_psi(&a, r, mu, 64, 20, 40);
            if mu == 0.6 || h == 0.0 {
                println!("  h {h:>8.0} m mu_sun {mu:>5.1}: psi {psi:?}");
            }
            assert!(psi.is_finite() && psi.min_element() >= 0.0, "{h} {mu}: {psi:?}");
            max_psi = max_psi.max(psi.max_element());
            checked += 1;
        }
    }
    println!("{checked} points, max psi_ms {max_psi:.4}");
    // Hillaire's multiple-scattering factor is a fraction of the single-scattered sun radiance:
    // the sky's second-and-higher orders are around 10 % to a few times 10 % of single scattering,
    // and psi * beta_scatter stays well under the sun's illuminance. Order of magnitude only.
    let psi = multiscattering_psi(&a, a.bottom_radius, 0.6, 64, 20, 40);
    assert!(psi.max_element() > 0.01 && psi.max_element() < 5.0, "{psi:?}");
    // More samples change it little (convergence of the reference path).
    let fine = multiscattering_psi(&a, a.bottom_radius, 0.6, 256, 40, 80);
    println!("psi at the ground, mu_sun 0.6: 64/20/40 {psi:?} vs 256/40/80 {fine:?}");
    for c in 0..3 {
        assert!(rel(psi[c] as f64, fine[c] as f64) < 0.05, "{psi:?} {fine:?}");
    }
    // F_ms < 1: the series converges. Sun below the horizon at the ground: only ground light, 0.
    let night = multiscattering_psi(&a, a.bottom_radius, -0.5, 64, 20, 40);
    assert!(night.max_element() < 1e-3, "{night:?}");
}

#[test]
fn multiscattering_sample_energy_is_bounded() {
    // f_ms is the fraction of light scattered again: each direction's value is in [0, 1].
    let a = earth();
    let light = Vec3::new(0.0, 0.5, -(0.75f32).sqrt());
    for n in 0..32 {
        let d = uv_to_sphere(s2_sequence(n));
        assert!((d.length() - 1.0).abs() < 1e-5);
        let s = multiscattering_dir(&a, a.bottom_radius + 100.0, light, d, 20, 20);
        assert!(s.f_ms.min_element() >= 0.0 && s.f_ms.max_element() <= 1.0, "{s:?}");
        assert!(s.l_2.min_element() >= 0.0 && s.l_2.is_finite(), "{s:?}");
    }
}
