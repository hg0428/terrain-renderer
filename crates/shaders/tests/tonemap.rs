//! CPU tests of the tonemap mirror: contract (range, black, monotonic), reference values
//! worked by hand from the source formulas, the sRGB transfer function.

use glam::Vec3;
use shaders::color::tonemap::*;

/// Log-spaced scalars over [1e-4, 1e4], plus exact 0.
fn sweep(n: usize) -> Vec<f32> {
    let mut v = vec![0.0];
    for i in 0..n {
        let t = i as f64 / (n - 1) as f64;
        v.push(10f64.powf(-4.0 + 8.0 * t) as f32);
    }
    v
}

fn close(a: Vec3, b: Vec3, tol: f32) -> bool {
    (a - b).abs().max_element() <= tol
}

#[test]
fn black_maps_to_black() {
    for op in Operator::ALL {
        let out = op.apply(Vec3::ZERO);
        assert!(out.abs().max_element() <= 1e-6, "{op:?}: {out}");
    }
}

#[test]
fn outputs_are_finite_and_in_unit_range() {
    // Colours: greys, primaries, secondaries and a dense mix, at every scale.
    let dirs = [
        Vec3::ONE,
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.5, 0.1),
        Vec3::new(0.05, 0.3, 1.0),
    ];
    for op in Operator::ALL {
        for &s in &sweep(400) {
            for d in dirs {
                let out = op.apply(d * s);
                assert!(out.is_finite(), "{op:?} {d} x {s}: {out}");
                assert!(out.min_element() >= 0.0 && out.max_element() <= 1.0, "{op:?} {d} x {s}: {out}");
            }
        }
    }
}

/// Non-decreasing luminance of the output as the input is scaled up, for fixed colours.
/// Slack 1e-4 absolute: the saturated colours of AgX (outset matrix with negative lobes, once
/// one channel clips) lose up to ~4e-6 of luminance near white as the others keep rising. That is
/// the operator's behaviour, not rounding; the grey axis is held to strict per-channel
/// monotonicity in the next test.
#[test]
fn output_luminance_is_monotonic_in_input_scale() {
    let dirs = [Vec3::ONE, Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.0, 0.5, 0.1), Vec3::new(0.2, 0.6, 1.0)];
    for op in Operator::ALL {
        for d in dirs {
            let mut prev = -1.0_f32;
            for &s in &sweep(4000) {
                let l = luminance_rec709(op.apply(d * s));
                assert!(l >= prev - 1e-4, "{op:?} {d}: luminance fell from {prev} to {l} at scale {s}");
                prev = l;
            }
        }
    }
}

#[test]
fn greys_stay_grey_and_are_monotonic_per_channel() {
    // Neutral axis: all operators keep R = G = B (to rounding) and rise with the input.
    for op in Operator::ALL {
        let mut prev = Vec3::splat(-1.0);
        for &s in &sweep(2000) {
            let out = op.apply(Vec3::splat(s));
            // Matrix rows sum to 1 only to ~1e-5 (the ACES and AgX matrices are rounded), so
            // grey in is grey out only to that.
            assert!((out.max_element() - out.min_element()).abs() < 2e-3, "{op:?} grey {s}: {out}");
            assert!(out.min_element() >= prev.min_element() - 1e-6, "{op:?} grey fell at {s}: {prev} -> {out}");
            prev = out;
        }
    }
}

// --- Reference values: computed by hand from the source formulas, to 4+ digits ---

#[test]
fn reinhard_luminance_reference() {
    // Grey g: L = g, out = g / (1 + g). 1.0 -> 0.5; 0.18 -> 0.15254.
    assert!(close(tonemap_reinhard_luminance(Vec3::ONE), Vec3::splat(0.5), 1e-6));
    assert!(close(tonemap_reinhard_luminance(Vec3::splat(0.18)), Vec3::splat(0.152542), 1e-6));
    // (1, 0, 0): L = 0.2126, scale 1 / 1.2126 = 0.824674.
    assert!(close(tonemap_reinhard_luminance(Vec3::X), Vec3::new(0.824674, 0.0, 0.0), 1e-5));
    // (4, 0, 0): L = 0.8504, scale 1/1.8504 = 0.540424, channel 2.1617 -> saturated to 1.
    assert_eq!(tonemap_reinhard_luminance(Vec3::new(4.0, 0.0, 0.0)), Vec3::X);
}

#[test]
fn khronos_neutral_reference() {
    // Below 0.08: offset = x - 6.25 x^2. x = 0.04 -> 0.04 - 0.01 = 0.03, so out = 0.04 - 0.03.
    assert!(close(tonemap_khronos_pbr_neutral(Vec3::splat(0.04)), Vec3::splat(0.01), 1e-6));
    // Mid range: offset 0.04 is subtracted and nothing else (peak 0.5 - 0.04 < 0.76).
    assert!(close(tonemap_khronos_pbr_neutral(Vec3::splat(0.5)), Vec3::splat(0.46), 1e-6));
    // Grey 1.0: offset colour 0.96, new_peak = 1 - 0.0576 / (0.96 + 0.24 - 0.76) = 0.869091;
    // all channels equal the peak, so the result is new_peak.
    assert!(close(tonemap_khronos_pbr_neutral(Vec3::ONE), Vec3::splat(0.869091), 1e-5));
    // Asymptote: very large input -> 1 from below.
    let big = tonemap_khronos_pbr_neutral(Vec3::splat(1e4));
    assert!(big.min_element() > 0.999 && big.max_element() <= 1.0);
}

#[test]
fn somewhat_boring_reference() {
    // Grey 1: chroma 0 -> bt = 0, desat = 0, so out = tm0 * 0.97 = (1 - e^-1) * 0.97 = 0.613157.
    let e = (1.0 - (-1.0_f32).exp()) * 0.97;
    assert!((e - 0.613157).abs() < 1e-5);
    assert!(close(tonemap_somewhat_boring_display_transform(Vec3::ONE), Vec3::splat(e), 1e-6));
    // Grey 0.18: (1 - e^-0.18) * 0.97 = 0.164730 * 0.97 = 0.159788.
    let g = (1.0 - (-0.18_f32).exp()) * 0.97;
    assert!(close(tonemap_somewhat_boring_display_transform(Vec3::splat(0.18)), Vec3::splat(g), 1e-6));
    assert!((g - 0.159788).abs() < 1e-5);
}

#[test]
fn aces_fitted_reference() {
    // Grey 0.18 through the fit: input matrix rows sum to 1.00000 -> c ~ 0.18, so
    // a = 0.18 (0.2045786) - 0.000090537 = 0.036736; b = 0.18 (0.983729 * 0.18 + 0.432951) + 0.238081
    // = 0.18 * 0.610023 + 0.238081 = 0.347885; f = 0.105600; output rows sum to ~1.0. Known
    // value of this fit for 0.18 is about 0.1056 per channel.
    let out = tonemap_aces_fitted(Vec3::splat(0.18));
    assert!(close(out, Vec3::splat(0.1056), 1.5e-3), "{out}");
    // Bright grey saturates to ~1: the fit tends to 1 / 0.983729 above 1 then clamps.
    assert!(close(tonemap_aces_fitted(Vec3::splat(1e4)), Vec3::ONE, 1e-6));
}

#[test]
fn agx_reference() {
    // Middle grey 0.18 sits at EV 0 -> normalised (0 - min_ev) / (max_ev - min_ev) = 12.47393 / 16.499999
    // = 0.756, the sigmoid there is ~0.5 and the 2.2 power takes it to about 0.2 display-linear.
    let out = tonemap_agx(Vec3::splat(0.18));
    assert!(out.min_element() > 0.15 && out.max_element() < 0.3, "{out}");
    // Far above the top of the EV range -> white (sigmoid(1) = 0.99858 before the 2.2 power).
    assert!(tonemap_agx(Vec3::splat(1e4)).min_element() > 0.99);
    // Far below the bottom -> black.
    assert!(tonemap_agx(Vec3::splat(1e-6)).max_element() < 1e-4);
}

// --- Luminance and sRGB ---

#[test]
fn luminance_weights() {
    assert_eq!(luminance_rec709(Vec3::X), 0.2126);
    assert_eq!(luminance_rec709(Vec3::Y), 0.7152);
    assert_eq!(luminance_rec709(Vec3::Z), 0.0722);
    assert!((luminance_rec709(Vec3::ONE) - 1.0).abs() < 1e-6);
}

#[test]
fn srgb_known_values() {
    assert_eq!(srgb_encode(Vec3::ZERO), Vec3::ZERO);
    assert!(close(srgb_encode(Vec3::ONE), Vec3::ONE, 1e-6));
    // Linear segment: 0.003 * 12.92 = 0.03876.
    assert!(close(srgb_encode(Vec3::splat(0.003)), Vec3::splat(0.03876), 1e-6));
    // 0.5 sRGB-encoded <-> 0.214041 linear (standard value).
    assert!(close(srgb_decode(Vec3::splat(0.5)), Vec3::splat(0.214041), 1e-5));
    assert!(close(srgb_encode(Vec3::splat(0.214041)), Vec3::splat(0.5), 1e-5));
    // Out-of-range input is clamped.
    // (1.055 - 0.055 rounds to 0.99999994 in f32, so 1.0 encodes within one ulp of 1.)
    assert!(close(srgb_encode(Vec3::new(-1.0, 2.0, 0.0)), Vec3::new(0.0, 1.0, 0.0), 1.2e-7));
}

#[test]
fn srgb_round_trips_every_8_bit_code() {
    for code in 0..=255u32 {
        let e = code as f32 / 255.0;
        let back = srgb_encode(srgb_decode(Vec3::splat(e))).x * 255.0;
        assert_eq!(back.round() as u32, code, "code {code}: {back}");
        assert!((back - code as f32).abs() < 1e-3, "code {code}: {back}");
    }
}

#[test]
fn srgb_round_trips_in_float_and_is_continuous_at_the_knee() {
    for &s in sweep(2000).iter().filter(|s| **s <= 1.0) {
        let back = srgb_decode(srgb_encode(Vec3::splat(s))).x;
        assert!((back - s).abs() <= 2e-6 + 2e-6 * s, "{s} -> {back}");
    }
    let below = srgb_encode(Vec3::splat(0.0031308)).x;
    let above = srgb_encode(Vec3::splat(0.0031309)).x;
    assert!((above - below).abs() < 2e-4, "{below} {above}");
}
