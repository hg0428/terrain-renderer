//! CPU-only physics checks of the `shaders::pbr::microfacet` mirror (MaterialX's BSDF math):
//! GGX normalisation, the analytic directional-albedo fit against numerical integration,
//! white furnace for compensated GGX and EON, reciprocity, and Fresnel against the textbook
//! formulas. The GPU-vs-mirror comparison is in `tools/conformance/tests/microfacet.rs`.
//!
//! Run with `-- --nocapture` to see the measured numbers. The bounds asserted are set from
//! those measurements, so each is a regression guard on the port, not a claim about MaterialX.

use glam::{Vec2, Vec3};
use shaders::compose::{Library, Link, link};
use shaders::pbr::brdf;
use shaders::pbr::microfacet::*;
use std::f64::consts::{FRAC_PI_2, PI};

// ---------------------------------------------------------------------------------------------
// Quadrature
// ---------------------------------------------------------------------------------------------

/// Integrates `eval(l_z, h, v_dot_h)` (returning the integrand already multiplied by cos theta_l,
/// as two independent channels) over the light hemisphere for a view at cosine `cv`, azimuth 0,
/// n = +z. Same scheme as `tests/brdf.rs`: over the half vector `h` (d omega_l = 4 (v.h) d
/// omega_h) with `theta = atan(alpha tan w)`, w uniform, so cells concentrate in a lobe of
/// width alpha (Jacobian included). The azimuth is integrated over [0, pi] and doubled (the
/// view lies in the xz plane and the integrands are symmetric in phi -> -phi).
fn integrate_h(alpha: f64, cv: f64, eval: impl Fn(f64, Vec3, f64) -> [f64; 2]) -> [f64; 2] {
    integrate_h_n(alpha, cv, 2048, 128, eval)
}

fn integrate_h_n(alpha: f64, cv: f64, n_w: usize, n_phi: usize, eval: impl Fn(f64, Vec3, f64) -> [f64; 2]) -> [f64; 2] {
    let sv = (1.0 - cv * cv).max(0.0).sqrt();
    let mut sum = [0.0f64; 2];
    for i in 0..n_w {
        let w = (i as f64 + 0.5) / n_w as f64 * FRAC_PI_2;
        let tw = w.tan();
        let theta = (alpha * tw).atan();
        let dtheta_dw = alpha / (w.cos() * w.cos()) / (1.0 + alpha * alpha * tw * tw);
        let (st, ct) = theta.sin_cos();
        for j in 0..n_phi {
            let phi = (j as f64 + 0.5) / n_phi as f64 * PI;
            let (hx, hy) = (st * phi.cos(), st * phi.sin());
            let vh = sv * hx + cv * ct;
            if vh <= 0.0 {
                continue;
            }
            let lz = 2.0 * vh * ct - cv;
            if lz <= 0.0 {
                continue;
            }
            let weight = 2.0 * 4.0 * vh * st * dtheta_dw * (FRAC_PI_2 / n_w as f64) * (PI / n_phi as f64);
            let r = eval(lz, Vec3::new(hx as f32, hy as f32, ct as f32), vh);
            sum[0] += r[0] * weight;
            sum[1] += r[1] * weight;
        }
    }
    sum
}

/// Integral of `eval(n_dot_l, l_dot_v)` (the BRDF times pi, without the cosine) times cos over
/// the hemisphere, divided by pi: the directional albedo of a BRDF `eval / pi`. Midpoint rule in
/// (cos theta_l, phi); smooth except for the kink at s = 0 of Oren-Nayar.
fn integrate_l(cv: f64, eval: impl Fn(f32, f32) -> f64) -> f64 {
    let (n_mu, n_phi) = (1024usize, 512usize);
    let sv = (1.0 - cv * cv).max(0.0).sqrt();
    let mut sum = 0.0f64;
    for i in 0..n_mu {
        let mu = (i as f64 + 0.5) / n_mu as f64;
        let sl = (1.0 - mu * mu).sqrt();
        for j in 0..n_phi {
            let phi = (j as f64 + 0.5) / n_phi as f64 * PI;
            let ldotv = sl * phi.cos() * sv + mu * cv;
            sum += eval(mu as f32, ldotv as f32) * mu;
        }
    }
    // dmu * dphi, phi doubled, over pi.
    sum * (1.0 / n_mu as f64) * (PI / n_phi as f64) * 2.0 / PI
}

const MUS: [f32; 11] = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85, 0.95, 1.0];
const ALPHAS: [f32; 8] = [0.01, 0.0625, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0];

/// Single-scatter GGX albedo split into (1 - Fc) and Fc weighted parts, Fc = (1 - v.h)^5,
/// by integration: `(A, B)` such that albedo = F0 A + F90 B.
fn ggx_albedo_ab(cv: f32, alpha: f32) -> [f64; 2] {
    ggx_albedo_ab_n(cv, alpha, 2048, 128)
}

fn ggx_albedo_ab_n(cv: f32, alpha: f32, n_w: usize, n_phi: usize) -> [f64; 2] {
    integrate_h_n(alpha as f64, cv as f64, n_w, n_phi, |lz, h, vh| {
        let d = mx_ggx_ndf(h, Vec2::splat(alpha)) as f64;
        let g2 = mx_ggx_smith_g2(lz as f32, cv, alpha) as f64;
        let f = d * g2 / (4.0 * lz * cv as f64) * lz;
        let fc = (1.0 - vh).powi(5);
        [f * (1.0 - fc), f * fc]
    })
}

// ---------------------------------------------------------------------------------------------
// (a) GGX
// ---------------------------------------------------------------------------------------------

/// (a) The integral of D(h) (n.h) over the hemisphere of h is 1, isotropic and anisotropic.
#[test]
fn ggx_ndf_is_normalised() {
    let mut worst = 0.0f64;
    for alpha in [0.005f32, 0.01, 0.0625, 0.25, 0.5, 1.0] {
        let n = 1_000_000;
        let mut sum = 0.0f64;
        for i in 0..n {
            let theta = (i as f64 + 0.5) / n as f64 * FRAC_PI_2;
            let (s, c) = theta.sin_cos();
            sum += mx_ggx_ndf(Vec3::new(s as f32, 0.0, c as f32), Vec2::splat(alpha)) as f64 * c * s;
        }
        let integral = sum * (FRAC_PI_2 / n as f64) * 2.0 * PI;
        println!("GGX NDF normalisation, alpha {alpha:.4}: {integral:.6}");
        worst = worst.max((integral - 1.0).abs());
    }
    // Anisotropic: 2-D integral, theta mapped through the larger alpha.
    let mut worst_aniso = 0.0f64;
    for (ax, ay) in [(0.1f32, 0.5f32), (0.5, 0.1), (0.05, 0.9), (0.3, 0.3)] {
        let amax = ax.max(ay) as f64;
        let (n_w, n_phi) = (4096usize, 1440usize);
        let mut sum = 0.0f64;
        for i in 0..n_w {
            let w = (i as f64 + 0.5) / n_w as f64 * FRAC_PI_2;
            let tw = w.tan();
            let theta = (amax * tw).atan();
            let dtheta_dw = amax / (w.cos() * w.cos()) / (1.0 + amax * amax * tw * tw);
            let (st, ct) = theta.sin_cos();
            for j in 0..n_phi {
                let phi = (j as f64 + 0.5) / n_phi as f64 * 2.0 * PI;
                let h = Vec3::new((st * phi.cos()) as f32, (st * phi.sin()) as f32, ct as f32);
                sum += mx_ggx_ndf(h, Vec2::new(ax, ay)) as f64 * ct * st * dtheta_dw * (FRAC_PI_2 / n_w as f64) * (2.0 * PI / n_phi as f64);
            }
        }
        println!("GGX NDF normalisation, alpha ({ax}, {ay}): {sum:.6}");
        worst_aniso = worst_aniso.max((sum - 1.0).abs());
    }
    println!("max |integral - 1|: isotropic {worst:.2e}, anisotropic {worst_aniso:.2e}");
    assert!(worst < 5e-4, "{worst}");
    assert!(worst_aniso < 5e-4, "{worst_aniso}");
}

/// The isotropic NDF and G2 / (4 n.l n.v) agree with the Bevy terms in `brdf` (a different
/// formulation of the same GGX / height-correlated Smith).
#[test]
fn matches_the_bevy_formulation() {
    let (mut worst_d, mut worst_v) = (0.0f32, 0.0f32);
    for alpha in [0.0079f32, 0.05, 0.25, 1.0] {
        for nh in [0.3f32, 0.8, 0.99, 1.0] {
            let sh = (1.0 - nh * nh).sqrt();
            let a = mx_ggx_ndf(Vec3::new(sh, 0.0, nh), Vec2::splat(alpha));
            let b = brdf::d_ggx(alpha, nh);
            worst_d = worst_d.max((a - b).abs() / b);
        }
        for nv in [0.05f32, 0.4, 1.0] {
            for nl in [0.05f32, 0.5, 0.9] {
                let a = mx_ggx_smith_g2(nl, nv, alpha) / (4.0 * nl * nv);
                let b = brdf::v_smith_ggx_correlated(alpha, nv, nl);
                worst_v = worst_v.max((a - b).abs() / b);
            }
        }
    }
    println!("max relative difference to Bevy: D {worst_d:.2e}, G2/(4 nl nv) vs V {worst_v:.2e}");
    assert!(worst_d < 2e-4 && worst_v < 2e-5, "{worst_d} {worst_v}");
}

#[test]
fn smith_and_roughness_helpers() {
    // G1(1) = 1 for any alpha; G2 <= min(G1, G1) <= 1; G2 = G1(l) G1(v) / (G1(l) + G1(v) - G1(l) G1(v))
    // is the height-correlated form, so G2 >= G1(l) G1(v) (uncorrelated) everywhere.
    for alpha in [0.05f32, 0.3, 1.0] {
        assert!((mx_ggx_smith_g1(1.0, alpha) - 1.0).abs() < 1e-6);
        for nl in [0.1f32, 0.5, 0.9] {
            for nv in [0.1f32, 0.5, 0.9] {
                let g2 = mx_ggx_smith_g2(nl, nv, alpha);
                let (g1l, g1v) = (mx_ggx_smith_g1(nl, alpha), mx_ggx_smith_g1(nv, alpha));
                assert!(g2 <= g1l.min(g1v) * (1.0 + 1e-5) && g2 >= g1l * g1v * (1.0 - 1e-5), "{alpha} {nl} {nv}: {g2} {g1l} {g1v}");
                // Height-correlated Smith, closed form: 1 / (1 + L(l) + L(v)) with L = G1^-1 / 2 - 1/2.
                let exact = 1.0 / (1.0 / g1l + 1.0 / g1v - 1.0);
                assert!((g2 - exact).abs() < 2e-5, "{g2} {exact}");
            }
        }
    }
    // alpha = roughness^2; anisotropy keeps the product, clamps at 0.98, and 0 is isotropic.
    let a = mx_roughness_anisotropy(0.5, 0.0);
    assert_eq!(a, Vec2::splat(0.25));
    let b = mx_roughness_anisotropy(0.5, 0.6);
    assert!((b.x * b.y - 0.0625).abs() < 1e-6 && b.x > b.y, "{b}");
    assert!((mx_average_alpha(b) - 0.25).abs() < 1e-6);
    assert_eq!(mx_roughness_anisotropy(0.5, 5.0), mx_roughness_anisotropy(0.5, 0.98));
    assert_eq!(mx_roughness_anisotropy(0.0, 0.0), Vec2::splat(MX_FLOAT_EPS));
    assert_eq!(mx_roughness_anisotropy(1.0, 0.9).x, 1.0, "x is capped at 1");
    assert_eq!(mx_roughness_dual(Vec2::new(0.5, -1.0)), Vec2::splat(0.25));
    assert!(mx_roughness_dual(Vec2::new(0.5, 0.2)).abs_diff_eq(Vec2::new(0.25, 0.04), 1e-7));
}

// ---------------------------------------------------------------------------------------------
// (b) Analytic directional albedo against numerical integration
// ---------------------------------------------------------------------------------------------

/// (b) The rational fit against integration of single-scatter GGX (D, height-correlated G2), over a
/// grid of n.v and alpha. The fit has two outputs, A (weights F0) and B (weights F90).
#[test]
fn ggx_albedo_fit_matches_numerical_integration() {
    // Quadrature self-check: alpha = 1, n.v = 1 has the closed form 1 - ln 2 for A + B (F = 1).
    let [a, b] = ggx_albedo_ab(1.0, 1.0);
    println!("quadrature check, alpha 1, n.v 1: A+B = {:.5} (closed form {:.5})", a + b, 1.0 - 2f64.ln());
    assert!((a + b - (1.0 - 2f64.ln())).abs() < 1e-3);

    // The worst cell (alpha 0.01, n.v 0.1) is the narrowest lobe: check the quadrature converged.
    let coarse = ggx_albedo_ab(0.1, 0.01);
    let fine = ggx_albedo_ab_n(0.1, 0.01, 16384, 512);
    println!("quadrature convergence at (n.v 0.1, alpha 0.01): A {:.5} -> {:.5}, B {:.5} -> {:.5}", coarse[0], fine[0], coarse[1], fine[1]);
    assert!((coarse[0] - fine[0]).abs() < 2e-4 && (coarse[1] - fine[1]).abs() < 2e-4);

    let (mut max_a, mut max_b, mut max_ab, mut sq, mut count) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    let (mut max_ab_rough, mut max_a_rough, mut max_b_rough) = (0.0f64, 0.0f64, 0.0f64);
    let mut worst_at = (0.0, 0.0);
    println!("fit error (fit - integral) of A + B (F = 1), rows alpha, columns n.v {MUS:?}");
    for alpha in ALPHAS {
        let mut row = Vec::new();
        for mu in MUS {
            let [ia, ib] = ggx_albedo_ab(mu, alpha);
            let fit = mx_ggx_dir_albedo_ab(mu, alpha);
            let (ea, eb) = (fit.x as f64 - ia, fit.y as f64 - ib);
            let eab = ea + eb;
            if eab.abs() > max_ab {
                max_ab = eab.abs();
                worst_at = (mu, alpha);
            }
            max_a = max_a.max(ea.abs());
            max_b = max_b.max(eb.abs());
            if alpha >= 0.0625 {
                max_ab_rough = max_ab_rough.max(eab.abs());
                max_a_rough = max_a_rough.max(ea.abs());
                max_b_rough = max_b_rough.max(eb.abs());
            }
            sq += eab * eab;
            count += 1;
            row.push(format!("{eab:+.4}"));
        }
        println!("  {alpha:.4}: {}", row.join(" "));
    }
    let rms = (sq / count as f64).sqrt();
    println!("fit vs integral: max |dA| {max_a:.4}, max |dB| {max_b:.4}, max |d(A+B)| {max_ab:.4} at (n.v, alpha) = {worst_at:?}, RMS d(A+B) {rms:.4}");
    println!("restricted to alpha >= 0.0625 (roughness >= 0.25): max |dA| {max_a_rough:.4}, max |dB| {max_b_rough:.4}, max |d(A+B)| {max_ab_rough:.4}");
    // FINDING: the fit is worst for low roughness at grazing views (alpha 0.01: 6% of the albedo),
    // and within about 3% elsewhere. Pinned at the measurements (0.0643, 0.0214, 0.0637, 0.0145).
    assert!(max_a < 0.07 && max_b < 0.03 && max_ab < 0.07 && rms < 0.02, "{max_a} {max_b} {max_ab} {rms}");
    assert!(max_a_rough < 0.04 && max_b_rough < 0.02 && max_ab_rough < 0.04, "{max_a_rough} {max_b_rough} {max_ab_rough}");
}

/// Guards two shipped errors of MaterialX's dielectric albedo (F0 A + F90 B with F90 = 1): at index
/// near 1 it returned 0.15 of albedo that nothing reflected, and its Schlick shape put the raster's
/// smooth-dielectric highlight 6 % above Mitsuba (2 % high at normal incidence, 20 % low at 60
/// degrees, measured against the integral of the exact Fresnel). Compares
/// `mx_ggx_dir_albedo_fd` with that integral, and with the old form.
#[test]
fn dielectric_albedo_follows_the_fresnel_of_its_own_index() {
    let (mut worst, mut worst_old, mut rel, mut rel_old, mut rel_sum, mut rel_old_sum, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0);
    for ior in [1.0f32, 1.05, 1.2, 1.33, 1.5, 2.0] {
        let fd = mx_init_fresnel_dielectric(ior, 0.0, 0.0);
        for alpha in [0.04f32, 0.25, 0.6, 1.0] {
            for cv in [0.08f32, 0.2, 0.5, 0.9, 1.0] {
                let exact = integrate_h(alpha as f64, cv as f64, |lz, h, vh| {
                    let d = mx_ggx_ndf(h, Vec2::splat(alpha)) as f64;
                    let g2 = mx_ggx_smith_g2(lz as f32, cv, alpha) as f64;
                    [d * g2 / (4.0 * lz * cv as f64) * lz * mx_fresnel_dielectric(vh as f32, ior) as f64, 0.0]
                })[0];
                let fit = mx_ggx_dir_albedo_fd(cv, alpha, &fd).x as f64;
                let old = mx_ggx_dir_albedo(cv, alpha, Vec3::splat(mx_ior_to_f0(ior)), Vec3::splat(mx_dielectric_f90(ior))).x as f64;
                worst = worst.max((fit - exact).abs());
                worst_old = worst_old.max((old - exact).abs());
                // Relative error where a lobe is visible: real glass and water, not grazing.
                if ior >= 1.33 && cv >= 0.2 {
                    rel = rel.max((fit / exact - 1.0).abs());
                    rel_old = rel_old.max((old / exact - 1.0).abs());
                    rel_sum += (fit / exact - 1.0).abs();
                    rel_old_sum += (old / exact - 1.0).abs();
                    n += 1;
                }
            }
        }
    }
    println!("dielectric albedo vs the exact-Fresnel integral: worst absolute {worst:.4} (Schlick form {worst_old:.4}); index 1.33+, n.v 0.2+: relative worst {rel:.3} mean {:.4} (Schlick form {rel_old:.3}, {:.4})", rel_sum / n as f64, rel_old_sum / n as f64);
    // The absolute worst is at indices 1.0 to 1.2 and n.v 0.08 (a Fresnel that is steep there); 0.0457 measured.
    assert!(worst < 0.05 && worst < 0.5 * worst_old && rel < 0.06 && rel_sum < 0.25 * rel_old_sum, "{worst} {worst_old} {rel} {rel_sum} {rel_old_sum}");
}

// ---------------------------------------------------------------------------------------------
// (c) White furnace, compensated GGX
// ---------------------------------------------------------------------------------------------

/// Albedo of compensated GGX for the Fresnel model in `fd`: single-scatter D G2 / (4 n.l n.v) F
/// times `mx_ggx_energy_compensation`, integrated.
fn compensated_albedo(cv: f32, alpha: f32, fd: &MxFresnelData) -> f64 {
    let comp = mx_ggx_energy_compensation(cv, alpha, fd);
    let r = integrate_h(alpha as f64, cv as f64, |lz, h, vh| {
        let d = mx_ggx_ndf(h, Vec2::splat(alpha)) as f64;
        let g2 = mx_ggx_smith_g2(lz as f32, cv, alpha) as f64;
        let f = d * g2 / (4.0 * lz * cv as f64) * lz;
        [f * mx_compute_fresnel(vh as f32, fd).x as f64, 0.0]
    });
    r[0] * comp.x as f64
}

/// (c) With F = 1 the compensated albedo is (true single-scatter albedo) / (fitted albedo): it is
/// the fit error of (b) restated, so it can only be 1 as well as the fit is good.
#[test]
fn compensated_ggx_furnace() {
    let white = mx_init_fresnel_schlick(Vec3::ONE, Vec3::ONE, Vec3::ONE, 5.0, 0.0, 0.0);
    let (mut worst, mut worst_over, mut worst_rough) = (0.0f64, 0.0f64, 0.0f64);
    let mut worst_at = (0.0, 0.0);
    println!("compensated GGX albedo, F = 1, rows alpha, columns n.v {MUS:?}");
    for alpha in ALPHAS {
        let mut row = Vec::new();
        for mu in MUS {
            let e = compensated_albedo(mu, alpha, &white);
            if (e - 1.0).abs() > worst {
                worst = (e - 1.0).abs();
                worst_at = (mu, alpha);
            }
            worst_over = worst_over.max(e - 1.0);
            if alpha >= 0.0625 {
                worst_rough = worst_rough.max((e - 1.0).abs());
            }
            row.push(format!("{e:.4}"));
        }
        println!("  {alpha:.4}: {}", row.join(" "));
    }
    println!("worst |albedo - 1| = {worst:.4} at (n.v, alpha) = {worst_at:?}; max excess over 1: {worst_over:.4}");
    println!("restricted to alpha >= 0.0625: worst |albedo - 1| = {worst_rough:.4}");
    // Pinned at the measurements (0.0684 at alpha 0.01, n.v 0.1; 0.04 for alpha >= 0.0625).
    assert!(worst < 0.075 && worst_over < 0.075 && worst_rough < 0.04, "{worst} {worst_over} {worst_rough}");

    // Real Fresnel: a dielectric (ior 1.5) and a metal-like Schlick must stay below 1.
    let dielectric = mx_init_fresnel_dielectric(1.5, 0.0, 0.0);
    let metal = mx_init_fresnel_schlick(Vec3::splat(0.95), Vec3::splat(0.9), Vec3::ONE, 5.0, 0.0, 0.0);
    let mut max_total = 0.0f64;
    for fd in [&dielectric, &metal] {
        for alpha in ALPHAS {
            for mu in MUS {
                max_total = max_total.max(compensated_albedo(mu, alpha, fd));
            }
        }
    }
    println!("max compensated albedo with real Fresnel (dielectric 1.5, metal f0 0.95): {max_total:.4}");
    assert!(max_total < 1.03, "{max_total}");
}

// ---------------------------------------------------------------------------------------------
// (d) EON and Lambert
// ---------------------------------------------------------------------------------------------

const EON_VIEWS: [f32; 8] = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.0001];
const ROUGHNESS: [f32; 7] = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];

/// (d) EON with albedo 1 has directional albedo 1; its analytic directional albedo matches
/// integration; the single-scatter lobe's analytic albedo (Fujii) matches integration.
#[test]
fn eon_furnace() {
    let mut worst = 0.0f64;
    let mut worst_at = (0.0, 0.0);
    let (mut worst_analytic, mut worst_fujii, mut worst_avg) = (0.0f64, 0.0f64, 0.0f64);
    println!("EON albedo (colour 1), rows roughness, columns n.v {EON_VIEWS:?}");
    for r in ROUGHNESS {
        let mut row = Vec::new();
        for cv in EON_VIEWS {
            let e = integrate_l(cv as f64, |nl, ldotv| mx_oren_nayar_compensated_diffuse(cv, nl, ldotv, r, Vec3::ONE).x as f64);
            if (e - 1.0).abs() > worst {
                worst = (e - 1.0).abs();
                worst_at = (cv, r);
            }
            row.push(format!("{e:.5}"));

            // A non-trivial colour against the closed form.
            let c = Vec3::new(0.2, 0.5, 0.9);
            let e_c = integrate_l(cv as f64, |nl, ldotv| mx_oren_nayar_compensated_diffuse(cv, nl, ldotv, r, c).y as f64);
            let analytic = mx_oren_nayar_compensated_diffuse_dir_albedo(cv, r, c).y as f64;
            worst_analytic = worst_analytic.max((e_c - analytic).abs());

            // The single-scatter lobe alone against Fujii's closed form.
            let a = 1.0 / (1.0 + MX_FUJII_CONSTANT_1 * r);
            let e_ss = integrate_l(cv as f64, |nl, ldotv| {
                let s = ldotv - nl * cv;
                let stinv = if s > 0.0 { s / nl.max(cv) } else { s };
                (a * (1.0 + r * stinv)) as f64
            });
            worst_fujii = worst_fujii.max((e_ss - mx_oren_nayar_fujii_diffuse_dir_albedo(cv, r) as f64).abs());
        }
        // Average albedo: 2 int E(mu) mu dmu.
        let n = 20000;
        let avg: f64 = (0..n)
            .map(|i| {
                let mu = (i as f64 + 0.5) / n as f64;
                mx_oren_nayar_fujii_diffuse_dir_albedo(mu as f32, r) as f64 * mu
            })
            .sum::<f64>()
            * 2.0
            / n as f64;
        worst_avg = worst_avg.max((avg - mx_oren_nayar_fujii_diffuse_avg_albedo(r) as f64).abs());
        println!("  {r:.2}: {}", row.join(" "));
    }
    println!("EON worst |albedo - 1| = {worst:.2e} at (n.v, roughness) = {worst_at:?}");
    println!("EON analytic dir albedo vs integral (colour 0.2/0.5/0.9, green): max {worst_analytic:.2e}");
    println!("Fujii closed-form albedo vs integral of the single-scatter lobe: max {worst_fujii:.2e}; average albedo vs integral {worst_avg:.2e}");
    assert!(worst < 2e-3 && worst_analytic < 2e-3 && worst_fujii < 2e-3 && worst_avg < 1e-4, "{worst} {worst_analytic} {worst_fujii} {worst_avg}");
}

/// (d) Lambert: colour / pi, directional albedo exactly the colour.
#[test]
fn lambert_albedo_is_exactly_the_colour() {
    for cv in [1.0f64, 0.5, 0.01] {
        let e = integrate_l(cv, |_, _| mx_lambert_diffuse(Vec3::ONE).x as f64 * PI);
        assert!((e - 1.0).abs() < 1e-6, "{e}");
    }
    assert_eq!(mx_lambert_diffuse(Vec3::new(0.2, 0.5, 1.0)), Vec3::new(0.2, 0.5, 1.0) * MX_PI_INV);
}

// ---------------------------------------------------------------------------------------------
// (e) Reciprocity
// ---------------------------------------------------------------------------------------------

/// (e) Reciprocal by construction: Lambert, EON, single-scatter D G2 / (4 n.l n.v). Not reciprocal
/// by design (measured, not asserted): energy-compensated GGX (factor depends on n.v only) and
/// Zeltner sheen (the MaterialX spec calls the LTC approximation non-reciprocal).
#[test]
fn reciprocity() {
    let (mut worst_eon, mut worst_single) = (0.0f32, 0.0f32);
    let (mut asym_comp, mut asym_zeltner) = (0.0f32, 0.0f32);
    let fd = mx_init_fresnel_dielectric(1.5, 0.0, 0.0);
    for r in [0.1f32, 0.5, 1.0] {
        let alpha = (r * r).max(0.01);
        for &nv in &[0.9f32, 0.5, 0.2, 0.05] {
            for &nl in &[0.95f32, 0.6, 0.3, 0.08] {
                for phi in [0.0f64, 0.7, 1.9, 3.1] {
                    let (sv, sl) = ((1.0 - nv * nv).sqrt(), (1.0 - nl * nl).sqrt());
                    let ldotv = sl * phi.cos() as f32 * sv + nl * nv;
                    let col = Vec3::new(0.9, 0.5, 0.1);
                    let a = mx_oren_nayar_compensated_diffuse(nv, nl, ldotv, r, col);
                    let b = mx_oren_nayar_compensated_diffuse(nl, nv, ldotv, r, col);
                    worst_eon = worst_eon.max(((a - b).abs() / a).max_element());

                    let single = |nv: f32, nl: f32| mx_ggx_smith_g2(nl, nv, alpha) / (4.0 * nl * nv);
                    worst_single = worst_single.max(((single(nv, nl) - single(nl, nv)) / single(nv, nl)).abs());

                    // Compensated: ratio of the factors (the rest is symmetric).
                    let ca = mx_ggx_energy_compensation(nv, alpha, &fd).x;
                    let cb = mx_ggx_energy_compensation(nl, alpha, &fd).x;
                    asym_comp = asym_comp.max((ca / cb - 1.0).abs());

                    // Zeltner: f(l, v) = E(n.v) D(l; v) / n.l against f(v, l).
                    let rz = r.clamp(0.01, 1.0);
                    let vv = Vec3::new(sv, 0.0, nv);
                    let ll = Vec3::new(sl * phi.cos() as f32, sl * phi.sin() as f32, nl);
                    let f_lv = mx_zeltner_sheen_dir_albedo(nv, rz) * mx_zeltner_sheen_brdf(ll, vv, Vec3::Z, nv, rz) / nl;
                    let f_vl = mx_zeltner_sheen_dir_albedo(nl, rz) * mx_zeltner_sheen_brdf(vv, ll, Vec3::Z, nl, rz) / nv;
                    asym_zeltner = asym_zeltner.max((f_lv / f_vl - 1.0).abs());
                }
            }
        }
    }
    println!("max relative asymmetry: EON {worst_eon:.2e}, single-scatter D G2/(4 nl nv) {worst_single:.2e}");
    println!("not reciprocal by design: compensated GGX factor ratio |c(v)/c(l) - 1| up to {asym_comp:.3}; Zeltner sheen up to {asym_zeltner:.3}");
    assert!(worst_eon < 1e-5 && worst_single < 1e-5, "{worst_eon} {worst_single}");
}

// ---------------------------------------------------------------------------------------------
// Zeltner sheen
// ---------------------------------------------------------------------------------------------

/// The LTC lobe is a probability density over l: it integrates to 1 over the hemisphere (the
/// fits make this approximate); the directional-albedo fit stays in [0, 1].
#[test]
fn zeltner_sheen() {
    let (mut worst, mut worst_at) = (0.0f64, (0.0, 0.0));
    let (mut min_e, mut max_e) = (f32::MAX, f32::MIN);
    println!("Zeltner LTC lobe integral (should be 1), rows roughness, columns n.v");
    for r in [0.01f32, 0.1, 0.3, 0.6, 1.0] {
        let mut row = Vec::new();
        for nv in [1.0f32, 0.8, 0.5, 0.25, 0.1, 0.03] {
            let sv = (1.0 - nv * nv).sqrt();
            let v = Vec3::new(sv, 0.0, nv);
            // mu = t^2 concentrates cells near the horizon, where narrow lobes live.
            let (n_mu, n_phi) = (4096usize, 512usize);
            let mut sum = 0.0f64;
            for i in 0..n_mu {
                let t = (i as f64 + 0.5) / n_mu as f64;
                let (mu, dmu) = (t * t, 2.0 * t);
                let sl = (1.0 - mu * mu).sqrt();
                for j in 0..n_phi {
                    let phi = (j as f64 + 0.5) / n_phi as f64 * PI;
                    let l = Vec3::new((sl * phi.cos()) as f32, (sl * phi.sin()) as f32, mu as f32);
                    sum += mx_zeltner_sheen_brdf(l, v, Vec3::Z, nv, r) as f64 * dmu;
                }
            }
            let integral = sum * (1.0 / n_mu as f64) * (PI / n_phi as f64) * 2.0;
            if (integral - 1.0).abs() > worst {
                worst = (integral - 1.0).abs();
                worst_at = (nv, r);
            }
            let e = mx_zeltner_sheen_dir_albedo(nv, r);
            min_e = min_e.min(e);
            max_e = max_e.max(e);
            row.push(format!("{integral:.4}"));
        }
        println!("  {r:.2}: {}", row.join(" "));
    }
    println!("worst |integral - 1| = {worst:.4} at (n.v, roughness) = {worst_at:?}; directional albedo fit in [{min_e:.4}, {max_e:.4}]");
    assert!(worst < 1e-3, "{worst}");
    // The fit dips a hair below zero at the lowest roughness (-2e-6 .. 0); not clamped in MaterialX either.
    assert!(min_e >= -1e-4 && max_e <= 1.0, "{min_e} {max_e}");

    // The bases are orthonormal and right handed, including the v == n branch.
    for (v, n) in [(Vec3::new(0.6, 0.0, 0.8), Vec3::Z), (Vec3::Z, Vec3::Z), (Vec3::new(0.0, 0.6, -0.8), Vec3::new(0.0, 0.0, -1.0))] {
        let b = mx_orthonormal_basis_ltc(v, n, v.dot(n));
        assert!((b.determinant() - 1.0).abs() < 1e-5 && (b.transpose() * b - glam::Mat3::IDENTITY).abs_diff_eq(glam::Mat3::ZERO, 1e-5));
    }
    for n in [Vec3::new(0.3, -0.4, 0.866).normalize(), Vec3::new(0.3, -0.4, -0.866).normalize(), Vec3::Z, -Vec3::Z] {
        let b = mx_orthonormal_basis(n);
        assert!((b.determinant() - 1.0).abs() < 1e-5 && b.z_axis.abs_diff_eq(n, 1e-6), "{n}");
        assert!((b.transpose() * b - glam::Mat3::IDENTITY).abs_diff_eq(glam::Mat3::ZERO, 1e-5), "{n}");
    }
}

// ---------------------------------------------------------------------------------------------
// (f) Fresnel
// ---------------------------------------------------------------------------------------------

/// Textbook unpolarised Fresnel (Hecht) for n1 = 1, n2 = `n`: (Rs + Rp) / 2, in f64. Returns
/// (Rp, Rs) with TIR giving 1.
fn textbook(n: f64, cos_i: f64) -> (f64, f64) {
    let sin_t2 = (1.0 - cos_i * cos_i) / (n * n);
    if sin_t2 > 1.0 {
        return (1.0, 1.0);
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    let rs = ((cos_i - n * cos_t) / (cos_i + n * cos_t)).powi(2);
    let rp = ((n * cos_i - cos_t) / (n * cos_i + cos_t)).powi(2);
    (rp, rs)
}

/// (f) Dielectric Fresnel against the textbook formula, polarised and not; normal incidence;
/// Schlick at normal incidence; conductor with k = 0; total internal reflection.
#[test]
fn fresnel_dielectric_matches_the_textbook() {
    let mut worst = 0.0f64;
    let mut worst_pol = 0.0f64;
    for n in [1.05f32, 1.33, 1.5, 2.0, 2.4, 4.0, 1.0 / 1.5, 1.0 / 1.33] {
        for cos in [1.0f32, 0.9, 0.7, 0.5, 0.3, 0.1, 0.02, 0.001] {
            let (rp, rs) = textbook(n as f64, cos as f64);
            let want = 0.5 * (rp + rs);
            let got = mx_fresnel_dielectric(cos, n) as f64;
            worst = worst.max((got - want).abs());
            if n > 1.0 {
                let pol = mx_fresnel_dielectric_polarized(cos, n);
                worst_pol = worst_pol.max((pol.x as f64 - rp).abs()).max((pol.y as f64 - rs).abs());
                assert!((0.5 * (pol.x + pol.y) - got as f32).abs() < 1e-5);
                // A conductor with k = 0 is a dielectric.
                let c = mx_fresnel_conductor(cos, Vec3::splat(n), Vec3::ZERO);
                assert!((c.x as f64 - want).abs() < 2e-5, "{n} {cos}: {} vs {want}", c.x);
            }
        }
    }
    println!("dielectric Fresnel vs textbook: max |error| {worst:.2e} (unpolarised), {worst_pol:.2e} (Rp, Rs)");
    assert!(worst < 2e-5 && worst_pol < 2e-5, "{worst} {worst_pol}");

    assert!((mx_f0_to_ior(0.0) - mx_f0_to_ior(0.01)).abs() < 1e-6 && mx_f0_to_ior(1.0) == mx_f0_to_ior(0.99), "clamped");
    for n in [1.05f32, 1.33, 1.5, 2.4, 4.0] {
        let f0 = ((n as f64 - 1.0) / (n as f64 + 1.0)).powi(2);
        assert!((mx_fresnel_dielectric(1.0, n) as f64 - f0).abs() < 1e-6);
        assert!((mx_ior_to_f0(n) as f64 - f0).abs() < 1e-6);
        assert!((mx_fresnel_schlick(1.0, mx_ior_to_f0(n)) as f64 - f0).abs() < 1e-6, "Schlick at normal incidence");
        assert!((mx_fresnel_schlick_f90(1.0, mx_ior_to_f0(n), 1.0) as f64 - f0).abs() < 1e-6);
        assert_eq!(mx_fresnel_schlick_exp(1.0, 0.04, 1.0, 5.0), 0.04);
        // f0 is clamped to [0.01, 0.99] inside mx_f0_to_ior, so only ior >= 1.222 round-trips.
        if n >= 1.25 {
            assert!((mx_f0_to_ior(mx_ior_to_f0(n)) - n).abs() < 2e-4 * n, "{n}");
        }
    }
    // Brewster: Rp = 0 at tan theta = n.
    let n = 1.5f32;
    let cos_b = (1.0 / (1.0 + n * n)).sqrt();
    assert!(mx_fresnel_dielectric_polarized(cos_b, n).x < 1e-6);
    // Total internal reflection from the dense side beyond the critical angle: sin c = 1 / 1.5.
    assert_eq!(mx_fresnel_dielectric(0.5, 1.0 / 1.5), 1.0);
    assert!(mx_fresnel_dielectric(0.9, 1.0 / 1.5) < 0.1);
    // Grazing is total.
    assert!((mx_fresnel_dielectric(0.0, 1.5) - 1.0).abs() < 1e-6);

    // Schlick against the exact curve: reported (it is an approximation).
    let mut max_dev = 0.0f32;
    for cos in [1.0f32, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0] {
        max_dev = max_dev.max((mx_fresnel_schlick(cos, mx_ior_to_f0(1.5)) - mx_fresnel_dielectric(cos, 1.5)).abs());
    }
    println!("Schlick vs exact dielectric (ior 1.5): max deviation {max_dev:.4}");
    assert!(max_dev < 0.04, "{max_dev}");

    // Conductor at normal incidence: ((n-1)^2 + k^2) / ((n+1)^2 + k^2).
    let (n, k) = (Vec3::new(0.2, 0.9, 1.7), Vec3::new(3.9, 2.4, 1.9));
    let f = mx_fresnel_conductor(1.0, n, k);
    for i in 0..3 {
        let want = ((n[i] as f64 - 1.0).powi(2) + (k[i] as f64).powi(2)) / ((n[i] as f64 + 1.0).powi(2) + (k[i] as f64).powi(2));
        assert!((f[i] as f64 - want).abs() < 1e-5, "{i}: {} vs {want}", f[i]);
    }
    let g = mx_fresnel_conductor(0.0, n, k);
    assert!((g - Vec3::ONE).abs().max_element() < 1e-5, "{g}");
}

/// Generalised Schlick and the Hoffman F82 form.
#[test]
fn schlick_family() {
    let (f0, f82, f90) = (Vec3::new(0.95, 0.64, 0.54), Vec3::new(0.9, 0.7, 0.5), Vec3::ONE);
    let fd = mx_init_fresnel_schlick(f0, f82, f90, 5.0, 0.0, 0.0);
    // Normal incidence is F0 and grazing is F90; at cos = 1/7 the curve is F82 times Schlick there.
    assert!((mx_fresnel_hoffman_schlick(1.0, &fd) - f0).abs().max_element() < 1e-6);
    assert!((mx_fresnel_hoffman_schlick(0.0, &fd) - f90).abs().max_element() < 1e-6);
    let x = 1.0f32 / 7.0;
    let schlick = mx_fresnel_schlick_vec3_f90(x, f0, f90);
    let at = mx_fresnel_hoffman_schlick(x, &fd);
    let (max_err, _) = (0..3).fold((0.0f32, 0), |(m, i), c| (m.max((at[c] - f82[c] * schlick[c]).abs()), i));
    println!("Hoffman at cos 1/7 vs F82 x Schlick: max error {max_err:.2e}");
    assert!(max_err < 2e-6, "{max_err}");
    // F82 = 1 collapses to plain Schlick; the exponent form agrees with the n = 5 form.
    let plain = mx_init_fresnel_schlick(f0, Vec3::ONE, f90, 5.0, 0.0, 0.0);
    for cos in [0.0f32, 0.1, 0.5, 0.9, 1.0] {
        assert!((mx_fresnel_hoffman_schlick(cos, &plain) - mx_fresnel_schlick_vec3_f90(cos, f0, f90)).abs().max_element() < 1e-6);
        assert!((mx_fresnel_schlick_vec3_exp(cos, f0, f90, 5.0) - mx_fresnel_schlick_vec3_f90(cos, f0, f90)).abs().max_element() < 1e-6);
        assert!((mx_fresnel_schlick_vec3(cos, f0) - mx_fresnel_schlick_vec3_f90(cos, f0, Vec3::ONE)).abs().max_element() < 1e-6);
        assert!((mx_fresnel_schlick(cos, f0.x) - mx_fresnel_schlick_f90(cos, f0.x, 1.0)).abs() < 1e-6);
    }
    assert_eq!(mx_pow5(2.0), 32.0);
    assert_eq!(mx_pow6(2.0), 64.0);

    // The Fresnel average used by energy compensation: 1/21 is exact for exponent 5.
    let avg = |f: &dyn Fn(f32) -> f32| -> f64 {
        let n = 100_000;
        (0..n).map(|i| {
            let mu = (i as f64 + 0.5) / n as f64;
            f(mu as f32) as f64 * mu
        }).sum::<f64>() * 2.0 / n as f64
    };
    let exact_schlick = avg(&|mu| mx_fresnel_schlick_f90(mu, 0.04, 1.0));
    let approx = mx_fresnel_average(&mx_init_fresnel_schlick(Vec3::splat(0.04), Vec3::ONE, Vec3::ONE, 5.0, 0.0, 0.0)).x as f64;
    println!("Fresnel average, Schlick f0 0.04: integral {exact_schlick:.6}, 1/21 form {approx:.6}");
    assert!((exact_schlick - approx).abs() < 1e-5);
    let dielectric = mx_init_fresnel_dielectric(1.5, 0.0, 0.0);
    let exact_d = avg(&|mu| mx_fresnel_dielectric(mu, 1.5));
    let approx_d = mx_fresnel_average(&dielectric).x as f64;
    println!("Fresnel average, dielectric 1.5: integral {exact_d:.6}, 1/21 form {approx_d:.6} (MaterialX approximation)");
    assert!((exact_d - approx_d).abs() < 0.015, "{exact_d} {approx_d}");
    // Energy compensation is 1 at Ess = 1 only; otherwise > 1; F = 0 gives exactly 1.
    let none = mx_init_fresnel_schlick(Vec3::ZERO, Vec3::ONE, Vec3::ZERO, 5.0, 0.0, 0.0);
    assert_eq!(mx_ggx_energy_compensation(0.5, 0.5, &none), Vec3::ONE);
    assert!(mx_ggx_energy_compensation(0.5, 0.5, &dielectric).x > 1.0);
    // The directional albedo helpers agree for the dielectric model.
    let da = mx_ggx_dir_albedo_fd(0.6, 0.3, &dielectric);
    assert_eq!(da, Vec3::splat(mx_ggx_dir_albedo_dielectric(0.6, 0.3, 1.5)));
    assert_eq!(mx_ggx_dir_albedo_scalar(0.6, 0.3, 0.04, 1.0), mx_ggx_dir_albedo(0.6, 0.3, Vec3::splat(0.04), Vec3::ONE).x);
}

/// Thin film. With a film of index 1 (the outer medium) the first interface vanishes and the
/// Airy result is the substrate's own Fresnel reflectance, exactly.
#[test]
fn thin_film() {
    let mut worst_exact = 0.0f32;
    let mut worst_two = 0.0f32;
    let mut worst_coloured = 0.0f32;
    let (grey_n, grey_k) = (Vec3::splat(1.6), Vec3::splat(2.6));
    let (n, k) = (Vec3::new(0.2, 0.9, 1.7), Vec3::new(3.9, 2.4, 1.9));
    for cos in [1.0f32, 0.8, 0.5, 0.2, 0.05] {
        let mut cases = [
            (mx_init_fresnel_dielectric(1.5, 100.0, 1.0), Vec3::splat(mx_fresnel_dielectric(cos, 1.5))),
            (mx_init_fresnel_conductor(grey_n, grey_k, 100.0, 1.0), mx_fresnel_conductor(cos, grey_n, grey_k)),
        ];
        for (fd, want) in cases.iter_mut() {
            // Without the oscillating terms the limit is exact up to rounding.
            let two = mx_fresnel_airy(cos, fd);
            fd.airy_iterations = 0;
            worst_exact = worst_exact.max((mx_fresnel_airy(cos, fd) - *want).abs().max_element());
            worst_two = worst_two.max((two - *want).abs().max_element());
        }
        // A coloured conductor does not reduce to its Fresnel: the three channels are mixed by XYZ_TO_RGB.
        let cond = mx_init_fresnel_conductor(n, k, 100.0, 1.0);
        worst_coloured = worst_coloured.max((mx_fresnel_airy(cos, &cond) - mx_fresnel_conductor(cos, n, k)).abs().max_element());
    }
    println!("thin film with film ior 1: max |airy - substrate Fresnel| (grey substrates): DC term only {worst_exact:.2e}, 2 iterations {worst_two:.2e}");
    println!("  coloured conductor (n 0.2/0.9/1.7, k 3.9/2.4/1.9): {worst_coloured:.3}");
    // With film ior 1 the first interface reflects ~1e-8 (rounding), whose square root (r123) is
    // ~1e-4 and scales the oscillating terms: hence 2 iterations are less exact than the DC term.
    assert!(worst_exact < 2e-6 && worst_two < 5e-4, "{worst_exact} {worst_two}");
    // FINDING: the inputs are RGB but I is treated as XYZ (DC term added equally to X, Y, Z, then
    // XYZ_TO_RGB), so a coloured substrate is not preserved: error up to 0.19 here. Neutral
    // substrates are exact (rows of the matrix sum to 1). Pinned at the measurement.
    assert!(worst_coloured > 0.1 && worst_coloured < 0.3, "{worst_coloured}");

    // For the Schlick substrate MaterialX sets R23p = R23s = 0.5 * F (spec @329) and then
    // averages the two polarisations, which halves the reflectance; the spec text says F is
    // "applied equally to both polarization states". Our port deviates (R23 = F): the same
    // limit must give the Schlick reflectance itself (MaterialX gave 0.5001).
    let sch = mx_init_fresnel_schlick(Vec3::splat(0.04), Vec3::ONE, Vec3::ONE, 5.0, 100.0, 1.0);
    let ratio = mx_fresnel_airy(0.7, &sch).x / mx_fresnel_hoffman_schlick(0.7, &sch).x;
    println!("thin film Schlick substrate, film ior 1: airy / Schlick = {ratio:.4}");
    assert!((ratio - 1.0).abs() < 2e-3, "{ratio}");

    // A real film is bounded, finite, varies with thickness, and the iterations argument matters.
    let mut seen = Vec::new();
    for thickness in [50.0f32, 200.0, 400.0, 700.0] {
        let fd = mx_init_fresnel_conductor(Vec3::new(0.2, 0.9, 1.7), Vec3::new(3.9, 2.4, 1.9), thickness, 1.4);
        let f = mx_fresnel_airy(0.8, &fd);
        assert!(f.is_finite() && f.min_element() >= 0.0 && f.max_element() <= 1.0, "{thickness}: {f}");
        seen.push(f);
    }
    assert!(seen.windows(2).all(|w| (w[0] - w[1]).abs().max_element() > 1e-3), "thickness changes colour: {seen:?}");
    let mut fd = mx_init_fresnel_conductor(Vec3::new(0.2, 0.9, 1.7), Vec3::new(3.9, 2.4, 1.9), 300.0, 1.4);
    let two = mx_fresnel_airy(0.8, &fd);
    fd.airy_iterations = 0;
    let none = mx_fresnel_airy(0.8, &fd);
    assert!((two - none).abs().max_element() > 1e-3, "the oscillating terms contribute: {two} vs {none}");
    // The albedo helper blends mirror and rough: finite and in [0, 1].
    let e = mx_ggx_dir_albedo_fd(0.5, 0.3, &fd);
    assert!(e.is_finite() && e.min_element() >= 0.0 && e.max_element() <= 1.0, "{e}");
    assert!(mx_ggx_energy_compensation(0.5, 0.3, &fd).min_element() >= 1.0);
}

/// The module links as WESL and every function is reachable by import.
#[test]
fn links_as_wesl() {
    let names = [
        "mx_fresnel_schlick",
        "mx_fresnel_hoffman_schlick",
        "mx_ggx_ndf",
        "mx_ggx_smith_g2",
        "mx_ggx_dir_albedo_analytic",
        "mx_ggx_energy_compensation",
        "mx_fresnel_airy",
        "mx_compute_fresnel",
        "mx_init_fresnel_conductor",
        "mx_oren_nayar_compensated_diffuse",
        "mx_zeltner_sheen_brdf",
        "mx_zeltner_sheen_dir_albedo",
        "mx_roughness_anisotropy",
    ];
    let mut l = Library::standard();
    let imports: String = names.iter().map(|n| format!("import shaders::pbr::microfacet::{n};\n")).collect();
    let body = "@compute @workgroup_size(1) fn main() {
    let fd = mx_init_fresnel_conductor(vec3<f32>(0.2), vec3<f32>(3.0), 100.0, 1.4);
    let a = mx_ggx_energy_compensation(0.5, 0.3, fd) + mx_compute_fresnel(0.5, fd) + mx_fresnel_airy(0.5, fd);
    let b = mx_ggx_dir_albedo_analytic(0.5, 0.3, vec3<f32>(0.04), vec3<f32>(1.0));
    let c = mx_ggx_ndf(vec3<f32>(0.0, 0.0, 1.0), mx_roughness_anisotropy(0.5, 0.2)) + mx_ggx_smith_g2(0.5, 0.5, 0.3);
    let d = mx_oren_nayar_compensated_diffuse(0.5, 0.5, 0.5, 0.3, a + b) + mx_fresnel_schlick(0.5, c) + mx_fresnel_hoffman_schlick(0.5, fd);
    let e = mx_zeltner_sheen_brdf(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0), 1.0, 0.5) + mx_zeltner_sheen_dir_albedo(0.5, 0.5);
    _ = d + vec3<f32>(e);
}";
    l.add("app::mx", format!("{imports}{body}"));
    let out = link(&l, &Link::new("app::mx")).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(out.wgsl.contains(&out.name_of("shaders::pbr::microfacet", "mx_fresnel_airy")));
    // brdf and microfacet link into one module together (no shared names).
    l.add("app::both", "import shaders::pbr::brdf::d_ggx;\nimport shaders::pbr::microfacet::mx_ggx_ndf;\n@compute @workgroup_size(1) fn main() { _ = d_ggx(0.5, 0.5) + mx_ggx_ndf(vec3<f32>(0.0, 0.0, 1.0), vec2<f32>(0.5)); }");
    link(&l, &Link::new("app::both")).unwrap_or_else(|e| panic!("{e:?}"));
}
