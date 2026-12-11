//! CPU-only physics checks of the `shaders::pbr::brdf` mirror: GGX normalisation, directional
//! albedo (white furnace) of `brdf_direct`, reciprocity, and a few hand-worked reference values.
//! The GPU-vs-mirror comparison is in `tools/conformance/tests/brdf.rs`.
//!
//! Run with `-- --nocapture` to see the measured numbers.

use glam::Vec3;
use shaders::pbr::brdf::*;
use std::f64::consts::{FRAC_PI_2, PI};

const PERCEPTUAL: [f32; 7] = [0.0, 0.089, 0.2, 0.4, 0.6, 0.8, 1.0];

/// Geometry for n = +z, view at polar angle with cosine `cv` (azimuth 0), light at (cos `cl`,
/// azimuth `phi`). Returns (n_dot_h, l_dot_h), computed in f64 then rounded.
fn half_angles(cv: f32, cl: f32, phi: f64) -> (f32, f32) {
    let (cv, cl) = (cv as f64, cl as f64);
    let (sv, sl) = ((1.0 - cv * cv).max(0.0).sqrt(), (1.0 - cl * cl).max(0.0).sqrt());
    let v = [sv, 0.0, cv];
    let l = [sl * phi.cos(), sl * phi.sin(), cl];
    let h = [v[0] + l[0], v[1] + l[1], v[2] + l[2]];
    let len = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    let n_dot_h = h[2] / len;
    let l_dot_h = (l[0] * h[0] + l[1] * h[1] + l[2] * h[2]) / len;
    (n_dot_h.clamp(0.0, 1.0) as f32, l_dot_h.clamp(0.0, 1.0) as f32)
}

/// Directional albedo of `brdf_direct` for one view cosine: the (diffuse, specular) integrals of
/// f(v, l) cos(theta_l) over the light hemisphere.
///
/// Integrated over the half vector h instead of l, because the specular lobe is only about
/// alpha wide (0.008 rad at the clamp): dw_l = 4 (v.h) dw_h, and theta_h = atan(alpha tan w)
/// with w uniform concentrates the cells around the lobe (the Jacobian is included). Cells with
/// l below the horizon are skipped.
fn albedo_with(n_dot_v: f32, perceptual: f32, eval: impl Fn(f32, f32, f32) -> BrdfSplit) -> (Vec3, Vec3) {
    let alpha = perceptual_roughness_to_roughness(perceptual) as f64;
    let (n_w, n_phi) = (4096usize, 256usize);
    let cv = n_dot_v as f64;
    let sv = (1.0 - cv * cv).max(0.0).sqrt();
    let mut diffuse = [0.0f64; 3];
    let mut specular = [0.0f64; 3];
    for i in 0..n_w {
        let w = (i as f64 + 0.5) / n_w as f64 * FRAC_PI_2;
        let tw = w.tan();
        let theta = (alpha * tw).atan();
        let dtheta_dw = alpha / (w.cos() * w.cos()) / (1.0 + alpha * alpha * tw * tw);
        let (st, ct) = theta.sin_cos();
        for j in 0..n_phi {
            let phi = (j as f64 + 0.5) / n_phi as f64 * 2.0 * PI;
            let h = [st * phi.cos(), st * phi.sin(), ct];
            let vh = sv * h[0] + cv * h[2];
            if vh <= 0.0 {
                continue;
            }
            let lz = 2.0 * vh * h[2] - cv;
            if lz <= 0.0 {
                continue;
            }
            let weight = 4.0 * vh * st * dtheta_dw * (FRAC_PI_2 / n_w as f64) * (2.0 * PI / n_phi as f64);
            let r = eval(lz as f32, ct as f32, vh as f32);
            for c in 0..3 {
                diffuse[c] += r.diffuse[c] as f64 * lz * weight;
                specular[c] += r.specular[c] as f64 * lz * weight;
            }
        }
    }
    let v = |a: [f64; 3]| Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32);
    (v(diffuse), v(specular))
}

fn albedo(n_dot_v: f32, perceptual: f32, f0: Vec3, diffuse_color: Vec3) -> (Vec3, Vec3) {
    albedo_with(n_dot_v, perceptual, |nl, nh, lh| brdf_direct(n_dot_v, nl, nh, lh, perceptual, f0, diffuse_color))
}

/// Specular without the multiscatter factor (D V F) and Burley diffuse: the single-scatter terms.
fn albedo_single_scatter(n_dot_v: f32, perceptual: f32, f0: Vec3) -> (Vec3, Vec3) {
    let alpha = perceptual_roughness_to_roughness(perceptual);
    albedo_with(n_dot_v, perceptual, |nl, nh, lh| BrdfSplit {
        diffuse: Vec3::splat(fd_burley(alpha, n_dot_v, nl, lh)),
        specular: fresnel(f0, lh) * (d_ggx(alpha, nh) * v_smith_ggx_correlated(alpha, n_dot_v, nl)),
    })
}

const VIEWS: [f32; 8] = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.0001];

/// (a) integral of D(h) (n.h) over the hemisphere of h is 1.
#[test]
fn ggx_ndf_is_normalised() {
    let mut worst = 0.0f64;
    for p in PERCEPTUAL {
        let alpha = perceptual_roughness_to_roughness(p);
        // theta-only integral (D is isotropic): 2 pi * sum D cos sin dtheta. The lobe width is
        // about alpha, so a million midpoint cells over [0, pi/2] resolve even alpha = 0.0079.
        let n = 1_000_000;
        let mut sum = 0.0f64;
        for i in 0..n {
            let theta = (i as f64 + 0.5) / n as f64 * FRAC_PI_2;
            let (s, c) = theta.sin_cos();
            sum += d_ggx(alpha, c as f32) as f64 * c * s;
        }
        let integral = sum * (FRAC_PI_2 / n as f64) * 2.0 * PI;
        println!("D_GGX normalisation, perceptual {p:.3} (alpha {alpha:.5}): {integral:.6}");
        worst = worst.max((integral - 1.0).abs());
    }
    println!("max |integral - 1| = {worst:.2e}");
    // Midpoint rule + f32 evaluation of D near the peak: measured below 1e-4; bound 5e-4.
    assert!(worst < 5e-4, "{worst}");
}

/// Anisotropic NDF with at = ab reduces to the isotropic one.
#[test]
fn anisotropic_reduces_to_isotropic() {
    for alpha in [0.01f32, 0.1, 0.5, 1.0] {
        for nh in [0.2f32, 0.7, 0.95, 1.0] {
            let th = (1.0 - nh * nh).sqrt();
            let iso = d_ggx(alpha, nh);
            let ani = d_ggx_anisotropic(alpha, alpha, nh, th * 0.6, th * 0.8);
            assert!((iso - ani).abs() <= 1e-4 * iso.max(1e-3), "{alpha} {nh}: {iso} vs {ani}");
        }
    }
    // Visibility likewise equals the isotropic one for at = ab, up to the shared saturate.
    let (alpha, nv, nl) = (0.2f32, 0.6f32, 0.5f32);
    let sv = (1.0 - nv * nv).sqrt();
    let sl = (1.0 - nl * nl).sqrt();
    let ani = v_ggx_anisotropic(alpha, alpha, nl, nv, 0.0, sv, sl, 0.0);
    let iso = v_smith_ggx_correlated(alpha, nv, nl);
    assert!((ani - iso).abs() <= 2e-4 * iso, "{ani} vs {iso}");
}

/// (b) White furnace, single-scatter terms: a non-absorbing microfacet specular (f0 = 1,
/// D V F with no compensation) must not exceed 1; Burley diffuse (colour 1) is reported and
/// pinned (it exceeds 1). The specular bound holds, so it is asserted: tolerance 0.01 covers the quadrature (4096 x 256 cells,
/// checked below against the closed form 1 - ln 2 at alpha = 1, n.v = 1).
#[test]
fn single_scatter_terms_do_not_create_energy() {
    // Closed form: alpha = 1 gives D = 1/pi, V = 0.5/(n.l + n.v), so E(n.v = 1) = 1 - ln 2.
    let (_, e) = albedo_single_scatter(1.0, 1.0, Vec3::ONE);
    println!("quadrature check, alpha 1, n.v 1: {:.5} (closed form {:.5})", e.x, 1.0 - 2f32.ln());
    assert!((e.x - (1.0 - 2f32.ln())).abs() < 1e-3);

    let (mut max_spec, mut min_spec, mut max_dif) = (0.0f32, 2.0f32, 0.0f32);
    println!("single-scatter specular albedo (f0 = 1), rows perceptual roughness, columns n.v {VIEWS:?}");
    for p in PERCEPTUAL {
        let mut row = Vec::new();
        for nv in VIEWS {
            let (dif, spec) = albedo_single_scatter(nv, p, Vec3::ONE);
            max_spec = max_spec.max(spec.x);
            min_spec = min_spec.min(spec.x);
            max_dif = max_dif.max(dif.x);
            row.push(format!("{:.3}", spec.x));
        }
        println!("  {p:.3}: {}", row.join(" "));
    }
    println!("single-scatter: specular albedo in [{min_spec:.4}, {max_spec:.4}], Burley diffuse albedo max {max_dif:.4}");
    assert!(max_spec <= 1.0 + 0.01, "{max_spec}");
    // FINDING: Burley diffuse is not energy conserving (Disney's retro-reflection term), so the
    // bound does not hold for it; pinned at the measured maximum 1.5573 (grazing view, rough).
    assert!((max_dif - 1.5573).abs() < 0.02, "{max_dif}");
}

/// (b) White furnace on `brdf_direct` as ported from Bevy. FINDING: the energy bound does NOT
/// hold, and multiscatter compensation does not reach 1 at high roughness. Reason: Bevy's
/// polynomial `F_AB` has a view-independent sum (the a004 term cancels in x + y), 1 - 0.55 p
/// (0.452 at p = 1), but the true single-scatter albedo of the height-correlated Smith GGX
/// used here is 0.307 at n.v = 1 and 1.0 at grazing for alpha = 1 (closed forms 1 - ln 2 and 1);
/// dividing by the fitted value therefore under-compensates head-on and over-compensates at
/// grazing angles. The numbers are printed and pinned (a regression guard on the ported
/// constants, not a claim of correctness); nothing was adjusted.
#[test]
fn known_deviation_brdf_direct_albedo_exceeds_one() {
    let (mut max_spec, mut max_total) = (0.0f32, 0.0f32);
    println!("{:>5} {:>7} | {:>9} {:>9} | {:>10} {:>10}", "rough", "n.v", "spec f0=1", "F_AB sum", "dielec spec", "spec+diffuse");
    for p in PERCEPTUAL {
        for nv in VIEWS {
            let (_, spec1) = albedo(nv, p, Vec3::ONE, Vec3::ZERO);
            let (dif, spec04) = albedo(nv, p, Vec3::splat(0.04), Vec3::ONE);
            let total = (dif + spec04).x;
            let ab = f_ab(p, nv);
            println!("{p:>5.3} {nv:>7.4} | {:>9.4} {:>9.4} | {:>10.4} {:>10.4}", spec1.x, ab.x + ab.y, spec04.x, total);
            max_spec = max_spec.max(spec1.x);
            max_total = max_total.max(total);
        }
    }
    println!("max compensated specular albedo (f0 = 1): {max_spec:.4}; max dielectric spec + diffuse: {max_total:.4}");
    // Pins at the measured values (2.2083 and 1.6471), tolerance 0.02 (quadrature is ~1e-3).
    assert!((max_spec - 2.2083).abs() < 0.02, "{max_spec}");
    assert!((max_total - 1.6471).abs() < 0.02, "{max_total}");
    // Rough, head-on: pinned under-compensation (0.678) and grazing over-compensation (2.208).
    let (_, head_on) = albedo(1.0, 1.0, Vec3::ONE, Vec3::ZERO);
    let (_, grazing) = albedo(0.0001, 1.0, Vec3::ONE, Vec3::ZERO);
    assert!((head_on.x - 0.6782).abs() < 0.01 && (grazing.x - 2.2083).abs() < 0.02, "{} {}", head_on.x, grazing.x);
    // Where the fit is good it works: smooth surface, f0 = 1, head-on, albedo ~ 1.
    let (_, smooth) = albedo(1.0, 0.0, Vec3::ONE, Vec3::ZERO);
    assert!((smooth.x - 1.0).abs() < 0.01, "{}", smooth.x);
}

/// (c) Reciprocity: f(v, l) = f(l, v), for diffuse, for D V F, and for the full specular. The
/// multiscatter factor uses F_AB(n.v) of the view only, but x + y of Bevy's polynomial does not
/// depend on n.v (the a004 term cancels), so the compensation is symmetric too. (A LUT-based
/// F_AB, which Bevy has and this port does not, would break that.)
#[test]
fn reciprocity() {
    let mut worst_diffuse = 0.0f32;
    let mut worst_single = 0.0f32;
    let mut worst_multi = 0.0f32;
    for p in [0.089f32, 0.3, 0.7, 1.0] {
        let alpha = perceptual_roughness_to_roughness(p);
        for &nv in &[0.9f32, 0.5, 0.2, 0.05] {
            for &nl in &[0.95f32, 0.6, 0.3, 0.08] {
                for phi in [0.0f64, 0.7, 1.9, 3.1] {
                    let (nh, lh) = half_angles(nv, nl, phi);
                    let f0 = Vec3::splat(0.04);
                    let a = brdf_direct(nv, nl, nh, lh, p, f0, Vec3::ONE);
                    let b = brdf_direct(nl, nv, nh, lh, p, f0, Vec3::ONE);
                    worst_diffuse = worst_diffuse.max(((a.diffuse - b.diffuse).abs() / a.diffuse).max_element());
                    let single = |nv: f32, nl: f32| d_ggx(alpha, nh) * v_smith_ggx_correlated(alpha, nv, nl) * fresnel(f0, lh).x;
                    worst_single = worst_single.max(((single(nv, nl) - single(nl, nv)) / single(nv, nl)).abs());
                    worst_multi = worst_multi.max(((a.specular - b.specular).abs() / a.specular).max_element());
                }
            }
        }
    }
    println!("max relative asymmetry: diffuse {worst_diffuse:.2e}, D*V*F {worst_single:.2e}, with multiscatter {worst_multi:.2e}");
    // Exact algebraically; the bound is f32 rounding of the swapped arguments.
    assert!(worst_diffuse < 1e-5, "{worst_diffuse}");
    assert!(worst_single < 1e-5, "{worst_single}");
    assert!(worst_multi < 1e-5, "{worst_multi}");
}

#[test]
fn reference_values() {
    // alpha clamp: perceptual 0 and 0.089 both give 0.089^2.
    assert_eq!(perceptual_roughness_to_roughness(0.0), 0.089f32 * 0.089);
    assert_eq!(perceptual_roughness_to_roughness(2.0), 1.0);
    assert_eq!(perceptual_roughness_to_roughness(0.5), 0.25);
    // D at n.h = 1: k = 1/alpha, D = 1 / (pi alpha^2).
    let d = d_ggx(0.5, 1.0);
    assert!((d - 1.0 / (PI as f32 * 0.25)).abs() < 1e-6, "{d}");
    // Schlick at normal incidence is f0, at grazing is f90.
    assert_eq!(f_schlick(0.04, 1.0, 1.0), 0.04);
    assert_eq!(f_schlick(0.04, 1.0, 0.0), 1.0);
    // Fresnel f90: 0.04 dielectric -> dot(f0, 16.5) = 1.98 -> saturated 1; f0 = 0 stays 0.
    assert_eq!(fresnel(Vec3::splat(0.04), 0.0), Vec3::ONE);
    assert_eq!(fresnel(Vec3::ZERO, 0.0), Vec3::ZERO);
    // Burley at n.l = n.v = 1: both scatter terms are 1 -> 1/pi (Lambert).
    assert!((fd_burley(0.5, 1.0, 1.0, 1.0) - 1.0 / PI as f32).abs() < 1e-7);
    // F_AB stays positive everywhere (the 0.00005 floor) and the albedo scale is <= ~1.
    for p in PERCEPTUAL {
        for nv in VIEWS {
            let ab = f_ab(p, nv);
            assert!(ab.min_element() >= 0.00005 && ab.x + ab.y <= 1.05, "{p} {nv}: {ab}");
        }
    }
}
