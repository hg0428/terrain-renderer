//! Rust mirror of `wesl/pbr/microfacet.wesl` ([`super::MICROFACET`]).
//!
//! Same functions, same operation order, same decimal constants as the shader, in `f32`.
//! Bit-exact only where the platform's `pow`/`exp`/`cos`/`atan2`/`sqrt` agree with the GPU's.
//!
//! Ported from MaterialX v1.39.6 (commit 670d0928feb760bdc7c52f86690aa0837afe35cd), Apache-2.0,
//! `libraries/pbrlib/genglsl/lib/mx_microfacet{,_specular,_diffuse,_sheen}.glsl` and
//! `libraries/pbrlib/genglsl/mx_roughness_{anisotropy,dual}.glsl`. The shader header lists the
//! source line of every function, what was not ported, and the licence notes; it is the
//! reference for both files. The GLSL overloads got suffixes (`_vec3`, `_f90`, `_exp`, `_fd`),
//! `out` parameters became returned structs, and `mx_` prefixes are kept so the origin is
//! obvious. This is a modified translation (Apache-2.0 section 4(b)).
//!
//! # Conventions
//!
//! - `alpha` is roughness squared ([`mx_roughness_anisotropy`], [`mx_roughness_dual`]). The EON
//!   and Zeltner functions take `roughness` itself.
//! - Cosines are expected in (0, 1]; MaterialX's BSDF wrappers clamp them to `[1e-8, 1]`. The
//!   functions here only clamp where MaterialX's functions do.
//! - Values are BRDF factors without the `1/pi` and `n.l` that MaterialX's wrappers apply:
//!   [`mx_oren_nayar_compensated_diffuse`] returns `f * pi`, [`mx_zeltner_sheen_brdf`] returns
//!   `f * cos(theta_l) / E`, a probability density over directions.
// The shader writes these constants as decimals; the digits are kept identical here.
#![allow(clippy::excessive_precision)]

use glam::{Mat3, Vec2, Vec3, Vec4};
use std::f32::consts::{FRAC_1_PI, PI};

pub const MX_PI: f32 = PI;
pub const MX_PI_INV: f32 = FRAC_1_PI;
pub const MX_FLOAT_EPS: f32 = 1e-8;
/// `0.5 - 2 / (3 pi)`.
pub const MX_FUJII_CONSTANT_1: f32 = 0.2877934092108062;
/// `2 / 3 - 28 / (15 pi)`.
pub const MX_FUJII_CONSTANT_2: f32 = 0.07248821245692394;
/// MaterialX's default `hwAiryFresnelIterations` (`GenOptions.h:91`).
pub const MX_AIRY_FRESNEL_ITERATIONS: u32 = 2;

pub const MX_FRESNEL_MODEL_DIELECTRIC: i32 = 0;
pub const MX_FRESNEL_MODEL_CONDUCTOR: i32 = 1;
pub const MX_FRESNEL_MODEL_SCHLICK: i32 = 2;

/// MaterialX `FresnelData` without `refraction`, with `airy_iterations` added.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MxFresnelData {
    pub model: i32,
    pub airy: bool,
    pub ior: Vec3,
    pub extinction: Vec3,
    pub f0: Vec3,
    pub f82: Vec3,
    pub f90: Vec3,
    pub exponent: f32,
    pub tf_thickness: f32,
    pub tf_ior: f32,
    pub airy_iterations: u32,
}

/// Parallel and perpendicular pair (reflectance or phase).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MxPolarized3 {
    pub p: Vec3,
    pub s: Vec3,
}

/// WGSL `mix`: `x (1 - a) + y a`.
fn mix(x: f32, y: f32, a: f32) -> f32 {
    x * (1.0 - a) + y * a
}

fn mix3(x: Vec3, y: Vec3, a: f32) -> Vec3 {
    x * (1.0 - a) + y * a
}

fn atan2_vec3(y: Vec3, x: Vec3) -> Vec3 {
    Vec3::new(y.x.atan2(x.x), y.y.atan2(x.y), y.z.atan2(x.z))
}

pub fn mx_square(x: f32) -> f32 {
    x * x
}

pub fn mx_square_vec3(x: Vec3) -> Vec3 {
    x * x
}

pub fn mx_pow5(x: f32) -> f32 {
    mx_square(mx_square(x)) * x
}

pub fn mx_pow6(x: f32) -> f32 {
    let x2 = mx_square(x);
    mx_square(x2) * x2
}

// ---------------------------------------------------------------------------------------------
// Schlick Fresnel family.
// ---------------------------------------------------------------------------------------------

/// `F0 + (1 - F0) (1 - cos)^5`.
pub fn mx_fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    let x5 = mx_pow5(x);
    f0 + (1.0 - f0) * x5
}

pub fn mx_fresnel_schlick_vec3(cos_theta: f32, f0: Vec3) -> Vec3 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    let x5 = mx_pow5(x);
    f0 + (1.0 - f0) * x5
}

/// Generalised Schlick: `mix(F0, F90, (1 - cos)^5)`.
pub fn mx_fresnel_schlick_f90(cos_theta: f32, f0: f32, f90: f32) -> f32 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    let x5 = mx_pow5(x);
    mix(f0, f90, x5)
}

pub fn mx_fresnel_schlick_vec3_f90(cos_theta: f32, f0: Vec3, f90: Vec3) -> Vec3 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    let x5 = mx_pow5(x);
    mix3(f0, f90, x5)
}

/// Generalised Schlick with exponent: `mix(F0, F90, (1 - cos)^n)`.
pub fn mx_fresnel_schlick_exp(cos_theta: f32, f0: f32, f90: f32, exponent: f32) -> f32 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    mix(f0, f90, x.powf(exponent))
}

pub fn mx_fresnel_schlick_vec3_exp(cos_theta: f32, f0: Vec3, f90: Vec3, exponent: f32) -> Vec3 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    mix3(f0, f90, x.powf(exponent))
}

// ---------------------------------------------------------------------------------------------
// GGX: roughness helpers, NDF, Smith masking-shadowing.
// ---------------------------------------------------------------------------------------------

/// Anisotropic alpha (x along the tangent, y along the bitangent) from roughness and anisotropy.
pub fn mx_roughness_anisotropy(roughness: f32, anisotropy: f32) -> Vec2 {
    let roughness_sqr = (roughness * roughness).clamp(MX_FLOAT_EPS, 1.0);
    if anisotropy > 0.0 {
        let aspect = (1.0 - anisotropy.clamp(0.0, 0.98)).sqrt();
        return Vec2::new((roughness_sqr / aspect).min(1.0), roughness_sqr * aspect);
    }
    Vec2::new(roughness_sqr, roughness_sqr)
}

/// Alpha pair from a roughness pair; a negative y means "same as x".
pub fn mx_roughness_dual(roughness: Vec2) -> Vec2 {
    let mut r = roughness;
    if r.y < 0.0 {
        r.y = r.x;
    }
    Vec2::new((r.x * r.x).clamp(MX_FLOAT_EPS, 1.0), (r.y * r.y).clamp(MX_FLOAT_EPS, 1.0))
}

/// GGX NDF in the tangent frame: `h` is the half vector with z along the normal. In 1/sr.
pub fn mx_ggx_ndf(h: Vec3, alpha: Vec2) -> f32 {
    let he = Vec2::new(h.x / alpha.x, h.y / alpha.y);
    let denom = he.dot(he) + mx_square(h.z);
    1.0 / (MX_PI * alpha.x * alpha.y * mx_square(denom))
}

pub fn mx_ggx_smith_g1(cos_theta: f32, alpha: f32) -> f32 {
    let cos_theta2 = mx_square(cos_theta);
    let tan_theta2 = (1.0 - cos_theta2) / cos_theta2;
    2.0 / (1.0 + (1.0 + mx_square(alpha) * tan_theta2).sqrt())
}

/// Height-correlated Smith masking-shadowing (isotropic only; MaterialX has no anisotropic form).
pub fn mx_ggx_smith_g2(n_dot_l: f32, n_dot_v: f32, alpha: f32) -> f32 {
    let alpha2 = mx_square(alpha);
    let lambda_l = (alpha2 + (1.0 - alpha2) * mx_square(n_dot_l)).sqrt();
    let lambda_v = (alpha2 + (1.0 - alpha2) * mx_square(n_dot_v)).sqrt();
    2.0 * n_dot_l * n_dot_v / (lambda_l * n_dot_v + lambda_v * n_dot_l)
}

pub fn mx_average_alpha(alpha: Vec2) -> f32 {
    (alpha.x * alpha.y).sqrt()
}

// ---------------------------------------------------------------------------------------------
// GGX directional albedo: rational quadratic fit to Monte Carlo data (analytic method only).
// ---------------------------------------------------------------------------------------------

/// The fit's two outputs `(A, B)` with albedo = `F0 A + F90 B`, for single-scatter GGX.
pub fn mx_ggx_dir_albedo_ab(n_dot_v: f32, alpha: f32) -> Vec2 {
    let x = n_dot_v;
    let y = alpha;
    let x2 = mx_square(x);
    let y2 = mx_square(y);
    let r = Vec4::new(0.1003, 0.9345, 1.0, 1.0)
        + Vec4::new(-0.6303, -2.323, -1.765, 0.2281) * x
        + Vec4::new(9.748, 2.229, 8.263, 15.94) * y
        + Vec4::new(-2.038, -3.748, 11.53, -55.83) * x * y
        + Vec4::new(29.34, 1.424, 28.96, 13.08) * x2
        + Vec4::new(-8.245, -0.7684, -7.507, 41.26) * y2
        + Vec4::new(-26.44, 1.436, -36.11, 54.9) * x2 * y
        + Vec4::new(19.99, 0.2913, 15.86, 300.2) * x * y2
        + Vec4::new(-5.448, 0.6286, 33.37, -285.1) * x2 * y2;
    Vec2::new(r.x / r.z, r.y / r.w).clamp(Vec2::ZERO, Vec2::ONE)
}

pub fn mx_ggx_dir_albedo_analytic(n_dot_v: f32, alpha: f32, f0: Vec3, f90: Vec3) -> Vec3 {
    let ab = mx_ggx_dir_albedo_ab(n_dot_v, alpha);
    f0 * ab.x + f90 * ab.y
}

/// MaterialX's `mx_ggx_dir_albedo` with `DIRECTIONAL_ALBEDO_METHOD == 0`.
pub fn mx_ggx_dir_albedo(n_dot_v: f32, alpha: f32, f0: Vec3, f90: Vec3) -> Vec3 {
    mx_ggx_dir_albedo_analytic(n_dot_v, alpha, f0, f90)
}

pub fn mx_ggx_dir_albedo_scalar(n_dot_v: f32, alpha: f32, f0: f32, f90: f32) -> f32 {
    mx_ggx_dir_albedo(n_dot_v, alpha, Vec3::splat(f0), Vec3::splat(f90)).x
}

/// See `mx_dielectric_fresnel_angle` in microfacet.wesl.
pub fn mx_dielectric_fresnel_angle(n_dot_v: f32, alpha: f32) -> f32 {
    let x = n_dot_v;
    let s = alpha.max(0.0).sqrt();
    let g1 = 0.11022 + x * (-2.1376 + x * (4.6566 + x * -2.7828));
    let g2 = 1.3402 + x * (1.4957 + x * (-9.5977 + x * 6.7354));
    let g3 = -0.98216 + x * (0.17079 + x * (4.765 + x * -3.9067));
    (x + s * (g1 + s * (g2 + s * g3))).clamp(0.001, 1.0)
}

/// Directional albedo of single-scatter GGX under the exact dielectric Fresnel (see
/// `mx_ggx_dir_albedo_dielectric` in microfacet.wesl).
pub fn mx_ggx_dir_albedo_dielectric(n_dot_v: f32, alpha: f32, ior: f32) -> f32 {
    let ab = mx_ggx_dir_albedo_ab(n_dot_v, alpha);
    (ab.x + ab.y) * mx_fresnel_dielectric(mx_dielectric_fresnel_angle(n_dot_v, alpha), ior.max(1.0))
}

// ---------------------------------------------------------------------------------------------
// IOR conversions and Fresnel.
// ---------------------------------------------------------------------------------------------

pub fn mx_ior_to_f0(ior: f32) -> f32 {
    mx_square((ior - 1.0) / (ior + 1.0))
}

/// Grazing reflectance of the Schlick-form dielectric whose cosine-weighted average equals the
/// dielectric's own (see `mx_dielectric_f90` in microfacet.wesl).
pub fn mx_dielectric_f90(ior: f32) -> f32 {
    let eta = ior.max(1.0);
    let f0 = mx_ior_to_f0(eta);
    let inner = (-1.440 / (eta * eta) + 0.710 / eta + 0.668 + 0.0636 * eta).min(1.0);
    let outer = 1.0 - eta * eta * (1.0 - inner);
    (f0 + 21.0 * (outer - f0)).clamp(f0, 1.0)
}

pub fn mx_f0_to_ior(f0: f32) -> f32 {
    let sqrt_f0 = f0.clamp(0.01, 0.99).sqrt();
    (1.0 + sqrt_f0) / (1.0 - sqrt_f0)
}

pub fn mx_f0_to_ior_vec3(f0: Vec3) -> Vec3 {
    let sqrt_f0 = f0.clamp(Vec3::splat(0.01), Vec3::splat(0.99)).sqrt();
    (Vec3::ONE + sqrt_f0) / (Vec3::ONE - sqrt_f0)
}

/// Hoffman's generalised Schlick with the F82 dip (OpenPBR / MaterialX `generalized_schlick`).
pub fn mx_fresnel_hoffman_schlick(cos_theta: f32, fd: &MxFresnelData) -> Vec3 {
    // COS_THETA_FACTOR = 1 / (COS_THETA_MAX * (1 - COS_THETA_MAX)^6) with COS_THETA_MAX = 1 / 7,
    // and 1 - COS_THETA_MAX = 6 / 7.
    let cos_theta_factor = 17.651384602194792f32;
    let one_minus_cos_theta_max = 0.8571428571428571f32;

    let x = cos_theta.clamp(0.0, 1.0);
    let a = mix3(fd.f0, fd.f90, one_minus_cos_theta_max.powf(fd.exponent)) * (Vec3::ONE - fd.f82) * cos_theta_factor;
    mix3(fd.f0, fd.f90, (1.0 - x).powf(fd.exponent)) - a * x * mx_pow6(1.0 - x)
}

/// Exact unpolarised dielectric Fresnel, `ior = n2 / n1` (> 1 for entering). Total internal
/// reflection returns 1.
pub fn mx_fresnel_dielectric(cos_theta: f32, ior: f32) -> f32 {
    let c = cos_theta;
    let g2 = ior * ior + c * c - 1.0;
    if g2 < 0.0 {
        return 1.0;
    }
    let g = g2.sqrt();
    0.5 * mx_square((g - c) / (g + c)) * (1.0 + mx_square(((g + c) * c - 1.0) / ((g - c) * c + 1.0)))
}

/// `(Rp, Rs)`.
pub fn mx_fresnel_dielectric_polarized(cos_theta: f32, ior: f32) -> Vec2 {
    let cos_theta2 = mx_square(cos_theta.clamp(0.0, 1.0));
    let sin_theta2 = 1.0 - cos_theta2;

    let t0 = (ior * ior - sin_theta2).max(0.0);
    let t1 = t0 + cos_theta2;
    let t2 = 2.0 * t0.sqrt() * cos_theta;
    let rs = (t1 - t2) / (t1 + t2);

    let t3 = cos_theta2 * t0 + sin_theta2 * sin_theta2;
    let t4 = t2 * sin_theta2;
    let rp = rs * (t3 - t4) / (t3 + t4);

    Vec2::new(rp, rs)
}

/// Exact conductor Fresnel for complex IOR `n + i k` (per channel).
pub fn mx_fresnel_conductor_polarized(cos_theta: f32, n: Vec3, k: Vec3) -> MxPolarized3 {
    let cos_theta2 = mx_square(cos_theta.clamp(0.0, 1.0));
    let sin_theta2 = 1.0 - cos_theta2;
    let n2 = n * n;
    let k2 = k * k;

    let t0 = n2 - k2 - Vec3::splat(sin_theta2);
    let a2plusb2 = (t0 * t0 + 4.0 * n2 * k2).sqrt();
    let t1 = a2plusb2 + Vec3::splat(cos_theta2);
    let a = (0.5 * (a2plusb2 + t0)).max(Vec3::ZERO).sqrt();
    let t2 = 2.0 * a * cos_theta;
    let rs = (t1 - t2) / (t1 + t2);

    let t3 = cos_theta2 * a2plusb2 + Vec3::splat(sin_theta2 * sin_theta2);
    let t4 = t2 * sin_theta2;
    let rp = rs * (t3 - t4) / (t3 + t4);
    MxPolarized3 { p: rp, s: rs }
}

pub fn mx_fresnel_conductor(cos_theta: f32, n: Vec3, k: Vec3) -> Vec3 {
    let r = mx_fresnel_conductor_polarized(cos_theta, n, k);
    0.5 * (r.p + r.s)
}

/// Phase shifts `(phiP, phiS)` on reflection at a conductor, Belcour and Barla 2017.
pub fn mx_fresnel_conductor_phase_polarized(cos_theta: f32, eta1: f32, eta2: Vec3, kappa2: Vec3) -> MxPolarized3 {
    let k2 = kappa2 / eta2;
    let sin_theta_sqr = Vec3::ONE - cos_theta * cos_theta;
    let a = eta2 * eta2 * (Vec3::ONE - k2 * k2) - eta1 * eta1 * sin_theta_sqr;
    let b = (a * a + mx_square_vec3(2.0 * eta2 * eta2 * k2)).sqrt();
    let u = ((a + b) / 2.0).sqrt();
    let v = Vec3::ZERO.max(((b - a) / 2.0).sqrt());

    let phi_s = atan2_vec3(2.0 * eta1 * v * cos_theta, u * u + v * v - mx_square(eta1 * cos_theta));
    let phi_p = atan2_vec3(
        2.0 * eta1 * eta2 * eta2 * cos_theta * (2.0 * k2 * u - (Vec3::ONE - k2 * k2) * v),
        mx_square_vec3(eta2 * eta2 * (Vec3::ONE + k2 * k2) * cos_theta) - eta1 * eta1 * (u * u + v * v),
    );
    MxPolarized3 { p: phi_p, s: phi_s }
}

/// CIE XYZ of the interference spectrum at optical path difference `opd` (metres), Gaussian fits.
pub fn mx_eval_sensitivity(opd: f32, shift: Vec3) -> Vec3 {
    let phase = 2.0 * MX_PI * opd;
    let val = Vec3::new(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = Vec3::new(1.6810e+06, 1.7953e+06, 2.2084e+06);
    let vr = Vec3::new(4.3278e+09, 9.3046e+09, 6.6121e+09);
    let arg = pos * phase + shift;
    let mut xyz = val
        * (2.0 * MX_PI * vr).sqrt()
        * Vec3::new(arg.x.cos(), arg.y.cos(), arg.z.cos())
        * Vec3::new((-vr.x * phase * phase).exp(), (-vr.y * phase * phase).exp(), (-vr.z * phase * phase).exp());
    xyz.x += 9.7470e-14 * (2.0 * MX_PI * 4.5282e+09f32).sqrt() * (2.2399e+06 * phase + shift.x).cos() * (-4.5282e+09 * phase * phase).exp();
    xyz / 1.0685e-7
}

/// Thin-film (Airy) Fresnel: a film of index `tf_ior` and thickness `tf_thickness` (nm) over a
/// substrate described by `fd` (dielectric and conductor use `fd.ior` / `fd.extinction`, the
/// Schlick model derives its IOR from F0), in vacuum. Belcour and Barla 2017.
pub fn mx_fresnel_airy(cos_theta: f32, fd: &MxFresnelData) -> Vec3 {
    // XYZ to CIE 1931 RGB (neutral E illuminant); columns as in the GLSL mat3 constructor.
    let xyz_to_rgb = Mat3::from_cols(
        Vec3::new(2.3706743, -0.5138850, 0.0052982),
        Vec3::new(-0.9000405, 1.4253036, -0.0146949),
        Vec3::new(-0.4706338, 0.0885814, 1.0093968),
    );

    let is_schlick = fd.model == MX_FRESNEL_MODEL_SCHLICK;

    // Assume vacuum on the outside.
    let eta1 = 1.0f32;
    let eta2 = fd.tf_ior.max(eta1);
    let eta3 = if is_schlick { mx_f0_to_ior_vec3(fd.f0) } else { fd.ior };
    let kappa3 = if is_schlick { Vec3::ZERO } else { fd.extinction };
    let cos_theta_t = (1.0 - (1.0 - mx_square(cos_theta)) * mx_square(eta1 / eta2)).sqrt();

    // First interface.
    let mut r12 = mx_fresnel_dielectric_polarized(cos_theta, eta2 / eta1);
    if cos_theta_t <= 0.0 {
        r12 = Vec2::ONE;
    }
    let t121 = Vec2::ONE - r12;

    // Second interface.
    let (r23p, r23s);
    if is_schlick {
        let f = mx_fresnel_hoffman_schlick(cos_theta_t, fd);
        // DEVIATION from MaterialX (which writes 0.5 * f here): F applies equally to both
        // polarizations, as the spec says, so a film of index 1 leaves the substrate's Fresnel
        // unchanged. MaterialX's halving is measured in tests/microfacet.rs.
        r23p = f;
        r23s = f;
    } else {
        let r = mx_fresnel_conductor_polarized(cos_theta_t, eta3 / eta2, kappa3 / eta2);
        r23p = r.p;
        r23s = r.s;
    }

    // Phase shift.
    let cos_b = (eta2 / eta1).atan().cos();
    let phi21 = Vec2::new(if cos_theta < cos_b { 0.0 } else { MX_PI }, MX_PI);
    let (phi23p, phi23s);
    if is_schlick {
        let pick = |e: f32| if e < eta2 { MX_PI } else { 0.0 };
        phi23p = Vec3::new(pick(eta3.x), pick(eta3.y), pick(eta3.z));
        phi23s = phi23p;
    } else {
        let ph = mx_fresnel_conductor_phase_polarized(cos_theta_t, eta2, eta3, kappa3);
        phi23p = ph.p;
        phi23s = ph.s;
    }
    let r123p = (r12.x * r23p).max(Vec3::ZERO).sqrt();
    let r123s = (r12.y * r23s).max(Vec3::ZERO).sqrt();

    // Iridescence term.
    let mut irid = Vec3::ZERO;

    // Optical path difference.
    let dist_meters = fd.tf_thickness * 1.0e-9;
    let opd = 2.0 * eta2 * cos_theta_t * dist_meters;

    // Parallel polarisation, m = 0 (DC term amplitude).
    let rs = (mx_square(t121.x) * r23p) / (Vec3::ONE - r12.x * r23p);
    irid += r12.x + rs;

    // m > 0 (pairs of diracs).
    let mut cm = rs - t121.x;
    for m in 1..=fd.airy_iterations {
        cm *= r123p;
        let sm = 2.0 * mx_eval_sensitivity(m as f32 * opd, m as f32 * (phi23p + Vec3::splat(phi21.x)));
        irid += cm * sm;
    }

    // Perpendicular polarisation, m = 0.
    let rp = (mx_square(t121.y) * r23s) / (Vec3::ONE - r12.y * r23s);
    irid += r12.y + rp;

    // m > 0.
    let mut cm = rp - t121.y;
    for m in 1..=fd.airy_iterations {
        cm *= r123s;
        let sm = 2.0 * mx_eval_sensitivity(m as f32 * opd, m as f32 * (phi23s + Vec3::splat(phi21.y)));
        irid += cm * sm;
    }

    // Average parallel and perpendicular polarisation.
    irid *= 0.5;

    // Back to RGB reflectance.
    (xyz_to_rgb * irid).clamp(Vec3::ZERO, Vec3::ONE)
}

pub fn mx_init_fresnel_dielectric(ior: f32, tf_thickness: f32, tf_ior: f32) -> MxFresnelData {
    MxFresnelData {
        model: MX_FRESNEL_MODEL_DIELECTRIC,
        airy: tf_thickness > 0.0,
        ior: Vec3::splat(ior),
        extinction: Vec3::ZERO,
        f0: Vec3::ZERO,
        f82: Vec3::ZERO,
        f90: Vec3::ZERO,
        exponent: 0.0,
        tf_thickness,
        tf_ior,
        airy_iterations: MX_AIRY_FRESNEL_ITERATIONS,
    }
}

pub fn mx_init_fresnel_conductor(ior: Vec3, extinction: Vec3, tf_thickness: f32, tf_ior: f32) -> MxFresnelData {
    MxFresnelData {
        model: MX_FRESNEL_MODEL_CONDUCTOR,
        airy: tf_thickness > 0.0,
        ior,
        extinction,
        f0: Vec3::ZERO,
        f82: Vec3::ZERO,
        f90: Vec3::ZERO,
        exponent: 0.0,
        tf_thickness,
        tf_ior,
        airy_iterations: MX_AIRY_FRESNEL_ITERATIONS,
    }
}

pub fn mx_init_fresnel_schlick(f0: Vec3, f82: Vec3, f90: Vec3, exponent: f32, tf_thickness: f32, tf_ior: f32) -> MxFresnelData {
    MxFresnelData {
        model: MX_FRESNEL_MODEL_SCHLICK,
        airy: tf_thickness > 0.0,
        ior: Vec3::ZERO,
        extinction: Vec3::ZERO,
        f0,
        f82,
        f90,
        exponent,
        tf_thickness,
        tf_ior,
        airy_iterations: MX_AIRY_FRESNEL_ITERATIONS,
    }
}

pub fn mx_compute_fresnel(cos_theta: f32, fd: &MxFresnelData) -> Vec3 {
    if fd.airy {
        mx_fresnel_airy(cos_theta, fd)
    } else if fd.model == MX_FRESNEL_MODEL_DIELECTRIC {
        Vec3::splat(mx_fresnel_dielectric(cos_theta, fd.ior.x))
    } else if fd.model == MX_FRESNEL_MODEL_CONDUCTOR {
        mx_fresnel_conductor(cos_theta, fd.ior, fd.extinction)
    } else {
        mx_fresnel_hoffman_schlick(cos_theta, fd)
    }
}

/// Directional albedo of single-scatter GGX for the Fresnel model in `fd`.
pub fn mx_ggx_dir_albedo_fd(n_dot_v: f32, alpha: f32, fd: &MxFresnelData) -> Vec3 {
    if fd.airy {
        // Blend between the mirror (alpha = 0) and the rough case, keeping angular colour variation.
        let mirror_dir_albedo = mx_compute_fresnel(n_dot_v, fd);
        let f0 = mx_fresnel_airy(1.0, fd);
        let rough_dir_albedo = mx_ggx_dir_albedo(n_dot_v, alpha, f0, Vec3::ONE);
        mix3(mirror_dir_albedo, rough_dir_albedo, alpha.sqrt())
    } else if fd.model == MX_FRESNEL_MODEL_DIELECTRIC {
        Vec3::splat(mx_ggx_dir_albedo_dielectric(n_dot_v, alpha, fd.ior.x))
    } else if fd.model == MX_FRESNEL_MODEL_CONDUCTOR {
        let f0 = mx_fresnel_conductor(1.0, fd.ior, fd.extinction);
        mx_ggx_dir_albedo(n_dot_v, alpha, f0, Vec3::ONE)
    } else {
        mx_ggx_dir_albedo(n_dot_v, alpha, fd.f0, fd.f90)
    }
}

/// Cosine-weighted hemispherical average of the Fresnel reflectance. The constant 1/21 is exact
/// for a Schlick term with exponent 5 (`2 / ((n + 1) (n + 2))` for exponent n), so it is an
/// approximation for the dielectric, conductor and airy models.
pub fn mx_fresnel_average(fd: &MxFresnelData) -> Vec3 {
    let f0 = mx_compute_fresnel(1.0, fd);
    let mut f90 = Vec3::ONE;
    if fd.model == MX_FRESNEL_MODEL_SCHLICK && !fd.airy {
        f90 = fd.f90;
    }
    if fd.model == MX_FRESNEL_MODEL_DIELECTRIC && !fd.airy {
        f90 = Vec3::splat(mx_dielectric_f90(fd.ior.x));
    }
    f0 + (f90 - f0) * 0.047619047619047616
}

/// Multiple-scattering energy compensation factor (Turquin 2019, eqs. 14 and 16): multiply the
/// single-scatter GGX BRDF by this.
pub fn mx_ggx_energy_compensation(n_dot_v: f32, alpha: f32, fd: &MxFresnelData) -> Vec3 {
    let fss = mx_fresnel_average(fd);
    let ess = mx_ggx_dir_albedo_scalar(n_dot_v, alpha, 1.0, 1.0);
    1.0 + fss * (1.0 - ess) / ess
}

// ---------------------------------------------------------------------------------------------
// Diffuse.
// ---------------------------------------------------------------------------------------------

/// NEW: Lambert BRDF, `color / pi`.
pub fn mx_lambert_diffuse(color: Vec3) -> Vec3 {
    color * MX_PI_INV
}

/// Hemispherical albedo of the Fujii Oren-Nayar single-scatter lobe at view cosine `cos_theta`,
/// roughness sigma in [0, 1]. NaN at `cos_theta` = 0.
pub fn mx_oren_nayar_fujii_diffuse_dir_albedo(cos_theta: f32, roughness: f32) -> f32 {
    let a = 1.0 / (1.0 + MX_FUJII_CONSTANT_1 * roughness);
    let b = roughness * a;
    let si = (1.0 - mx_square(cos_theta)).max(0.0).sqrt();
    let g = si * (cos_theta.clamp(-1.0, 1.0).acos() - si * cos_theta) + 2.0 * ((si / cos_theta) * (1.0 - si * si * si) - si) / 3.0;
    a + (b * g * MX_PI_INV)
}

pub fn mx_oren_nayar_fujii_diffuse_avg_albedo(roughness: f32) -> f32 {
    let a = 1.0 / (1.0 + MX_FUJII_CONSTANT_1 * roughness);
    a * (1.0 + MX_FUJII_CONSTANT_2 * roughness)
}

/// EON energy-compensated Oren-Nayar (OpenPBR Surface). Returns `f * pi`: MaterialX multiplies
/// by `n.l / pi` afterwards. `l_dot_v` is the raw l.v (MaterialX's wrapper clamps it to
/// `[1e-8, 1]`, which changes s when l.v < 0; this function does not).
pub fn mx_oren_nayar_compensated_diffuse(n_dot_v: f32, n_dot_l: f32, l_dot_v: f32, roughness: f32, color: Vec3) -> Vec3 {
    let s = l_dot_v - n_dot_l * n_dot_v;
    let mut stinv = s;
    if s > 0.0 {
        stinv = s / n_dot_l.max(n_dot_v);
    }

    // Single-scatter lobe.
    let a = 1.0 / (1.0 + MX_FUJII_CONSTANT_1 * roughness);
    let lobe_single_scatter = color * a * (1.0 + roughness * stinv);

    // Multi-scatter lobe.
    let dir_albedo_v = mx_oren_nayar_fujii_diffuse_dir_albedo(n_dot_v, roughness);
    let dir_albedo_l = mx_oren_nayar_fujii_diffuse_dir_albedo(n_dot_l, roughness);
    let avg_albedo = mx_oren_nayar_fujii_diffuse_avg_albedo(roughness);
    let color_multi_scatter = mx_square_vec3(color) * avg_albedo / (Vec3::ONE - color * (0.0f32).max(1.0 - avg_albedo));
    let lobe_multi_scatter = color_multi_scatter * MX_FLOAT_EPS.max(1.0 - dir_albedo_v) * MX_FLOAT_EPS.max(1.0 - dir_albedo_l) / MX_FLOAT_EPS.max(1.0 - avg_albedo);

    lobe_single_scatter + lobe_multi_scatter
}

/// Directional albedo of the EON BRDF (analytic, same model).
pub fn mx_oren_nayar_compensated_diffuse_dir_albedo(cos_theta: f32, roughness: f32, color: Vec3) -> Vec3 {
    let dir_albedo = mx_oren_nayar_fujii_diffuse_dir_albedo(cos_theta, roughness);
    let avg_albedo = mx_oren_nayar_fujii_diffuse_avg_albedo(roughness);
    let color_multi_scatter = mx_square_vec3(color) * avg_albedo / (Vec3::ONE - color * (0.0f32).max(1.0 - avg_albedo));
    mix3(color_multi_scatter, color, dir_albedo)
}

// ---------------------------------------------------------------------------------------------
// Sheen: Zeltner, Burley and Chiang 2022 (LTC), fits by MaterialX from tizian/ltc-sheen.
// ---------------------------------------------------------------------------------------------

pub fn mx_cosine_hemisphere_pdf(cos_theta: f32) -> f32 {
    cos_theta.max(0.0) * MX_PI_INV
}

/// Orthonormal basis with z = n (Duff et al. 2017); columns are `(x, y, n)`.
pub fn mx_orthonormal_basis(n: Vec3) -> Mat3 {
    let sgn = if n.z < 0.0 { -1.0f32 } else { 1.0 };
    let a = -1.0 / (sgn + n.z);
    let b = n.x * n.y * a;
    let x = Vec3::new(1.0 + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
    let y = Vec3::new(b, sgn + n.y * n.y * a, -n.y);
    Mat3::from_cols(x, y, n)
}

/// Gaussian fit to the directional albedo of the sheen lobe; `x` = n.v, `y` = roughness in
/// [0.01, 1].
pub fn mx_zeltner_sheen_dir_albedo(x: f32, y: f32) -> f32 {
    let s = y * (0.0206607 + 1.58491 * y) / (0.0379424 + y * (1.32227 + y));
    let m = y * (-0.193854 + y * (-1.14885 + y * (1.7932 - 0.95943 * y * y))) / (0.046391 + y);
    let o = y * (0.000654023 + (-0.0207818 + 0.119681 * y) * y) / (1.26264 + y * (-1.92021 + y));
    (-0.5 * mx_square((x - m) / s)).exp() / (s * 2.5066282746310002) + o
}

pub fn mx_zeltner_sheen_ltc_a_inv(x: f32, y: f32) -> f32 {
    (2.58126 * x + 0.813703 * y) * y / (1.0 + 0.310327 * x * x + 2.60994 * x * y)
}

pub fn mx_zeltner_sheen_ltc_b_inv(x: f32, y: f32) -> f32 {
    (1.0 - x).sqrt() * (y - 1.0) * y * y * y / (0.0000254053 + 1.71228 * x - 1.71506 * x * y + 1.34174 * y * y)
}

/// Basis `(x, y, n)` with x the unit projection of v onto the tangent plane. v and n are unit.
pub fn mx_orthonormal_basis_ltc(v: Vec3, n: Vec3, n_dot_v: f32) -> Mat3 {
    let mut x = v - n * n_dot_v;
    let len_sqr = x.dot(x);
    if len_sqr > 0.0 {
        x *= 1.0 / len_sqr.sqrt();
        let y = n.cross(x);
        return Mat3::from_cols(x, y, n);
    }
    // v == n: any orthonormal basis will do.
    mx_orthonormal_basis(n)
}

/// Cosine-weighted LTC lobe, a pdf over l (integrates to 1 over the hemisphere). Multiply by
/// the directional albedo ([`mx_zeltner_sheen_dir_albedo`]) and the colour yourself. `roughness`
/// must be clamped to [0.01, 1] by the caller (as MaterialX's `sheen_bsdf` does). Not
/// reciprocal.
pub fn mx_zeltner_sheen_brdf(l: Vec3, v: Vec3, n: Vec3, n_dot_v: f32, roughness: f32) -> f32 {
    let to_ltc = mx_orthonormal_basis_ltc(v, n, n_dot_v).transpose();
    let w = to_ltc * l;

    let a_inv = mx_zeltner_sheen_ltc_a_inv(n_dot_v, roughness);
    let b_inv = mx_zeltner_sheen_ltc_b_inv(n_dot_v, roughness);

    // Transform w to the original configuration (clamped cosine).
    let wo = Vec3::new(a_inv * w.x + b_inv * w.z, a_inv * w.y, w.z);
    let len_sqr = wo.dot(wo);

    mx_cosine_hemisphere_pdf(wo.z) * mx_square(a_inv / len_sqr)
}
