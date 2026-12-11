//! Rust mirror of `wesl/pbr/brdf.wesl` ([`super::BRDF`]).
//!
//! Same functions, same operation order, same decimal constants as the shader, in `f32`.
//! Bit-exact only where the platform's `pow`/`exp2`/`sqrt` agree with the GPU's.
//!
//! Ported from Bevy v0.20.1, `crates/bevy_pbr/src/render/pbr_lighting.wesl`, MIT OR Apache-2.0
//! (Copyright Bevy Contributors): `D_GGX`, `D_GGX_anisotropic`, `V_SmithGGXCorrelated`,
//! `V_GGX_anisotropic`, `F_Schlick`, `F_Schlick_vec`, `fresnel`, `specular_multiscatter`,
//! `Fd_Burley`, `F_AB` (polynomial branch), `EnvBRDFApprox`, `perceptualRoughnessToRoughness`.
//! [`brdf_direct`] is new here. The shader header lists the Bevy line of each function and the
//! numerical guards; it is the reference for both files.
//!
//! # Conventions
//!
//! - `perceptual_roughness` is the material value; `roughness` (alpha) is
//!   [`perceptual_roughness_to_roughness`] of it. [`d_ggx`], [`v_smith_ggx_correlated`] and
//!   [`fd_burley`] take alpha; [`f_ab`] takes the perceptual value.
//! - All cosines are pre-clamped to `[0, 1]` by the caller; `n_dot_v` additionally `>= 1e-4`
//!   for [`brdf_direct`] (as Bevy does at its call site).
//! - BRDF values are in 1/sr and are not multiplied by `n_dot_l` or light colour.

use glam::{Vec2, Vec3, Vec4};
use std::f32::consts::PI;

/// Diffuse and specular reflectance kept apart (decision 0008 section 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrdfSplit {
    pub diffuse: Vec3,
    pub specular: Vec3,
}

fn saturate(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

/// Bevy `perceptualRoughnessToRoughness`: `clamp(p, 0.089, 1)^2`, so alpha >= 0.007921.
pub fn perceptual_roughness_to_roughness(perceptual_roughness: f32) -> f32 {
    let clamped = perceptual_roughness.clamp(0.089, 1.0);
    clamped * clamped
}

/// Bevy `D_GGX`. `roughness` is alpha and must be > 0 (0/0 at alpha = 0, `n_dot_h` = 1).
pub fn d_ggx(roughness: f32, n_dot_h: f32) -> f32 {
    let one_minus_n_dot_h_squared = 1.0 - n_dot_h * n_dot_h;
    let a = n_dot_h * roughness;
    let k = roughness / (one_minus_n_dot_h_squared + a * a);
    k * k * (1.0 / PI)
}

/// Bevy `D_GGX_anisotropic` (KHR_materials_anisotropy).
pub fn d_ggx_anisotropic(at: f32, ab: f32, n_dot_h: f32, t_dot_h: f32, b_dot_h: f32) -> f32 {
    let a2 = at * ab;
    let f = Vec3::new(ab * t_dot_h, at * b_dot_h, a2 * n_dot_h);
    let w2 = a2 / f.dot(f);
    a2 * w2 * w2 * (1.0 / PI)
}

/// Bevy `V_SmithGGXCorrelated`. `roughness` is alpha. Infinite when both cosines are 0.
pub fn v_smith_ggx_correlated(roughness: f32, n_dot_v: f32, n_dot_l: f32) -> f32 {
    let a2 = roughness * roughness;
    let lambda_v = n_dot_l * ((n_dot_v - a2 * n_dot_v) * n_dot_v + a2).sqrt();
    let lambda_l = n_dot_v * ((n_dot_l - a2 * n_dot_l) * n_dot_l + a2).sqrt();
    0.5 / (lambda_v + lambda_l)
}

/// Bevy `V_GGX_anisotropic`, argument order as in Bevy; saturated.
#[allow(clippy::too_many_arguments)]
pub fn v_ggx_anisotropic(at: f32, ab: f32, n_dot_l: f32, n_dot_v: f32, b_dot_v: f32, t_dot_v: f32, t_dot_l: f32, b_dot_l: f32) -> f32 {
    let ggx_v = n_dot_l * Vec3::new(at * t_dot_v, ab * b_dot_v, n_dot_v).length();
    let ggx_l = n_dot_v * Vec3::new(at * t_dot_l, ab * b_dot_l, n_dot_l).length();
    saturate(0.5 / (ggx_v + ggx_l))
}

/// Bevy `F_Schlick_vec`: `f0 + (f90 - f0) (1 - v.h)^5`.
pub fn f_schlick_vec(f0: Vec3, f90: f32, v_dot_h: f32) -> Vec3 {
    f0 + (f90 - f0) * (1.0 - v_dot_h).powf(5.0)
}

/// Bevy `F_Schlick`, scalar.
pub fn f_schlick(f0: f32, f90: f32, v_dot_h: f32) -> f32 {
    f0 + (f90 - f0) * (1.0 - v_dot_h).powf(5.0)
}

/// Bevy `fresnel`: Schlick with `f90 = saturate(dot(f0, 16.5))` (Bevy's `50 * 0.33`).
pub fn fresnel(f0: Vec3, l_dot_h: f32) -> Vec3 {
    let f90 = saturate(f0.dot(Vec3::splat(16.5)));
    f_schlick_vec(f0, f90, l_dot_h)
}

/// Bevy `specular_multiscatter` with plain arguments (see the shader header).
pub fn specular_multiscatter(d: f32, v: f32, f: Vec3, f0: Vec3, f_ab: Vec2, specular_intensity: f32) -> Vec3 {
    let mut fr = (specular_intensity * d * v) * f;
    fr *= 1.0 + f0 * (1.0 / (f_ab.x + f_ab.y) - 1.0);
    fr
}

/// Bevy `Fd_Burley`, without the diffuse colour. `roughness` is alpha.
pub fn fd_burley(roughness: f32, n_dot_v: f32, n_dot_l: f32, l_dot_h: f32) -> f32 {
    let f90 = 0.5 + 2.0 * roughness * l_dot_h * l_dot_h;
    let light_scatter = f_schlick(1.0, f90, n_dot_l);
    let view_scatter = f_schlick(1.0, f90, n_dot_v);
    light_scatter * view_scatter * (1.0 / PI)
}

/// Bevy `F_AB`, polynomial branch: scale and bias of the split-sum, each >= 0.00005.
/// Takes the perceptual roughness.
pub fn f_ab(perceptual_roughness: f32, n_dot_v: f32) -> Vec2 {
    let c0 = Vec4::new(-1.0, -0.0275, -0.572, 0.022);
    let c1 = Vec4::new(1.0, 0.0425, 1.04, -0.04);
    let r = perceptual_roughness * c0 + c1;
    let a004 = (r.x * r.x).min((-9.28 * n_dot_v).exp2()) * r.x + r.y;
    let f_ab_epsilon = 0.00005;
    (Vec2::new(-1.04, 1.04) * a004 + Vec2::new(r.z, r.w)).max(Vec2::splat(f_ab_epsilon))
}

/// Bevy `EnvBRDFApprox`: `f0 * scale + bias`.
pub fn env_brdf_approx(f0: Vec3, f_ab: Vec2) -> Vec3 {
    f0 * f_ab.x + f_ab.y
}

/// The standard direct-light model (new here; composes Bevy's `specular` and `Fd_Burley` with
/// `specular_intensity = 1`). See the shader header for the contract: the result is the BRDF in
/// 1/sr, not multiplied by `n_dot_l` or the light colour; `n_dot_v >= 1e-4`.
pub fn brdf_direct(n_dot_v: f32, n_dot_l: f32, n_dot_h: f32, l_dot_h: f32, perceptual_roughness: f32, f0: Vec3, diffuse_color: Vec3) -> BrdfSplit {
    let roughness = perceptual_roughness_to_roughness(perceptual_roughness);
    let ab = f_ab(perceptual_roughness, n_dot_v);

    let d = d_ggx(roughness, n_dot_h);
    let v = v_smith_ggx_correlated(roughness, n_dot_v, n_dot_l);
    let f = fresnel(f0, l_dot_h);

    BrdfSplit {
        specular: specular_multiscatter(d, v, f, f0, ab, 1.0),
        diffuse: diffuse_color * fd_burley(roughness, n_dot_v, n_dot_l, l_dot_h),
    }
}
