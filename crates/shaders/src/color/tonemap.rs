//! Rust mirror of `wesl/color/tonemap.wesl` ([`super::TONEMAP`]).
//!
//! Same functions, same operation order, same decimal constants as the shader, in `f32`.
//! Results are bit-exact only where the platform's `exp`/`pow`/`log2` agree with the GPU's, so
//! the GPU conformance test (`tools/conformance/tests/tonemap.rs`) measures and bounds the
//! difference instead of assuming it is zero.
//!
//! # Contract
//!
//! - **Input**: linear Rec.709 (sRGB primaries) scene radiance *after exposure*, i.e.
//!   radiance × pre-exposure × exposure compensation (decision 0008 §5). Middle grey is 0.18;
//!   1.0 is not white. Non-negative and finite; negative input is not supported.
//! - **Output**: display-linear Rec.709 in `[0, 1]`, before [`srgb_encode`]. Every operator
//!   maps black to black.
//!
//! Sources and licences are in the header of the shader file and in `THIRD_PARTY.md`.

// The literals are copied digit for digit from the shader (and, there, from the sources), so
// that both sides parse to the same f32; trimming them for clippy would break that audit.
#![allow(clippy::excessive_precision)]

use glam::{Vec2, Vec3};

/// Relative luminance of linear Rec.709 `rgb`.
pub fn luminance_rec709(rgb: Vec3) -> f32 {
    rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

fn map(v: Vec3, f: impl Fn(f32) -> f32) -> Vec3 {
    Vec3::new(f(v.x), f(v.y), f(v.z))
}

fn saturate(v: Vec3) -> Vec3 {
    v.clamp(Vec3::ZERO, Vec3::ONE)
}

/// Linear to sRGB-encoded (IEC 61966-2-1, piecewise), clamping the input to `[0, 1]`.
pub fn srgb_encode(linear: Vec3) -> Vec3 {
    let c = saturate(linear);
    map(c, |c| if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(0.4166666666666667) - 0.055 })
}

/// sRGB-encoded to linear, clamping the input to `[0, 1]`.
pub fn srgb_decode(encoded: Vec3) -> Vec3 {
    let c = saturate(encoded);
    map(c, |c| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) })
}

/// Reinhard applied to luminance, keeping hue and saturation; `rgb / (1 + L)`.
pub fn tonemap_reinhard_luminance(rgb: Vec3) -> Vec3 {
    let l = luminance_rec709(rgb);
    saturate(rgb * (1.0 / (1.0 + l)))
}

fn aces_fit(v: Vec3) -> Vec3 {
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    a / b
}

/// Stephen Hill's fit of the ACES RRT and ODT (as in BakingLab and Bevy).
pub fn tonemap_aces_fitted(rgb: Vec3) -> Vec3 {
    let c = Vec3::new(
        rgb.dot(Vec3::new(0.59719, 0.35458, 0.04823)),
        rgb.dot(Vec3::new(0.07600, 0.90834, 0.01566)),
        rgb.dot(Vec3::new(0.02840, 0.13383, 0.83777)),
    );
    let f = aces_fit(c);
    let o = Vec3::new(
        f.dot(Vec3::new(1.60475, -0.53108, -0.07367)),
        f.dot(Vec3::new(-0.10208, 1.10813, -0.00605)),
        f.dot(Vec3::new(-0.00327, -0.07276, 1.07602)),
    );
    saturate(o)
}

/// Khronos PBR Neutral: identity for most of the range after a toe, then highlight compression
/// toward 1 with desaturation. Apache-2.0, Copyright 2024 The Khronos Group Inc.; modified
/// (translated); see the shader header.
pub fn tonemap_khronos_pbr_neutral(rgb: Vec3) -> Vec3 {
    let start_compression = 0.76_f32;
    let desaturation = 0.15_f32;
    let d = 0.24_f32;

    let x = rgb.x.min(rgb.y.min(rgb.z));
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let offset_color = rgb - offset;

    let peak = offset_color.x.max(offset_color.y.max(offset_color.z));
    if peak < start_compression {
        return offset_color;
    }

    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    let scaled = offset_color * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    scaled * (1.0 - g) + Vec3::splat(new_peak) * g
}

fn sbdt_curve(v: f32) -> f32 {
    1.0 - (-v).exp()
}

/// Tomasz Stachowiak's SomewhatBoringDisplayTransform (Bevy), analytic.
pub fn tonemap_somewhat_boring_display_transform(rgb: Vec3) -> Vec3 {
    let ycbcr = Vec3::new(
        rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722)),
        rgb.dot(Vec3::new(-0.1146, -0.3854, 0.5)),
        rgb.dot(Vec3::new(0.5, -0.4542, -0.0458)),
    );

    let bt = sbdt_curve(Vec2::new(ycbcr.y, ycbcr.z).length() * 2.4);
    let mut desat = ((bt - 0.7) * 0.8).max(0.0);
    desat *= desat;

    let desat_col = rgb * (1.0 - desat) + Vec3::splat(ycbcr.x) * desat;

    let tm_luma = sbdt_curve(ycbcr.x);
    let tm0 = rgb * (tm_luma / luminance_rec709(rgb).max(1e-5)).max(0.0);
    let tm1 = map(desat_col, sbdt_curve);

    let w = bt * bt;
    let mixed = tm0 * (1.0 - w) + tm1 * w;
    saturate(mixed * 0.97)
}

fn agx_contrast(x: Vec3) -> Vec3 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
}

/// AgX (default look), analytic polynomial form by Benjamin Wrensch (MIT); design by Troy
/// Sobotka. See the shader header and `THIRD_PARTY.md` for the upstream-licence caveat.
pub fn tonemap_agx(rgb: Vec3) -> Vec3 {
    let min_ev = -12.47393_f32;
    let max_ev = 4.026069_f32;

    let v = rgb.max(Vec3::ZERO);
    let inset = Vec3::new(
        v.dot(Vec3::new(0.842479062253094, 0.0784335999999992, 0.0792237451477643)),
        v.dot(Vec3::new(0.0423282422610123, 0.878468636469772, 0.0791661274605434)),
        v.dot(Vec3::new(0.0423756549057051, 0.0784336, 0.879142973793104)),
    );

    let logged = map(inset.max(Vec3::splat(1e-10)), f32::log2).clamp(Vec3::splat(min_ev), Vec3::splat(max_ev));
    let normalized = (logged - min_ev) / (max_ev - min_ev);
    let sig = agx_contrast(normalized).max(Vec3::ZERO);

    let outset = Vec3::new(
        sig.dot(Vec3::new(1.19687900512017, -0.0980208811401368, -0.0990297440797205)),
        sig.dot(Vec3::new(-0.0528968517574562, 1.15190312990417, -0.0989611768448433)),
        sig.dot(Vec3::new(-0.0529716355144438, -0.0980434501171241, 1.15107367264116)),
    );
    saturate(map(outset.max(Vec3::ZERO), |c| c.powf(2.2)))
}

/// Per-channel exponential shoulder, `1 - exp(-rgb)`, used by Explorer's fixture captures.
pub fn tonemap_exponential(rgb: Vec3) -> Vec3 {
    Vec3::ONE - map(rgb, |value| (-value).exp())
}

/// The display transforms in this module, for tables, tests and the Output-phase feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operator {
    ReinhardLuminance,
    AcesFitted,
    KhronosPbrNeutral,
    SomewhatBoringDisplayTransform,
    Agx,
    Exponential,
}

impl Operator {
    pub const ALL: [Operator; 6] =
        [Self::ReinhardLuminance, Self::AcesFitted, Self::KhronosPbrNeutral, Self::SomewhatBoringDisplayTransform, Self::Agx, Self::Exponential];

    /// The WGSL function of this operator in [`super::TONEMAP`].
    pub fn wgsl_name(self) -> &'static str {
        match self {
            Self::ReinhardLuminance => "tonemap_reinhard_luminance",
            Self::AcesFitted => "tonemap_aces_fitted",
            Self::KhronosPbrNeutral => "tonemap_khronos_pbr_neutral",
            Self::SomewhatBoringDisplayTransform => "tonemap_somewhat_boring_display_transform",
            Self::Agx => "tonemap_agx",
            Self::Exponential => "tonemap_exponential",
        }
    }

    /// Applies the operator: linear scene-referred (after exposure) to display-linear `[0, 1]`.
    pub fn apply(self, rgb: Vec3) -> Vec3 {
        match self {
            Self::ReinhardLuminance => tonemap_reinhard_luminance(rgb),
            Self::AcesFitted => tonemap_aces_fitted(rgb),
            Self::KhronosPbrNeutral => tonemap_khronos_pbr_neutral(rgb),
            Self::SomewhatBoringDisplayTransform => tonemap_somewhat_boring_display_transform(rgb),
            Self::Agx => tonemap_agx(rgb),
            Self::Exponential => tonemap_exponential(rgb),
        }
    }
}
