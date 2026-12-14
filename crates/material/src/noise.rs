//! Rust mirror of `noise.wesl`: deterministic lattice noise, analytic gradients and footprint
//! filtering used by the procedural material functions.
//!
//! The hash is integer-exact between Rust and WGSL. Floating-point noise interpolation follows
//! the same operation order on both sides; conformance bounds cover the remaining transcendental/
//! rounding differences of downstream users, not a different noise signal.

use glam::Vec3;

/// One lattice noise value and its analytic gradient per unit input coordinate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Noise3 {
    /// Interpolated value in `[0, 1]`.
    pub value: f32,
    /// `d(value)/dp` in the noise input's units.
    pub gradient: Vec3,
}

/// A filtered fractal noise sum. `value` and `gradient` are in caller units; when the input is
/// metres and amplitude is in metres, `gradient` is dimensionless height slope.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FilteredFbm3 {
    /// Height/field value after per-octave filtering.
    pub value: f32,
    /// Analytic spatial derivative of the retained detail.
    pub gradient: Vec3,
    /// Estimated slope variance of detail removed by the footprint filter. This is a LEAN-like
    /// aggregate, folded into microfacet roughness instead of being sampled as noise.
    pub folded_slope_variance: f32,
}

/// Mean-square slope coefficient of the lattice noise used for unresolved octaves. It is an
/// intentional filtering estimate, not a fitted visual gain.
pub const FBM_FOLDED_SLOPE_COEFFICIENT: f32 = 0.35;

/// Largest resolved heightfield slope (rise over run) produced by procedural normal detail. The
/// value is a hemispherical-normal bound, not a filter: about 76° from the geometric normal. It
/// prevents extreme but otherwise valid parameter combinations from representing impossible
/// overhanging heightfields.
pub const MAX_HEIGHTFIELD_SLOPE: f32 = 4.0;

/// Reciprocal refined with fused multiply-add in exactly the same operation sequence as WGSL.
/// Shader compilers do not guarantee how they lower division, while noise phases amplify any
/// reciprocal difference by large lattice coordinates. Starting from the platform division is
/// sufficient here because two Newton corrections converge it to the same f32 neighbourhood; the
/// refined value, not the platform-specific seed, is what callers use.
#[inline]
pub fn refined_reciprocal(x: f32) -> f32 {
    let y0 = 1.0 / x;
    let e0 = (-x).mul_add(y0, 1.0);
    let y1 = y0.mul_add(e0, y0);
    let e1 = (-x).mul_add(y1, 1.0);
    y1.mul_add(e1, y1)
}

fn mix1(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

/// Integer lattice hash, mirrored bit-for-bit in WGSL.
pub fn hash3i(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = seed
        ^ (x as u32).wrapping_mul(0x8da6b343)
        ^ (y as u32).wrapping_mul(0xd8163841)
        ^ (z as u32).wrapping_mul(0xcb1ab31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a2d39);
    h ^= h >> 15;
    h
}

/// Hash to `[0, 1]` with 24 exact mantissa bits.
pub fn hash_unit(h: u32) -> f32 {
    (h & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
}

fn lattice(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    hash_unit(hash3i(x, y, z, seed))
}

/// Trilinearly interpolated value noise with exact analytic derivatives. The input scale is the
/// caller's choice; dividing a metre position by a feature size before the call means the
/// returned gradient must also be divided by that feature size.
pub fn noise3(p: Vec3, seed: u32) -> Noise3 {
    let pf = p.floor();
    let i = pf.as_ivec3();
    let f = p - pf;
    let u = f * f * (Vec3::splat(3.0) - f * 2.0);
    let du = f * (Vec3::splat(1.0) - f) * 6.0;

    let (x, y, z) = (i.x, i.y, i.z);
    let c000 = lattice(x, y, z, seed);
    let c100 = lattice(x + 1, y, z, seed);
    let c010 = lattice(x, y + 1, z, seed);
    let c110 = lattice(x + 1, y + 1, z, seed);
    let c001 = lattice(x, y, z + 1, seed);
    let c101 = lattice(x + 1, y, z + 1, seed);
    let c011 = lattice(x, y + 1, z + 1, seed);
    let c111 = lattice(x + 1, y + 1, z + 1, seed);

    let x00 = mix1(c000, c100, u.x);
    let x10 = mix1(c010, c110, u.x);
    let x01 = mix1(c001, c101, u.x);
    let x11 = mix1(c011, c111, u.x);
    let y0 = mix1(x00, x10, u.y);
    let y1 = mix1(x01, x11, u.y);
    let value = mix1(y0, y1, u.z);

    let dx00 = (c100 - c000) * du.x;
    let dx10 = (c110 - c010) * du.x;
    let dx01 = (c101 - c001) * du.x;
    let dx11 = (c111 - c011) * du.x;
    let dx0 = mix1(dx00, dx10, u.y);
    let dx1 = mix1(dx01, dx11, u.y);
    let gx = mix1(dx0, dx1, u.z);

    let dy00 = (c010 - c000) * du.y;
    let dy10 = (c110 - c100) * du.y;
    let dy01 = (c011 - c001) * du.y;
    let dy11 = (c111 - c101) * du.y;
    let dy0 = mix1(dy00, dy10, u.x);
    let dy1 = mix1(dy01, dy11, u.x);
    let gy = mix1(dy0, dy1, u.z);

    let dz00 = (c001 - c000) * du.z;
    let dz10 = (c101 - c100) * du.z;
    let dz01 = (c011 - c010) * du.z;
    let dz11 = (c111 - c110) * du.z;
    let dz0 = mix1(dz00, dz10, u.x);
    let dz1 = mix1(dz01, dz11, u.x);
    let gz = mix1(dz0, dz1, u.y);

    Noise3 {
        value,
        gradient: Vec3::new(gx, gy, gz),
    }
}

/// Sine of a phase measured in turns, with integer turns removed before the transcendental
/// evaluation. Keeping periodic phases in turns avoids error accumulation from a separate
/// radians conversion in large material coordinates. The derivative of the caller's phase is
/// unchanged; callers still multiply by `TAU` when differentiating the sine/cosine.
#[inline]
pub fn periodic_sin_turns(phase: f32) -> f32 {
    (std::f32::consts::TAU * (phase - phase.floor())).sin()
}

/// Cosine counterpart of [`periodic_sin_turns`].
#[inline]
pub fn periodic_cos_turns(phase: f32) -> f32 {
    (std::f32::consts::TAU * (phase - phase.floor())).cos()
}

/// Standard cubic smoothstep, written explicitly so CPU and WGSL use the same polynomial.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Detail visibility for a feature of `feature_m` at a pixel footprint. One at feature sizes of
/// at least two pixels, zero at one pixel or below, cubic in between.
pub fn filter_weight(feature_m: f32, footprint_m: f32) -> f32 {
    if footprint_m <= 0.0 {
        return 1.0;
    }
    // Mirror of `material_filter_weight` in noise.wesl: reconstruction-limited ramp, see the
    // shader for why detail at 1–2 px per wavelength must not shade.
    smoothstep(2.25, 4.0, feature_m / footprint_m.max(1e-6))
}

/// A small fixed-persistence fractal sum with per-octave footprint filtering. `base_scale_m` is
/// the first lattice cell size and `base_amplitude_m` the first height amplitude. Each octave
/// halves scale and amplitude. Removed octaves contribute `0.35 · (amplitude / scale)^2` of
/// estimated slope variance in proportion to their faded-out energy.
pub fn filtered_fbm3(
    p: Vec3,
    footprint_m: f32,
    base_scale_m: f32,
    base_amplitude_m: f32,
    octaves: u32,
    seed: u32,
) -> FilteredFbm3 {
    let mut out = FilteredFbm3::default();
    let mut scale = base_scale_m;
    let mut amplitude = base_amplitude_m;
    for i in 0..octaves {
        let w = filter_weight(scale, footprint_m);
        if w > 0.0 {
            // Multiplication by the same reciprocal on both implementations is more portable than
            // relying on shader division lowering at large lattice coordinates.
            let inv_scale = refined_reciprocal(scale);
            let n = noise3(
                p * inv_scale,
                seed.wrapping_add(i.wrapping_mul(0x9e37_79b9)),
            );
            let centred = n.value * 2.0 - 1.0;
            out.value += w * amplitude * centred;
            out.gradient += w * amplitude * 2.0 * n.gradient * inv_scale;
        }
        // Subpixel octaves still contribute their analytic slope energy to roughness even when
        // the noise itself is not evaluated. This is exactly the w=0 limit of the same filter.
        let slope = amplitude / scale;
        out.folded_slope_variance += (1.0 - w * w) * slope * slope * FBM_FOLDED_SLOPE_COEFFICIENT;
        scale *= 0.5;
        amplitude *= 0.5;
    }
    out
}

/// Fold unresolved slope variance into an OpenPBR-style roughness. GGX alpha is roughness², so
/// slope variances add in alpha²: `roughness^4 + variance`, then the fourth root returns to
/// roughness units.
pub fn folded_roughness(base_roughness: f32, folded_slope_variance: f32) -> f32 {
    let a2 = base_roughness.powi(4) + folded_slope_variance.max(0.0);
    a2.max(0.0).sqrt().sqrt()
}
