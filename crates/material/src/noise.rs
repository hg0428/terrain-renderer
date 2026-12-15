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

/// Per-corner pseudo-random gradient direction in the cube `[-1, 1]^3` from bit slices of the
/// same integer hash as the value noise. Components are not normalised: identical bit-exact
/// arithmetic on CPU and GPU matters more here than exact isotropy of the direction distribution.
fn gradient_dir(x: i32, y: i32, z: i32, seed: u32) -> Vec3 {
    let h = hash3i(x, y, z, seed);
    const SCALE: f32 = 2.0 / 1023.0;
    Vec3::new(
        (h & 1023) as f32 * SCALE - 1.0,
        ((h >> 10) & 1023) as f32 * SCALE - 1.0,
        ((h >> 20) & 1023) as f32 * SCALE - 1.0,
    )
}

/// Perlin-style gradient noise in roughly `[-1, 1]` with exact analytic derivatives per input
/// unit. Value noise's interpolated gradient is forced to zero on every lattice plane, so a
/// heightfield built from it shades as an axis-aligned quilt of rectangular patches; gradient
/// noise has continuous non-degenerate derivatives everywhere and no lattice-aligned structure.
/// Uses the quintic interpolant so the second derivative is continuous as well.
pub fn gradient_noise3(p: Vec3, seed: u32) -> Noise3 {
    let pf = p.floor();
    let i = pf.as_ivec3();
    let f = p - pf;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = f * f * (f * (f - 2.0) + 1.0) * 30.0;

    let (x, y, z) = (i.x, i.y, i.z);
    let g000 = gradient_dir(x, y, z, seed);
    let g100 = gradient_dir(x + 1, y, z, seed);
    let g010 = gradient_dir(x, y + 1, z, seed);
    let g110 = gradient_dir(x + 1, y + 1, z, seed);
    let g001 = gradient_dir(x, y, z + 1, seed);
    let g101 = gradient_dir(x + 1, y, z + 1, seed);
    let g011 = gradient_dir(x, y + 1, z + 1, seed);
    let g111 = gradient_dir(x + 1, y + 1, z + 1, seed);

    let v000 = g000.dot(f);
    let v100 = g100.dot(f - Vec3::new(1.0, 0.0, 0.0));
    let v010 = g010.dot(f - Vec3::new(0.0, 1.0, 0.0));
    let v110 = g110.dot(f - Vec3::new(1.0, 1.0, 0.0));
    let v001 = g001.dot(f - Vec3::new(0.0, 0.0, 1.0));
    let v101 = g101.dot(f - Vec3::new(1.0, 0.0, 1.0));
    let v011 = g011.dot(f - Vec3::new(0.0, 1.0, 1.0));
    let v111 = g111.dot(f - Vec3::new(1.0, 1.0, 1.0));

    // Trilinear interpolation in coefficient form; the same coefficient combinations apply to
    // the corner gradient vectors for the derivative's interpolation part.
    let k0 = v000;
    let k1 = v100 - v000;
    let k2 = v010 - v000;
    let k3 = v001 - v000;
    let k4 = v000 - v100 - v010 + v110;
    let k5 = v000 - v010 - v001 + v011;
    let k6 = v000 - v100 - v001 + v101;
    let k7 = -v000 + v100 + v010 - v110 + v001 - v101 - v011 + v111;

    let value = k0
        + k1 * u.x
        + k2 * u.y
        + k3 * u.z
        + k4 * u.x * u.y
        + k5 * u.y * u.z
        + k6 * u.z * u.x
        + k7 * u.x * u.y * u.z;

    let g0 = g000;
    let g1 = g100 - g000;
    let g2 = g010 - g000;
    let g3 = g001 - g000;
    let g4 = g000 - g100 - g010 + g110;
    let g5 = g000 - g010 - g001 + g011;
    let g6 = g000 - g100 - g001 + g101;
    let g7 = -g000 + g100 + g010 - g110 + g001 - g101 - g011 + g111;

    let gi = g0
        + g1 * u.x
        + g2 * u.y
        + g3 * u.z
        + g4 * (u.x * u.y)
        + g5 * (u.y * u.z)
        + g6 * (u.z * u.x)
        + g7 * (u.x * u.y * u.z);

    let dwx = du.x * (k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z);
    let dwy = du.y * (k2 + k4 * u.x + k5 * u.z + k7 * u.x * u.z);
    let dwz = du.z * (k3 + k5 * u.y + k6 * u.x + k7 * u.x * u.y);

    Noise3 {
        value,
        gradient: gi + Vec3::new(dwx, dwy, dwz),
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
    smoothstep(1.0, 2.0, feature_m / footprint_m.max(1e-6))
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

#[cfg(test)]
mod tests {
    use super::*;

    // Catches a broken analytic-derivative expansion in `gradient_noise3`: the gradient feeds
    // shading normals directly, and a wrong term shows up as directional shading artifacts.
    #[test]
    fn gradient_noise3_derivatives_match_finite_differences() {
        let mut worst = 0.0f32;
        for t in 0..2000u32 {
            let tf = t as f32;
            let p = Vec3::new(
                (tf * 0.731) % 5.7 - 2.0,
                (tf * 1.113) % 6.3 - 3.0,
                (tf * 0.517) % 4.1 - 1.5,
            );
            let g = gradient_noise3(p, 42);
            let h = 1e-3;
            for axis in 0..3 {
                let dp = match axis {
                    0 => Vec3::new(h, 0.0, 0.0),
                    1 => Vec3::new(0.0, h, 0.0),
                    _ => Vec3::new(0.0, 0.0, h),
                };
                let fd = (gradient_noise3(p + dp, 42).value - gradient_noise3(p - dp, 42).value)
                    / (2.0 * h);
                let an = match axis {
                    0 => g.gradient.x,
                    1 => g.gradient.y,
                    _ => g.gradient.z,
                };
                worst = worst.max((fd - an).abs());
            }
        }
        assert!(worst < 2e-2, "worst finite-difference deviation {worst}");
    }

    // Catches a regression in the statistical range of the noise: callers scale amplitudes for
    // the measured RMS, and a hash or interpolation regression silently halves relief depth.
    #[test]
    fn gradient_noise3_statistics_are_centred_and_isotropic() {
        let mut vsum = 0.0f64;
        let mut v2sum = 0.0f64;
        let mut g2sum = [0.0f64; 3];
        let mut count = 0u64;
        for ix in 0..24 {
            for iy in 0..24 {
                for iz in 0..24 {
                    let p = Vec3::new(
                        ix as f32 * 0.37 + 0.13,
                        iy as f32 * 0.41 + 0.71,
                        iz as f32 * 0.29 + 0.37,
                    );
                    let g = gradient_noise3(p, 7);
                    count += 1;
                    vsum += g.value as f64;
                    v2sum += (g.value * g.value) as f64;
                    g2sum[0] += (g.gradient.x * g.gradient.x) as f64;
                    g2sum[1] += (g.gradient.y * g.gradient.y) as f64;
                    g2sum[2] += (g.gradient.z * g.gradient.z) as f64;
                }
            }
        }
        let c = count as f64;
        let mean = vsum / c;
        let value_rms = (v2sum / c).sqrt();
        let grms = [
            (g2sum[0] / c).sqrt(),
            (g2sum[1] / c).sqrt(),
            (g2sum[2] / c).sqrt(),
        ];
        let mut vv2 = 0.0f64;
        let mut vg2 = [0.0f64; 3];
        let mut vn = 0u64;
        for ix in 0..24 {
            for iy in 0..24 {
                for iz in 0..24 {
                    let p = Vec3::new(
                        ix as f32 * 0.37 + 0.13,
                        iy as f32 * 0.41 + 0.71,
                        iz as f32 * 0.29 + 0.37,
                    );
                    let v = noise3(p, 7);
                    vn += 1;
                    vv2 += ((v.value - 0.5) * (v.value - 0.5)) as f64;
                    vg2[0] += (v.gradient.x * v.gradient.x) as f64;
                    vg2[1] += (v.gradient.y * v.gradient.y) as f64;
                    vg2[2] += (v.gradient.z * v.gradient.z) as f64;
                }
            }
        }
        let vc = vn as f64;
        eprintln!(
            "value noise centered rms {:.4} gradient rms [{:.4}, {:.4}, {:.4}]",
            (vv2 / vc).sqrt(),
            (vg2[0] / vc).sqrt(),
            (vg2[1] / vc).sqrt(),
            (vg2[2] / vc).sqrt()
        );
        eprintln!("gradient noise mean {mean:.4} value rms {value_rms:.4} gradient rms {grms:?}");
        assert!(mean.abs() < 0.02, "mean {mean}");
        assert!(value_rms > 0.1 && value_rms < 0.45, "value rms {value_rms}");
        for r in grms {
            assert!(r > 0.3 && r < 1.6, "gradient rms {r}");
        }
        let max_dev = grms
            .iter()
            .map(|r| (r / grms[0]).ln().abs())
            .fold(0.0f64, f64::max);
        assert!(max_dev < 0.2, "gradient anisotropy {grms:?}");
    }
}

