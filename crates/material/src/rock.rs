//! Procedural limestone evaluation: bedding, directional joints, weathering and filtered
//! multiscale relief in stable volumetric material coordinates. Rust mirror of `rock.wesl`.
//!
//! This is the “triplanar or better” path: detail fields are volumetric, so steep rock does not
//! depend on heightfield UVs and cannot stretch vertically. Material coordinates must be
//! rotationally aligned with render space and metrically uniform; translation may differ so detail
//! does not swim in camera-centred render space.

use glam::Vec3;
use render_core::shaders::surface::{Dual3, SurfaceInput, SurfaceSample};

use crate::noise::{
    MAX_HEIGHTFIELD_SLOPE, filter_weight, filtered_fbm3, folded_roughness, noise3,
    periodic_cos_turns, periodic_sin_turns, refined_reciprocal, smoothstep,
};

const TAU: f32 = std::f32::consts::TAU;
// Spatial first and second moments of the hard-coded joint presence/amplitude modulation,
// measured for the ideal lattice-noise distribution. They are filtering targets when that
// modulation is itself subpixel: point-sampling it there would shimmer.
const JOINT_MODULATION_MEAN: f32 = 0.4926;
const JOINT_MODULATION_MEAN_SQUARE: f32 = 0.4735;
// Spatial mean of max(2·noise − 1, 0) for the same lattice-noise distribution. Positive oxide
// weathering must converge to this mean when subpixel, not disappear as though absence of texture
// were absence of weathering.
const OXIDE_POSITIVE_MEAN: f32 = 0.1514;

/// Parameters of one limestone material. Directions are in the same stable material frame as the
/// supplied material point. Distances are metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimestoneParams {
    /// Linear diffuse mineral colour before weathering and fracture darkening.
    pub base_color: Vec3,
    /// Normal of the bedding planes (direction of increasing stratigraphy), nonzero.
    pub bedding_normal: Vec3,
    /// Reference direction for the first joint set. It is orthogonalized against bedding.
    pub joint_reference: Vec3,
    /// Mean bedding spacing.
    pub bedding_spacing_m: f32,
    /// Differential relief height of bedding planes.
    pub bedding_relief_m: f32,
    /// Colour modulation strength of bedding at full resolution, dimensionless.
    pub bedding_tone: f32,
    /// First joint spacing. The second orthogonal set uses 1.37 times this spacing.
    pub joint_spacing_m: f32,
    /// Full width of one smooth crevice at full strength. Zero disables the joint systems;
    /// positive widths must not exceed their spacing.
    pub joint_width_m: f32,
    /// Crevice depth-equivalent normal relief at full joint strength.
    pub joint_depth_m: f32,
    /// Noise jitter of joint phase, dimensionless.
    pub joint_jitter: f32,
    /// Fraction/strength of open joints in `[0, 1]`. It scales geometric relief and fracture
    /// darkening together; zero removes both joint systems exactly.
    pub joint_strength: f32,
    /// Albedo reduction at the centre of a fully open crevice, in `[0, 1]`. This represents
    /// unresolved shadowing and dirty/weathered fracture surfaces; it is not a rock tint.
    pub joint_darkening: f32,
    /// First granular noise cell size.
    pub grain_scale_m: f32,
    /// First granular noise height amplitude.
    pub grain_height_m: f32,
    /// Number of granular octaves; production uses five or fewer.
    pub grain_octaves: u32,
    /// Mineral/weathering noise scale.
    pub weathering_scale_m: f32,
    /// Mineral/weathering colour strength in `[0, 1]`.
    pub weathering_strength: f32,
    /// Base microfacet roughness before unresolved slope variance is folded in.
    pub roughness: f32,
    /// Deterministic seed, stable across streaming levels.
    pub seed: u32,
}

/// The canonical limestone control set used by tests and as the starting point for terrain
/// producers. It is a named function (rather than only the `Default` trait) because the WGSL
/// mirror exposes the same constructor.
pub fn limestone_default_params() -> LimestoneParams {
    LimestoneParams {
        base_color: Vec3::new(0.24, 0.205, 0.165),
        bedding_normal: Vec3::Z,
        joint_reference: Vec3::new(0.86, 0.5, 0.0).normalize(),
        bedding_spacing_m: 0.65,
        bedding_relief_m: 0.018,
        bedding_tone: 0.18,
        joint_spacing_m: 0.44,
        joint_width_m: 0.04,
        joint_depth_m: 0.009,
        joint_jitter: 0.52,
        joint_strength: 0.85,
        joint_darkening: 0.32,
        grain_scale_m: 0.028,
        grain_height_m: 0.003,
        grain_octaves: 4,
        weathering_scale_m: 1.8,
        weathering_strength: 0.35,
        roughness: 0.68,
        seed: 0x71d0_5a31,
    }
}

impl Default for LimestoneParams {
    fn default() -> Self {
        limestone_default_params()
    }
}

/// A limestone parameter validation failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimestoneValidationError {
    /// Base colour channels must be finite and in `[0, 1]`.
    InvalidBaseColor,
    /// Bedding normal is zero or non-finite.
    InvalidBeddingNormal,
    /// Joint reference is zero or non-finite.
    InvalidJointReference,
    /// A positive distance/scale field is invalid; the string names it.
    InvalidScale(&'static str),
    /// Joint width is negative, not finite, or wider than its spacing.
    InvalidJointWidth,
    /// A nonnegative strength field is invalid; the string names it.
    InvalidStrength(&'static str),
    /// Roughness is outside `[0, 1]` or not finite.
    InvalidRoughness,
    /// Too many noise octaves for the bounded shader loop.
    InvalidOctaves,
}

impl std::fmt::Display for LimestoneValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            LimestoneValidationError::InvalidBaseColor => {
                write!(f, "limestone base colour is outside [0, 1] or not finite")
            }
            LimestoneValidationError::InvalidBeddingNormal => {
                write!(f, "limestone bedding normal is zero or not finite")
            }
            LimestoneValidationError::InvalidJointReference => {
                write!(f, "limestone joint reference is zero or not finite")
            }
            LimestoneValidationError::InvalidScale(name) => {
                write!(f, "limestone scale {name} is not finite and positive")
            }
            LimestoneValidationError::InvalidJointWidth => write!(
                f,
                "limestone joint width is invalid or wider than its spacing"
            ),
            LimestoneValidationError::InvalidStrength(name) => {
                write!(f, "limestone strength {name} is negative or not finite")
            }
            LimestoneValidationError::InvalidRoughness => {
                write!(f, "limestone roughness is outside [0, 1] or not finite")
            }
            LimestoneValidationError::InvalidOctaves => {
                write!(f, "limestone grain octave count exceeds 8")
            }
        }
    }
}

impl std::error::Error for LimestoneValidationError {}

/// Validates limestone parameters exactly as the shader contract consumes them.
pub fn validate_limestone_params(p: &LimestoneParams) -> Result<(), LimestoneValidationError> {
    if p.base_color
        .to_array()
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
    {
        return Err(LimestoneValidationError::InvalidBaseColor);
    }
    if !p.bedding_normal.is_finite() || p.bedding_normal.length_squared() <= 1e-12 {
        return Err(LimestoneValidationError::InvalidBeddingNormal);
    }
    if !p.joint_reference.is_finite() || p.joint_reference.length_squared() <= 1e-12 {
        return Err(LimestoneValidationError::InvalidJointReference);
    }
    for (name, x) in [
        ("bedding_spacing_m", p.bedding_spacing_m),
        ("joint_spacing_m", p.joint_spacing_m),
        ("grain_scale_m", p.grain_scale_m),
        ("weathering_scale_m", p.weathering_scale_m),
    ] {
        if !x.is_finite() || x <= 0.0 {
            return Err(LimestoneValidationError::InvalidScale(name));
        }
    }
    for (name, x) in [
        ("bedding_tone", p.bedding_tone),
        ("weathering_strength", p.weathering_strength),
        ("joint_strength", p.joint_strength),
        ("joint_darkening", p.joint_darkening),
    ] {
        if !x.is_finite() || !(0.0..=1.0).contains(&x) {
            return Err(LimestoneValidationError::InvalidStrength(name));
        }
    }
    if !p.joint_width_m.is_finite() || p.joint_width_m < 0.0 || p.joint_width_m > p.joint_spacing_m
    {
        return Err(LimestoneValidationError::InvalidJointWidth);
    }
    for (name, x) in [
        ("bedding_relief_m", p.bedding_relief_m),
        ("joint_depth_m", p.joint_depth_m),
        ("joint_jitter", p.joint_jitter),
        ("grain_height_m", p.grain_height_m),
        ("weathering_strength", p.weathering_strength),
    ] {
        if !x.is_finite() || x < 0.0 {
            return Err(LimestoneValidationError::InvalidStrength(name));
        }
    }
    if !p.roughness.is_finite() || !(0.0..=1.0).contains(&p.roughness) {
        return Err(LimestoneValidationError::InvalidRoughness);
    }
    if p.grain_octaves > 8 {
        return Err(LimestoneValidationError::InvalidOctaves);
    }
    Ok(())
}

fn orthogonal(n: Vec3) -> Vec3 {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x)
}

fn directional_footprint(point: Dual3, direction: Vec3) -> f32 {
    point
        .dx
        .dot(direction)
        .abs()
        .max(point.dy.dot(direction).abs())
}

fn bedding_frame(bedding_normal: Vec3, joint_reference: Vec3) -> (Vec3, Vec3, Vec3) {
    let bn = bedding_normal.normalize_or(Vec3::Z);
    let raw = joint_reference - bn * joint_reference.dot(bn);
    let j0 = if raw.length_squared() > 1e-12 {
        raw.normalize()
    } else {
        orthogonal(bn)
    };
    let j1 = bn.cross(j0);
    (bn, j0, j1)
}

#[derive(Clone, Copy, Debug, Default)]
struct JointDetail {
    gradient: Vec3,
    filtered_peak: f32,
    folded_slope_variance: f32,
}

/// One width-controlled, noise-jointed crevice set. The crevice cross-section is the smoothstep
/// profile `x²(3−2x)`, with `x` falling linearly from one at the centre to zero at the edge. For
/// an unwarped periodic set its exact mean height is `½ · width / spacing`; that mean is retained
/// in colour when the narrow profile becomes subpixel. Joint strength scales relief and colour
/// together, so zero strength removes the system exactly.
#[allow(clippy::too_many_arguments)]
fn joint_detail(
    pos: Vec3,
    direction: Vec3,
    spacing: f32,
    width: f32,
    depth: f32,
    strength: f32,
    jitter: f32,
    footprint: f32,
    modulation_footprint: f32,
    seed: u32,
) -> JointDetail {
    if width <= 0.0 || strength <= 0.0 {
        return JointDetail::default();
    }
    let w = filter_weight(width, footprint);
    let warp_scale = spacing * 4.0;
    let inv_spacing = refined_reciprocal(spacing);
    let inv_warp_scale = refined_reciprocal(warp_scale);
    // Once the crevice itself is subpixel its phase cannot affect the resolved normal or colour;
    // only the amplitude statistics below matter. Skip that lattice work exactly at zero weight.
    let (phase, dphase) = if w > 0.0 {
        let warp = noise3(pos * inv_warp_scale, seed);
        (
            pos.dot(direction) * inv_spacing + jitter * (warp.value * 2.0 - 1.0),
            direction * inv_spacing + warp.gradient * (2.0 * jitter * inv_warp_scale),
        )
    } else {
        (0.0, Vec3::ZERO)
    };

    // Joint sets are not uniform stamps: a low-frequency presence field makes fracture segments
    // die out completely, while a second factor modulates the depth of the surviving segments.
    // Because height is depth·amplitude·profile, the amplitude gradient is part of the exact
    // derivative. Presence uses the same smoothstep polynomial as the footprint filter.
    let modulation_scale = spacing * 3.0;
    let inv_modulation_scale = refined_reciprocal(modulation_scale);
    let modulation_w = filter_weight(modulation_scale, modulation_footprint);
    let (m, dm) = if modulation_w > 0.0 {
        let modulation = noise3(pos * inv_modulation_scale, seed ^ 0x2c61_8f47);
        (modulation.value, modulation.gradient * inv_modulation_scale)
    } else {
        (0.5, Vec3::ZERO)
    };
    let presence = smoothstep(0.38, 0.68, m);
    let pt = ((m - 0.38) / 0.3).clamp(0.0, 1.0);
    let dpresence = if m <= 0.38 || m >= 0.68 {
        0.0
    } else {
        6.0 * pt * (1.0 - pt) / 0.3
    };
    let raw_amplitude = presence * (0.65 + 0.7 * m);
    let raw_damplitude = dm * (dpresence * (0.65 + 0.7 * m) + presence * 0.7);
    // The modulation scale is only a few joint spacings, but at distant footprints it too becomes
    // subpixel. Filter the amplitude signal toward its spatial mean instead of point-sampling it
    // there; keep the corresponding mean square for unresolved crevice slope energy.
    let amplitude = JOINT_MODULATION_MEAN + (raw_amplitude - JOINT_MODULATION_MEAN) * modulation_w;
    let damplitude = raw_damplitude * modulation_w;
    let amplitude_mean_square = JOINT_MODULATION_MEAN_SQUARE
        + (raw_amplitude * raw_amplitude - JOINT_MODULATION_MEAN_SQUARE) * modulation_w;

    let u = phase - phase.floor();
    let centre_sign = if u < 0.5 { 1.0 } else { -1.0 };
    let distance = if u < 0.5 { u } else { 1.0 - u };
    let half_cycles = 0.5 * width / spacing;
    let x = (1.0 - distance / half_cycles).clamp(0.0, 1.0);
    let profile = x * x * (3.0 - 2.0 * x);
    let negative_dprofile = 6.0 * x * (1.0 - x) * centre_sign / half_cycles;
    let effective_depth = depth * strength;
    // h = -w·effective_depth·amplitude·profile. In phase units dx/dphase has the opposite sign
    // on the two sides of a crevice; the sign cancellation gives a positive/uphill derivative as
    // the surface leaves the recessed centre.
    let crest = dphase * (effective_depth * w * amplitude * negative_dprofile);
    let modulation_term = damplitude * (-effective_depth * w * profile);
    let gradient = crest + modulation_term;
    // Exact unwarped mean-square slope of the smoothstep crevice profile. Warping and amplitude
    // modulation make this an estimate, which is the right status for a filtering aggregate.
    let folded = (1.0 - w * w) * effective_depth * effective_depth * amplitude_mean_square * 4.8
        / (width * spacing);
    let mean_profile = 0.5 * width / spacing;
    // The low-frequency amplitude field remains resolved after the narrow crest is filtered out,
    // so the unresolved colour mean is strength·amplitude·mean(profile), not the global profile
    // mean alone. This keeps near/far spatially averaged albedo stable instead of greying rock.
    let filtered_peak = strength * amplitude * (mean_profile * (1.0 - w) + profile * w);
    JointDetail {
        gradient,
        filtered_peak,
        folded_slope_variance: folded,
    }
}

/// Evaluate one limestone material. `input` supplies the render-space surface frame and ids;
/// `point` supplies stable material-frame position with explicit derivatives. The two positions
/// need not be in the same space: only `point` feeds procedural detail.
pub fn evaluate_limestone(
    input: &SurfaceInput,
    point: Dual3,
    p: &LimestoneParams,
) -> SurfaceSample {
    let n = input.normal.normalize_or(Vec3::Z);
    let (bn, j0, j1) = bedding_frame(p.bedding_normal, p.joint_reference);
    let pos = point.v;
    let footprint = point.footprint();
    let mut gradient = Vec3::ZERO;
    let mut folded = 0.0;

    // Differential bedding relief. The phase is warped by analytic noise; both the warp and the
    // bedding derivative are included in the height gradient.
    let bed_w = filter_weight(p.bedding_spacing_m, directional_footprint(point, bn));
    let warp_scale = (p.bedding_spacing_m * 3.0).max(1e-6);
    let inv_bedding_spacing = refined_reciprocal(p.bedding_spacing_m);
    let inv_warp_scale = refined_reciprocal(warp_scale);
    // Subpixel bedding has no phase-dependent colour or normal contribution; its slope energy is
    // folded below. Skip the warp lattice exactly at zero filter weight.
    let (bed_phase, bed_dphase) = if bed_w > 0.0 {
        let warp = noise3(pos * inv_warp_scale, p.seed ^ 0x1b73_5929);
        (
            pos.dot(bn) * inv_bedding_spacing + 0.35 * (warp.value * 2.0 - 1.0),
            bn * inv_bedding_spacing + warp.gradient * (2.0 * 0.35 * inv_warp_scale),
        )
    } else {
        (0.0, Vec3::ZERO)
    };
    let bed_wave = periodic_cos_turns(bed_phase);
    gradient += bed_dphase * (p.bedding_relief_m * bed_w * TAU * bed_wave);
    let bed_slope_rms = p.bedding_relief_m * TAU / p.bedding_spacing_m;
    folded += (1.0 - bed_w * bed_w) * bed_slope_rms * bed_slope_rms * 0.5;

    // Two quasi-orthogonal joint systems. The second spacing is intentionally incommensurate;
    // phase jitter and volumetric noise prevent a stamped rectangular texture.
    let joint0 = joint_detail(
        pos,
        j0,
        p.joint_spacing_m,
        p.joint_width_m,
        p.joint_depth_m,
        p.joint_strength,
        p.joint_jitter,
        directional_footprint(point, j0),
        footprint,
        p.seed ^ 0x3fa1_09c7,
    );
    let joint1 = joint_detail(
        pos,
        j1,
        p.joint_spacing_m * 1.37,
        p.joint_width_m,
        p.joint_depth_m * 0.8,
        p.joint_strength * 0.65,
        p.joint_jitter * 1.13,
        directional_footprint(point, j1),
        footprint,
        p.seed ^ 0x67b2_e1d3,
    );
    gradient += joint0.gradient + joint1.gradient;
    folded += joint0.folded_slope_variance + joint1.folded_slope_variance;

    // Multiscale granular relief, footprint-filtered with unresolved variance folded below.
    if p.grain_height_m > 0.0 && p.grain_octaves > 0 {
        let grain = filtered_fbm3(
            pos,
            footprint,
            p.grain_scale_m,
            p.grain_height_m,
            p.grain_octaves,
            p.seed ^ 0x529e_c41d,
        );
        gradient += grain.gradient;
        folded += grain.folded_slope_variance;
    }

    // Project the scalar-height gradient into the surface tangent plane. The normal component is
    // the outward height direction and does not tilt the normal.
    let mut tangent_slope = gradient - n * gradient.dot(n);
    let slope_len = tangent_slope.length();
    if slope_len > MAX_HEIGHTFIELD_SLOPE {
        tangent_slope *= MAX_HEIGHTFIELD_SLOPE / slope_len;
    }
    let shading_n = (n - tangent_slope).normalize_or(n);
    let raw_t = input.tangent.truncate() - shading_n * input.tangent.truncate().dot(shading_n);
    let shading_t = if raw_t.length_squared() > 1e-12 {
        raw_t.normalize()
    } else {
        orthogonal(shading_n)
    };

    let mut s = SurfaceSample::openpbr_default(input.position.v, shading_n, shading_t);
    s.geom.geometric_normal = n;
    s.geom.coat_normal = n;
    s.geom.opacity = input.color.w;
    s.geom.thin_walled = false;

    // Weathering/mineral variation is broad and symmetric about the base colour. Iron-rich
    // weathering is additive but bounded; the result remains a physical albedo in [0, 1].
    let weather_w = filter_weight(p.weathering_scale_m, footprint);
    let mineral = noise3(
        pos * (refined_reciprocal(p.weathering_scale_m)),
        p.seed ^ 0x23ac_77d1,
    );
    let oxide_noise = noise3(
        pos * (refined_reciprocal(p.weathering_scale_m * 0.63)),
        p.seed ^ 0x6d31_90ab,
    );
    let mineral_c = (mineral.value * 2.0 - 1.0) * weather_w;
    let oxide_positive = (oxide_noise.value * 2.0 - 1.0).max(0.0);
    let oxide_c = OXIDE_POSITIVE_MEAN + (oxide_positive - OXIDE_POSITIVE_MEAN) * weather_w;
    let bed_tone = periodic_sin_turns(bed_phase) * bed_w;
    let crack_peak = (joint0.filtered_peak + joint1.filtered_peak).min(1.0);
    let mut color = p.base_color * input.color.truncate();
    color *= Vec3::ONE
        + Vec3::splat(p.weathering_strength * 0.35 * mineral_c + p.bedding_tone * bed_tone);
    color += Vec3::new(0.10, 0.045, -0.025) * (p.weathering_strength * oxide_c);
    color *= Vec3::splat(1.0 - p.joint_darkening * crack_peak);
    s.base.color = color.clamp(Vec3::ZERO, Vec3::ONE);
    s.base.metalness = 0.0;
    s.base.diffuse_roughness = 0.48;
    s.base.porosity = 0.25;
    s.base.specular_weight = 1.0;
    s.base.specular_color = Vec3::ONE;
    let roughness_variation = 0.09 * mineral_c + 0.18 * crack_peak;
    s.base.specular_roughness =
        folded_roughness((p.roughness + roughness_variation).clamp(0.0, 1.0), folded)
            .clamp(0.0, 1.0);
    s.base.specular_anisotropy = 0.0;
    s.base.specular_ior = 1.52;
    s.ids.material = input.material;
    s.ids.instance = input.instance;
    s.profile = 0;
    s
}
