//! Snow material types and CPU-side physical mapping: the snow-column inputs, their optical
//! mapping (`snow_optics`, used by the `lab/` snow validation), producer-side validation and the
//! GPU record of the surface form.
//!
//! The surface relief, filtering and layer application run only in `snow.wesl`; there is no Rust
//! copy of them. `snow_optics` is the one function that is still written twice, because the lab
//! programs need the optical mapping on the CPU.
//!
//! This module does not simulate snowfall or transport. It consumes the state produced by the
//! snow-formation/terrain workstream. Material coordinates must be rotationally aligned with
//! render space and metrically uniform; translation may differ so procedural detail does not
//! swim in camera-centred render space.

use glam::Vec3;

use crate::noise::{refined_reciprocal, smoothstep};

/// Surface forms of a snow cover, laid out as `SnowForm` in `snow.wesl` (48 bytes). See that
/// struct for the meaning of each field; lengths are metres in the material frame, z up.
/// A producer (the snow cook, or a material's author) decides the form from the snow's history.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SnowFormGpu {
    /// Direction along which forms are long; zero for isotropic forms.
    pub axis: [f32; 3],
    /// Form length along `axis` over spacing across it, at least 1.
    pub elongation: f32,
    /// RMS height over all bands, metres. Zero disables the forms.
    pub rms_height_m: f32,
    /// Wavelength of the spectral peak, metres.
    pub wavelength_m: f32,
    /// Roughness exponent below the peak.
    pub hurst: f32,
    /// Crest shape from -1 (rounded mounds meeting in creases) to +1 (sharp crests).
    pub crest: f32,
    /// Fraction of the area the forms occupy, in (0, 1].
    pub presence: f32,
    /// Periodicity of the peak band, 0 random to 1 parallel crests.
    pub regularity: f32,
    /// Seed of the form field; fixed across streaming levels.
    pub seed: u32,
    /// Padding to the uniform's 16-byte size.
    pub pad: u32,
}

const _: () = assert!(size_of::<SnowFormGpu>() == 48);

impl SnowFormGpu {
    /// No forms: the surface keeps only the deposition roughness every snow surface has.
    pub const NONE: Self = Self {
        axis: [0.0; 3],
        elongation: 1.0,
        rms_height_m: 0.0,
        wavelength_m: 0.0,
        hurst: 0.7,
        crest: 0.0,
        presence: 1.0,
        regularity: 0.0,
        seed: 0x2c1b_3c6d,
        pad: 0,
    };
}

/// Physical point state of a snow column. This intentionally mirrors the shared terrain surface
/// contract's four snow fields; conversion is a plain field copy. The exact all-zero value is
/// the production bare state; positive-depth snow must carry positive density and grain radius.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SnowState {
    /// Settled depth above bare ground in metres. Geometry, normals, shadows and material use
    /// the same value through the terrain producer.
    pub depth_m: f32,
    /// Bulk mass density in kg/m³ after compaction.
    pub density_kg_m3: f32,
    /// Effective optical grain radius in metres (volume/projected-area-equivalent radius).
    pub grain_radius_m: f32,
    /// Crust state/coverage in `[0, 1]`.
    pub crust: f32,
}

/// Coverage-aware aggregate snow state for a shaded footprint.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SnowCover {
    /// Horizontal fraction of the footprint covered by snow.
    pub coverage: f32,
    /// Mean snow depth conditional on coverage, metres.
    pub covered_depth_m: f32,
}

impl SnowCover {
    /// The exact unfiltered point interpretation: positive depth is covered, zero depth is bare.
    pub fn point(state: SnowState) -> Self {
        if state.depth_m > 0.0 {
            SnowCover {
                coverage: 1.0,
                covered_depth_m: state.depth_m,
            }
        } else {
            SnowCover::default()
        }
    }
}

/// Constants and broadband optical inputs for snow. Defaults follow the visible-ice and snow
/// literature documented in `docs/design/snow-rock-materials.md`; they are parameters because
/// impurities and shape uncertainty are real physical variation, not artistic tints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnowOpticsParams {
    /// Ice density, kg/m³.
    pub ice_density_kg_m3: f32,
    /// Grain absorption enhancement `B` from internal reflections (Libois et al. recommend 1.6).
    pub absorption_enhancement: f32,
    /// Geometric asymmetry factor `g` of the grain scattering phase function.
    pub geometric_asymmetry: f32,
    /// Representative ice absorption in linear RGB channels, m^-1. The channels approximately
    /// represent 600, 550 and 450 nm; this is not spectral rendering.
    pub ice_absorption_rgb_m: Vec3,
    /// Additional bulk absorption from impurities in linear RGB channels, m^-1.
    pub impurity_absorption_rgb_m: Vec3,
}

/// Canonical broadband ice optics. Exposed as a named constructor because the WGSL mirror uses
/// the same function in test and production shader composition.
pub fn snow_default_optics_params() -> SnowOpticsParams {
    SnowOpticsParams {
        ice_density_kg_m3: 917.0,
        absorption_enhancement: 1.6,
        geometric_asymmetry: 0.75,
        ice_absorption_rgb_m: Vec3::new(0.135, 0.06399, 0.01926),
        impurity_absorption_rgb_m: Vec3::ZERO,
    }
}

impl Default for SnowOpticsParams {
    fn default() -> Self {
        snow_default_optics_params()
    }
}

/// Optical response fields derived from a snow state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SnowOptics {
    /// Optically deep hemispherical volume albedo for the Kubelka–Munk slab.
    pub color: Vec3,
    /// Transport scattering coefficient, m^-1.
    pub scattering: f32,
    /// Energy-neutral forward-redistribution strength in `[0, 1]`.
    pub forward: f32,
    /// Interface roughness before unresolved procedural slope variance is folded in.
    pub roughness: f32,
    /// Air/ice interface index of refraction.
    pub ior: f32,
}

/// A snow input validation failure. These are producer contract errors; material evaluation does
/// not silently clamp them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnowValidationError {
    /// Depth is negative, NaN or infinite.
    InvalidDepth,
    /// A zero-depth column carries residual nonzero optical state instead of the exact bare value.
    ResidualBareState,
    /// Positive aggregate coverage was paired with the exact bare/zero-depth optical state.
    BareStateWithCoverage,
    /// Density is not finite and positive, or exceeds solid ice.
    InvalidDensity,
    /// Grain radius is not finite and positive.
    InvalidGrainRadius,
    /// Crust is outside `[0, 1]` or not finite.
    InvalidCrust,
    /// Coverage is outside `[0, 1]` or not finite.
    InvalidCoverage,
    /// Covered depth is negative, not finite, or zero while coverage is positive.
    InvalidCoveredDepth,
    /// An optics parameter is outside its contract; the string names it.
    InvalidOpticsParam(&'static str),
}

impl std::fmt::Display for SnowValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            SnowValidationError::InvalidDepth => write!(f, "snow depth is negative or not finite"),
            SnowValidationError::ResidualBareState => write!(
                f,
                "zero-depth snow carries residual density, grain or crust state"
            ),
            SnowValidationError::BareStateWithCoverage => write!(
                f,
                "positive snow coverage was paired with the exact bare optical state"
            ),
            SnowValidationError::InvalidDensity => {
                write!(f, "snow density is not finite and positive, or exceeds ice")
            }
            SnowValidationError::InvalidGrainRadius => {
                write!(f, "snow grain radius is not finite and positive")
            }
            SnowValidationError::InvalidCrust => {
                write!(f, "snow crust is outside [0, 1] or not finite")
            }
            SnowValidationError::InvalidCoverage => {
                write!(f, "snow coverage is outside [0, 1] or not finite")
            }
            SnowValidationError::InvalidCoveredDepth => {
                write!(f, "covered snow depth is invalid for its coverage")
            }
            SnowValidationError::InvalidOpticsParam(name) => {
                write!(f, "snow optics parameter {name} is invalid")
            }
        }
    }
}

impl std::error::Error for SnowValidationError {}

/// Validates the formation state exactly as material evaluation consumes it.
pub fn validate_snow_state(state: SnowState) -> Result<(), SnowValidationError> {
    if !state.depth_m.is_finite() || state.depth_m < 0.0 {
        return Err(SnowValidationError::InvalidDepth);
    }
    // This intentionally matches the production terrain contract: a bare point is the exact
    // all-zero state. Positive-depth snow, however small, must carry finite positive optical state.
    if state.depth_m == 0.0 {
        if state.density_kg_m3 == 0.0 && state.grain_radius_m == 0.0 && state.crust == 0.0 {
            return Ok(());
        }
        return Err(SnowValidationError::ResidualBareState);
    }
    if !state.density_kg_m3.is_finite() || state.density_kg_m3 <= 0.0 || state.density_kg_m3 > 917.0
    {
        return Err(SnowValidationError::InvalidDensity);
    }
    if !state.grain_radius_m.is_finite() || state.grain_radius_m <= 0.0 {
        return Err(SnowValidationError::InvalidGrainRadius);
    }
    if !state.crust.is_finite() || !(0.0..=1.0).contains(&state.crust) {
        return Err(SnowValidationError::InvalidCrust);
    }
    Ok(())
}

/// Validates aggregate coverage. Inactive payload depth may be zero; active coverage requires a
/// positive finite conditional depth.
pub fn validate_snow_cover(cover: SnowCover) -> Result<(), SnowValidationError> {
    if !cover.coverage.is_finite() || !(0.0..=1.0).contains(&cover.coverage) {
        return Err(SnowValidationError::InvalidCoverage);
    }
    if !cover.covered_depth_m.is_finite()
        || cover.covered_depth_m < 0.0
        || (cover.coverage > 0.0 && cover.covered_depth_m == 0.0)
    {
        return Err(SnowValidationError::InvalidCoveredDepth);
    }
    Ok(())
}

/// Validates the consistency of the optical point/aggregate state consumed by `snow_apply`.
/// Positive fractional coverage must describe the covered snow, not the exact bare point state:
/// density and grain radius are conditional optical properties and `depth_m` must be positive.
/// This does not require `depth_m == covered_depth_m` in every aggregation scheme, but the
/// simplest correct producer uses the same conditional depth for both.
pub fn validate_snow_application(
    state: SnowState,
    cover: SnowCover,
) -> Result<(), SnowValidationError> {
    validate_snow_state(state)?;
    validate_snow_cover(cover)?;
    if cover.coverage > 0.0 && state.depth_m == 0.0 {
        return Err(SnowValidationError::BareStateWithCoverage);
    }
    Ok(())
}

/// Validates snow optical constants.
pub fn validate_snow_optics_params(p: &SnowOpticsParams) -> Result<(), SnowValidationError> {
    if !p.ice_density_kg_m3.is_finite() || p.ice_density_kg_m3 <= 0.0 {
        return Err(SnowValidationError::InvalidOpticsParam("ice_density_kg_m3"));
    }
    if !p.absorption_enhancement.is_finite() || p.absorption_enhancement <= 0.0 {
        return Err(SnowValidationError::InvalidOpticsParam(
            "absorption_enhancement",
        ));
    }
    if !p.geometric_asymmetry.is_finite() || !(0.0..0.999).contains(&p.geometric_asymmetry) {
        return Err(SnowValidationError::InvalidOpticsParam(
            "geometric_asymmetry",
        ));
    }
    if p.ice_absorption_rgb_m
        .to_array()
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(SnowValidationError::InvalidOpticsParam(
            "ice_absorption_rgb_m",
        ));
    }
    if p.impurity_absorption_rgb_m
        .to_array()
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(SnowValidationError::InvalidOpticsParam(
            "impurity_absorption_rgb_m",
        ));
    }
    Ok(())
}

fn mix1(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

/// Map physical snow state to the optical fields of the bounded response layer. The equations
/// are documented in `docs/design/snow-rock-materials.md`; no display colour tuning is involved.
/// The exact all-zero bare state has no optical volume and returns a finite inert placeholder;
/// `snow_apply` marks its layer inactive, so the placeholder is never shaded.
pub fn snow_optics(state: SnowState, p: &SnowOpticsParams) -> SnowOptics {
    if state.depth_m == 0.0 {
        return SnowOptics {
            color: Vec3::ZERO,
            scattering: render_core::shaders::pbr::layered::SNOW_SCATTERING_COEFFICIENT,
            forward: 0.0,
            roughness: 1.0,
            ior: 1.31,
        };
    }
    let concentration = state.density_kg_m3 * refined_reciprocal(p.ice_density_kg_m3);
    let extinction = 1.5 * concentration * refined_reciprocal(state.grain_radius_m);
    let scattering = (1.0 - p.geometric_asymmetry) * extinction;
    let absorption = p.ice_absorption_rgb_m * (p.absorption_enhancement * concentration)
        + p.impurity_absorption_rgb_m;
    let q = absorption * refined_reciprocal(scattering);
    let a = Vec3::ONE + q;
    // Deep KM reflectance a - sqrt(a² - 1), in the reciprocal form stable at tiny q.
    let denominator = a + (a * a - Vec3::ONE).max(Vec3::ZERO).sqrt();
    let color = Vec3::new(
        refined_reciprocal(denominator.x),
        refined_reciprocal(denominator.y),
        refined_reciprocal(denominator.z),
    );

    let grain01 = smoothstep(0.00015, 0.0015, state.grain_radius_m);
    let forward = (0.04 + 0.14 * grain01 + 0.10 * state.crust).min(0.3);

    let settlement = smoothstep(100.0, 500.0, state.density_kg_m3);
    let loose = mix1(0.68, 0.55, settlement);
    let crusted = mix1(0.35, 0.20, settlement);
    let roughness =
        (mix1(loose, crusted, state.crust) + 0.04 * grain01 * (1.0 - state.crust)).clamp(0.0, 1.0);

    SnowOptics {
        color,
        scattering,
        forward,
        roughness,
        ior: 1.31,
    }
}
