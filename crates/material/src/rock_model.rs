//! Generalized rock geological contract and `planet-core` mineral-to-appearance compiler.
//!
//! Turns mineral mass fractions, rock class, porosity, and tectonic context (from `planet-core` or
//! surveyed regional metadata) into a validated [`RockDescriptor`] and its 208-byte GPU uniform
//! [`RockDescriptorGpu`]. See `docs/design/rock-across-scales.md`.

use std::fmt;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Geological rock class matching `planet-core`'s material taxonomy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RockClass {
    /// Coarse-crystalline intrusive rock (granite, granodiorite, gabbro, anorthosite).
    IgneousPlutonic,
    /// Fine-crystalline or glassy extrusive rock (basalt, andesite).
    IgneousVolcanic,
    /// Layered clastic, chemical, or carbonate rock (limestone, sandstone, shale).
    Sedimentary,
    /// Foliated or recrystallized metamorphic rock (gneiss, schist).
    Metamorphic,
    /// Loose regolith, soil, or unconsolidated fragmental material.
    Unconsolidated,
    /// Planetary water or volatile ice bedrock.
    Ice,
}

/// Macro structural organization axis for generalized rock shading and geometric refinement.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RockFabric {
    /// Warped horizontal or dipping sedimentary strata beds and orthogonal joints.
    Stratified = 0,
    /// Broad curved sheeting/exfoliation joints and widely spaced conjugate fractures.
    MassiveExfoliating = 1,
    /// Polygonal columnar joints perpendicular to cooling surfaces plus flow tiers.
    ColumnarVolcanic = 2,
    /// Folded mineral banding and directional cleavage/mica anisotropy.
    FoliatedMetamorphic = 3,
    /// Fragmented clastic blocks, talus, scree, cobbles, or regolith.
    ClasticFragmented = 4,
}

/// Optical and weathering properties of one mineral phase from `planet-core/data/materials/minerals.toml`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MineralOptics {
    /// Linear sRGB / Rec.709 mineral diffuse reflectance in `[0, 1]`.
    pub albedo: Vec3,
    /// Representative refractive index for dielectric specular Fresnel.
    pub ior: f32,
    /// Intrinsic crystal/grain microfacet roughness in `[0, 1]`.
    pub roughness: f32,
    /// Specular cleavage glint tendency in `[0, 1]` (high for micas, feldspars, calcite).
    pub cleavage_glint: f32,
    /// Relative Fe-oxidation / rust-staining potential in `[0, 1]`.
    pub fe_oxidation: f32,
    /// Whether this mineral is a dark mafic or opaque oxide/sulfide phase for phaneritic speckling.
    pub is_dark_phase: bool,
}

/// Optical lookup for all 46 minerals defined in `planet-core/data/materials/minerals.toml`.
pub fn mineral_optics(id: &str) -> Option<MineralOptics> {
    let m = |r, g, b, ior, rough, glint, fe_ox, dark| MineralOptics {
        albedo: Vec3::new(r, g, b),
        ior,
        roughness: rough,
        cleavage_glint: glint,
        fe_oxidation: fe_ox,
        is_dark_phase: dark,
    };
    Some(match id {
        // Silicates
        "quartz" => m(0.58, 0.56, 0.53, 1.544, 0.56, 0.25, 0.0, false),
        "orthoclase" => m(0.56, 0.41, 0.34, 1.522, 0.62, 0.45, 0.05, false),
        "albite" => m(0.62, 0.60, 0.57, 1.532, 0.60, 0.42, 0.02, false),
        "anorthite" => m(0.46, 0.45, 0.43, 1.580, 0.64, 0.40, 0.04, false),
        "forsterite" => m(0.24, 0.30, 0.16, 1.650, 0.60, 0.20, 0.25, true),
        "fayalite" => m(0.11, 0.12, 0.08, 1.830, 0.64, 0.15, 0.85, true),
        "enstatite" => m(0.20, 0.20, 0.17, 1.655, 0.66, 0.30, 0.20, true),
        "diopside" => m(0.17, 0.21, 0.15, 1.680, 0.62, 0.35, 0.22, true),
        "muscovite" => m(0.54, 0.52, 0.48, 1.580, 0.28, 0.92, 0.02, false),
        "phlogopite" => m(0.24, 0.18, 0.12, 1.575, 0.32, 0.88, 0.35, true),
        "kaolinite" => m(0.44, 0.41, 0.36, 1.560, 0.86, 0.04, 0.08, false),
        // Carbonates, sulfates, halides, phosphates
        "calcite" => m(0.32, 0.305, 0.28, 1.550, 0.70, 0.32, 0.02, false),
        "dolomite" => m(0.35, 0.33, 0.295, 1.590, 0.72, 0.28, 0.04, false),
        "siderite" => m(0.26, 0.18, 0.11, 1.750, 0.74, 0.25, 0.90, true),
        "halite" => m(0.76, 0.74, 0.71, 1.544, 0.45, 0.65, 0.0, false),
        "gypsum" => m(0.68, 0.66, 0.62, 1.521, 0.72, 0.25, 0.0, false),
        "anhydrite" => m(0.60, 0.59, 0.58, 1.575, 0.68, 0.28, 0.0, false),
        "fluorapatite" => m(0.24, 0.30, 0.26, 1.633, 0.55, 0.22, 0.02, false),
        // Oxides and hydroxides
        "hematite" => m(0.22, 0.075, 0.045, 2.200, 0.72, 0.25, 1.00, true),
        "magnetite" => m(0.035, 0.036, 0.040, 2.100, 0.58, 0.28, 0.75, true),
        "ilmenite" => m(0.040, 0.040, 0.045, 2.100, 0.60, 0.25, 0.70, true),
        "chromite" => m(0.045, 0.042, 0.040, 2.080, 0.62, 0.20, 0.55, true),
        "corundum" => m(0.36, 0.38, 0.42, 1.768, 0.42, 0.35, 0.05, false),
        "goethite" => m(0.32, 0.18, 0.06, 2.150, 0.80, 0.08, 0.95, true),
        "gibbsite" => m(0.55, 0.52, 0.47, 1.577, 0.82, 0.06, 0.05, false),
        // Sulfides
        "pyrite" => m(0.46, 0.38, 0.18, 2.200, 0.36, 0.68, 0.85, true),
        "chalcopyrite" => m(0.42, 0.34, 0.12, 2.100, 0.40, 0.60, 0.80, true),
        "galena" => m(0.32, 0.33, 0.36, 2.200, 0.32, 0.78, 0.10, true),
        "sphalerite" => m(0.18, 0.14, 0.10, 2.200, 0.45, 0.52, 0.35, true),
        // Native elements
        "native_gold" => m(0.94, 0.73, 0.26, 2.000, 0.26, 0.70, 0.0, false),
        "native_copper" => m(0.85, 0.42, 0.28, 2.000, 0.32, 0.60, 0.25, false),
        "native_iron" => m(0.48, 0.48, 0.50, 2.100, 0.44, 0.45, 0.90, true),
        "graphite" => m(0.045, 0.046, 0.050, 1.950, 0.48, 0.55, 0.0, true),
        "diamond" => m(0.75, 0.78, 0.80, 2.200, 0.15, 0.90, 0.0, false),
        // Milestone 2 silicate & oxide additions
        "annite" => m(0.065, 0.058, 0.048, 1.620, 0.34, 0.88, 0.75, true),
        "pargasite" => m(0.075, 0.088, 0.072, 1.640, 0.56, 0.42, 0.50, true),
        "tremolite" => m(0.48, 0.49, 0.45, 1.615, 0.58, 0.38, 0.10, false),
        "almandine" => m(0.20, 0.06, 0.06, 1.810, 0.42, 0.35, 0.60, true),
        "pyrope" => m(0.26, 0.08, 0.07, 1.720, 0.42, 0.35, 0.25, true),
        "sillimanite" => m(0.54, 0.52, 0.48, 1.660, 0.54, 0.42, 0.04, false),
        "lizardite" => m(0.18, 0.25, 0.16, 1.550, 0.64, 0.25, 0.18, true),
        "ferrosilite" => m(0.12, 0.11, 0.09, 1.770, 0.64, 0.28, 0.75, true),
        "hedenbergite" => m(0.10, 0.12, 0.09, 1.740, 0.62, 0.32, 0.70, true),
        "ulvospinel" => m(0.040, 0.038, 0.038, 2.150, 0.60, 0.22, 0.85, true),
        // Ices
        "water_ice" => m(0.76, 0.81, 0.86, 1.310, 0.28, 0.45, 0.0, false),
        "carbon_dioxide_ice" => m(0.80, 0.82, 0.84, 1.380, 0.36, 0.35, 0.0, false),
        _ => return None,
    })
}

/// Lithology input matching a `planet-core` material entry or surveyed geological unit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LithologyInput {
    /// Stable material identifier (e.g. `"limestone"`, `"granite"`, `"basalt"`).
    pub id: String,
    /// Geological class governing structural organization.
    pub class: RockClass,
    /// Bulk rock porosity in `[0, 1]`.
    pub porosity: f32,
    /// Mineral mass fractions `(mineral_id, mass_fraction)`.
    pub minerals: Vec<(String, f32)>,
}

/// Local structural orientation and weathering context supplied by terrain or worldgen.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TectonicContext {
    /// Normal to the dominant bedding, foliation, or cooling plane in stable material coordinates.
    pub bedding_normal: [f32; 3],
    /// Reference vector for the primary joint or column axis (orthogonalized against bedding).
    pub joint_reference: [f32; 3],
    /// Dimensionless tectonic strain/fracture intensity in `[0, 1]` (0 = intact, 1 = heavily fractured).
    pub strain: f32,
    /// Dimensionless surface exposure/weathering maturity in `[0, 1]`.
    pub weathering_age: f32,
    /// Deterministic rock seed stable across streaming levels.
    pub seed: u32,
}

impl Default for TectonicContext {
    fn default() -> Self {
        Self {
            bedding_normal: Vec3::new(0.09, -0.14, 1.0).normalize().to_array(),
            joint_reference: Vec3::new(0.8649749, 0.5017774, 0.0).normalize().to_array(),
            strain: 0.45,
            weathering_age: 0.55,
            seed: 0x71d0_5a31,
        }
    }
}

/// Generalized CPU rock descriptor spanning structural fabric, fracture facets, mineral grain,
/// directional weathering, and optical parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockDescriptor {
    /// Primary linear RGB diffuse reflectance in `[0, 1]`.
    pub base_color: [f32; 3],
    /// Bulk rock porosity in `[0, 1]` (governs wet darkening and diffuse micro-roughness).
    pub porosity: f32,
    /// Secondary linear RGB phase/band colour (dark mafic speckles, secondary strata, foliation bands).
    pub secondary_color: [f32; 3],
    /// Dielectric specular index of refraction in `[1.0, 2.5]`.
    pub specular_ior: f32,
    /// Linear RGB oxide / patina tint in `[0, 1]`.
    pub oxide_color: [f32; 3],
    /// Base GGX specular roughness in `[0, 1]` before unresolved slope variance is folded in.
    pub roughness: f32,
    /// Normal of bedding, foliation, or cooling surfaces in stable material coordinates.
    pub bedding_normal: [f32; 3],
    /// Oren-Nayar diffuse roughness in `[0, 1]`.
    pub diffuse_roughness: f32,
    /// Orthogonalized reference axis for joint/column fracture sets.
    pub joint_reference: [f32; 3],
    /// Fracture edge crispness in `[0, 1]` (0 = rounded cobbles/domes, 1 = sharp cleaved stone).
    pub angularity: f32,
    /// Mean spacing between stratigraphic beds or cooling tiers in metres.
    pub bedding_spacing_m: f32,
    /// Differential geometric/normal relief of bedding planes in metres.
    pub bedding_relief_m: f32,
    /// Albedo contrast across bedding layers in `[0, 1]`.
    pub bedding_tone: f32,
    /// Overall structural weight of bedding vs massive/columnar fabric in `[0, 1]`.
    pub bedding_strength: f32,
    /// Mean spacing between primary fractures/columns in metres.
    pub joint_spacing_m: f32,
    /// Crevice width in metres (`<= joint_spacing_m`).
    pub joint_width_m: f32,
    /// Crevice normal-relief depth in metres.
    pub joint_depth_m: f32,
    /// Phase jitter of joint/fracture planes, dimensionless.
    pub joint_jitter: f32,
    /// Overall fracture intensity in `[0, 1]`.
    pub joint_strength: f32,
    /// Crevice cavity/grit darkening in `[0, 1]`.
    pub joint_darkening: f32,
    /// Characteristic grain or micro-relief cell size in metres.
    pub grain_scale_m: f32,
    /// Characteristic grain relief height in metres.
    pub grain_height_m: f32,
    /// Weathering / mineral-patch noise scale in metres.
    pub weathering_scale_m: f32,
    /// Mineral / weathering colour variation strength in `[0, 1]`.
    pub weathering_strength: f32,
    /// Vertical water-runoff / drip streak intensity in `[0, 1]`.
    pub runoff_strength: f32,
    /// Iron-oxidation / warm rust staining intensity in `[0, 1]`.
    pub fe_oxidation: f32,
    /// Contrast between light felsic and dark mafic/band mineral phases in `[0, 1]`.
    pub grain_contrast: f32,
    /// Filtered crystal-cleavage glint strength in `[0, 1]`.
    pub cleavage_glint: f32,
    /// Specular / cleavage anisotropy (high for foliated micas/schists) in `[0, 1]`.
    pub anisotropy: f32,
    /// Surface wetness in `[0, 1]` (0 = dry, 1 = drenched with puddles in flat concavities).
    #[serde(default)]
    pub wetness: f32,
    /// Upward-ledge moss / lichen colonization in `[0, 1]`.
    #[serde(default)]
    pub moss: f32,
    /// Pale/chalk/felsic mineral phase reflectance in `[0, 1]` for bright formations and veins.
    #[serde(default = "default_light_color")]
    pub light_color: [f32; 3],
    /// Macro geological formation package thickness in metres (`0.0` disables two-tier formations).
    #[serde(default)]
    pub formation_scale_m: f32,
    /// Weathered clastic talus, scree, dust, or regolith reflectance in `[0, 1]`.
    #[serde(default = "default_debris_color")]
    pub debris_color: [f32; 3],
    /// Cosine of angle of repose in `[0, 1]` for gravity-driven debris burial (`0.0` disables burial).
    #[serde(default)]
    pub repose_cos: f32,
    /// Structural fabric mode.
    pub fabric: RockFabric,
    /// Granular noise octaves in `0..=8`.
    pub grain_octaves: u32,
    /// Deterministic rock seed.
    pub seed: u32,
}

fn default_light_color() -> [f32; 3] {
    [0.24, 0.23, 0.21]
}

fn default_debris_color() -> [f32; 3] {
    [0.18, 0.17, 0.16]
}

/// 208-byte GPU-aligned uniform/storage mirror of [`RockDescriptor`].
///
/// Every `vec3f` in WGSL sits on a 16-byte boundary followed immediately by one 4-byte scalar,
/// avoiding implicit uniform-address-space padding differences across Metal/Vulkan/DX12.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RockDescriptorGpu {
    /// Linear RGB primary reflectance.
    pub base_color: [f32; 3],
    /// Bulk porosity in `[0, 1]`.
    pub porosity: f32,
    /// Linear RGB secondary phase/band reflectance.
    pub secondary_color: [f32; 3],
    /// Dielectric specular IOR.
    pub specular_ior: f32,
    /// Linear RGB oxide/patina tint.
    pub oxide_color: [f32; 3],
    /// Base specular roughness.
    pub roughness: f32,
    /// Normalized bedding/foliation normal.
    pub bedding_normal: [f32; 3],
    /// Oren-Nayar diffuse roughness.
    pub diffuse_roughness: f32,
    /// Normalized primary joint reference axis.
    pub joint_reference: [f32; 3],
    /// Fracture angularity in `[0, 1]`.
    pub angularity: f32,
    /// Bedding spacing in metres.
    pub bedding_spacing_m: f32,
    /// Bedding relief in metres.
    pub bedding_relief_m: f32,
    /// Bedding colour modulation.
    pub bedding_tone: f32,
    /// Bedding fabric strength.
    pub bedding_strength: f32,
    /// Joint spacing in metres.
    pub joint_spacing_m: f32,
    /// Joint crevice width in metres.
    pub joint_width_m: f32,
    /// Joint relief depth in metres.
    pub joint_depth_m: f32,
    /// Joint jitter.
    pub joint_jitter: f32,
    /// Joint strength.
    pub joint_strength: f32,
    /// Joint crevice darkening.
    pub joint_darkening: f32,
    /// Grain scale in metres.
    pub grain_scale_m: f32,
    /// Grain height in metres.
    pub grain_height_m: f32,
    /// Weathering noise scale in metres.
    pub weathering_scale_m: f32,
    /// Weathering strength.
    pub weathering_strength: f32,
    /// Vertical runoff stain strength.
    pub runoff_strength: f32,
    /// Iron oxidation strength.
    pub fe_oxidation: f32,
    /// Two-phase mineral grain contrast.
    pub grain_contrast: f32,
    /// Filtered cleavage glint weight.
    pub cleavage_glint: f32,
    /// Specular/cleavage anisotropy.
    pub anisotropy: f32,
    /// [`RockFabric`] encoded as `u32`.
    pub fabric_kind: u32,
    /// Granular noise octave count (`0..=8`).
    pub grain_octaves: u32,
    /// Deterministic seed.
    pub seed: u32,
    /// Surface wetness in `[0, 1]` (Lagarde porosity darkening + water coat + puddles).
    pub wetness: f32,
    /// Upward-ledge moss / lichen colonization in `[0, 1]`.
    pub moss: f32,
    /// Pale/chalk/felsic mineral phase reflectance.
    pub light_color: [f32; 3],
    /// Macro formation package thickness in metres (`0.0` = single-tier).
    pub formation_scale_m: f32,
    /// Weathered clastic debris / talus / regolith reflectance.
    pub debris_color: [f32; 3],
    /// Cosine of angle of repose for gravity debris burial (`0.0` = off).
    pub repose_cos: f32,
}

const _: () = assert!(size_of::<RockDescriptorGpu>() == 208);

impl RockDescriptor {
    /// Packs this descriptor into the 208-byte WGSL uniform/storage representation.
    pub fn to_gpu(&self) -> RockDescriptorGpu {
        let bn = Vec3::from_array(self.bedding_normal);
        let bn = if bn.length_squared() > 1e-12 {
            bn.normalize()
        } else {
            Vec3::Z
        };
        let jr = Vec3::from_array(self.joint_reference);
        let jr = if jr.length_squared() > 1e-12 {
            jr.normalize()
        } else {
            Vec3::X
        };
        RockDescriptorGpu {
            base_color: self.base_color,
            porosity: self.porosity,
            secondary_color: self.secondary_color,
            specular_ior: self.specular_ior,
            oxide_color: self.oxide_color,
            roughness: self.roughness,
            bedding_normal: bn.to_array(),
            diffuse_roughness: self.diffuse_roughness,
            joint_reference: jr.to_array(),
            angularity: self.angularity,
            bedding_spacing_m: self.bedding_spacing_m,
            bedding_relief_m: self.bedding_relief_m,
            bedding_tone: self.bedding_tone,
            bedding_strength: self.bedding_strength,
            joint_spacing_m: self.joint_spacing_m,
            joint_width_m: self.joint_width_m,
            joint_depth_m: self.joint_depth_m,
            joint_jitter: self.joint_jitter,
            joint_strength: self.joint_strength,
            joint_darkening: self.joint_darkening,
            grain_scale_m: self.grain_scale_m,
            grain_height_m: self.grain_height_m,
            weathering_scale_m: self.weathering_scale_m,
            weathering_strength: self.weathering_strength,
            runoff_strength: self.runoff_strength,
            fe_oxidation: self.fe_oxidation,
            grain_contrast: self.grain_contrast,
            cleavage_glint: self.cleavage_glint,
            anisotropy: self.anisotropy,
            fabric_kind: self.fabric as u32,
            grain_octaves: self.grain_octaves,
            seed: self.seed,
            wetness: self.wetness,
            moss: self.moss,
            light_color: self.light_color,
            formation_scale_m: self.formation_scale_m,
            debris_color: self.debris_color,
            repose_cos: self.repose_cos,
        }
    }
}

/// Validation failure for a [`RockDescriptor`] or [`LithologyInput`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RockValidationError {
    /// A colour channel is non-finite or outside `[0, 1]`.
    InvalidColor(&'static str),
    /// A direction vector is zero or non-finite.
    InvalidDirection(&'static str),
    /// A positive metre scale is invalid.
    InvalidScale(&'static str),
    /// Joint width exceeds spacing or is negative/non-finite.
    InvalidJointWidth,
    /// A `[0, 1]` unit parameter is out of range or non-finite.
    InvalidUnit(&'static str),
    /// A nonnegative parameter is negative or non-finite.
    InvalidNonnegative(&'static str),
    /// Specular IOR is outside `[1.0, 2.5]` or non-finite.
    InvalidIor,
    /// Grain octave count exceeds 8.
    InvalidOctaves,
    /// Mineral mixture is empty, has negative/non-finite weights, or contains an unknown mineral.
    InvalidMinerals(String),
}

impl fmt::Display for RockValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidColor(field) => write!(f, "rock colour {field} is outside [0, 1] or non-finite"),
            Self::InvalidDirection(field) => write!(f, "rock direction {field} is zero or non-finite"),
            Self::InvalidScale(field) => write!(f, "rock scale {field} is not finite and positive"),
            Self::InvalidJointWidth => write!(f, "rock joint width is negative or exceeds spacing"),
            Self::InvalidUnit(field) => write!(f, "rock parameter {field} is outside [0, 1] or non-finite"),
            Self::InvalidNonnegative(field) => write!(f, "rock parameter {field} is negative or non-finite"),
            Self::InvalidIor => write!(f, "rock specular IOR is outside [1.0, 2.5]"),
            Self::InvalidOctaves => write!(f, "rock grain octave count exceeds 8"),
            Self::InvalidMinerals(msg) => write!(f, "invalid mineral mixture: {msg}"),
        }
    }
}

impl std::error::Error for RockValidationError {}

fn check_color(name: &'static str, c: [f32; 3]) -> Result<(), RockValidationError> {
    if c.iter().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x)) {
        return Err(RockValidationError::InvalidColor(name));
    }
    Ok(())
}

fn check_unit(name: &'static str, x: f32) -> Result<(), RockValidationError> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(RockValidationError::InvalidUnit(name));
    }
    Ok(())
}

fn check_pos(name: &'static str, x: f32) -> Result<(), RockValidationError> {
    if !x.is_finite() || x <= 0.0 {
        return Err(RockValidationError::InvalidScale(name));
    }
    Ok(())
}

fn check_nonneg(name: &'static str, x: f32) -> Result<(), RockValidationError> {
    if !x.is_finite() || x < 0.0 {
        return Err(RockValidationError::InvalidNonnegative(name));
    }
    Ok(())
}

/// Validates physical bounds of a [`RockDescriptor`] before GPU upload or shading.
pub fn validate_rock_descriptor(d: &RockDescriptor) -> Result<(), RockValidationError> {
    check_color("base_color", d.base_color)?;
    check_color("secondary_color", d.secondary_color)?;
    check_color("oxide_color", d.oxide_color)?;
    check_color("light_color", d.light_color)?;
    check_color("debris_color", d.debris_color)?;
    if !Vec3::from_array(d.bedding_normal).is_finite()
        || Vec3::from_array(d.bedding_normal).length_squared() <= 1e-12
    {
        return Err(RockValidationError::InvalidDirection("bedding_normal"));
    }
    if !Vec3::from_array(d.joint_reference).is_finite()
        || Vec3::from_array(d.joint_reference).length_squared() <= 1e-12
    {
        return Err(RockValidationError::InvalidDirection("joint_reference"));
    }
    check_unit("porosity", d.porosity)?;
    if !d.specular_ior.is_finite() || !(1.0..=2.5).contains(&d.specular_ior) {
        return Err(RockValidationError::InvalidIor);
    }
    check_unit("roughness", d.roughness)?;
    check_unit("diffuse_roughness", d.diffuse_roughness)?;
    check_unit("angularity", d.angularity)?;
    check_pos("bedding_spacing_m", d.bedding_spacing_m)?;
    check_nonneg("bedding_relief_m", d.bedding_relief_m)?;
    check_unit("bedding_tone", d.bedding_tone)?;
    check_unit("bedding_strength", d.bedding_strength)?;
    check_pos("joint_spacing_m", d.joint_spacing_m)?;
    if !d.joint_width_m.is_finite() || d.joint_width_m < 0.0 || d.joint_width_m > d.joint_spacing_m {
        return Err(RockValidationError::InvalidJointWidth);
    }
    check_nonneg("joint_depth_m", d.joint_depth_m)?;
    check_nonneg("joint_jitter", d.joint_jitter)?;
    check_unit("joint_strength", d.joint_strength)?;
    check_unit("joint_darkening", d.joint_darkening)?;
    check_pos("grain_scale_m", d.grain_scale_m)?;
    check_nonneg("grain_height_m", d.grain_height_m)?;
    check_pos("weathering_scale_m", d.weathering_scale_m)?;
    check_unit("weathering_strength", d.weathering_strength)?;
    check_unit("runoff_strength", d.runoff_strength)?;
    check_unit("fe_oxidation", d.fe_oxidation)?;
    check_unit("grain_contrast", d.grain_contrast)?;
    check_unit("cleavage_glint", d.cleavage_glint)?;
    check_unit("anisotropy", d.anisotropy)?;
    check_unit("wetness", d.wetness)?;
    check_unit("moss", d.moss)?;
    check_nonneg("formation_scale_m", d.formation_scale_m)?;
    check_unit("repose_cos", d.repose_cos)?;
    if d.grain_octaves > 8 {
        return Err(RockValidationError::InvalidOctaves);
    }
    Ok(())
}

/// Default alpine limestone matching the baseline Säntis/Dolomites terrain captures.
pub fn alpine_limestone_default() -> RockDescriptor {
    RockDescriptor {
        base_color: [0.155, 0.150, 0.145],
        porosity: 0.10,
        secondary_color: [0.095, 0.092, 0.090],
        specular_ior: 1.55,
        oxide_color: [0.255, 0.195, 0.120],
        roughness: 0.68,
        bedding_normal: Vec3::new(0.09, -0.14, 1.0).normalize().to_array(),
        diffuse_roughness: 0.56,
        joint_reference: Vec3::new(0.8649749, 0.5017774, 0.0).normalize().to_array(),
        angularity: 0.85,
        bedding_spacing_m: 5.8,
        bedding_relief_m: 0.13,
        bedding_tone: 0.14,
        bedding_strength: 0.90,
        joint_spacing_m: 5.4,
        joint_width_m: 0.34,
        joint_depth_m: 0.13,
        joint_jitter: 0.95,
        joint_strength: 0.85,
        joint_darkening: 0.24,
        grain_scale_m: 20.0,
        grain_height_m: 3.8,
        weathering_scale_m: 24.0,
        weathering_strength: 0.35,
        runoff_strength: 0.55,
        fe_oxidation: 0.14,
        grain_contrast: 0.14,
        cleavage_glint: 0.22,
        anisotropy: 0.0,
        wetness: 0.0,
        moss: 0.0,
        light_color: [0.245, 0.240, 0.228],
        formation_scale_m: 44.0,
        debris_color: [0.175, 0.170, 0.162],
        repose_cos: 0.835,
        fabric: RockFabric::Stratified,
        grain_octaves: 5,
        seed: 0x71d0_5a31,
    }
}

/// Compiles a `planet-core` lithology + tectonic context into a validated [`RockDescriptor`].
pub fn compile_rock_descriptor(
    lith: &LithologyInput,
    tect: &TectonicContext,
) -> Result<RockDescriptor, RockValidationError> {
    check_unit("porosity", lith.porosity)?;
    check_unit("strain", tect.strain)?;
    check_unit("weathering_age", tect.weathering_age)?;
    let bedding_normal = Vec3::from_array(tect.bedding_normal);
    if !bedding_normal.is_finite() || bedding_normal.length_squared() <= 1e-12 {
        return Err(RockValidationError::InvalidDirection("bedding_normal"));
    }
    let joint_reference = Vec3::from_array(tect.joint_reference);
    if !joint_reference.is_finite() || joint_reference.length_squared() <= 1e-12 {
        return Err(RockValidationError::InvalidDirection("joint_reference"));
    }
    if lith.minerals.is_empty() {
        return Err(RockValidationError::InvalidMinerals("mineral list is empty".into()));
    }

    let mut total_w = 0.0_f32;
    let mut mean_albedo = Vec3::ZERO;
    let mut light_albedo = Vec3::ZERO;
    let mut dark_albedo = Vec3::ZERO;
    let mut light_w = 0.0_f32;
    let mut dark_w = 0.0_f32;
    let mut mean_ior = 0.0_f32;
    let mut mean_rough = 0.0_f32;
    let mut mean_glint = 0.0_f32;
    let mut mean_fe_ox = 0.0_f32;
    let mut mica_fraction = 0.0_f32;

    for (name, w) in &lith.minerals {
        if !w.is_finite() || *w < 0.0 {
            return Err(RockValidationError::InvalidMinerals(format!(
                "invalid weight {w} for mineral {name}"
            )));
        }
        let opt = mineral_optics(name).ok_or_else(|| {
            RockValidationError::InvalidMinerals(format!("unknown mineral '{name}'"))
        })?;
        total_w += *w;
        mean_albedo += opt.albedo * *w;
        mean_ior += opt.ior * *w;
        mean_rough += opt.roughness * *w;
        mean_glint += opt.cleavage_glint * *w;
        mean_fe_ox += opt.fe_oxidation * *w;
        if opt.is_dark_phase {
            dark_albedo += opt.albedo * *w;
            dark_w += *w;
        } else {
            light_albedo += opt.albedo * *w;
            light_w += *w;
        }
        if matches!(name.as_str(), "muscovite" | "phlogopite" | "annite" | "graphite") {
            mica_fraction += *w;
        }
    }
    if total_w <= 1e-6 {
        return Err(RockValidationError::InvalidMinerals(
            "mineral weights sum to zero".into(),
        ));
    }

    let inv_total = 1.0 / total_w;
    mean_albedo *= inv_total;
    mean_ior = (mean_ior * inv_total).clamp(1.0, 2.5);
    mean_rough *= inv_total;
    mean_glint *= inv_total;
    mean_fe_ox *= inv_total;
    mica_fraction *= inv_total;

    let light_col = if light_w > 1e-5 {
        light_albedo / light_w
    } else {
        mean_albedo * 1.15
    };
    let dark_col = if dark_w > 1e-5 {
        dark_albedo / dark_w
    } else {
        mean_albedo * 0.72
    };
    let phase_balance = (4.0 * (light_w * inv_total) * (dark_w * inv_total)).clamp(0.0, 1.0);

    // Porosity, volcanic groundmass absorption & weathering dampen bright grain albedo toward field rock reflectance.
    let porosity_darken = 1.0 - 0.35 * lith.porosity;
    let age_darken = 1.0 - 0.16 * tect.weathering_age;
    let dark_frac = (dark_w * inv_total).clamp(0.0, 1.0);
    let class_darken = match lith.class {
        RockClass::IgneousVolcanic => (1.0 - 1.25 * dark_frac).clamp(0.24, 1.0),
        RockClass::IgneousPlutonic => 0.76,
        _ => 1.0,
    };
    let base_color = (mean_albedo * porosity_darken * age_darken * class_darken).clamp(Vec3::ZERO, Vec3::ONE);
    let sec_darken = if lith.class == RockClass::Sedimentary { 0.66 } else { 1.0 };
    let secondary_color = (dark_col * porosity_darken * age_darken * class_darken * sec_darken)
        .clamp(Vec3::ZERO, Vec3::ONE);
    // Pale felsic/chalk/buff end-member derived from non-dark mineral optics (e.g. quartz/calcite/kaolinite).
    // Real interbedded lithology contrasts are bounded: bright beds sit at most ~1.6x the base
    // rock reflectance per channel, so chalk beds never wash the cliff out to plaster.
    let light_color = base_color
        .lerp((light_col * (1.0 - 0.18 * lith.porosity) * class_darken * 1.18).clamp(Vec3::ZERO, Vec3::splat(0.76)), 0.78)
        .clamp(Vec3::ZERO, Vec3::splat(0.78))
        .min(base_color * 1.6 + Vec3::splat(0.02));

    // Nonlinear pigment response: trace hematite/goethite coats grain surfaces with high optical
    // absorption cross-section (2% hematite yields strong terracotta staining), while zero-Fe
    // lithologies (rock salt, ice, anorthosite) remain unstained.
    let fe_pigment = (1.0 - (-mean_fe_ox * 16.0).exp()).clamp(0.0, 1.0);
    let oxide_color = Vec3::new(0.16, 0.145, 0.125)
        .lerp(Vec3::new(0.31, 0.115, 0.048), fe_pigment)
        .clamp(Vec3::ZERO, Vec3::ONE);

    // Bulk grain-coating staining: in a pigment-coated granular medium, light scatteres through
    // many grain-contact transmission events, so even trace ferric coatings absorb blue-green
    // far out of proportion to their volumetric fraction. The whole rock body — not just
    // oxide-marker beds — takes the terracotta cast; unit optical depth transmission is the
    // measured response of hematite-stained quartz arenite.
    let stain_t = fe_pigment * 1.25;
    let stain = Vec3::new(0.90f32.powf(stain_t), 0.45f32.powf(stain_t), 0.25f32.powf(stain_t));
    let base_color = (base_color * stain).clamp(Vec3::ZERO, Vec3::ONE);
    let secondary_color = (secondary_color * stain).clamp(Vec3::ZERO, Vec3::ONE);
    let light_color = light_color * Vec3::new(1.0, stain.y.max(0.82), stain.z.max(0.72));

    // Weathered clastic debris/dust: finely ground host mineral + mild ferric dust desaturation.
    let debris_lum = base_color.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    let debris_color = base_color
        .lerp(Vec3::splat(debris_lum * 1.08), 0.25)
        .lerp(oxide_color * 1.12, 0.22 * fe_pigment)
        .clamp(Vec3::ZERO, Vec3::splat(0.72));

    let strain = tect.strain;
    let age = tect.weathering_age;
    let (
        fabric,
        angularity,
        bedding_spacing_m,
        bedding_relief_m,
        bedding_tone,
        bedding_strength,
        joint_spacing_m,
        joint_width_m,
        joint_depth_m,
        joint_jitter,
        joint_strength,
        joint_darkening,
        grain_scale_m,
        grain_height_m,
        grain_contrast,
        anisotropy,
        runoff_strength,
        formation_scale_m,
        repose_cos,
    ) = match lith.class {
        RockClass::Sedimentary => {
            let is_carbonate = lith.id == "limestone" || lith.id == "dolostone";
            let is_shale = lith.id == "shale";
            let bed_sp = if is_shale {
                0.85
            } else if is_carbonate {
                5.4
            } else {
                3.4
            };
            (
                RockFabric::Stratified,
                if is_shale { 0.76 } else { 0.88 },
                bed_sp,
                if is_shale { 0.08 } else { 0.16 },
                if is_carbonate { 0.15 } else { 0.28 },
                0.90,
                3.8 + (1.0 - strain) * 3.5,
                0.28_f32,
                0.12 + 0.07 * strain,
                0.85,
                0.60 + 0.36 * strain,
                0.28 + 0.18 * strain,
                16.0,
                3.2,
                0.14 + 0.12 * phase_balance,
                (mica_fraction * 1.5).clamp(0.0, 0.45),
                0.48 + 0.32 * age,
                if is_shale { 22.0 } else if is_carbonate { 42.0 } else { 36.0 },
                0.829, // cos(34 deg) clastic sedimentary scree repose
            )
        }
        RockClass::IgneousPlutonic => (
            RockFabric::MassiveExfoliating,
            0.78 + 0.16 * strain,
            11.0,
            0.03,
            0.04,
            0.08,
            6.5 + (1.0 - strain) * 6.0,
            0.36,
            0.13 + 0.07 * strain,
            0.70,
            0.68 + 0.28 * strain,
            0.34 + 0.14 * strain,
            8.5,
            2.4,
            (0.45 + 0.45 * phase_balance).clamp(0.0, 1.0),
            0.0,
            0.28 + 0.28 * age,
            0.0,
            0.809, // cos(36 deg) coarse angular plutonic talus
        ),
        RockClass::IgneousVolcanic => (
            RockFabric::ColumnarVolcanic,
            0.92,
            7.5,
            0.07,
            0.08,
            0.40,
            1.8 + (1.0 - strain) * 1.8,
            0.16,
            0.15 + 0.06 * strain,
            0.42,
            0.70 + 0.25 * strain,
            0.34,
            10.0,
            2.1,
            0.12 + 0.18 * phase_balance,
            0.0,
            0.20 + 0.22 * age,
            26.0,
            0.809, // cos(36 deg) angular basaltic talus
        ),
        RockClass::Metamorphic => (
            RockFabric::FoliatedMetamorphic,
            0.82,
            4.2,
            0.09,
            0.16,
            0.48,
            3.2 + (1.0 - strain) * 3.0,
            0.22,
            0.11 + 0.05 * strain,
            0.78,
            0.72 + 0.22 * strain,
            0.32,
            11.0,
            2.7,
            (0.40 + 0.40 * phase_balance).clamp(0.0, 1.0),
            (0.28 + 1.8 * mica_fraction).clamp(0.0, 0.85),
            0.34 + 0.28 * age,
            32.0,
            0.819, // cos(35 deg)
        ),
        RockClass::Unconsolidated => (
            RockFabric::ClasticFragmented,
            0.35,
            12.0,
            0.02,
            0.06,
            0.10,
            1.4,
            0.18,
            0.05,
            1.10,
            0.30,
            0.14,
            6.0,
            1.5,
            0.22 + 0.20 * phase_balance,
            0.0,
            0.10,
            0.0,
            0.866, // cos(30 deg) loose regolith
        ),
        RockClass::Ice => (
            RockFabric::Stratified,
            0.70,
            4.5,
            0.05,
            0.10,
            0.55,
            4.5,
            0.24,
            0.09,
            0.65,
            0.50,
            0.12,
            9.0,
            1.6,
            0.10,
            0.0,
            0.05,
            24.0,
            0.0,
        ),
    };

    // High porosity boosts diffuse Oren-Nayar roughness and specular roughness.
    let roughness = (mean_rough + 0.28 * lith.porosity).clamp(0.18, 0.96);
    let diffuse_roughness = (0.45 + 0.45 * lith.porosity + 0.12 * (1.0 - angularity)).clamp(0.25, 0.95);

    let desc = RockDescriptor {
        base_color: base_color.to_array(),
        porosity: lith.porosity,
        secondary_color: secondary_color.to_array(),
        specular_ior: mean_ior,
        oxide_color: oxide_color.to_array(),
        roughness,
        bedding_normal: bedding_normal.normalize().to_array(),
        diffuse_roughness,
        joint_reference: joint_reference.normalize().to_array(),
        angularity,
        bedding_spacing_m,
        bedding_relief_m,
        bedding_tone,
        bedding_strength,
        joint_spacing_m,
        joint_width_m: joint_width_m.min(joint_spacing_m * 0.5),
        joint_depth_m,
        joint_jitter,
        joint_strength,
        joint_darkening,
        grain_scale_m,
        grain_height_m,
        weathering_scale_m: 20.0,
        weathering_strength: (0.18 + 0.35 * age).clamp(0.0, 1.0),
        runoff_strength: runoff_strength.clamp(0.0, 1.0),
        fe_oxidation: (fe_pigment * (0.35 + 0.65 * age)).clamp(0.0, 1.0),
        grain_contrast,
        cleavage_glint: mean_glint.clamp(0.0, 1.0),
        anisotropy,
        wetness: 0.0,
        moss: 0.0,
        light_color: light_color.to_array(),
        formation_scale_m,
        debris_color: debris_color.to_array(),
        repose_cos,
        fabric,
        grain_octaves: 5,
        seed: tect.seed,
    };
    validate_rock_descriptor(&desc)?;
    Ok(desc)
}

const PRESET_IDS: &[&str] = &[
    "limestone",
    "granite",
    "basalt",
    "sandstone",
    "gneiss",
    "schist",
    "andesite",
    "peridotite",
    "shale",
    "dolostone",
    "rock_salt",
    "laterite",
    "basaltic_regolith",
    "gabbro",
    "granodiorite",
    "lunar_anorthosite",
    "lunar_feldspathic_highlands",
    "lunar_upper_crust",
    "lunar_lower_crust",
    "mare_basalt_high_ti",
    "mare_basalt_low_ti",
    "water_ice",
];

/// Every preset identifier accepted by [`rock_preset`].
pub fn rock_preset_ids() -> &'static [&'static str] {
    PRESET_IDS
}

/// Returns a validated [`RockDescriptor`] for a named rock preset matching
/// `planet-core/data/materials/materials.toml` (plus `"gneiss"` and `"schist"` metamorphic
/// placeholders).
pub fn rock_preset(id: &str) -> Option<RockDescriptor> {
    if id == "limestone" {
        return Some(alpine_limestone_default());
    }
    let tect = TectonicContext::default();
    let (class, porosity, minerals): (RockClass, f32, &[(&str, f32)]) = match id {
        "granite" => (
            RockClass::IgneousPlutonic,
            0.01,
            &[
                ("quartz", 0.30),
                ("orthoclase", 0.30),
                ("albite", 0.28),
                ("muscovite", 0.05),
                ("phlogopite", 0.05),
                ("magnetite", 0.02),
            ],
        ),
        "andesite" => (
            RockClass::IgneousVolcanic,
            0.05,
            &[
                ("albite", 0.35),
                ("anorthite", 0.20),
                ("enstatite", 0.15),
                ("diopside", 0.10),
                ("quartz", 0.08),
                ("orthoclase", 0.07),
                ("magnetite", 0.05),
            ],
        ),
        "basalt" => (
            RockClass::IgneousVolcanic,
            0.05,
            &[
                ("anorthite", 0.30),
                ("albite", 0.15),
                ("diopside", 0.25),
                ("enstatite", 0.15),
                ("forsterite", 0.07),
                ("fayalite", 0.03),
                ("magnetite", 0.03),
                ("ilmenite", 0.02),
            ],
        ),
        "peridotite" => (
            RockClass::IgneousPlutonic,
            0.01,
            &[
                ("forsterite", 0.62),
                ("fayalite", 0.08),
                ("enstatite", 0.20),
                ("diopside", 0.08),
                ("chromite", 0.02),
            ],
        ),
        "sandstone" => (
            RockClass::Sedimentary,
            0.15,
            &[
                ("quartz", 0.85),
                ("orthoclase", 0.08),
                ("kaolinite", 0.05),
                ("hematite", 0.02),
            ],
        ),
        "shale" => (
            RockClass::Sedimentary,
            0.10,
            &[
                ("kaolinite", 0.55),
                ("quartz", 0.25),
                ("muscovite", 0.12),
                ("calcite", 0.05),
                ("pyrite", 0.03),
            ],
        ),
        "dolostone" => (
            RockClass::Sedimentary,
            0.08,
            &[("dolomite", 0.90), ("calcite", 0.08), ("quartz", 0.02)],
        ),
        "rock_salt" => (
            RockClass::Sedimentary,
            0.01,
            &[("halite", 0.92), ("anhydrite", 0.05), ("gypsum", 0.03)],
        ),
        "laterite" => (
            RockClass::Unconsolidated,
            0.35,
            &[
                ("goethite", 0.35),
                ("gibbsite", 0.25),
                ("hematite", 0.20),
                ("kaolinite", 0.15),
                ("quartz", 0.05),
            ],
        ),
        "basaltic_regolith" => (
            RockClass::Unconsolidated,
            0.45,
            &[
                ("anorthite", 0.35),
                ("diopside", 0.25),
                ("enstatite", 0.15),
                ("ilmenite", 0.08),
                ("forsterite", 0.07),
                ("fayalite", 0.05),
                ("albite", 0.03),
                ("native_iron", 0.02),
            ],
        ),
        "gabbro" => (
            RockClass::IgneousPlutonic,
            0.01,
            &[
                ("anorthite", 0.3506),
                ("diopside", 0.2791),
                ("albite", 0.1811),
                ("hedenbergite", 0.0731),
                ("forsterite", 0.0719),
                ("fayalite", 0.0241),
                ("magnetite", 0.0069),
                ("ilmenite", 0.0063),
                ("enstatite", 0.0053),
                ("ferrosilite", 0.0016),
            ],
        ),
        "granodiorite" => (
            RockClass::IgneousPlutonic,
            0.01,
            &[
                ("albite", 0.3068),
                ("quartz", 0.2462),
                ("orthoclase", 0.1427),
                ("anorthite", 0.1369),
                ("pargasite", 0.0576),
                ("annite", 0.049),
                ("phlogopite", 0.0416),
                ("magnetite", 0.0192),
            ],
        ),
        "lunar_anorthosite" => (
            RockClass::IgneousPlutonic,
            0.12,
            &[
                ("anorthite", 0.9458),
                ("albite", 0.0281),
                ("ferrosilite", 0.0144),
                ("enstatite", 0.0117),
            ],
        ),
        "lunar_feldspathic_highlands" => (
            RockClass::IgneousPlutonic,
            0.12,
            &[
                ("anorthite", 0.7553),
                ("enstatite", 0.0561),
                ("forsterite", 0.0444),
                ("ferrosilite", 0.0331),
                ("albite", 0.0301),
                ("diopside", 0.0298),
                ("fayalite", 0.0289),
                ("hedenbergite", 0.0153),
                ("ilmenite", 0.004),
                ("orthoclase", 0.002),
                ("chromite", 0.001),
            ],
        ),
        "lunar_upper_crust" => (
            RockClass::IgneousPlutonic,
            0.12,
            &[
                ("anorthite", 0.8158),
                ("albite", 0.032),
                ("enstatite", 0.0439),
                ("forsterite", 0.0425),
                ("fayalite", 0.0361),
                ("ferrosilite", 0.0297),
            ],
        ),
        "lunar_lower_crust" => (
            RockClass::IgneousPlutonic,
            0.12,
            &[
                ("anorthite", 0.7017),
                ("albite", 0.0276),
                ("enstatite", 0.0781),
                ("forsterite", 0.0755),
                ("fayalite", 0.0643),
                ("ferrosilite", 0.0528),
            ],
        ),
        "mare_basalt_high_ti" => (
            RockClass::IgneousVolcanic,
            0.05,
            &[
                ("ilmenite", 0.2477),
                ("anorthite", 0.2237),
                ("enstatite", 0.1784),
                ("diopside", 0.1547),
                ("ferrosilite", 0.0889),
                ("hedenbergite", 0.0673),
                ("albite", 0.0319),
                ("orthoclase", 0.0029),
                ("forsterite", 0.0022),
                ("fayalite", 0.0012),
                ("fluorapatite", 0.0011),
            ],
        ),
        "mare_basalt_low_ti" => (
            RockClass::IgneousVolcanic,
            0.05,
            &[
                ("anorthite", 0.2232),
                ("ferrosilite", 0.1872),
                ("enstatite", 0.138),
                ("hedenbergite", 0.1099),
                ("fayalite", 0.1073),
                ("diopside", 0.0929),
                ("forsterite", 0.0718),
                ("ilmenite", 0.0421),
                ("albite", 0.0235),
                ("orthoclase", 0.0025),
                ("fluorapatite", 0.0016),
            ],
        ),
        "water_ice" => (RockClass::Ice, 0.0, &[("water_ice", 1.0)]),
        // Placeholder metamorphic modes until planet-core adds verified gneiss/schist data.
        "gneiss" => (
            RockClass::Metamorphic,
            0.01,
            &[
                ("quartz", 0.34),
                ("orthoclase", 0.24),
                ("albite", 0.20),
                ("annite", 0.14),
                ("pargasite", 0.06),
                ("almandine", 0.02),
            ],
        ),
        "schist" => (
            RockClass::Metamorphic,
            0.02,
            &[
                ("muscovite", 0.40),
                ("quartz", 0.34),
                ("annite", 0.16),
                ("albite", 0.06),
                ("almandine", 0.04),
            ],
        ),
        _ => return None,
    };
    let input = LithologyInput {
        id: id.to_owned(),
        class,
        porosity,
        minerals: minerals.iter().map(|&(m, w)| (m.to_owned(), w)).collect(),
    };
    compile_rock_descriptor(&input, &tect).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Catches invalid mineral tables, out-of-range optical parameters, or collapsed rock archetypes across all planet-core presets.
    #[test]
    fn all_presets_compile_and_separate_five_archetypes() {
        for &id in rock_preset_ids() {
            let desc = rock_preset(id).unwrap_or_else(|| panic!("preset '{id}' failed to compile"));
            validate_rock_descriptor(&desc).unwrap_or_else(|e| panic!("preset '{id}' invalid: {e}"));
        }
        let lime = rock_preset("limestone").unwrap();
        let gran = rock_preset("granite").unwrap();
        let bas = rock_preset("basalt").unwrap();
        let sand = rock_preset("sandstone").unwrap();
        let gnei = rock_preset("gneiss").unwrap();
        assert_eq!(lime.fabric, RockFabric::Stratified);
        assert_eq!(gran.fabric, RockFabric::MassiveExfoliating);
        assert_eq!(bas.fabric, RockFabric::ColumnarVolcanic);
        assert_eq!(gnei.fabric, RockFabric::FoliatedMetamorphic);
        assert!(sand.porosity > gran.porosity);
        assert!(gran.base_color[0] > bas.base_color[0] * 1.5);
        // Guards aphanitic mafic groundmass darkening so basalt reads as dark volcanic stone rather than mid-grey.
        assert!(bas.base_color[0] < 0.12);
    }

    // Catches Rust/GPU uniform packing drift and regression of the baseline alpine limestone parameters.
    #[test]
    fn gpu_packing_and_alpine_baseline_match_contract() {
        let lime = alpine_limestone_default();
        validate_rock_descriptor(&lime).unwrap();
        let gpu = lime.to_gpu();
        assert_eq!(size_of::<RockDescriptorGpu>(), 208);
        assert_eq!(gpu.base_color, [0.155, 0.150, 0.145]);
        assert_eq!(gpu.fabric_kind, RockFabric::Stratified as u32);
        assert_eq!(gpu.grain_octaves, 5);
    }

    // Catches wetness/moss validation bypassing 0..=1 bounds or dropping them when packing RockDescriptorGpu.
    #[test]
    fn wetness_validation_and_gpu_packing() {
        let mut desc = rock_preset("sandstone").unwrap();
        desc.wetness = 0.85;
        desc.moss = 0.60;
        validate_rock_descriptor(&desc).unwrap();
        let gpu = desc.to_gpu();
        assert!((gpu.wetness - 0.85).abs() < 1e-6);
        assert!((gpu.moss - 0.60).abs() < 1e-6);
        for bad in [-0.01_f32, 1.01, f32::NAN] {
            desc.wetness = bad;
            assert!(validate_rock_descriptor(&desc).is_err(), "expected error for wetness={bad}");
            desc.wetness = 0.0;
            desc.moss = bad;
            assert!(validate_rock_descriptor(&desc).is_err(), "expected error for moss={bad}");
            desc.moss = 0.0;
        }
    }
}
