//! The shading contract's types (decisions 0008, 0009), mirroring `wesl/surface.wesl` field for
//! field, for the CPU reference renderer, bakes and tests. Units as in the WGSL: metres,
//! radians, nits; positions in render space.

use glam::{Mat2, Mat3, Vec2, Vec3, Vec4};

/// A value and its change per pixel step in x and y.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dual2 {
    /// The value.
    pub v: Vec2,
    /// Change per pixel in x.
    pub dx: Vec2,
    /// Change per pixel in y.
    pub dy: Vec2,
}

/// A 3-vector and its change per pixel step in x and y.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dual3 {
    /// The value.
    pub v: Vec3,
    /// Change per pixel in x.
    pub dx: Vec3,
    /// Change per pixel in y.
    pub dy: Vec3,
}

/// `dual2_add`.
impl std::ops::Add for Dual2 {
    type Output = Dual2;
    fn add(self, b: Dual2) -> Dual2 {
        Dual2 {
            v: self.v + b.v,
            dx: self.dx + b.dx,
            dy: self.dy + b.dy,
        }
    }
}

/// `dual3_add`.
impl std::ops::Add for Dual3 {
    type Output = Dual3;
    fn add(self, b: Dual3) -> Dual3 {
        Dual3 {
            v: self.v + b.v,
            dx: self.dx + b.dx,
            dy: self.dy + b.dy,
        }
    }
}

impl Dual2 {
    /// A constant.
    pub fn constant(v: Vec2) -> Self {
        Dual2 {
            v,
            dx: Vec2::ZERO,
            dy: Vec2::ZERO,
        }
    }
    /// `dual2_scale`.
    pub fn scale(self, s: f32) -> Self {
        Dual2 {
            v: self.v * s,
            dx: self.dx * s,
            dy: self.dy * s,
        }
    }
    /// `dual2_scale2`.
    pub fn scale2(self, s: Vec2) -> Self {
        Dual2 {
            v: self.v * s,
            dx: self.dx * s,
            dy: self.dy * s,
        }
    }
    /// `dual2_offset`.
    pub fn offset(self, o: Vec2) -> Self {
        Dual2 {
            v: self.v + o,
            ..self
        }
    }
    /// `dual2_affine`: `m · a + o`.
    pub fn affine(self, m: Mat2, o: Vec2) -> Self {
        Dual2 {
            v: m * self.v + o,
            dx: m * self.dx,
            dy: m * self.dy,
        }
    }
}

impl Dual3 {
    /// A constant.
    pub fn constant(v: Vec3) -> Self {
        Dual3 {
            v,
            dx: Vec3::ZERO,
            dy: Vec3::ZERO,
        }
    }
    /// `dual3_scale`.
    pub fn scale(self, s: f32) -> Self {
        Dual3 {
            v: self.v * s,
            dx: self.dx * s,
            dy: self.dy * s,
        }
    }
    /// `dual3_offset`.
    pub fn offset(self, o: Vec3) -> Self {
        Dual3 {
            v: self.v + o,
            ..self
        }
    }
    /// `dual3_transform`.
    pub fn transform(self, m: Mat3) -> Self {
        Dual3 {
            v: m * self.v,
            dx: m * self.dx,
            dy: m * self.dy,
        }
    }
    /// `dual3_yz`: the projection along x.
    pub fn yz(self) -> Dual2 {
        Dual2 {
            v: Vec2::new(self.v.y, self.v.z),
            dx: Vec2::new(self.dx.y, self.dx.z),
            dy: Vec2::new(self.dy.y, self.dy.z),
        }
    }
    /// `dual3_zx`: the projection along y.
    pub fn zx(self) -> Dual2 {
        Dual2 {
            v: Vec2::new(self.v.z, self.v.x),
            dx: Vec2::new(self.dx.z, self.dx.x),
            dy: Vec2::new(self.dy.z, self.dy.x),
        }
    }
    /// `dual3_xy`: the projection along z.
    pub fn xy(self) -> Dual2 {
        Dual2 {
            v: self.v.truncate(),
            dx: self.dx.truncate(),
            dy: self.dy.truncate(),
        }
    }
    /// `dual3_footprint`: the pixel's footprint on the surface, metres.
    pub fn footprint(self) -> f32 {
        self.dx.length().max(self.dy.length())
    }
}

/// What geometry gives a material (`SurfaceInput`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)] // fields documented in the WGSL
pub struct SurfaceInput {
    pub position: Dual3,
    pub normal: Vec3,
    pub tangent: Vec4,
    pub uv0: Dual2,
    pub uv1: Dual2,
    pub color: Vec4,
    pub front_facing: bool,
    pub footprint: f32,
    pub view_dir: Vec3,
    pub instance: u32,
    pub material: u32,
    pub primitive: u32,
}

/// `Geometry`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct Geometry {
    pub position: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub geometric_normal: Vec3,
    pub coat_normal: Vec3,
    pub opacity: f32,
    pub thin_walled: bool,
}

/// `BaseSlab`: OpenPBR's base, specular, transmission and subsurface parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct BaseSlab {
    pub weight: f32,
    pub color: Vec3,
    pub metalness: f32,
    pub diffuse_roughness: f32,
    pub porosity: f32,
    pub specular_weight: f32,
    pub specular_color: Vec3,
    pub specular_roughness: f32,
    pub specular_anisotropy: f32,
    pub specular_ior: f32,
    pub transmission_weight: f32,
    pub transmission_color: Vec3,
    pub transmission_depth: f32,
    pub transmission_scatter: Vec3,
    pub transmission_scatter_anisotropy: f32,
    pub transmission_dispersion_scale: f32,
    pub transmission_dispersion_abbe: f32,
    pub subsurface_weight: f32,
    pub subsurface_color: Vec3,
    pub subsurface_radius: f32,
    pub subsurface_radius_scale: Vec3,
    pub subsurface_scatter_anisotropy: f32,
}

/// `ThinFilm`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct ThinFilm {
    pub weight: f32,
    pub thickness: f32,
    pub ior: f32,
}

/// `Coat`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct Coat {
    pub weight: f32,
    pub color: Vec3,
    pub roughness: f32,
    pub anisotropy: f32,
    pub ior: f32,
    pub darkening: f32,
}

/// Environment layer kinds (`ENV_*`).
#[allow(missing_docs)]
pub mod env {
    pub const NONE: u32 = 0;
    pub const WET: u32 = 1;
    pub const SNOW: u32 = 2;
    pub const FROST: u32 = 3;
    pub const DUST: u32 = 4;
    pub const MOSS: u32 = 5;
}

/// `EnvLayer`: weather or growth on top of a surface.
///
/// `env0` is the lower environment layer (nearer the base material) and `env1` the upper one.
/// `coverage` is the horizontal fraction of the shaded footprint covered by the layer; it is not
/// an opacity multiplier. When both layers cover fractions of one footprint they are treated as
/// statistically independent; the compact contract carries no spatial correlation. For snow,
/// `thickness` is the physical snow depth in the covered part, `color` the hemispherical albedo
/// of the equivalent optically deep scattering medium, `roughness` the roughness of its air/ice
/// interface, and `ior` that interface's index of refraction. `normal` is the snow surface normal;
/// a zero vector means that the layer inherits the geometry normal. `scattering` is the volume's
/// transport scattering coefficient in inverse metres, and `forward` the strength of the
/// energy-neutral first-order forward redistribution in `[0, 1]`. Thickness sets optical depth in
/// the BSDF; it does not displace the surface geometry. A snow layer with positive coverage must
/// have positive thickness and a positive finite scattering coefficient.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct EnvLayer {
    pub kind: u32,
    pub coverage: f32,
    pub color: Vec3,
    pub roughness: f32,
    pub ior: f32,
    pub thickness: f32,
    pub normal: Vec3,
    /// Transport-filtered snow normal. Zero inherits the interface normal.
    pub volume_normal: Vec3,
    pub scattering: f32,
    /// Up to four crystal faces. Each xyz is that face's normal times the fraction of the
    /// footprint its specular lobe occupies, and w is its roughness. The fractions sum to at most
    /// one and are removed from the smooth lobe. Zero leaves the whole ice reflection on the
    /// smooth lobe.
    pub interface_facets: [Vec4; 4],
    /// Fraction of the footprint whose direct diffuse response uses each crystal face's normal.
    /// Parallel to `interface_facets`. The components sum to at most one. Zero keeps the
    /// aggregate normal.
    pub grain_coverage: Vec4,
    /// Signed angular redistribution from the resolved grain population.
    pub grain_forward: f32,
    pub forward: f32,
}

impl EnvLayer {
    /// A snow layer at the reference ice IOR (OpenPBR's snow example uses 1.31), with the
    /// canonical reference transport scattering coefficient and no first-order forward correction.
    pub fn snow(coverage: f32, color: Vec3, roughness: f32, thickness: f32) -> Self {
        Self::snow_optics(
            coverage,
            color,
            roughness,
            thickness,
            Vec3::ZERO,
            crate::pbr::layered::SNOW_SCATTERING_COEFFICIENT,
            0.0,
        )
    }

    /// A snow layer with explicit optical response fields. `normal` at or below the reliable
    /// normalization threshold (squared length 1e-12, including zero) inherits the geometry
    /// normal; `scattering` is in inverse metres; `forward` is in `[0, 1]`.
    pub fn snow_optics(
        coverage: f32,
        color: Vec3,
        roughness: f32,
        thickness: f32,
        normal: Vec3,
        scattering: f32,
        forward: f32,
    ) -> Self {
        EnvLayer {
            kind: env::SNOW,
            coverage,
            color,
            roughness,
            ior: 1.31,
            thickness,
            normal,
            volume_normal: Vec3::ZERO,
            scattering,
            interface_facets: [Vec4::ZERO; 4],
            grain_coverage: Vec4::ZERO,
            grain_forward: 0.0,
            forward,
        }
    }
}

/// Why an active environment layer is outside the shading contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EnvironmentLayerError {
    /// The kind has no implemented physical evaluation. Inactive unsupported layers are ignored.
    UnsupportedKind {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The layer's `kind` value.
        kind: u32,
    },
    /// Coverage is NaN, infinite, negative, or greater than one.
    InvalidCoverage {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The offending value.
        value: f32,
    },
    /// A snow albedo channel is NaN, infinite, negative, or greater than one.
    InvalidColor {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// RGB channel index.
        channel: usize,
        /// The offending value.
        value: f32,
    },
    /// Snow interface roughness is NaN, infinite, negative, or greater than one.
    InvalidRoughness {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The offending value.
        value: f32,
    },
    /// Snow interface IOR is NaN, infinite, or outside the supported dielectric range [1, 2].
    InvalidIor {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The offending value.
        value: f32,
    },
    /// Snow thickness is NaN, infinite, negative, or zero while coverage is positive.
    InvalidThickness {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The offending value.
        value: f32,
    },
    /// A snow interface or volume normal component is NaN or infinite.
    InvalidNormal {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// XYZ component index.
        channel: usize,
        /// The offending value.
        value: f32,
    },
    /// Snow transport scattering is NaN, infinite, or not positive.
    InvalidScattering {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The offending value.
        value: f32,
    },
    /// Snow forward redistribution or its sum with grain variation is invalid.
    InvalidForward {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The offending value.
        value: f32,
    },
    /// Crystal-face area is outside [0, 1], its roughness is outside [0, 1], or either is not finite.
    InvalidFacet {
        /// Zero for `env0`, one for `env1`.
        layer: usize,
        /// The offending area or roughness.
        value: f32,
    },
}

impl std::fmt::Display for EnvironmentLayerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            EnvironmentLayerError::UnsupportedKind { layer, kind } => {
                write!(
                    f,
                    "env{layer} kind {kind} has positive coverage but no physical evaluation"
                )
            }
            EnvironmentLayerError::InvalidCoverage { layer, value } => write!(
                f,
                "env{layer} coverage {value} is outside [0, 1] or not finite"
            ),
            EnvironmentLayerError::InvalidColor {
                layer,
                channel,
                value,
            } => {
                write!(
                    f,
                    "env{layer} snow albedo channel {channel} is {value}, outside [0, 1] or not finite"
                )
            }
            EnvironmentLayerError::InvalidRoughness { layer, value } => write!(
                f,
                "env{layer} snow roughness {value} is outside [0, 1] or not finite"
            ),
            EnvironmentLayerError::InvalidIor { layer, value } => write!(
                f,
                "env{layer} snow IOR {value} is outside [1, 2] or not finite"
            ),
            EnvironmentLayerError::InvalidThickness { layer, value } => {
                write!(
                    f,
                    "env{layer} snow thickness {value} m is negative, not finite, or zero with positive coverage"
                )
            }
            EnvironmentLayerError::InvalidNormal {
                layer,
                channel,
                value,
            } => write!(
                f,
                "env{layer} snow normal component {channel} is {value}, not finite"
            ),
            EnvironmentLayerError::InvalidScattering { layer, value } => write!(
                f,
                "env{layer} snow scattering {value} m^-1 is negative, zero, or not finite"
            ),
            EnvironmentLayerError::InvalidForward { layer, value } => write!(
                f,
                "env{layer} snow forward redistribution {value} is outside its valid range or not finite"
            ),
            EnvironmentLayerError::InvalidFacet { layer, value } => write!(
                f,
                "env{layer} snow crystal face {value} is outside its valid range or not finite"
            ),
        }
    }
}

impl std::error::Error for EnvironmentLayerError {}

/// Validates one layer as the layered shader interprets it. `ENV_NONE` and zero-coverage layers
/// are inactive and their unused payload fields are ignored; active snow is checked strictly.
pub fn validate_environment_layer(
    layer: usize,
    env: &EnvLayer,
) -> Result<(), EnvironmentLayerError> {
    if env.kind == env::NONE {
        return Ok(());
    }
    if !env.coverage.is_finite() || !(0.0..=1.0).contains(&env.coverage) {
        return Err(EnvironmentLayerError::InvalidCoverage {
            layer,
            value: env.coverage,
        });
    }
    if env.coverage == 0.0 {
        return Ok(());
    }
    if env.kind != env::SNOW {
        return Err(EnvironmentLayerError::UnsupportedKind {
            layer,
            kind: env.kind,
        });
    }
    for (channel, value) in env.color.to_array().into_iter().enumerate() {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(EnvironmentLayerError::InvalidColor {
                layer,
                channel,
                value,
            });
        }
    }
    if !env.roughness.is_finite() || !(0.0..=1.0).contains(&env.roughness) {
        return Err(EnvironmentLayerError::InvalidRoughness {
            layer,
            value: env.roughness,
        });
    }
    if !env.ior.is_finite() || !(1.0..=2.0).contains(&env.ior) {
        return Err(EnvironmentLayerError::InvalidIor {
            layer,
            value: env.ior,
        });
    }
    if !env.thickness.is_finite() || env.thickness <= 0.0 {
        return Err(EnvironmentLayerError::InvalidThickness {
            layer,
            value: env.thickness,
        });
    }
    for (channel, value) in env
        .normal
        .to_array()
        .into_iter()
        .chain(env.volume_normal.to_array())
        .enumerate()
    {
        if !value.is_finite() {
            return Err(EnvironmentLayerError::InvalidNormal {
                layer,
                channel,
                value,
            });
        }
    }
    if !env.scattering.is_finite() || env.scattering <= 0.0 {
        return Err(EnvironmentLayerError::InvalidScattering {
            layer,
            value: env.scattering,
        });
    }
    if !(0.0..=1.0).contains(&env.forward) {
        return Err(EnvironmentLayerError::InvalidForward { layer, value: env.forward });
    }
    let total_forward = env.forward + env.grain_forward;
    if !(-1.0..=1.0).contains(&total_forward) {
        return Err(EnvironmentLayerError::InvalidForward {
            layer,
            value: total_forward,
        });
    }
    let mut facet_sum = 0.0;
    for slot in env.interface_facets {
        let facet_area = slot.truncate().length();
        if !facet_area.is_finite() || facet_area > 1.0 {
            return Err(EnvironmentLayerError::InvalidFacet {
                layer,
                value: facet_area,
            });
        }
        if !slot.w.is_finite() || !(0.0..=1.0).contains(&slot.w) {
            return Err(EnvironmentLayerError::InvalidFacet {
                layer,
                value: slot.w,
            });
        }
        facet_sum += facet_area;
    }
    if facet_sum > 1.0 + 1e-3 {
        return Err(EnvironmentLayerError::InvalidFacet {
            layer,
            value: facet_sum,
        });
    }
    let mut coverage_sum = 0.0;
    for value in env.grain_coverage.to_array() {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(EnvironmentLayerError::InvalidFacet {
                layer,
                value,
            });
        }
        coverage_sum += value;
    }
    if coverage_sum > 1.0 + 1e-3 {
        return Err(EnvironmentLayerError::InvalidFacet {
            layer,
            value: coverage_sum,
        });
    }
    Ok(())
}

/// Validates both environment layers when `PROFILE_ENV` asks the shader to evaluate them. When
/// the bit is clear the payload fields are ignored by every implementation, so they are valid by
/// definition here.
pub fn validate_environment_layers(s: &SurfaceSample) -> Result<(), EnvironmentLayerError> {
    if s.profile & profile::ENV == 0 {
        return Ok(());
    }
    validate_environment_layer(0, &s.env0)?;
    validate_environment_layer(1, &s.env1)?;
    Ok(())
}

/// `Fuzz`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct Fuzz {
    pub weight: f32,
    pub color: Vec3,
    pub roughness: f32,
}

/// `SampleIds`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct SampleIds {
    pub material: u32,
    pub semantic: u32,
    pub instance: u32,
}

/// Profile bits (`PROFILE_*`): which optional layers are present.
#[allow(missing_docs)]
pub mod profile {
    pub const COAT: u32 = 1;
    pub const FUZZ: u32 = 2;
    pub const THIN_FILM: u32 = 4;
    pub const TRANSMISSION: u32 = 8;
    pub const SUBSURFACE: u32 = 16;
    pub const ENV: u32 = 32;
    pub const ANISOTROPY: u32 = 64;
}

/// What a material gives lighting (`SurfaceSample`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct SurfaceSample {
    pub geom: Geometry,
    pub base: BaseSlab,
    pub thin_film: ThinFilm,
    pub coat: Coat,
    /// Lower environment layer (nearer the base material).
    pub env0: EnvLayer,
    /// Upper environment layer.
    pub env1: EnvLayer,
    pub fuzz: Fuzz,
    pub emission: Vec3,
    pub ids: SampleIds,
    pub profile: u32,
}

impl SurfaceSample {
    /// `surface_default`: OpenPBR v1.1.2's defaults at a geometry, no optional layers.
    pub fn openpbr_default(position: Vec3, normal: Vec3, tangent: Vec3) -> Self {
        let env = EnvLayer {
            kind: env::NONE,
            coverage: 0.0,
            color: Vec3::ONE,
            roughness: 0.0,
            ior: 1.33,
            thickness: 0.0,
            normal: Vec3::ZERO,
            volume_normal: Vec3::ZERO,
            scattering: crate::pbr::layered::SNOW_SCATTERING_COEFFICIENT,
            interface_facets: [Vec4::ZERO; 4],
            grain_coverage: Vec4::ZERO,
            grain_forward: 0.0,
            forward: 0.0,
        };
        SurfaceSample {
            geom: Geometry {
                position,
                normal,
                tangent,
                geometric_normal: normal,
                coat_normal: normal,
                opacity: 1.0,
                thin_walled: false,
            },
            base: BaseSlab {
                weight: 1.0,
                color: Vec3::splat(0.8),
                metalness: 0.0,
                diffuse_roughness: 0.0,
                porosity: 0.0,
                specular_weight: 1.0,
                specular_color: Vec3::ONE,
                specular_roughness: 0.3,
                specular_anisotropy: 0.0,
                specular_ior: 1.5,
                transmission_weight: 0.0,
                transmission_color: Vec3::ONE,
                transmission_depth: 0.0,
                transmission_scatter: Vec3::ZERO,
                transmission_scatter_anisotropy: 0.0,
                transmission_dispersion_scale: 0.0,
                transmission_dispersion_abbe: 20.0,
                subsurface_weight: 0.0,
                subsurface_color: Vec3::splat(0.8),
                subsurface_radius: 0.01,
                subsurface_radius_scale: Vec3::new(1.0, 0.5, 0.25),
                subsurface_scatter_anisotropy: 0.0,
            },
            thin_film: ThinFilm {
                weight: 0.0,
                thickness: 0.5,
                ior: 1.4,
            },
            coat: Coat {
                weight: 0.0,
                color: Vec3::ONE,
                roughness: 0.0,
                anisotropy: 0.0,
                ior: 1.6,
                darkening: 1.0,
            },
            env0: env,
            env1: env,
            fuzz: Fuzz {
                weight: 0.0,
                color: Vec3::ONE,
                roughness: 0.5,
            },
            emission: Vec3::ZERO,
            ids: SampleIds::default(),
            profile: 0,
        }
    }
}

/// What lighting returns (`LitSample`): radiance toward the viewer in nits, before pre-exposure.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[allow(missing_docs)]
pub struct LitSample {
    pub diffuse: Vec3,
    pub specular: Vec3,
    pub emission: Vec3,
    pub transmission: Vec3,
}

impl LitSample {
    /// `lit_total`.
    pub fn total(&self) -> Vec3 {
        self.diffuse + self.specular + self.emission + self.transmission
    }
}
