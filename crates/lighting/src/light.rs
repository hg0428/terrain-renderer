//! Lights in physical units, placed in spaces.

use glam::{DQuat, DVec3};
use render_core::{Id, SpaceId};

/// Marker for light handles.
#[derive(Debug)]
pub enum Light {}

/// A light's handle.
pub type LightId = Id<Light>;

/// Where a directional light comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Source {
    /// A fixed direction toward the light, in a space's axes (turns with the space).
    Direction {
        /// The space whose axes `toward` is in.
        space: SpaceId,
        /// Toward the light (need not be unit length).
        toward: DVec3,
    },
    /// A body at a space's origin, such as a star: the direction (and with
    /// [`Illuminance::Intensity`] the illuminance) follow from where each view's camera is.
    Body {
        /// The body's space.
        space: SpaceId,
        /// Its radius in metres, for its angular size (soft shadows, the disc in the sky).
        radius: f64,
    },
}

/// How bright a directional light is where it is received.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Illuminance {
    /// Illuminance on a surface facing the light, lux (full sun at Earth ≈ 1.2 × 10⁵ lx).
    Lux(f64),
    /// The body's luminous intensity in candela (the Sun ≈ 2.8 × 10²⁷ cd): illuminance falls
    /// with the square of the distance from it. Needs [`Source::Body`].
    Intensity(f64),
}

/// A directional light: the sun, a star, the moon, a studio key light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Where it comes from.
    pub source: Source,
    /// How bright.
    pub illuminance: Illuminance,
    /// Linear Rec.709 colour, scaled so its luminance is 1 (the illuminance carries the
    /// brightness). Above the atmosphere, the Sun is near white.
    pub color: [f32; 3],
    /// How it casts shadows, or `None` for no shadows.
    pub shadows: Option<LightShadows>,
}

/// How a light casts shadows. Every shadowed light is shadowed by virtual shadow maps,
/// configured for all lights on the `Lighting` feature (`VirtualShadowConfig`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightShadows {
    /// The space the shadow page grid is fixed to: one at rest with the receivers (a planet's
    /// space for terrain), so a world point keeps its shadow texel as the camera moves. `None`:
    /// a directional light's cameras' own space, a local light's own space.
    pub anchor: Option<SpaceId>,
}

impl DirectionalLight {
    /// The Sun as seen from a body around it, with shadows.
    pub fn sun(star: SpaceId) -> Self {
        DirectionalLight {
            source: Source::Body { space: star, radius: 6.957e8 },
            illuminance: Illuminance::Intensity(SUN_INTENSITY_CD),
            color: [1.0, 1.0, 1.0],
            shadows: Some(LightShadows::default()),
        }
    }
}

/// The Sun's luminous intensity: its illuminance at 1 AU (about 127,500 lx above the
/// atmosphere) times 1 AU². A convenient default, not a measured constant of this renderer.
pub const SUN_INTENSITY_CD: f64 = 127_500.0 * AU * AU;

/// The astronomical unit, metres.
pub const AU: f64 = 1.495_978_707e11;

/// How bright a sphere or spot light is.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Intensity {
    /// Luminous intensity, candela: the same in every direction a sphere emits, and on the spot's axis.
    Candela(f64),
    /// Luminous power, lumens. A sphere gives it over the full sphere (I = Φ / 4π); a spot over
    /// its smooth cone (see [`SpotLight::solid_angle`]). Converted to candela once, on the CPU.
    Lumens(f64),
}

/// How bright a rectangle light is.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Luminance {
    /// Luminance of the emitting face, cd/m².
    CdPerM2(f64),
    /// Luminous power of the face, lumens (L = Φ / (π A) for a one-sided Lambertian emitter).
    Lumens(f64),
}

/// A sphere light: an emitting ball of uniform luminance (a point light is radius 0). It lights
/// every point outside it, is invisible to cameras and rays, and moves with its space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereLight {
    /// The space `position` is in.
    pub space: SpaceId,
    /// The centre, in the space's coordinates (f64, so a light far from the origin stays exact).
    pub position: DVec3,
    /// Radius in metres; 0 is a point.
    pub radius: f64,
    /// How bright.
    pub intensity: Intensity,
    /// Linear Rec.709 colour, scaled so its luminance is 1.
    pub color: [f32; 3],
    /// Distance past which the light contributes nothing (a culling bound with a smooth window,
    /// not a look), or `None` for where its peak illuminance falls to [`RANGE_ILLUMINANCE`].
    pub range: Option<f64>,
    /// Shadows, from perspective faces of virtual shadow maps cast from the light's centre
    /// (`LightShadows::anchor` `None`: the light's own space, so shadows keep their texels while
    /// the light and its receivers move together). A spot with a cone of 45° or less gets one
    /// face, a wider one the cube faces its cone reaches, a sphere six. A light that doesn't fit
    /// the page-table budget is reported and unshadowed.
    pub shadows: Option<LightShadows>,
}

/// A spot light: a sphere light whose intensity falls off outside a cone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotLight {
    /// The sphere the cone leaves from (its `intensity` is on the axis).
    pub light: SphereLight,
    /// The cone's axis in `light.space`'s axes (need not be unit length).
    pub direction: DVec3,
    /// Half-angle inside which the intensity is full, radians.
    pub inner: f64,
    /// Half-angle outside which the intensity is zero, radians (`inner <= outer < π`).
    pub outer: f64,
}

/// A one-sided rectangular emitter of uniform luminance: it emits toward its +Z normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectLight {
    /// The space `position` and `rotation` are in.
    pub space: SpaceId,
    /// The centre, in the space's coordinates.
    pub position: DVec3,
    /// Orientation in the space's axes: local +X along the width, +Y along the height, +Z the
    /// normal the face emits toward.
    pub rotation: DQuat,
    /// Extent along local X, metres.
    pub width: f64,
    /// Extent along local Y, metres.
    pub height: f64,
    /// How bright.
    pub luminance: Luminance,
    /// Linear Rec.709 colour, scaled so its luminance is 1.
    pub color: [f32; 3],
    /// As [`SphereLight::range`].
    pub range: Option<f64>,
    /// As [`SphereLight::shadows`].
    pub shadows: Option<LightShadows>,
}

/// Any light a [`crate::LightQueue`] takes.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum LightDesc {
    /// The sun, a star, a studio key light.
    Directional(DirectionalLight),
    /// A sphere or point.
    Sphere(SphereLight),
    /// A sphere with a cone.
    Spot(SpotLight),
    /// A one-sided rectangle.
    Rect(RectLight),
}

impl From<DirectionalLight> for LightDesc {
    fn from(light: DirectionalLight) -> Self {
        LightDesc::Directional(light)
    }
}

impl From<SphereLight> for LightDesc {
    fn from(light: SphereLight) -> Self {
        LightDesc::Sphere(light)
    }
}

impl From<SpotLight> for LightDesc {
    fn from(light: SpotLight) -> Self {
        LightDesc::Spot(light)
    }
}

impl From<RectLight> for LightDesc {
    fn from(light: RectLight) -> Self {
        LightDesc::Rect(light)
    }
}

/// The illuminance, lux, at which a light's default range ends: starlight.
pub const RANGE_ILLUMINANCE: f64 = 1e-3;

/// The distance at which a light of peak luminous intensity `peak_cd` (candela, in its brightest
/// direction, at luminance-1 colour) gives [`RANGE_ILLUMINANCE`] on a surface facing it. The one
/// formula for every kind: E = I / d².
pub fn default_range(peak_cd: f64) -> f64 {
    (peak_cd / RANGE_ILLUMINANCE).sqrt()
}

impl SpotLight {
    /// Solid angle, steradians, of the full-intensity cone that holds the same power as the smooth
    /// cone. The falloff is smoothstep in cos θ between the outer and inner cosines (`spot_cone`
    /// in `local.wesl`, the one definition raster and path tracer share), so
    /// ∫ falloff dΩ = 2π (1 − (cos_inner + cos_outer) / 2) exactly. The only CPU copy of the
    /// falloff, because lumens are converted here, once.
    pub fn solid_angle(&self) -> f64 {
        std::f64::consts::TAU * (1.0 - (self.inner.cos() + self.outer.cos()) * 0.5)
    }
}

impl SphereLight {
    /// Luminous intensity on the axis, candela (lumens converted over the full sphere).
    pub fn candela(&self) -> f64 {
        match self.intensity {
            Intensity::Candela(cd) => cd,
            Intensity::Lumens(lm) => lm / (4.0 * std::f64::consts::PI),
        }
    }
}

impl SpotLight {
    /// Luminous intensity on the axis, candela (lumens converted over the smooth cone).
    pub fn candela(&self) -> f64 {
        match self.light.intensity {
            Intensity::Candela(cd) => cd,
            Intensity::Lumens(lm) => lm / self.solid_angle(),
        }
    }
}

impl RectLight {
    /// The emitting face's area, m².
    pub fn area(&self) -> f64 {
        self.width * self.height
    }

    /// Luminance of the face, cd/m² (lumens converted as L = Φ / (π A)).
    pub fn cd_per_m2(&self) -> f64 {
        match self.luminance {
            Luminance::CdPerM2(l) => l,
            Luminance::Lumens(lm) => lm / (std::f64::consts::PI * self.area()),
        }
    }

    /// Peak intensity, candela: along the normal a face of luminance L and area A gives L · A.
    pub fn peak_candela(&self) -> f64 {
        self.cd_per_m2() * self.area()
    }
}

impl LightDesc {
    /// The light's range, metres: the given one, or where its peak illuminance falls to
    /// [`RANGE_ILLUMINANCE`]. `None` for a directional light.
    pub fn range(&self) -> Option<f64> {
        match self {
            LightDesc::Directional(_) => None,
            LightDesc::Sphere(l) => Some(l.range.unwrap_or_else(|| default_range(l.candela()))),
            LightDesc::Spot(l) => Some(l.light.range.unwrap_or_else(|| default_range(l.candela()))),
            LightDesc::Rect(l) => Some(l.range.unwrap_or_else(|| default_range(l.peak_candela()))),
        }
    }

    /// How the light asked to cast shadows, or `None` for none.
    pub fn shadows(&self) -> Option<LightShadows> {
        match self {
            LightDesc::Directional(l) => l.shadows,
            LightDesc::Sphere(l) => l.shadows,
            LightDesc::Spot(l) => l.light.shadows,
            LightDesc::Rect(l) => l.shadows,
        }
    }

    /// Rejects values the shader cannot use: non-finite or non-positive brightness and sizes, a
    /// zero cone axis, cone angles out of order. The message names the field.
    pub fn validate(&self) -> Result<(), String> {
        let positive = |name: &str, x: f64| if x.is_finite() && x > 0.0 { Ok(()) } else { Err(format!("{name} must be finite and positive (is {x})")) };
        let sphere = |l: &SphereLight| -> Result<(), String> {
            if !(l.radius.is_finite() && l.radius >= 0.0) {
                return Err(format!("radius must be finite and not negative (is {})", l.radius));
            }
            if !l.position.is_finite() {
                return Err("position is not finite".into());
            }
            if let Some(r) = l.range {
                positive("range", r)?;
            }
            Ok(())
        };
        match self {
            LightDesc::Directional(_) => Ok(()),
            LightDesc::Sphere(l) => {
                sphere(l)?;
                positive("intensity", l.candela())
            }
            LightDesc::Spot(l) => {
                sphere(&l.light)?;
                if !(l.direction.is_finite() && l.direction.length_squared() > 0.0) {
                    return Err("direction is zero or not finite".into());
                }
                if !(l.inner >= 0.0 && l.inner <= l.outer && l.outer < std::f64::consts::PI) {
                    return Err(format!("cone half-angles need 0 <= inner <= outer < π (are {}, {})", l.inner, l.outer));
                }
                if l.inner == l.outer {
                    return Err("inner and outer half-angles must differ (the smooth cone needs a width)".into());
                }
                positive("intensity", l.candela())
            }
            LightDesc::Rect(l) => {
                positive("width", l.width)?;
                positive("height", l.height)?;
                if !l.position.is_finite() || !l.rotation.is_finite() || l.rotation.length_squared() == 0.0 {
                    return Err("position or rotation is not finite".into());
                }
                if let Some(r) = l.range {
                    positive("range", r)?;
                }
                positive("luminance", l.cd_per_m2())
            }
        }
    }
}
