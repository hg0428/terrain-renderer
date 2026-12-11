//! Lights in physical units, placed in spaces.

use glam::DVec3;
use render_core::{Id, SpaceId};

use crate::cascade::CascadeConfig;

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
    /// Shadow cascades, or `None` for no shadows.
    pub shadows: Option<CascadeConfig>,
}

impl DirectionalLight {
    /// The Sun as seen from a body around it, with shadows.
    pub fn sun(star: SpaceId) -> Self {
        DirectionalLight {
            source: Source::Body { space: star, radius: 6.957e8 },
            illuminance: Illuminance::Intensity(SUN_INTENSITY_CD),
            color: [1.0, 1.0, 1.0],
            shadows: Some(CascadeConfig::default()),
        }
    }
}

/// The Sun's luminous intensity: its illuminance at 1 AU (about 127,500 lx above the
/// atmosphere) times 1 AU². A convenient default, not a measured constant of this renderer.
pub const SUN_INTENSITY_CD: f64 = 127_500.0 * AU * AU;

/// The astronomical unit, metres.
pub const AU: f64 = 1.495_978_707e11;
