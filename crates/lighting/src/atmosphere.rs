//! Atmospheres: a planet's air, placed at the planet's centre (decision 0011). Lighting owns
//! them because lit passes need them: a sun given above the atmosphere
//! ([`crate::Illuminance::Intensity`]) reaches each shaded point through the transmittance of
//! the view's atmosphere, and sky and aerial-perspective features read the same tables from
//! group 2.

use render_core::shaders::atmosphere::Atmosphere;
use render_core::{Id, SpaceId};

/// Marker for atmosphere handles.
#[derive(Debug)]
pub enum AtmosphereMarker {}

/// An atmosphere's handle.
pub type AtmosphereId = Id<AtmosphereMarker>;

/// Most atmospheres that can exist at once (layers of the lookup tables).
pub const MAX_ATMOSPHERES: usize = 4;

/// Transmittance table size: (r, μ) as Bruneton maps them, per atmosphere.
pub const TRANSMITTANCE_LUT_SIZE: (u32, u32) = (256, 64);

/// Multiple-scattering table size: (r, μ_sun), per atmosphere.
pub const MULTISCATTERING_LUT_SIZE: (u32, u32) = (32, 32);

/// An atmosphere: its medium, around the origin of a space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereDesc {
    /// The planet's space: its origin is the planet's centre. The atmosphere moves with it.
    pub space: SpaceId,
    /// The medium, in SI units (`Atmosphere::earth()`, `mars()`, or measured values).
    pub medium: Atmosphere,
}
