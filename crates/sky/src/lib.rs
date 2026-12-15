//! Atmosphere-driven sky and aerial perspective (level 4).
//!
//! [`Sky`] owns the view-dependent use of a planet's air. It runs in [`render_core::Phase::Sky`],
//! after opaque geometry and before transparents and post:
//!
//! - empty pixels read a sky-view table parameterised around the shell horizon: in-scattered
//!   radiance, including the analytic ground where the ray reaches it. From above the
//!   atmosphere a narrow orbital limb band is marched directly because its grazing chord is the
//!   least stable and most view-sensitive part of that table. A ray that misses the shell is
//!   exactly black;
//! - pixels with opaque depth sample an aerial-perspective volume. The air along the view ray
//!   attenuates the already shaded radiance and adds the in-scatter accumulated out to the
//!   surface;
//! - finite body suns contribute an antialiased uniform disc in this composite only, never in
//!   the tables. Transmitted bodies are attenuated by the same terminator-softened transmittance
//!   used for surfaces; `Lux` bodies are already received at the camera;
//! - motion follows the frame contract: opaque surface motion is preserved exactly, while sky
//!   pixels reproject the view direction at infinity (exact zero without history or for a
//!   bit-identical view);
//! - an environment whose radiance is [`lighting::Radiance::Atmosphere`] receives a band-2 SH
//!   written each frame from the sky-view table, in that environment's axes, with no sun disc.
//!   Register [`lighting::Lighting`] before [`Sky`] so the coefficients are visible to opaque
//!   shading in the same frame. There is no probe; specular reads the same SH.
//!
//! The feature needs [`lighting::Lighting`]. A view without an atmosphere has no scattering or
//! extinction, but finite body discs remain visible against black space; its opaque input is
//! otherwise passed through unchanged (alpha is still written to 1). Only directional lights
//! whose illuminance is [`lighting::Illuminance::Intensity`] carry energy through space into the
//! atmosphere and therefore scatter in it.
//!
//! [`SkySettings`] step counts reach the bake and the direct horizon march without
//! rebuilding a pipeline. At low exposures the physical sun can exceed `Rgba16Float` range and is
//! clipped to that format's finite maximum rather than written as infinity.

#![warn(missing_docs)]

mod feature;

pub use feature::{MAX_AERIAL_SLICES, MAX_RAYMARCH_STEPS, Sky, SkySettings};
pub use lighting::{CloudLayer, FogLayer};
