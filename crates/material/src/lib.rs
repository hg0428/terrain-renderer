//! Shading models and their materials (level 3; decisions 0008, 0009).
//!
//! - [`OpenPbr`]: the OpenPBR Surface model's parameters, its GPU record [`OpenPbrGpu`], and the
//!   Rust mirror of its `evaluate_surface` ([`openpbr::evaluate`]).
//! - [`Materials`]: the feature that owns material handles and uploads each model's table; it
//!   publishes [`MaterialFrame`] on the graph's blackboard.
//! - WGSL modules (added by [`add_modules`]):
//!   - `material::texture`: `sample_2d(tex, smp, uv: Dual2)`, gradients explicit (0008 §3);
//!   - `material::openpbr`: `OpenPbrParams` and `openpbr_evaluate(input: SurfaceInput, params)
//!     -> SurfaceSample`. The drawing feature declares the table (`MaterialFrame::openpbr`) at a
//!     binding of its own group 3 and indexes it with `input.material` (decision 0009 §1).
//!
//! Material code must not use implicit derivatives, quad or subgroup operations; pipelines that
//! evaluate materials check it with `ShaderLibrary::shader_checked`.
//!
//! Not built yet: custom shading models (a user's parameter struct and WESL function), the
//! terrain model, transmission/subsurface/environment parameters in the OpenPBR record.

#![warn(missing_docs)]

mod feature;
pub mod openpbr;

pub use feature::{Material, MaterialFrame, MaterialId, MaterialQueue, Materials, add_modules};
pub use openpbr::{NO_TEXTURE, OpenPbr, OpenPbrGpu, TextureRef};

/// The function every OpenPBR pipeline checks for lane operations (decision 0008 §3).
pub const OPENPBR_PURE: (&str, &str) = ("material::openpbr", "openpbr_evaluate");
