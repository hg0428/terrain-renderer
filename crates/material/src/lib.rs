//! Shading models and their materials (level 3; decisions 0008, 0009).
//!
//! - [`OpenPbr`]: the OpenPBR Surface model's parameters, its GPU record [`OpenPbrGpu`], and the
//!   Rust mirror of its `evaluate_surface` ([`openpbr::evaluate`]).
//! - [`Materials`]: the feature that owns material handles and uploads each model's table; it
//!   publishes [`MaterialFrame`] on the graph's blackboard.
//! - [`noise`], [`rock`] and [`snow`]: deterministic procedural limestone/snow material functions.
//!   Limestone and noise have Rust mirrors; snow has only `snow_optics` and the state/validation
//!   types on the CPU, its relief and layer application are WGSL alone. They consume stable material-frame [`render_core::shaders::surface::Dual3`]
//!   positions and explicit derivatives; they are reusable functions, not yet a production terrain
//!   or mesh dispatch path.
//! - WGSL modules (added by [`add_modules`]):
//!   - `material::texture`: `sample_2d(tex, smp, uv: Dual2)`, gradients explicit (0008 §3);
//!   - `material::openpbr`: `OpenPbrParams` and `openpbr_evaluate(input: SurfaceInput, params)
//!     -> SurfaceSample`. The drawing feature declares the table (`MaterialFrame::openpbr`) at a
//!     binding of its own group 3 and indexes it with `input.material` (decision 0009 §1);
//!   - `material::noise`, `material::rock` and `material::snow`: volumetric limestone detail,
//!     physical snow optics/detail and environment-layer application.
//!
//! Material code must not use implicit derivatives, quad or subgroup operations; pipelines that
//! evaluate materials check it with `ShaderLibrary::shader_checked`.
//!
//! Not built yet: custom shading-model registration, production terrain/mesh procedural-material
//! dispatch, transmission/subsurface/environment parameters in the OpenPBR record.

#![warn(missing_docs)]

mod feature;
pub mod noise;
pub mod openpbr;
pub mod rock;
pub mod rock_model;
pub mod snow;

pub use feature::{Material, MaterialFrame, MaterialId, MaterialQueue, Materials, add_modules};
pub use openpbr::{NO_TEXTURE, OpenPbr, OpenPbrGpu, TextureRef};
pub use rock_model::{
    RockClass, RockDescriptor, RockDescriptorGpu, RockFabric, RockValidationError,
    alpine_limestone_default, compile_rock_descriptor, rock_preset, rock_preset_ids,
    validate_rock_descriptor,
};

/// The function every OpenPBR pipeline checks for lane operations (decision 0008 §3).
pub const OPENPBR_PURE: (&str, &str) = ("material::openpbr", "openpbr_evaluate");
/// The limestone material entry point checked for lane operations.
pub const LIMESTONE_PURE: (&str, &str) = ("material::rock", "evaluate_limestone");
/// The generalized rock descriptor entry point checked for lane operations.
pub const ROCK_PURE: (&str, &str) = ("material::rock", "evaluate_rock_descriptor");
/// The generalized rock surface + cavity entry point checked for lane operations.
pub const ROCK_SURFACE_PURE: (&str, &str) = ("material::rock", "evaluate_rock_surface");
/// The snow material application entry point checked for lane operations.
pub const SNOW_PURE: (&str, &str) = ("material::snow", "snow_apply");
/// Snow relief normal and unresolved slope variance with explicit pixel differentials.
pub const SNOW_POWDER_PURE: (&str, &str) = ("material::snow", "snow_surface_relief");
/// Shared optical layer assembly for externally supplied snow relief.
pub const SNOW_DETAIL_PURE: (&str, &str) = ("material::snow", "snow_apply_detail");
