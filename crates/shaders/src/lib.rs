//! The renderer's shader library (level 0; architecture §4).
//!
//! Shader text lives under `wesl/` as plain WGSL (no bindings, no imports, no `@if`): each file
//! is a module of [`compose::Library::standard`], importable as `import shaders::pbr::brdf::d_ggx;`,
//! and still concatenates into any module. Each
//! library ships its source as a `pub const` string and a Rust mirror that computes the same
//! function with the same operation order, so CPU code (bakes, tests, golden images) and the
//! GPU agree. Level-0 crates cannot depend on `gpu`, so the GPU tests live in
//! `tools/conformance`.
//!
//! - [`surface`]: the shading contract: `SurfaceInput`, `SurfaceSample` (the OpenPBR layer stack),
//!   `LitSample`, and values with screen derivatives (`Dual2`, `Dual3`).
//! - [`compose`]: linking WESL modules into one WGSL module (wesl), deterministically.
//! - [`color`]: display transforms (tonemapping), luminance and the sRGB transfer function.
//! - [`pbr`]: pure BRDF terms (GGX, Smith, Schlick, Burley) and the combined direct-light model.
//!
//! Licences of ported code: `THIRD_PARTY.md` and `third_party/` at the workspace root.

pub mod atmosphere;
pub mod color;
pub mod compose;
pub mod surface;

/// WGSL for [`surface`]: the shading contract types, module `shaders::surface`.
pub const SURFACE: &str = include_str!("../wesl/surface.wesl");

/// WGSL for [`atmosphere`]: pure atmosphere math (medium densities, phase functions, ray/sphere
/// geometry, Bruneton transmittance and Hillaire sky-view parameterizations, multiple scattering),
/// module `shaders::atmosphere`. Needs no bindings or other library.
pub const ATMOSPHERE: &str = include_str!("../wesl/atmosphere.wesl");
pub mod pbr;
