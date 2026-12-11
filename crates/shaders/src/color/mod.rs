//! Colour: display transforms and the sRGB transfer function.

pub mod tonemap;

/// WGSL for [`tonemap`]: `luminance_rec709`, `srgb_encode`, `srgb_decode` and the
/// `tonemap_*` operators. Append it after your own source; every name is prefixed so it does
/// not collide with host code, and it needs no bindings or other library.
pub const TONEMAP: &str = include_str!("../../wesl/color/tonemap.wesl");
