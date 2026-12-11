//! Post-processing and output features (level 4).
//!
//! - [`Tonemap`]: the output stage. Reads each view's HDR colour and writes its target's
//!   viewport with a display transform from `shaders::color::tonemap`.
//!
//! Planned here: auto-exposure, bloom, TAA, upscaling (FSR), colour grading.

#![warn(missing_docs)]

mod tonemap;

pub use render_core::shaders::color::tonemap::Operator;
pub use tonemap::{Display, Tonemap};
