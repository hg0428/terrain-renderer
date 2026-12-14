//! Isolated valley-fog experiment: world-space inversion density, CPU reference integration and
//! GPU real-time integration. Not a production crate; its README states the integration contract.

pub mod gpu_render;
pub mod medium;
pub mod reference;
pub mod scene;

pub mod output;
