//! Heightfield tracing experiment for slice 1 step 7.
//!
//! The crate separates four pieces so measurements name exactly what is being validated:
//! cooked terrain sampling (`asset`), exact and hierarchical tracing (`heightfield`), offline
//! reference rendering (`render`), and the GPU tap benchmark (`gpu_bench`).

pub mod asset;
pub mod heightfield;
pub mod render;
pub mod sky;
pub mod gpu_bench;
