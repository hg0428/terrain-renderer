//! First light: a simulator planet rendered by our own code on wgpu.
//!
//! Lab code (docs/philosophy.md §2): no quality bar, but the API already takes a batch of
//! views and an explicit time, positions stay f64 until they're camera-relative, and depth is
//! reversed-Z with an infinite far plane.

pub mod camera;
pub use terrain::heightmap;
pub mod mesh;
pub mod renderer;

/// Mesh resolution used by the app and the golden test: 32×32 chunks of 16×16 quads per face.
pub const CHUNKS_PER_FACE_EDGE: u32 = 32;
pub const QUADS_PER_CHUNK_EDGE: u32 = 16;
