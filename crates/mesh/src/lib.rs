//! Static triangle meshes (level 4): the first lit drawing feature (decisions 0008, 0009).
//!
//! - [`MeshData`]: vertices (position, normal, tangent, uv) and triangles; generators for test
//!   shapes ([`MeshData::sphere`], [`MeshData::plane`], [`MeshData::cuboid`]).
//! - [`Meshes`]: the feature. Meshes live in two arenas (vertices pulled from storage, 32-bit
//!   indices); instances are placed in spaces and resolved to render space per view in f64 each
//!   frame. It draws every instance into every view in the `Opaque` phase, forward-shaded with
//!   `material::openpbr` and `lighting::lights`, and every shadow-casting instance into every
//!   [`lighting::ShadowView`] in the `Shadows` phase.
//!
//! Not built yet: culling (everything is drawn into every view and shadow map), batching
//! (one draw per instance), level of detail, motion vectors, alpha-tested or transparent
//! materials. Those come with the GPU-driven geometry path (plan F6–F10); this feature is the
//! reference the lit path is tested with.

#![warn(missing_docs)]

mod data;
mod feature;

pub use data::{MeshData, VertexGpu};
pub use feature::{Instance, InstanceId, Mesh, MeshId, MeshInstance, MeshQueue, Meshes};
