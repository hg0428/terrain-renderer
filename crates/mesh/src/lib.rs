//! Static triangle meshes (level 4): the first lit drawing feature (decisions 0008, 0009).
//!
//! - [`MeshData`]: vertices (position, normal, tangent, uv) and triangles; generators for test
//!   shapes ([`MeshData::sphere`], [`MeshData::plane`], [`MeshData::cuboid`]).
//! - [`Meshes`]: the feature. Meshes live in two arenas (vertices pulled from storage, 32-bit
//!   indices). Instances are stored once each, in their space at fixed point (decision 0004);
//!   the vertex shader brings them to each view's render space through the frame table.
//! - Culling (decision 0012, the `cull` crate): every instance's bounding sphere is tested on the
//!   GPU against every camera view and every [`lighting::ShadowView`]; each view is then drawn
//!   with one multi-draw (one indirect draw per mesh where the device lacks
//!   `INDIRECT_FIRST_INSTANCE`), forward-shaded with `material::openpbr` and
//!   `lighting::lights` in `Opaque`, depth-only into the shadow atlas in `Shadows`.
//!   [`Meshes::read_statistics`] reports what was drawn.
//!
//! Not built yet: occlusion culling, level of detail, alpha-tested or transparent materials.
//! Motion vectors are written (decision 0008). Instance and cull-item records stay resident and
//! upload only the runs that changed; a camera or space move does not rewrite them.

#![warn(missing_docs)]

mod data;
mod feature;

pub use data::{MeshData, VertexGpu};
pub use feature::{DrawStatistics, Instance, InstanceId, Mesh, MeshId, MeshInstance, MeshQueue, Meshes};
