//! Cooked planetary elevation and asynchronous height residency.
//!
//! The cooker samples cube-sphere patches and writes a catalog plus pages of four siblings.
//! The runtime opens the catalog and six coarse roots up front, then reads detail pages
//! through the host's services. Selection can run against CPU residency for tools. A renderer
//! that uploads geometry must check its GPU residency before it switches the displayed cut.

#![warn(missing_docs)]

mod asset;
mod borders;
mod placement;
pub mod cook;
mod feature;
pub mod refine;
mod gpu;
#[cfg(feature = "heightmap")]
pub mod heightmap;
#[cfg(feature = "heightmap")]
pub mod regional;
mod stitch;
pub mod strata;
mod sky_occlusion;
mod stream;
mod surface;
mod trace;
mod trace_world;

pub use surface::{SnowState, TerrainSurface};

pub use asset::{ElevationAsset, Layout, Patch, TileInfo};
pub use placement::PlacementStats;
pub use feature::{PlanetTerrain, TerrainReport, TerrainSettings};
pub use sky_occlusion::SkyOcclusionMap;
pub use stitch::{BalancedCut, EdgeMask, StitchedTile, patch_indices};
pub use stream::{PageFailure, StreamBudget, StreamReport, StreamingElevation};
