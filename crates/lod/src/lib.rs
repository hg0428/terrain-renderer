//! Terrain addresses, a common screen-space error metric, and the CPU reference selector.
//!
//! A source supplies topology, bounds, costs and a snapshot of residency. The selector
//! returns a covering set of ready representations and prioritized requests. It performs
//! no loading or rendering. Tools and tests can use the same policy as an engine host.

#![warn(missing_docs)]

mod cube;
mod select;
mod view;

pub use cube::{CubeFace, Edge, TileKey};
pub use select::{
    Budget, Draw, DrawCost, Node, Quality, Request, Residency, Selection, SelectionError, Selector,
    Source,
};
pub use view::{InvalidView, PerspectiveView, Sphere, max_projected_error};
