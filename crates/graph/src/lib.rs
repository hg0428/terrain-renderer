//! The render graph ([decision 0006](../../docs/decisions/0006-render-graph.md)).
//!
//! A frame is declared as passes that name the resources they use and how. The graph then:
//! - checks it (no writes to read-only resources, no reads of contents nobody wrote);
//! - culls passes whose outputs nothing needs;
//! - gives every transient resource memory from a pool, sharing it between resources whose
//!   lifetimes don't overlap;
//! - picks each attachment's load and store actions;
//! - opens each pass and calls its owner to record it, in declaration order;
//! - submits once per frame, or once per pass in profiling mode (per-pass GPU times on Metal).
//!
//! Passes are data, not closures: a pass names its owner ([`PassOwner`]), and one
//! [`PassRunner`] records every pass. The compiled form is cached and reused while the frame's
//! structure repeats, so a steady frame compiles nothing and allocates nothing.
//!
//! Resources are **transient** (this frame), **imported** (the host's), **persistent** (kept
//! across frames under a key) or **history** (a ping-pong pair: last frame's to read, this
//! frame's to write).
//!
//! A pass may use part of a texture through a **view** ([`FrameGraph::view`]: a mip, a layer,
//! a cube face), and may read one part of a texture while writing another (a mip chain). Views
//! are created once and cached by texture and range, so steady frames allocate nothing.
//! Ordering, culling and load actions still treat a texture as one resource: a pass writing
//! any part of it counts as writing it.

#![warn(missing_docs)]

mod blackboard;
mod context;
mod error;
mod graph;
mod resource;

pub use blackboard::{Blackboard, MAX_BLACKBOARD_VALUE};
pub use context::{AccessError, PassBinding, PassContext, PassRunner};
pub use error::{GraphError, PassError};
pub use graph::{FrameGraph, FrameStats, Graph, GraphDesc, History, MAX_COLOR, PERSISTENT_POOL, PassBuilder, PassTime, Persistent, TRANSIENT_POOL};
pub use resource::{Attach, BufferAccess, BufferInfo, BufferRes, Import, PassId, PassOwner, PersistentKey, Scope, TextureAccess, TextureInfo, TextureRes, TextureViewRes};
