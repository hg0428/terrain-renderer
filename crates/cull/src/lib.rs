//! One GPU culling path for every drawable (decision 0012, plan F6).
//!
//! A drawing feature keeps its own items: one [`CullItem`] per instance, patch or cluster, a
//! bounding sphere at a fixed-point position in a frame (decision 0004). Each frame it gives a
//! [`Culler`] the cull views it draws into (its camera views and, for shadow casters, the
//! shadow views), the [`FrameEntry`] table that brings each frame to each view's render space,
//! and its [`Batch`]es (one indexed draw each). The culler tests every (item, cull view) pair
//! on the GPU and fills, per cull view, one `DrawIndexedIndirect` per batch and a visible list
//! of payloads; the feature draws each cull view with one `multi_draw_indexed_indirect` (or one
//! indirect draw per batch without `INDIRECT_FIRST_INSTANCE`) and reads its payload as
//! `visible[base + instance_index]`.
//!
//! - Conservative: the GPU set contains the exact set; only items within four f32 ULPs of a
//!   plane are extra (§3).
//! - Realtime mode orders each list by atomics, so the order changes between frames: key
//!   per-instance randomness by payload, never `instance_index`. Deterministic mode packs each
//!   list in slot order (§6).
//!
//! Not built yet: two-phase Hi-Z occlusion (the [`CullView::hiz`] field is reserved for it,
//! §5); a compacting layout for millions of clusters.

#![warn(missing_docs)]

mod culler;
pub mod gpu;

pub use culler::{CullFrame, CullOutput, Culler, PASSES};
pub use gpu::{Batch, CullItem, CullView, FrameEntry, ITEM_CASTS_SHADOWS, VIEW_SHADOW, frustum_planes};

/// The WGSL module `cull::cull`.
pub const WGSL: &str = include_str!("cull.wesl");
