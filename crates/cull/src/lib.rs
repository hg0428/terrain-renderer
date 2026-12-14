//! One GPU culling path for every drawable.
//!
//! A drawing feature keeps its own items: one [`CullItem`] per instance, patch or cluster, a
//! bounding sphere at a fixed-point position in a frame (decision 0004). Each frame it gives a
//! [`Culler`] the cull views it draws into (its camera views and, for shadow casters, the
//! shadow views), the [`FrameEntry`] table that brings each frame to each view's render space,
//! and its [`Batch`]es (one indexed draw each). The culler tests every (item, cull view) pair
//! on the GPU and fills, per output row, one `DrawIndexedIndirect` per batch and a visible list
//! of payloads; the feature draws each row with one `multi_draw_indexed_indirect` (or one
//! indirect draw per batch without `INDIRECT_FIRST_INSTANCE`) and reads its payload as
//! `visible[base + instance_index]`.
//!
//! - Conservative: the GPU set contains the exact frustum set; only items within four f32 ULPs
//!   of a plane are extra.
//! - Realtime mode orders each list by atomics, so the order changes between frames: key
//!   per-instance randomness by payload, never `instance_index`. Deterministic mode packs each
//!   list in slot order.
//!
//! ## Two-phase Hi-Z occlusion
//!
//! [`HiZ`] builds one persistent reversed-Z MIN pyramid per camera view. At the start of the
//! frame the orchestrator obtains each pyramid with [`HiZ::pyramid`], using the view's
//! persistent identity slot (not merely its index in this frame's dense view list) and its
//! render/depth size. `CullView::hiz` is a separate dense index into this frame's occlusion
//! pyramid slice. The two-phase frame order for each drawing feature is then:
//!
//! 1. Build each camera's [`CullView`] with [`CullView::with_occlusion`], supplying last
//!    frame's raw render → clip matrix, and call [`Culler::build_phase1`]. Phase 1 tests items
//!    whose persistent visibility bit is set against last frame's pyramid, using
//!    `FrameEntry::previous` plus that matrix so camera/reference-frame motion reprojects
//!    correctly. Shadow views receive a full frustum cull and never occlude.
//! 2. Draw the phase-1 rows (`0..CullOutput::view_count`).
//! 3. Declare a [`HiZ::declare_build`] from the depth those draws produced. This is the partial
//!    current-frame pyramid.
//! 4. Call [`Culler::build_phase2`]. It retests every bit-0 item against the fresh pyramid and
//!    writes newly visible items to rows `view_count + hiz`.
//! 5. Draw those rows, then declare [`HiZ::declare_build`] a second time from the complete
//!    depth. That complete pyramid is next frame's phase-1 input.
//!
//! When more than one feature writes opaque depth this ordering is frame-global if the best
//! occlusion is wanted: every feature's phase 1 before the partial build, then every phase 2,
//! then the complete build. A feature-local pyramid only misses occluders (conservative, but
//! less effective); the complete build must nevertheless be from the final opaque depth.
//!
//! Every doubt is treated as visible: invalid pyramids or deterministic mode fall back to the
//! exact single-phase path, invalid/resized bit storage treats every item as previously
//! visible, projections crossing the near plane or leaving the pyramid are untestable, and the
//! depth comparison has a conservative f32 margin. Visibility bits need no clear pass or
//! ping-pong: every item's bit is definitively written in phase 1 or phase 2, with neighbouring
//! bits in a word handled by atomics.
//!
//! Not built yet: a compacting layout for millions of clusters.

#![warn(missing_docs)]

pub mod bin;
mod culler;
pub mod gpu;
mod hiz;

pub use bin::{BIN_PASSES, BinFrame, BinOutput, Binner};
pub use culler::{
    CullFrame, CullOcclusion, CullOutput, CullPyramid, Culler, DRAW_ARGS_SIZE, PASSES,
    VISIBILITY_BITS_KEY,
};
pub use gpu::{
    Batch, CullItem, CullView, FRAME_PREVIOUS_EQUALS_CURRENT, FrameEntry, ITEM_CASTS_SHADOWS,
    VIEW_SHADOW, frustum_planes,
};
pub use hiz::{HIZ_KEY, HiZ, HiZBuild, HiZDepth, HiZPyramid, mip_chain_len};

/// The WGSL module `cull::cull`.
pub const WGSL: &str = include_str!("cull.wesl");

/// The WGSL module `cull::bin`.
pub const BIN_WGSL: &str = include_str!("bin.wesl");

/// The WGSL module `cull::hiz`.
pub const HIZ_WGSL: &str = include_str!("hiz.wesl");
