//! The renderer a game codes against ([decision 0005](../../docs/decisions/0005-core-api.md)).
//!
//! - **Changes arrive as deltas** through an [`UpdateQueue`], from any thread, and apply at the
//!   start of the next [`Renderer::render`] in the order they were sent. Handles are returned
//!   at once, so a host can create and refer to an object in the same batch.
//! - **Spaces** are a tree of reference frames: worlds, bodies, ships. Every position is in a
//!   space and stays the size of distances inside it ([`space`]).
//! - **A frame** is a time, a seed and a list of views ([`FrameDesc`]). The host owns its
//!   targets and presents them.
//! - **Features** ([`RenderFeature`]) are the only way to add rendering. They prepare, declare
//!   passes in the render graph, and record them.
//! - **Every frame reports** what it cost and what went wrong ([`FrameReport`]); nothing in the
//!   frame path panics.
//!
//! ```no_run
//! use render_core::*;
//! use glam::{DQuat, DVec3};
//!
//! # fn run(device: &gpu::Device, target: &gpu::Texture) -> Result<(), RenderError> {
//! let mut renderer = Renderer::new(device, RendererDesc::default())?;
//! let queue = renderer.queue();
//! let world = queue.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(precision::Pose::WORLD) });
//! let view = queue.create_view();
//! // renderer.add_feature(MyFeature::new())?;
//! let camera = Camera {
//!     placement: Placement { space: world, position: DVec3::new(0.0, 0.0, 10.0), rotation: DQuat::IDENTITY },
//!     projection: Projection::Perspective { fov_y: 1.0, near: 0.1 },
//!     ev100: 15.0, // full sun
//! };
//! let report = renderer.render(&FrameDesc {
//!     time: determinism::SimTime(0.0),
//!     seed: determinism::Seed(1),
//!     views: &[ViewDesc { view, camera, target: Target::Texture(target), viewport: None, layers: !0 }],
//! })?;
//! println!("{:.2} ms on the CPU", report.cpu.total);
//! # Ok(()) }
//! ```

#![warn(missing_docs)]

mod feature;
pub mod gpu_view;
pub mod shader_lib;
pub mod table;
mod handle;
mod queue;
mod renderer;
pub mod space;
mod view;

pub use feature::{
    BuildContext, FeatureError, FrameInfo, IndirectOcclusion, MAX_OCCLUSION_VIEWS, Phase,
    PrepareContext, RegisterContext, RenderFeature, ViewTargets,
};
pub use handle::{Allocator, Id, Slots};
pub use queue::{UpdateQueue, Updates};
/// The crates render-core's API is made of, re-exported so a feature uses the same versions.
pub use {determinism, gpu, graph, precision, shaders};

pub use gpu_view::{GpuFrame, GpuView};
pub use shader_lib::{ShaderError, ShaderLibrary};
pub use table::GpuTable;
pub use renderer::{CpuTimes, FeatureId, FrameDesc, FrameReport, Mode, RenderError, Renderer, RendererDesc};
pub use space::{Placement, Space, SpaceDesc, SpaceError, SpaceId, SpaceMotion, Spaces};
pub use view::{Camera, Projection, Target, View, ViewDesc, ViewId, ViewInfo, Viewport, reversed_infinite_perspective};

pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
