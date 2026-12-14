//! `gpu`: level 1 of the renderer ([architecture §4](../../../docs/architecture.md)).
//!
//! Our own GPU types over wgpu. wgpu is an implementation detail: no wgpu type appears in this
//! crate's public API except in the `interop` module (decision 0002; built only with the
//! `interop` feature), and no other crate in the workspace may depend on wgpu (checked by
//! `tools/check-layers`).
//!
//! # Binding model (decision 0003)
//!
//! - **Group 0** of every pipeline is the bindless tables: 2D float textures and filtering
//!   samplers, addressed by [`TextureId`] / [`SamplerId`]. Shaders reach them only through the
//!   [`PRELUDE`] functions (`tex2d_sample`, `tex2d_load`, …), which clamp stale or out-of-range
//!   ids to a magenta placeholder.
//! - **Buffers** are typed [`Pool`]s indexed by offset, or plain [`Buffer`]s, bound in
//!   **pass sets** (groups 1 and 2, [`BindingLayout`] / [`BindingSet`]).
//! - **Per-draw constants** use immediates (at most 128 bytes).
//!
//! # A minimal compute dispatch
//!
//! ```no_run
//! use gpu::*;
//! let device = Device::new(&DeviceDesc::default())?;
//! let out = device.create_buffer(&BufferDesc { label: "out", size: 256, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })?;
//! let layout = device.create_binding_layout(&BindingLayoutDesc { label: "out", entries: &[BindingKind::Storage { read_only: false }] })?;
//! let set = device.create_binding_set(&layout, &[Binding::Buffer(&out)])?;
//! let shader = device.create_shader(&ShaderDesc {
//!     label: "fill",
//!     source: "@group(1) @binding(0) var<storage, read_write> out: array<u32>;
//!              @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { out[g.x] = g.x; }",
//! })?;
//! let pipeline = device.create_compute_pipeline(&ComputePipelineDesc { label: "fill", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 })?;
//! let mut enc = device.encoder("fill");
//! {
//!     let mut pass = enc.compute_pass("fill", false);
//!     pass.set_pipeline(&pipeline);
//!     pass.set_binding_set(1, &set);
//!     pass.dispatch(1, 1, 1);
//! }
//! device.submit(QueueKind::Compute, enc);
//! let bytes = device.read_buffer(&out, 0, 256)?;
//! # Ok::<(), gpu::Error>(())
//! ```

#![warn(missing_docs)]

mod accel;
mod binding;
mod device;
mod encoder;
mod error;
mod format;
mod memory;
mod pipeline;
mod pool;
mod readback;
mod resource;
mod shader;
mod shader_info;
mod staging;
mod surface;
mod sync;
mod tables;
mod timer;

#[cfg(feature = "interop")]
pub mod interop;

pub use accel::{Blas, BlasDesc, Instance, MAX_INSTANCE_CUSTOM_INDEX, Tlas, TlasDesc, TriangleGeometry};
pub use binding::{Binding, BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, MAX_PASS_SETS, StorageAccess};
pub use device::{AdapterInfo, Backend, Caps, Device, DeviceDesc, DeviceType, Features, Limits, PowerPreference, QueueKind, Submission, Timing};
pub use encoder::{ColorAttachment, ComputePass, DepthAttachment, Encoder, IndexFormat, Load, MAX_COLOR_ATTACHMENTS, RenderPass, RenderPassDesc};
pub use error::{Error, Result};
pub use format::{Format, SampleKind};
pub use memory::{MemoryPool, MemoryReport, PoolUsage};
pub use pipeline::{
    Blend, ColorTarget, Compare, ComputePipeline, ComputePipelineDesc, Cull, DepthState, MAX_IMMEDIATE_SIZE, Primitive, RenderPipeline,
    RenderPipelineDesc, StepMode, Topology, VertexAttribute, VertexFormat, VertexLayout,
};
pub use pool::{Pool, PoolDesc, PoolRange};
pub use resource::{ComparisonSampler, 
    AddressMode, Buffer, BufferDesc, BufferUsage, Filter, Sampler, SamplerDesc, Texture, TextureDesc, TextureDimension, TextureUsage, TextureView, TextureViewDesc,
};
pub use shader::{PRELUDE, Shader, ShaderDesc};
pub use shader_info::{FunctionInfo, LaneOp, Reached, ShaderInfo};
pub use surface::{PresentMode, Surface, SurfaceFrame, SurfaceOptions};
pub use tables::{SamplerId, TableLimits, TableStats, TextureId};
pub use timer::{Label, PassTime, SubmissionTime, TimeSource, TimerStatus};

/// Handles are shared across threads (resource creation from loader threads, submission from
/// the render thread); this fails to compile if one stops being `Send + Sync`.
#[allow(dead_code)]
fn _thread_safety() {
    fn check<T: Send + Sync>() {}
    check::<Device>();
    check::<Buffer>();
    check::<Texture>();
    check::<TextureView>();
    check::<Sampler>();
    check::<Shader>();
    check::<BindingLayout>();
    check::<BindingSet>();
    check::<RenderPipeline>();
    check::<ComputePipeline>();
    check::<Blas>();
    check::<Tlas>();
    check::<Pool<u32>>();
    fn send<T: Send>() {}
    send::<Encoder>();
}
