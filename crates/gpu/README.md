# gpu

The renderer's own GPU types over wgpu 31 ([architecture §2](../../docs/architecture.md#2-crates)). Every other crate talks to the GPU through this one. It is built and tested on one machine (Apple M3 Max, Metal).

This describes today's code. The four-group layout and which crate owns which group are being reorganised ([foundations §9](../../docs/foundations.md#9-gpu-layer-and-plumbing)); do not read the group assignments below as a commitment.

## How it works now

**The seam.**
- Only `gpu` depends on wgpu. Its public types (`Buffer`, `Texture`, `RenderPipeline`, `Encoder` and so on) are plain structs wrapping wgpu objects. There are no traits and no generics.
- No wgpu type appears in a public signature, except in `interop`, which is behind the `interop` cargo feature. It builds a `Device` from a host's wgpu handles and exposes raw handles.
- `cargo run -p check-layers` fails if another crate reaches wgpu, directly or through a dependency, or if a crate outside `integrations/` turns on `interop`. The one exception is `lab/bindless-spike`, which measures wgpu itself. It is a manual command; no CI runs it.
- Wrappers exist only for what a caller has used. `QueueKind` (graphics, compute, transfer) is recorded on submit, but wgpu has one queue, so all work goes there.

**Binding model.** Four wgpu bind groups:
- **Group 0** is in every pipeline: bindless tables (arrays of resources that shaders index by integer id).
  - Binding 0 is an array of 2D float textures, indexed by `TextureId`. Binding 1 is an array of filtering samplers, indexed by `SamplerId`. Capacities are `TableLimits` (default 16,384 textures, 256 samplers).
  - Binding 2 is a read-only storage buffer with the number of bound slots in each array. It is storage, not uniform, because wgpu does not allow a uniform buffer in a group that has binding arrays.
  - Slot 0 of each table is a placeholder: a 1x1 magenta texture and a linear sampler. A zero id, an out-of-range id or a stale id reads it, because the shader prelude clamps ids to the bound lengths.
  - A freed slot is refilled with the placeholder and reused only after every submission made before the free has finished on the GPU. Completion is tracked by `gpu`'s own submission counter and wgpu's work-done callbacks.
  - Only the prefix up to the highest slot in use is bound (`PARTIALLY_BOUND_BINDING_ARRAY`).
  - Shaders reach the tables only through prelude functions (`tex2d_sample`, `tex2d_load`, `tex2d_size`, ...), never by indexing the arrays. This keeps a no-bindless fallback possible without changing shaders.
- **Groups 1 to 3** are small fixed pass sets (`MAX_PASS_SETS` is 3). A `BindingLayout` is an ordered list of uniform, storage, sampled texture, storage texture or sampler bindings. A `BindingSet` fills one and is checked against the layout before wgpu sees it. Today render-core's views use group 1, lighting group 2, and the drawing feature group 3; `gpu` does not enforce this.
  - Writable storage bindings are visible to fragment and compute stages only (`VERTEX_WRITABLE_STORAGE` is not requested).
  - Comparison samplers exist only in pass sets.
- **Buffers** are not in a table. A `Pool<T>` is one storage buffer of `T`, suballocated by range (`offset-allocator`). Handles are element offsets and shaders index `pool[offset + i]` with default bounds checks. When a pool grows (to twice its size, or more if one request needs it) the GPU copies the old contents. Offsets stay valid, but any binding set that references the pool must be rebuilt when `generation()` changes. Reason for pools: naga's Metal backend cannot bounds-check a runtime-sized array inside a binding array, so a buffer table would need bounds checks off.
- **Per-draw constants** are immediates (push constants), at most 128 bytes (`MAX_IMMEDIATE_SIZE`). They need the optional `Features::IMMEDIATES`; creating a pipeline that asks for them without it is an error.
- **Pipeline layouts** are derived: group 0, then the pass sets the pipeline lists, then the immediate size.
- **Snapshot per encoder.** `Device::encoder` takes the tables as they are at that moment. A texture created afterwards reads as the placeholder in that encoder's passes. The table's bind group is rebuilt only when an encoder is created and a texture or sampler was created or dropped since the last rebuild (`TableStats` reports the count and last cost). Each rebuild also allocates a new lengths buffer, because older encoders still bind the old one.
- **Which textures get a table slot.** A texture goes in the 2D table only if it is sampled, filterable float, 2D, and has neither `RENDER_TARGET` nor `STORAGE` usage. Group 0 is bound in every pass, so any table texture is in every pass's usage scope as a read. wgpu rejects a pass that also writes one of them as an attachment or storage texture ("conflicting usages"). Render targets, history buffers and storage textures are therefore bound through pass sets. A texture the GPU generates and then samples for a long time needs a copy into a sampled-only texture to get a slot.
- **Hazard: table churn.** Rebuild cost follows the number of distinct bound textures (below), and each change costs one rebuild per encoder. Put load-time assets in the table and batch changes. Streamed data (virtual texture pages, terrain tiles) belongs in a few large textures or pools with indirection.
- **Ray query (`Features::RAY_QUERY`).** Optional. `Device::new` requests wgpu's `EXPERIMENTAL_RAY_QUERY` (and its experimental-features opt-in) only when the adapter has it; callers check `Caps::features`. Without it, every call below fails with `Error::Invalid` and devices are created as before. A host device (`interop`) has it if the host enabled it.
  - `Device::create_blas(&BlasDesc)` makes an empty bottom-level structure for one or more `TriangleGeometry`: `f32x3` positions (`vertex_stride`, `first_vertex`, `vertex_count`), `u32` triangle-list indices (`first_index`, `index_count`), and an `opaque` flag. Buffers need `BufferUsage::BLAS_INPUT`. Counts and flags are fixed at creation; `Encoder::build_blas(&Blas, &[TriangleGeometry])` fills it and checks the counts match.
  - `Device::create_tlas(&TlasDesc)` makes a top-level structure with a fixed instance capacity. `Tlas::set_instances(&[Instance])` (BLAS, 3x4 row-major transform, 24-bit custom index, 8-bit mask) refills it on the CPU; `Encoder::build_tlas(&Tlas)` rebuilds it. A rebuild needs no new binding set.
  - Shaders bind it with `BindingKind::AccelerationStructure` and `Binding::AccelerationStructure(&Tlas)` (compute and fragment) and write `enable wgpu_ray_query;`. `create_shader` hoists the directive above the prelude like any other `enable`. Linked WESL shaders keep it too (checked 2026-12-13 for a root module and for one imported module, through `render_core::ShaderLibrary` on the M3).
  - Tested by `tests/raytrace.rs`: a tilted-plane heightfield BLAS, two instances, seven rays, 24 rebuild-and-trace rounds, hit distances against analytic values. It prints a skip line and passes on an adapter without ray query. Only Metal on the M3 Max has run it. `lab/rayquery-spike` measured the failure it guards: with 1M triangles and 1,000 instances, 6 of 13 runs missed every ray until the TLAS was rebuilt; the test's size is far smaller and has not reproduced it. A second all-miss case: the path tracer (`crates/trace`) built its BLAS and TLAS in one encoder, and 10 of 13 runs on the 0.9M-triangle Säntis cut missed every ray; building the BLAS, waiting, then building the TLAS in a later submission stopped it (0 of 6 failed). The cause is inferred (nothing orders a TLAS build after the BLAS it addresses; wgpu's AS barrier is empty on Metal), and it does not explain the spike's case, where the BLAS was already complete.
- **Device requirements.** `Device::new` needs `TEXTURE_BINDING_ARRAY`, `SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING` and `PARTIALLY_BOUND_BINDING_ARRAY`, and fails otherwise. Validation errors are collected (`take_errors`) rather than panicking; device loss is reported as `DeviceLost`, not recovered.
- Staging for uploads is a belt of 1 MiB mapped chunks shared by all encoders (`Encoder::upload`). Memory is tracked per `MemoryPool`, with budgets that fail with `OverBudget`.

## Measured

M3 Max, Metal, `cargo bench -p gpu`.

| What | Cost |
|---|---|
| Table rebuild, distinct bound textures | 0.1 ms at 1k, 0.4 ms at 4k, 2.4 ms at 16k, 20 ms at 65k |
| Encoder and submit, tables unchanged | 4.6 to 5.5 us CPU with the GPU idle. Back to back with timing on, about 12 us |
| Same, after 65,000 textures existed and were freed | about 74 us: wgpu-core sizes a texture tracker to the highest texture index ever allocated on each submit. Keep submissions per frame few |
| Upload 64 MiB in 1 MiB pieces | 36 to 40 GB/s with `Encoder::upload`; 8 to 10 GB/s with `Device::write_buffer` |
| Heap allocations, one pass, one draw, submit, wait | 48 through `gpu`, 46 in raw wgpu, measured 2026-12-10 by a test since removed. The explorer's capture report now gives allocations per quiet frame for the whole renderer |
| Create a shader (parse and validate, prelude included) | 0.09 to 0.18 ms |
| Create a render pipeline | 57 ms the first time; 0.57 ms on a rerun, probably macOS's Metal shader cache (not proven). Players see the cold number |

GPU time per submission on Metal comes from empty command buffers around each submit, which match wall time within 0.06 ms (`lab/timing-spike`). wgpu's per-pass timestamps on the M3 are not trustworthy, so Metal gets per-submission times only; per-pass times come from the render graph's profiling mode. `timer_status` says which is in use.

## Not built, known limits

- Metal on one M3 Max is the only tested backend. Vulkan, DX12 and the browser have never run this code, and without the three bindless features no device can be created there.
- No no-bindless fallback.
- Only 18 texture formats (8-bit, 10-bit, 16- and 32-bit float and uint colour, and `Depth32Float`). No compressed formats.
- No stencil, no depth bias, no MSAA (sample count is always 1).
- No mesh shader features exposed.
- Ray query is built only as far as the reference path tracer needs (next section). Not built: BLAS compaction, refit or update (every build is a full rebuild), vertex formats other than `f32x3`, 16-bit indices, a transform buffer, AABB (procedural) geometry, acceleration-structure binding arrays, ray tracing pipelines, retrieving hit-triangle vertices. Their memory is not in the `MemoryPool` report.
- No pipeline cache or prewarm list. Pipeline creation is synchronous.
- One queue. Readback is blocking only.
- Only 2D filterable float textures the GPU never writes are in the tables. Cube, array, 3D, integer and depth textures work through pass sets.
- Several internal allocations (table placeholder, lengths buffer, timer buffers) are not counted in the memory report.
