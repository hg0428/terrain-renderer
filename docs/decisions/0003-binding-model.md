# 0003 — Binding model: bindless texture and sampler tables, buffer pools, fixed pass sets

- **Status:** accepted (2026-12-10).
- **Builds on:** [0002](0002-gpu-seam.md), which says `gpu` exposes binding at our level, not wgpu's bind-group-layout model, without fixing the form. This record fixes it.
- **Evidence:** [`lab/bindless-spike`](../../lab/bindless-spike/README.md), measured on the M3 Max with wgpu 31.0.1.

## Context

GPU-driven rendering (F6), virtual geometry (F9) and materials (F11) all need shaders to reach resources by index rather than by a binding chosen on the CPU per draw. 0002 calls for "texture, buffer and sampler tables". The spike found:

- Texture and sampler binding arrays work on Metal: per-thread non-uniform indices, partially bound, default shader checks.
- **Storage-buffer binding arrays do not work with bounds checks on.** naga's Metal backend can't bounds-check a runtime-sized array inside a binding-array element, and wgpu enables those checks by default. They work only through `create_shader_module_trusted`, with bounds checks off.
- Rebuilding a table (wgpu bind groups are immutable) costs about 57 ns per **bound** texture on the CPU. Declared capacity is nearly free.

## Decision

### 1. Group 0 is the global table set, present in every pipeline

| Binding | Contents | Indexed by |
|---|---|---|
| 0 | `binding_array<texture_2d<f32>>`, capacity `TableLimits::textures_2d` | `TextureId` (u32) |
| 1 | `binding_array<sampler>` (filtering), capacity `TableLimits::samplers` | `SamplerId` (u32) |

- **Slot 0 of each table is a fixed placeholder:** a 1×1 magenta texture and a linear sampler. A zero-initialized handle in a buffer therefore shows magenta instead of reading an unbound slot.
- **Freed slots** are refilled with the placeholder and reused only after every submission that could have used them has finished on the GPU. "Finished" is tracked by `gpu`'s own submission counter and wgpu's work-done callbacks, not by a frame count: F3 and F4 own what a frame is.
- **Binding prefix:** only the prefix up to the highest slot in use is bound (`PARTIALLY_BOUND_BINDING_ARRAY`).
- **Rebuild:** at most once per submission, and only if a table changed. Its cost is reported, so table churn shows up in frame reports.
- **Additions:** other texture kinds (cube, 2D array, 3D, integer, depth, storage textures) become further bindings in group 0 when their first user arrives (0002 rule 4). Their indices are separate handle types.
- **Access from shaders** goes only through prelude functions (`tex2d_sample`, `tex2d_load`, `tex2d_size`, …), never by indexing the arrays directly. This is the seam for the no-bindless fallback (§4).

### 2. Buffers are pools, not a table

- A `Pool<T>` is one large storage buffer of `T` elements, suballocated by range. Handles are element offsets, and shaders read `pool[offset + i]` with default bounds checks.
- Pools are owned by the subsystem that uses them (scene instances, clusters, material parameters, vertex data) and bound in that subsystem's pass set (§3). There is no global buffer table.
- This is what GPU-driven culling and virtual geometry want anyway: they index large arrays, not many small buffers.
- Pool growth reallocates and copies on the GPU. Users hold offsets, which stay valid across growth.

### 3. Groups 1 and 2 are small fixed pass sets

- A `BindingLayout` is a short ordered list of fixed bindings (uniform, storage, sampled texture, storage texture, sampler). A `BindingSet` fills one.
- **Group 1:** per-pass data (view array, pass constants, the pools a pass reads).
- **Group 2:** per-feature or per-material-model data.
- Group 3 is reserved. WebGPU's minimum is 4 groups; the M3 allows 8.
- **Per-draw constants** use immediates (push constants), at most 128 bytes; Vulkan's guaranteed minimum is 128 and the M3 allows 256.
- View data lives in one array indexed by view id (core-model rule 4). Per-view dynamic uniform offsets are not used.
- Pipeline layouts are derived: group 0 always, then the pass sets the pipeline declares, then its immediate size. No caller writes a wgpu layout.

### 4. Hardware without bindless: seam now, implementation later

- **Required today:** `gpu::Device` requires `TEXTURE_BINDING_ARRAY`, `SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING` and `PARTIALLY_BOUND_BINDING_ARRAY`. Without them, creation fails with an error naming this decision.
- **The planned fallback** keeps the same prelude functions over texture arrays grouped by format and size class, or atlases (`etagere`), as [materials §11](../design/materials.md#11-storage-binding-and-custom-materials) already describes.
- **Not built:** the low-tier machine isn't chosen, and every machine we have supports bindless. A forced-fallback mode on the M3 is how it will be tested when it's built.

## Consequences

- **Table contents change slowly.** Load-time assets go in the tables. Streamed, fast-changing data (virtual texture pages, terrain tiles, cluster pages) lives in a few large physical textures or pools with indirection, and never churns a table.
- **Large tables are a measured cost:** 16k bound textures cost about 1 ms per rebuild on the mid tier.
- **Raw byte access is not needed:** typed pools don't need bitcasting from `array<u32>`.
- **Revisit when** naga's Metal backend bounds-checks binding arrays. A buffer table might then become useful for small, heterogeneous buffers.

## Alternatives rejected

- **Storage-buffer binding array with bounds checks off:** unsafe for every shader in the engine, in exchange for convenience that pools already provide.
- **A global raw `array<u32>` heap with bitcasts:** loses type layout checking in shaders and is awkward to read. Typed per-subsystem pools give the same indexing.
- **One bind group per texture (wgpu's default model):** CPU-driven binding per draw, which GPU-driven rendering exists to avoid.
