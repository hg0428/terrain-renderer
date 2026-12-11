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
| 2 | `var<storage, read>` bound lengths of bindings 0 and 1 | — |

- **Slot 0 of each table is a fixed placeholder:** a 1×1 magenta texture and a linear sampler. A zero-initialized handle in a buffer therefore shows magenta instead of reading an unbound slot.
- **Freed slots** are refilled with the placeholder and reused only after every submission that could have used them has finished on the GPU. "Finished" is tracked by `gpu`'s own submission counter and wgpu's work-done callbacks, not by a frame count: F3 and F4 own what a frame is.
- **Binding prefix:** only the prefix up to the highest slot in use is bound (`PARTIALLY_BOUND_BINDING_ARRAY`).
- **Bounds safety:** binding 2 holds the bound lengths, and the prelude clamps every index to them, so a stale or out-of-range id reads the placeholder. It is a read-only storage buffer because wgpu forbids uniform buffers in a group with binding arrays (Vulkan update-after-bind); found when F1's tests first ran.
- **Snapshot per encoder:** an encoder takes the tables as they are when it is created. A texture created after that is invisible to its passes (its id reads the placeholder) until the next encoder. Tested.
- **Rebuild:** at most once per encoder creation, and only if a table changed. Its cost is reported (`TableStats`), so table churn shows up in frame reports.
- **Additions:** other texture kinds (cube, 2D array, 3D, integer, depth, storage textures) become further bindings in group 0 when their first user arrives (0002 rule 4). Their indices are separate handle types.
- **Access from shaders** goes only through prelude functions (`tex2d_sample`, `tex2d_load`, `tex2d_size`, …), never by indexing the arrays directly. This is the seam for the no-bindless fallback (§4).

### 2. Buffers are pools, not a table

- A `Pool<T>` is one large storage buffer of `T` elements, suballocated by range. Handles are element offsets, and shaders read `pool[offset + i]` with default bounds checks.
- Pools are owned by the subsystem that uses them (scene instances, clusters, material parameters, vertex data) and bound in that subsystem's pass set (§3). There is no global buffer table.
- This is what GPU-driven culling and virtual geometry want anyway: they index large arrays, not many small buffers.
- Pool growth reallocates and copies on the GPU. Users hold offsets, which stay valid across growth; binding sets that reference the pool are rebuilt when its `generation()` changes.

### 3. Groups 1 to 3 are small fixed pass sets

- A `BindingLayout` is a short ordered list of fixed bindings (uniform, storage, sampled texture, storage texture, sampler). A `BindingSet` fills one, and is checked against the layout before wgpu sees it.
- Writable storage bindings are visible to fragment and compute shaders only (vertex visibility needs `VERTEX_WRITABLE_STORAGE`, which `gpu` does not request).
- **Group 1:** per-pass data (view array, pass constants, the pools a pass reads).
- **Group 2:** per-feature or per-material-model data.
  - *Amended by 0009 §1 (2026-12-11):* in lit passes group 2 is `lighting`'s; a feature's own data is in group 3.
- Group 3 is reserved. WebGPU's minimum is 4 groups; the M3 allows 8.
  - *Amended by 0009 §1 (2026-12-11):* group 3 is released to the drawing feature. The reservation named no consumer, and the non-bindless fallback (§4) replaces group 0's contents rather than adding a group. Any later need for a group uses groups 4 and up on hardware that reports them, and must stay optional.
- **Per-draw constants** use immediates (push constants), at most 128 bytes; Vulkan's guaranteed minimum is 128 and the M3 allows 256.
- View data lives in one array indexed by view id (core-model rule 4). Per-view dynamic uniform offsets are not used.
- Pipeline layouts are derived: group 0 always, then the pass sets the pipeline declares, then its immediate size. No caller writes a wgpu layout.

### 4. Hardware without bindless: seam now, implementation later

- **Required today:** `gpu::Device` requires `TEXTURE_BINDING_ARRAY`, `SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING` and `PARTIALLY_BOUND_BINDING_ARRAY`. Without them, creation fails with an error naming this decision.
- **The planned fallback** keeps the same prelude functions over texture arrays grouped by format and size class, or atlases (`etagere`), as [materials §11](../design/materials.md#11-storage-binding-and-custom-materials) already describes.
- **Not built:** the low-tier machine isn't chosen, and every machine we have supports bindless. A forced-fallback mode on the M3 is how it will be tested when it's built.
- **Seam checked against the built API (2026-12-10, closing F1):**
  - No shader in the workspace names `gpu_textures_2d`, `gpu_samplers` or `gpu_table_lengths`; all access goes through the prelude functions.
  - Each function (`tex2d_sample[_level|_grad]`, `tex2d_load`, `tex2d_size`) can keep its signature over arrays grouped by format and size class: the `u32` id then encodes (array, layer).
  - Two constraints for the implementation:
    1. Without binding arrays, choosing the array (and the sampler) is a `switch` on the id, which may be non-uniform. Implicit-derivative sampling isn't allowed there, so the fallback `tex2d_sample` takes `dpdx`/`dpdy` of `uv` *before* the switch and calls `textureSampleGrad` inside it. Results match except where the id varies within a 2×2 quad.
    2. Atlases ignore the sampler's address mode (repeat and mirror can't wrap a sub-rectangle) and need mip padding. So they suit clamp-only content (UI, decals). Material textures go into texture arrays, and samplers become a small fixed set of individual bindings.
  - Nothing built in F1 or F2 depends on bindless beyond these functions, so the fallback needs no API change.

### 5. Textures the GPU writes stay out of the table (added 2026-12-10, building F4)

- **The conflict:** group 0 is bound in every pass, so every texture in the table is in every pass's usage scope as a read. wgpu rejects a pass that also writes one of them as an attachment or storage texture ("conflicting usages"). The render graph's first test found this: a sampled render target in the table made every pass writing it invalid.
- **The rule:** a texture is in the 2D table only if it is `SAMPLED`, filterable float, 2D, and has neither `RENDER_TARGET` nor `STORAGE`. Render targets, history buffers and storage textures are bound through pass sets (groups 1 and 2), which the render graph resolves per pass.
- **Consequence:** frame-internal textures never touch the table, which matches "table contents change slowly". A texture the GPU generates once and then samples many times (a baked impostor atlas, a generated terrain texture) gets a table slot by being copied into a sampled-only texture. If that copy ever costs too much, an explicit "publish after writing" API can be added without changing this rule's default.

## Consequences

- **Table contents change slowly.** Load-time assets go in the tables. Streamed, fast-changing data (virtual texture pages, terrain tiles, cluster pages) lives in a few large physical textures or pools with indirection, and never churns a table.
- **Large tables are a measured cost.** On the M3 Max (`cargo bench -p gpu`, distinct textures, one change, median):

  | Bound textures | Rebuild |
  |---|---|
  | 1k | 0.1 ms |
  | 4k | 0.4 ms |
  | 16k | 2.4 ms |
  | 65k | 20 ms |

  The spike's figures (about 1 ms at 16k) were low because it bound 256 distinct views repeated; wgpu's cost follows distinct resources. Every table change pays this once per encoder, so table changes must be batched (load-time sets, not per-asset trickles). If a game needs tens of thousands of live textures with steady churn, the answer is a split into a static and a dynamic table (an extra group), measured first; not built.
- **Raw byte access is not needed:** typed pools don't need bitcasting from `array<u32>`.
- **Revisit when** naga's Metal backend bounds-checks binding arrays. A buffer table might then become useful for small, heterogeneous buffers.

## Alternatives rejected

- **Storage-buffer binding array with bounds checks off:** unsafe for every shader in the engine, in exchange for convenience that pools already provide.
- **A global raw `array<u32>` heap with bitcasts:** loses type layout checking in shaders and is awkward to read. Typed per-subsystem pools give the same indexing.
- **One bind group per texture (wgpu's default model):** CPU-driven binding per draw, which GPU-driven rendering exists to avoid.
