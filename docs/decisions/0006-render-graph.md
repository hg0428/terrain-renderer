# 0006 — Render graph: passes as data, owners execute them, the graph owns attachments and lifetimes

- **Status:** accepted (2026-12-10). Foundation F4 ([plan §4.1](../plan.md#41-foundations-first-in-order)).
- **Crate:** `graph` (level 2, [architecture §4](../architecture.md#4-levels-of-modularity)). It depends on `gpu` only, so someone building their own renderer can use it without `render-core`.
- **Context:** [system.md §3.2](../design/system.md#32-the-frame-lifecycle) (frame steps 5–13 are graph passes contributed by features); [core-model §7](../design/core-model.md#7-the-gpu-scene-and-the-frame-graph).

## Context

wgpu already places barriers and tracks resource state. So the graph's job on wgpu is not
synchronization, as it is in Vulkan or D3D12 frame graphs. It is everything else that otherwise
spreads through every feature:

- **Ordering and culling:** passes run in a valid order; passes nobody needs don't run.
- **Transient memory:** intermediate targets are created once and reused across frames, and
  within a frame between passes whose lifetimes don't overlap. wgpu has no memory aliasing, so
  reuse of whole textures is the aliasing available to us.
- **Load and store actions.** On the M3's tile-based GPU, loading an attachment that isn't needed,
  or storing one that is never read, costs memory bandwidth on every pass. Only something that
  sees the whole frame knows which is which.
- **Resources that outlive a frame:** TAA history, exposure adaptation, last frame's depth pyramid
  for two-pass occlusion (F6). These are priority-1 and F6 needs. A transient-only graph would
  have to be retrofitted.
- **Profiling:** per-pass GPU times on Metal need each pass in its own submission (`lab/timing-spike`).
- **No per-frame allocations, and caching:** most frames have the same shape (system.md §3.2).

## Decision

### 1. Passes are data; their owner executes them

- A pass is a record: a name (`&'static str`), an **owner** (`PassOwner(u32, u32)`, opaque to the
  graph: in `render-core`, a feature index and the feature's own pass number), its kind, and its
  declared resource accesses.
- After compiling, the graph calls back through one trait:
  `PassRunner::run(&self, owner, &mut PassContext) -> Result<(), PassError>`.
- Not boxed closures. Closures would allocate every frame and borrow the feature's state for the
  frame, which fights Rust's borrow rules exactly where features need `&self` access to their
  data. Per-pass data a feature computed in `prepare` lives in the feature.
- **`&self` and `Sync`:** runners execute through shared references. The graph gives each
  *recording group* its own encoder. So recording groups in parallel through host `Jobs` later
  needs no change to any feature. Today there is one group, unless profiling.

### 2. Three resource kinds, textures and buffers alike

| Kind | Created by | Lives | Example |
|---|---|---|---|
| **Transient** | the graph, from a descriptor | within one frame; its memory is pooled and reused | G-buffer, HDR colour, bloom chain |
| **Imported** | the caller (`gpu::Texture`, `gpu::Buffer`, a surface frame) | the caller's | the window surface, a host-owned output, the GPU scene's buffers |
| **Persistent** | the graph, under a key and descriptor | across frames until its key isn't used or its descriptor changes | exposure, depth pyramid, history |

- **History** is a persistent resource read as last frame's version (`prev`) and written as this
  frame's (`next`): a ping-pong pair under one key. `prev` reports whether it is valid. It is
  invalid on the first frame, after a resize, and after a reset requested by the owner
  (a camera cut).
- Keys are `(PersistentKey, u32 sub-key)`. The sub-key is usually a view index, so per-view
  history needs no string formatting.

### 3. Accesses are declared; anything else is an error

- **Each pass declares every access:** read (sampled or storage), write (storage), attachment
  (colour, depth), copy source and copy destination.
- **`PassContext` resolves only declared resources.** Asking for an undeclared one is an error
  value, not a silent success. So the graph's view of the frame is always complete, and
  reordering or splitting can be added later without auditing features.
- **Texture usages are the union of declared accesses.** A transient never needs its usages
  guessed.
- **Validation, as values:**
  - a transient read before any write in the frame;
  - an attachment whose size doesn't match the other attachments of its pass;
  - a write to an imported resource marked read-only.

### 4. The graph opens render passes and picks load and store actions

Render passes declare their attachments. The graph begins the `gpu::RenderPass` and hands it to
the runner, choosing:
- **Load:**
  - `Clear(value)` when the pass asked for a clear;
  - otherwise `Load` when earlier contents matter (written earlier this frame, imported, or
    persistent);
  - otherwise `Clear(0)`. Clearing costs nothing on a tile-based GPU; wgpu has no "don't care".
- **Store:** `Store` if a later pass reads the attachment, or it is imported or persistent.
  Otherwise `Discard`. A depth buffer used only for depth testing within a pass is never written
  to memory.

### 5. Order and culling

- **Order:** passes run in declaration order. Features build in registration order, which is
  deterministic. The graph rejects any read that declaration order makes invalid.
- **No reordering:** with one queue and wgpu's automatic barriers, reordering gains little.
  Strict declaration (§3) keeps the door open.
- **Culling:** a pass runs only if it writes something an output needs. Outputs are imported
  resources, persistent resources, and passes marked `side_effects` (readbacks, uploads).
  Culling is transitive, backwards from the outputs.

### 6. Submission and profiling

- **Normal mode:** one encoder and one submission for the frame. Per-submission CPU cost grows
  with wgpu-core's peak resource count (gpu README, measured costs), so submissions are kept few.
- **Profiling mode:** every pass in its own submission, so `gpu`'s per-submission times
  (Metal command-buffer markers) are per-pass times.
  - Overhead: one submit (~5–75 µs CPU) per pass.
  - Pass boundaries may serialize differently, so the per-pass times describe the profiled frame.
    They don't sum exactly to a normal frame.
  - The report labels them as such.
- Times arrive a few frames later. The graph reports them with the frame number they belong to.

### 7. Allocation-free when the shape repeats

- The graph keeps its vectors between frames and clears them.
- **Compiled form cached:** it records a hash of the frame's structure (passes, owners, resource
  descriptors, accesses). When the hash matches the last frame, physical assignments and
  load/store choices are reused and compilation is skipped.
- **Transient pool:**
  - keyed by exact descriptor;
  - textures unused for 3 frames are released;
  - pool memory is counted in its own `MemoryPool("transient")`, so a budget bounds it.

### 8. A blackboard for passing resources between features

- Features hand each other this frame's resources (scene depth, HDR colour, motion vectors)
  through typed slots: `blackboard.insert::<SceneDepth>(texture)`, then
  `blackboard.get::<SceneDepth>()`.
- Keyed by type, so the compiler checks the names. No strings.
- Cleared each frame.

### Settled while building it (2026-12-10)

- **Clear values aren't structure.** The cached plan stores load *kinds*. Clear values are read from the current frame when recording, so a changing sky colour doesn't invalidate the cache. A test checks three frames with one structure and three colours.
- **Persistent resources have strict usages and report validity.**
  - `TextureInfo::usage` / `BufferInfo::usage` must list every access; needing more is an error. Recreating silently would drop the contents.
  - `persistent_texture` and `persistent_buffer` return `Persistent { res, valid }`. `valid` is false on first use, after a description change, and after release for going unused. New resources are zero, as wgpu initializes them.
  - History pairs report `prev_valid` in the same way. It is also false when `next` wasn't written the previous frame.
- **Nothing is submitted when a pass fails, in profiling mode too.** Per-pass encoders are held until every pass has recorded.
- **Passes read the blackboard** through `PassContext::board`, so a feature's `execute` finds handles declared in `build` (0005 §5).
- **Blackboard values may be larger than handles** (2026-12-11, for 0009's `ShadowViews`: 64 shadow maps with their rectangles and matrices). Values are copied into an arena that keeps its capacity, so a steady frame still allocates nothing. Limits: 64 KiB and 16-byte alignment, checked at compile time. Bulk data still goes in buffers.
- **Render targets are never in the bindless table** (0003 §5). The table is bound to every pass, and wgpu forbids reading a texture through a bound group while writing it in the same pass. The graph's first test found this.
- **Measured:**
  - A steady three-pass frame allocates exactly what recording the same passes directly with `gpu` does: 63 = 63, all inside wgpu.
  - That covers the graph's own overhead only. Real passes that create binding sets per frame add their own allocations; `render-core` caches binding sets by physical resource, which cached frames keep stable.
  - Profiling mode gives per-pass GPU times on Metal (0.07–0.25 ms for the test's tiny passes).

## Consequences

- **Features never create intermediate targets.** They declare them, and the graph decides
  memory, load/store and lifetime.
- **Per-pass GPU times work on Metal in profiling mode.** In normal mode the frame has one
  submission time.
- **Parallel recording** later means splitting the frame into recording groups and running
  them on host jobs. No feature changes.
- **Not in this decision:**
  - async compute (wgpu exposes one queue);
  - split barriers and explicit memory aliasing (wgpu has neither);
  - multi-frame resource dependencies beyond history.

## Alternatives rejected

- **Boxed setup/execute closures** (Frostbite-style): allocation every frame, and borrow
  conflicts with feature state under Rust's rules.
- **Bevy's render graph** (persistent nodes and edges, with `ViewNode`s): its resources live in
  the ECS world. Its edges are declared separately from resource use, so they can disagree with
  what passes actually touch. Transient textures come from a separate texture cache. (Believed,
  from Bevy's design as of 0.14–0.16; not re-checked this session.) We take the lesson that
  nodes are persistent objects, not the structure.
- **Features own their passes' load/store:** every feature would need global knowledge of who
  reads its outputs.
- **Reordering for overlap:** no async queue on wgpu to overlap with.
