# graph

A render graph over the `gpu` crate. A frame is declared as passes that list the resources they use. The graph checks them, drops passes nobody needs, assigns memory, picks load and store actions, and calls each pass's owner to record it. It depends on `gpu` only, so it can be used without `render-core`.

## How it works now

- **Passes are data.** A pass has a name, an owner (`PassOwner(u32, u32)`, opaque to the graph), a kind (render, compute, transfer) and its declared accesses. After compiling, the graph calls one `PassRunner::run(owner, ctx)`. There are no boxed closures. A runner is `Sync` and runs through `&self`. In `render-core` the owner is a feature index and the feature's own pass number.
- **Three resource kinds, plus history.** Transient: created by the graph, pooled, lives one frame. Imported: owned by the caller (surface, host texture, a buffer). Persistent: created under a key and kept across frames. History is a persistent pair, read as last frame's (`prev`) and written as this frame's (`next`). Keys are `(PersistentKey, Scope)`, with `Scope::View(slot)` or `Scope::Shared(n)`. `invalidate_view` and `release_view` reset or free all of one view's state.
- **Validity.** `persistent_*` and `history_texture` report `valid`. It is false on first use, after a descriptor change, after release for non-use, and, for history, when `next` was not written last frame. New resources are zero.
- **Declared accesses.** Each pass lists every read, write, attachment and copy. `PassContext` resolves only declared resources and returns an error otherwise. Usages are the union of the declared accesses. Persistent resources must list every usage up front; needing more is an error, because recreating would lose the contents. Validation fails on a read before any write of a transient, an attachment size mismatch within a pass, a write to a read-only import, and one part of a texture used two ways with a write.
- **Texture views.** A pass can use one mip, layer or cube face through `FrameGraph::view`, and may read one mip while writing another. Views are cached by texture and range.
- **Load and store are derived.** `Attach::Clear(v)` clears. `Attach::Keep` loads if the contents were defined earlier (written this frame, imported as defined, or persistent) and otherwise clears to zero. An attachment is stored only if a later pass touches it or it outlives the frame. Otherwise it is discarded. On a tile-based GPU (Apple's) a needless load or store costs memory bandwidth on every pass, and a depth buffer used only inside one pass then never reaches memory. Only the graph sees the whole frame, so features do not choose.
- **Culling.** Going backwards from imported resources, persistent resources and passes marked `side_effects`, a pass runs only if it writes something needed. Everything a live pass touches becomes needed.
- **Cached compiled form.** The graph hashes the frame's structure (passes, owners, accesses, descriptors, import sizes). If it matches last frame's, validation, culling, memory assignment and load/store choice are reused. Clear values are not in the hash and are read each frame. The graph keeps its vectors between frames.
- **Transient pool.** Keyed by descriptor and usage, label ignored. A pooled texture is reused within a frame once its last user has passed, and across frames. Unused for 3 frames releases it (persistent: 120). Memory is counted in pools `"transient"` and `"persistent"`.
- **Blackboard.** Typed slots (`insert::<T>`, `get::<T>`), `Copy` values up to 64 KiB with alignment up to 16, stored in an arena that keeps its capacity. Cleared every frame. A runner reads it through `PassContext::board`. Bulk data still belongs in buffers.
- **Binding sets.** `PassContext::binding_set` builds a set from the pass's declared resources and caches it by physical resource. Render targets must not be in the bindless table, since it is bound to every pass and wgpu forbids reading a texture it is writing.
- **Submission and profiling.** Normally one encoder and one submission per frame. With `set_profiling(true)`, each pass is its own submission, so Metal's per-submission GPU time becomes per-pass time, read with `pass_times` a few frames later. Cost is one submit per pass. Per-pass times do not sum to a normal frame's time. If any pass fails, nothing is submitted, in profiling mode too.

## Measured

Apple M3 Max, Metal, 2026-12-10, by a test since removed: a steady three-pass frame made 63 heap allocations through the graph and 63 recording the same passes directly with `gpu`, all inside wgpu. Profiling mode gave 0.07 to 0.25 ms per pass for that test's tiny passes.

## Not built / known limits

- Passes run in declaration order. There is no dependency sort. A read the order makes invalid is rejected, not fixed.
- No pass merging: every render pass is its own wgpu render pass.
- For ordering, culling and load/store a texture is one resource. Writing any mip counts as writing the texture. There are no per-mip lifetimes.
- Transient reuse needs an exact descriptor and usage match. Similar sizes do not share memory, and wgpu has no aliasing.
- One encoder and serial recording. No parallel recording groups. No async compute (wgpu has one queue).
- Resource dependencies across frames exist only as history pairs.

Plan ([foundations §9](../../docs/foundations.md#9-gpu-layer-and-plumbing)) intends to change ordering, to declared reads and writes, and to add pass merging. This README describes today's code, not a commitment.
