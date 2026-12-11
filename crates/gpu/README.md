# gpu

Level 1 of the renderer ([architecture §4](../../docs/architecture.md#4-levels-of-modularity)): our own GPU types over wgpu 31. Built in foundation F1 ([plan §4.1](../../docs/plan.md#41-foundations-first-in-order)).

- No wgpu type appears in the public API, except in the `interop` module behind the `interop` feature ([0002](../../docs/decisions/0002-gpu-seam.md)).
- The binding model is [0003](../../docs/decisions/0003-binding-model.md):
  - **Group 0** is bindless tables of 2D float textures and filtering samplers, addressed by `TextureId` / `SamplerId`.
  - **Groups 1 to 3** are small pass sets (`BindingLayout`, `BindingSet`). Their owners are fixed by decision 0009 §1: render-core's views, lighting, the drawing feature.
  - **Buffers** are plain `Buffer`s or typed `Pool<T>`s.
  - **Per-draw constants** are immediates, at most 128 bytes.

**Status (2026-12-10): built and tested on one machine (Apple M3 Max, Metal). Not promoted: several checklist items are open (below).**

## What it does

| Area | API | Notes |
|---|---|---|
| Device | `Device::new`, `Caps`, `Features`, `Limits`, `lost`, `destroy`, `take_errors` | Requires bindless features; enables optional ones when present. GPU validation errors and API misuse are collected, not panicked on. After a loss, creation, waits, uploads and readback return `DeviceLost` |
| Resources | `create_buffer[_init]`, `create_texture`, `create_sampler`, `write_buffer`, `write_texture` | 2D filterable-float sampled textures and every sampler get a table slot automatically; freed on drop |
| Tables | `TextureId`, `SamplerId`, `TableStats`, `PRELUDE` | Slot 0 is a magenta placeholder; freed slots are reused only after the GPU finished every submission made before the free; out-of-range ids read the placeholder. The prelude also samples pass-set textures with a table sampler (`depth_gather`, `pass_tex2d_sample_{level,grad}`), so no shader names the tables |
| Pools | `Pool<T>`, `PoolRange` | Range suballocation (`offset-allocator`); grows by doubling with a GPU copy; `generation()` tells binding sets to rebuild |
| Pass sets | `create_binding_layout`, `create_binding_set`, `create_comparison_sampler` | Groups 1 to 3 (`MAX_PASS_SETS`; owners in decision 0009 §1). Checked against the layout before wgpu sees them. Equal layouts are deduplicated by wgpu, so sets are interchangeable between them (`tests/layouts.rs`). Comparison samplers are pass-set only |
| Shaders | `create_shader`, `create_shader_standalone`, `ShaderInfo` | Prelude prepended (or, standalone, already linked in by `shaders::compose`); `enable` lines hoisted; errors reported at the caller's line numbers. `ShaderInfo` analyses a module with naga: the call graph and which functions use derivatives, implicit-LOD sampling, quad or subgroup operations, with the shortest call chain to each |
| Pipelines | `create_render_pipeline`, `create_compute_pipeline` | Layout derived: group 0, then pass sets, then immediates. Vertex formats include `Sint32x2..4` for exact integer offsets (F2) |
| Recording | `Encoder`, `RenderPass`, `ComputePass`, `Encoder::upload` | Encoders snapshot the tables when created. Uploads go through `gpu`'s staging belt: 1 MiB mapped chunks shared by all encoders, reused once the GPU is done with them |
| Submission | `submit(QueueKind, Encoder)`, `wait`, `wait_idle`, `maintain` | Our own submission counter; completion via work-done callbacks |
| Memory | `MemoryPool`, `memory_report`, `set_budget`, `trim_staging` | Per-pool bytes, peak, count; creations and staging growth over budget fail with `OverBudget`. Staging grows to the largest upload burst; `trim_staging` gives it back |
| Timing | `submission_time`, `latest_submission_time`, `pass_times`, `timer_status`, `DeviceDesc::timing` | GPU time per submission. On Metal it comes from empty command buffers committed around each submit, which agree with wall time within 0.06 ms ([`lab/timing-spike`](../../lab/timing-spike)). Per-pass timestamps are used only where they are trustworthy: wgpu's on the M3 are not (render passes end before they begin), so Metal gets per-submission times only. `timer_status` says which |
| Surfaces | `create_surface`, `Surface::acquire`, `present`, `resize` | sRGB 8-bit format preferred; optional readable frames for smoke tests |
| Readback | `read_buffer`, `read_texture_rgba8` | Blocking; for tests and tools |
| Interop | `interop::{WgpuHandles, Device::from_wgpu, *.wgpu()}` | Feature-gated; wraps a host's wgpu device |

## Commands

```bash
cargo test -p gpu --all-features      # 10 unit, 15 GPU, 2 interop, 1 allocation test, 1 doc test; needs a bindless GPU
cargo test -p gpu --features interop --test allocations -- --nocapture   # allocations per frame vs raw wgpu
GPU_ALLOC_TRACE=1 cargo test -p gpu --features interop --test allocations -- --nocapture   # ...and where each happens
cargo run -p gpu --example tiles      # window: tiles drawn through the tables; one bad id shows magenta
cargo run -p gpu --example tiles -- --frames 60 --shot tiles.png   # smoke test with a saved frame
cargo bench -p gpu                    # the costs below
cargo run -p check-layers             # layering and wgpu rules for the whole workspace
```

## Measured costs (M3 Max, Metal, `cargo bench -p gpu`)

| What | Cost |
|---|---|
| Table rebuild, distinct bound textures | 0.1 ms at 1k, 0.4 ms at 4k, 2.4 ms at 16k, 20 ms at 65k |
| Encoder + submit, tables unchanged | 4.6–5.5 µs CPU with the GPU idle, timing on or off (Metal markers add ~0.7 µs). Back to back, timing on costs ~12 µs: the two marker command buffers count against Metal's in-flight limit |
| Encoder + submit after 65,000 textures existed (all freed) | ~74 µs, inside wgpu-core: each `Queue::submit` sizes a texture tracker to the highest texture index ever allocated (`ResourceMetadata` resize and drop, found with `sample`). Per-submit CPU cost grows with the peak texture count, not with what the submission uses. Keep submissions per frame few; a candidate upstream issue |
| Upload 64 MiB in 1 MiB pieces, to completion | 36–40 GB/s with `Encoder::upload` (`gpu`'s staging belt; wgpu's measured 37), 8–10 GB/s with `Device::write_buffer` |
| Heap allocations, steady-state frame (one pass, one draw, submit, wait) | 48 through `gpu` vs 46 for the same frame in raw wgpu. `gpu`'s own code makes none; the +2 happen inside wgpu (boxing the completion callback, and recording the group-0 bind). With one small upload: 58 through `Encoder::upload` vs 63 with wgpu's `write_buffer` |
| Create a 1×1 table texture | 22 µs (two error scopes and a table insert) |
| Create a shader (parse + validate, prelude included) | 0.09–0.18 ms |
| Create a render pipeline (Metal compile) | 57 ms the first time; 0.57 ms when the same bench reruns, which is most likely macOS's on-disk Metal shader cache (not proven). Players hit the cold number, so pipelines must still be created at load time |

Rebuild cost follows *distinct* bound resources. The spike bound 256 views repeated, and its figure was about 3× too low.

The port of first-light onto `gpu` costs nothing measurable. In the same session, against the pre-port build: 1.34 vs 1.32 ms median wall time per frame at 1080p, and 0.131 vs 0.128 ms CPU per render call.

## Promotion checklist ([philosophy §2](../../docs/philosophy.md#2-two-speeds-the-lab-and-the-core))

| Item | State |
|---|---|
| Unit tests; image tests where it draws | **Met for what exists.** 28 tests cover: table slots, retirement and reuse, out-of-range ids, the encoder snapshot rule, pool growth, binding validation, shader line numbers, budgets, cross-thread error scopes, a render with immediates, submission timing against the wall clock, device loss, refused misuse (foreign pool ranges, bad mips, buffer offsets past the end), view ownership of memory and table slots, staging reuse and budgets, allocations per frame, and interop. `gpu` draws nothing itself; first-light's goldens are the image tests that run through it. |
| Cost measured on every public backend | **Not met.** Metal on one M3 Max only. Vulkan, DX12 and the browser have never run this code. |
| Quality against the reference renderer | Not applicable: `gpu` produces no images of its own. |
| No per-frame heap allocations; respects the memory budget | **Met for `gpu`'s own code, measured** (`tests/allocations.rs`, with a trace mode that names each allocation's source). Using `gpu` adds 2 allocations per submission inside wgpu (above); wgpu itself makes ~46 for a minimal frame, which we don't control. A *table change* still allocates: the rebuild collects `Vec`s and creates a new 16-byte lengths buffer (it must be new: older encoders still bind the old one). Staging chunks are counted in `STAGING`. Not yet counted: the table placeholder, the lengths buffer and timer query buffers (`MemoryPool::INTERNAL` is unused). |
| Only host services; dependency policy | **Met.** No OS services beyond the window handle the host passes in. Dependencies: wgpu, bitflags, raw-window-handle, pollster, log, bytemuck, offset-allocator (all MIT or MIT/Apache). |
| API docs and an example | **Met.** `#![warn(missing_docs)]` is on with 0 warnings, every public type implements `Debug`, docs build with `-D warnings` with and without features, and the crate docs, a doc-tested example and the `tiles` example exist. |
| Decision record | **Met:** [0002](../../docs/decisions/0002-gpu-seam.md), [0003](../../docs/decisions/0003-binding-model.md). |

## Known gaps

- **Only Metal is tested.** `Device::new` fails without the three bindless features, so WebGPU in browsers, GL and older mobile GPUs cannot create a device at all. The no-bindless fallback (0003 §4) is designed, not built.
- **Per-pass GPU times on Metal** come from the render graph's profiling mode (each pass in its own submission; `crates/graph`). The pass-timestamp path here (resolve, map, collect) is built but has not run on a machine whose timestamps we trust.
- **Errors as values ([philosophy §8](../../docs/philosophy.md#8-engineering-rules)):** wgpu's validation errors reach `gpu`'s uncaptured-error handler and come back from `take_errors`; `gpu` panics on nothing of its own. wgpu also has direct panics, audited in wgpu 31's API layer. `gpu` checks the inputs of each one it can reach before calling it (buffer-slice bounds in `set_vertex_buffer` and `set_index_buffer`). `Device::poll` panics on any device error other than a timeout, so a driver reset during `wait` is caught and becomes `DeviceLost`; that works only with `panic = "unwind"`. Freeing a table slot twice (impossible through the public API) asserts in debug builds and is logged and ignored in release.
- **Device loss** is reported (`Device::lost`; every fallible call returns `DeviceLost`), not recovered from. Recovery means recreating every resource from its source, which only the owner of that source can do: F3's core owns it.
- **Only 2D filterable float textures the GPU never writes are in the tables.** Render targets and storage textures are bound through pass sets: the table is bound to every pass, and wgpu forbids reading a texture through a bound group while writing it in the same pass (0003 §5). Cube, array, 3D, integer and depth textures work through pass sets; table bindings for them come when a user needs them (0003 §1).
- **Readback is blocking only.** Asynchronous readback arrives with its first real user (F3's observe channel, sensors).
- **No pipeline manifest or prewarm list yet.** That is F12; here pipelines are simply created when asked.
- **Queues:** wgpu exposes one queue. `QueueKind` records intent only.
- **The "done" criterion "used by `apps/explorer`" is open:** the explorer doesn't exist. first-light is the only user today.
