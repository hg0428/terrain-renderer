# gpu

Level 1 of the renderer ([architecture §4](../../docs/architecture.md#4-levels-of-modularity)): our own GPU types over wgpu 31. Built in foundation F1 ([plan §4.1](../../docs/plan.md#41-foundations-first-in-order)).

- No wgpu type appears in the public API, except in the `interop` module behind the `interop` feature ([0002](../../docs/decisions/0002-gpu-seam.md)).
- The binding model is [0003](../../docs/decisions/0003-binding-model.md):
  - **Group 0** is bindless tables of 2D float textures and filtering samplers, addressed by `TextureId` / `SamplerId`.
  - **Groups 1 and 2** are small pass sets (`BindingLayout`, `BindingSet`).
  - **Buffers** are plain `Buffer`s or typed `Pool<T>`s.
  - **Per-draw constants** are immediates, at most 128 bytes.

**Status (2026-12-10): built and tested on one machine (Apple M3 Max, Metal). Not promoted: several checklist items are open (below).**

## What it does

| Area | API | Notes |
|---|---|---|
| Device | `Device::new`, `Caps`, `Features`, `Limits` | Requires bindless features; enables optional ones when present; uncaptured-error and device-lost handlers installed |
| Resources | `create_buffer[_init]`, `create_texture`, `create_sampler`, `write_buffer`, `write_texture` | 2D filterable-float sampled textures and every sampler get a table slot automatically; freed on drop |
| Tables | `TextureId`, `SamplerId`, `TableStats`, `PRELUDE` | Slot 0 is a magenta placeholder; freed slots are reused only after the GPU finished every submission made before the free; out-of-range ids read the placeholder |
| Pools | `Pool<T>`, `PoolRange` | Range suballocation (`offset-allocator`); grows by doubling with a GPU copy; `generation()` tells binding sets to rebuild |
| Pass sets | `create_binding_layout`, `create_binding_set` | Checked against the layout before wgpu sees them |
| Shaders | `create_shader` | Prelude prepended; `enable` lines hoisted; errors reported at the caller's line numbers |
| Pipelines | `create_render_pipeline`, `create_compute_pipeline` | Layout derived: group 0, then pass sets, then immediates |
| Recording | `Encoder`, `RenderPass`, `ComputePass`, `Encoder::upload` | Encoders snapshot the tables when created; uploads go through a pooled staging belt |
| Submission | `submit(QueueKind, Encoder)`, `wait`, `wait_idle`, `maintain` | Our own submission counter; completion via work-done callbacks |
| Memory | `MemoryPool`, `memory_report`, `set_budget` | Per-pool bytes, peak, count; creations over budget fail with `OverBudget` |
| Timing | `timer_report`, `RenderPassDesc::timed` | Disabled on Metal (out-of-order timestamps); the report says why |
| Surfaces | `create_surface`, `Surface::acquire`, `present`, `resize` | sRGB 8-bit format preferred; optional readable frames for smoke tests |
| Readback | `read_buffer`, `read_texture_rgba8` | Blocking; for tests and tools |
| Interop | `interop::{WgpuHandles, Device::from_wgpu, *.wgpu()}` | Feature-gated; wraps a host's wgpu device |

## Commands

```bash
cargo test -p gpu --all-features      # 9 unit, 10 GPU, 2 interop tests; needs a bindless GPU
cargo run -p gpu --example tiles      # window: tiles drawn through the tables; one bad id shows magenta
cargo run -p gpu --example tiles -- --frames 60 --shot tiles.png   # smoke test with a saved frame
cargo bench -p gpu                    # the costs below
cargo run -p check-layers             # layering and wgpu rules for the whole workspace
```

## Measured costs (M3 Max, Metal, `cargo bench -p gpu`)

| What | Cost |
|---|---|
| Table rebuild, distinct bound textures | 0.1 ms at 1k, 0.4 ms at 4k, 2.4 ms at 16k, 20 ms at 65k |
| Encoder + submit, tables unchanged | 60 µs |
| Upload 64 MiB in 1 MiB pieces, to completion | 37 GB/s with `Encoder::upload`, 5.9 GB/s with `Device::write_buffer` |
| Create a 1×1 table texture | 22 µs (two error scopes and a table insert) |
| Create a shader (parse + validate, prelude included) | 0.18 ms |
| Create a render pipeline (Metal compile) | 57 ms, so pipelines must be created at load time |

Rebuild cost follows *distinct* bound resources. The spike bound 256 views repeated, and its figure was about 3× too low.

The port of first-light onto `gpu` costs nothing measurable. In the same session, against the pre-port build: 1.34 vs 1.32 ms median wall time per frame at 1080p, and 0.131 vs 0.128 ms CPU per render call.

## Promotion checklist ([philosophy §2](../../docs/philosophy.md#2-two-speeds-the-lab-and-the-core))

| Item | State |
|---|---|
| Unit tests; image tests where it draws | **Met for what exists.** 21 tests cover: table slots, retirement and reuse, out-of-range ids, the encoder snapshot rule, pool growth, binding validation, shader line numbers, budgets, cross-thread error scopes, a render with immediates, and interop. `gpu` draws nothing itself; first-light's goldens are the image tests that run through it. |
| Cost measured on every public backend | **Not met.** Metal on one M3 Max only. Vulkan, DX12 and the browser have never run this code. |
| Quality against the reference renderer | Not applicable: `gpu` produces no images of its own. |
| No per-frame heap allocations; respects the memory budget | **Not met.** These allocate: per render pass, the colour-attachment `Vec`; per timed pass, a label `String` (timer path only); per submit, the boxed work-done closure. On a table change, the rebuild allocates `Vec`s and a new 16-byte lengths buffer (it must be new: older encoders still bind the old one). Buffers `gpu` creates for itself (placeholder, lengths, timer query buffers, staging-belt chunks) are not counted in the memory report; `MemoryPool::INTERNAL` is unused. |
| Only host services; dependency policy | **Met.** No OS services beyond the window handle the host passes in. Dependencies: wgpu, bitflags, raw-window-handle, pollster, log, bytemuck, offset-allocator (all MIT or MIT/Apache). |
| API docs and an example | **Partly.** The crate docs, a doc-tested example and the `tiles` example exist. `cargo rustdoc -- -W missing_docs` counts 332 undocumented public items (mostly enum variants and fields). |
| Decision record | **Met:** [0002](../../docs/decisions/0002-gpu-seam.md), [0003](../../docs/decisions/0003-binding-model.md). |

## Known gaps

- **Only Metal is tested.** `Device::new` fails without the three bindless features, so WebGPU in browsers, GL and older mobile GPUs cannot create a device at all. The no-bindless fallback (0003 §4) is designed, not built.
- **GPU timing has never produced a number.** It is disabled on Metal, and the timestamp path (resolve, map, collect) has not run on any machine.
- **Errors as values ([philosophy §8](../../docs/philosophy.md#8-engineering-rules)) are partial.** Creation returns `Result`, but `gpu` panics on a poisoned internal mutex and on misuse that is a programming error: a pass set index outside 1–2, or freeing a table slot twice (impossible through the public API).
- **Device loss** is detected (`Device::lost`), not recovered from.
- **Only 2D float textures are in the tables.** Cube, array, 3D, integer and depth textures work through pass sets; table bindings for them come when a user needs them (0003 §1).
- **Readback is blocking only.** Asynchronous readback arrives with its first real user (F3's observe channel, sensors).
- **No pipeline manifest or prewarm list yet.** That is F12; here pipelines are simply created when asked.
- **Queues:** wgpu exposes one queue. `QueueKind` records intent only.
- **The "done" criterion "used by `apps/explorer`" is open:** the explorer doesn't exist. first-light is the only user today.
