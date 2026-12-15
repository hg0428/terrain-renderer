# Renderer — Architecture

This page describes the code **as it is today**. Where it is going is in [foundations.md](foundations.md), and when in [plan.md §4](plan.md#4-core-parts). Each crate's README has the detail.

## 1. Shape

The renderer is a Rust library that a host (a game, the explorer) embeds.

- The host owns the window, the loop, threads, memory and file I/O, and lends them through the `host` traits. The renderer spawns no threads and has no global state.
- The host creates a `Renderer`, adds **features** (terrain, meshes, lighting, sky, tonemapping), and calls `render(views, time)` each frame.
- Each feature declares render-graph passes. The graph runs them through `gpu`, our wrapper over wgpu.
- Positions are 64-bit on the CPU and 64-bit fixed point on the GPU, converted to camera-relative 32-bit floats per view ([decision 0004](decisions/0004-precision.md)).

## 2. Crates

A crate depends only on crates at its own level or below. `cargo run -p check-layers` enforces that, and that only `gpu` reaches wgpu.

| Level | Crates | What they are |
|---|---|---|
| 0 | `host`, `precision`, `determinism`, `lod`, `shaders` | No GPU dependency. Host traits, exact positions, time and seeds, quadtree selection, the shader library |
| 1 | `gpu` | The only crate that calls wgpu |
| 2 | `graph` | Render graph |
| 3 | `render-core`, `material`, `lighting`, `cull`, `trace` | The renderer, OpenPBR materials, lights and shadows and atmospheres, GPU culling, hardware ray query and the reference path tracer |
| 4 | `mesh`, `terrain`, `sky`, `post`, `snow` | Features and offline snow cooking against terrain |
| Beside | `apps/explorer`, `lab/*`, `tools/check-layers`, `tools/conformance` | The app, experiments, tools |

Planned and not built: a GPU scene layer, a provider layer, virtual geometry, an asset cooker, and the features in [plan.md §5](plan.md#5-slices).

## 3. A frame today

1. Apply queued updates (instances, lights, spaces).
2. Resolve each view: camera pose in 64-bit, per-space conversion to that view's render space.
3. Each feature prepares on the CPU. Terrain selects its level-of-detail cut and stages new tiles; meshes update instance records.
4. Each feature declares passes, phase by phase: upload, cull, prepass, shadow pages (virtual shadow maps), opaque, sky, post, output.
5. The graph drops unused passes, assigns transient textures, picks load and store actions, and records every pass into one command buffer.
6. Submit. Up to two frames are in flight.

Known limits of this frame, all tracked in [plan.md §7](plan.md#7-register-every-known-problem-and-where-it-is-handled):
- passes run in the order declared, inside fixed phases;
- every view repeats every pass;
- shading is forward, with no depth prepass, no G-buffer and no temporal anti-aliasing;
- each feature keeps its own instance data, so there is no single scene on the GPU;
- terrain reconstructs displaced positions on the GPU from the resident height page and a shared cell grid. Both passes use that function, with shared stitched indices. The normal path uses indexed multi-draw, with individual indirect draws for level diagnostics and devices without first-instance support.

## 4. GPU layer and shaders

- wgpu 31 is the only GPU layer ([decision 0001](decisions/0001-wgpu-only.md)), pinned. A wgpu upgrade lands in `gpu` first and nowhere else. The host may supply its own wgpu device.
- Shaders are WGSL composed with WESL. Material code receives screen derivatives explicitly, so the same code can run where implicit derivatives don't exist.
- Only Metal on an Apple M3 Max is tested.

## 5. Threads, memory, errors

- **Threads:** `render()` runs on the calling thread. File reads for terrain go through the host's job and I/O traits. Recording is single-threaded.
- **Memory:** GPU allocations are counted in named pools with host budgets. Terrain streams inside CPU, GPU and per-frame upload budgets.
- **Errors:** fallible calls return `Result`. A lost device is reported and `Renderer::recover` rebuilds features on a new one.

## 6. Dependencies

Dependencies must be permissively licensed and justify themselves ([philosophy.md §8](philosophy.md#8-rules-that-carry-over)). In use today: `wgpu`, `wesl`, `glam`, `bytemuck`, `half`, `offset-allocator`, `raw-window-handle`, `serde`, `image`, `log`, `crc32fast`, `rayon` (the default job pool for hosts without one), `objc2` (Metal timing in `gpu`), and `winit` in the apps. Ported code and its notices are listed in [THIRD_PARTY.md](../THIRD_PARTY.md).
