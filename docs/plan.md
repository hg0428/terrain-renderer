# Renderer — Plan

Status: **draft 4, 2026-12-10.** Nothing is built.
- Draft 3 (approved) made **wgpu our only GPU layer, with no backends to maintain** ([decision 0001](decisions/0001-wgpu-only.md)).
- Draft 4 replaces fixed phases with **open-ended tracks**: foundations first, then features by priority, then optional work beyond rendering (§4). The first external milestone is the game prototype (§4.4).

The strategy has three parts:
- start from a strong base rather than from scratch;
- render something in week one;
- port proven shading from Bevy instead of inventing it.

Related documents:
- How it works: [architecture.md](architecture.md).
- Why not adopt a framework: [build-vs-framework.md](build-vs-framework.md).
- Our rules: [philosophy.md](philosophy.md).

## 1. Strategy

| Part | What it means |
|---|---|
| **Lean on wgpu for the GPU** | wgpu's team maintains Metal, Vulkan, D3D12, OpenGL and WebGPU. We write no backends. We spend no time on consoles ([0001](decisions/0001-wgpu-only.md)). |
| **Lean on Bevy for shading** | Port Bevy's MIT/Apache WESL shaders and techniques (PBR, shadows, atmosphere, TAA, post-processing) with credit, and compare our renders against Bevy's. That turns research into porting. |
| **Lean on crates for everything else** | winit, glam, egui, meshopt, zarrs, pyo3 and others ([architecture.md §7](architecture.md#7-libraries)). |
| **Own only what makes this project different** | Planet LOD and streaming, precision, batched views and typed outputs, the provider interfaces, host-embedding. No framework does these the way we need, so we would build them in every option. |
| **Get something on screen first, then harden** | Week one is a real render. Every later phase adds one capability and one measurement. |

## 2. Constraints

| Constraint | Consequence |
|---|---|
| Real games, including the friend's NMS-like game (he handles consoles himself) | Production rules (philosophy §1), reached progressively, not on day one. |
| No backend maintenance | wgpu only. Gaps are handled by the escalation order in 0001. |
| Hardware span: a low-tier integrated GPU to RTX 5090 | Quality tiers with fallbacks. Mesh shaders and ray tracing are optional extras. |
| Development on the M3 Max | wgpu on Metal from day one. |
| All the use cases | Batched views, typed outputs and an explicit time input are in the API from the first render, even while only one view is used. |
| Unpublished until ready | We can break anything. |

## 3. Week one: first light

**Goal:** a window on the Mac showing a planet from the simulator, rendered by our own code on wgpu.

**Scope:**
1. `renderer/` becomes its own Cargo workspace. All code lives in `lab/first-light/`, which has no quality bar.
2. **Data:** the simulator's elevation as a 16-bit equirectangular heightmap, using the CLI's existing `export --gray16` with its JSON range sidecar. That means no dependency on `planet-core`, whose code is being changed by the other session. Exports go to a gitignored folder under `renderer/lab/`.
3. **Geometry:** a cube-sphere mesh. Each vertex takes its height from the heightmap, sampled by direction (no 2D seams).
4. **Rendering:**
   - wgpu on Metal, in a winit window;
   - reversed-Z depth with an infinite far plane;
   - f64 camera and planet positions, made camera-relative before reaching the GPU;
   - simple sun lighting and an elevation colour ramp.
5. **Camera:** orbit, zoom and fly toward the surface. At this stage detail stops at the heightmap's resolution.
6. **API shape from day one:** `render(views, time)` takes a list of views and an explicit time, even with one view.
7. **Measurement from day one:**
   - an offscreen render of a fixed view, checked against a golden image;
   - GPU frame time shown on screen.

**What it will show:** whatever the simulator currently produces. As of 2026-12-10 that is its in-progress milestone-2 terrain (plates, mountain belts, ridges, hotspot chains) at ~28 km cell spacing.

**Status (2026-12-10): working, with one gap.** Details, commands and findings: `lab/first-light/README.md`.
- Done: workspace and lab crate; heightmap loader; cube-sphere chunk mesh with camera-relative f64 offsets; reversed-Z infinite projection; explicit-time sun; placeholder ramp; globe camera; window app; `render(views, time)`; offscreen shots; golden-image test (three views of a synthetic planet, shown to fail on a deliberate change); chunk skirts against precision cracks; 13 tests in all.
- Window verified by capturing its last presented frame; resize and interactive controls not yet exercised by a person.
- Gap: **GPU frame time on Metal.** wgpu's timestamp queries gave out-of-order or implausible values on the M3, so the lab shows none there instead of a wrong number. `first-light bench` reports wall-clock frame time (an upper bound). Trustworthy per-pass GPU timing moves into F4.
- Findings for the foundations: the M3 has 64-bit texture atomics and `SHADER_INT64_ATOMIC_MIN_MAX` (F9's software raster can exist there) but **not** `MULTI_DRAW_INDIRECT_COUNT` (F6 must not depend on it).

**Not in week one:** level of detail, streaming, atmosphere, materials, multiple views. Those come next, as the foundations track (§4.1).

## 4. Tracks

The plan is **open-ended**: three tracks instead of a fixed sequence of phases.
- **Foundations** go first, in dependency order, and get the time to be done properly as individual components.
- **Features** are pulled in by priority.
- **Beyond rendering** is optional work for later.

### 4.1 Foundations (first, in order)

**What counts as a foundation:** anything whose interface or data format other parts get built on, so that changing it later would force rewrites elsewhere. Getting these right early is the cheapest moment to get them right.

| # | Foundation | Level ([architecture §4](architecture.md#4-levels-of-modularity)) | Why it's foundational |
|---|---|---|---|
| F1 | **GPU seam and binding model:** our `gpu` types, bindless tables, staging, timers | 1 | Every GPU line we write goes through it |
| F2 | **Precision and render space:** `GpuPos`, f64 frames, camera-relative conversion on the GPU | 0 | Every position in every shader |
| F3 | **Core API skeleton:** `Renderer`, update queue, views and batches, frames, feature registry, observe channel, frame report, host services | 0, 3 | The modular API everything plugs into; what the game developer codes against |
| F4 | **Render graph** | 2 | Every pass |
| F5 | **Time, seeds and determinism plumbing** | 0, 3 | Retrofitting determinism touches every effect |
| F6 | **One GPU-driven culling path** for terrain patches, instances and clusters, across a batch of views | 2 | Every drawable goes through it |
| F7 | **LOD selection:** one error metric, one budget, the residency manager | 0, 3 | Terrain, layers and clusters all depend on it |
| F8 | **Providers and refinement** (CPU and GPU), stacking, and the **content-layer aggregate contract** | 0, 4 | Every procedural and streamed thing; aggregate-first LOD |
| F9 | **Virtual geometry:** cluster page format, DAG bake (`cluster-bake`), streaming, hardware raster (software raster where 64-bit texture atomics exist) | 0, 2 | The mesh format every asset is cooked to |
| F10 | **Opaque path decision** (visibility buffer + material resolve favoured) | 2 | Must be decided before F9's raster and resolve freeze; materials, SSS and transparency all depend on it |
| F11 | **Material contract:** the `SurfaceSample` layer stack, profiles, far-field contract | 3 | Every material and every shading path |
| F12 | **Cooked asset format and pipeline manifest** | 0, 2 | Every asset and every shader |
| F13 | **Game-query interface:** height, normal, material, raycasts that match the finest terrain level | 0 | Physics, gameplay and RL build on it |

**What "done" means for a foundation:**
- It passes the promotion checklist in [philosophy §2](philosophy.md#2-two-speeds-the-lab-and-the-core).
- It has its own tests, benchmarks and a standalone example.
- It is used by `apps/explorer` from the start. Components built in isolation get APIs designed in a vacuum; one real consumer keeps them honest.

**F1 status (2026-12-10): built and tested on one machine; not done by the definition above.** Details: [`crates/gpu/README.md`](../crates/gpu/README.md).
- **Built:**
  - the `gpu` crate: device and capabilities, resources, bindless texture and sampler tables with deferred slot reuse and bounds-safe ids, typed pools, pass sets, shaders with a prelude, derived pipeline layouts, encoders with staging uploads, memory budgets, surfaces, blocking readback, and the interop door;
  - decision [0003](decisions/0003-binding-model.md);
  - `tools/check-layers`;
  - a window example and benchmarks.
- **Tests:**
  - 21 `gpu` tests pass on the M3 Max (Metal), including cross-thread creation errors and a wrapped host device;
  - first-light runs on `gpu` with no wgpu dependency.
- **Port result:** two of three golden views match the pre-port renderer exactly. The third has one pixel off by 1/255, traced to Metal compiling the dynamically indexed view array differently. Frame cost is unchanged.
- **Open against "done":**
  - tested only on Metal;
  - GPU timing has never produced a number (off on Metal; the other path is unrun);
  - per-frame allocations remain (listed in the README);
  - 332 public items lack docs;
  - no CI;
  - no device-loss recovery;
  - no no-bindless fallback, so browsers, GL and older mobile can't run it;
  - `apps/explorer` doesn't exist, so first-light is the only user.
- **Measured finding that changes guidance:** table rebuilds cost 2.4 ms at 16k distinct textures and 20 ms at 65k, so table changes must be batched.

**Rule before F10 freezes:** every later feature that interacts with the opaque path gets a one-page interface sketch first: particles and VFX, transparency and order-independent transparency, decals, water, UI composition, hair. They stay low priority to build, but their constraints are known before the foundation is fixed. Retrofits are what this plan exists to avoid.

**First light (§3) is the harness:** the foundations are built, measured and compared inside it. Its first check answered whether wgpu exposes 64-bit texture atomics on the M3: it does (2026-12-10, wgpu 31), so F9's software rasterizer can exist there. It also showed `MULTI_DRAW_INDIRECT_COUNT` is missing on the M3.

### 4.2 Features (pulled in by priority)

Priorities set the initial order, not a fence. Anything can move up when a user needs it.

| Priority | Features |
|---|---|
| **1** | The look: Bevy ports for lighting, shadows, atmosphere from orbit and ground, exposure, tonemapping, TAA, FSR. Terrain materials. glTF import into OpenPBR. Skinned characters with poses from any animation system. The first vegetation layer (instances, forest aggregate, wind). `apps/explorer`. |
| **2** | Subsurface scattering. Water and ocean. Clouds. Batched views, typed outputs and Python. The reference renderer. The simulator viewer. Indirect light (GI) and distant shadows. |
| **3** | Voxels and caves. Particles and VFX. Decals. Transparency/OIT. Hair and fur. Fabrics beyond fuzz (fibres). Virtual texturing. HDR display output. The Bevy bridge. Windows/Linux/NVIDIA breadth, low-tier tuning, mesh-shader and ray-tracing extras. |

### 4.3 Beyond rendering (optional, when time allows)

Our focus is rendering. If time allows, connecting the other pieces a game or simulation needs would help every user:
- **Physics** through the game-query interface (F13). It also matters for RL later.
- **Input** and **audio**.
- **UI** and **networking**.

These are separate optional crates beside the levels. They consume level-0 interfaces, so they never require the renderer. Not designed yet.

### 4.4 The game prototype (first external milestone)

**Context (2026-12-10):** the game developer scrapped his own engine. He's doing design and asset work for the next few months, then wants a prototype of ours to build his game on. He'll use our engine for as much as he can, build what he needs on top, and adapt some engine-independent game-logic functions he already wrote.

**The prototype is a slice through the tracks:**
- all foundations F1–F13;
- priority-1 features.

| Area | Scope |
|---|---|
| Embedding | The Rust API from [system.md §2.1](design/system.md#21-a-game-embeds-it). No ECS imposed, so his logic ports as-is. |
| Planet | Orbit-to-ground flight and walking; LOD, streaming, precision; the coarse set always resident. |
| Look | Priority-1 features above. |
| His assets | glTF into OpenPBR, KTX2, cooked to virtual geometry. |
| Characters | Skinned meshes driven by his MotionBricks poses; the observe channel. |
| Vegetation | Instances and the forest aggregate, with wind. |
| Game queries | F13. |
| Example app | `apps/explorer`: fly from orbit, land, walk. |

**Lower initial priority for the prototype** (not excluded; they come in if time allows or if he needs them): subsurface scattering, water beyond a placeholder, clouds, voxels and caves, batched views and Python, the reference renderer, GI, particles.

**What it promises him:** the API will still change; changes come with migration notes. Each module is labelled experimental, beta or production (philosophy §10).

**Honest risk:** this is a lot for a few months, and we're going fast. Foundations come first even under time pressure, because rushing them costs more later. If something has to give, it's priority-1 polish, not foundations.

### Reference scene stretch challenges

As we develop the engine, recreate the scenes in [reference-images](../reference-images/) in real time at **1920 × 1080 output and at least 40 fps** (25 ms per frame). The visual goal is to make it as hard as possible to tell which image is the photograph. Match the viewpoint, field of view, crop, and display scale closely enough to make differences easy to locate.

Use each comparison to identify a specific visual mismatch, test what causes it, and try a targeted fix. Capture the same view again to check whether the fix moved the render closer to the photograph and what it cost. Keep the before and after images and the diagnosis so the next iteration can build on the result. See the [reference comparison workflow](../research/validation.md#reference-comparison-workflow).

Measure performance along a repeatable camera path and record the hardware, quality preset, internal render resolution, 99th-percentile frame time, and worst hitch. Use the moving view to check for LOD changes, shimmer, and other artifacts that a matched still can hide.

## 5. Technical decisions (proposed)

| ID | Decision | Detail |
|---|---|---|
| D1 | GPU layer | wgpu only: [0001](decisions/0001-wgpu-only.md). |
| D2 | Shaders | WGSL composed with WESL (`wesl` 0.6, MIT/Apache). naga translates them for every backend. Slang dropped for now. |
| D3 | Planet terrain | Cube-sphere quadtree. Neighbours differ by at most one level; vertices morph smoothly with distance; shared edges come from one f64 position function. GPU culling and indirect drawing. Voxel volume chunks only where caves or overhangs exist. |
| D4 | Precision | f64 positions on the CPU; patch-relative f32 on the GPU, made camera-relative each frame; reversed-Z with an infinite far plane; origin rebasing between bodies. |
| D5 | Streaming | Providers are asynchronous, prioritized and cancellable, and stack (a coarse source plus detail providers). Per-frame budgets. Parents always resident. Deterministic providers allow regenerating instead of storing; only edits persist. Software virtual texturing later. |
| D6 | Views and outputs | Batches of (world, camera) views with typed outputs into buffers the host owns. A deterministic mode. Camera as a ray-generation model. |
| D7 | Temporal and upscaling | Our TAA (ported) plus an FSR 3.1 port. DLSS and MetalFX through narrow `as_hal` paths. |
| D8 | Atmosphere, clouds, ocean | Bevy's Hillaire-based atmosphere (it supports orbit views), ported. Nubis-style clouds. FFT ocean that blends to a distant BRDF. |
| D9 | Reference renderer | A CPU path tracer (feature priority 2). |

## 6. Lab questions still open

These are re-scoped from draft 2's experiments E1–E4.

| Question | Status |
|---|---|
| E1: wgpu's CPU cost vs raw Metal | Run only if foundation measurements show CPU-bound frames. |
| E2: shader path | **Settled** by 0001 (WGSL). |
| E3: batched headless throughput, and zero-copy to PyTorch / MLX on the Mac | With batched views (priority 2); the batch structure itself is in F3/F6. |
| E4: orbit-to-ground on a sphere | First light is the first half; F7–F8 finish it. |
| New: does wgpu issue #11158 (`finish()` cost while streaming) affect us? | During F8 (streaming). |

## 7. Risks

| Risk | Mitigation |
|---|---|
| wgpu breaks its API each quarter | Pinned version; raw wgpu use confined to `gpu`; we upgrade on our schedule. |
| No persistent pipeline cache or async compute on Metal | Prewarming; upstream contributions; narrow `as_hal` paths (0001). |
| Bevy shader ports are close, not drop-in | Imports and bindings need rework; budget for it in the priority-1 look work. |
| No low-tier machine chosen yet | Low-tier budgets are estimates until we pick and test one. |
| Below-simulator detail is placeholder until the simulator's regional generation exists | Same cross-scale risk as the simulator's own design; providers are labelled. |
| Scope | Foundations first; features by priority; each step leaves something usable. |

## 8. Not decided here

- License.
- Repository location.
- Where sensor models live, beyond D6.
