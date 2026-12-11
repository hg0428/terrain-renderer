# Renderer — How it works

Status: **draft 2, for review.** This describes the intended design. Nothing is built. Draft 2 follows [decision 0001](decisions/0001-wgpu-only.md): wgpu is the only GPU layer.

- Decisions and roadmap: [plan.md](plan.md).
- Why we build instead of adopting a framework: [build-vs-framework.md](build-vs-framework.md).
- Rules we work by: [philosophy.md](philosophy.md).

## 1. The shape in one paragraph

The renderer is a Rust library that a **host** (a game, the viewer, a Python RL environment) embeds.

- The host provides platform services: jobs, memory, I/O, a surface.
- It describes **worlds** (planets and their contents) through **providers**, and asks for a **batch of views** each frame.
- The renderer streams what those views need from the providers within fixed budgets, then builds a **render graph** for the frame. Its passes record commands through **wgpu**, wrapped by our thin `gpu` crate.
- Results go to the host's surface or into **typed output buffers** the host can hand to other code without copying.
- Nothing in the core knows about the simulator, a window system or a particular GPU API.

## 2. Core concepts

| Concept | What it is |
|---|---|
| **Renderer** | One instance owns a device and its resources. Several instances can coexist in one process, with no global state. |
| **Host services** | Traits the host implements: `Jobs` (run tasks on the host's threads), `Memory` (CPU allocation and budgets), `Io` (async reads), `Clock`, `Log`. Desktop defaults live in `host-desktop`. |
| **World** | A self-contained renderable universe: one or more bodies (planets, moons) plus instances, materials and lights. A batched RL run has many worlds that share assets. |
| **Provider** | Supplies data for a world on request: heights, materials, fields, voxel chunks, instances. Requests are asynchronous, prioritized and cancellable. Providers stack: a coarse source plus detail providers. |
| **View** | A (world, camera) pair. The camera is a ray-generation model (pinhole, fisheye, distortion, time per row) with an f64 pose. The frame's view list is the only "camera" concept. |
| **Output** | A typed product of a view: colour, depth, normals, motion vectors, instance, semantic and material IDs, extra bands. It goes to a surface or a buffer the host owns. |
| **Frame** | One `render(views, time)` call. Time is always explicit. |
| **Budget** | Per-tier limits on GPU time, memory pools, upload bytes and provider jobs. The renderer degrades detail to stay inside them; it never stalls or fails. |

## 3. A frame, step by step

Owned by [design/system.md §3.2](design/system.md#32-the-frame-lifecycle), which also covers threads, latency, data lifecycles, errors and device loss. In short:
- the CPU applies deltas, reads GPU feedback, selects detail and streams within budgets;
- the GPU updates the scene, culls every view in one path, then shades and post-processes the whole batch;
- the frame ends by publishing a report and observations.

## 4. Levels of modularity

The renderer is a stack of crates in levels. **Each level is usable without the ones above it**, so a user can take a single library, build their own renderer on our GPU-driven kit, assemble a renderer from our features, or start from a ready app. This section owns the crate layout; [philosophy §6](philosophy.md#6-versatile-by-layers) explains why.

| Level | Crates | What it is | Who enters here |
|---|---|---|---|
| **0. Standalone libraries** (no renderer; most need no GPU) | `host` (service traits), `precision` (f64 frames, `GpuPos`, render space), `lod` (cube-sphere quadtree, error metric, selection under a budget), `provider` (requests, priorities, cancellation, budgets, stacking; generic over keys and values), `cluster-bake` (virtual-geometry DAG builder over meshopt), `bsdf` (OpenPBR layer-stack math on the CPU, LUT generation), `query` (height, normal, material and raycasts against provider data), `shaders` (the WESL library: BSDF, noise, precision helpers) | Building blocks that make sense alone | Anyone: another engine's terrain, a physics engine needing terrain queries, an offline baker, a CPU path tracer |
| **1. GPU** | `gpu` | Our own GPU types over wgpu ([0002](decisions/0002-gpu-seam.md); binding model [0003](decisions/0003-binding-model.md)) | Someone writing GPU code with our device setup, bindless tables, prewarming and timers |
| **2. Render kit** | `graph` (render graph), `gpu-scene` (GPU-driven scene buffers, the single culling path for patches, instances and clusters, virtual-geometry streaming and raster, the visibility/material-resolve stage), `pipeline` (manifest, prewarm, permutation keys) | Everything needed to build a GPU-driven renderer, without our shading or features | Someone building their own renderer on our foundations |
| **3. Renderer** | `render-core` (`Renderer`, frames, views, outputs, update queue, observe channel, feature registry, residency), `material` (layer-stack contract, material types, texture and sampler tables), `lighting` (lights, shadows, clustering, ambient) | The renderer with no features installed | Someone rendering their own kind of world |
| **4. Features** | `terrain`, `layers` (aggregate-first content layers: vegetation, rocks, ground cover), `atmosphere`, `clouds`, `ocean`, `voxel`, `skinning`, `particles`, `post`, `upscale`, `sensors`, `fieldviz` | Each a `RenderFeature`; mix, omit or replace | Most game and tool users |
| **5. Apps and presets** | `apps/explorer` (fly, land, walk), `apps/viewer` (simulator inspection), presets (game starter, sensor rig) | Ready-to-run starting points | Quick starts, education, the simulator team |

**Beside the levels** (they may depend on any level; nothing in the levels depends on them):
- **Integrations:** `planet-adapter` (simulator worlds), `py` (Python), `bevy-bridge`, later a C ABI.
- **Beyond rendering (optional, later):** crates that connect a physics engine, input or audio to our data. They consume level-0 interfaces such as `query`, so they never need the renderer. Physics also serves RL later.
- **Tools:** `tools/check-layers` (these rules) and `tools/conformance`, which holds the GPU tests of level-0 crates. Rule 1 counts dev-dependencies, so a level-0 crate can't test itself on the GPU through `gpu`; its shader code is tested there instead (first user: `precision`, [0004](decisions/0004-precision.md)).

**Rules** (checked by `cargo run -p check-layers`; no CI runs it yet):
1. A crate depends only on crates at its own level or below. A check over `cargo metadata` fails the build otherwise. This generalizes the "only `gpu` depends on wgpu" rule from 0002, which stays.
2. Level 0 crates have no GPU dependency. Shader text is allowed: `shaders`, and a level-0 crate's own WGSL library (such as `precision::WGSL`).
3. Every crate at levels 0–4 has its own tests, benchmarks and a standalone example, and is also used by `apps/explorer`.

## 5. The GPU layer (wgpu + `gpu`)

We use wgpu directly. We maintain no GPU backends ([0001](decisions/0001-wgpu-only.md)).

- **`gpu` crate.** The only crate that calls wgpu. It provides:
  - device creation, from scratch or from host-supplied wgpu handles;
  - capability detection and quality tiers;
  - bindless helpers (binding arrays where supported, fallbacks otherwise);
  - pipeline creation from a **manifest**, with **prewarming** at load time, so nothing compiles mid-frame;
  - GPU timers;
  - memory budgets per pool;
  - staging rings for uploads;
  - narrow `as_hal` escape paths for interop.
- **Plug-in point.**
  - A host may pass in its own wgpu `Instance`, `Adapter`, `Device` and `Queue`. This is how Bevy or another engine shares its device with us, and how a platform port could bring its own wgpu build.
  - It is also how Bevy shares its device with us.
  - We depend only on a released `wgpu` from crates.io.
- **Capabilities.** Features pick their path from what the adapter reports: mesh shaders, ray query, binding arrays, 64-bit atomics, subgroups.
- **Known gaps on Metal:**
  - no persistent pipeline cache: handled by prewarming;
  - one queue: handled by CPU-side streaming that never blocks a frame.

  The escalation order is in 0001.
- **Version policy.** wgpu is pinned (31). We upgrade deliberately, and the upgrade touches `gpu` first.

## 6. Shaders

- **WGSL, composed with WESL** (`wesl` 0.6). naga translates for every wgpu backend.
- **Bevy's shaders are WESL too**, so ports are close. Imports and view and mesh bindings are rewritten to our layouts.
- **A pipeline manifest** lists every pipeline permutation, for prewarming.
- **Slang is dropped for now.** We would revisit it only if WGSL/naga blocks a feature we need.

## 7. Libraries

Versions and licenses were checked on crates.io on 2026-12-10 (details in [research/2026-12-frameworks.md §4](research/2026-12-frameworks.md#4-candidate-crates-cratesio-checked-2026-12-10)). Every dependency must pass the policy in philosophy §8: a permissive license, no OS assumptions the host can't control, and a clear reason to exist.

### Dependency rule by level

| Crates | May depend on |
|---|---|
| Level 0 | `glam`, `thiserror`, `profiling`, `meshopt` (`cluster-bake`), `bytemuck`/`half`. No GPU, no windowing, no threads, no file system. |
| `gpu` | wgpu, wesl, naga, raw-window-handle, and level 0. |
| Levels 2–3 | Lower levels, plus `encase`, `slotmap`, `offset-allocator`. No windowing, no threads, no file system. |
| Levels 4–5, integrations | Anything permitted by philosophy §8, behind feature flags where optional. |

### Selected libraries

| Role | Library | Version / license | Where used | Status |
|---|---|---|---|---|
| GPU | wgpu | 31.0.1, MIT/Apache | `gpu` only | Selected (0001); pinned |
| Shader composition | wesl | 0.6.0, MIT/Apache | `gpu`, shader build | Selected |
| Shader translation | naga | 31.0.1, MIT/Apache | via wgpu | Selected |
| Surfaces | raw-window-handle | 0.6, MIT/Apache/Zlib | `gpu` | Selected |
| Math | glam | 0.34, MIT/Apache | everywhere | Selected (has f64 types) |
| Mesh processing | meshopt | 0.7, MIT/Apache | `instancing`, asset tools | Selected |
| Textures | ktx2 | 0.5, Apache-2.0 | asset loading | Selected |
| Texture compression | basis-universal | 0.3.1 (2023) | tools | **To evaluate**: stale crate |
| Authored assets | gltf | 1.4, MIT/Apache | import tools | Selected |
| Profiling | profiling + tracy-client | 1.0 / 0.19, MIT/Apache | everywhere / desktop | Selected |
| Errors | thiserror | MIT/Apache | everywhere | Selected |
| Debug UI | egui | 0.38, MIT/Apache | viewer, debug overlays | Selected (not in core) |
| Windowing | winit | 0.30, Apache-2.0 | `host-desktop`, lab | Selected |
| Simulator worlds | zarrs | 0.23, MIT/Apache | `planet-adapter` | Selected (F8) |
| Python | pyo3 + numpy + dlpark | 0.30 / – / 0.11 | `py` | Selected (priority 2) |
| Image metric | FLIP (nv-flip crate, or our own port of the BSD-3 reference) | 0.1.2 (2023) | test harness | **To evaluate**: stale crate |
| GPU buffer layout | encase | 0.13, MIT-0 | `gpu`, `material` | Selected (the same crate Bevy uses) |
| Plain-data casting | bytemuck | 1.25, Zlib/MIT/Apache | everywhere | Selected |
| Generational handles | own allocator (slotmap rejected) | – | `render-core` | Built: handles must be reserved from any thread before the renderer sees them (0005 §1), which slotmap's `&mut` insert can't do |
| Job pool default | rayon | 1.12, MIT/Apache | `host` (`ThreadJobs`, only for hosts without a job system) | Selected |
| Mega-buffer suballocation | offset-allocator | 0.2, MIT | `gpu` | Selected (port of Aaltonen's allocator) |
| GPU timer scopes | wgpu-profiler | 0.28, MIT/Apache | `gpu` | Selected (wgpu-typed, so used only inside `gpu`) |
| Debug UI on wgpu | egui-wgpu | 0.38, MIT/Apache | viewer, through `gpu::interop` | Selected |
| BVH, ray queries | obvhs | 0.4, MIT/Apache | reference renderer, CPU ray queries | Selected |
| Atlas packing | etagere | 0.3, MIT/Apache | `material` (fallback when there is no bindless) | Selected |
| BC texture compression | intel_tex_2 | 0.5, MIT/Apache | asset tools | Selected |
| Image I/O | image | 0.25, MIT/Apache | tools, tests | Selected |
| f16 | half | 2.7, MIT/Apache | `gpu`, data | Selected |
| Hot reload (dev) | notify | 9.0, CC0 | `shader` (dev builds only) | Selected |
| Colour math | palette, or a small module of our own | 0.7, MIT/Apache | `material` | **To decide**. `bevy_color` was rejected: it pulls in bevy_reflect, bevy_math and wgpu-types, which would tie us to Bevy's release cadence. |
| Placeholder detail noise | noise / fastnoise-lite | 0.9 / 1.1 | lab detail provider | Lab only |

**Rejected for now:** `wgsl_bindgen`. It generates wgpu-typed code, which breaks the seam ([0002](decisions/0002-gpu-seam.md)). Instead, a small generator over naga reflection targets our `gpu` types.

### Code and techniques we port, with credit

| Source | License | What we take |
|---|---|---|
| Bevy shaders and techniques | MIT/Apache | BRDF building blocks, shadows, TAA, SMAA, FXAA, SSAO, SSR, volumetric fog, bloom, tonemapping, exposure, atmosphere |
| AMD FSR 3.1 | MIT | Universal upscaler |
| Hillaire's atmosphere reference | MIT | |
| OpenPBR 1.1 reference graph + 83 example materials (ASF) | Apache-2.0 | Material model; examples become the material test suite ([materials.md §3](design/materials.md#3-parameters-openpbr-11)) |
| LTC sheen code and LUTs (`tizian/ltc-sheen`) | Apache-2.0 | OpenPBR fuzz layer |
| Separable SSS (`iryoku/separable-sss`) | BSD-style; the notice must ship in every game's docs | Subsurface scattering. Likely written from the papers instead, to avoid that downstream obligation |
| Bruneton's atmosphere | BSD | |
| Third-party notices inside Bevy's shaders | as listed | SMAA, AMD CAS, Playdead TAA, Stachowiak SSR. Their notices are kept. |

### Not a dependency, on purpose

- No engine framework.
- No ECS in the core. Hosts can use any ECS, and the Bevy integration maps Bevy's ECS onto our API.
- No async runtime. Asynchronous work goes through the host's `Jobs`.

## 8. Threads, memory and errors

**Threads.**
- The renderer never spawns threads. It submits tasks to `Jobs`.
- With no `Jobs` provided, it runs everything on the calling thread. That is slow, but correct and deterministic.

**CPU memory.**
- Per-frame linear arenas, reset each frame.
- Long-lived allocations go through the host's `Memory` with budgets.
- No heap allocation per frame in steady state; a test enforces this.

**GPU memory.**
- Pools per category (static geometry, streaming tiles, render targets, staging), each with a budget.
- Short-lived render targets are aliased by the graph.
- When a pool is full, streaming drops detail first.

**Errors.**
- Every fallible call returns `Result`.
- **Device loss:** recovered by recreating the device and re-uploading what is resident (re-requesting from providers).
- **Panics:** treated as bugs. CI runs the test suite with panics forced to abort, to catch any.

## 9. How the pieces connect

| Connection | How it works |
|---|---|
| **Simulator** | `planet-adapter` reads saved world files with zarrs and serves them as a coarse provider. Later it also calls the simulator's `WorldQuery` for on-demand detail. The renderer core never depends on the simulator. |
| **Bevy** | The integration crate creates a Bevy app around a wgpu device we share (`RenderCreation::Manual`). It renders our worlds into Bevy's targets, or Bevy's UI and scenes on top of ours. |
| **Python** | `py` exposes batched views. Steps release the GIL, and outputs come back as preallocated DLPack tensors shaped `[world, camera, H, W, C]`, double-buffered. On a Mac, the safe pattern is for PyTorch or MLX to allocate the buffer and the renderer to write into it. |
| **Other platforms** | Not our work. A porter implements our host services and supplies a wgpu device; engine changes come back as pull requests. |

## 10. How quality is checked

| Check | What it compares | When it runs |
|---|---|---|
| **Golden images** | Each backend against its own earlier output | Every change |
| **Reference comparisons** | A technique against the CPU path tracer, using the FLIP image metric, on scenes built so both renderers make the same assumptions | Per technique |
| **Bevy comparisons** | Ported effects against Bevy rendering the same scene | While porting |
| **Performance** | GPU time per pass, CPU time per system, memory per pool, against tier budgets | Fixed reference scenes |
| **Streaming** | Worst frame during a camera jump, time to full detail, how visible level-of-detail pops are | Fixed reference scenes |
