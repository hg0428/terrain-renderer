# Design: the system

Status: **draft 1, for review (2026-12-10).** Nothing is built. Code sketches are illustrative Rust, meant to show how the renderer is used and how it behaves. They are not final APIs.

This doc is the integrated picture: how the renderer looks to someone using it, how it works inside, and how it behaves under pressure. It also lists the mistakes other engines made and the mechanism plus the check that stops us repeating each one.

## 0. Which doc owns what

Each topic has one owner, so the docs can't contradict each other.

| Topic | Owner |
|---|---|
| Usage, frame lifecycle, data lifecycles, guarantees, mistakes we avoid, subsystem status | **this doc** |
| Types, coordinate spaces, scene model, providers, host services | [core-model.md](core-model.md) |
| Materials, shading models, lighting ports | [materials.md](materials.md) |
| LOD, progressive detail, wind, animation input, virtual geometry | [lod-and-detail.md](lod-and-detail.md) |
| GPU seam | [0002](../decisions/0002-gpu-seam.md) |
| Libraries, crate layering | [architecture.md](../architecture.md) |
| Tracks, priorities and milestones | [plan.md](../plan.md) |

## 1. What "the best way" means here

These are the properties every design choice is judged by. Each is measured, not asserted (§5).

1. **No hitches.** The 99th-percentile frame and the worst frame stay in budget, including while flying fast over new terrain and while changing quality settings.
2. **Nothing is missing at any distance.** Far content always shows a correct, if coarse, version of itself.
3. **Cost follows change and visibility,** not scene size.
4. **Bounded everything:** memory, pipelines, per-frame work, latency.
5. **The renderer is a library.** The host owns the loop, threads, memory policy, files and platform.
6. **Measured quality:** physical units, a reference renderer, golden images, tracked error.
7. **Easy to extend without forking:** features, materials, providers and animation plug in through documented interfaces.

## 2. How it looks: using the renderer

### 2.1 A game embeds it

The host owns the window, the loop and its own game state. The renderer keeps a retained copy of only what it draws, updated by deltas.

```rust
let host = HostServices::desktop();                 // or the game's own jobs, memory, IO
let mut r = Renderer::new(RendererDesc {
    device: DeviceSource::Create(AdapterPrefs::HighPerformance), // or ::Host(handles) via gpu::interop
    quality: Quality::preset(Tier::Mid),
    budgets: Budgets::for_tier(Tier::Mid),
    mode: Mode::Realtime,                            // or Mode::Deterministic
    ..Default::default()
}, host)?;

r.load_manifest(&cooked.pipeline_manifest)?.wait()?;  // prewarm every pipeline the game can use
let world = r.create_world(WorldDesc::default());
let earth = planet_adapter::attach(&mut r, world, "worlds/earth")?;  // §2.6

let surface = r.create_surface(window_handle)?;
let updates = r.updates();                          // Send + Clone; use from any thread

loop {
    game.step(&updates);                            // game threads push deltas
    let report = r.render(&FrameDesc {
        time: game.sim_time(),
        seed: game.frame_seed(),
        views: &[ViewDesc::color(world, game.camera(), surface)],
    })?;
    hud.show(report.gpu_ms.total, &report.degraded);
}
```

**What the game never does:**
- call wgpu (unless it opts into `gpu::interop`);
- spawn threads for us;
- wait on a load during a frame (only at explicit load points, like the manifest prewarm above);
- compile a shader at runtime.

### 2.2 Characters driven by MotionBricks (or any animation system)

The renderer consumes poses and reports what's visible, so the game can spend animation time where it matters.

```rust
let hero = updates.create_skinned(SkinnedDesc { mesh, skeleton, material, anchor, transform });

// Each frame, the game's animation system produces joint transforms:
updates.set_pose(hero, &palette);                   // CPU route: copied into the frame's upload ring

// Or, GPU route: an ML or compute animation system writes poses directly on the GPU.
let poses: PoseBuffer = r.pose_buffer(hero);         // our gpu type; raw wgpu handle via gpu::interop

// Observe: last published visibility and screen size (one to two frames old; latency is stated).
for o in r.observations().characters() {
    animation.set_tick_rate(o.id, rate_for(o.screen_height_px, o.visible));
}
```

- Far crowds switch to baked vertex-animation textures or impostors, selected by the same LOD metric ([lod-and-detail §8](lod-and-detail.md#8-animation-the-renderer-consumes-poses)).
- Motion vectors come from the previous palette, so TAA and motion blur stay correct.

### 2.3 An RL batch: 1,000 views, zero copy

```rust
let mut r = Renderer::new(RendererDesc { mode: Mode::Deterministic, ..desc }, host)?;
let worlds: Vec<WorldId> = (0..1000).map(|_| r.create_world(WorldDesc::default())).collect();
// Meshes, textures and materials are shared; each world holds only its instances.

let out = r.create_external_outputs(1000, OutputLayout { color: Rgba8, depth: MetricF32, ids: Instance, w: 128, h: 128 })?;
let views: Vec<ViewDesc> = worlds.iter().zip(cameras).enumerate()
    .map(|(i, (w, c))| ViewDesc::sensors(*w, c, out.slot(i))).collect();

let done = r.render(&FrameDesc { time, seed, views: &views })?;
let tensor = out.dlpack(done.fence());              // PyTorch/MLX read it without a copy
```

- All 1,000 views are culled and drawn as one batch. View data lives in one GPU array.
- Deterministic mode: no temporal history, synchronous residency, sorted compaction. The same inputs give the same bits on the same backend.

### 2.4 A custom material

```rust
#[derive(MaterialParams)]
struct LavaParams { glow: LinearRgb, crust_roughness: f32, crust: TextureRef }

r.register_material_type(MaterialTypeDesc {
    name: "lava",
    module: include_wesl!("lava.wesl"),      // fn evaluate_surface(...) -> SurfaceSample (fills the layer stack)
    profile: StackProfile::BASE | StackProfile::EMISSION,
    passes: Passes::OPAQUE_ALL,
})?;
```

- It gets lighting, layering, shadows, every output type, LOD far-field handling and the reference path through the shared contract ([materials §11](materials.md#11-storage-binding-and-custom-materials)).
- Its pipelines join the manifest at registration, never later.

### 2.5 A custom detail layer with a GPU refinement provider

Adding boulders, flowers or a game-specific detail layer that refines progressively on the GPU:

```rust
r.register_layer(LayerDesc {
    name: "wildflowers",
    channels: &[Coverage, MeanAlbedo, NormalVariance, Height, WindResponse],  // the aggregate contract
    refine: Refiner::Gpu(include_wesl!("flowers_refine.wesl")), // fn refine(parent, child_key, seed) -> child
    instances: Some(InstanceRule { from_level: 14, mesh_set: flower_meshes, impostors: flower_impostors }),
    budget_share: 0.05,
})?;
```

- The aggregate shows from orbit.
- Instances appear only where the shared error metric asks for them.
- The provider is deterministic in (seed, tile, level), so evicted tiles are regenerated, not stored.

### 2.6 The simulator

```rust
let earth = planet_adapter::attach(&mut r, world, "worlds/earth")?;
// Reads the Zarr world (heights, layer weights, porosity, surface-state fields) as a coarse provider,
// stacks the labelled placeholder detail provider under it, loads the appearance table,
// and sets star light from the world's stellar flux.
```

### 2.7 Inside Bevy (later)

A `bevy-bridge` crate shares Bevy's wgpu device (`RenderCreation::Manual`), maps Bevy entities to our deltas, and composites our output into Bevy's frame. Bevy users get planets without switching engines. Not designed yet (§6).

## 3. How it works

### 3.1 Threads, ownership and latency

- **One call drives a frame:** `render()` runs on the host's thread and fans work out through the host's `Jobs`. The renderer owns no threads.
- **The retained scene on the CPU is the source of truth.** GPU buffers mirror it. This is what makes device-loss recovery possible (§3.6).
- **Updates** queue from any thread and apply at the start of the next frame, in queue order.
- **Frames in flight:** 2 by default, configurable (1 for minimum latency, 3 for throughput).
  - The CPU prepares frame N while the GPU runs N−1.
  - Observations and GPU feedback published to the host are 1–2 frames old, and the API says which frame they came from.
- **Single queue on wgpu:** generation work shares the frame's GPU time and is time-sliced within budget.

### 3.2 The frame lifecycle

Each step lists where it runs. Steps 5–13 are render-graph passes contributed by features, for the whole batch of views at once.

| # | Step | Where | What happens |
|---|---|---|---|
| 1 | **Apply updates** | CPU | Drain the queue; mark dirty ranges. No per-object work for unchanged objects. |
| 2 | **Read feedback** | CPU | Take the newest finished GPU feedback (frame N−2): visibility, screen sizes, residency requests, timers. |
| 3 | **Select detail** | CPU + GPU | One error metric (pixels) for terrain tiles, layers and cluster DAGs. Coarse levels for everything are always resident. Requests are ranked by error × visibility × predicted approach. |
| 4 | **Stream and generate** | CPU jobs + GPU | Finished CPU providers stage uploads into a fixed ring, within the upload budget. GPU refiners dispatch within the generation budget. Nothing blocks; late data means a coarser version shows for longer. |
| 5 | **Update the GPU scene** | GPU | Copy dirty ranges: instances (`GpuPos`), poses, materials, lights, the view array. |
| 6 | **Cull** | GPU | Per view: convert to render space, frustum and two-pass HZB occlusion for terrain patches, scattered instances and clusters through **one** path. Writes visible lists and indirect arguments. |
| 7 | **Shadows** | GPU | Cascades near; horizon maps far (lighting open question). |
| 8 | **Visibility / depth** | GPU | Write depth, IDs and motion. Opaque path decision open (visibility buffer favoured). |
| 9 | **Shade** | GPU | Evaluate material layer stacks; light them. Write **diffuse and specular separately**, plus the subsurface profile. |
| 10 | **Subsurface** | GPU | Separable diffusion on the diffuse buffer; recombine. |
| 11 | **Sky, atmosphere, volumetrics** | GPU | Aerial perspective, fog layers, light shafts. |
| 12 | **Transparents and particles** | GPU | Water surfaces, glass, VFX (not designed, §6). |
| 13 | **Post and upscale** | GPU | TAA/FSR, exposure, bloom, tonemapping and display transform; or raw outputs in deterministic mode. |
| 14 | **Outputs and submit** | GPU → host | Present surfaces; finish external outputs and signal fences. |
| 15 | **Publish** | CPU | `FrameReport` (timings, memory, streaming, what was degraded and why) and observations. |

The render graph orders passes, places barriers and aliases transient memory. Its compiled form is cached, because most frames have the same shape.

### 3.3 Data lifecycles

| Data | Lifecycle |
|---|---|
| **Cooked assets** (meshes with cluster DAGs, KTX2 textures, impostors, LUTs, pipeline manifest) | Built offline by our tools → loaded through host `Io` → resident in pooled GPU memory → evicted by budget (meshes and textures stream by page or mip later) |
| **Tiles** (terrain and layers) | Requested by the selector → provided (CPU or GPU) → resident → evicted when unseen and over budget → regenerated if requested again. The coarse set is never evicted. |
| **Instances** | Created by update → live in GPU buffers → removed by update. Generational handles catch stale use. |
| **Pipelines** | Declared by features and materials → listed in the manifest → compiled at load (prewarm) → used. **Never created mid-frame.** A quality change that needs new pipelines prewarms them in the background first, then switches (§3.5). |
| **Memory** | Fixed pools per category (geometry, textures, tiles, transient, staging) with budgets from the host. Under pressure, detail degrades; allocation never fails mid-frame. |

### 3.4 The detail system in one paragraph

Every content layer (terrain, trees, grass, rocks, snow, water, buildings) answers "what do I look like averaged over this tile?" at any level, and the coarse levels for the whole planet are always resident. Refinement adds detail on top of parents, on the CPU or GPU, deterministically. One error metric and one budget decide what refines, across terrain, layers and virtual-geometry clusters. Representations progress: aggregate in terrain shading → impostors or shells → clusters → full detail, with cross-fades at the same perceptual point. One wind field animates every distance. Details: [lod-and-detail.md](lod-and-detail.md).

### 3.5 Quality settings at runtime

- `r.set_quality(q)` returns a handle. Pipelines the new setting needs are prewarmed on host jobs, then the switch happens at a frame boundary.
- Settings that only change uniforms or budgets (error target, density, shadow distance) apply immediately.
- This avoids the failure Godot documents, where changing features during gameplay causes immediate compile stutter (verified, §5).

### 3.6 Errors, degradation and device loss

- **Errors are values.** `render()` returns `Result`. No panics in core paths, with a fuzzing and fault-injection suite.
- **Degradation is reported.** When a budget is hit, the renderer raises the error target or delays refinement, and the `FrameReport` lists what and why.
- **Device loss:** `render()` returns `DeviceLost`. `r.recover(new_device)` rebuilds every GPU resource from the retained CPU scene and the cooked assets, and re-requests tiles (deterministic providers regenerate). Data the host wrote only on the GPU (for example GPU-side poses) is re-requested through a callback.

## 4. How it behaves: guarantees

| Guarantee | Mechanism |
|---|---|
| No runtime pipeline compilation (both modes) | Manifest + prewarm; registration-time declaration; prewarm-then-switch quality changes |
| **Realtime mode:** never waits on data | Async providers, coarse set always resident, budgets |
| **Deterministic mode:** waits for exactly the data each view needs, so results don't depend on timing | Synchronous residency; no temporal history; sorted compaction |
| Bounded memory | Host-set pools; degradation instead of failure |
| Cost follows change and visibility | Retained scene + deltas, GPU-driven culling, one metric |
| Multiple renderers per process | No globals; all state in `Renderer` |
| Reproducible output | Explicit time and seeds; deterministic mode. **Open:** whether deterministic mode also returns same-frame observations (RL metadata wants them) instead of 1–2-frame-old ones |
| Exact precision anywhere | f64 API (plus frame-relative placement far from the origin), fixed-point `GpuPos` on the GPU, render space per view ([0004](../decisions/0004-precision.md)) |

## 5. Mistakes other engines made, and what stops us repeating them

Each row has a **mechanism** and an **automated check**. "Verified" means checked against a source this session; "believed" means general knowledge, not checked.

| Mistake | Where it happened | Our mechanism | Enforced by |
|---|---|---|---|
| **Shader/pipeline compile stutter** | Unreal: PSO precaching since 5.2, and Epic says it still needs a developer strategy (verified). Godot before 4.4 compiled on first sight; 4.4 added precompilation and ubershaders (verified). | Bounded manifest prewarmed at load; materials and features declare pipelines at registration; quality changes prewarm first | **Test:** zero pipeline creations after warm-up during reference flythroughs and quality changes. **Honest cost:** wgpu on Metal has no persistent pipeline cache, so the manifest recompiles every launch. That makes manifest size a **load-time budget** too. |
| **Shader variant explosion** | Unity: variants are the product of keyword sets, hurting build time, size and memory (verified) | Shading model × stack-profile class, uniform branches inside a class | **CI:** manifest size budget per build; fails if exceeded |
| **Precision retrofitted late** | Unreal 5 added double-precision Large World Coordinates on top of a float engine; the initial bound stayed ~21 km and jitter persisted before 5.4 (verified) | f64 API and fixed-point `GpuPos` from the first frame ([0004](../decisions/0004-precision.md)) | **Conformance tests** (`tools/conformance`, running on Metal): a scene and camera shifted together by any fixed-point amount give bit-identical render-space positions (0 of 4,096 pairs differ); the shader matches its CPU mirror bit for bit on Metal; neighbouring chunks meet exactly. A shift applied in f64 rounds each position to the 1.9 µm grid, so it agrees to that. Golden images of a shifted scene: not yet (needs F3's scene) |
| **Engine owns the loop and global state** | Common in game engines (believed) | Library design; host services; no threads; no globals | **Test:** two renderers in one process; a thread-count check that we spawn none |
| **Rebuilding render data from the whole scene every frame** | Common in older immediate-mode designs (believed). Bevy 0.20's GPU-driven path already extracts only changed meshes (`Changed<…>` filters in `extract_meshes_for_gpu_building`, verified), which is the approach we take everywhere. | Retained scene + delta queue + dirty-range uploads | **Benchmark:** 1M static instances, steady state: zero allocations (counting allocator) and flat CPU time |
| **Fragmented render pipelines** | Unity's built-in, URP and HDRP; Godot's three renderers (believed) | One pipeline; tiers are settings; the no-bindless fallback is the only divergence | **CI:** golden scenes on every tier |
| **Pop-in and bald distant land** | Common in open-world and procedural games (believed) | Aggregate-first layers; coarse set always resident; predicted refinement | **Test:** max-speed flythrough with zero "missing data" frames and a cap on screen-error spikes |
| **Traversal hitches from blocking loads** | Epic treats traversal stutter as a separate problem from shader compiles (verified) | Async providers, budgeted uploads, no blocking waits in `render()` in realtime mode | **Test:** p99 and worst frame during fast traversal; debug assertion on any blocking wait in realtime mode |
| **Out-of-memory crashes when VRAM is overcommitted** | Common on PC (believed) | Pools with host budgets; degrade, don't fail | **Test:** run reference scenes with budgets cut to 50% and 25% |
| **TAA as a crutch (blur, ghosting)** | Widely criticized (believed) | Every effect must be stable without temporal history (deterministic mode requires it); TAA improves, never rescues | **Golden tests** in deterministic mode; a moving-object ghosting test |
| **Unbounded material graphs** | Node-graph materials with very high instruction counts (believed) | No node editor; bounded layer stack | **CI:** per-shader cost report (register and instruction counts where the toolchain exposes them; tool to find) |
| **Constant API churn** | Bevy: ~15–20k lines changed per ~4-month release (from our review) | Unpublished until ready; then semver, a small stable core, and experimental features labelled | **CI after 1.0:** `cargo-semver-checks` (believed suitable) |
| **Non-physical lighting retrofitted later** | Frostbite moved to PBR in 2014 (believed) | Physical units, linear colour and exposure from day one | Reference-renderer comparisons |
| **Non-deterministic output** | Most engines (believed) | Explicit time and seeds | **Test:** bit-exact repeat per backend |
| **Separate LOD rules per system** (terrain, foliage, meshes each with their own distances) | Common (believed) | One error metric, one budget | Transition tests per layer |
| **Unhandled device loss** | Common (believed) | Retained CPU scene as source of truth; `recover()` | **Test:** forced device loss mid-flythrough |
| **Not knowing why a frame was slow** | Common (believed) | `FrameReport` with timers per pass and a degradation list; debug views | **CI:** every budgeted pass has a timer; performance tracked per commit |

Rust has no garbage collector, so GC hitches don't apply.

## 6. Subsystem status

| Subsystem | Status | Where |
|---|---|---|
| GPU seam, crate layering | Designed | 0002, architecture |
| Core types, coordinate spaces, precision | Designed | core-model |
| Frame lifecycle, data lifecycles, guarantees | Designed (this draft) | here |
| Terrain LOD and streaming | Designed at plan level | plan D3/D5, lod-and-detail |
| Aggregate-first layers, providers, observe channel | Designed at brainstorm level, adopted | lod-and-detail, core-model |
| Materials (OpenPBR stack, SSS, fabrics) | Designed | materials |
| Lighting (direct, shadows, atmosphere) | Sketched (Bevy ports mapped) | materials §13 |
| Indirect light (GI), distant shadows | **Open** | lod-and-detail §10 |
| Virtual geometry | Sketched | lod-and-detail §7 |
| Animation input | Sketched | lod-and-detail §8, here §2.2 |
| Batched views, external outputs | Sketched | core-model §5, here §2.3 |
| Opaque path (visibility buffer / deferred / forward+) | **Open**, leaning visibility buffer | core-model §11 |
| Water and ocean | Not designed | |
| Clouds | Not designed | |
| Particles / VFX | Not designed | |
| Decals | Not designed | |
| Transparency and order-independent transparency | Not designed | |
| UI composition (game UI over or inside the 3D frame) | Not designed | |
| HDR display output and tonemapping choice | Not designed | |
| Asset cooking pipeline (cluster DAG build, KTX2, impostors, LUTs, manifest) | Not designed | |
| Debug views (LOD, residency, overdraw, cluster, light complexity) | Not designed | |
| Hair and fur strands | Not designed | |
| **Game queries** (height, normal and surface material at a point; raycasts), matching the finest terrain level regardless of render LOD, for physics and footsteps | Not designed; **foundation F13** | plan §4.1 |
| Physics, input, audio, UI, networking | Not designed; optional "beyond rendering" track | plan §4.3 |
| Bevy bridge | Not designed; priority 3 (the first game isn't on Bevy) | |
| Python bindings | Planned (feature priority 2) | plan §4.2 |

## 7. Open decisions

1. Opaque path (visibility buffer favoured).
2. GI and distant-shadow approach.
3. High-tier layering method (parity error and frame cost).
4. Frames in flight default (2 proposed).
5. ~~Sector size for `GpuPos`~~ **Answered** by [0004](../decisions/0004-precision.md): no sectors; 64-bit fixed point with 8192 m units and 1.9 µm steps.
6. Which subsystems from §6 are needed for the first recreation target (autumn ridges): at least clouds and the display transform.

## Sources

- Epic, [Game engines and shader stuttering: Unreal Engine's solution to the problem](https://www.unrealengine.com/en-US/tech-blog/game-engines-and-shader-stuttering-unreal-engines-solution-to-the-problem); [PSO precaching docs](https://dev.epicgames.com/documentation/unreal-engine/pso-precaching-for-unreal-engine?lang=en-US)
- Godot, [Reducing stutter from shader (pipeline) compilations](https://docs.godotengine.org/en/stable/tutorials/performance/pipeline_compilations.html)
- Unity, [Shader variant stripping](https://docs.unity3d.com/Manual/shader-variant-stripping.html); [Stripping scriptable shader variants](https://unity.com/blog/engine-platform/stripping-scriptable-shader-variants)
- Epic, [Large World Coordinates in Unreal Engine 5](https://dev.epicgames.com/documentation/unreal-engine/large-world-coordinates-in-unreal-engine-5); [LWC rendering](https://dev.epicgames.com/documentation/en-us/unreal-engine/large-world-coordinates-rendering-in-unreal-engine-5)
- Local source review: Bevy 0.20.1 (see [research/2026-12-frameworks.md](../research/2026-12-frameworks.md))
