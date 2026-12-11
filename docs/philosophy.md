# Renderer — Development philosophy

Status: **draft 2.** Nothing is built. This document says how we work and what we hold ourselves to. The architecture plan is drafted separately.

The renderer will be used to ship real games by people other than us. One of its first users plans a No Man's Sky–like game in Rust, and will port it to consoles himself. Once it is public, people will use it for things we haven't thought of, so it is built as a general foundation, not around one game.

It will also run headless inside RL and robotics training loops, and as the inspection tool for the simulator. A bug here becomes a crash on a player's machine or a silent error in someone's training data. That is the bar.

It stays unpublished until we decide it is ready. Until then nobody depends on it, so we can change or break anything.

We also want to move fast and find better techniques than the ones everyone already uses. Those two goals don't conflict if we keep them in separate places, and that is most of what this document is about.

## 1. What "production quality" means here

These are concrete, testable properties, not a mood.

1. **Frame time holds.** Every pass has a time budget per hardware tier. We judge the 99th-percentile frame and the worst hitch, not the average.
2. **No compile stutter.** Every shader and pipeline that a scene can need is known ahead of time and compiled or cached before it's used. Compiling a pipeline on demand during gameplay counts as a bug.
3. **Streaming never blocks a frame.** Missing data is drawn at a coarser level of detail until the finer one arrives. The frame doesn't wait for I/O or for the simulator.
4. **Fixed memory.** CPU and GPU memory run inside budgets the host sets. Under pressure the renderer drops detail; it does not run out of memory or crash. Many target machines have fixed memory and no swap.
5. **No panics in shipping paths.** Errors are values. GPU device loss, a failed allocation or bad input data are handled and reported.
6. **Host lifecycle events are handled.** Suspend and resume, display mode changes, HDR on/off, resolution and refresh-rate changes. The renderer responds promptly whenever the host asks.
7. **Reproducible output.** The same inputs on the same backend give the same image. Regression tests and RL datasets both depend on this.
8. **Usable by strangers.** Documented public API, examples, clear errors, and a semantic-versioning policy from 1.0 onward.

## 2. Two speeds: the lab and the core

**`lab/`** is for experiments. There is no quality bar: any hack, any dependency, any shortcut. Each experiment starts with a question ("Can we stream planet terrain from orbit to 1 m without visible pops at 60 fps on our low-tier machine?") and ends with a short written result, even a negative one. Experiments are time-boxed and may be deleted. Their results are kept.

**The core crates** are production code. Code moves from the lab into the core only when **all** of these hold:

- it has unit tests, plus image regression tests where it draws anything;
- its cost has been measured against the budget on the reference scenes, on every public backend;
- its quality has been measured against the reference renderer (§3);
- it makes no per-frame heap allocations in steady state, and it respects the memory budget;
- it uses only host-provided services (§4) and passes the dependency policy (§8);
- it has API docs and at least one example;
- a decision record (§9) explains why this approach and not the alternatives.

"Move fast" applies to finding out what to build. It never lowers the bar for what goes into the core.

## 3. Quality is measured, not eyeballed

- **A reference renderer is the ground truth.** This mirrors the simulator's rule that every module has a CPU reference path. The reference is slow, simple and physically correct: a path tracer, and spectral where that matters (atmospheres, remote sensing). Every fast technique (atmosphere lookup tables, terrain shading, level-of-detail transitions, clouds, water) is compared against it on the same scene with a perceptual image metric. "Looks good" isn't evidence; "within X of the reference at Y ms" is.
- **Golden images per backend.** Reference scenes are rendered in CI and compared with a tolerance. A change that alters output on purpose updates the goldens in the same commit, with a reason.
- **Performance is tracked like correctness.** GPU timers per pass, CPU time per system, memory per pool, recorded on the reference scenes. A regression past budget blocks promotion.
- **Streaming has its own metrics:** time to full detail after a camera jump, how visible LOD pops are, I/O bandwidth, and the worst-case frame during heavy streaming.
- **How new ideas earn their place:** hypothesis → prototype in the lab → measure against the reference and the budget → decide → record. A new technique replaces an old one when it wins on those measurements.

## 4. The host owns the platform

The renderer is a library, not a framework. The game or application that embeds it (the "host") owns:

- the window, surface and presentation;
- the main loop and frame pacing;
- threads and the job system: the renderer submits work through a host-provided interface instead of spawning its own threads;
- memory allocation, CPU and, where the platform allows, GPU heaps;
- file and asset I/O, which some platforms do through their own APIs;
- time, logging and crash reporting;
- input, audio and everything else that isn't drawing.

Desktop conveniences (a default window, a thread pool, file loading) live in separate optional crates so the core never assumes them. This is what lets a host on any platform handle its own platform APIs and still use the renderer.

## 5. Backends: public and private

- The renderer talks to the GPU through **wgpu**, and we maintain no GPU backends of our own ([decision 0001](decisions/0001-wgpu-only.md)).
- **Public backends** are wgpu's: Metal, Vulkan, D3D12, OpenGL, WebGPU. Everything must work on Metal from the start, because development happens on a Mac.
- **Consoles are not our work at all.** We don't design for, test on or spend time on consoles. The renderer accepts host-supplied wgpu handles (needed anyway for Bevy and other embedders). Whoever ports it to a console does that work, and if the engine needs changes for it, those come back as ordinary pull requests.
- **Capability tiers.** Features query what the hardware supports (ray tracing, mesh shaders, bindless resources, async compute) and provide fallbacks. Tiers are defined by hardware we can actually test: a **low** tier (a modest integrated GPU, machine to be chosen), **mid** (the M3 Max we develop on) and **high** (RTX 4090/5090). Scalability is a design goal in its own right, because users will run this on everything.

## 6. Versatile by layers

Each layer is usable without the ones above it, so users can enter at whatever level they need and replace what they don't like. The levels, from standalone libraries up to ready apps, and the CI rule that keeps them honest, are in [architecture.md §4](architecture.md#4-levels-of-modularity).

What each use case (from [../../docs/approach.md](../../docs/approach.md) §1.1) needs from the renderer:

| Use case | Renderer needs |
|---|---|
| No Man's Sky–like game | Seamless orbit-to-surface streaming, planet-scale precision (f64 world positions, camera-relative on the GPU), atmospheres, oceans, many planets. |
| Minecraft-like voxel game | Fast voxel meshing and re-meshing after edits, chunk streaming in any order. |
| Civilization game with mining | Large terrain with very many instances, strategic map views, cutaway or subsurface views. |
| RL and robot training | Headless and offscreen; many environments and cameras batched per GPU; RGB, depth, normals, segmentation and material IDs; deterministic; high throughput; Python access. |
| Remote sensing, exoplanet observation | Multispectral and non-visible bands, physically based radiometry, disk-averaged views. The spectral reference path serves directly here. |
| Education and simulator inspection | Any simulator field on a globe or map, cross-sections, time-lapse. |
| Worldbuilding tools | Live updates as constraints change, editor-friendly picking and overlays. |
| Strategy / 4X | Tile overlays on the geodesic grid. |

Two use cases put the most pressure on the design, in opposite directions: the shipped game (latency, memory, hitch-free frames) and batched headless sensor rendering (throughput, many views, exact repeatability). The architecture has to serve both from the same core.

## 7. Coupling to the simulator

- The renderer core does **not** depend on `planet-core`. Data enters through renderer-defined provider interfaces: height, material, field and chunk providers that answer asynchronous, prioritized, cancellable requests.
- A separate **adapter crate** maps `planet-core` (today's `World`, later its `WorldQuery` API) onto those interfaces. The simulator's API is still changing, so this boundary also protects the renderer from churn.
- The same interfaces must work with other data sources (plain heightmaps, other generators). That keeps the renderer useful beyond this simulator and keeps the interfaces honest.
- The renderer follows the simulator's conventions: SI units, the planet-centred frame, f64 positions. It converts to camera-relative f32 only on the way to the GPU.
- Streaming flows one way: the renderer asks for what the camera needs, and the provider (possibly the simulator generating on demand) delivers it when it can.

## 8. Engineering rules

- **Explicit, data-oriented, no hidden global state.** Several renderer instances can live in one process (RL needs this).
- **No per-frame heap allocation in steady state.** Measured, not assumed.
- **Errors are values.** No panics in core paths; device-lost recovery is designed in.
- **Shaders:** one source language compiled to every backend (which one is open, §11). Compilation happens offline or at load time with persistent pipeline caches, and the full set of pipelines can be enumerated ahead of time.
- **`unsafe`** is expected at the GPU boundary. Every use is documented and covered by tests; elsewhere it needs a reason.
- **Dependency policy.** Every dependency must:
  - be under a permissive license that allows shipping in closed-source games on any platform (MIT, Apache-2.0, BSD, zlib or similar; no GPL or LGPL);
  - build without assuming OS services the host may not provide, or keep those uses behind host-service interfaces;
  - justify itself. Fewer, well-understood dependencies beat convenience.
- **Experimental features are flagged** and kept out of the stable API until promoted.

## 9. Decisions are written down

Every significant choice gets a short record in `docs/decisions/NNNN-title.md`: the context, the options, the measurements, the decision and its status. Lab experiments link to the records they inform. When a decision is revisited, a new record supersedes the old one instead of rewriting history.

## 10. Honest status

Every module carries a label: **experimental**, **beta** or **production**, with what has been verified on which backends and hardware tiers. The README always says what works, what doesn't, and what is untested.

## 11. Decisions

**Settled:**

- **Rust-first API.** The first game user works in Rust. A C ABI can be added later for other users, layered over the Rust API.
- **Hardware span:** low tier (a modest integrated GPU we can test on) up to an RTX 5090.
- **Development platform:** an Apple M3 Max (Metal 4, hardware ray tracing, mesh shaders). Windows and Linux machines are tested later.
- **No console work.** The game developer ports to consoles himself; engine changes he needs come back as pull requests.
- **Unpublished until ready**, so breaking changes cost nothing for now.

**Open** (the architecture plan carries the research and recommendations):

1. **GPU layer and shaders:** settled: wgpu with WGSL/WESL ([decision 0001](decisions/0001-wgpu-only.md)), with our own `gpu` types as a seam ([0002](decisions/0002-gpu-seam.md)).
2. *(merged into 1)*
3. **License.** Must be permissive so closed-source games on any platform can use it. MIT/Apache-2.0 dual licensing is the Rust norm. It should match the simulator's license, which is also still open.
4. **Where sensor simulation lives.** The simulator excludes instrument models; the renderer is the natural home for multispectral output and simulated sensors, possibly as its own crate.
5. **Repository.** The renderer stays in this repository for now. Whether it moves to its own repository before publishing is open.
