# Renderer

A rendering engine for worlds produced by the companion planetary simulation engine and for other data that fits its interfaces. The target is shipped games, plus headless rendering for research, RL and robotics.

**Status: early prototype.**
- [Explorer](apps/explorer/README.md) is an interactive material sandbox with repeatable offscreen captures.
- [First Light](lab/first-light/README.md) renders a synthetic planet or simulator elevation data in a window or offscreen.
- The [terrain cooker and replay](crates/terrain/README.md) exercise streamed elevation, screen-space LOD, and mixed-resolution stitching on the CPU.
- It runs on [`gpu`](crates/gpu/README.md), our GPU layer over wgpu (foundation F1: built and tested on Metal, not yet promoted; see its README for what is open).
- Positions use [`precision`](crates/precision/README.md): exact fixed-point positions on the GPU and render space per view (foundation F2: built and tested on Metal, not yet promoted; [decision 0004](docs/decisions/0004-precision.md)). Its GPU tests are in [`tools/conformance`](tools/conformance/src/lib.rs); the measurements behind it are in the [precision spike](lab/precision-spike/README.md).
- Time and seeds use [`determinism`](crates/determinism/src/lib.rs) (F5, [decision 0007](docs/decisions/0007-time-and-seeds.md)); passes run through the render graph, [`graph`](crates/graph/src/lib.rs) (F4, [decision 0006](docs/decisions/0006-render-graph.md)); the API a game codes against is [`render-core`](crates/render-core/src/lib.rs), with host services from [`host`](crates/host/src/lib.rs) (F3, [decision 0005](docs/decisions/0005-core-api.md)). All built and tested on Metal, not yet promoted.
- The workspace also has a [bindless experiment](lab/bindless-spike/README.md) and [`tools/check-layers`](tools/check-layers/src/main.rs), which checks the crate levels and the wgpu seam (`cargo run -p check-layers`).
- The lit path is built on those ([decisions 0008](docs/decisions/0008-opaque-path-and-material-contract.md) and [0009](docs/decisions/0009-lit-path-contracts.md)): WESL shader composition and the shading contract in [`shaders`](crates/shaders/src/lib.rs), OpenPBR materials in [`material`](crates/material/src/lib.rs), lights and cascaded shadows in [`lighting`](crates/lighting/src/lib.rs), tonemapping in [`post`](crates/post/src/lib.rs), and forward-lit static meshes in [`mesh`](crates/mesh/src/lib.rs). Tested against CPU mirrors on Metal; no sky or ambient light yet.
- The rest of the core model (culling, LOD, virtual geometry) is partly built or in design: see [docs/plan.md](docs/plan.md) §4.

## Relationship to the simulation engine

- The simulation engine lives in the parent TerrainGeneration project and stays render-free beyond its inspection viewer.
- The renderer has its own Cargo workspace and builds independently.
- The renderer core will not depend on `planet-core`. A separate adapter crate will connect them (see [docs/philosophy.md §7](docs/philosophy.md#7-coupling-to-the-simulator)).

## Documents

- [docs/philosophy.md](docs/philosophy.md): how we build it, what "production quality" means here, and the settled and open decisions.
- [docs/plan.md](docs/plan.md): strategy, week-one target, the foundations-first tracks, the game prototype milestone, and proposed decisions.
- [docs/decisions/](docs/decisions/): decision records, starting with [0001: wgpu is the only GPU layer](docs/decisions/0001-wgpu-only.md) and [0002: the `gpu` seam](docs/decisions/0002-gpu-seam.md) and [0003: the binding model](docs/decisions/0003-binding-model.md) and [0004: precision](docs/decisions/0004-precision.md), [0005: core API](docs/decisions/0005-core-api.md), [0006: render graph](docs/decisions/0006-render-graph.md), [0007: time and seeds](docs/decisions/0007-time-and-seeds.md), [0008: opaque path and material contract](docs/decisions/0008-opaque-path-and-material-contract.md) and [0009: the lit path's contracts](docs/decisions/0009-lit-path-contracts.md).
- [docs/architecture.md](docs/architecture.md): how the renderer works, and the libraries it uses.
- [docs/design/system.md](docs/design/system.md): **start here.** How the renderer is used, how a frame works, guarantees, the mistakes of other engines we avoid, and the status of every subsystem.
- [docs/design/core-model.md](docs/design/core-model.md): core types, coordinate spaces, the scene model, the frame and extension points.
- [docs/design/materials.md](docs/design/materials.md): the material system (OpenPBR layering, subsurface, fabrics), terrain materials, and lighting ported from Bevy.
- [docs/design/lod-and-detail.md](docs/design/lod-and-detail.md): brainstorm on LOD, progressive detail, animation, materials, lighting and optimization.
- `reference-images/`: local photos used as quality targets and excluded from Git.
- [docs/build-vs-framework.md](docs/build-vs-framework.md): build from scratch or on a framework, with every candidate weighed.
- [research/](research/): categorized rendering references, lab exercises, and the integration tracker.
- [docs/research/2026-12-survey.md](docs/research/2026-12-survey.md): research on GPU layers, terrain, streaming and batched rendering, with sources.
- [docs/research/2026-12-frameworks.md](docs/research/2026-12-frameworks.md): research on frameworks (Bevy source review, Unreal, Diligent, Falcor and others) and candidate crates.

## Platform note

We maintain no GPU backends and spend no time on consoles. The renderer runs on wgpu and accepts host-supplied wgpu handles. Anyone porting to another platform does that work themselves and sends changes back as pull requests ([docs/philosophy.md §5](docs/philosophy.md#5-backends-public-and-private)).
