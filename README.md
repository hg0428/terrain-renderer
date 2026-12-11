# Renderer

A rendering engine for worlds produced by the companion planetary simulation engine and for other data that fits its interfaces. The target is shipped games, plus headless rendering for research, RL and robotics.

**Status: early prototype.**
- [First Light](lab/first-light/README.md) renders a synthetic planet or simulator elevation data in a window or offscreen.
- It runs on [`gpu`](crates/gpu/README.md), our GPU layer over wgpu (foundation F1: built and tested on Metal, not yet promoted; see its README for what is open).
- The workspace also has a [bindless experiment](lab/bindless-spike/README.md) and [`tools/check-layers`](tools/check-layers/src/main.rs), which checks the crate levels and the wgpu seam (`cargo run -p check-layers`).
- The core model and material system are still in design.

## Relationship to the simulation engine

- The simulation engine lives in the parent TerrainGeneration project and stays render-free beyond its inspection viewer.
- The renderer has its own Cargo workspace and builds independently.
- The renderer core will not depend on `planet-core`. A separate adapter crate will connect them (see [docs/philosophy.md §7](docs/philosophy.md#7-coupling-to-the-simulator)).

## Documents

- [docs/philosophy.md](docs/philosophy.md): how we build it, what "production quality" means here, and the settled and open decisions.
- [docs/plan.md](docs/plan.md): strategy, week-one target, the foundations-first tracks, the game prototype milestone, and proposed decisions.
- [docs/decisions/](docs/decisions/): decision records, starting with [0001: wgpu is the only GPU layer](docs/decisions/0001-wgpu-only.md) and [0002: the `gpu` seam](docs/decisions/0002-gpu-seam.md) and [0003: the binding model](docs/decisions/0003-binding-model.md).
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
