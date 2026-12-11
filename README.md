# Renderer

A real-time rendering engine for planet-scale worlds, built as a library that games embed. The goal is images that are hard to tell from photographs, at a playable frame rate.

**Status: early prototype, not usable for a game yet.** What is on screen, what is being replaced and what hasn't been started are in [docs/plan.md §1](docs/plan.md#1-where-we-are). That file is the plan and the only status register.

## Start here

- [docs/philosophy.md](docs/philosophy.md): how we work. The picture and the frame time are the evidence.
- [docs/plan.md](docs/plan.md): the slices, when each core part is built, and every known problem with where it is handled.
- [docs/foundations.md](docs/foundations.md): the design of the core, and the measurements it rests on.
- [CLAUDE.md](CLAUDE.md): the working rules every session follows.
- [docs/architecture.md](docs/architecture.md): how the code is laid out and how a frame runs today.
- [docs/plans/snow-panorama.md](docs/plans/snow-panorama.md): the current slice.

## Run it

- [apps/explorer](apps/explorer/README.md): fly a planet, or view materials, in a window or as repeatable offscreen captures.
- [crates/terrain](crates/terrain/README.md): cook elevation data into streamed tiles.
- `./check.sh`: builds, runs the tests, and checks the crate layering.

Only Metal on an Apple M3 Max is tested. Vulkan and D3D12 are untested.

## Other documents

- Each crate's README says how that crate works now and what it lacks.
- [docs/decisions/](docs/decisions/README.md): the few choices that are costly to reverse.
- [docs/design/](docs/design/): one-page sketches of things not built yet.
- [docs/build-vs-framework.md](docs/build-vs-framework.md): why this is not built on an existing engine.
- [research/](research/) and [docs/research/](docs/research/): reference notes. They are not commitments.
- `reference-images/`: photographs that show what real looks like. Slices build scenes of the same kind and are judged beside them; they are not copied (local only, not in Git).

## Relationship to the simulation engine

The simulation engine lives in the parent project and stays render-free. The renderer has its own Cargo workspace and does not depend on `planet-core`; a separate adapter crate will connect them.

## Platforms

The renderer runs on wgpu and maintains no GPU backends of its own ([decision 0001](docs/decisions/0001-wgpu-only.md)). It accepts host-supplied wgpu handles. Console ports are the porter's work.
