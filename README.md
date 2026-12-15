# Terrain Renderer

An experimental Rust and wgpu renderer for planet-scale terrain. Explorer is the interactive viewer and offscreen capture tool. It streams terrain from a cube-sphere tile cache and uses camera-relative rendering for views from orbit to ground level.

**Unfinished and discontinued.** This repository preserves the last research snapshot.

![Snow-covered limestone ridgeline rendered in Explorer](docs/images/limestone-ridge.png)

*Explorer's limestone ridge and ledge scenes, rendered on Apple M3 Max (Metal) with a 128 MiB terrain mesh budget. Both use authored relief over TINITALY 1.1 elevation data by S. Tarquini, I. Isola, M. Favalli, and A. Battistini, published by INGV under CC BY 4.0.* [Ledge close-up](docs/images/limestone-ledge.png) · [Scene recipe](apps/explorer/README.md#limestone-ledge-and-ridge) · [Survey and attribution](https://doi.org/10.13127/tinitaly/1.1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Quickstart

From the repository root, with a recent Rust toolchain and a compatible GPU, render the built-in material scene:

```sh
cargo run --locked -p explorer --bin explorer -- \
  --shot target/explorer-captures/material-sandbox.png --width 1280 --height 720
```

Explorer saves a PNG and a `.capture.json` file with camera, lighting, platform, and frame diagnostics. Run the same binary with no arguments for the interactive viewer. The default scene uses built-in geometry and materials. [Example capture](docs/images/material-sandbox.png) · [Explorer controls and capture recipes](apps/explorer/README.md)

## What the prototype covers

- **Terrain.** The cooker builds streamed elevation tiles. Explorer selects terrain detail by screen-space error and can render cooked surfaces with procedural limestone and layered snow. Detail changes can pop during flight. The alpine recipes call for separately prepared terrain and snow data. [Terrain assets](crates/terrain/README.md)
- **Light and materials.** The real-time path includes atmospheric scattering, virtual shadow maps, local lights, and procedural materials. The reference path tracer shares material and lighting code and requires hardware ray queries. [Lighting](crates/lighting/README.md) · [Reference tracer](crates/trace/README.md)
- **Platform and scope.** Development measurements were made on Apple M3 Max with Metal. Vulkan and D3D12 remain unverified. The architecture and plans record the intended game integration and the gaps left in the prototype. [Architecture](docs/architecture.md) · [Development status](docs/plan.md) · [Research experiments](research/README.md)

## Verification

The material scene in the quickstart reproduced its PNG on macOS 27.2.1 with Rust 1.98, Apple M3 Max, and Metal. The workspace built and the crate-layering check passed. The workspace suite reported 554 passing, four failing, and six ignored tests. Failures covered relief filtering at distance, snow detail across scales, the grazing-angle rectangular-light comparison against the path tracer, and twilight fog brightness. `./check.sh` stopped at the failing test stage.

## Companion simulation

[Terrain Generation](https://github.com/hg0428/terrain-generation) produces planetary elevation and geology. The renderer builds as its own Cargo workspace. Its [terrain cooker](crates/terrain/README.md) turns the simulator's 16-bit elevation PNG and accompanying JSON sidecar into tiles for Explorer. This handoff was exercised with the simulator's Earth-like showcase, where the orbital preview showed visible banding.

## Development credits

The renderer work was done by **Fable 5.2** and **Astra 6.3**, with assistance from **Opus 5.5**, **Gemini 4 Neon**, **Grok 4.7**, **Kimi K3**, **Sonnet 5.5**, and **GPT 6.2 Sol**.

## License

Original project material is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE).

Third-party material uses the terms recorded in [THIRD_PARTY.md](THIRD_PARTY.md) and in the relevant files and data attributions.
