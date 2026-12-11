# Research: frameworks and foundations, December 2026

Findings from four research passes on 2026-12-10. They back [../build-vs-framework.md](../build-vs-framework.md).

- **Verified** means a primary source or the source code itself was read. **Believed** means it is unconfirmed.
- The Bevy findings come from reading Bevy's source at tag `v0.20.1` (commit a0577b5). Nothing was built or run.

## 1. Bevy 0.20.1: adaptability, from the source code

**Verdict.**
- For a normal single game camera, Bevy adapts well.
- Three of our requirements cut against its design:
  - batched rendering of 1,000+ views;
  - camera-relative precision per view;
  - a persistent pipeline cache (a small patch).
- Multiple queues, the console backend route and zero-copy interop are wgpu limits. Any renderer built on wgpu, including ours, has the same limits.
- The ongoing cost is churn. Each minor release rewrites about 15–20k lines of the rendering crates, roughly every four months.

### Ratings

Each requirement is rated by how much work it takes in Bevy, from least to most:
- **config**: a setting;
- **plugin**: our own plugin, no changes to Bevy;
- **fork-small**: local patches to Bevy;
- **fork-deep**: rewriting Bevy's rendering internals;
- **impossible-ish**: fights Bevy's design.

| Requirement | How Bevy does it | Rating | Evidence |
|---|---|---|---|
| Embedding as a library | **Loop:** the host can call `App::update()` with winit disabled. **Assets:** a custom `AssetReader` per source. **Threads:** pool sizes and spawn hooks are configurable, but Bevy still spawns its own threads. **Dependencies:** `bevy_render` requires `bevy_app`, `bevy_ecs`, `bevy_window` and `bevy_asset`. **C API:** none. | plugin (fork-small for host-owned threads) | `examples/app/externally_driven_headless_renderer.rs`; `bevy_app/src/task_pool_plugin.rs:45-58`; `bevy_render/src/pipelined_rendering.rs:181`; `bevy_asset/src/io/mod.rs:195` |
| Console backend | Everything goes through wgpu. An external device can be passed in with `RenderCreation::Manual`. A console backend would be a full wgpu custom backend (`Instance::from_custom`) that receives WGSL. | plugin for us; a very large job for the console developer | `bevy_render/src/settings.rs:167,222`; `pipeline_cache.rs:145` |
| Planet-scale precision | f32 throughout. Mesh transforms reach the GPU as absolute f32 world coordinates. | plugin for one shared floating origin (`big_space`); **fork-deep** for camera-relative per view | `bevy_pbr/src/render/mesh.rs:578-580` |
| Terrain LOD and streaming | Custom phase items, render commands and specialized mesh pipelines work. Patches stored as Bevy `Mesh`es get GPU preprocessing, culling and multi-draw indirect. | plugin | `examples/shader_advanced/*`; `bevy_render/src/batching/gpu_preprocessing.rs` |
| Atmosphere from orbit | Hillaire 2020. A `Raymarched` mode is documented for "planets seen from orbit", and it handles a camera outside the atmosphere. | config | `bevy_pbr/src/atmosphere/{mod.rs,resources.rs,functions.wesl:373-399}` |
| Batched views (1,000+) | Each camera runs its whole schedule one after another, with per-view culling, uniforms, bind groups and phases. Multiview is hard-coded off. There is one render world. | **fork-deep** (or bypass Bevy's views) | `bevy_core_pipeline/src/schedule.rs:136-240`; `bevy_camera/src/visibility/mod.rs:777` |
| Determinism | Manual time steps and synchronous pipeline compilation work. Temporal effects are opt-in. Noise is seeded from the frame count. | config | `bevy_time/src/lib.rs:114-128` |
| Persistent pipeline cache | **In memory only.** Every pipeline is created with `cache: None`, so nothing persists across runs. | fork-small (and wgpu's cache only works on Vulkan) | `pipeline_cache.rs:647,709,847` |
| Multiple queues / async compute | One render queue. | impossible-ish (a wgpu limit) | `bevy_render/src/renderer/mod.rs:82-106` |
| Churn | 0.19 (2026-06-19) → 0.20 (2026-10-08): 75 migration entries. The render, pbr and core_pipeline crates: 133 files, +11,267 / −5,915 lines. | — | migration guides |

**How deep wgpu goes:**
- wgpu types appear in 53 of 71 files in `bevy_render`, 36 of 58 in `bevy_pbr` and 13 of 28 in `bevy_core_pipeline`.
- `render_resource` re-exports about 90 wgpu types.
- wgpu is Bevy's only hardware layer; Bevy has no abstraction of its own beneath it.
- Solari calls the Vulkan and D3D12 HAL directly, so it would not run on a custom backend.

**Large-world crate:** `big_space` 0.13.0 supports Bevy 0.19. There is only a release candidate for 0.20. It re-centres everything on one shared origin, which suits one camera, not many views spread around a planet.

**Production-ready features:**
- PBR (forward and deferred), clearcoat, anisotropy, transmission
- cascaded, point and spot shadows (several filter types), contact shadows
- FXAA, SMAA, TAA, CAS
- SSAO, SSR, volumetric fog, atmosphere
- bloom, tonemapping, auto exposure, depth of field, motion blur
- order-independent transparency, decals, light probes, bindless materials

**Experimental:**
- meshlet virtual geometry
- Solari ray tracing (Vulkan and D3D12 only)
- PCSS soft shadows
- depth-pyramid generation

**Restricted:**
- DLSS: Vulkan backend on NVIDIA only.
- Mesh shaders: new in 0.20, "for advanced users".

**Size of the rendering stack** (raw `wc -l`):

| Crate | Rust | Shader |
|---|---|---|
| `bevy_render` | 37,678 | 1,427 |
| `bevy_pbr` (includes meshlets) | 40,959 | 15,323 |
| `bevy_core_pipeline` | 7,851 | 1,939 |
| `bevy_anti_alias` | 2,909 | 1,651 |
| `bevy_post_process` | 4,252 | 1,066 |
| `bevy_solari` | 4,995 | 2,509 |
| **Total** | **≈ 98.6k** | **≈ 23.9k** |

The supporting crates (camera, light, mesh, image, material, shader, extract) add about 35k more lines.

**License:** MIT OR Apache-2.0. Notices that must be kept when borrowing:
- Bruneton atmosphere functions (BSD-style)
- SMAA (Jimenez et al.)
- AMD contrast-adaptive sharpening
- Playdead TAA functions (MIT)
- Stachowiak's SSR raymarch

## 2. Unreal Engine 5, Diligent, Falcor

### Unreal Engine 5: fails

**License.** Engine-derived code stays under Epic's EULA and cannot be MIT or Apache. Every game that ships with it is an Epic licensee owing 5% royalties past $1M.
- Verified from a copy of the pre-5.9 EULA.
- UE 5.9 shipped today (2026-12-10) with a new EULA. Coverage says source forks may now be shared publicly, but the engine code still stays under Epic's terms. That part is **believed**: Epic's pages refused automated access, so someone should read the 5.9 EULA text directly.

**Other problems:**
- The engine owns its loop, threads and memory (believed).
- No maintained Rust bindings exist.
- On Mac, Nanite and virtual shadow maps are beta, and hardware ray tracing is experimental.

### Diligent: fails as shipped

- The Metal backend is commercial-only. Verified: README footnote and backend readme.
- On a Mac, the Apache-2.0 version reaches the GPU only through MoltenVK or OpenGL.
- One maintainer accounts for about 94% of DiligentCore commits.
- The last tagged release was 2024-09.
- No public statement on consoles.

### Falcor: fails

- No macOS. It is Windows-first, with Linux experimental, and needs a DXR-class GPU.
- NVIDIA states it is for "research and prototype projects".
- The core is BSD-3, but the bundled RTX SDKs are proprietary.

**What they're still good for:** design references. Unreal for large-world and streaming design. Diligent for RHI design. Falcor for algorithms (ReSTIR) and as an offline ground truth on a Windows NVIDIA machine.

## 3. Other candidates

### C++ engines and libraries

| Candidate | License | Metal | Fit |
|---|---|---|---|
| The Forge | Apache-2.0 for PC only. Metal, Vulkan and consoles are commercial since 1.64 (2026-08). | Commercial | Out |
| bgfx | BSD-2 | Yes | No bindless, mesh shaders, ray tracing or separate queues; one maintainer |
| SDL3 GPU | Zlib | Yes | Best public console story, but "not for cutting-edge features" |
| NVRHI | MIT | **No** | Best RHI design reference |
| Filament | Apache-2.0 | Yes | No D3D12; mobile-first PBR |

### Rust engines and renderers

| Candidate | Fit |
|---|---|
| Fyrox | OpenGL renderer; wgpu work is a draft; one maintainer |
| rend3 | Archived |
| re_renderer | Lean wgpu visualization renderer; useful to read |
| renderling | GPU-driven, rust-gpu shaders; alpha |

## 4. Candidate crates (crates.io, checked 2026-12-10)

| Crate | Version | License | Last update | Note |
|---|---|---|---|---|
| wgpu | 31.0.1 | MIT/Apache | 2026-12-05 | |
| objc2-metal | 0.3.2 | Zlib/Apache/MIT | 2025-10 | Includes the Metal 4 types |
| ash | 0.38.0 (Vulkan 1.3.281) | MIT/Apache | **2024-04** | Stale release; newer Vulkan needs the git version |
| windows | 0.101.0 | MIT/Apache | 2026-11 | |
| gpu-allocator | 0.28.0 | MIT/Apache | 2025-09 | Metal support **to verify** |
| shader-slang | 0.1.0 | MIT/Apache | 2025-07 | Thin bindings. Alternative: run the `slangc` tool offline |
| hassle-rs (DXC) | 0.12.0 | MIT | 2025-06 | |
| meshopt | 0.7.0 | MIT/Apache | 2026-10 | |
| glam | 0.34.3 | MIT/Apache | 2026-11 | Has f64 types |
| tracy-client | 0.19.1 | MIT/Apache | 2026-11 | |
| profiling | 1.0.18 | MIT/Apache | 2026-05 | |
| egui | 0.38.0 | MIT/Apache | 2026-12 | |
| winit | 0.30.13 | Apache-2.0 | 2026-12 | Desktop helper only |
| raw-window-handle | 0.6.2 | MIT/Apache/Zlib | 2024-05 | |
| zarrs | 0.23.14 | MIT/Apache | 2026-08 | Reads simulator world files |
| gltf | 1.4.1 | MIT/Apache | 2024-05 | |
| ktx2 | 0.5.0 | Apache-2.0 | 2026-04 | |
| basis-universal | 0.3.1 | MIT/Apache | **2023-11** | Stale |
| nv-flip | 0.1.2 | MIT/Apache/Zlib | **2023-07** | Stale; the FLIP image metric |
| pyo3 | 0.30.1 | MIT/Apache | 2026-10 | |
| dlpark | 0.11.3 | Apache-2.0 | 2026-11 | DLPack for Rust |

## Sources

### Bevy
- Source at tag v0.20.1: https://github.com/bevyengine/bevy/tree/v0.20.1
- Migration guides: https://bevy.org/learn/migration-guides/0-19-to-0-20/ · https://bevy.org/learn/migration-guides/0-18-to-0-19/
- Release notes: https://bevy.org/news/bevy-0-20/ · https://bevy.org/news/bevy-0-15/
- Console support issue: https://github.com/bevyengine/bevy/issues/8161
- `big_space`: https://crates.io/crates/big_space

### Unreal
- Pre-5.9 EULA copy: https://store.steampowered.com/eula/3855380_eula_0
- 5.9 EULA coverage: https://www.gaming.net/unreal-engine-5-9-eula-opens-source-sharing-and-expands-seat-free-use/ · https://indietooling.com/posts/unreal-5-9-eula-source
- macOS requirements: https://dev.epicgames.com/documentation/unreal-engine/macos-development-requirements-for-unreal-engine
- Large World Coordinates: https://dev.epicgames.com/documentation/en-us/unreal-engine/large-world-coordinates-in-unreal-engine-5

### Diligent
- https://github.com/DiligentGraphics/DiligentEngine
- Metal backend: https://github.com/DiligentGraphics/DiligentCore/tree/master/Graphics/GraphicsEngineMetal

### Falcor
- https://github.com/NVIDIAGameWorks/Falcor
- DLSS license: https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt

### Other candidates
- The Forge: https://codeberg.org/The-Forge/The-Forge
- bgfx: https://github.com/bkaradzic/bgfx
- SDL3 GPU: https://wiki.libsdl.org/SDL3/CategoryGPU
- NVRHI: https://github.com/NVIDIA-RTX/NVRHI
- Filament: https://github.com/google/filament
- Fyrox: https://github.com/FyroxEngine/Fyrox
- renderling: https://github.com/schell/renderling
- re_renderer: https://github.com/rerun-io/rerun/tree/main/crates/ui_tools/re_renderer

### Crates
- crates.io API, `https://crates.io/api/v1/crates/<name>`, queried 2026-12-10.
