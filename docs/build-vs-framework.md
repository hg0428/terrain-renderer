# Build from scratch or start from a framework?

Status: **analysis for decision D1** in [plan.md](plan.md), revision 2. **§6's backend order is superseded by [decision 0001](decisions/0001-wgpu-only.md): wgpu is the only GPU layer, and we maintain no backends.** The rest of the analysis still stands, with one change: Bevy's console disadvantage disappears, since both would reach consoles through a wgpu fork. Revision 2 adds a source-level review of Bevy, a check of Unreal, Diligent and Falcor, and the effort / quality / efficiency map.

The evidence, with file paths and links, is in [research/2026-12-frameworks.md](research/2026-12-frameworks.md) and [research/2026-12-survey.md](research/2026-12-survey.md). *Believed* marks anything unverified. Nothing here has been measured on our hardware.

## 1. Summary

1. **No existing foundation passes all of our must-have criteria.**
   - Unreal, Diligent and Falcor fail on license or platform, checked against primary sources on 2026-12-10.
   - Bevy is the one legitimate contender.
2. **Bevy adapts well to a single game camera, and poorly to what makes this project different.**
   - Batched rendering of 1,000+ views and camera-relative precision per view would each need deep forks of its renderer.
   - Every release rewrites about 15–20k lines of its rendering crates, roughly every four months.
   - If the only goal were the friend's game, Bevy would be a strong choice. The versatility requirements are what tip the decision.
3. **The pain of reaching high-fidelity graphics is real, and we avoid most of it by borrowing rather than adopting.**
   - Bevy's shading work is MIT/Apache, about 24k lines of shaders plus the techniques around them.
   - We port it, with credit, onto an architecture designed for our requirements.
   - That turns research cost into porting cost.
4. **Recommendation: our own architecture, Bevy's proven shading ported in, and a Bevy integration crate so Bevy users can use the renderer.** The backend order is discussed in §6.

## 2. Responding to the other recommendation (Bevy, Diligent, Unreal, Falcor)

We haven't seen that research, so this checks only its conclusions against today's primary sources.

| Pick | Result | Hard constraint it fails |
|---|---|---|
| **Bevy** | Legitimate contender (§3) | None outright. Partial on embedding; deep forks needed for batched views and per-view precision. |
| **Diligent** | Out | Its **Metal backend is commercial-only** (README footnote and backend readme). The open version reaches a Mac only through MoltenVK or OpenGL. It is C++, with one maintainer behind about 94% of commits. |
| **Unreal** | Out | **License.** Engine-derived code stays under Epic's EULA, so it can't be published as MIT/Apache, and every downstream game owes Epic royalties. It also owns its loop, threads and memory, and has no maintained Rust bindings. UE 5.9 shipped today with a new EULA. Coverage says forks may now be shared, but engine code still stays under Epic's terms (believed; Epic's site refused automated reading). |
| **Falcor** | Out | **No macOS.** NVIDIA describes it as for "research and prototype projects". Its RTX components are proprietary. |

Its core argument, that building high-fidelity graphics ourselves is painful, is correct, and the plan addresses it in §5 and §6.

## 3. Could we adapt Bevy without difficulty?

These ratings come from reading Bevy 0.20.1's source. Each requirement is rated by how much work it takes in Bevy, from least to most:
- **config**: a setting;
- **plugin**: our own code, no changes to Bevy;
- **fork-small**: local patches;
- **fork-deep**: rewriting Bevy's rendering internals;
- **impossible-ish**: fights Bevy's design.

| Requirement | Rating | Why |
|---|---|---|
| Atmosphere seen from orbit | config | Already supported (Hillaire 2020, a `Raymarched` mode for planets seen from orbit) |
| Deterministic stepping | config | Manual time steps, synchronous pipeline compilation, temporal effects are opt-in |
| Terrain LOD as custom geometry | plugin | Custom phases and pipelines work, and Bevy's GPU culling and indirect drawing apply to its own meshes |
| Embedding (host drives the loop) | plugin / fork-small | The host can call `App::update()`. But every host must adopt Bevy's app and ECS, Bevy spawns its own threads, and there is no C API. |
| Persistent pipeline cache | fork-small | In memory only today. wgpu's persistent cache works only on Vulkan. |
| One shared floating origin | plugin | `big_space`, which has no stable 0.20 release yet |
| **Camera-relative precision per view** | **fork-deep** | Mesh transforms reach the GPU as absolute f32 world coordinates, and lighting works in world space |
| **Batched views, 1,000+ per step** | **fork-deep** | Each camera runs the whole schedule one after another, with per-view culling, uniforms and bind groups. Multiview is off. One render world. |
| Console backend | very large job for the console developer | They would have to write a full wgpu custom backend (about 185 methods, breaking every quarter) that accepts WGSL |
| Multiple queues / async compute | impossible-ish | wgpu limit (it would affect our own renderer on wgpu too) |
| Keeping up with releases | ongoing | 0.19→0.20 changed 133 files in the core render crates (+11.3k / −5.9k lines) |

**What this means in practice:**
- **Bevy as a dependency, using plugins only.** The friend's game would be well served. RL, robotics and planet-scale precision would not.
- **A fork of Bevy's renderer.** We could fix those, but then we own about 122k lines we didn't design. Every upstream release becomes either a painful merge or a growing divergence.

## 4. The criteria

| # | Criterion | Weight |
|---|---|---|
| 1 | Embeddable library: the host owns the loop, threads, memory and I/O | Must |
| 2 | Permissive license, Metal included | Must |
| 3 | A small, stable backend plug-in point that we control | Must |
| 4 | Rust-first | Must |
| 5 | Production control: persistent pipeline cache, multiple queues, explicit memory | Must, at least reachable |
| 6 | Feature reach on Metal: bindless, mesh shaders, ray query | High |
| 7 | Efficiency at the low end (Switch 2) | High |
| 8 | Longevity: maintainers, bus factor, how often it breaks | High |
| 9 | Ecosystem interop (Bevy, egui, Rerun) | Medium |
| 10 | Time to first high-fidelity result | Medium–high (raised after your feedback) |

### Scorecard

✓ passes, ~ partial, ✗ fails.

| Option | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Bevy as a dependency | ~ | ✓ | ✗ | ✓ | ✗ | ~ | ~ | ✓ | ✓ | ✓ |
| Fork of Bevy's renderer | ~ | ✓ | ✗ | ✓ | ~ | ~ | ~ | ✗ | ✓ | ✓ |
| Unreal | ✗ | ✗ | ✗ | ✗ | ✓ | ~ | ✓ | ✓ | ✗ | ✓ |
| Diligent | ✓ | ✗ | ~ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ |
| Falcor | ✗ | ✗ | ✗ | ✗ | ~ | ✗ | ✗ | ~ | ✗ | ~ |
| The Forge (commercial since 1.64) | ✗ | ✗ | ~ | ✗ | ✓ | ~ | ✓ | ~ | ✗ | ✓ |
| bgfx | ✓ | ✓ | ~ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ |
| wgpu directly | ✓ | ✓ | ✗ | ✓ | ✗ | ~ | ~ | ✓ | ✓ | ✓ |
| SDL3 GPU | ✓ | ✓ | ~ | ~ | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ |
| NVRHI | ✓ | ✓ | ~ | ✗ | ✓ | ✗ | ✓ | ~ | ✗ | ~ |
| **Own architecture, wgpu backend first** | ✓ | ✓ | ✓ | ✓ | ~ | ~ | ~ | ~ | ✓ | ~ |
| **Own architecture, native Metal first** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ~ | ✗ |

The "own architecture" rows reach ~ on criterion 10 only because of borrowing (§5).

## 5. Effort, quality and efficiency, subsystem by subsystem

**Effort** is relative size of new work, calibrated against Bevy's measured code (Rust plus shaders):

| Size | Lines | Bevy example |
|---|---|---|
| **S** | under ~2k | |
| **M** | 2–10k | anti-aliasing ≈ 4.6k; post-processing ≈ 5.3k; Solari ≈ 7.5k |
| **L** | 10–30k | |
| **XL** | over 30k | `bevy_render` ≈ 39k; `bevy_pbr` ≈ 56k |

"Port" means adapting existing permissively licensed code and techniques, which is far cheaper than inventing them. No row has week estimates, because nothing supports that precision yet.

### A. Generic fidelity: where Bevy saves the most

| Subsystem | Bevy dependency | Bevy fork | Own, wgpu first | Own, native first | Quality ceiling | Efficiency |
|---|---|---|---|---|---|---|
| PBR materials | free | free | **L port** | **L port** | Same algorithms, same ceiling | Equal |
| Shadows (cascades, filtering, contact) | free | free | M port | M port | Same | Own can specialise for planets (cascades at planet scale) |
| Anti-aliasing (TAA, SMAA, FXAA) | free | free | M port | M port | Same | Equal |
| Post (bloom, tonemap, exposure, DoF, motion blur) | free | free | M port | M port | Same | Equal |
| SSAO, SSR, volumetric fog | free | free | M port | M port | Same | Equal |
| Atmosphere, including from orbit | config | config | M port | M port | Same; own adds spectral / alien-atmosphere variants | Equal |
| Upscalers | DLSS on Vulkan only | same | M (FSR 3.1 port + plug-in trait) | M; MetalFX is direct | Same | Native easier for MetalFX |
| **Subtotal** | **≈ free** | **≈ free** | **≈ L–XL of porting** | **≈ L–XL of porting** | | |

### B. Infrastructure

| Subsystem | Bevy dependency | Bevy fork | Own, wgpu first | Own, native first | Notes |
|---|---|---|---|---|---|
| GPU layer | free (wgpu) | free | M (our `rhi` traits + wgpu backend) | L per native backend (Metal first) | Native gives full feature reach and Metal 4 |
| Render graph and scheduling | free | free | L | L | Ours is designed for batched views and host-owned jobs |
| Shader toolchain | free (WESL) | free | M (Slang pipeline) | M | |
| Profiling and debug tools | partial | partial | M | M | |
| Reference renderer | Solari (experimental; Vulkan/D3D12 only) | same | M–L | M–L | Needed in every option for measured quality |

### C. Project-defining: built by us in every option, and harder inside Bevy

| Subsystem | Bevy dependency | Bevy fork | Own, wgpu first | Own, native first | Quality | Efficiency |
|---|---|---|---|---|---|---|
| Planet terrain LOD | L (fits as a plugin) | L | L | L | Equal | Own: no per-patch mesh-asset overhead (believed) |
| Streaming and residency | L, against Bevy's asset system | L | L | L (+ upload queues) | Equal | Native: uploads on separate queues never stall frames |
| Precision | M with one origin; **XL** per view | XL | M (designed in) | M | Equal once it works | — |
| Batched views, 1,000+ | **XL** fork or bypass | XL | L | L | Equal | Bevy: per-view CPU overhead at this scale (inferred from code, not measured) |
| Typed outputs (depth, normals, IDs, bands) | M | M | M | M | Equal | — |
| Zero-copy Python | L (HAL workarounds) | L | L | M–L (native handles) | — | Native simplest |
| Host-owned threads, memory, I/O | fork-small | S | designed in | designed in | — | — |
| Persistent pipeline cache | fork-small; Vulkan only | S; Vulkan only | Vulkan only until native | **all backends** | — | Native: no compile stutter |
| Multiple queues / async compute | impossible | impossible | impossible until native | **yes** | — | Native: streaming and compute overlap |
| Console plug-in (friend's side) | full wgpu custom backend, WGSL input | same | implement our `rhi`, SPIR-V/Slang input | same | — | Ours is far smaller |
| Clouds, ocean, voxels, vegetation | L each (Bevy has none built in, believed) | same | L each | L each | Equal | Equal |

### D. Ongoing cost

| | Bevy dependency | Bevy fork | Own, wgpu first | Own, native first |
|---|---|---|---|---|
| Upstream churn | ~15–20k lines of rendering changes every ~4 months that our plugins must follow | Either merge that churn into a 122k-line fork, or freeze and drift | wgpu breaks quarterly, but only at our narrow backend | None upstream; we own every bug |
| Who designs the core | Bevy's maintainers | us, inside their design | us | us |

### Reading the map

- **Generic fidelity (A):** Bevy wins outright. Borrowing turns our gap from "invent" into "port", roughly an L–XL porting job.
- **Project-defining parts (C):** we build these in every option, and four of them get harder inside Bevy:
  - batched views;
  - per-view precision;
  - the console plug-in point;
  - production control.
- **Quality:** the ceiling is the same in all options, because the algorithms are the same.
- **Efficiency:** Bevy is weakest at many views. Native backends are strongest: pipeline caches, multiple queues, Metal 4.

## 6. Recommendation

1. **The architecture is ours:** the `rhi` traits (the plug-in point), render graph, streaming, LOD, views, outputs.
2. **Port Bevy's proven shading,** with every license notice kept:
   - PBR and shadows;
   - TAA, SMAA, FXAA;
   - SSAO, SSR, volumetric fog;
   - bloom, tonemapping, exposure;
   - the atmosphere.

   Use Bevy as a visual reference: render the same scene in both and compare.
3. **Reuse libraries, not frameworks.** See [architecture.md §6](architecture.md#6-dependencies).
4. **Ship a Bevy integration crate.** Bevy accepts an external wgpu device (`RenderCreation::Manual`), so Bevy users can drop our planet renderer into their apps. If the friend picks Bevy for his game, this is how he uses it.

### Backend order, revised

**This reverses my previous recommendation.** The lab experiments E1/E2 still have the final say.

Previously: native Metal first, wgpu second. **Now: wgpu first, behind our own `rhi` traits; native Metal second, required before anything is labelled production.**

Why the change:
- **Faster to high fidelity.** You've said you want to avoid the long road to high-quality graphics. wgpu gets ported shading on screen sooner.
- **The friend's first look.** wgpu runs on Windows from day one.
- **Bevy interop needs a wgpu device anyway.**

What hasn't changed: wgpu still lacks multiple queues and a persistent pipeline cache on Metal, so production readiness still needs native backends.

**Safeguards:**
- The `rhi` traits are designed around native semantics (NVRHI's shape): explicit barriers, queues, bindless heaps, pipeline caches. The wgpu backend declares what it lacks through capability queries, instead of the traits shrinking to fit wgpu.
- The native Metal backend starts early, at the end of phase 2, so at least one native backend tests those semantics before they set.

**What would flip it back:** E1 shows wgpu's Metal path is far behind raw Metal on CPU cost, or E2 shows features we need early are unreachable through wgpu. Then we go native Metal first.

## 7. Honest cost

- **Porting Bevy's shading:** about L–XL. It is the price of not adopting a framework, and the only part a framework would have spared us.
- **Infrastructure:** L–XL. Each native backend after the first: L.
- **The project-defining parts:** built in every option.
- Before anything looks like a game: months.
