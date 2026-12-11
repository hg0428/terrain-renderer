# Must-integrate ideas

These are the big ideas from this catalog that we should build into the design. They are ranked by how much they affect quality or performance in the reference scenes, and by how early they need to be decided: anything that freezes a format comes first. Each item lists its reason, its sources, the wgpu status, and the doc or subsystem it would change. This file **proposes** changes. It edits no existing doc. Integrators should copy accepted items into the root [`research/integration.md`](../../../research/integration.md) tracker or the design docs.

## Tier 1: decide before formats freeze

1. **Choose the cube-sphere mapping deliberately: relaxed or tangent, not normalized.**
   - **Why:** normalized mapping gives corner cells about 43% of the size (a 2.3× density difference). That skews any single screen-space error metric and the provider workload per tile. The inverse costs about 8 Newton steps.
   - **Sources:** [@topotoylabs](https://x.com/topotoylabs/status/2001838761991139446), [math](https://x.com/topotoylabs/status/2001839919006896228). Claimed; the primary formula is still needed.
   - **wgpu:** math only.
   - **Affects:** `core-model.md` (face mapping) and the tile key and error metric in `lod-and-detail.md`.
2. **Let a tile key be replaceable by mesh or voxel geometry (overhangs as a first-class case).**
   - **Why:** Epic built Mesh Terrain because heightfields can't do overhangs, caves or arches, have uniform resolution and suffer file contention. Epic reports render cost on par or better. Kvark's paper shows multi-layer heightfields fail differently at the horizon.
   - **Sources:** [UE 5.8](https://www.unrealengine.com/news/unreal-engine-5-8-is-now-available), [Epic forum](https://forums.unrealengine.com/t/clarification-on-the-direction-of-landscape-vs-mesh-terrain/2737463), [arXiv 2608.17390](https://arxiv.org/abs/2608.17390).
   - **Affects:** the terrain and voxel track, the tile format, and the aggregate contract (aggregates must exist for mesh tiles too).
3. **Packed, minimal vegetation instances.**
   - **What:** about 10 bytes per blade, single-sided with a shader normal flip, segment-count LOD.
   - **Why:** meadow scenes are memory-bound before compute-bound. The 10 B figure is a design target for the instance format.
   - **Source:** [Spartan](https://x.com/panoskarabelas/status/2003067464091869185) (claimed).
   - **wgpu:** core.
   - **Affects:** the vegetation instance format and the scatter provider output.
4. **The pipeline manifest is generated from declarations, with 100% coverage, and its hit rate is measured.**
   - **Why:** even Microsoft's platform-level shader delivery is capture-based and treats about 90% hits as good. wgpu has no ASD, and no persistent cache on Metal or DX12.
   - **Sources:** [Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/direct3d12/advanced-shader-delivery), [x-showcase #21](x-showcase.md).
   - **Affects:** system.md's prewarm manifest. Add a CI assertion that it found "0 pipelines created after prewarm".

## Tier 2: biggest visual and perf wins

5. **Erosion-filter refiner as a GPU detail provider.**
   - **Why:** it's the cheapest known way to get believable ridges and gullies, and it's point-evaluable, so it's deterministic and chunk-safe. It fits "providers are functions of (seed, tile, level)".
   - **Source:** [runevision](https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html) (MPL-2.0, so reimplement from the description or comply with the license).
   - **wgpu:** WGSL.
   - **Affects:** the lod-and-detail refinement providers.
6. **Shadow deformation decoupled from visual wind; cached and amortized foliage cascades.**
   - **Why:** about 1 ms reported at 1080p on an RTX 3060 (0.45 → 0.07 ms and 0.69 → 0.07 ms on two cascades). The M3 Max budget can't afford redrawing wind-animated foliage into every cascade.
   - **Source:** [@andkalysh](https://x.com/andkalysh/status/2116230312350957919) (claimed).
   - **wgpu:** core.
   - **Affects:** system.md frame graph (shadow passes) and the vegetation tier.
7. **Two-scale wind: a global deterministic gust field plus a local velocity grid for interaction.**
   - **Why:** a sine wave reads as fake. A simulated local field gives gusts that propagate and gives character, vehicle and explosion interaction.
   - **Source:** [@vidar_0208](https://x.com/vidar_0208/status/2119535587631743024).
   - **wgpu:** compute. Keep it gather-based for deterministic mode.
   - **Affects:** the lod-and-detail §4 interaction field.
8. **Prototype Split Radiance Cascades as the GI candidate.**
   - **Why:** fixed cost, low noise, and a single-frame option that suits deterministic and batched RL views. 3D RC already runs on a WebGL2 iGPU.
   - **Sources:** [arXiv 2607.20384](https://arxiv.org/abs/2607.20384), [Breiholz](https://x.com/BrianBreiholz/status/2130315538366656894), [three-rc](https://github.com/CodyJasonBennett/three-rc).
   - **Compare against:** Surface Cache-style and SHaRC-style caches ([techniques.md](techniques.md#lighting-and-gi)).
   - **Affects:** the GI open decision.
9. **Cloud rules before cloud code.**
   - **What:**
     - multiple scattering first;
     - cloud ambient comes from the atmosphere LUTs;
     - one transmittance sample gives under-cloud irradiance;
     - pick tonemapping and white balance first.
   - **Sources:** [@_martinsh](https://x.com/_martinsh/status/2114696907272368445), [under-cloud](https://x.com/_martinsh/status/2117352650060472681).
   - **Affects:** the clouds doc (not yet designed) and the display transform.
10. **Water baseline: shallow-water bulk flow plus FFT surface waves (Jeschke–Wojtan).**
    - **What:** start from the existing Rust/wgpu FFT, with a projected-grid ocean far away.
    - **Sources:** [Jeschke & Wojtan](https://research-explorer.ista.ac.at/download/14240/14725/2023_ACMToG_Jeschke.pdf), [bevy_fft](https://github.com/mate-h/bevy_fft) (license unchecked), [@oddjolt](https://x.com/oddjolt/status/2115091178320478520), [projected grid](https://x.com/topotoylabs/status/2016761349267653090).
    - **Affects:** water (not yet designed).

## Tier 3: add to budgets and reports

11. **A latency metric in `FrameReport`.** Measure input-to-present latency and frame pacing (p99 frame-time delta), not just mean frame time. Facepunch built these into its new engine "from the foundations". Source: [Facepunch](https://rust.facepunch.com/news/skin-deep#RustEngine).
12. **Report the LOD floor per layer:** triangles submitted at each scattered layer's coarsest instance level, plus an eviction-churn metric. Sources: [@SebAaltonen](https://x.com/SebAaltonen/status/1962416788630561272), [@topotoylabs](https://x.com/topotoylabs/status/2004471262471438578).
13. **A foliage shimmer metric in golden tests:** the temporal variance of a static camera in wind, with and without TAA. See [engine-mistakes #11](engine-mistakes.md).
14. **F13 terrain queries via a GPU read-back elevation cache.** It covers only regions near active actors, sharing the render tile cache, and always matches the finest level regardless of render LOD. Sources: [@topotoylabs](https://x.com/topotoylabs/status/2026409826956271884), [cache](https://x.com/topotoylabs/status/2021938587088863420).

## Watch list

- **CBT** as a terrain subdivision alternative to the quadtree plus CDLOD. One lab comparison is worthwhile. Sources: [arXiv 2407.02215](https://arxiv.org/abs/2407.02215), [code](https://github.com/AnisB/large_cbt).
- **Tight-fit impostors** with a dithered crossfade. Source: [@Gsimone](https://x.com/Gsimone/status/1982952134795538515).
- **Meshlet ordering at cook time** for every mesh. Reported 12.5% on a G-buffer pass. Source: [@KostasAAA](https://x.com/KostasAAA/status/1891967671693889799).
- **wgpu cooperative matrices** (experimental, native only) to eventually enable NTC and neural materials. Source: [docs](https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices/index.html).
- **Nested movable frames** (Star Citizen zones) for ship and vehicle interiors. Source: [GamersNexus](https://gamersnexus.net/gg/2119-chris-roberts-star-citizen-network-and-render-pipelines).
