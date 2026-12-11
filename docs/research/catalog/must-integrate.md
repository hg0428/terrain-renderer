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
   - **Round 2: add a probe-field baseline.** Epic's own low tier, **Lumen Lite** in UE 5.8, is an irradiance field with probe occlusion and auto-placed clipmap probes, claimed 2× faster than Lumen High and Switch 2's 60 fps default ([@EpicShaders](https://x.com/EpicShaders/status/2070573554135953556)). Benchmark RC against this cheap, stable baseline ([x-showcase #34](x-showcase.md)).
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
    - **Round 2: ocean tier.** Port **Directed Ocean** (MIT, WGSL). It has 3 cascades of 128² at 384/72/13.5 m with crossover windows, Jacobian foam with persistence, and zero-readback buoyancy. It claims 0.19 ms solver time ([x-showcase #26](x-showcase.md), [repo](https://github.com/directed-games/directed-ocean)).
    - **Round 2: rivers.** Use **procedural flow maps**: potential flow around rocks derived from the terrain provider, animated with two-phase cross-fades ([x-showcase #27](x-showcase.md)).
    - **Round 2: coasts.** Use shoreline foam and Beer–Lambert shallows driven by water depth from our terrain field ([techniques.md](techniques.md#water-tricks)).

## Tier 3: add to budgets and reports

11. **A latency metric in `FrameReport`.** Measure input-to-present latency and frame pacing (p99 frame-time delta), not just mean frame time. Facepunch built these into its new engine "from the foundations". Source: [Facepunch](https://rust.facepunch.com/news/skin-deep#RustEngine).
12. **Report the LOD floor per layer:** triangles submitted at each scattered layer's coarsest instance level, plus an eviction-churn metric. Sources: [@SebAaltonen](https://x.com/SebAaltonen/status/1962416788630561272), [@topotoylabs](https://x.com/topotoylabs/status/2004471262471438578).
13. **A foliage shimmer metric in golden tests:** the temporal variance of a static camera in wind, with and without TAA. See [engine-mistakes #11](engine-mistakes.md). Round 2: evaluate AMD's open-source **Video Rater** before writing our own metric ([x-showcase #40](x-showcase.md)).
14. **F13 terrain queries via a GPU read-back elevation cache.** It covers only regions near active actors, sharing the render tile cache, and always matches the finest level regardless of render LOD. Sources: [@topotoylabs](https://x.com/topotoylabs/status/2026409826956271884), [cache](https://x.com/topotoylabs/status/2021938587088863420).
    - **Round 2 additions:**
      - Water height on choppy waves needs the displacement inverse (4 fixed-point iterations, as in [Directed Ocean](https://x.com/jgrebski/status/2127524438006530380)).
      - Every noise used by gameplay-visible motion (wind, waves) must have a bit-identical CPU twin ([@iced_coffee_dev](https://x.com/iced_coffee_dev/status/2104596303195799873)), so queries need no readback.

## Added in round 2

15. **BC-compress provider-generated textures on the GPU as part of generation.**
    - **Why:** on unified-memory Apple silicon, bandwidth is the budget. Aaltonen reports that adding a BC encoder to a bandwidth-bound neural decoder made it almost 2× faster. He says the same trick cut Xbox 360 virtual-texture update bandwidth 4× (claimed).
    - **Sources:** [@SebAaltonen](https://x.com/SebAaltonen/status/2125363785586352372), [bandwidth note](https://x.com/SebAaltonen/status/2125348714474766804), [Xbox 360 note](https://x.com/SebAaltonen/status/2125348973150109752).
    - **wgpu:** `TEXTURE_COMPRESSION_BC`, believed available on desktop and Apple-silicon Macs. Write blocks to a buffer, then copy into the BC texture (believed; verify).
    - **Affects:** the tile texture format in lod-and-detail, and provider outputs.
16. **One camera-centred deformation heightmap for snow, sand and mud.**
    - **How:** compute shaders write deformer heights. Rendering clamps against the surface height when sampling, which gives trails with raised edges. A fill pass refills tracks. The production reference used 4 MB at 1024².
    - **Why:** persistent tracks are a strong realism cue and cheap. It's the persistent partner of the wind interaction grid (#7). It must be keyed in body-fixed space.
    - **Source:** [Rise of the Tomb Raider, GPU Pro 7](https://api.pageplace.de/preview/DT0400.9781498742542_A37765478/preview-9781498742542_A37765478.pdf).
    - **wgpu:** core compute.
    - **Affects:** the lod-and-detail §4 interaction field, materials.md snow, and F13 queries (footprint depth is queryable).
17. **Hex-tiling and terrain–object blending as default material behaviour.**
    - **Why:** repetition and objects pasted onto terrain are the two cheapest-to-fix realism killers. Hex-tiling samples the original texture, so it needs no precompute. Blending uses a triplanar terrain sample plus a normal lerp in a distance band.
    - **Sources:** [Mikkelsen, JCGT 2022](https://jcgt.org/published/0011/03/05/), [@TheRealEricHu](https://x.com/TheRealEricHu/status/2123389969062633652).
    - **wgpu:** shader only.
    - **Affects:** materials.md terrain layers. It makes "stochastic tiling" concrete.
18. **A wetness model with Lagarde's numbers, driven by procedural puddles.**
    - **How:** wet albedo = dry × lerp(1, 0.2, porosity). Gloss goes toward water. Use four ground states (dry, wet, drenched, puddle). Puddles come from wetness × flatness × concavity of our terrain field, and dry over time.
    - **Sources:** [Water drop 3b](https://seblagarde.wordpress.com/2013/04/14/water-drop-3b-physically-based-wet-surfaces/), [2b](https://seblagarde.wordpress.com/2013/01/03/water-drop-2b-dynamic-rain-and-its-effects/).
    - **Affects:** materials.md wet film. It gives the planned design concrete constants.

## Watch list

- **CBT** as a terrain subdivision alternative to the quadtree plus CDLOD. One lab comparison is worthwhile. Sources: [arXiv 2407.02215](https://arxiv.org/abs/2407.02215), [code](https://github.com/AnisB/large_cbt).
- **Tight-fit impostors** with a dithered crossfade. Source: [@Gsimone](https://x.com/Gsimone/status/1982952134795538515).
- **Meshlet ordering at cook time** for every mesh. Reported 12.5% on a G-buffer pass. Source: [@KostasAAA](https://x.com/KostasAAA/status/1891967671693889799).
- **wgpu cooperative matrices** (experimental, native only) to eventually enable NTC and neural materials. Source: [docs](https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices/index.html).
- **Nested movable frames** (Star Citizen zones) for ship and vehicle interiors. Source: [GamersNexus](https://gamersnexus.net/gg/2119-chris-roberts-star-citizen-network-and-render-pipelines).
- **NMS dynamic water on a sphere talk** (GPC 2026). Watch the recording when it's posted. It's the closest production analogue to our water problem. Source: [@Griff_](https://x.com/Griff_/status/2122628238694609352).
- **Local liquids:** MLS-MPM or SPH on a sparse hash grid, near the camera only, with fixed-point atomics. Sources: [VRCFluid](https://x.com/Michael_Moroz_/status/2114634068318883866), [WebGPU-Ocean](https://github.com/matsuoka-601/webgpu-ocean).
- **SDF bricks in clipmaps** as the voxel tile type. Source: [@miketuritzin](https://x.com/miketuritzin/status/2125374985116254283).
