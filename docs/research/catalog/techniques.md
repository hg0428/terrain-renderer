# Cutting-edge techniques by area

New techniques and sources not covered by the [survey](../2026-12-survey.md) or the root [`research/`](../../../research/README.md) library. Each item says what it is, why it matters for our reference scenes, and its wgpu status. "Ref scenes" are the [plan's reference images](../../design/lod-and-detail.md#12-reference-images-as-quality-targets).

## Terrain

| Technique | What | Why for us | wgpu | Sources |
|---|---|---|---|---|
| **Point-evaluable erosion filter** | Gradient-aligned stripe noise over blended cells gives branching gullies and sharp ridges from any height function. There's no simulation, so it's chunk-safe. | Ridge detail for autumn ridges, alpine panorama and coastal cliffs, as a deterministic GPU refiner | WGSL compute or fragment; no features needed | [runevision blog](https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html) (MPL-2.0 code) |
| **Concurrent binary trees (CBT) / longest-edge bisection** | GPU-resident adaptive subdivision with updates under 0.1 ms on console-class GPUs. The 2024 version extends to arbitrary polygon meshes and **planetary-scale** geometry. Unity's terrain team used CBT plus virtual textures plus meshlets for centimetre detail over 2×2 km. | An alternative to a CPU or GPU quadtree plus CDLOD for the cube-sphere. It has crack-free adaptivity by construction and a bounded memory pool. Worth one lab comparison against the planned quadtree on the same error metric. | Needs storage buffers, atomics and indirect dispatch or draw, all core. The reference code is DX12 SM 6.6. | [Dupuy & Benyoub 2024, arXiv](https://arxiv.org/abs/2407.02215) · [Advances 2024 slides](https://advances.realtimerendering.com/s2024/content/Intel/large_scale_cbt_slides_siggraph_advances_2024.pdf) · [Code](https://github.com/AnisB/large_cbt) · [Unity terrain tessellation, Advances 2021](https://advances.realtimerendering.com/s2021/Siggraph21%20Terrain%20Tessellation.pdf) |
| **Relaxed (non-normalized) cube-sphere mapping** | Normalized cube → sphere compresses corner cells to about 43% (a 2.3× density difference per face). A relaxed formula gives nearly uniform cells. Its inverse needs Newton iteration (8 steps reported). | Uniform texel and sample density makes one pixel-error metric behave the same at face corners and centres, and avoids over-generating at corners. Decide before the tile format freezes. | Math only; the inverse costs ALU in providers | [@topotoylabs thread](https://x.com/topotoylabs/status/2001838761991139446) and replies ([math](https://x.com/topotoylabs/status/2001839919006896228), [inverse](https://x.com/topotoylabs/status/2001840748648677426)). Primary NASA formula not located this session (gap). |
| **Multi-layer heightfields, judged at the horizon** | Six methods for two-interval (cave) terrain in one wgpu engine. A TIN mesh is fastest but costly to keep editable. Ray march, slicing and scattering each fail differently at grazing angles. | Caves, overhangs and destructible terrain (voxel track). The measurement protocol carries over to our terrain benchmarks. | Written in wgpu + WGSL | [Malyshau 2026, arXiv](https://arxiv.org/abs/2608.17390) · [vange-rs](https://github.com/kvark/vange-rs) |
| **Mesh terrain with local resolution** | A true 3D mesh terrain with nondestructive modifiers and variable resolution. Epic reports render cost on par or better than Landscape, thanks to generic LOD and streaming. | Validates replacing a heightfield tile with a mesh tile at the same key for cliffs and points of interest | Ordinary meshes plus our cluster path | [UE 5.8](https://www.unrealengine.com/news/unreal-engine-5-8-is-now-available) · [Unreal Fest talk](https://www.youtube.com/watch?v=QJwTTmNez3k) |
| **Stochastic texture tiling** | Hides repetition in tiled terrain materials | Every far-field terrain material | Shader only | Used in [RedGPU 4.4](https://x.com/redcamel15/status/2114606572165046472) (no primary paper located this session) |

## Vegetation and wind

| Technique | What | Why for us | wgpu | Sources |
|---|---|---|---|---|
| **Packed blade instances** | Single-sided blades with the normal flipped by facing; 10-byte instances; segment-count LOD (6/2/1) | A memory budget for meadow scenes. 256M blades × 10 B ≈ 2.6 GB is a ceiling that forces per-tile streaming. | `@builtin(front_facing)` | [Spartan posts](https://x.com/panoskarabelas/status/2003067464091869185), [segment LOD](https://x.com/panoskarabelas/status/1900589408551579864) |
| **Local wind velocity grid** | A camera-following 3D grid: shift, diffuse, motors, then advect. Grass samples it at the root. | The "interaction field" in lod-and-detail §4, unifying explosions, characters and vehicles | Compute; use a gather (or fixed-point atomics) for determinism | [@vidar_0208](https://x.com/vidar_0208/status/2119535587631743024) |
| **Tight-fit impostor cards** | Trim impostor quads to the alpha hull to cut overdraw; dithered crossfade between LOD and impostor | Canopy overdraw at mid-distance | Core | [@Gsimone](https://x.com/Gsimone/status/1982952134795538515) · [RedGPU](https://x.com/redcamel15/status/2114606572165046472) |
| **Visibility buffer for foliage** | Rasterize dense foliage to a visibility buffer, then classify and bin materials and shade in compute | Alpha-cutout and many-material foliage is where forward and deferred overdraw costs most | Compute and storage textures are core. **No async compute**, so shading can't overlap shadows as in HFW. | [Guerrilla HFW](https://www.guerrilla-games.com/read/adventures-with-deferred-texturing-in-horizon-forbidden-west) · [GDC Vault](https://www.gdcvault.com/play/1027553/) · [@andkalysh](https://x.com/andkalysh/status/2116230312350957919) |
| **Cached and amortized foliage shadows** | Keep wind-animated foliage in cached cascades; refresh far cascades every Nth frame | About 1 ms at 1080p reported on an RTX 3060; our M3 target is tighter | Core | [@andkalysh](https://x.com/andkalysh/status/2116230312350957919) |
| **Recipe-driven plants** | Grass "genomes" and physics- and seed-driven trees | A source of species recipes for deterministic providers | WebGPU/three.js code to port | [gaia](https://github.com/owenyuwono/gaia) · [dryad](https://github.com/owenyuwono/dryad) |

## Water

| Technique | What | Why for us | wgpu | Sources |
|---|---|---|---|---|
| **Shallow water plus dispersive surface waves** | Bulk flow from shallow-water equations plus Airy waves via FFT, merged. Runs in real time on laptops. | Creek, coastal cliffs, the alpine pool's inflow; also boats and wakes | Compute FFT; a **Rust/wgpu implementation exists** in bevy_fft | [Jeschke & Wojtan 2023](https://doi.org/10.1145/3592098) · [PDF](https://research-explorer.ista.ac.at/download/14240/14725/2023_ACMToG_Jeschke.pdf) · [bevy_fft](https://github.com/mate-h/bevy_fft) · production-style demo: [@oddjolt](https://x.com/oddjolt/status/2115091178320478520) |
| **Wave particles plus FFT hybrid ocean** | Spectrum-consistent coupling of local wave particles with a global FFT | Interactive ocean near boats and coasts | Compute | [arXiv 2511.02852](https://arxiv.org/html/2511.02852v1) |
| **Planetary projected-grid ocean with horizon clipping** | A screen-space grid projected to the sphere. Vertices above the horizon (a conic) are clamped onto it, so sky triangles become degenerate. | A cheap ocean that works from orbit to shore | Core | [@topotoylabs](https://x.com/topotoylabs/status/2016761349267653090) · [follow-up](https://x.com/topotoylabs/status/2016865148112105646) |

## Atmosphere and clouds

| Technique | What | Why for us | Sources |
|---|---|---|---|
| **Multiple-scattering-first clouds** | Multiple scattering is "90% of the look". Cloud ambient comes from atmosphere single- and multi-scattering LUTs. Fix white balance and tonemapping before tuning. | Every sky reference scene | [@_martinsh lessons](https://x.com/_martinsh/status/2114696907272368445) |
| **Under-cloud irradiance from one transmittance sample** | Estimate sunlight pushed through cloud bottoms; it lights the air and ground below (overcast vs blue skylight) | Cloud shadows and valley light in "sunbeams over green valley" | [@_martinsh](https://x.com/_martinsh/status/2117352650060472681) |
| **Ozone layer** | Ozone absorption in the Earth atmosphere model | Twilight colour in the sunset reference scenes | [KSA ozone post](https://x.com/rocket2guns/status/1935746759323783339) |
| **Curve-segment volumetric trails** | Each trail is a chain of volumetric curve segments, no particles | Smoke columns, contrails, waterfall mist | [KSA](https://x.com/Ahwoo_Official/status/2070160375610294632) |
| **Adaptive sample placement for temporal upscaling** | A pre-pass finds under-sampled regions around complex geometry and places rays there | Cloud and plume flicker under TAA/FSR | [KSA](https://x.com/Ahwoo_Official/status/2081749664747885021) |
| **Production volumetrics** | IO Interactive's Smolder, already cited by the survey | — | [Advances 2026](https://www.advances.realtimerendering.com/s2026/) |

## Lighting and GI

| Technique | What | Why for us | wgpu | Sources |
|---|---|---|---|---|
| **Split Radiance Cascades** | 3D RC with world-space probes in a **sparse hashmap**; rays traced from visible surfaces are split across cascades by hit distance. Single-frame or accumulated. | Top candidate for the open GI decision: fixed cost, noise-free, works without temporal history (deterministic mode) | Compute plus a tracing backend (HZB or SDF march everywhere; ray query experimental) | [arXiv 2607.20384](https://arxiv.org/abs/2607.20384) · demos: [Shadertoy](https://shadertoy.com/view/scy3Dd), [three-rc](https://github.com/CodyJasonBennett/three-rc) · [3D RC shipped on WebGL2 iGPU](https://x.com/BrianBreiholz/status/2130315538366656894) |
| **Spatial hash radiance cache (SHaRC)** | A world-space hash grid caching path radiance; terminates paths on lookup | A cheap infinite-bounce term for any traced GI | Reference needs DXR, fp16 (SM 6.2) and three UAVs (2^22 entries typical). Portable in principle to wgpu ray query or SDF tracing; untested. | [NVIDIA SHaRC](https://github.com/NVIDIA-RTX/SHARC) · [Integration](https://github.com/NVIDIA-RTX/SHARC/blob/main/docs/Integration.md) |
| **Per-voxel world-space bounce cache with a per-frame trace budget** | Each frame a budget of voxels traces a few rays and accumulates | Fits "bounded everything" | Compute | [@topotoylabs](https://x.com/topotoylabs/status/2128295127890173985) |
| **Production GI references, 2025** | idTech 8's move from baked to real-time GI for 60 Hz everywhere (DOOM: The Dark Ages). Ray-traced GI for the dynamic open world and dense vegetation in AC Shadows. MegaLights stochastic direct lighting. HypeHype stochastic tile lighting for low-end mobile. | Read before choosing GI. AC Shadows explicitly covers dense vegetation and thin geometry. | — | [Advances 2025](https://advances.realtimerendering.com/s2025/) |
| **Variable Rate Ray Tracing** | Call of Duty: MW4 (Advances 2026) | Ray budget control if we use ray query | — | [Advances 2026](https://www.advances.realtimerendering.com/s2026/) |

## Geometry, LOD, pipelines

| Technique | What | Why for us | wgpu | Sources |
|---|---|---|---|---|
| **Task-stage meshlet culling** | Cull whole meshlets in the task shader, not the mesh shader: 27% faster in Aaltonen's prototype | The fast path where experimental mesh shaders exist | Experimental | [@SebAaltonen](https://x.com/SebAaltonen/status/2098789415837401164) · [commit](https://github.com/sebbbi/NoGraphicsAPI/commit/d10e536f253829eebfa70c2ecbbaabb8ebf8ed8c) |
| **Meshlet ordering even without virtual geometry** | meshoptimizer meshlet ordering gave a 12.5% cheaper G-buffer pass on San Miguel | Cook every mesh through meshlets | Core (cook-time) | [@KostasAAA](https://x.com/KostasAAA/status/1891967671693889799) · [meshoptimizer](https://github.com/zeux/meshoptimizer) |
| **Per-instance cluster cut under 1 px** | clusterlod with 128-tri clusters; a compute pass picks the cut per instance, then frustum and Hi-Z cull | Matches lod-and-detail §7 | Core | [@CKaramoustos](https://x.com/CKaramoustos/status/2116611088821465589) |
| **Order-independent transparency** | Adaptive Voxel-Based OIT (Call of Duty) | OIT is "not designed" | — | [Advances 2025](https://advances.realtimerendering.com/s2025/) |
| **Compute tessellation and Catmull-Clark** | Hable's full talk (the repo already has his blog) | Close rocks and snow | Compute | [Advances 2026](https://www.advances.realtimerendering.com/s2026/) |

## Neural and compression

| Technique | Status | wgpu | Sources |
|---|---|---|---|
| **Neural texture compression / neural materials** | Shipping in vendor previews on DX12 cooperative vectors | **New:** experimental native-only cooperative matrices in wgpu/naga (`wgpu_cooperative_matrix`) | [wgpu docs](https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices/index.html) · [non-square tiles commit](https://github.com/gfx-rs/wgpu/commit/2228bdc43c88dad9074c776991f79049c0cda6f2) |
| **Streamed Gaussian splats** | A spatial LOD tree plus a global splat budget; tens of millions of splats in a browser | Would need our own splat rasterizer, sorting and OIT | [PlayCanvas Streamed SOG](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/streamed-sog/) · [Performance and budget](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/performance/) |

## "Perfectly realistic grass": the best current recipe, assembled

This combines the repo's existing vegetation research (GoT talk, AMD mesh-shader grass, Jahrmann & Wimmer, hashed alpha) with the new sources above.

1. **Placement:** clumps, not uniform scatter. Each clump shares height, lean and colour variation; there are several grass forms plus flowers. This is the GoT approach, already in the repo; [TAbrodi](https://x.com/TAbrodi/status/2045178621451747446) independently confirms clumping is what sells it.
2. **Near blades:** curved, tapered, single-sided blades with the normal flipped in the shader. Packed instances of about 10 bytes. Segment-count LOD ([Spartan](https://x.com/panoskarabelas/status/2003067464091869185)).
3. **Mid:** fewer blades, widened to preserve coverage (AMD, already in the repo). Then **tight-fit cards or impostors**.
4. **Far:** no geometry. Coverage, albedo and normal-variance aggregates in the terrain shader (our aggregate contract), blended toward the terrain ground colour ([RedGPU](https://x.com/redcamel15/status/2114606572165046472)).
5. **Wind:** a global deterministic gust field for coherent patch motion, plus a local velocity grid with motors for interaction ([vidar_0208](https://x.com/vidar_0208/status/2119535587631743024)).
6. **Light:** two-sided transmission for backlight (already in the repo). The visibility-buffer opaque path keeps shading cost per pixel rather than per overlapping blade ([HFW](https://www.guerrilla-games.com/read/adventures-with-deferred-texturing-in-horizon-forbidden-west)).
7. **Shadows:** grass self-shadowing comes from cheap contact shadows or AO, not cascades. Cascades see grass only in cached and amortized form ([@andkalysh](https://x.com/andkalysh/status/2116230312350957919)).
8. **Validation:** measure a **windy static-camera shimmer metric** with and without TAA. Measure overdraw at ground level.
