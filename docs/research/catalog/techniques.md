# Cutting-edge techniques by area

New techniques and sources not covered by the [survey](../2026-12-survey.md) or the root [`research/`](../../../research/README.md) library. Each item says what it is, why it matters for our reference scenes, and its wgpu status. "Ref scenes" are the [plan's reference images](../../design/lod-and-detail.md).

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

## Round 2 additions: practical water, fluids, snow, texturing, rain, cheap tricks

Added 2026-12-10 (evening). Simple techniques are included on purpose: many of these cost almost nothing and are the difference between "game" and "real". [materials.md](../../design/materials.md) already plans wet film, snow layers, height blending, triplanar and stochastic tiling as concepts. The rows below add the concrete recipes and sources.

### Water tricks

| Technique | What | Why for us | wgpu | Sources |
|---|---|---|---|---|
| **Cascaded FFT with crossover windows** | Three 128² cascades (384 / 72 / 13.5 m) with smoothstep windows that sum to 1. JONSWAP spectrum in SI units. Modes relax toward the target spectrum, so there are no pops. | Open ocean and lakes at 0.19 ms solver cost (claimed) | WGSL; workgroup-shared radix-2 | [Directed Ocean article](https://x.com/jgrebski/status/2127524438006530380) · [MIT repo](https://github.com/directed-games/directed-ocean) |
| **Jacobian foam with persistence** | Foam where the displacement Jacobian folds, written into ping-pong buffers that advect and decay (about 1.9 s) | Whitecaps that streak and fade instead of flickering | Compute | same |
| **Choppy-wave height query** | 4 fixed-point iterations of `q = p − D(q).xz` to find the surface under a world point | Buoyancy and a water query service on displaced waves, with no CPU readback | Compute | same |
| **Shoreline foam from a depth field** | Foam and wave damping driven by water depth (a baked depth probe), with a "max depth" threshold | Coastal cliffs and beaches. Our terrain height is already a GPU field, so there's no bake. | Shader | [Crest: Shorelines & Shallows](https://docs.crest.waveharmonic.com/Manual/Simulation/ShallowsAndShorelines.html) · [Crest foam](https://docs.crest.waveharmonic.com/Manual/Appearance/Foam.html) · [Crest repo](https://github.com/wave-harmonic/crest) |
| **Computed flow maps plus two-phase advection** | Flow velocity from uniform stream, potential flow past rocks and eddies. Two half-cycle-offset texture phases, cross-faded, with per-pixel noise (Vlachos, Portal 2). | Streams and rivers on generated terrain; debris follows the same field | Shader | [@vidar_0208](https://x.com/vidar_0208/status/2129864184225509480) |
| **Area-ratio caustics** | Refract a dense grid of sun rays through the water surface onto the floor. Brightness = before-area / after-area via `dFdx`/`dFdy`. | Shallow pools and creek beds (alpine pool, creek scenes) | Render pass plus derivatives; core | [Evan Wallace's write-up](https://medium.com/@evanwallace/rendering-realtime-caustics-in-webgl-2a99a29a0b2c) · [WebGL Water demo](https://madebyevan.com/webgl-water/) |
| **Beer–Lambert shallows** | Absorb by water depth over the seabed, so shallow sand goes turquoise and then deep teal | Every coast; nearly free | Shader | [Directed Ocean article](https://x.com/jgrebski/status/2127524438006530380) |
| **Open-source water references** | Crest (Unity), Acerola's FFT water, GodotOceanWaves, jeantimex webgpu-water | Readable implementations to compare against | — | [List post](https://x.com/BeyondTheBoxCN/status/2130444818308325544): [crest](https://github.com/wave-harmonic/crest), [GarrettGunnell/Water](https://github.com/GarrettGunnell/Water), [GodotOceanWaves](https://github.com/2Retr0/GodotOceanWaves), [webgpu-water](https://github.com/jeantimex/webgpu-water) (licenses unchecked) |

### Efficient fluid simulation

| Method | Best for | Practical notes | wgpu | Sources |
|---|---|---|---|---|
| **Eulerian grid (stable fluids)** | Smoke, steam, dust, fire | Warm-start pressure across frames. Dye at higher resolution than velocity. Dissipation instead of diffusion. Vorticity confinement for swirl. | Compute, ping-pong textures | [VL_Shch article](https://x.com/VL_Shch/status/2127848190577930744) · [interactive edition](https://vlsch.com/blog/fluid-simulation-navier-stokes) |
| **Multigrid grid solver** | 256³ smoke at interactive rates | Converges much faster than plain Jacobi at high resolution | WebGPU compute | [Bercon/roquefort](https://github.com/Bercon/roquefort) |
| **Wavelet turbulence** | Adding sub-grid detail to a coarse sim | A post-process that synthesizes missing high-frequency energy, temporally coherent | Compute | [Kim et al. 2008 PDF](https://cgl.ethz.ch/Downloads/Publications/Papers/2008/Kim08/Kim08.pdf) · [ACM](https://dl.acm.org/doi/10.1145/1399504.1360649) · [source](https://www.cs.cornell.edu/~tedkim/WTURB/source.html) |
| **SPH** | Splashes and local liquid | GPU neighbour search through a spatial hash plus sort. VRCFluid uses a **sparse hash grid** so fluid can exist anywhere and meshes the surface with marching cubes (claimed: 1M particles). | Compute; sort with prefix-sum | [Sebastian Lague Fluid-Sim](https://github.com/SebLague/Fluid-Sim/) · [VRCFluid thread](https://x.com/Michael_Moroz_/status/2114634068318883866) |
| **MLS-MPM** | Local liquids without neighbour search | About 100k particles on integrated GPUs and about 300k on decent ones (claimed). Particle-to-grid uses `atomicAdd`. | Compute; WGSL atomics are i32/u32 only, so fixed-point accumulation is needed (also deterministic) | [WebGPU-Ocean](https://github.com/matsuoka-601/webgpu-ocean) · [Splash](https://github.com/matsuoka-601/Splash) (MIT) |
| **PIC/FLIP and APIC** | Sloshing volumes, whitewater | Staggered MAC grid with red-black Gauss–Seidel. Globes runs 128³ with about 4M particles on an RTX 4090 at 80–120 fps (claimed). | Compute | [jeantimex/fluid](https://github.com/jeantimex/fluid) (MIT) · [willwaltz/globes](https://github.com/willwaltz/globes) (MIT) |
| **Shallow water plus FFT** | Rivers, floods, coasts at world scale | Already in techniques.md Water (Jeschke–Wojtan) | — | see above |

**Rule of thumb for us:**
- Grid smoke is for weather and effects.
- Shallow water is for terrain-coupled water.
- MPM or SPH is only for local splash zones near the camera or actors, on a sparse hash keyed like our tiles.
- Every scatter uses fixed-point atomics so deterministic mode holds.

### Snow, sand and mud deformation

| Technique | What | Sources |
|---|---|---|
| **Deferred deformation heightmap** | One 1024² 32-bit map (4 MB) around the player. A compute shader writes deformer heights; snow rendering **clamps against the snow height when sampling**. That gives a trail depression plus raised edges, and a fill shader refills tracks during blizzards. It scales to dozens of NPCs. | [GPU Pro 7, Rise of the Tomb Raider (preview PDF)](https://api.pageplace.de/preview/DT0400.9781498742542_A37765478/preview-9781498742542_A37765478.pdf) · [O'Reilly chapter](https://www.oreilly.com/library/view/gpu-pro-7/9781498742542/chapter-07.html) |
| **Runtime heightmap plus relief mapping or tessellation** | Footprints treated as low-frequency displacement, shaded with relief mapping on consoles | [Batman: Arkham Origins, GDC 2014](https://colinbarrebrisebois.com/wp-content/uploads/2022/06/gdc2014-deformable_snow_rendering.pdf) · [GDC Vault](https://www.gdcvault.com/play/1020177/Deformable-Snow-Rendering-in-Batman) |

For us, the same camera-centred deformation map serves snow, sand and mud. It's the persistent counterpart of the wind interaction grid. It must be keyed in body-fixed space so it survives sector rebasing.

### Terrain texturing, rocks and cliffs

| Technique | What | Sources |
|---|---|---|
| **Hex-tiling** | Three hex-tile samples with exponentiated barycentric weights (γ≈7) and a contrast S-curve. It samples the **original** texture, so there's no Heitz–Neyret precompute. Normal-map tiles can be randomly rotated. | [Mikkelsen, JCGT 2022](https://jcgt.org/published/0011/03/05/) · [demo code](https://github.com/mmikk/hextile-demo) |
| **Terrain–object blend** | Objects sample the terrain material triplanar in a distance band and lerp their normal toward the terrain normal | [@TheRealEricHu](https://x.com/TheRealEricHu/status/2123389969062633652) |
| **Cliff meshes generated from the heightfield** | Detect steep slopes, then generate lightweight cliff meshes (positions and normals only) shaded with the terrain's own materials | [Far Cry 5 terrain rendering, GDC 2018](https://ubm-twvideo01.s3.amazonaws.com/o1/vault/gdc2018/presentations/TerrainRenderingFarCry5.pdf) · [notes](https://wolfand11.github.io/blogs/graphics/TerrainRenderingInFarCry5.html) |
| **Sphere-space with triplanar** | NMS simulates in sphere space, stores voxels on a cube, and textures with triplanar | [NMS GDC 2017 talk](https://www.youtube.com/watch?v=sCRzxEEcO2Y) · [notes](https://blather-rinse-repeat.blogspot.com/2018/11/gdc-2017-part-ii-main-conference-notes.html) |
| **Close-range displacement** | Nanite tessellation for rock, bark and snow | [Karis blog series](https://graphicrants.blogspot.com/2026/02/nanite-tessellation.html) |

### Rain and wetness

| Technique | What | Sources |
|---|---|---|
| **Porosity-driven wet BRDF** | Wet albedo = dry × lerp(1, 0.2, porosity) by wet level. Gloss blends toward water using the same factor. Smooth or metal surfaces don't darken but get a thin water layer. | [Lagarde, Water drop 3b](https://seblagarde.wordpress.com/2013/04/14/water-drop-3b-physically-based-wet-surfaces/) · [3a](https://seblagarde.wordpress.com/2013/03/19/water-drop-3a-physically-based-wet-surfaces/) |
| **Four ground states** | Dry, wet, drenched, puddle (Nakamae et al.). Puddles flatten the normal and set gloss to 1, and they persist after rain stops. A wet level rises and dries over time. | [Lagarde, Water drop 2b](https://seblagarde.wordpress.com/2013/01/03/water-drop-2b-dynamic-rain-and-its-effects/) · [observation post](https://seblagarde.wordpress.com/2012/12/10/observe-rainy-world/) |

These map directly onto materials.md's wet film: porosity comes from the simulator's material database, and puddles come from wetness × flatness × local concavity. Because our terrain is a field, puddle placement can be procedural instead of painted.

### Cheap tricks that look expensive

- **Rounded foliage normals** (believed: normals blended toward a canopy sphere; the post says only "round out the normals") give soft canopy lighting ([@iced_coffee_dev](https://x.com/iced_coffee_dev/status/2104596296682365085)).
- **CPU/GPU-identical noise** means gameplay, particles and grass agree on wind with no readback ([@iced_coffee_dev](https://x.com/iced_coffee_dev/status/2104596303195799873)).
- **Contact shadows** for small-scale grounding, common in breakdowns (for example [this thread](https://x.com/iced_coffee_dev/status/2104596311161139203)).
- **Renormalized normal mips for water and foam** stop horizon shimmer ([Directed Ocean](https://x.com/jgrebski/status/2127524438006530380)).
- **BC-compress generated textures in the generating shader.** It can be *faster* than writing uncompressed, because bandwidth dominates ([@SebAaltonen](https://x.com/SebAaltonen/status/2125348973150109752)).
- **Two-phase flow-map cross-fade with per-pixel phase noise** ([@vidar_0208](https://x.com/vidar_0208/status/2129864184225509480)).
- **Near-camera fog hurts contrast.** Start fog at a distance ([@ThreatInteract](https://x.com/ThreatInteract/status/2128284472332476504); opinion, believed sound).

### More GI and pipeline references found this round

- **Lumen Lite** (an irradiance field with probe occlusion and auto-placed clipmap probes; claimed 2× faster than Lumen High): [@EpicShaders](https://x.com/EpicShaders/status/2070573554135953556), [UE 5.8 notes](https://dev.epicgames.com/documentation/unreal-engine/unreal-engine-5-8-release-notes#lumenlite(beta)).
- **Journey to Lumen** (what Epic tried and discarded): [knarkowicz](https://knarkowicz.wordpress.com/2022/08/18/journey-to-lumen/).
- **WebGPU probe GI, explained:** [Maxime Heckel](https://blog.maximeheckel.com/posts/lighting-that-feels-just-right/).
- **Variable-rate tracing for ReSTIR GI:** [blog](https://mateuszkolodziejczyk00.github.io/2025/06/18/variable-rate-tracing-restir-gi.html).
- **Path tracing perf best practices:** [NVIDIA whitepaper](https://github.com/NVIDIA-RTX/Whitepapers/tree/main/pt_performance_whitepaper).
- **Render graphs:** [practical, efficient render graphs](https://ipotrick.github.io/site/blogs/practical-efficient-rendergraphs/). Relevant to the system.md frame graph.
- **Animated skinned heightfields:** [DASHR (Tom Forsyth)](https://github.com/tomforsyth1000/DASHR). Unreviewed; it may suit creature or terrain-like surfaces.
- **OIT shading-rate reduction:** [STA-OIT](https://www.tobias-franke.eu/publications/tsopouridis26stafoit/index.html), for the undesigned OIT path.
- **Ray tracing large dynamic worlds** (RT-MLAS, TetCage): [AMD GPC 2026 slides](https://gpuopen.com/download/GPC2026_Ray_Tracing_Large_Dynamic_Game_Worlds_on_AMD_GPUs.pdf). DXR- and Vulkan-specific; Watch.

## Round 3 additions (2026-12-11, from @ptb_games's repos)

These came from following the account in [x-showcase #41](x-showcase.md). The hair converter itself is a game-track item and isn't covered here. The author's MIT kits next to it are directly relevant to the engine. We read the READMEs on 2026-12-11; we haven't read or run the code.

| Technique | What | Where it fits | wgpu notes | Source |
|---|---|---|---|---|
| **Deterministic GTAO** | XeGTAO march with **fixed slice directions** on every pixel and every frame, no temporal history, a real normal buffer, a depth+normal bilateral filter, and the result applied to the ambient term only. The README argues SSAO "shimmer" in motion is spatial noise locked to the screen, not a temporal bug. | A still camera gives a bit-identical AO buffer, which is what headless and RL batches need. It also removes an AO source from the shimmer metric. Trade-off: fixed directions can show banding, so the bilateral filter has to hide the angular structure. | Plain compute/fragment; no features needed | [gtao-kit](https://github.com/vibegameengine/gtao-kit) (MIT) · [XeGTAO](https://github.com/GameTechDev/XeGTAO) |
| **GPU-selected terrain quadtree with a density map** | The heightfield is baked by compute from a user function. The quadtree is selected on the GPU every frame. Mesh density follows distance **and a painted density map**, so roads, water and carved ground get refined while flat ground stays coarse. A finer patch snaps its vertices to the coarser grid before the boundary, so there are no stitching meshes. Shadow passes take each vertex's level from the main view, not from the shadow camera, so the shadow caster has the same shape as the visible surface. That's our reading of why; the README states only the rule. | A small, readable reference for our tile selection. The density map is a cheap way for the planet adapter to request refinement where gameplay or simulation features are (rivers, roads, craters). View-based LOD for shadow casters is a rule we should copy. | Compute plus indirect draws | [terrain-kit](https://github.com/vibegameengine/terrain-kit) (MIT; three.js ≥ 0.185 WebGPU) |
| **Retained GPU-driven scene** | Draws are recorded once as render bundles. Transforms live in one storage buffer, holding the current and previous matrices for motion vectors. Dirty journals upload only what moved, and frustum culling in compute writes indirect args. Claimed 30.1 → 56.9 fps on a city of 12,801 meshes in Chrome. | Confirms that our gpu seam should treat render bundles, a GPUScene buffer and GPU culling as the default path, not an optimization. It's useful as a WebGPU-specific data point. | wgpu has `RenderBundle` and `multi_draw_indirect`; the latter isn't on every backend (verify) | [vibegameengine/three.js](https://github.com/vibegameengine/three.js) (MIT, r182 fork) |

## Round 4 additions (2026-12-11, from @Bk23544 and @r4nM4_64)

Details and links are in [x-showcase #42 and #43](x-showcase.md). All numbers are claimed by their authors. Neither item has public code.

| Technique | What | Where it fits | wgpu notes | Source |
|---|---|---|---|---|
| **Per-blade compute pre-pass for grass** | Anything that depends only on blade position runs **once per blade in compute**: terrain height, wind sample, bend, LOD pick, frustum and distance cull. It writes a compact instance buffer, with **one list per LOD**, plus indirect args. The vertex shader only reads its blade record and shapes the vertex along the blade. Grassworks claims an 80% cut in that per-vertex work and ~10% GPU on an M1 at 4K. Merging ~450 per-tile draws into 4 per-LOD draws took CPU from ~10 ms to 5.7 ms. | This is our grass path: tile keys feed the cull pass, which reads the ~10-byte instances (#7), and the vertex shader does lookups only. Wind must come from the shared CPU/GPU noise (#38) so a terrain-and-water query service sees the same wind. | Compute → atomic append per LOD → `draw_indirect` per LOD (`multi_draw_indirect` if available). For bit-exact headless frames, compact with a prefix sum instead of an atomic append, or rely on opaque, depth-tested blades being order-independent. | [Bk23544 step 1](https://x.com/Bk23544/status/2131016366098723133) · [step 2](https://x.com/Bk23544/status/2131409529007227309) |
| **2.5D fire and smoke (2D sim on a camera-facing plane)** | One small 2D Eulerian grid per emitter (stable fluids, buoyancy, vorticity), drawn on a quad that turns to face the camera. 3D forces such as wind and emitter motion are projected into the plane, with noise standing in for the lost axis. Nearby 3D objects become obstacles via an SDF or depth projection onto the plane. The pressure solve can be a 2-pass separable Poisson filter instead of Jacobi: claimed ~95 µs per step vs 418 µs at 128² on a GTX 1060. | Cheap volumetric-looking torches, campfires, braziers and chimneys in the game track. It reacts to the world wind field and to objects; baked flipbooks don't. Full 3D (GPU Gems 3 ch. 30 style) is kept for hero effects only. | Ping-pong `Rgba16Float` storage textures in compute, with no atomics. **Headless:** with a fixed dt, fixed iterations and seeded noise it's deterministic on a given backend, but the state depends on the view, because the plane follows the camera. Research runs should therefore pin the plane orientation per emitter (world-facing) or to one primary camera, so multi-camera captures agree. | [rAnMA demo](https://x.com/r4nM4_64/status/2131405339463762232) · [Ubisoft Torch 2.5D, SCA 2020](https://www.youtube.com/watch?v=_3eyPUyqluc) · [paper](https://shahinrabbani.ca/uploads/8/9/0/5/89055470/fast_eulerian_fluid_simulation_in_games_using_poisson_filters.pdf) · [Compact Poisson Filters 2022](https://dl.acm.org/doi/fullHtml/10.1145/3528233.3530737) · [FluidNinja](https://majorsmash.github.io/fnl-docs-v2/descriptors/ninjalive2-params/) · [FluXY](https://www.virtualmethodstudio.com/fluxy/docs/index.html) |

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
