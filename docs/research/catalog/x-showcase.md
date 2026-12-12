# X showcase: impressive posts and how they were done

Read 2026-12-10. Each entry gives the post with its like count, what it shows, how it was done (from the author's own thread or a linked primary source), any code or paper, how it applies to us, and a verdict. Numbers are **claimed** unless marked **verified**. Sorted by area. In each area the most useful entries come first.

---

## Terrain and planets

### 1. Erosion filter: eroded mountains without simulation (runevision, 815 likes)
- **Post:** https://x.com/runevision/status/2038902062251970679 (2026-03-31)
- **Shows:** branching gullies and sharp ridges that look like hydraulic erosion, evaluated per point.
- **How (verified):** [blog post](https://blog.runevision.com/2026/03/fast-and-gorgeous-erosion-filter.html).
  - It's a special kind of noise built from the gradient of an input height function. Stripe patterns are aligned to the slope direction inside blended grid cells.
  - Each octave adds ridges and creases and masks where later gullies can act. A shaping function on the slope removes the folds that appear near peaks and valleys.
  - It works as a filter on any height function. Every point is evaluated in isolation, so it's "fast, GPU-friendly, and trivial to generate in chunks."
  - It builds on Clay John's 2018 "Eroded Terrain Noise" Shadertoy and Fewes' 2023 version.
- **Code:** Shadertoy sources are linked from the blog. The license is **Mozilla Public License 2.0**. Ports exist for Unity Burst, Unity Shader Graph, Hytale Worldgen v2 and a Minecraft mod.
- **Applicability:** This is exactly the shape of our GPU refinement providers ([lod-and-detail §5.1](../../design/lod-and-detail.md)). It's a pure function of (seed, position), works at any level, and needs no neighbour simulation. Running it on top of the simulator's coarse heights would make eroded ridgelines on the autumn and alpine reference scenes cheap.
- **wgpu:** plain WGSL arithmetic; no special features.
- **Verdict:** **Adopt the idea, prototype first.** Use it as the first "detail amplification" refiner. MPL-2.0 is file-level copyleft, so either keep a ported file under MPL or write a clean-room version from the blog's description. That is a decision to make.

### 2. Planetary engine from GIS data (topotoylabs: 255, 232, 216, 92 and 1049 likes)
- **Posts:**
  - [I/O stutter and cache thrashing](https://x.com/topotoylabs/status/2004471262471438578)
  - [Edge-length raster quadtree splitting with frustum and horizon culling](https://x.com/topotoylabs/status/1989910912526946675)
  - [Bruneton LUTs in Vulkan](https://x.com/topotoylabs/status/2005371441919775213)
  - [Standard vs relaxed cube-sphere](https://x.com/topotoylabs/status/2001838761991139446)
  - [Inverse needs Newton](https://x.com/topotoylabs/status/2001840748648677426)
  - [Corner density math](https://x.com/topotoylabs/status/2001839919006896228)
  - [Tile sizing math](https://x.com/topotoylabs/status/2003340907815551403)
  - [80 GB hierarchical terrain](https://x.com/topotoylabs/status/2003143508765610198)
  - [Ocean projected grid with horizon conic clipping](https://x.com/topotoylabs/status/2016761349267653090)
  - [Horizon clamp trick](https://x.com/topotoylabs/status/2016865148112105646)
  - [GPU elevation read-back for physics](https://x.com/topotoylabs/status/2026409826956271884)
  - [Elevation cache shared with render tiles](https://x.com/topotoylabs/status/2021938587088863420)
  - [Voxel GI cache](https://x.com/topotoylabs/status/2128295127890173985)
- **Shows:** a solo custom Vulkan engine streaming a whole Earth from GIS data with procedural GPU detail, ocean, atmosphere and physics.
- **How (from the author's threads):**
  - **Cube-sphere mapping.** Plain normalization compresses corner cells to about 43% of centre size, a 2.3× density difference across one face. A "relaxed" (NASA) projection gives nearly uniform cells. Its inverse (sphere → cube UV) has no closed form, so it uses 8 Newton-Raphson steps.
  - **Tile sizing.** Earth at 1296000 equator samples is 216000 samples per face side. 192 px tiles at quadtree level 10 fit better than 2048-tile levels, which oversample.
  - **Storage.** The full hierarchy, down to 1 px per face, is 80 GB after quantization and delta compression.
  - **Ocean.** A screen-space projected grid is projected onto the sphere. Vertices above the horizon are clamped to the horizon line (a conic section in screen space), which makes sky triangles zero-area so the rasterizer trims them.
  - **Physics.** An elevation cache reads terrain (GIS plus procedural GPU detail) back from the GPU, only near active actors. It reuses the render tile cache.
  - **Stutter.** He reports I/O stutter and cache thrashing as the main fight once streaming worked.
- **Code:** none public.
- **Applicability:** High.
  - Our core-model (retired) fixes tile keys (face, level, x, y) but not the cube-to-sphere mapping. That mapping decides texel uniformity, provider cost and the error metric's behaviour near cube corners.
  - The GPU read-back elevation cache is one concrete design for **F13 game queries**: "match the finest terrain level regardless of render LOD".
  - The projected-grid ocean is a cheap planetary ocean baseline.
- **Verdict:** **Adopt** a non-normalized cube-sphere mapping decision (see must-integrate). **Prototype** the projected-grid ocean. **Reference** for F13.

### 3. Six Ways to Draw Vangers with WebGPU (Dzmitry Malyshau / kvark, the wgpu creator; shared by @ssh4net, 33 likes)
- **Post:** https://x.com/ssh4net/status/2089973794362515492 (2026-08-19)
- **Paper (verified):** https://arxiv.org/abs/2608.17390 (submitted to JCGT). **Code:** https://github.com/kvark/vange-rs, tag `terrain-paper`, Apache-2.0.
- **What:** six terrain methods compared in one wgpu/WGSL engine on editable two-layer (cave) heightfields, all scored against a CPU ray cast:
  - height-field ray marching;
  - voxel-accelerated ray marching;
  - sliced proxies;
  - per-sample bars;
  - compute scattering;
  - a fitted TIN mesh.
- **Findings:**
  - From the top-down camera the six look interchangeable.
  - At eye-level horizons they don't. Scattering loses coverage, slicing shows bands, and an over-simplified mesh can miss a wall.
  - The greedy TIN had the lowest mean frame time on every device. But making it editable kept 319 MiB of GPU geometry and 535 MiB of CPU triangulation.
- **Applicability:** It's the only rigorous terrain comparison we found written against **our exact API** (wgpu + WGSL). It also comes with a one-command measurement protocol. Its central lesson: always judge terrain LOD at grazing horizons against a reference. That matches our golden-image and reference-renderer plan, and it applies to caves and overhangs (voxel track).
- **Verdict:** **Reference, high value.** Read the harness before building our terrain benchmarks, and reuse its scoring method.

### 4. GPU-driven terrain LOD in wgpu (but0n0, 785 likes)
- **Post:** https://x.com/but0n0/status/2020375265822798290: "GPU-driven LOD rendering for large-scale terrain and temple structures #wgpu #webgpu".
- **How:** video only, no write-up found.
- **Verdict:** **Watch.** It's evidence that GPU-driven terrain LOD is achievable on wgpu, but nothing reusable.

### 5. RedGPU 4.4 WebGPU open world (redcamel15, 263 likes)
- **Post:** https://x.com/redcamel15/status/2114606572165046472. **Code:** https://github.com/redcamel/RedGPU. **Demos:** https://redcamel.github.io/RedGPU/examples/
- **How (from the author's post):**
  - **Terrain:** async 16-bit heightmap tile streaming with a global heightmap fallback, continuous geomorphing LOD, GPU frustum and occlusion culling, 4-layer PBR splatting with stochastic tiling, and virtual-texture atlas baking.
  - **Vegetation:** GPU procedural scattering driven by layer weights and slope. Three mesh LODs plus runtime-baked octahedral impostors with dithered crossfade. Chunk-streamed grass blended toward the terrain ground colour.
  - **Wind:** one global wind manager drives both foliage sway and lake waves.
- **Applicability:** a working checklist of the "standard modern" open-world feature set on WebGPU. Our design already covers most of it. The useful details are stochastic tiling (texture repetition), grass blended toward the terrain ground colour (near-to-far continuity), and wind shared with water.
- **Verdict:** **Reference.**

### 6. Demiurge and friends: open-source procedural systems (owenyuwono, 1261 likes; summary by @TokenGremlin, 483)
- **Posts:** https://x.com/owenyuwono/status/2087813358867394971 · https://x.com/TokenGremlin/status/2087930885060309202
- **Code:**
  - [demiurge](https://github.com/owenyuwono/demiurge): a planet built from tectonic plates; uplift drives erosion, which drives climate, biomes, wind and weather; orbit-to-surface.
  - [poseidon](https://github.com/owenyuwono/poseidon): WebGPU FFT ocean.
  - [gaia](https://github.com/owenyuwono/gaia): grass from a deterministic "genome".
  - [dryad](https://github.com/owenyuwono/dryad): physics- and seed-driven trees; the author pitches it as an open-source SpeedTree for three.js.
  - [tiamat](https://github.com/owenyuwono/tiamat): about 100k-particle SPH water.
- **Applicability:** Gaia and Dryad are the interesting ones. They make plants from compact deterministic recipes, which is our provider model. Demiurge overlaps with Hudson's simulator rather than the renderer.
- **Verdict:** **Reference.** Mine Dryad for tree recipe parameters when we build the tree provider. Licenses not checked yet.

---

### 57. Smart World: terrain as a pure function of position and seed, with connected rivers (SamGCoder, same repo as #55)
- **Post:** the app post https://x.com/SamGCoder/status/2129637422363521341 (107 likes). The terrain module is not described in the post; we read it in [SamG-Coder/SmartCore](https://github.com/SamG-Coder/SmartCore) `src/SmartWorld/` at `9b09130`. **MIT.** Not built; C# only.
- **How it works** (README sections; code in `Generation/`, `Maps/`):
  - **Nothing stored, nothing simulated.** A spot's height depends on the spot and the seed, so any square can be asked for in any order on any thread. Measured by the author: two adjacent squares differ along their shared edge by **0 mm**; the same seed in a fresh world gives the same square "to the bit"; the same 24 km map drawn by a JIT and a native build differs by 3 dots of 1,440,000 (README "What was measured").
  - **Five layers, each reading only the earlier ones** (`Maps/BiomeMap.cs` assembles them): (1) land and sea, (2) drainage, (3) climate, (4) biomes, (5) the lie of the ground.
  - **Land is "as high as it is far from the nearest sea"** (`Generation/Continents.cs`): seas are long rounded shapes, one big one per 7 km cell plus four smaller ones for bays, bent three times. Distance to a set of shapes has no local minimum away from the shapes, so every point on land has a way down to the sea.
  - **Rivers without tracing** (`Generation/Drainage.cs:21-29`): one point per cell of a 300 m honeycomb, each sends water to one of its six neighbours that is lower, preferring low-lying land (steep: straight down; flat: wander). A valley's size is the longest way down to it, counted nine points upstream at most, so any piece of the world can compute it alone. Three points make a stream; nine make a river 22 m wide. Result over four seeds: 83% to 100% of land points drain to the sea, 0 river beds rise, 0 rivers narrow downstream.
  - **Level of detail without seams:** broad layers are computed on an 8 m grid (fine squares) or 32 m (coarse) and interpolated (`Maps/BiomeMap.cs:35-37`). Against the true ground a 1 m square was out by 1.7 cm at most and a 16 m square by 3 to 13 cm.
  - **Cost (author's machine, 16 processors):** a 3.2 m square at 5 cm (4,225 points) 1.5 ms on one core; 128 m at 1 m 6.2 ms; 2 km at 16 m 11.3 ms; a 24 km, 1200×1200 map 0.7 s on all cores.
  - **Climate:** 2.8 degrees colder per 100 m up, wetter against mountains and beside water; eleven Whittaker biomes plus five the ground decides (sea, beach, marsh, bare rock, snow).
- **Limits (README):** no terrain shadows, water is only a height (no flow or waves), mountains are ridges between valleys 300 m apart with no cliffs or caves, no rain shadow, and ice cap can sit a few kilometres from jungle.
- **For us:** it states the contract our deterministic terrain needs: tile-independent, order-independent, bit-reproducible, with a stated error between LODs. The drainage rule (always flow to a lower neighbour; size = bounded upstream count) gives connected rivers without a global pass, which suits streamed tiles.
- **Verdict:** **Adopt** the contract and the per-tile seam test; **Prototype** the drainage rule beside runevision's erosion filter (#1).

## Grass, foliage, wind

### 7. 256 million grass blades at 10 bytes each (Panos Karabelas, Spartan Engine, 390 likes)
- **Posts:**
  - [256M blades](https://x.com/panoskarabelas/status/2003067464091869185)
  - [5M Ghost-of-Tsushima-style blades over 9.6 km², about 40 FPS](https://x.com/panoskarabelas/status/1907002372229873895)
  - [Segment LOD 6/2/1](https://x.com/panoskarabelas/status/1900589408551579864)
  - [GPU-driven with one geometry buffer, bindless and an uber shader](https://x.com/panoskarabelas/status/2020500420502650896)
  - [meshoptimizer LOD function with locked edges for terrain tiles](https://x.com/panoskarabelas/status/1946040435597861306)
- **Engine:** https://github.com/PanosK92/SpartanEngine. It describes itself as a bindless, GPU-driven renderer with path-traced GI and hardware ray tracing.
- **How (from the author):**
  - Blades are **single-sided**; the back-face normal is computed in the shader from `SV_IsFrontFace`.
  - Each instance packs to **10 bytes**.
  - Blade LOD reduces segment count (6 → 2 → 1) instead of mesh simplification. A generic simplifier would delete small meshes.
  - Next steps he lists: streaming and mesh-shader generation of the instance buffer per terrain tile.
- **Applicability:** It gives us a concrete instance budget. 256M × 10 B ≈ 2.6 GB, so streaming per tile is mandatory at that density. Our near-field grass tier should pick a packed instance format early: quantized position within the tile, height, bend, yaw, a seed for colour, and a clump id.
- **wgpu:** `@builtin(front_facing)` exists in WGSL; no special features needed.
- **Verdict:** **Adopt** single-sided blades, packed instances and segment LOD. **Reference** for density targets.

### 8. Wind as a simulated field, not a sine (vidar_0208, 84 likes)
- **Post:** https://x.com/vidar_0208/status/2119535587631743024 (2026-11-08)
- **How (from the author, porting an unnamed Unity project to WebGL2):**
  - A 32×16×32 grid of 1 m wind-velocity cells follows the camera.
  - The grid contents shift when the camera crosses a cell, so the wind stays fixed in the world.
  - Each step diffuses three passes toward the 6-neighbour average.
  - "Motors" add velocity: omni (blast), directional, vortex, and moving (a character or a rolling rock).
  - Velocity advects forward then backward.
  - There's no damping term. Wind fades by spreading thin, and values below a 1/4096 fixed-point step are cut to zero.
  - Grass samples the grid at its root and bends up to 72°.
  - The source used compute plus atomic-add scatter. The port rewrote it as a gather over a 2-cell neighbourhood.
- **Applicability:** This fills our [lod-and-detail §4](../../design/lod-and-detail.md) "interaction displacement field" with a design that works for every effect at once.
  - Keep the global wind as a deterministic function of (position, time).
  - Add this local velocity grid as a near-camera additive term that features write "motors" into.
  - Deterministic mode needs the gather formulation (no float atomics), or fixed-point atomics like the source.
- **wgpu:** compute plus i32 atomics are available everywhere; a 3D storage texture or buffer works.
- **Verdict:** **Adopt** as the interaction layer.

### 9. Ghost-of-Tsushima-style grass on WebGPU, with an honest cost report (TAbrodi, 71 likes; mingjyunhung, 530 likes)
- **Posts:** https://x.com/TAbrodi/status/2045178621451747446 · https://x.com/mingjyunhung/status/2003470501273092461
- **How (TAbrodi):**
  - Compute generates per-blade data (position, height, bend, clumping, wind response).
  - Tiles are arranged around the camera with LOD.
  - Nearby blades share wind, so whole patches move together.
  - He reports 5–6 M on-screen triangles, which he calls "way too heavy" next to billboards for far grass.
- **Applicability:** It confirms that the look comes from **clumping plus coherent patch wind**, and the cost from far blades. That supports our aggregate-first plan: far grass should be coverage shading, never blades. The repo's [vegetation research](../../../research/vegetation.md) already cites the GoT talk and AMD's mesh-shader grass. This adds an independent cost data point.
- **Verdict:** **Reference.**

### 10. Octahedral impostors with overdraw trimming (Gsimone, 725 likes; transmet64, 498 likes)
- **Posts:** https://x.com/Gsimone/status/1982952134795538515 (applies "dietsprite" to a generated octahedral impostor to cut overdraw) · https://x.com/transmet64/status/2130455123100934406 (an octahedral impostor system with a bake tool, added to GTA V modding)
- **Applicability:** For our impostor tier, fit the impostor card's polygon tightly to the alpha silhouette rather than drawing a full quad. That cuts overdraw in dense canopy. It also echoes RedGPU's dithered crossfade (#5).
- **Verdict:** **Adopt** tight-fit impostor geometry when we cook impostors.

### 42. Grassworks 2.0: a once-per-blade compute pre-pass, then one draw per LOD (Bk23544, 24 likes, 14 bookmarks)
- **Posts:**
  - [Grassworks 2.0, step 1: per-blade compute](https://x.com/Bk23544/status/2131016366098723133) (Dec 10, 8:21 AM ET; 28 s video of a wind-blown field).
  - [Step 2: draw-call compaction](https://x.com/Bk23544/status/2131409529007227309) (Dec 11, 10:23 AM ET).
  - [Plan post](https://x.com/Bk23544/status/2130704416131141728) (Dec 9). It says v1 "doesn't use compute shaders at all".
- **Shows:** Three.js Grassworks (WebGPU + TSL). v1 is tile-based, camera-relative instanced grass with 4 LODs per tile.
- **How (from the author):**
  - **Step 1:** in v1, every vertex of a blade redid the same per-blade work in the vertex shader. That work included the terrain height lookup, wind noise, blade bend, LOD and frustum checks "and many more". He moved it into a compute shader that runs once per blade. He says this cuts those calculations by 80% and that the compute pass costs less than it saves.
  - **Step 2:** v1 issued one draw per tile, about 450 tiles on screen. The compute pass now appends every visible blade to one list per LOD, and each list is drawn once. That's 4 draws instead of 450.
- **Numbers (claimed, M1 Mac):**
  - Step 1: about 10% faster on the GPU at 4K, same settings and fixed-camera run.
  - Step 2: CPU frame time went from about 10 ms to 5.7 ms, of which about 4.3 ms had been draw submission. No fps change, since the GPU is the limit.
  - Goal for 2.0: 30–40% faster with identical visuals, to make room for a heavier "new grass type". Nothing is published about the new type yet; a reply says visuals will come "soon".
- **Code:** none. **Grassworks is commercial:** [$100 one-time, lifetime access](https://grassworks.techredux.co/), and owners get 2.0 free. It's sold by his agency Tech Redux. No public repo or licence. [Docs](https://grassworks.techredux.co/docs/grass) cover the features, not the internals.
- **For us:** this is the textbook GPU-driven grass split, as in Ghost of Tsushima and #7 Spartan. Per-blade work belongs in a cull-and-expand compute pass that writes a compact instance buffer plus indirect args. The vertex shader only looks things up. It's useful as a fresh data point: the step-1 gain is modest (~10%, claimed), and most of the win comes from cutting draw calls. That fits our ~10-byte instance and GPU-culling plan. Wind computed in this pass must use the CPU/GPU-identical noise from #38.
- **wgpu:** compute → `atomicAdd` append into per-LOD storage buffers → `draw_indirect` (or `multi_draw_indirect` where supported) for each LOD. The append order from atomics isn't deterministic, but drawing opaque blades is order-independent. For bit-exact headless output, either sort or prefix-sum compact the list, or depth-test opaque blades only.
- **Verdict:** **Reference.** It confirms the plan; there's nothing to port. Watch for the "new grass type".

---

### 60. Living Trees: a deterministic CPU tree-in-wind solver with measurable stress (OdinLovis, 75 likes, 90 bookmarks)
- **Post:** https://x.com/OdinLovis/status/2131543913840459934 (Dec 11, 7:17 PM ET): "One maple. 42,438 leaves. What happens when the wind blows 6× faster? Hide the leaves and you can see which branches take the most stress." Written by "GPT-6.3 Astra" in WebGL 2 (like #54).
- **Code (read; `node --test` passes 31 of 31 on our box):** [lovisdotio/living-trees](https://github.com/lovisdotio/living-trees) at commit `8ee6b49` (Dec 11). **No licence file**, `package.json` says `"private": true`: learn from it, don't copy. The solver `lib/tree.js` (250 lines) needs no DOM.
- **Mechanism** (README "Equations and scope" plus `lib/tree.js`):
  - **Branching:** a seeded recursive rule. Parent radius from daughter radii by a power sum with exponent **2.28** (`tree.js:95-97`). 4 presets: maple, oak, birch, willow. Both demo trees have 6,088 spans and 42,438 leaves.
  - **One bottom-up pass per step** (`tree.js:173-219`): each span's load is lumped at its midpoint, moments and subtree mass and inertia are accumulated from the tips to the root with the parallel-axis rule.
  - **Wind load:** `½·ρ·Cd·A·u|u|` with ρ = 1.225 and Cd = 0.8 (`tree.js:26`), a height profile `clamp((0.18 + y/H)^0.28, 0.22, 1.12)`, sinusoidal gusts and a travelling Gaussian pulse `exp(-6·dt²)` (`:176-194`). Exposed foliage area shrinks with speed (`a.area·0.38/(1 + 0.052|u|)`) to mimic leaves folding. The field is prescribed, not simulated: no wake.
  - **Dynamics:** each span is an angular spring `J θ'' + c θ' + k θ = M` with `k = E·I/L`, `I = π r⁴/4`, damping `c = 2ζ√(kJ)` and a backward-Euler step `ω' = (Jω + h·M - h·k·θ)/(J + h·c + h²·k)` (`:221-243`), fixed step 1/60 s, angle clamped to 0.22 rad. Bending stress `σ = 4|M|/(π r³)` is visualised on a scale saturating at 20 MPa.
  - **Leaf shelter:** a field in 1/3 m cells; each leaf samples 6 upstream cells in each of 4 directions and gets an exposure factor between 0.28 and 1 (`lib/orientation.js`, `shelterField`).
  - **Leaf-leaf contacts:** oriented disks (radius 40% of the smaller blade dimension) hashed into a 3D grid; crowded clusters try up to 7 candidate angles. It runs in a worker with one packet in flight and does not feed back into the wood.
  - **Test weight:** a 2.5 kg mass on a 0.78 m tether for load tests, substepped at 1/120 s.
- **Limits (README):** the wind field is prescribed, leaf contact never loads the wood, the tether is a straight constraint, and the species proportions are "illustrative".
- **For us:** the span-spring model is cheap, fully deterministic, and gives a physically meaningful number (stress) we can use as a headless wind-response test. It is also a candidate source for the "per-tree wind response" in #7/#52: the same parameters (modulus, damping, drag area) drive the skeleton loop in TreeGen (#49, #61). Leaf shelter is a nice cheap occlusion-in-wind trick.
- **Verdict:** **Reference** (no licence). Rebuild the spring-per-span solve and the shelter field; test with a gust-pulse response.

## Clouds, atmosphere, light

### 11. Clouds that look "airy" (Mārtiņš Upītis, @_martinsh: 704, 379, 78, 65, 63 likes)
- **Posts:**
  - [The cloud research observation, KSA vanilla vs mod at equal performance](https://x.com/_martinsh/status/2114692512489070905)
  - [Under-cloud light](https://x.com/_martinsh/status/2117352650060472681)
  - [Lessons](https://x.com/_martinsh/status/2114696907272368445)
  - [Why clouds are hard](https://x.com/_martinsh/status/2078988608514723864)
  - [Goals](https://x.com/_martinsh/status/2078988559374320086)
  - [Atmosphere must interact with 3D objects](https://x.com/_martinsh/status/2078988617448325354)
  - [Above-cloud "snowy" look; source to be released](https://x.com/_martinsh/status/2117352724048339161)
- **How (from the author):**
  - "You can get single scattering right, but… 90% of cloud 'look' is multiple scattering."
  - Proper ambient light on clouds needs an atmosphere model with fast single **and multiple** scattering ambient LUTs.
  - **White balance and a good tone map** fixed what days of cloud tweaking didn't.
  - To make the air under clouds read as overcast, estimate how much sunlight passes through the cloud bottoms. That light illuminates the atmosphere and ground below. "We only need one sample really, so it is cheap."
  - The atmosphere's defining feature versus a sky shader is shadowing and fog interaction with scene objects.
- **Code:** not yet released (the author says it will be).
- **Applicability:** Clouds are "not designed" in system.md §6 (retired), and the first recreation target needs them. Three cheap, high-impact rules:
  1. A multiple-scattering approximation is mandatory, not a polish item.
  2. Feed cloud ambient from the atmosphere LUTs.
  3. Under-cloud irradiance is a one-sample transmittance lookup that tints sky light and ground.
  The tonemapping point argues for choosing the display transform before tuning clouds or sky.
- **Verdict:** **Adopt** the rules. **Watch** for the source release.

### 12. Kitten Space Agency: planet-scale atmosphere, plumes, upscaling (Ahwoo_Official and rocket2guns: 790, 752, 296 likes)
- **Posts:**
  - [Earth atmosphere with ozone](https://x.com/rocket2guns/status/1935746759323783339)
  - [Volumetric plume trails "built from connected curve segments, with no particles"](https://x.com/Ahwoo_Official/status/2070160375610294632)
  - [Temporal upscaling sampling pre-pass](https://x.com/Ahwoo_Official/status/2081749664747885021)
- **Engine (verified):** BRUTAL, a custom open-source C# framework with direct Vulkan access ([wiki](https://kittenspaceagency.wiki.gg/wiki/BRUTAL)). Per its devlogs, terrain uses pregenerated spherical LOD meshes, the camera stays at the origin and simulation uses doubles ([terrain video](https://www.youtube.com/watch?v=PFZGFBjE3v8)).
- **Upscaler trick (claimed):** a pre-pass detects under-represented areas around complex geometry and places rays where they're needed. That greatly reduces flicker in clouds and plumes. The thread body wasn't retrievable; the search returned only the head post.
- **Applicability:**
  - Ozone (Chappuis absorption) matters for the twilight colours in our sunset reference scenes. Check that our Bevy atmosphere port has an ozone layer.
  - Adaptive sample placement for raymarched volumetrics under temporal reconstruction targets the exact failure we expect (cloud flicker under TAA or upscaling).
  - Curve-segment volumetrics are a neat representation for contrails, smoke columns and waterfalls' mist.
- **Verdict:** **Reference.** **Prototype** adaptive volumetric sampling when clouds land.

### 13. The Rust (Facepunch) engine rewrite (official news; @ArtOfPilgrim, 1060 likes)
- **Post:** https://x.com/ArtOfPilgrim/status/2128581857285464365 · **Source (verified):** https://rust.facepunch.com/news/skin-deep#RustEngine
- **What:**
  - Rust (the game) is leaving Unity for an in-house engine "only intended to be used for Rust".
  - The rendering is "fully GPU driven with meshlets, bindless textures, GPU culling with two-pass occlusion, GPU LOD selection with crossfades, and mesh shaders on supported hardware… For the first time in its existence, Rust is GPU bound, not CPU bound."
  - Vulkan is the only API.
  - "Input lag and frame pacing have been prioritised from the foundations."
  - The new server is reported as "an order of magnitude faster".
- **Applicability:** It confirms our plan feature for feature (one GPU-driven path, two-pass HZB, crossfaded LOD, single API). It also adds a goal we haven't listed: **input-to-photon latency** as a measured, foundational property.
- **Verdict:** **Adopt** a latency measurement in `FrameReport` and in lab flythroughs (see must-integrate).

### 45. Nubis³: render clouds at split resolution by distance (andkalysh summarising Guerrilla, 52 likes, 51 bookmarks)
- **Post:** https://x.com/andkalysh/status/2131501178878153207 (Dec 11, 4:27 PM ET). Text only. In a reply he says it "reduces the cost of expensive near-camera ray marching and avoids aliasing in the distance".
- **Primary source (verified):** Andrew Schneider (Guerrilla), "Nubis³: Methods (and madness) to model and render immersive real-time voxel-based clouds", SIGGRAPH 2023 *Advances in Real-Time Rendering in Games* ([slides PDF](https://advances.realtimerendering.com/s2023/Nubis%20Cubed%20(Advances%202023).pdf), [course page](https://advances.realtimerendering.com/s2023/), [Guerrilla page](https://www.guerrilla-games.com/read/nubis-cubed)). The slide matches the post:
  - The voxel-cloud renderer is split into two passes: **under 200 m at 480×270** and **over 200 m at 960×540**. "Saves around 50%".
  - Cost table: 30 Hz mode at 960×540 is **4 ms**. The 40 Hz and 60 Hz modes use the split and cost **2.1 ms**. Elsewhere the deck gives the ray-marcher as 2.2 to 4 ms.
  - The ray-march is a hybrid of a compressed SDF, adaptive steps and jittered samples. The deck says the SDF is used to avoid memory bottlenecks.
  - Voxel density is sampled with an "up-rez" step at 0.5 m precision. Current density-sampler cost is 10 ms at 960×540, versus 30+ ms for dense-grid sampling. A memory table shows a 4096×4096×512 grid at 17.2 GB uncompressed and 4.3 GB in BC4.
  - The slides give no hardware in the text we extracted, and the figures are development-build numbers.
- **Why it works (reasoning in the post and replies; the slide gives the split, not the argument):** near-camera rays take many small, expensive steps through dense detail, but they sample smooth, low-frequency-looking cloud at large pixel size, so low resolution is acceptable. Distant clouds are cheap per pixel but alias badly at low resolution, so they get more pixels.
- **For us:** this slots into the cloud rules (must-integrate #9). A planet has far clouds at grazing angles and near clouds only when the camera is in or under a layer, so the split distance should be tied to the step size or angular size, not to a fixed 200 m.
  - Render the near and far passes into separate targets and composite them against scene depth.
  - Share the jittered, SDF-accelerated march loop between the two.
  - Keep the cloud density field in BC4 or similar.
- **Headless/RL caveat:** the march is jittered and normally accumulated over frames. For deterministic stills, seed the jitter from the frame index with a fixed blue-noise texture and either disable temporal reprojection or run a fixed accumulation count.
- **wgpu:** two compute or fragment passes at fixed internal resolutions (or a resolution tied to the output size). BC4 3D textures need `TEXTURE_COMPRESSION_BC` (not on every backend; verify).
- **Verdict:** **Adopt** the split-resolution pass as a budget lever when we build the cloud renderer. Read the deck first; the rest of Nubis³ (voxel modelling, SDF ray-march) is separate reading for the cloud work.

### 54. Cloud Lab: a seeded WebGL 2 cloud renderer with a baked light cache (OdinLovis, 229 likes, 197 bookmarks)
- **Post:** https://x.com/OdinLovis/status/2131825651758125216 (Dec 12, 1:56 PM ET; 22.5k impressions). The post quotes its prompt: "GPT-6.3-Astra, turn research papers on how clouds scatter light into a WebGL library you can fly through." Like Afterlight (#51), an agent wrote it. Unlike Afterlight, the full source is public. Hudson sent us the repo.
- **Code (we read the source, not only the README):** [lovisdotio/cloud-lab](https://github.com/lovisdotio/cloud-lab) at commit `f248776` (Dec 12; repo created the same day). About 1,200 lines of engine JavaScript and GLSL ES 3.00, with no dependencies or build step. [Live demo](https://cloud-lab-lovis.vercel.app/). `node --test` passes (8 tests) on our box.
- **Licence:** **none.** There's no LICENSE file, GitHub reports no licence, and `package.json` says `"private": true`. Default copyright applies: read it and learn from it, but don't copy code.
- **How it works** (file:line references at `f248776`):
  - **Platform:** WebGL 2 fragment shaders only, drawn as fullscreen triangles (`engine/index.mjs:6-9`). 3D volumes are baked by rendering 4 Z-slices per draw with multiple render targets (`index.mjs:150-166`). Units are kilometres, Y up (`engine/library.mjs:1`).
  - **Shape, built at three levels:**
    1. **CPU scaffold.** Each family's seeded recipe splats dozens to a few hundred ellipsoid "puffs", joined by a smooth-max union, into a 112×80×112 R8 distance field (`engine/forms.mjs:13-46`; recipes `49-183`). There are 8 families: cumulus, cumulonimbus, cirrus, lenticular, mammatus, stratocumulus, supercell and sea of clouds. The PRNG is Mulberry32-style (`forms.mjs:3-11`), and a test checks that each seed hashes to the same bytes (`tests/engine.test.mjs:37-38`).
    2. **GPU bake.** `structure()` domain-warps the scaffold with 4 octaves from a tileable noise volume and adds terms for each family: cirrus fibres, supercell shelves, cumulus "entrained air" clefts and a flat condensation base. It writes a 160×112×160 RG8 volume of distance and density, with mips (`engine/volume.glsl:26-86`, `engine/bake.glsl:8-15`, `index.mjs:138`). It's rebaked only when the cloud, seed or erosion changes (`index.mjs:189-199`).
    3. **Camera pass.** Near the surface only (`d<.39`), `boundary()` adds 2–3 more noise octaves that scroll with time (`engine/trace.glsl:60-74`, `152`). Density is `smoothstep(-.018,.181,d)` of the eroded distance (`volume.glsl:21`).
  - **Noise:** one 96³ RGBA8 tile, baked offline by `engine/noise.mjs` from a fixed LCG seed. R is 4-octave value noise at 4, 8, 16 and 32 cells; G, B and A are Worley noise at 5, 11 and 23 cells (`noise.mjs:28-35`).
  - **No weather or coverage map:** each formation lives in its own box, 11.6 to 24 km wide (`library.mjs:3-10`). The deck families (stratocumulus, sea) use mirrored-repeat wrapping over a 140 km box (`index.mjs:193`, `trace.glsl:118`).
  - **Motion:** there's no fluid sim. `advect()` warps the lookup coordinates with shear, lift, swirl and noise eddies, tapering to zero at the box walls. Density and the light cache move together (`trace.glsl:36-59`).
  - **Light cache (the core idea):** a 96×72×96 RGBA8 volume with mips, rebaked only when the sun or the density changes (`index.mjs:200-204`). Each texel stores four channels (`bake.glsl:17-45`):
    - **R:** sun optical depth, stored as `1/(1+0.24τ)`. It comes from a **15-step march whose steps grow ×1.304** and whose mip level rises with distance, which acts as a cheap cone (`bake.glsl:23-31`).
    - **G:** sky visibility, from 4 mip samples up a widening cone (`33-36`).
    - **B:** "illuminated mass": density times two exponentials of τ (`38`). Its mips act as irradiance from lit neighbours (`trace.glsl:100-102`).
    - **A:** lower and side visibility, so cloud undersides keep their shape under a thick deck (`41-43`).
  - **Shading per sample** (`trace.glsl:80-113`): optical depth is three short live density taps toward the sun (the first at full erosion detail) plus the cache value. Then:
    - **Single scattering:** Beer–Lambert, `phase·exp(-τ)` (`96`). **There's no Beer–Powder term.**
    - **Phase:** a mix of three Henyey–Greenstein lobes, `0.22 + 0.335·HG(0.64) + 0.043·HG(0.89) + 0.13·HG(−0.28)` (`131`).
    - **Multiple scattering:** Wrenninge-style octaves. Three terms, `exp(-0.32τ)`, `exp(-0.094τ)` and `exp(-0.034τ)`, with weights that flatten with angle (`97`), plus the neighbour-irradiance mips, sky fill and bounce fill.
    - **"Shoulder":** a hand-tuned term that dims deep, back-lit pockets (`109-111`).
  - **March:** the base step is 23, 45 or 62 m for quality 2, 1 or 0, growing with distance, up to 1,024 steps, with an early exit at T<0.004 (`trace.glsl:135-141`). **It skips no empty space, on purpose.** After erosion and advection the field "is not a safe distance. Skipping ahead can cross a thin wisp and shift every subsequent sample" (`146-151`; README line 54). Clear air costs one texture read per step.
  - **Extras:**
    - Shadowed air shafts, integrated along the view ray against the light cache with 13, 16 or 28 samples (`180-199`), plus a screen-space radial shaft pass that uses transmittance stored in alpha (`index.mjs:34-49`).
    - A near-camera fade that keeps flight inside a cloud readable (`trace.glsl:159-165`).
    - An analytic gradient sky with no atmosphere model and no ground (`11-34`).
    - A built-in tone curve (`317-321`), bloom and grain.
  - **Resolution and temporal:** it renders at full canvas resolution with **no upsampling and no reprojection.**
    - Frames accumulate only while nothing changes. Each frame blends in at `min(0.88, n/(n+1))` into an RGBA8 history, and any camera or parameter change resets it (`index.mjs:213-225`).
    - Sub-pixel offsets follow the R2 sequence. The per-pixel step jitter is interleaved gradient noise plus a golden-ratio offset each frame (`index.mjs:222-223`, `trace.glsl:329`).
    - While the camera moves, the example uses quality 0 with no accumulation and a 3×3 range-weighted blur (`examples/index.html:32`, `index.mjs:18-31, 246`).
    - `still(…, N)` resets the history and averages N jittered passes (`index.mjs:251-254`).
  - **Diagnostics:** debug passes show the scaffold field, a density cut-away, sun visibility, direct light only, the seed ellipsoids and the voxels. There's also a 256-sample GPU readback probe (`engine/README.md:82-88`).
  - **Stability test:** a WebGL test renders 10 frames of a moving back-lit wisp at 1920×1080. It fails if a 16×13 px patch's mean luminance falls outside 115 to 190, or jumps by more than 12 (out of 255) between frames (`tests/stability.mjs:1-27`).
- **Performance:** **the repo, README and post give no numbers.** Our reading is that it's expensive: full resolution, small steps and no skipping. Treat it as a quality reference, not a budget reference.
- **Planet:** **flat only.** Each formation is a local box, with Y up, no curvature, no atmosphere LUTs and no ground.
- **Determinism:** good for a browser demo.
  - The shape is bit-exact per seed on the CPU, and the noise tile can be regenerated from a fixed seed.
  - The jitter depends only on the pixel and the frame index, so `still()` repeats on one machine. The README admits "small pixel differences possible across GPU drivers" (`engine/README.md:94`).
  - Watch-outs: interactive `draw()` output depends on how many frames have built up since the last reset, and the 8-bit history quantises the average.
- **Quality:** the preview cumulus (`preview.jpg`) looks close to an offline render. Its eroded edges are crisp, the silver lining is warm, and the interior stays soft rather than turning grey. The light cache plus octave multiple scattering gives the "airy" look that #11 says is 90% of the job. Much of it is hand-tuned constants for each family and light, so it's art-directed rather than physically derived.
- **For us:**
  - **Port:** nothing verbatim, because there's no licence. We could ask the author for MIT (see accounts.md, Round 6).
  - **Rebuild in WGSL:**
    1. **Light-cache volume:** a compute bake of sun transmittance (growing steps with a mip cone), sky visibility, lower visibility and illuminated mass. Rebuild it only when the sun or the shape changes, and sample its mips for neighbour irradiance. On a planet, keep one per hero formation or per cloud-shell brick. The sun moves slowly, so rebakes can be spread over several frames.
    2. **Three-octave multiple scattering and a multi-lobe HG phase:** a drop-in for the cloud rules (must-integrate #9).
    3. **Hero formations from seeded ellipsoid recipes,** eroded with tileable value and Worley noise. These suit close-up "named" clouds placed by a coverage map in the spherical shell. The shell itself still needs a Nubis-style weather map.
    4. **The "density isn't a distance" rule:** skip empty space only with a conservative bound built before erosion (scaffold distance minus the largest erosion and advection displacement). Otherwise use fixed steps.
    5. **A wisp stability test** in the headless suite.
    6. **Debug views:** a density cut, sun visibility and direct light only.
  - **Compared with Nubis³ (#45):** they complement each other.
    - Nubis³ supplies the budget: split resolution (480×270 near, 960×540 far; 4 ms → 2.1 ms), an SDF for skipping and compressed voxel density.
    - Cloud Lab supplies the look: the lighting cache, the phase and scattering terms and the shape recipes. It runs at full resolution with no budget.
    - Combined plan: Cloud Lab-style lighting inside a Nubis-style split-resolution march, with Cloud Lab's warning about skipping handled by a conservative SDF.
- **wgpu:**
  - 3D textures with mips. Compute bakes write `rgba8unorm` storage. R8 and RG8 storage need adapter-specific format features in wgpu, so pack the channels or render into slices.
  - At 96×72×96 (about 0.66 M texels × 15 steps), a light-cache rebake is small.
  - For the spherical shell, replace the box intersection with a shell intersection and map cache bricks onto the shell.
- **Headless/RL caveat:** use `still`-style accumulation with a fixed N seeded from the frame index, keep the history in float, and drive advection time from the simulation clock. Keying rebakes by their inputs, as `index.mjs:189-204` does, keeps results independent of frame history.
- **Verdict:** **Reference (ideas only; no licence).** **Adopt** the light-cache volume, octave multiple scattering, multi-lobe phase and the wisp stability test for the cloud work. **Ask** the author for a licence if we want to port shader code.

---

### 55. Smart Clouds: a curved-shell cloud march fitted to a path-traced reference, plus a cloud-shadow ground-light map (SamGCoder, 171 and 107 likes)
- **Posts:** https://x.com/SamGCoder/status/2129507103144652938 (Dec 6, 4:23 AM ET; 171 likes, 96 bookmarks; "took photos of the sky then asked Fable 5.2 to make them in C#/Vulkan") and https://x.com/SamGCoder/status/2129637422363521341 (107 likes, 78 bookmarks; the whole app).
- **Code (we read the source; not built, it needs Windows, .NET 11 and a Vulkan 1.3 GPU):** [SamG-Coder/SmartClouds](https://github.com/SamG-Coder/SmartClouds) (the same tree as SmartCore) at commit `9b09130` (Dec 8). **MIT** (`LICENSE`), so code can be ported with attribution. The module is `src/SmartClouds` (about 2,260 lines of GLSL across `Shaders/`).
- **How it works** (file:line at `9b09130`):
  - **Curved shell.** The main layer is a spherical shell between two altitudes above `PLANET_RADIUS`, so clouds sink toward the horizon (`cloud_march.glsl:10-71`, `raySphere` against inner and outer radius, with the below, inside and above cases).
  - **Step size grows with distance.** `minStep = layer thickness / 110` (`STEPS_THROUGH_LAYER`) and `stepSize = max(minStep, t * 0.004)` (`STEP_GROWTH`), capped at 192 steps and 250 km (`cloud_march.glsl:13-22, 94-102`). The comment says the growth keeps the sample count roughly constant per view angle and matches what a pixel can show.
  - **Detail fades with the same idea.** Wisps fade between 4,000 and 10,000 m, fine folds between 3,000 and 9,000 m, and the main detail layer between 12,000 and 40,000 m, "once it is smaller than the steps a ray is marched in" (`cloud_density.glsl:76-83`). Light samples are evaluated as if at least 12,000 m away, which skips the finest detail (`cloud_lighting.glsl:24-26`).
  - **Density recipe (Nubis-style):** shape noise limited by a height profile, detail noise added and subtracted, a coverage threshold from a weather map (`cloud_density.glsl:8-27`). The edge is what makes it read as vapour: density builds over a 0.45 band, then a fringe that holds cloud only along the detail noise's wisps (reach 0.35), then a 0.25 veil at density 0.15 (`:32-51`). Wisps are the fourth channel of the detail texture, so they cost no extra fetch (`README`, Notes).
  - **Lighting:** 8 light steps toward the sun, the first 24 m, each 1.5× the last (`cloud_lighting.glsl:20-22`). Multiple scattering is 6 octaves with energy ×0.6, optical depth ×0.3 and directionality ×0.5 per bounce (`:32-35, 150-164`). The phase is a mix of two HG lobes (g = -0.25 and 0.8, forward weight 0.55) plus a narrow "aureole" lobe (g = 0.96, weight 0.08) (`:95-108`). Ambient is sky from above and ground bounce from below, fading toward the far side (`:166-171`). A pastel iridescence term sits between 3° and 24° from the sun (`:110-126`).
  - **Two renderers, one checked against the other.** The fast march is fitted to a path-traced version that follows bounces and uses hardware ray queries against boxes wrapped round cloudy weather-map cells (a 256×256 grid) to skip clear sky (`Shaders/cloud_boxes.comp:1-40`; `cloud_history.glsl` reprojects the accumulated image). The README says the fast constants "were adjusted until the fast renderer's cloud brightness matched the path-traced result" and that fast is currently up to 10/255 darker. It lists 296 fps fast and 134 fps path-traced for the sky alone, RTX 5080, 1600×900 (claimed).
  - **Light for the ground (reusable):** `ground_light.comp:1-56` marches the sun ray from each texel of a 512×512 top-down map up through the cloud layer (48 fixed steps, `cloud_march.glsl:134-154`). It writes two RGBA16F maps: sunlight on the ground (cloud shadows are the dark patches) and skylight, where skylight under cloud is `0.45` of open sky plus a `0.25` "cloud glow". Both are stored as "the radiance a white matt card would have", so any surface multiplies by its albedo.
  - **Tuned against photographs.** `tools/compare_reference.py` puts photo, render and a 50/50 blend side by side and prints sky colour, cloud brightness, the share of in-between pixels and edge softness for both. The README warns that a downscaled side-by-side hides whether an edge is torn or blurred, so compare a crop at the photo's own pixel scale.
- **Known gaps (the README's own list):** one cloud layer plus a thin high sheet, no rain, the high sheet casts no shadow, the shaded parts of a deck come out blotchier than real, and the fast march shows grain on thin edges up close.
- **For us:**
  - It is the closest published match to our cloud section: a planet-curved shell, distance-grown steps, a reference to test the fast path against. It is also a second source for "tie the detail fade to the step size" next to Nubis³ (#45).
  - The **ground-light map** is the missing link between clouds and terrain: cloud shadows and sky tint on terrain and grass from one pass, with the same sun and sky the clouds use. It is cheap (512×512, 48 steps).
  - **Headless:** a path-traced reference plus a photo comparison tool is a ready-made regression test for a cloud model.
- **wgpu:** all fragment and compute work. The path-traced reference needs ray queries, which wgpu only has experimentally, so use it offline (or on a CPU reference).
- **Verdict:** **Adopt** the shell march, step growth and ground-light map. **Prototype** the fast-versus-reference fit as a test.

### 56. An approximate Mie phase function: Henyey-Greenstein plus Draine (andkalysh quoting NVIDIA, 112 likes, 136 bookmarks)
- **Post:** https://x.com/andkalysh/status/2129976645075218853 (Dec 7, 11:29 AM ET). It links the [NVIDIA project page](https://research.nvidia.com/labs/rtr/approximate-mie/): Jendersie and d'Eon, "An Approximate Mie Scattering Function for Fog and Cloud Rendering", SIGGRAPH 2023 Talks (2 pages, [PDF](https://research.nvidia.com/labs/rtr/approximate-mie/publications/approximate-mie.pdf)). **No code was found**; the formulas are in the paper. Treat the claims as the authors'.
- **Mechanism (read in the PDF):**
  - The blend is `p(μ) = (1 - w_D)·HG(g_HG) + w_D·Draine(g_D, α)`: HG for the forward peak and Draine for the bulk. Draine is a two-parameter function that reduces to HG at α = 0 and to Cornette-Shanks at α = 1.
  - The authors say it matches **95% of the Mie phase function** (the forward half) for water droplets in fog and cloud, and beats a 2- or 3-lobe HG mixture. It misses the weak backscatter peaks (fogbow, glory).
  - A single parameter, the mean droplet diameter d in µm (fitted over 5 < d < 50), gives all four parameters: `g_HG = exp(-0.0990567/(d - 1.67154))`, `g_D = exp(-2.20679/(d + 3.91029)) - 0.428934`, `α = exp(3.62489 - 8.29288/(d + 5.52825))`, `w_D = exp(-0.599085/(d - 0.641583)) - 0.665888`. **Check the signs against the PDF before coding**: we copied them from text extraction.
  - Draine and Cornette-Shanks can be importance-sampled analytically (substitute the square-root term, then solve a quartic; supplemental material), so a path tracer needs no table.
  - Fit loss: `Σ |cos θ| sin θ (log f(θ) - log Mie(θ))²`, against a tabulated Mie phase for water (n = 1.333, log-normal diameters with σ = 0.25, averaged over 400-700 nm).
- **For us:** Smart Clouds (#55) and Cloud Lab (#54) both use hand-tuned HG sums. This gives a one-knob, physically fitted alternative: droplet size becomes an art-direction control (fog versus cumulus versus thin cirrus), and it is cheap enough for the march loop. It should replace the multi-lobe HG in must-integrate #9 only after we compare renders.
- **Verdict:** **Prototype**, in our cloud phase function behind a droplet-size parameter.

## Lighting and GI

### 14. 3D Radiance Cascades (Cody Bennett: 455, 269, 165 likes; Brian Breiholz, 887 likes; the Split Radiance Cascades paper)
- **Posts:**
  - [Shadertoy](https://x.com/CodyBennett/status/2088606415246033222) → https://shadertoy.com/view/scy3Dd
  - [WebGL diffuse and specular RC](https://x.com/CodyBennett/status/2003466174550679763) → https://github.com/CodyJasonBennett/three-rc
  - [Screen-space probes tracing world-space intervals into a BVH](https://x.com/CodyBennett/status/1935288631423295624): "memory use tied to screen. Zero-shot, no noise, and fixed cost"
  - [Custom 3D RC with multibounce diffuse and specular plus lit volumetrics, on WebGL2 and iGPU laptops](https://x.com/BrianBreiholz/status/2130315538366656894)
- **Paper (verified):** Freeman, Sannikov, Pitt-Francis, *Split Radiance Cascades*, https://arxiv.org/abs/2607.20384.
  - It stores world-space probes in a **sparse hashmap**.
  - "Ray splitting" traces from visible surfaces and assigns each hit to cascades by hit distance.
  - It works single-frame or temporally accumulated.
  - Background: *Holographic Radiance Cascades* (2D), https://arxiv.org/abs/2505.02041.
- **Applicability:** GI is our biggest open decision (system.md §7 (retired)). RC's selling points line up with our guarantees:
  - fixed cost, which fits "bounded everything";
  - no noise and a single-frame option, which fits deterministic mode with no temporal history;
  - offscreen emitters and occluders.
  A sparse world-space hash also fits a planet better than dense volumes.
- **wgpu:** screen-space probes need only compute. A world-space tracing backend can be an HZB or SDF march on every tier, and experimental ray query where available.
- **Verdict:** **Prototype**, the top GI candidate to test against "sky visibility plus probes".

### 15. WebGPU compute GI on an M1 (WrongNebula, 290 likes)
- **Post:** https://x.com/WrongNebula/status/2123644701610045696
- **Claimed:**
  - a hybrid SAH BVH plus FP16 3D SDF tracing;
  - a G-buffer plus a GPU-relit radiance volume;
  - a SHaRC-style world-space hash cache;
  - ReSTIR-GI reuse within a workgroup;
  - REBLUR-lite and SIGMA-lite 1-spp denoising;
  - 1.7 ms settled on an M1, with 0.051 MAE against a 512-ray path-traced reference, about 2× lower error than DDGI.
- **Source link:** https://github.com/wrong-nebula/Fast-SDF-AO. When fetched it showed no visible content (0 stars). **Unverified.**
- **Verdict:** **Watch.** The recipe is plausible and wgpu-compatible (compute only). Its reporting style (MAE against a path-traced reference) is the style we want for our own GI evaluation.

### 16. Cheap WebGPU path-traced GI (rgbjoy, 172 likes)
- **Post:** https://x.com/rgbjoy/status/2110824629153759303 · **Demo:** http://rgbjoy.com/experiments/global-illumination-webgpu
- **How (claimed, 13 → 6.5 ms):**
  - bounce rays at quarter resolution;
  - an edge-aware upsample;
  - an à-trous denoiser;
  - re-tracing only regions near moving objects while the rest "settles".
- **Verdict:** **Reference.** The standard cost levers, nothing new.

### 17. Ghost of Yōtei ships ray-traced GI (Digital Foundry, 3214 likes)
- **Post:** https://x.com/digitalfoundry/status/1971198705144561876 · [DF review video](https://www.youtube.com/watch?v=awGgkogvvm8)
- **Applicability:** The closest production analogue to our vistas (the repo already cites Sucker Punch's tech deep dive) turns out to use RTGI, best on PS5 Pro at 60 fps. It's a data point that open natural worlds now ship with some world-space GI rather than baked or sky-only lighting.
- **Verdict:** **Reference.**

---

## Geometry, GPU-driven, pipelines

### 18. Visibility-buffer foliage and cached foliage shadows in a UE fork (andkalysh, 194 likes)
- **Post:** https://x.com/andkalysh/status/2116230312350957919 (2026-10-30)
- **How (claimed, RTX 3060 at 1080p):**
  - It follows Guerrilla's *Adventures with Deferred Texturing in Horizon Forbidden West* ([Guerrilla](https://www.guerrilla-games.com/read/adventures-with-deferred-texturing-in-horizon-forbidden-west), [GDC Vault](https://www.gdcvault.com/play/1027553/)). Dense foliage is rasterized into a visibility buffer, then its materials are classified, binned and shaded on async compute.
  - **Foliage shadow caching:** "Unreal redraws wind-animated foliage (World Position Offset) into every shadow cascade every frame." Moving foliage into cached static shadow maps dropped cascade 0 from 0.45 to 0.07 ms and cascade 1 from 0.69 to 0.07 ms. All shadow depths went from 1.72 to about 0.75 ms.
  - Far cascades redraw moving objects every Nth frame (citing MachineGames REAC 2025 and Treyarch GDC 2021).
  - A custom volumetric light replaced Epic's fog and light shafts.
- **Applicability:**
  - **Wind-animated foliage in shadows** is a known cost trap. Our plan says to keep shadow LOD independent; this supplies the concrete mechanism: static or cached cascades with low-frequency wind ignored or quantized, plus every-Nth-frame far-cascade refresh.
  - The visibility buffer supports our leaning on the opaque-path decision.
  - **wgpu caveat:** no async compute, so the overlap benefit he relies on is unavailable. The material-binning benefit remains.
- **Verdict:** **Adopt** cached and amortized foliage shadows. **Reference** for the visibility-buffer material binning.

### 19. Sebastian Aaltonen on GPU-driven history and mesh shaders (306, 171, 124, 39 likes)
- **Posts:**
  - [2013 GPU-driven renderer, 1M rocks, lowest LOD 100 tris](https://x.com/SebAaltonen/status/1962416788630561272): "Draw calls were free, but lowest LOD rock = 100 triangles… Today UE5 Nanite games run slowly"
  - [Task-shader meshlet culling, 27% faster](https://x.com/SebAaltonen/status/2098789415837401164) → [NoGraphicsAPI commit](https://github.com/sebbbi/NoGraphicsAPI/commit/d10e536f253829eebfa70c2ecbbaabb8ebf8ed8c)
  - [Compute sim and mesh shaders sharing one GPU-pointer data structure, no CPU](https://x.com/SebAaltonen/status/2095937200252715286)
  - [Full feature list of his prototype](https://x.com/SebAaltonen/status/2114813074225983999)
  - [Compute-only rasterization on Apple to sidestep TBDR](https://x.com/SebAaltonen/status/1979932095704182989) (speculation)
  - [Memory latency matters most for GPU-driven and RT](https://x.com/SebAaltonen/status/1991223564997951537) → [Chips and Cheese Adreno X article](https://chipsandcheese.com/p/the-snapdragon-x-elites-adreno-igpu)
- **Applicability:**
  - **The LOD floor matters as much as the draw-call ceiling.** A million instances whose cheapest LOD is still 100 triangles is the failure. Our aggregate-first chain (instances → impostors → aggregate shading) is the answer, and the cooked minimum per instance type should be part of the budget report.
  - Early-out culling per meshlet in the task stage is a measurable win where mesh shaders exist (an experimental wgpu feature).
- **Verdict:** **Reference.**

### 20. Cheap meshlet wins and cluster LOD (KostasAAA, 138 likes; CKaramoustos, 40; SoftEngineer, 137)
- **Posts:**
  - [Running regular meshes through meshoptimizer's meshlet pass gave a 12.5% cheaper G-buffer pass on San Miguel](https://x.com/KostasAAA/status/1891967671693889799) → https://github.com/zeux/meshoptimizer
  - [Phasma Engine: clusterlod with up to 128-tri clusters, a compute pass picks a cut per instance under 1 px error, then frustum and Hi-Z cull](https://x.com/CKaramoustos/status/2116611088821465589)
  - [Meshlets on WebGPU emulated with compute](https://x.com/SoftEngineer/status/2003606260869136745)
- **Applicability:** It's evidence that the portable path (compute plus indirect, no mesh shaders) is how people do meshlets on WebGPU today. That matches our "hardware-rasterized clusters as baseline". The 12.5% number shows meshlet ordering helps even without virtual geometry.
- **Verdict:** **Reference.**

### 21. Microsoft Advanced Shader Delivery (Pirat_Nation, 3489 likes; James Stanard, 441)
- **Posts:** https://x.com/Pirat_Nation/status/2033137381822578741 · https://x.com/JamesStanard/status/1958214469437489641
- **Primary (verified):**
  - [Overview](https://learn.microsoft.com/en-us/windows/win32/direct3d12/advanced-shader-delivery)
  - [Broad availability, Oct 2026](https://devblogs.microsoft.com/directx/advanced-shader-delivery-is-available-now-across-hardware/)
  - [Integration guide](https://github.com/microsoft/DirectX-Graphics-Samples/blob/master/Samples/Desktop/D3D12AdvancedShaderDelivery/readme.md)
- **How:**
  - Games produce a **State Object Database** (SODB) of every PSO and its DXIL.
  - The storefront compiles it per GPU family and driver into a precompiled database (PSDB) delivered at download.
  - Microsoft considers a **≥90% cache hit rate** good, and lists why real hit rates fall short: capture and playback configs differ, playthroughs differ, and drivers don't support 100% of PSOs.
  - Call of Duty: MW4's first-launch compile went from "several minutes" to "a few seconds".
- **Applicability:** It's the industry adopting our pipeline-manifest idea at platform scale. Two lessons:
  1. Our manifest should be **generated, not captured**, so coverage is 100% by construction. Measure the hit rate anyway.
  2. Since wgpu has no persistent pipeline cache on Metal or DX12 (survey), manifest **size** is a load-time cost on every launch. ASD exists because that cost reached minutes.
  ASD itself is D3D12 and storefront-only. It's not reachable through wgpu, so this is **reference only**.
- **Verdict:** **Reference.** It strengthens the manifest-size CI budget already in system.md.

### 47. GPU-driven skeletal animation in Meep: CPU names clips and weights, compute does the rest (SoftEngineer, 44 likes, 28 bookmarks)
- **Post:** https://x.com/SoftEngineer/status/2131561438091030979 (Dec 11, 8:27 PM ET). [Live demo](https://meep.company-named.com/examples/character-controller/): a character controller driving an animation state machine. Features listed: WebGPU, GPU-driven animation, automatic clip synchronisation, cubic transition spline.
- **How (from his replies and the demo's source comments):**
  - "On the CPU we just say what clips, what weights and what times. The rest is done in compute on the GPU" ([reply](https://x.com/SoftEngineer/status/2131625047177543864)).
  - A three-state graph (Idle, Walk, Run) cross-fades on entity events. Walk and run share one **sync group**, so their feet stay in step through a fade. `MeshSkinSystem` deforms the mesh on the GPU.
  - All transparency, including particles, goes through one order-independent-transparency stack ([reply](https://x.com/SoftEngineer/status/2131630762697126358)). He also has a fully GPU particle sample, a [bonfire](https://meep.company-named.com/examples/bonfire/) whose particle attributes and init and update logic are authored as node graphs in JSON.
  - Not stated: whether blending happens per bone or per vertex, the clip compression, or any cost numbers.
- **For us:** the split is the right shape for crowds, fauna and foliage skeletons on a planet: the CPU produces a tiny per-instance record (clip ids, weights, times), and a compute pass samples the clips, blends, builds bone matrices and skins. It pairs with the skeletal foliage in #49, where the "clip" is the wind loop.
- **Headless/RL caveat:** this is deterministic on a given GPU if the CPU side uses a fixed dt and blend weights come from a deterministic state machine. Per-vertex skinning needs no atomics. Cross-fades on entity events must be driven by sim ticks, not wall-clock time.
- **wgpu:** storage buffers for clips (sampled keyframes or compressed curves), a per-instance record buffer, a compute pass writing bone palettes, then either a skinning compute pass writing vertices or skinning in the vertex shader from the palette.
- **Licence:** same as #46 (Meep, proprietary source-available).
- **Verdict:** **Reference.**

---

### 64. Doubling a WebGPU BVH ray loop, and a three-method GI program (benhouston3d, 107, 61, 47 and 46 likes)
- **Posts:** https://x.com/benhouston3d/status/2131113471827648983 (Dec 10, 2:47 PM ET; 107 likes, 77 bookmarks; links his [write-up](https://ben3d.ca/blog/how-i-doubled-three-mesh-bvh-performance), 19 min read). The GI explainers are video-only posts: surfel GI ([Dec 8, 61 likes](https://x.com/benhouston3d/status/2130367104184390113)), panel GI ([47 likes](https://x.com/benhouston3d/status/2130862771114008972)), multi-resolution cull-space voxel cone tracing ([46 likes](https://x.com/benhouston3d/status/2131081723408773599)). We could not watch the videos.
- **Code:** pull requests #1040, #1041, #1042, #1046 and #1047 on [gkjohnson/three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh) (we did not open the PRs; licence not verified here, believed MIT). WGSL snippets are in the article.
- **Mechanism (article text):** it states the cost of a ray as nodes visited × node cost + triangles tested × triangle cost + bookkeeping, and attacks each term. He worked with Claude Code (Fable 5.2) and tried more than twenty ideas.
  - **Before:** a binary tree, 64-byte nodes holding both children's float boxes, a node record for every leaf, children ordered by a split-axis guess, about ten triangles per leaf reached via an index buffer, and a full hit record written on every closer hit.
  - **Four-wide nodes** (Wald et al. 2008): about half the depth, four box tests per step on a `vec4`. A binary tree is collapsed with the Ylitie, Karras and Laine (2017) dynamic program (each node splits four slots 1+3, 2+2 or 3+1 by surface area). Leaves are child slots in their parent, with no node of their own.
  - **Quantised 64-byte node:** one origin, a power-of-two step per axis, 8-bit child boxes rounded outward (false positives only); words are laid out per axis so one `u32` unpacks into the four children as a `vec4u`. The node buffer shrank to a fifth of its size.
  - **Nearest first with a 5-comparison sorting network:** distances reinterpreted as integers, the low 2 bits replaced by the child slot, misses set to `0xFFFFFFFF`. No branches. A stack entry packs the node index and the remaining slots into one word.
  - **Also:** leaves ended by the surface area heuristic, values kept per ray reduced, a one-condition triangle test, a deferred hit (only the nearest triangle id and distance are tracked, then everything else is computed once at the end), and a closest-point query in object space.
  - **Result:** "ray queries more than doubled, and closest-point queries are 70% faster" (author's benchmarks). **The graveyard is the useful part:** eight-wide nodes were 10% faster at best and 20% slower at worst; spatial splits made no gain on the benchmark scenes and doubled build time, but made Sponza shadow rays 60% faster ("parked"); a branchless slab test missed rays starting on a box edge; "more state per thread often costs more than the work it saves" and "one scene is never enough".
- **GI program (from the post texts only):** three methods in Three.js WebGPU: a surfel GI "inspired by EA Frostbite's GIBS", a panel-based GI "inspired by Unreal Engine's Lumen", and a voxel cone tracing GI derived from Mugen87's VXGI and "NVIDIA's reference paper". His goal in the BVH article is that lightmap baking, surfels, surface cards and ReSTIR all share this ray loop.
- **For us:** every software GI path we have considered (surfels, cards, baked probes, offline reference renders for headless tests) needs a fast BVH loop in compute, and wgpu has no hardware ray tracing yet. This article is a complete, benchmarked WGSL recipe, and the sorting-network trick is portable as is. For terrain, remember it is a mesh BVH, not a heightfield march.
- **Verdict:** **Adopt** the four-wide quantised layout as the starting point for any compute BVH. **Watch** the GI trio until there is code or a write-up.

### 65. Tetrahedral cages for animated geometry in ray tracing (AMD GPUOpen; toncijukic's Kapi Engine, 44 likes)
- **Posts:** https://x.com/toncijukic/status/2131339561418780721 (Dec 11, 5:45 AM ET; 44 likes, 31 bookmarks; links the GPUOpen post): "I have implemented TetCage in Kapi Engine. It cut path tracing time in half on test machines with the full PTLAS + CLAS + TetCage. It eliminates per-frame character BLAS builds entirely." The numbers are his claim, from his own engine. [GPUOpen post](https://gpuopen.com/learn/amd-worldmotion-tetcageapi/) (Dec 9) by Holger Gruen and Alexander Blake-Davies.
- **Code:** AMD WorldMotion **TetCageAPI**, header-only C++17, **zlib licence**, "experimental research code provided as is". Two builders (static or matching-topology OBJ keyframes; skinned glTF with LBS or dual-quaternion skinning, more than four influences allowed), five DXR and Vulkan RT samples. We read the blog, not the code.
- **Mechanism (blog):** a coarse cage of tetrahedra follows an animated mesh; the high-detail mesh is clipped into mini-meshes bound to the cage, so each mini-BLAS is built once and animation only changes affine instance transforms in the top level (RT-MLAS). Cages are built from a uniform grid or one enclosing tetrahedron, with triangle-frame or PCA bindings, adaptive refinement where reconstruction error is high, fitting, compaction and a more expensive fold-free mode with a tetrahedron budget. The demo scene is "2,500 spectators with 25k triangles each". Fewer BVH builds and less BVH memory is the point; the cost is animation fidelity.
- **For us:** not for the first release. wgpu has no ray-tracing pipelines and ray query is experimental, so this is a watch-list item for the reference path tracer and for offline lighting of characters. It matters in one way now: it shows that skinned geometry in a ray-traced world is solved by changing instance transforms only, which is the same pattern as instancing vegetation.
- **Verdict:** **Watch.**

## Water

### 22. A real shallow-water bay in 15k lines of C++/Metal (oddjolt, 255 likes)
- **Post:** https://x.com/oddjolt/status/2115091178320478520 (2026-10-27)
- **How (claimed):**
  - Nested GPU grids solve the nonlinear shallow-water equations, with an FFT-based dispersive correction. The swell shoals over the sandbar, steepens and breaks.
  - Foam rides the flow; swash runs up the sand and soaks in.
  - FFT wind waves and 4 cm capillary ripples sit on top.
  - 6-DoF boats push wakes into the simulation.
  - Raymarched clouds.
  - About **11 ms per frame at 2560×1600 on an M2 MacBook Air**.
- **Matching primary source (verified):** Jeschke & Wojtan, *Generalizing Shallow Water Simulations with Dispersive Surface Waves* (ACM TOG 2023), https://doi.org/10.1145/3592098 ([PDF](https://research-explorer.ista.ac.at/download/14240/14725/2023_ACMToG_Jeschke.pdf)). It splits bulk shallow-water flow from dispersive Airy waves. It doesn't model breaking.
- **Rust/wgpu implementation (verified):** [mate-h/bevy_fft](https://github.com/mate-h/bevy_fft) is a Bevy 0.20 library. It has a GPU 2D FFT, a Tessendorf ocean, a standalone shallow-water sim, and the Jeschke–Wojtan dispersive hybrid. That makes it a port source in the same spirit as our Bevy shading ports. License not checked.
- **Applicability:** Water and ocean are "not designed" (priority 2). For the creek and the coastal-cliffs reference scene, this is the strongest "how" we found: FFT for open ocean, the shallow-water and dispersive hybrid near shore and in rivers. And it runs on Apple-class hardware.
- **Verdict:** **Adopt as the water plan's starting point. Port from bevy_fft** (after a license check).

### 23. Open-source browser oceans (techartist_, 419 likes; chirovisuals, 232; Acerola, 320)
- **Posts:**
  - [FFT/JONSWAP plus depth-aware coast, foam, caustics, refraction](https://x.com/techartist_/status/2098102174001865199)
  - [Tessendorf FFT plus a Gerstner hybrid with GGX water, caustics and foam](https://x.com/chirovisuals/status/2070537393065562525) → https://github.com/achrefelouafi/OceanThreejs
  - [Acerola adapted the *Titanic* film ocean paper to a real-time Unity PBR water shader](https://x.com/Acerola_t/status/2025070020997611664)
- **Verdict:** **Reference.** Standard Tessendorf ecosystem, already in the survey.

---

## Gaussian splats and neural

### 24. City-scale and streamed splats (AKurian001, 75 likes; PlayCanvas posts; abstrakt314, 172)
- **Posts:**
  - [City-scale splat scans in UE with "little to no visible LOD popping, kinda like Nanite but for Gaussian Splats"](https://x.com/AKurian001/status/2093744975636996162) → https://airvis.com/view/wtyvCr8G7royWjllpLAi
  - [A 90 MB splat of a Blender scene at "Cycles-level" in PlayCanvas](https://x.com/abstrakt314/status/2085363384757649842)
  - [A 121M-point Prague splat streaming in the browser](https://x.com/TheTechDiggest/status/2088648120942932311)
- **How (verified, PlayCanvas docs):** the [Streamed SOG format](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/streamed-sog/) is a `lod-meta.json` spatial tree plus per-LOD chunk directories, loaded progressively. A [global splat budget](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/performance/) (default 1M) is controlled by LOD distance parameters. It's the same "hierarchy plus budget" pattern as our detail system.
- **Applicability:** Splats can't be relit or shadowed easily, and they don't fit procedural, simulator-driven worlds. The useful roles are:
  - **reference capture:** baking an offline path-traced vista into a splat to compare against in motion;
  - possibly as far-field captured assets in games.
  The *Godot* plugin ([ReconWorldLab/godot-gaussian-splatting](https://github.com/ReconWorldLab/godot-gaussian-splatting/tree/main), noted by [KIRI Engine](https://x.com/KIRI_Engine_App/status/2039636936441081893)) shows the composition work needed: depth sorting against meshes.
- **Verdict:** **Watch.** Not a core path. The splat budget parallels our tile budget.

### 25. Neural texture compression and cooperative vectors (various, under 100 likes)
- **Posts:**
  - [RTXNTC tested with DX12 cooperative vectors on a preview driver](https://x.com/renan_maniero/status/2084804732397207936)
  - [GDC 2025 talk on NTC and cooperative vectors](https://x.com/Auzaiffe/status/1899739084408443119) → [session](https://schedule.gdconf.com/session/advanced-graphics-summit-cooperative-vectors-and-neural-rendering/911753)
  - [Next-gen Xbox feature list: neural materials, neural rendering, NTC](https://x.com/MisterSpace3/status/2031861680003510751)
- **wgpu (new, verified):** wgpu now has an experimental native-only cooperative matrix extension (`enable wgpu_cooperative_matrix;`, `Features::EXPERIMENTAL_COOPERATIVE_MATRIX`) ([docs](https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices/index.html)). Non-square tiles landed in December 2026 ([commit](https://github.com/gfx-rs/wgpu/commit/2228bdc43c88dad9074c776991f79049c0cda6f2)). The survey's feature table predates this.
- **Verdict:** **Watch.** Neural texture decompression and small MLP materials now have a plausible wgpu path on supported adapters. Revisit when texture memory becomes a measured problem.

---

## Industry signals (no technique to take, but context)

- **GTA VI** (DF via @gtasix_, 2450 likes): runs at 1440p upscaled to 4K, possibly using AgX tonemapping and inverse tonemapping for HDR, with highly detailed water. Post: https://x.com/gtasix_/status/2111153246920163801. The game is 30 fps on consoles ([VGC](https://www.videogameschronicle.com/news/gta-6-is-confirmed-to-be-30-frames-per-second-at-launch-no-performance-mode-at-launch/), via [@WalkthrGaminTV](https://x.com/WalkthrGaminTV/status/2115007446506959262)). A claim that RAGE 9 uses sparse virtual texturing ([@JamiesAct](https://x.com/JamiesAct/status/2120128056409088118)) is **unverified**.
- **Crimson Desert's in-house BlackSpace engine** won Develop's 2026 Technical Innovation award over Death Stranding 2 and DOOM: The Dark Ages ([@SERBrator](https://x.com/SERBrator/status/2077749125857087756)). A widely shared take ([@ericarrache](https://x.com/ericarrache/status/1974559586238751149), 1620 likes) credits DS2's and Yōtei's 60 fps beauty to bespoke engines and a single hardware target. That's **believed**, not a technical claim.
- **UE 5.7 and 5.8 foliage tooling:** Quixel Megaplants (free, Nanite-Foliage-ready) and the Procedural Vegetation Editor ([80.lv](https://80.lv/articles/create-lush-nanite-foliage-ready-forests-with-this-free-quixel-asset-pack), [tutorial](https://www.youtube.com/watch?v=6Xq6gh6afa4)). Possible reference assets for our tree tests; check the license.
- **forge3d** ([@milos_gis](https://x.com/milos_gis/status/1968611889396470265)): a Rust wgpu renderer exposed to Python for headless terrain and map rendering, https://github.com/milos-agathon/forge3d. The closest open-source cousin to our headless and Python use case. **Reference** for its Python packaging.

## Skipped

- Most "photorealistic UE5 environment" posts are art and kitbashing showcases with no technique (for example [80Level](https://x.com/80Level/status/1892212543596474749)), AI-generated images or prompts, or AI one-shot demos with no write-up.
- Shader-stutter complaint threads add nothing that system.md §5 (retired) doesn't already cover.

---

# Round 2 (2026-12-10, evening): suggested accounts and a wider sweep

Method: we read the latest 25 original posts from each of 18 suggested accounts, plus 22 topic searches. Account notes are in [accounts.md](accounts.md). Entries below are only the items that traced to something usable. Same labels and verdicts as above.

## Water and fluids

### 26. Directed Ocean: a 0.37 ms 3-cascade FFT ocean in pure WebGPU (jgrebski, 278 likes)
- **Post:** https://x.com/jgrebski/status/2127524438006530380. It's an X Article. Code: [directed-games/directed-ocean](https://github.com/directed-games/directed-ocean) (MIT). Demo: https://directedgames.com/packages/directed-ocean/
- **How (from the article):**
  - **Waves:** JONSWAP spectrum plus Mitsuyasu spreading, in real SI units (wind m/s, fetch km). Three periodic 128² cascades at **384 m / 72 m / 13.5 m**, with smoothstep crossover windows that sum to 1, so tiling isn't visible.
  - **Smooth transitions:** phases are seeded once. Wave modes relax toward the target spectrum at `clamp(8/ω, 0.45, 14)`, so a wind change never pops.
  - **FFT:** a radix-2 IFFT in workgroup shared memory.
  - **Foam:** from the smaller eigenvalue of the displacement Jacobian. It goes into persistent ping-pong foam buffers that advect downwind and decay over about 1.9 s.
  - **Normals:** a renormalized mip chain for normals and foam to prevent horizon shimmer.
  - **Shallows:** Beer–Lambert absorption over an analytic shoal.
  - **Buoyancy:** height queries on choppy waves invert the horizontal displacement with **4 fixed-point iterations** (`q = world − wave(q).xz`). Buoyancy and spray stay on the GPU with zero readback.
- **Numbers (claimed):** 0.37 ms/frame at 1280×800 in Chrome on macOS (0.19 ms of that is the solver); 1.13 ms for the WebGL2 fallback.
- **For us:**
  - This is the closest existing WGSL template for the ocean tier.
  - The fixed-point inverse is exactly what a terrain-and-water query service needs for choppy water.
  - SI-unit spectra fit the simulator.
- **Verdict:** **Adopt**, as a reference implementation to port. It's MIT.

### 27. Flow maps computed from potential flow, not painted (vidar_0208, 220 likes)
- **Post:** https://x.com/vidar_0208/status/2129864184225509480
- **How:**
  - **The map:** a velocity texture of about 7 cm per texel, computed as uniform stream plus 2D potential flow around each rock (flow past a cylinder), plus a counter-rotating eddy pair behind each rock, fading to zero at the banks.
  - **Animation:** two texture phases half a cycle apart, cross-faded, with per-pixel noise offsetting the cycle (Vlachos, Portal 2, SIGGRAPH 2010) so the river doesn't pulse.
- **For us:** rivers on generated terrain can get flow maps procedurally. A provider can derive them from the same terrain that places the rocks, so no hand-painting is needed. Floating debris samples the same field.
- **Verdict:** **Adopt** (cheap; shader only).

### 28. VRCFluid: 1M-particle SPH on a sparse hash grid, without compute shaders (Michael_Moroz_, 1831 likes)
- **Thread:** https://x.com/Michael_Moroz_/status/2114634068318883866. The author is Chief Scientist at ZibraAI. The product is commercial ([Booth](https://misham.booth.pm/items/9047865)).
- **How (thread):**
  - A **sparse hash grid**, so fluid isn't confined to a box.
  - Runs in fragment shaders, with 64K to 1M particle tiers.
  - The surface is meshed with **marching cubes every frame**, then shaded in screen space with refraction, absorption and scattering.
  - Static colliders are baked on the GPU in the editor; dynamic ones are captured live.
- **For us:** proof that local "boundless" fluids are feasible on modest hardware. The sparse-hash layout matches our sector and tile keys. Numbers are claimed.
- **Verdict:** **Reference** for interactive local water (splashes, streams near the player).

### 29. GPU grid fluids done right: the parts tutorials skip (VL_Shch, 891 likes)
- **Article:** https://x.com/VL_Shch/status/2127848190577930744. Interactive edition: https://vlsch.com/blog/fluid-simulation-navier-stokes
- **Takeaways:**
  - A Stam stable-fluids base.
  - **Persistent pressure** (warm-start the Jacobi solve from last frame).
  - **Dye at higher resolution than velocity** (128 velocity vs 768 density).
  - **Drop diffusion and use dissipation only.**
  - **Vorticity confinement** (Fedkiw, Stam & Jensen 2001).
- **For us:** the recipe for cheap smoke, steam and dust over grids. Pair it with wavelet turbulence ([Kim et al. 2008](https://cgl.ethz.ch/Downloads/Publications/Papers/2008/Kim08/Kim08.pdf), [source](https://www.cs.cornell.edu/~tedkim/WTURB/source.html)) to add sub-grid detail.
- **Verdict:** **Adopt**, as the baseline for grid fluids.

### 30. Whole-planet GPU water simulation (skater105, 155 likes)
- **Post:** https://x.com/skater105/status/2129811463749668939: a sea rising up a river valley in a hobby planet simulator. No code or write-up.
- **Also:** Hello Games gave a GPC 2026 talk on dynamic water on a sphere in No Man's Sky ([Griff_](https://x.com/Griff_/status/2122628238694609352)). The recording wasn't found yet.
- **Verdict:** **Watch.** Get the NMS talk video when it's posted.

### 43. "2.5D" fire and smoke: a 2D fluid sim on a camera-facing plane (r4nM4_64, 212 likes; originals 2,786 and 1,211)
- **Posts:**
  - [Dec 11 repost](https://x.com/r4nM4_64/status/2131405339463762232) (10:06 AM ET, in Japanese). It tags "this year's best-performing post" and says: real 3D fluids are usually too expensive for real-time games, but this uses a 2D fluid to fake a 3D look, at very low cost and with good looks (claimed).
  - The two videos are 20.5 s and 19.3 s. They match the durations of the original posts, so they look like reposts of the November demos:
    - [Nov 11 torch demo](https://x.com/r4nM4_64/status/2120431026191344067) (2,786 likes).
    - [Nov 13 follow-up: interacts with 3D objects](https://x.com/r4nM4_64/status/2121168371509322107) (1,211 likes; brazier and a moving ring).
  - The Nov 11 post quotes his [Ocarina-of-Time-remake fluid fog demo](https://x.com/r4nM4_64/status/2119862967441527084) (2,448 likes).
- **Shows:** a torch and a brazier with flame, smoke and embers. Mid-video, a debug view shows the sim as a **flat black quad that turns to face the camera** as the view orbits. In the brazier clip a torus moves through the plane and the flame wraps around it.
- **Engine:** **three.js.** He says in a [reply](https://x.com/r4nM4_64/status/2121809268655677711) that it's "three.js and too many hard code". It's "just a tech demo, far from a functional plugin" ([reply](https://x.com/r4nM4_64/status/2121648328656240727)). His bio says Godot/Blender technical artist, but this demo isn't Godot. It isn't Unity or UE either.
- **How (from his replies):**
  - **Display:** "it's like a billboard". One 2D Eulerian sim lives on a camera-facing plane.
  - **Forces:** 3D forces are projected onto the 2D plane, so he says viewing from above "works fine too" (claimed; not shown in the clips).
  - **Obstacles:** 3D objects interact via an SDF: "I used SDF to get the 'projection' of this geometry on the plane. Then set obstacles in that fluid sim."
  - **Source:** he learned the idea from [Ubisoft La Forge's SCA 2020 talk](https://x.com/r4nM4_64/status/2120437332885283310). A next step he suggests but didn't do is depth maps, so fluid and objects occlude each other.
  - A replier's point is worth keeping: the sim is always changing, so the reorientation as the camera turns goes unnoticed.
  - Not stated: resolution, solver, frame cost.
- **Prior art (web):**
  - **Torch 2.5D**, A. H. Rabbani and S. Khiat, Ubisoft La Forge, SCA 2020: [video](https://www.youtube.com/watch?v=_3eyPUyqluc), [paper PDF](https://shahinrabbani.ca/uploads/8/9/0/5/89055470/fast_eulerian_fluid_simulation_in_games_using_poisson_filters.pdf), [interview](https://news.ubisoft.com/en-us/article/6AhZ4eDE5IdXCfqYjVUHVQ/animating-the-future-developer-interview).
    - **Display:** a 2D sim with camera-aware UV and 3D transforms, so the fire looks invariant to camera moves.
    - **Forces:** 3D forces (wind, motion) are projected into 2D, with Perlin noise for the missing axis. A persistent global wind direction keeps the look stable as the plane turns.
    - **Collision:** comes from depth-buffer edge detection.
    - **Pressure solve:** **separable Poisson filters** replace the Jacobi pressure solve. Claimed figures on a GTX 1060 at 128²: 17.4 µs vs 350 µs for the projection, and 95 µs vs 418 µs per full step.
    - **Follow-up:** [Compact Poisson Filters, SIGGRAPH 2022](https://dl.acm.org/doi/fullHtml/10.1145/3528233.3530737), whose demo has 60 independent camera-facing billboard fire sims.
  - **Commercial plugins doing the same:**
    - [FluidNinja LIVE](https://majorsmash.github.io/fnl-docs-v2/descriptors/ninjalive2-params/) (UE). Its "CameraFacing" mode has a documented torch-in-moving-air setup. A replier pointed out it "did this a long time ago".
    - [FluXY](https://www.virtualmethodstudio.com/fluxy/docs/index.html) (Unity). It's 2.5D, projects objects and forces into the plane, and its pressure step uses a separable Poisson filter from the Ubisoft talk.
  - **Open code:**
    - [artcodev/three-fluid-fx](https://github.com/artcodev/three-fluid-fx/) is 2D stable fluids with a WGSL compute path, but has no 3D coupling.
    - [smoke-studies](https://github.com/zuanyang0809-droid/smoke-studies) does 2.5D cards, but its sim runs on the CPU.
    - We didn't find an open implementation of the full camera-facing plus projection technique. Licences are unchecked.
  - **The full-3D alternative** is GPU Gems 3 ch. 30, "Real-Time Simulation and Rendering of 3D Fluids" (Crane, Llamas, Tariq): a 3D grid plus raymarching. It costs far more. [dgreenheck/threejs-fire-pro](https://github.com/dgreenheck/threejs-fire-pro) is a current WebGPU sparse-3D example.
  - **Baked flipbooks** (EmberGen-style) are cheaper still, but don't react to wind or objects. Torch 2.5D also offers a bake option. We didn't research EmberGen this round.
- **For us:** this is the right tier for torches, campfires, chimneys and braziers in the game track. Per emitter it costs one small 2D grid (for example 128²) plus a quad. It reacts to wind from the same wind field as grass (#38) and to nearby objects via the SDF.
- **Headless/RL caveat:** the sim plane follows the camera, so the sim state depends on the view. Two cameras see different fire. Pick one: orient each emitter's plane to a fixed "primary" camera, or freeze the plane orientation per emitter. Use world-facing mode, as in FluidNinja, for research runs.
- **wgpu:** ping-pong storage textures in compute: advect, buoyancy, vorticity, then either a 2-pass separable Poisson filter or fixed-count Jacobi. It needs no atomics, so with a fixed dt, fixed iteration counts and seeded noise it's deterministic on a given backend. Bit-exactness across vendors isn't guaranteed. Draw as a depth-tested, alpha-blended quad sampling density/temperature through a blackbody ramp.
- **Verdict:** **Adopt for the game track** (effects tier). Build from the Ubisoft papers, not the demo; there's no code.

### 44. Water Pro v4: wake fields, terrain-registered shorelines and movable "terrain" (dangreenheck, 590 and 167 likes)
- **Posts:**
  - [Boat wakes, reworked after GTA VI](https://x.com/dangreenheck/status/2131479757963600310) (Dec 11, 3:02 PM ET; 45 s video, 590 likes, 173 bookmarks).
  - [Objects registered as terrain, moved at runtime](https://x.com/dangreenheck/status/2131507542287372541) (Dec 11, 4:52 PM ET; 21 s video, 167 likes).
  - Both are demos for **Three.js Water Pro v4**, a commercial WebGPU ocean library (FFT waves, foam, buoyancy). v4 is a ground-up rewrite; his Dec 10 post says it launches Dec 17, and on Dec 12 he said v4 drops WebGL. We read the text, not the videos.
- **What the posts say:**
  - Wake: people criticised his earlier boat wakes. He then "boated around in GTA VI last night for a few hours", looked at how it does wakes, and "used that as inspiration". He doesn't say what he changed.
  - Movable terrain: "you can register objects as terrain and move them during runtime. Water is displaced as the object moves and the shoreline depth is automatically recalculated so breaking waves react accordingly."
- **How (from his other posts, replies and the public docs; v4 internals are unpublished):**
  - **Shoreline:** he found a way to "bake most of the calculations" and use "only a very fast solver for the leading edge of the swash", instead of a full shallow-water solver ([Nov 2](https://x.com/dangreenheck/status/2117398465256800371)). The user "registers the terrain with a single function call"; it "bakes the local region to a depth texture" ([reply](https://x.com/dangreenheck/status/2118167054159118489)). Mesh-based breaking waves failed "on complex shorelines, i.e. when waves collide at an angle" ([reply](https://x.com/dangreenheck/status/2129945731930997129)).
  - **Splash:** particles (small droplets plus mist). Camera-facing flipbook billboards clipped through terrain, and shoreline-aligned ones looked wrong at an angle ([Nov 10](https://x.com/dangreenheck/status/2120023211588919488)). The same post says LiquiGen mesh export was too large.
  - **Foam:** one unified system for waves, wakes and breakers, with Langmuir streaks and spindrift ([Nov 30](https://x.com/dangreenheck/status/2127538054017814905)). Water also deforms around pier posts ([Dec 7](https://x.com/dangreenheck/status/2129825849964663271)).
  - **Wake field (v3 docs, the baseline; [guide](https://docs.threejswaterpro.com/guide/wake.html), [API](https://docs.threejswaterpro.com/api/wake.html)):** each registered object is a *generator* that stamps a disturbance along the path it travelled since the previous frame. A single field spreads and fades the disturbance with **deep-water dispersion**, which gives the feathered Kelvin shape. Parameters: hull `depth` (the only amplitude control), footprint `radius`, bow and stern offsets as two generators that superpose, a `teleportThreshold` (5 m, so respawns inject nothing), `friction`, and a foam rule (foam deposits where surface steepness |∇h| exceeds a threshold and decays per frame). The field is 256–1024² texels over **700 world units centred on the camera's view**, with up to 16 generators injecting per frame, and it is off at the low tier.
- **Numbers (claimed):** above 60 FPS at 1440p on an M5 Pro at the highest quality ([Dec 4](https://x.com/dangreenheck/status/2128993423424131306)). He also runs a headless test lab across 5 devices and several scenarios, including shoreline and wake ([Dec 1](https://x.com/dangreenheck/status/2127836858935853100)).
- **Code and licence:** none public. Water Pro is a paid product with a "Commercial Software License Agreement" (linked from the [store page](https://threejsroadmap.com/assets/threejs-water-pro); not read). The v3 docs are public.
- **For us:** three separable ideas.
  - **A wake and interaction layer over any water surface.** Moving objects are stamps swept between frames into a dispersive height-and-velocity field, so wakes need no per-object simulation.
  - **Shoreline depth as a baked, per-region depth texture.** Our terrain already provides the height, so the depth texture falls out of the tile cache. Re-baking the affected region when a registered object moves gives the "movable terrain" behaviour.
  - **A cheap local solver only at the swash line**, with particles for splash.
- **Headless/RL caveat:** the v3 field is centred on the camera, so its state depends on the view (the same problem as #43). For us the interaction field should be anchored to world tiles, stepped with a fixed dt, with generator stamps applied in a fixed order (additive float blends are order-dependent) and no history that depends on the camera.
- **wgpu:** an `R16Float`/`Rg16Float` ping-pong storage texture clipmap in compute. Stamps are line-segment splats. Dispersion can be a small separable kernel or a frequency-space step. Shoreline depth is a render-to-texture of the terrain height. Particles are plain compute-emitted instances.
- **Verdict:** **Adopt the design** for the water interaction layer (techniques.md, "Round 5 additions"). We don't need the library; the v3 docs are enough to specify it.

## Terrain, snow and texturing

### 31. Terrain-to-object blending (TheRealEricHu, 181 likes)
- **Post:** https://x.com/TheRealEricHu/status/2123389969062633652
- **How:** a distance-based blend region on the object samples the terrain's runtime virtual texture with triplanar mapping. It also **lerps the object normal toward the terrain normal**.
- **For us:** rocks, roots and props that sit in the ground instead of on it. This is a cheap trick with a large visual payoff.
- **Verdict:** **Adopt.**

### 32. SDF bricks in clipmaps, two-pass occlusion and tight brick bounds (miketuritzin, 404/311/299 likes)
- **Posts:**
  - [Two-pass occlusion thread](https://x.com/miketuritzin/status/2130411519980769280)
  - [brick drawing](https://x.com/miketuritzin/status/2125374985116254283)
  - [tight AABB paper](https://x.com/miketuritzin/status/2128240690446680103) → [NVIDIA 2023](https://research.nvidia.com/publication/2023-05_tight-bounding-boxes-voxels-and-bricks-signed-distance-field-ray-tracer)
  - [Dreams allocator](https://x.com/miketuritzin/status/2128280939960930549)
- **How:** rasterize each brick's bounds, then raymarch the SDF in the fragment shader. Draw near (fine) clipmap levels first to seed depth. The tight bounding box of a trilinear SDF cell skips empty space.
- **For us:** a concrete design for the voxel tile replacement (must-integrate #2). The two-pass culling itself is already in the survey.
- **Verdict:** **Prototype**, in the voxel or overhang track.

### 33. Nanite Tessellation, written up by Brian Karis (562 likes)
- **Posts:** https://x.com/BrianKaris/status/2018155984678736293 and https://x.com/BrianKaris/status/2033262001187954704
- **Links:** [Blog series](https://graphicrants.blogspot.com/2026/02/nanite-tessellation.html), [Nanite REYES](https://graphicrants.blogspot.com/2026/02/nanite-reyes.html), [variable-sized work](https://graphicrants.blogspot.com/2026/03/variable-sized-work.html).
- **For us:** the authoritative source for close-range displacement of rock, snow and bark on cluster geometry. Read it alongside Hable's tessellation talk (techniques.md).
- **Verdict:** **Reference.** Read it before designing close-range displacement.

### 58. Stochastic Voronoi tiling that hides repetition, with a measured cost (vidar_0208, 436 likes, 317 bookmarks)
- **Post:** https://x.com/vidar_0208/status/2130740089978319212 (Dec 9, 2:03 PM ET). The whole method is in the post text and video; no repo. Unity, Apple M4.
- **Mechanism (author's text):**
  - Cut uv space into unit cells (about one per 2 m tile). Each cell's hash gives a feature point (centre + (random - 0.5) × 0.85), a texture offset and a random rotation. A pixel finds its nearest feature point in the 3×3 neighbours and samples at `R·(uv - p) + p + o`. The content is moved and turned, never stretched.
  - **Border band:** keep the second-nearest distance d2. Weight w1 = 0.5 + 0.5·smoothstep(0, 0.2, d2 - d1), w2 = 1 - w1. Over 200,000 random points, 42.1% of the ground is in the band (2 samples) and 57.9% takes 1.
  - **The 1-pixel seam fix:** the uv jumps by the cell's whole offset across a border, so the GPU picks the smallest mip. Take ddx/ddy of the plain, continuous uv, rotate them by the cell's R and pass them to `SampleGrad`.
  - **Contrast:** plain `a·w1 + b·w2` goes grey. Use the Heitz and Neyret (2018) variance-preserving blend `((a - m)·w1 + (b - m)·w2) / sqrt(w1² + w2²) + m`, with m the texture's mean colour (computed once, linear space).
  - **Measured:** Apple M4, 2160×1920, 20 frames ending in a readback: tiled 6.16 ms, Voronoi 6.58 ms (+0.43 ms). With the ground hidden 2.67 ms, so the ground goes from about 3.5 to 3.9 ms (+12%). CPU wall times only, since Unity has no GPU timer on Metal here.
  - **Limits (author's):** the variance blend can overshoot (green leaks into stone cracks); a border can cut a whole slab and ghost it across a 0.4 m band; free rotation only works for textures with no direction (bricks or baked light need quarter turns or none).
- **For us:** this is the missing detail under must-integrate #17 (hex-tiling plus object blending): a cell-random offset and rotation with the gradient fix and the variance-preserving blend. The sample-gradient detail matters in WGSL too: `textureSampleGrad` with the derivatives of the continuous uv. It also costs 2 samples in 42% of pixels, which the terrain material budget should count.
- **Verdict:** **Adopt** as the repetition breaker for terrain albedo and normal layers.

### 59. Roblox Terrain: signed-distance-field terrain, virtual texturing and projected decals (RobloxCreators, 1,970 likes, 568 bookmarks)
- **Post:** https://x.com/RobloxCreators/status/2128288626689913331 (Dec 2, 7:42 PM ET); [DevForum announcement](https://devforum.roblox.com/t/create-expansive-immersive-worlds-signed-distance-fields-virtual-texturing-and-projected-decals/5012799) (Early Access, updated Dec 10). Closed engine; no code. We read only the announcement; the deeper explanation is in an RDC 2026 talk we did not find.
- **What is stated:**
  - **SDF terrain** replaces the old voxel material grid. It "makes it far easier to create sharp details and smooth surfaces", and the old "staircase" artifacts go away. The flatten tool now works on everything inside the brush, so caves and overhangs can be filled or extruded; the flatten plane is no longer tied to the Y axis. Water is a "Fill Water" tool that conforms to existing terrain rather than a painted material. The before and after screenshots list 1.02 MB and 2.02 MB (the screenshot sizes, not a data size).
  - **Virtual texturing:** "instead of the engine expensively remixing terrain materials from scratch every single frame, VT generates the material data exclusively for the visible tiles exactly once and stores the results in a texture. The engine then looks up and reuses these tiles as long as they remain on screen even far off in the distance." The announced gains are sharper far materials, cleaner transitions between materials (the snow-to-grass boundary is the example) and lower cost.
  - **Projected decals** follow the terrain surface; they take colour, normal, roughness and metalness maps and "together, SDFs and VT enable" them, with path splines promised next.
  - Update log: a fix list includes chunk-border seams "on place load and while sculpting" and local lights not casting shadows from newly raised terrain, which are the failure modes to expect from tiled material caches.
- **For us:** it confirms the design in our terrain material section: terrain materials are blended once into cached tiles and reused, not re-blended per pixel per frame. Their bug list gives the test cases: tile-border seams and cache invalidation on edit. Decals that conform to terrain follow from having a height or SDF to project against. Pairs with Grassworks' terrain-texture breakdown (single tiled texture, noise layer, colour map, grass-base layer, all textures 1 MB in total; [post](https://x.com/Bk23544/status/2130232152424071423), 100 likes).
- **Verdict:** **Reference.** Adopt the "bake visible material tiles once, reuse" rule for our terrain material cache (see #35 and must-integrate #15 for how it meets GPU compression).

## Lighting and GI

### 34. Lumen Lite: an irradiance field with probe occlusion and automatic probes (EpicShaders, 477 likes)
- **Post:** https://x.com/EpicShaders/status/2070573554135953556 and its [follow-up](https://x.com/EpicShaders/status/2070574037453898123). Docs: [UE 5.8 release notes](https://dev.epicgames.com/documentation/unreal-engine/unreal-engine-5-8-release-notes#lumenlite(beta)).
- **What:**
  - Medium GI quality in UE 5.8 is an irradiance field with probe occlusion.
  - Probes are placed automatically in a camera-centred world-space clipmap (per search summaries of the docs).
  - It's "lower quality than Lumen High, but… 2x faster", and the default on Switch 2 within a 60 fps budget (claimed).
- **For us:** Epic's own low tier is a DDGI-style probe field. It's a strong **baseline** to compare against Radiance Cascades for our M3 target. It's cheap, stable and resolution-independent. Maxime Heckel's [WebGPU probe-GI post](https://blog.maximeheckel.com/posts/lighting-that-feels-just-right/) is a small, readable implementation of the same idea.
- **Verdict:** **Prototype** next to Split RC (must-integrate #8).

### 46. Meep Bistro: 129 cached-shadow local lights, baked Brick4 GI, and a real-time screen-probe GI mode (SoftEngineer, 125 likes, 96 bookmarks)
- **Post:** https://x.com/SoftEngineer/status/2131650817778438402 (Dec 12, 2:22 AM ET): "Global Illumination, 127 dynamic lights, WebGPU, 240 FPS", Lumberyard Bistro, [live demo](https://server2.company-named.com/demos/2026/12/bistro/), [repo](https://github.com/Usnul/meep3-bistro), [engine](https://www.npmjs.com/package/@woosh/meep-engine). The demo page needs JavaScript and WebGPU, so we didn't run it. He doesn't name the GPU.
- **What the repo says (read its README):** the post's wording is looser than the repo, and the difference matters.
  - **Lights:** the README counts **129** local lights, not 127. Each light's shadow is "**drawn once and kept**" (`shadow_refresh_automatic = false`; the scene is static), at a fixed resolution per light.
  - **Indirect light is baked, not real-time:** a **Brick4** volumetric lightmap (`lightmap.svlm`), 433,774 probes in 15.3 MB (budget 16 MB), cells down to 0.5 m. The bake runs on the GPU in headless Chrome and traces 8192 paths of up to 5 bounces per probe (26 minutes on his machine). With GI off the scene falls back to the sky's image-based light.
  - **Sky:** a physical atmosphere (Hillaire) at blue hour, sun 4° below the horizon, which lights the street only through the sky.
  - **Content:** the whole scene is one MTF package with BC7/BC5 and ASTC 4×4 block-compressed textures (274 textures, 2 GB, committed to the repo), with coarse mips loaded first and finer levels fetched by range request.
- **Shadow-resolution rule (worth keeping):** every light gets a shadow patch of side `k · d / τ`. `d` is the median distance at which 4096 rays from the light first hit something. `k` is the width of the light's projection at unit distance (a spot is `2·tan(angle)`, a point light is `√(4π)`). `τ` is one world-space texel width for all lights, chosen as the smallest value for which all patches fill half of an 8192² atlas. Here that is about 3.3 cm, with sides from 64² to 1120², rounded to 32 and clamped to 64–2048. The atlas is a 256 MB depth texture.
- **Meep's GI modes ([docs](https://meep.company-named.com/docs/rendering/global-illumination/)):** IBL, the baked **Brick4** (a sparse tree of 4×4×4 probe bricks, 27 children per node, refined only where a BVH says geometry exists, second-order SH colour packed to 28 bytes per probe), and the real-time **ScreenProbes** ([example](https://meep.company-named.com/examples/screen-space-probes/)). The last one is the same family as #34 and #14. A frame places probes every N pixels (position cycled over 8 frames, plus adaptive probes at depth edges), traces octahedral rays through the hierarchical depth buffer and then through an SDF brick clipmap with world-space probes behind it, importance-samples last frame's bright directions, filters spatially, projects to SH, and accumulates temporally.
- **Licence:** **Meep is proprietary, source-available** ([LICENSE](https://unpkg.com/@woosh/meep-engine/LICENSE)). The free tier covers a project while both its funding and its revenue are under US$50,000; above that you need a paid licence. Modified engine source must stay internal, shipped only as compiled code. **meep3-bistro has no licence file** (we looked for LICENSE, LICENSE.md and COPYING on main), so by default nobody may reuse its code. The Bistro scene itself is Amazon's; we didn't check its licence.
- **For us:**
  - The post's "dynamic" lights are shaded live, but their shadows are cached, and the indirect light is baked. Read it as a static-scene result, not as 127 shadowed dynamic lights with real-time GI.
  - The **constant-texel-density rule for cached local-light shadows** is the part to copy: it removes per-light tuning, and the atlas budget falls out of one number.
  - **Brick4** is a compact on-disk format for baked indirect light on authored static levels (games). It doesn't fit generated planets directly, but a per-tile probe-brick cache is a possible baked tier for game levels built on the terrain.
  - **ScreenProbes** adds nothing over our Split RC and Lumen-Lite candidates (#14, #34), apart from one more data point that screen probes with an SDF fallback are becoming standard.
- **Headless/RL caveat:** baked Brick4 is deterministic given its seeds. ScreenProbes is not frame-independent: jittered placement over 8 frames and temporal accumulation make frame N depend on frames before it. For reproducible captures use a fixed warm-up of N frames from a fixed state, or disable accumulation.
- **wgpu:** all of this is compute and plain textures. Probe bricks are a storage buffer plus an indirection tree. Shadow atlases are a depth texture array or a large 2D atlas, and 8192² depth is within wgpu's default limits on desktop (verify per adapter).
- **Verdict:** **Reference.** Take the shadow-sizing rule. Revisit the Brick4 format if we ever need baked indirect light for authored game levels.

### 50. "Ray" for Minecraft: voxel ray-traced lights, a physical lens model, and rebuilt rain (kuwamain, 5,647 likes, 1,469 bookmarks)
- **Post:** https://x.com/kuwamain/status/2131686326483464652 (Dec 12, 4:43 AM ET; in Japanese): progress on the new Minecraft shader Ray, "rebuilt the rain completely". We read the text only. A [reply](https://x.com/kuwamain/status/2131760401151152161) says the key changes are the texture of wet ground and puddles, and rain simulated in the vertical direction, "which is not possible with flat polygons". A [companion post](https://x.com/kuwamain/status/2131691504402137133) shows rain streaking past street lamps in wind. He gives no technique for the rain.
- **Shader:** [kuwacom/ray](https://github.com/kuwacom/ray) (v0.1.0 alpha, for Iris on Minecraft Java; GLSL 4.60 with compute shaders and SSBOs; Windows only, because macOS has no OpenGL compute). From its README:
  - **Voxel ray-traced lights:** the world around the camera is voxelised, and torches, lanterns, held lights, dropped torches, burning mobs and fireballs all cast shadows shaped by what blocks them. Players and mobs occlude too. A voxel LOD extends lights and shadows past the fine range. Lantern side windows cast light.
  - **Water and glass:** refracting water, colour per sea, lake and river, and caustics and light shafts from waves. Glass and ice refract with their thickness and trace through to water behind or off-screen. Rain puddles reflect light onto nearby walls and ceilings as moving patterns.
  - **Physical lens simulation as post-processing:** presets from old lenses (Helios 44-2, Sonnar) to ultra-wide (Hologon, Flektogon) and fisheye. **12 presets are computed from prescriptions in patents.** Ghost colour and shape, distortion, vignetting, bokeh shape and chromatic aberration vary per lens. It also has real exposure modes (long exposure, panning) and analog-noise film looks.
- **Licence:** "Ray Shader License 1.0" ([LICENSE](https://github.com/kuwacom/ray/blob/main/LICENSE); custom, all rights reserved unless granted; read through section 1.5 of the redistribution terms). "Normal Usage" is free: playing, recording and publishing the results, and modifying for personal use. Forks must differ substantively, credit the original, and be distributed **solely under this licence**, so code from it can't go into our engine. Reading it for ideas is fine.
- **For us:** two ideas.
  - **A physical lens module as the last pass of the pipeline.** For research, robotics and RL, a fixed, parameterised lens model (distortion, vignetting, chromatic aberration, bokeh, ghosting) from a lens prescription gives camera-accurate observations instead of ad-hoc image augmentation. For games it's a cinematic option. It is plain compute with no state, so it's fully deterministic.
  - **Voxel-traced local lights** repeat what #46 and the radiance-cascade entries already show for near-camera shadows. Dynamic emissive objects as light sources that cast correct shadows is the game-track benefit.
  - **Rain:** unverified. We can't tell whether it's volumetric streaks, particle slabs or a screen-space layer. A wetness model already exists (must-integrate #18). Worth re-checking if he writes it up.
- **wgpu:** the lens pass is a compute shader after tonemapping (or before, in linear HDR). Ghost and bokeh rendering from prescriptions is a ray trace through lens surfaces into a sparse texture. No special features needed.
- **Verdict:** **Adopt the lens-module idea** (design only). **Watch** the rain.

### 62. CORTAO: screen-space ray tracing against circular occluders (theagentd; Godot port by unrealpaulo, 49 likes)
- **Post:** https://x.com/unrealpaulo/status/2131726149445456053 (Dec 12, 7:21 AM ET): "Got Claude to help me replace Godot's SSAO with CORTAO ... Left Godot's SSAO / Right CORTAO at half-res". The port's code isn't linked. The reference repo is [theagentd/CORTAO](https://github.com/theagentd/CORTAO) at `420b168` (Nov 15), **MIT** (Daniel Isheden), GLSL and HLSL compute shaders, header-only.
- **Mechanism** (README, `src/shaders/CORTAOMainPass.h`):
  - A **prepass** linearises depth, packs a low-precision sphere-map normal into its low bits (default 10 bits, even values 4-20) and builds all mips in one compute shader (README "The prepass"). A **main pass** builds a proxy of the neighbourhood from **circular occluders** sampled from that buffer and ray-traces up to **32 rays per pixel** against them, using a **precomputed occluder lookup table** (shipped tables from 24×24×16×16 to 64×64×32×32 as `.bin` and `.dds`; generator `utils/generators/OccluderLookupTableGenerator.py`). An optional **filter pass** is a sparse prefilter built to feed a temporal filter, not to remove noise on its own.
  - Ray directions are a golden-angle spiral over the hemisphere (`CORTAOMainPass.h:131-135`). Occluder radius is clamped by depth (`:397`) and enlarged on slanted surfaces to compensate for their smaller screen footprint, up to a configurable limit.
  - **Bent normals** come from the same rays: the author says "more accurate bent normals with approximately half the performance overhead of GTAO".
  - **Why not horizon-based:** the README says GTAO's hemisphere slices skew on surfaces that don't face the camera, so it fails to converge to a ray-traced reference except in trivial cases, and it over-occludes on depth discontinuities. Fewer samples only coarsen the occluder proxy, giving an error that alternates between over- and under-occlusion and cancels when filtered, so the look stays consistent across quality settings.
  - **Claims (the author's graphs; not reproduced by us):** in simple scenes the same quality as GTAO in under half the GPU time, or up to 4× lower average squared error at equal time; in complex scenes lower error at every sample count.
  - **Quality tiers:** Minimal 4, Very Low 6, Low 8, Medium 12, High 16, Very High 24, Ultra 32 samples; the sample count is a compile-time constant (shader permutations); 4 is the floor "before the algorithm begins to break down". It needs no hardware ray tracing, and Vulkan 1.0+, D3D12, D3D11 and GL 4.3 are tested. A Carbon Engine variant exists for wide-depth space scenes.
- **For us:** terrain-scale scenes have huge depth ranges and thin occluders (fences, grass cards, tree trunks), exactly where GTAO misbehaves. A compute-only SSAO with bent normals that feed sky and GI lookups, plus tunable tiers, is a good fit for a wgpu renderer (all compute, no RT). Two caveats: it still has no temporal filter of its own, and the occluder table is 4D, so check texture size limits.
- **Verdict:** **Prototype**, as our SSAO and bent-normal source. Also an easy A/B: compare to GTAO with the headless shimmer metric.

### 63. Virtual shadow maps without sparse textures: the GPU Zen 3 write-up (miketuritzin quoting graphics-programming.org, 324 likes, 324 bookmarks)
- **Post:** https://x.com/miketuritzin/status/2131100593435644006 (Dec 10): "Another great article on virtual shadow maps". Article: [Virtual Shadow Maps](https://graphics-programming.org/blog/virtual-shadow-maps) (Oct 12, 2026; GPU Zen 3 chapter). The article says the code is in **Timberdoodle (Vulkan)**, with also Frogfood and StratusGFX implementations; we did not open those repos or check their licences.
- **Mechanism (read in full):**
  - **Layout:** a directional light with **16 concentric 4096×4096 cascades**, each frustum twice the previous; the first is 2×2 m and the last covers 65 km. Each cascade is a sparse set of **128×128-texel pages**. A virtual page table (VPT) maps virtual to physical pages and holds allocated, visible and dirty flags; a physical page table is its inverse.
  - **No sparse-texture API:** the authors reject hardware sparse resources because knowing which pages to back needs a GPU readback, causing latency and pop-in. They allocate manually from a pool, all on the GPU: free invalidated pages, mark visible pages, fill allocator buffers, allocate, clear.
  - **Caching:** pages are kept after being drawn; cascade frusta snap to the page grid; the light only slides on a plane parallel to the near plane so cached depth stays valid; a sliding window with 2D wraparound addressing re-maps pages that enter to the slots of those that leave.
  - **Culling:** a hierarchical page buffer (like HiZ, but a max-reduction of the dirty flag) culls meshlets that touch no dirty page. Drawing uses task and mesh shaders in the article.
  - **Results** (RTX 3070, 5950X, a Bistro scene of about 4,000,000 triangles, moving camera): one 4096×4096 backing texture was enough for a scene with 5 km terrain and Bistro; mean GPU time, uncached 4096/128 **2373 µs** versus cached **388 µs** (bookkeeping 245 and 103 µs); uncached 2048/64 948 µs versus cached 320 µs. Shading at 1920×1080 costs 314 µs with no VSM samples, 375 µs at 1, 509 µs at 4, 635 µs at 8 and 886 µs at 16. The upper bound on memory at one shadow texel per screen texel is about the number of screen pixels.
  - **Future work in the article:** translucency, local lights, dynamic time of day, optimisations.
- **For us:** sun shadows over a planet need millimetre to kilometre range, which cascade stacks can't give without heavy memory. wgpu has no sparse textures, so this "manual page pool plus tables" design is exactly the route for us, and the page-dirty flag meshes with cached foliage shadows (must-integrate #6). Mesh shaders are experimental in wgpu; the same culling can be done with compute and indirect draws. Time-of-day changes invalidate every page, which matters for a sky that moves.
- **Verdict:** **Prototype** the page pool and sliding-window cache for terrain sun shadows.

## Materials, neural, compression

### 35. Neural material → BC transcoding, which is faster than plain decoding (SebAaltonen, 64/66 likes)
- **Posts:** https://x.com/SebAaltonen/status/2125363785586352372, https://x.com/SebAaltonen/status/2125348714474766804, https://x.com/SebAaltonen/status/2125348973150109752
- **Claims:**
  - The decoder wrote 8 B/texel and was 100% bandwidth-bound (about 110 GB/s on UMA LPDDR5X).
  - Adding a BC encoder in the same shader (3 B/px) made it **almost 2× faster**.
  - A DP4a transcoder handles "17x compressed neural material → 3xBC" for 10,000 2048² textures in 1 s on an Intel iGPU.
  - The same trick sped up Xbox 360 virtual-texture page updates through a 4× bandwidth cut.
- **For us:** our providers **generate** tile textures on the GPU. Compressing them to BC on the GPU as they're generated cuts residency and sampling bandwidth. On UMA Apple silicon, bandwidth is the budget.
- **wgpu:** BC sampling needs `TEXTURE_COMPRESSION_BC`. That feature exists on desktop backends and is believed to be available on Apple-silicon Macs. There are no storage writes to BC formats: write blocks to a buffer, then `copy_buffer_to_texture` (believed; verify).
- **Verdict:** **Adopt** (see must-integrate).

### 36. AMD AF-NTC: anisotropic filtering inside the neural texture decoder (GPUOpen, 28 likes)
- **Post:** https://x.com/GPUOpen/status/2128186091379343787 ([SIGGRAPH Asia 2026 session](https://sa2026.conference-schedule.org/presentation/?id=tcom_192&sess=sess196))
- **Claims:** "One noise-free decode per pixel at 25% of the BC7 size", with the decoder learning anisotropic filtering from the hardware sampler's inputs.
- **Verdict:** **Watch** (needs cooperative matrices; see techniques.md).

### 48. A GPU BC7 encoder that predicts error instead of searching (richgel999 quoting shaderjp, 42 likes, 43 bookmarks)
- **Posts:** [@richgel999](https://x.com/richgel999/status/2131652515393392796) (Dec 12, 2:28 AM ET): "BC7AnalyticalEncoder on GitHub by shaderjp (@masafumi): ultra fast, high quality full BC7 encoding on the GPU using modern analytical BC7 encoding techniques (bc7f algorithm). >100x speedup, full BC7 vs. DirectXTex Full." His [reply](https://x.com/richgel999/status/2131655118210912258) links the author's [write-up](https://www.shader.jp/blog/bc7-analytical-encoding-direct3d12/) (in Japanese, dated Dec 12; read in full).
- **What it is:** a **Direct3D 12 HLSL compute port** of Geldreich's bc7f idea ([BC7AnalyticalEncoder](https://github.com/shaderjp/BC7AnalyticalEncoder)), plus a comparison viewer and a CLI (`BC7EncodeCLI`, writes BC7 DDS). It is not Binomial's own GPU encoder, and the author says it differs from the CPU reference in several places. On a 128² photo, 979 of 1,024 blocks pick the same mode as the official C++ code, and only 202 blocks are bit-identical.
- **How it works:**
  - Instead of encoding many candidates and keeping the best, it **predicts each candidate's error from block statistics** and encodes only the top one (the "partial" variant encodes the top two and keeps the better).
  - Per 4×4 block it computes the mean and covariance. The line-fit error is the trace minus the leading eigenvalue (found with two matrix multiplies, not an eigen-decomposition). Endpoint-quantisation error uses Δ²/12 scaled by the interpolation weights. Index-quantisation error scales with the colour spread squared over 12(N−1)².
  - Partition choice for two-subset modes uses a 16-bit mask against BC7's partition table, taking the smaller of the XOR distance and its complement.
  - One thread handles one 4×4 block, in 8×8-thread groups (32×32 pixels).
- **Numbers (his measurements, RTX 4070, 1024² images, median of 100 runs):**
  - Landscape photo: analytical **0.147 ms** against DirectXTex Full **16.075 ms** (about 109×). PSNR is 45.57 against 46.22 dB.
  - The "100×" is against DirectXTex's *Full* (3-subset) mode. Against DirectXTex Quick, the same table gives 0.539 ms, so about 3.7×.
  - Other textures (analytical against Full, RGB PSNR): wood albedo 53.28 against 56.06 dB, wood normal 50.80 against 54.89, and **ORM 50.76 against 60.89 dB**. On the ORM map, 65,377 of 65,536 blocks chose mode 6, so independent channels were represented poorly. Normal-map mean angular error is 0.425° against 0.222°.
- **Licence:** **MIT** (LICENSE read). The reference CPU encoder, Basis Universal, is Apache-2.0 (accounts.md).
- **For us:** this supports must-integrate #15 (BC-compress provider-generated textures on the GPU as part of generation). Terrain albedo, normal and splat-derived materials that we generate at runtime can be compressed in the same frame budget, for a 4× VRAM saving over RGBA8. It is a candidate for the "fast" tier, with a slower high-quality encoder used offline.
  - **Caveats:** the quality loss depends on the texture type. Normals and packed ORM need a mode-aware or channel-aware path, and may need the "partial" variant or a different format (BC5 for normals). It was measured on one GPU.
- **Headless/RL caveat:** it is a pure per-block computation with no atomics, so on one GPU and driver the output is repeatable. Across vendors, float differences can flip a mode choice. Treat compressed bytes as cached artifacts keyed by input hash and encoder version, and compare decoded images by PSNR, not by bits.
- **wgpu:** a compute shader writes 16-byte blocks to a storage buffer. Then `copy_buffer_to_texture` into a BC7 texture (rows padded to the 256-byte alignment). That needs `Features::TEXTURE_COMPRESSION_BC`, which is common on desktop but not universal (not on most mobile and web adapters). The fallback is uncompressed RGBA8 or ASTC where available.
- **Verdict:** **Prototype** the algorithm in WGSL, measure on our textures, and wire it into #15. Reuse the author's test images and error methodology.

## Geometry and impostors

### 37. Impostor shape debates: strips, stars and plain quads (LincolnMargison 2475 likes; ThreatInteract 216; SamGCoder 202)
- **Posts:**
  - [Star polygon vs strips](https://x.com/LincolnMargison/status/2127937794999799898), which builds on [kvyverse octahedral tree impostors](https://kvyverse.com/octahedral-tree-impostors)
  - [quad overdraw counterpoint](https://x.com/ThreatInteract/status/2128277261736616060), citing [Humus on particle trimming](https://www.humus.name/index.php?page=Comments&ID=228)
  - [SmartImposter](https://github.com/SamG-Coder/SmartImposter) ([Skyrim demo](https://x.com/SamGCoder/status/2130175844773757185))
- **For us:** Lincoln's claimed rule of thumb is strips for ground-level views and stars for aerial views. Whether tight-fit geometry beats a plain quad depends on vertex cost vs overdraw. Measure it in our lab rather than adopting either.
- **Verdict:** **Prototype**, as an extension of entry 10.

### 49. TreeGen Studio: skeletal trees with a bone budget, per-instance wind and contact, plus impostor presets by memory (SamGCoder, 57 likes, 48 bookmarks)
- **Post:** https://x.com/SamGCoder/status/2131837944046739524 (Dec 12, 2:45 PM ET). The editor grew from 412 to 935 procedural assets (the README now says 975), including 500 tree species. New: skeletal mesh generation with GPU instancing, real-time wind and branch interaction, advanced impostor generation, Roblox export, 25 bark types, 560 leaf profiles. "Free, open source and MIT licensed", running in the browser. Links: [live editor](https://samg-coder.github.io/ProcThreeTree/), [repo](https://github.com/SamG-Coder/ProcThreeTree).
- **Licence:** **MIT** (LICENSE read).
- **How the skeletal export works ([docs/skinning.md](https://github.com/SamG-Coder/ProcThreeTree/blob/main/docs/skinning.md)):**
  - **Bone budget:** default 64. 16 or 32 for a stand of trees, 128 or 256 for near-camera detail. The trunk and major branches get joints first, and smaller twigs inherit their parent's weights. At most four normalised weights per vertex.
  - **Weights come from growth:** the generator records each limb's parent and attachment point while growing it. Branch collars blend into their parent, and foliage, fruit and blossoms follow their own shoot. The hierarchy is built before mesh reduction, so changing the LOD profile keeps the joints.
  - **Other plants** use one six-bone stem, and flat cards get five vertical sections so their centres can bend. A clump shares one response across its stems. 866 of 975 models support the skeletal export.
  - **Wind:** a standard quaternion animation called `Wind` is embedded in the GLB (6 s loop at 1×), plus per-instance phase. The runtime `createSkinnedInstances` takes 1 to 2,048 transforms (translation, rotation, uniform scale). `updateWind(seconds, strength 0–2, {speed, direction})` is called once per frame. A `push(instance, point, direction, strength)` call bends a branch for player contact, using stored per-joint tips and flexibility in `extras.treegen`.
  - A [reply](https://x.com/SamGCoder/status/2131856519318913350) adds an **Export → Shader wind** option: a ZIP with the GLB, a `wind.js` shader module and an example, for engines that prefer vertex-shader wind to skinning.
- **Impostors ([docs/impostors.md](https://github.com/SamG-Coder/ProcThreeTree/blob/main/docs/impostors.md)):** presets by use: Balanced (hemisphere, 5×5 grid of 192 px tiles, 7.03 MiB), Mobile (nearest view, 3×3 at 96 px, 0.63 MiB), Dense foliage (adaptive hemisphere, 7×7 at 192 px, 13.78 MiB), Full orbit (octahedral, 9×9 at 256 px, 40.5 MiB), Ground camera (ring blend, 25 azimuths at 5° elevation), High detail (9×9 at 384 px, 91.13 MiB). **Memory is `8 × (grid × tile)²` bytes** for the two textures. Nearest-view impostors snap at view boundaries; the blended modes interpolate four frames with parallax steps, up to about 40 texture reads per pixel. The README switches to impostors automatically above 240 trees, and the forest view goes up to 100,000.
- **For us:** this is the closest open reference for our tree path (the repo already holds #10 and #37 for impostors).
  - The skeletal export suggests how to cook foliage assets offline: a skeleton from growth, a bone budget per LOD, a wind clip, and extra data for contact.
  - Runtime: instance skinning in compute (see #47) with a per-instance phase hashed from world position, not instance index, so wind stays continuous across tile streaming. Contact comes from the terrain and water query service.
  - The impostor memory formula and the preset table are a ready budget table for our impostor tier.
- **Headless/RL caveat:** the wind phase and contact must be pure functions of (world position, sim time, contact events). The README doesn't say how the phase is derived (random per instance, or hashed), so we'd define that ourselves.
- **wgpu:** all standard: storage-buffer bone palettes, a compute skinning pass or vertex-shader skinning, atlas textures with array layers.
- **Verdict:** **Adopt the ideas** for the vegetation cook (bone budget, inherited weights, wind loop as data, shader-wind fallback). MIT, so reading and reuse are both fine; the code is three.js-specific.

### 61. TreeGen Studio 2.6: growth simulation, forest planning and an agent tool API (SamGCoder, 468 likes, 440 bookmarks)
Update to #49 (same project, 5 days and about 40 versions later: 975 assets, 500 trees).
- **Posts:** https://x.com/SamGCoder/status/2131571758138605893 (Dec 11, 9:08 PM ET; "131 species ... forests with up to 100,000 plants ... meshlets and camera-relative impostors ... free, open source and MIT"), https://x.com/SamGCoder/status/2131615865103876527 (64 likes; growth up to 500 years), https://x.com/SamGCoder/status/2131849805936898365 (47 likes; assets made with the project plus BlenderCLI, drawn in a fork of his Smart Imposters engine).
- **Code:** [SamG-Coder/ProcThreeTree](https://github.com/SamG-Coder/ProcThreeTree) at `4941933` (v2.6.1). **MIT.** About 40 modules in `src/`; we read the docs and the entry points, not every generator.
- **What is new since #49:**
  - **Seeded growth over site conditions** (`docs/growth.md`): inputs are `age` 1-500, `soil` (loam, sand, clay, peat, rocky), `terrain` (level, slope, ridge, valley), `water` 0-80 mm per week, `sunlight` 0-100, `sunAngle`, `fertility` and long-term `wind` 0-100 (root anchoring and lean). "The seed supplies a repeatable sequence of wet and dry years. Each year advances through four seasons. Soil moisture carries over; root establishment, stored reserves and accumulated damage carry over between years." The same seed and site replay the same history to any age, and **separate random streams keep existing branches stable as other branches emerge**. It is a visual model with approximate rates, not a predictor.
  - **Forest planning from tags:** `findSpecies(['eastern-australia','woodland'])` then `planForest({}, { species, count: 240, speciesLimit, seed })` (`docs/field.md`); `createForest('woodland', { seed, count: 96, growth })`.
  - **LOD planning before allocation:** `planTreeLODs(tree, settings)` counts triangles and leaves first; 1-6 meshes; thresholds must descend by at least one percentage point (`docs/rendering.md:142-144`).
  - **Impostors:** iterative parallax follows the eye ray through the captured depth for 2-6 steps, stopping on convergence or empty pixels (`docs/impostors.md:63`); a four-frame blend with four correction steps can take 40 texture reads, and an adaptive path drops to one pair for small instances (`:20`). Each instance needs a 64-byte GPU transform beside shared geometry (`rendering.md:194`). Docs say one captured depth per pixel cannot recover branches hidden behind leaves.
  - **WebMCP tools:** 17 tools that let a browser agent search, grow, edit, simulate growth, set wind, bake impostors and build forests (`docs/webmcp.md`). Not a rendering technique, but a good model for an agent-facing scene API.
  - **Measured-versus-preset references** ("Field references") and a seeded grass-tile designer with nine presets and three mesh budgets.
- **For us:** the growth recipe is a ready input schema for a vegetation provider (age, soil, water, light, wind exposure), and the stable-streams idea is the rule for deterministic, incremental growth. The forest planner shows how tag filters become a placement list. Cross-check numbers like heights: the docs say not all models are validated against photos.
- **Verdict:** **Reference** now; **Prototype** the stable-stream growth in our vegetation provider.

## Cheap tricks and practical bits

### 38. One scene, many cheap tricks (iced_coffee_dev thread)
- **Thread:** https://x.com/iced_coffee_dev/status/2104596296682365085
- **Tricks:**
  - [Wind noise implemented identically on CPU and GPU](https://x.com/iced_coffee_dev/status/2104596303195799873), so CPU-side particles and gameplay match the grass.
  - [An SDF volume raymarched with cloud techniques](https://x.com/iced_coffee_dev/status/2104596308980113680) for soft stylized volumes.
  - [Terrain as one plane plus RGBA splat plus POM](https://x.com/iced_coffee_dev/status/2104596301048594900).
  - [Rounded tree normals for softer lighting](https://x.com/iced_coffee_dev/status/2104596296682365085).
- **For us:** CPU/GPU-identical noise is the deterministic-mode rule applied to wind. It lets a terrain-and-water query service read wind without readback.
- **Verdict:** **Adopt**, as a rule for shared noise functions.

### 39. Planet-scale load time is generation time (Griff_, 539 likes)
- **Post:** https://x.com/Griff_/status/2116281522793627756
- **Claim:** in No Man's Sky, "more than half of the 'loading' time is actually spent calculating the game's procedural elements". An optimization effort aims to halve it.
- **Background:** NMS's 2017 world-generation talk describes sphere-space simulation over cube-stored voxels and triplanar texturing ([talk](https://www.youtube.com/watch?v=sCRzxEEcO2Y), [notes](https://blather-rinse-repeat.blogspot.com/2018/11/gdc-2017-part-ii-main-conference-notes.html)).
- **For us:** confirms engine-mistakes #1. Our "disk I/O" is GPU generation, so generation throughput gets its own budget line.
- **Verdict:** **Reference.**

### 40. Video Rater: open-source quality metric for upscaler artifacts (GPUOpen, 42 likes)
- **Post:** https://x.com/GPUOpen/status/2108294450346684704 (links to the [GPUOpen publications page](https://gpuopen.com/learn/publications/)). A related session covers [human QA and metrics for ghosting, flicker and shimmer](https://x.com/GPUOpen/status/2130372845754569073).
- **For us:** a candidate for the foliage shimmer metric (must-integrate #13) instead of inventing our own. We haven't verified the repo.
- **Verdict:** **Watch.**

### 51. AI-authored rendering demos: what is identifiable (Dimillian 7,738 likes; taiyo_ai_gakuse 418; janekm 917)
Per the instruction to catalogue only where a technique can be identified. Two of the three yield something; the third doesn't.
- **Afterlight** ([post](https://x.com/Dimillian/status/2131676819099361417), Dec 12, 4:05 AM ET; [demo](https://afterlight-piscine-des-ormes.openai.chatgpt.site/)): a walkable abandoned pool in the browser, built by "GPT-6.3 Astra". Thomas Ricouard (OpenAI Codex developer) says in replies: it was a "3H persistent job with some steering"; the goal was a clean-room global illumination; it is "a custom engine" that uses three.js for the camera and GPU buffers, **C++ for multi-bounce diffuse GI, GLSL for materials and BRDF, custom HDR and custom volumetric lighting**; all 3D models are code, no Blender; textures came from an image model ("imagen"), then wear and noise were added in code. The page lists a flashlight, a "bounced light" toggle, light shafts, reflections, sound and HDR output. We couldn't run it (JavaScript needed). **Unknown:** how the C++ runs in the browser (probably WebAssembly; not stated), the GI algorithm, probe or voxel resolution, and frame cost. A third-party reply calls it "hybrid baked and dynamic"; that is unverified.
- **Ocean in C++ and Metal** ([post](https://x.com/taiyo_ai_gakuse/status/2131679502229282925), Dec 12, 4:16 AM ET; then [released as OSS](https://x.com/taiyo_ai_gakuse/status/2131749084361056296)): [nanameru-dev/ocean-waves-cpp](https://github.com/nanameru-dev/ocean-waves-cpp), **MIT**, macOS 13+ with Metal. From the README:
  - **Waves:** a sum of **448 components** over three repeating domains of **320 m, 43 m and 5.7 m**, with each component's speed from gravity plus surface tension (the dispersion relation).
  - **Foam:** generated from crest compression and slope, advected along the surface with the wind. Half-life when no new foam is added is about 1.08 s for large waves and 0.36 s for medium ones. Breaking and spray are simplified.
  - **Camera:** at low viewpoints the GPU measures the wave height below the camera just before drawing and looks ahead, adjusting camera altitude.
  - **Headless harness (the useful part):** `--frames N --fps 30 --size WxH --events events.txt --record out.mp4 --png last.png --trace state.csv` renders offscreen. The events file gives frame index plus `tap`, `down`, `up` or `drag` input; the trace is a per-frame CSV of playback time, simulation time and field of view. A 21 s camera path is replayed from tables, with about 3 s of pre-roll to settle the foam.
- **DemoBench** ([post](https://x.com/janekm/status/2131509568417284606), 917 likes): a benchmark where agents write 4 KiB demos for a fictional 160×120 machine (DB32). It is a coding benchmark, not a rendering technique. **Skipped.**
- **For us:**
  - The wave sum is a cheap alternative to the FFT ocean (#26) for a distant-ocean tier on a planet: three periodic tiles at very different scales, no FFT.
  - **The headless harness is a good template:** an input-event script, fixed fps and size, a per-frame state CSV and a simulation clock separate from wall time. That's the contract our headless renderer needs. We'd add a seed and a hash of the output frames.
  - The Afterlight claim is a reminder that agent-written GI is now plausible, but there is nothing to port.
- **Headless/RL caveat:** the ocean's pre-roll and scripted camera make it reproducible on one machine. GPU float differences can still cause foam differences across machines.
- **Verdict:** **Reference.** Take the harness shape and the 3-tile ocean idea. Afterlight: **Watch** for a write-up.

## Characters and hair (added 2026-12-11)

### 41. Mesh-to-strand hair converter: AI-generated hair shells turned into real strands (ptb_games, 271 likes, 296 bookmarks)
- **Post:** https://x.com/ptb_games/status/2131352423977701827 (2026-12-11, 6:36 AM ET). 28 s video, three.js on WebGPU in the browser. Part of his #Characember series; the companion [MetaHuman-in-three.js post](https://x.com/ptb_games/status/2130978015282680043) (378 likes) promises a "full character pipeline" write-up.
- **Shows:** a polygon hair shell (green in the split view) generated by Tripo AI, then the same hairstyle as dense strands with root-to-tip colour gradients, shown on several long and layered styles. "GTA 6-level hair" is his marketing claim.
- **How (from his replies; no write-up yet):**
  - "Basically converting a generated mesh into actual hair strands" ([reply](https://x.com/ptb_games/status/2131377631559930071)).
  - "Two approaches rn, both involve analyzing hair length, plus a bunch of heuristics for hair flow and direction" ([reply](https://x.com/ptb_games/status/2131377273744093469)); "still experimenting with unusual hairstyles" ([reply](https://x.com/ptb_games/status/2131377679748514024)).
  - The goal is "actual strand-based hair, so we can use proper hair physics instead of animating the original mesh" ([reply](https://x.com/ptb_games/status/2131377812741456236)).
  - A reader who copied his earlier "Tripo trick" describes it as: take the Tripo groom, remove the green scalp part, measure the groom length, then grow real hair there ([reply](https://x.com/cory_wasnt_here/status/2131360755014341052)).
  - Unknown: the strand renderer (lines, ribbons or cards), the shading model, the strand count, the frame time, and whether the physics shown is his own.
- **Code:** **not released.** He says he'll open-source it "in the next few days" ([reply](https://x.com/ptb_games/status/2131375673834876950)). The license is unknown until then.
- **Prior art in the replies:**
  - [AnyHair](https://github.com/baitouwuya/any-hair) by another author (baitouwuya; not ptb_games), linked [in a reply](https://x.com/kozakm/status/2131398386234318971). It's a Blender 5.3 addon, CLI and [WebGPU demo](https://baitouwuya.github.io/any-hair/) that turns Tripo, ZBrush or sculpted hair meshes into 4-layer Blender hair curves, with scalp fitting, cavity culling, and Unreal groom and Maya XGen export. GitHub reports the license as "Other" (NOASSERTION). It's unchecked; read it before reusing anything.
  - NVIDIA [GPU Gems 2 ch. 23 (Nalu hair)](https://developer.nvidia.com/gpugems/gpugems2/part-iii-high-quality-rendering/chapter-23-hair-animation-and-rendering-nalu-demo), linked [in a reply](https://x.com/mycrazyshit/status/2131393819337748953). This is the classic real-time hair rendering and animation reference.
- **Critique in the replies:** Ben Houston (Threekit) said it "needs a little bit of antialiasing as it is pretty sparkly/has shimer" ([reply](https://x.com/benhouston3d/status/2131442549105840600)). Thin strands are the worst case for the shimmer metric (must-integrate #13), just like grass blades.
- **For us:** not terrain work. It belongs to the later game track (characters). The useful idea is to **author with a coarse shell, then generate strands** from it. That is the same shape as our foliage pipeline: a coarse proxy, with detail generated deterministically. Strand hair also shares the thin-geometry problems of grass (aliasing, LOD by segment count, shadows decoupled from motion).
- **wgpu:** strand generation would be compute. Rendering would be either line or ribbon geometry from compute, or software rasterization of strands. Neither needs special features.
- **Verdict:** **Watch.** Re-check for the repo and the promised pipeline write-up during the weekly scan, and look at the license before borrowing anything.

### 52. MagicaCloth3 wind: zones, sine-noise blend and per-cloth response (MagicaSoft, 1,353 likes, 492 bookmarks)
- **Post:** https://x.com/MagicaSoft/status/2131547816220922039 (Dec 11, 7:32 PM ET; in Japanese): "MagicaCloth3 development progress: a photoreal-type wind test, from a light breeze to a strong wind, adjustable per cloth." In replies he says a strong wind to storm was harder than a breeze, because of the difficulty of the "turbulent feel" in a storm. V3 will be a paid upgrade from MagicaCloth2, with a "low-cost upgrade path" ([reply](https://x.com/MagicaSoft/status/2131618025082347635)). We read the text only.
- **V3 internals are unpublished.** The documented baseline is [MagicaCloth2's wind model](https://magicasoft.jp/en/mc2_wind_setup/) (CPU simulation on Unity Jobs and Burst, no GPU use, [performance page](https://magicasoft.jp/en/mc2_performance/)):
  - **Wind zones** as scene objects: global direction, sphere direction, box direction, and sphere radial with an attenuation curve. Overlapping zones resolve by smallest volume, except zones flagged additive, which stack (up to three).
  - **Per-cloth response:** influence, frequency, turbulence, **noise blend (sine against noise waveform)**, **synchronisation** (how in-step the cloth's baselines move), **depth weight** (vertices near the anchor feel less wind, which steadies skirts and fringes), and **moving wind** (wind generated from the cloth's own motion, damped by its inertia).
  - A tuning note: wind up to 30 m/s is allowed, but strong wind risks tunnelling through collision.
- **Licence:** commercial Unity asset. No source for V3.
- **For us:** it maps onto the two-scale wind rule (must-integrate #7): a global deterministic gust field, plus **per-object response parameters** (influence, sync, depth weight, noise blend) that let thin cloth and heavy cloth react differently to the same field. Capes, flags, banners, tents, hair and the foliage in #49 could all read one wind service and add their own response. "Moving wind" is the same idea as the relative-airflow term for fast-moving objects.
- **Headless/RL caveat:** wind must be a pure function of (position, time, seed). MagicaCloth is a multithreaded CPU solver, so we should not copy its execution model; a GPU position-based solver in fixed iterations with a fixed dt is deterministic by construction.
- **wgpu:** a wind-field query (compute or CPU) plus a cloth/hair solver in compute. Nothing special.
- **Verdict:** **Reference.** The V3 mechanism is unknown; adopt the response-parameter list when we build cloth.

## Headless and agent tooling (added 2026-12-12)

### 53. Baku: a warm, headless Blender for agents, with snapshots and exact rollback (kmdrfx, 971 likes; quoted by Gsimone)
- **Posts:** [kmdrfx](https://x.com/kmdrfx/status/2131825649447043423) (Dec 12; a 140 s video made with it; "About to fully remove all python from blender with great performance gains" (no benchmarks)). Quoted by [@Gsimone](https://x.com/Gsimone/status/2131826656440713233) (50 likes): "this is absurdly good". @kmdrfx works on opentui and opencode at Anomaly (profile).
- **What it is ([repo](https://github.com/anomalyco/baku), read the README and LICENSE):**
  - A Blender session that stays **warm** and is driven headless. Agents write **[Psychoscript](https://github.com/anomalyco/psychoscript)**, a confined, resumable JavaScript interpreter: compiled to bytecode, run on a VM with no file system, network, process or timers, and reaching the outside only through host functions. So there is "no add-on, no arbitrary Python".
  - **Snapshots and exact rollback** of the scene (claimed; snapshot size and overhead are not stated anywhere we found).
  - Interfaces: a `ba` CLI (`ba guide`, `ba describe <command>`) and an MCP server (`ba mcp --session main`). Runs on Linux x86_64 and Apple Silicon macOS.
- **Licence:** **GPL-3.0-or-later** for Baku, because it links Blender 5.3 in-process through `libbaku.so`. Psychoscript is **MIT**. Don't link or copy Baku into our code; running it as an external tool is fine.
- **For us:** two uses.
  - **A tool:** an agent-driven Blender for asset cooking and for reference renders (path-traced ground truth for our golden images), the same job Blender fills in our pipeline today but with rollback.
  - **A design pattern for our headless runner:** a *warm* session (no per-episode startup), snapshot and restore of scene state (RL `reset()` without rebuilding), a confined scenario language (agents define scenes and episodes without file or network access), and an MCP surface. This is the shape to give the headless renderer and the engine's world state.
- **Headless/RL caveat:** "exact rollback" of GPU-resident state is the hard part for us. The snapshot has to cover every buffer that carries history (accumulation, probes, wake fields, particles). That's another reason to keep our sim state in a few well-defined buffers.
- **Verdict:** **Watch** the tool. **Adopt the pattern** when we design the headless API.

### 66. Jolteon: a headless, deterministic Rust renderer with a 9-invariant "oracle" for checking frames (wrong-nebula, 306 likes, 350 bookmarks)
- **Posts:** https://x.com/WrongNebula/status/2128975501264040287 (Dec 4; "Built a 3D renderer in 1.1 MB of pure Rust ... made by agents, for agents"); related posts (Sculta modeller, BoneDry rigging, Hullyeah mesh repair) are in the same account's feed. The same author's TinyNeDO is already in #15.
- **Code (read the README, the research notes and the oracle; not built):** [wrong-nebula/jolteon](https://github.com/wrong-nebula/jolteon) at `211fdc4` (Dec 11), 7 crates and about 33.7k lines of Rust under `crates/`. **MIT.** Three engines in one binary: `realtime` (3-cascade CSM, half-res GTAO, TAA, FXAA/CAS), `fast` ("EEVEE-lite": tiled visibility buffer, LTC area lights, screen-space reflections) and `pt` (a megakernel path tracer with ZSobol and MIS), with a pure-CPU build, WASM and optional Metal and Vulkan ray-query backends (README "Features").
- **The part worth taking: the `--strict` oracle** (`crates/jolteon-cpu/src/oracle.rs`, 1,611 lines; invariants table in `research/05_architecture_optimization_oracles.md:62-72`). It returns a number-only summary of about 95 tokens instead of a screenshot. The nine checks:
  1. **CAM_CLEAR:** the camera is outside all solids (parity or winding test) and the nearest surface is more than 1.05 × near distance.
  2. **FRAME_OK:** the hero's projected box is in the frustum and fills 0.20 to 0.92 of the frame.
  3. **CLIP=0:** no hero pixel on the 1 px frame border.
  4. **VIS_OK:** for each named hero object, visible pixels / projected pixels ≥ 0.05, and it names the occluder when hidden.
  5. **VAR_OK:** no NaN or Inf, luminance σ > 0.01 and p99 - p01 > 0.05.
  6. **EXP_OK:** median sRGB luminance in [0.08, 0.55], crushed blacks under 40%, blown whites under 5%.
  7. **FURNACE_OK:** a white-furnace test of each non-absorbing BSDF, albedo in [0.98, 1.005].
  8. **NOISE_OK:** a dual-buffer error estimate p95 under a threshold (example 0.02) and % converged.
  9. **HASH:** a 64-bit hash of linear pixels under a fixed seed, to catch non-determinism and stale renders.
  Also: a 4-tool agent API (`eval`, `inspect`, `tx` for copy-on-write checkpoint and rollback, `export`) and a pixel ray probe. Compare #53 Baku (GPL, design-only), which takes the snapshot idea only.
- **Claims we did not reproduce:** 0.9-1.1 MB install against 953 MB for Blender; 348 ms cold 1024² still; path trace 725 ms at 512², 32 spp on Metal against 5,116 ms in Blender 5.3 on an M1; 15.3× and 9.5× faster cold start than Blender and Three.js.
- **For us:** this is the checklist for our headless frame verification. NaN/Inf, exposure bands, variance, converged-noise and a seeded hash cost nothing and catch most broken frames. The white-furnace test for materials is a good unit test for our BRDF code. The camera-clearance and frame-fill checks suit RL cameras on terrain (camera under the heightfield, subject clipped).
- **Verdict:** **Adopt** invariants 4-9 (and a terrain variant of 1-3) in the headless harness; **Reference** the rest.

## Round 2 skips
- **No usable rendering posts in the last 25 originals:** @cmuratori, @digitalfoundry (GTA 6 news), @80Level (promotion), @iquilezles (mostly off-topic).
- **AI-generated content:** snow, sand and terrain search results were dominated by AI-prompt posts ("dynamic snow prompt"), which we skipped. For those topics we used primary sources from web search (techniques.md).
- **Offline or DCC tools:** HydroFX, Fumaris and Combust (Blender GPU smoke and fire) and Sky Plus are realism targets, not real-time techniques.
- **VRChat shader packs** ([example](https://x.com/shinyflvres/status/2128600847600820368)) claim high fps with clouds, grass and water, but give no technique details.

## Round 5 skips (2026-12-12, from @RealismRenderer's For You feed)
- **@starburstw_ and @gensfx: volumetric clouds in Roblox** ([post](https://x.com/starburstw_/status/2131569930520928298), 608 likes). A video with no technique, repo or write-up. @gensfx posts [work in progress](https://x.com/gensfx/status/2131699657713782835) and says he'll build a project around it; his profile says "sound designer". The only public Roblox cloud engine we found, [Ro-Volumetrics](https://devforum.roblox.com/t/ro-volumetrics-volumetric-engine-for-roblox-v001/) (MIT, layered slices drawn into EditableImages), is by a different author, so we can't say it's what @gensfx uses.
- **@VFX_Therapy: waterfall VFX breakdown by JangaFX** ([post](https://x.com/VFX_Therapy/status/2131484083238908108), 1,357 likes). A repost of a 28 s video with a one-line caption. We found no text breakdown. JangaFX tools (LiquiGen) bake fluid sims offline to flipbooks or meshes, so it's a realism target rather than a real-time technique. One relevant data point: #44's author tried LiquiGen flipbooks for shoreline splash and found camera-facing billboards clip through terrain.
- **@CodyBennett: "custom lighting model for improved transmission"** ([post](https://x.com/CodyBennett/status/2131755551810068930), 27 likes). A video-only post. In the thread a reader asks how light passes through such thin fur in real time, and the author doesn't answer. His other posts the same week say that in his game engine "every strand of fur can transmit and refract light as a volume" and mention a surface-GI result "subject to publication". Nothing to catalogue yet; his radiance-cascade work is already in #14. (Note: the handle @CodyJasonBennett in accounts.md now resolves to @CodyBennett.)
- **@janekm DemoBench:** see #51 (a coding benchmark, not a rendering technique).
- **Gsimone's quote post** is covered by #53.

## Round 7 skips (2026-12-12)

Posts reviewed and not catalogued, with the reason. Anything marked **Watch** gets another look when its write-up or code appears.

- **shifatmasud's Three.js ocean** ([post](https://x.com/shifatmasud/status/2131617190369493472), 63 likes): "this isn't blender. its threejs webgl2. pbr, gi, sss, dof, ao". The [live demo](https://neritic-ocean-threejs.vercel.app/) needs a browser (the page is empty without JavaScript), and there is no repo, so no mechanism. **Watch.**
- **Borialis 6** ([Osmg900](https://x.com/Osmg900/status/2131799594245960088), 24 likes): an explorable planet in s&box with aurora; a 59 s video with no write-up. s&box is not our target. Skip.
- **Spartan lens droplets** ([@panoskarabelas](https://x.com/panoskarabelas/status/2131860796561080400), "Update imminent"): quotes his Nov 6 racing-prototype post ([76 likes](https://x.com/panoskarabelas/status/2118567435120885815)): camera lens droplets reacting to gravity, acceleration and aerodynamics, dynamic terrain deformation and water physics. Video only. See #7 for Spartan. **Watch** for the update.
- **Fresnel versus roughness at grazing angles** ([@themikepan](https://x.com/themikepan/status/2131644452645290267), 54 likes, 53 bookmarks): fresnel changes only the intensity of the reflection, so lowering roughness near the edge gives more silhouette definition (tried in Blender). It quotes Max Liani's thread on microfacet behaviour at glancing angles ([post](https://x.com/maxliani/status/2053277761587028027), "Many surfaces become highly reflective even though having high roughness"), whose implementation is an image we couldn't read. Idea only; test in our material model later.
- **Mochie's volumetric skybox shader** ([post](https://x.com/MochieShaders/status/2131146470896345568), 584 likes): announced for a "2.1 update this month"; no detail. Closed. The caustics post is in the Round 7 techniques table.
- **Gaussian Splat Lite 2.0 shader modifiers** ([bubble portals](https://x.com/lyzzz97/status/2129759578246238487), [water simulation](https://x.com/lyzzz97/status/2131384983483023707)): the public repo is at 1.11.1 (Apache-2.0) and doesn't contain the modifier API yet. Existing streaming (RAD, SOG, LCC2) work is in #24. **Watch.**
- **Sketch to 3D terrain** ([@xikhar](https://x.com/xikhar/status/2130848466171744501), 1,209 likes): depth and normals from a generated image become a height field, and materials are painted by slope, height and erosion; closed browser tool, no link we could open. Idea only.
- **Photogrammetry to a browser splat** ([@calebfahlgren](https://x.com/calebfahlgren/status/2131393980290027523), 658 likes): 123 drone photos, training with Brush for 50 minutes on a MacBook, a 73 MB SOG file (all claims). A pipeline note for #24; the Hugging Face space was not opened.
- **X-Ray 4 ocean** ([@CgMort](https://x.com/CgMort/status/2130776892936491185)): a Maya-viewport renderer sold on Gumroad; no mechanism stated.
- **AI-agent demos with no mechanism:** [storm boat](https://x.com/prasenx/status/2131815679796052441) (prasenx, "three.js, no 3d models", a skill file in [StarKnightt/world-taste](https://github.com/StarKnightt/world-taste)), [global flight sim](https://x.com/gofelixpy/status/2131688509824217581) (gofelixpy, 791 likes, "cinema-grade realism"), [solarpunk city](https://x.com/0xDeliriumm/status/2131426489035894954) (0xDeliriumm), [war-torn city game](https://x.com/TokenGremlin/status/2131546330287784256) (7.8k likes), [sketch-to-3D scene harnesses](https://x.com/egeozin/status/2130446706093543452). All are Astra 6.3 or Fable 5.2 showcases; see #51 for what is identifiable in such demos.
- **Not rendering:** [Yohei Nishitsuji's tweet-length GLSL](https://x.com/YoheiNishitsuji/status/2131578596313673905) (a 4-octave domain-warped glow, fun but nothing for us), [ozeleq's UE5 HSV gradient tip](https://x.com/ozeleq/status/2131441451301237129) (878 likes: blend colours in HSV so mid-tones don't go grey), [tenpercent_app's snowy scene](https://x.com/tenpercent_app/status/2131847279091060901), [AnthonyFekih's s&box boats](https://x.com/AnthonyFekih/status/2131740672537264137) (312 likes, no write-up), [Deadlock patch notes](https://x.com/Bopbe_/status/2131251703102009648), GPUOpen's [GenSS](https://gpuopen.com/learn/genss-generative-supersampling-research/) and [DAGS](https://gpuopen.com/learn/dags-generative-rendering-research/) (generative upscaling and diffusion rendering, not for a deterministic renderer; read later if we study neural upscaling).
- **Already catalogued:** the Cloud Lab post (#54), Nubis³ split (#45), the GPU BC7 encoder and its bc7f port (#48; the new [gputex](https://github.com/verekia/gputex) repo is a possible home for it, not read), the Taiyo wave sim (#51).
- **Commercial, no mechanism:** [RenderMan 28](https://80.lv/articles/pixar-releases-renderman-28-brings-toy-story-5-rendering-to-more-vfx-pipelines) (80.lv: millions of lights, native splat rendering, resumable renders), Roblox terrain (#59 has the little that is public), the Unity 6.7 URP SSGI release ([gamefromscratch](https://gamefromscratch.com/unity-6-7-released/)).
- **Hair:** @jgrebski's [CUDA cylindrical 3D Gaussian hair rasterizer with an 81.07 KB FP16 "DynHair" motion net](https://x.com/jgrebski/status/2131004106416247159) (19 likes; no code) and @ptb_games's hair converter update ("planning to open source it tomorrow", [post](https://x.com/ptb_games/status/2131849366843609106)) are leads for #41. **Watch** for the repo on Dec 13.
