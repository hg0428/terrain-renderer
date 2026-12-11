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

---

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

---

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

## Lighting and GI

### 34. Lumen Lite: an irradiance field with probe occlusion and automatic probes (EpicShaders, 477 likes)
- **Post:** https://x.com/EpicShaders/status/2070573554135953556 and its [follow-up](https://x.com/EpicShaders/status/2070574037453898123). Docs: [UE 5.8 release notes](https://dev.epicgames.com/documentation/unreal-engine/unreal-engine-5-8-release-notes#lumenlite(beta)).
- **What:**
  - Medium GI quality in UE 5.8 is an irradiance field with probe occlusion.
  - Probes are placed automatically in a camera-centred world-space clipmap (per search summaries of the docs).
  - It's "lower quality than Lumen High, but… 2x faster", and the default on Switch 2 within a 60 fps budget (claimed).
- **For us:** Epic's own low tier is a DDGI-style probe field. It's a strong **baseline** to compare against Radiance Cascades for our M3 target. It's cheap, stable and resolution-independent. Maxime Heckel's [WebGPU probe-GI post](https://blog.maximeheckel.com/posts/lighting-that-feels-just-right/) is a small, readable implementation of the same idea.
- **Verdict:** **Prototype** next to Split RC (must-integrate #8).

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

## Geometry and impostors

### 37. Impostor shape debates: strips, stars and plain quads (LincolnMargison 2475 likes; ThreatInteract 216; SamGCoder 202)
- **Posts:**
  - [Star polygon vs strips](https://x.com/LincolnMargison/status/2127937794999799898), which builds on [kvyverse octahedral tree impostors](https://kvyverse.com/octahedral-tree-impostors)
  - [quad overdraw counterpoint](https://x.com/ThreatInteract/status/2128277261736616060), citing [Humus on particle trimming](https://www.humus.name/index.php?page=Comments&ID=228)
  - [SmartImposter](https://github.com/SamG-Coder/SmartImposter) ([Skyrim demo](https://x.com/SamGCoder/status/2130175844773757185))
- **For us:** Lincoln's claimed rule of thumb is strips for ground-level views and stars for aerial views. Whether tight-fit geometry beats a plain quad depends on vertex cost vs overdraw. Measure it in our lab rather than adopting either.
- **Verdict:** **Prototype**, as an extension of entry 10.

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

## Round 2 skips
- **No usable rendering posts in the last 25 originals:** @cmuratori, @digitalfoundry (GTA 6 news), @80Level (promotion), @iquilezles (mostly off-topic).
- **AI-generated content:** snow, sand and terrain search results were dominated by AI-prompt posts ("dynamic snow prompt"), which we skipped. For those topics we used primary sources from web search (techniques.md).
- **Offline or DCC tools:** HydroFX, Fumaris and Combust (Blender GPU smoke and fire) and Sky Plus are realism targets, not real-time techniques.
- **VRChat shader packs** ([example](https://x.com/shinyflvres/status/2128600847600820368)) claim high fps with clouds, grass and water, but give no technique details.
