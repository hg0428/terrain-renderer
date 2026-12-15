# Realistic snow for terrain-renderer: research report

Prepared 2026-12-13 (America/New_York) for hg0428/terrain-renderer (Rust + wgpu, real-time and deterministic headless).
Every link below was opened during this research unless marked "(search only)". Numbers are quoted from the opened sources or measured from the 39 reference photos in /workspace/snow-refs/.

## Recommended architecture (prioritised)

### Must-have
1. **Snow depth is a pure function of (terrain, seed, climate params).** A closed-form coverage term as the base: altitude band shifted by sun aspect, hollows filled and noses thinned (concavity), and a slope-hold limit tilted toward the wind so lee faces keep snow and windward faces shed it. danemadsen/realistic_forest (Rust/Bevy/wgpu) does exactly this in WGSL with "No noise: every input is terrain".
2. **A baked, fixed-iteration talus relaxation pass** on the snow layer: repose angle about 38° (Aressera, Astrolith), precipitation scaled down above the repose slope so it converges fast. Run it per tile with a halo border, in fixed-point integers, with a fixed iteration count, so tiles are bit-identical and seam-free on any GPU. Conserve mass.
3. **Wind exposure field**: upwind shelter / lee deposition (scoops, drift tails behind rocks) from a cheap per-tile pass: streak an obstacle mask down-wind (the Houdini gradient-streaking trick, World of Zero flow rules, the Maszyna drift shader idea). Prevailing wind is a per-region seeded parameter.
4. **Snow is real displaced geometry** on the clipmap / CDLOD terrain: displace in the vertex shader, rebuild normals from the final height, and apply the same displacement in every shadow and depth pass (Hugo Leblanc, snowflow_demo). wgpu has no tessellation stage, so the density comes from the clipmap rings or compute-generated meshes.
5. **Wind-aligned multi-scale detail**: anisotropic noise stretched along the local wind for sastrugi, ripples and drifts (gokayfem corniced ridge, snowflow_demo), with amplitude driven by wind exposure. Fade distant detail into normal-variance / roughness (LEAN-style) instead of dropping it.
6. **Physically based snow BRDF from grain size**: use Kokhanovsky's asymptotic radiative-transfer reflectance (closed form, one grain-size parameter, plus an impurity term) per RGB band, so albedo, the slight blue cast and the darkening of old/wet snow (bigger grains) come from one parameter. White-furnace clean.
7. **Sky-dominated lighting done right**: blue shadows in the photos come mostly from skylight filling sun shadows, plus multiple scattering. Get sky irradiance and snow-to-snow bounce right before adding any art tint. Add a cheap depth/thickness-dependent blue subsurface term for drift edges, cornices and holes.
8. **Deterministic, footprint-aware glints**: seeded by world/texture-space cell id + global seed, never by frame index; filtered against the pixel footprint (Wang & Bowles 2016 for games, Zirr & Kaplanyan 2016, Deliot & Belcour 2023, Chermain 2021 GGAA).
9. **Exposure that behaves like a camera**: never meter snow to middle grey. Fixed exposure in headless mode; a tone curve with a highlight shoulder. In 38 of 39 reference photos under 5% of ground pixels clip.
10. **Headless test suite** (see E): white furnace, analytic-albedo check, path-traced reference comparison, clip fraction, blue-shadow ratio, sparkle stability, tile seam + hash determinism, mass conservation.

### Should
- Layered snow state per cell (stable / compacted / unstable / powder, à la Cordonnier et al. 2018) driven by temperature, sun and wind, with a daily time step. Gives melt, crusts and avalanche-scoured slopes.
- Cornices and overhangs as a separate SDF or mesh layer on lee crests (heightfields can't overhang; photos 11, 27–30).
- Toroidal player-centred deformation buffer for games (snowflow_demo: two 2048² RGBA16F targets, depth / displaced mass / compression / ice; Death Stranding: 1024² top-view depth into a compute update). Headless runs disable or script it.
- Virtual texturing for the high-frequency snow normals far out (JussiKemppainen dev day 734).
- An offline volumetric path-traced snow material in the headless reference renderer (homogeneous, high single-scattering albedo, as in Disney's Hyperion).

### Later
- MPM snow (Stomakhin 2013; WebGPU MLS-MPM demo) for interactive deep snow and avalanches.
- Granular multi-scale path tracing (Meng et al. 2015) for close-up ground-truth.
- Cellular-automaton sastrugi and dune growth (Rescal-snow, GPL-3.0, ideas only) to generate training patterns or bake tiles.
- Spectral rendering of snow (NIR drop) for robotics sensors.

## A. Snow shape and geometry

- **Fearing 2000, "Computer Modelling of Fallen Snow"** (https://graphics.stanford.edu/courses/cs448-01-spring/papers/fearing.pdf). Mechanism: shoot particles upward from surfaces toward the sky to find how much snow each surface receives (flake flutter, flake dusting, wind), then a stability model moves snow off unstable areas in "a series of small, simultaneous avalanches", with angle of repose based on relative snow heights. Cost: offline (minutes to hours). wgpu fit: the "launch upward" idea becomes a sky-visibility / occlusion term per texel; the stability step becomes the talus pass.
- **Feldman & O'Brien 2002, "Modeling the Accumulation of Wind-Driven Snow"** (http://graphics.berkeley.edu/papers/Feldman-MAW-2002-07/Feldman-MAW-2002-07.pdf). Steady 3D incompressible wind field on a Eulerian grid (semi-Lagrangian), snow injected at the borders, convected, deposited and lifted; flow recomputed as snow builds up. Produces windward and leeward drifts, furrows and low accumulation in wind shadows. Cost: offline grid solve. Fit: bake per region offline, or replace with a 2D shelter/exposure approximation.
- **Ohlsson & Seipel 2004, "Real-time Rendering of Accumulated Snow"** (https://ep.liu.se/ecp/013/007/ecp01307.pdf). Per-pixel coverage = exposure (a shadow-map-like depth buffer seen from the sky) × inclination. Cost: one extra depth pass. Fit: trivial in wgpu.
- **Foldes & Beneš 2007, "Occlusion-Based Snow Accumulation Simulation"** (https://www.cs.purdue.edu/cgvlab/www/resources/papers/Foldes-2007-Occlusion-Based_Snow_Accumulation_Simulation.pdf). Ambient occlusion predicts accumulation in holes and ditches; skylight illumination drives melt/sublimation. Seconds to minutes per scene. Fit: bake.
- **Cordonnier et al. 2018, "Interactive Generation of Time-evolving, Snow-Covered Landscapes with Avalanches"** (https://www.cs.purdue.edu/cgvlab/www/resources/papers/Cordonnier-Computer_Graphics_Forum-2018-Interactive_Generation_of_Time-evolving,_Snow-Covered_Landscapes.pdf). Height field with layers for stable, compacted, unstable and powdery snow behaving as a semi-viscous fluid; sunlight, temperature, prevailing wind and skiing; 1–10 km terrains on a 1024×1024 grid (1–10 m cells, one day per step), GPU-interactive across 10×10 km. The closest published model to what a planetary renderer needs.
- **Aressera, "Realistic Snow Accumulation in Erosion Simulator"** (https://gamedev.net/blogs/entry/2277860-realistic-snow-accumulation-in-erosion-simulator). Planetary erosion sim: thermal-weathering (Musgrave 1989) talus applied to a snow layer, snow repose 38°, precipitation multiplied by a factor that is 0.5 above the repose slope and rises to 1 below it (Sobel gradient). Cheap, converges in few iterations.
- **Slope stability numbers**: Avalanche.org (https://avalanche.org/avalanche-encyclopedia/terrain/slope-characteristics/slope-angle/): most slab avalanches start on 30–50° slopes; slopes steeper than 50° shed snow in frequent small loose slides; a Swiss dataset of over 1,000 avalanches had 96% releasing at 30–50°, most at 34–45°. Use 50–55° as "rock stays bare" and 30–45° as "thick but unstable".
- **realistic_forest snow_functions.wgslinc** (https://github.com/danemadsen/realistic_forest, no licence: ideas only). Closed-form, noise-free coverage: snowline band ±13 m, aspect shift 12 m per unit of spring-sun exposure, concavity over a 12 m ring scales depth ×0.5–1.5, slip-off at tan 1.45 (55.4°) tilted 8.5° toward the lee, smooth-min blend so normals don't crease. Deterministic by construction.
- **Wind-shaped forms**: anisotropic FBM stretched along the wind (gokayfem/glsl-studies 28_corniced_ridge.glsl, MIT: "sastrugi wind ripples, fractured lee wind-slab runnels... backlit glacial-blue SSS"); snowflow_demo's heightfield is "layered gradient noise with analytic derivatives, anisotropic about a single prevailing wind: broad transverse dune ridges, a long low swell, medium drifts sheared along the wind for lee-face asymmetry". Rescal-snow (https://github.com/LLNL/Rescal-snow, GPL-3.0) simulates sastrugi, dunes and snow waves with a cellular automaton plus a lattice-gas wind.
- **Obstacle drifts**: Konstantin Magnus, "Accumulate Snow behind Rocks" (https://procegen.konstantinmagnus.de/accumulate-snow-behind-rocks): streak the rock mask along the negative height gradient over N iterations with fading strength. World of Zero, Unity dynamic snow part 5 (https://worldofzero.com/videos/snow-in-the-wind-dynamic-snow-in-unity-part-5/): two local flow rules move snow down-wind from cells with more snow. Gaea Dusting node (https://docs.gaea.app/reference/nodes/simulate/dusting.html): snowline, falloff, directional wind accumulation, peaks, slope coverage, flow.
- **Real-time geometry**: no tessellation stage in WebGPU/wgpu, so use the clipmap (snowflow: 8 rings, 8.5 cm inner spacing, ~870 m radius, 333k triangles, one draw call, all displacement in the vertex shader) or compute-built meshes. God of War Ragnarök moved from screen-space parallax to hardware-tessellation displacement (https://80.lv/articles/santa-monica-s-senior-programmer-on-how-god-of-war-ragnar-k-s-snow-system-was-made). Unreal's Virtual Heightfield Mesh fed by a runtime virtual texture is the engine equivalent (https://dev.epicgames.com/community/learning/tutorials/ZZzk/unreal-engine-implementing-a-landscape-with-a-virtual-heightfield-mesh).
- **Determinism**: closed-form fields are deterministic for free; iterative passes need fixed iteration counts, fixed-point storage, halo tiles and an order-independent update (Jacobi-style ping-pong, not Gauss–Seidel), so results don't depend on tile order or GPU scheduling.

## B. Snow appearance and shading

- **Why white, why blue**: NSIDC (https://nsidc.org/learn/parts-cryosphere/snow/science-snow): clean snow reflects most visible light without colour preference; deep snow absorbs red more than blue, so light that survives many scattering events comes back blue. EPOD (https://epod.usra.edu/blog/2003/12/blue-light-from-deep-snow.html): holes in snow deeper than about 25 cm glow blue; very deep holes go dark.
- **Grain size controls albedo**: Wiscombe & Warren 1980 (https://journals.ametsoc.org/view/journals/atsc/37/12/1520-0469_1980_037_2712_amftsa_2_0_co_2.xml): for deep snow one parameter, effective grain size; ageing is mimicked by grains growing from 50–100 µm (new) to 1 mm (melting old snow); visible albedo is lowered by trace absorbing impurities (soot indicated, per the compiled paper at https://www.patarnott.com/pdf/SnowAlbedoPapers.PDF). Model uses delta-Eddington plus Mie because snow scatters extremely anisotropically (strongly forward).
- **Closed-form BRDF**: Kokhanovsky et al. 2018 (https://tc.copernicus.org/articles/12/2371/2018/): spherical albedo r_s = exp(−y), y = 4·sqrt((1−ω0)/(3(1−g))); reflectance R = R0·exp(−u(μ0)u(μ)·s/R0) with escape function u(μ) = 3/7·(1+2μ); with an effective absorption length l = ξ·d (ξ ≈ 11.38) the spherical albedo becomes r_s ≈ exp(−sqrt(α·l)) with α the ice absorption coefficient, plus an impurity term. Real-time fit: excellent (a few exp/sqrt per light); R0 is a tabulated or fitted non-absorbing reflectance.
- **Wet snow**: darker mainly because meltwater raises the effective grain size (search synthesis of Painter/Dozier-era literature; the primary pages didn't load). Model it as grain-size growth plus lower roughness.
- **Volumetric / SSS (offline)**: Disney Hyperion (https://www.janwalter.org/Publications/HyperionTog2018.pdf): Frozen Fever snow was volumetrically path traced as a homogeneous, monochromatic volume with index-matched diffusely transmitting interfaces, artist-controlled by single-scattering parameters. Very high albedo needs many bounces: shell transport helps, but production often used slightly reduced albedo with longer scattering distance. Moon, Walter & Marschner 2007 (https://www.cs.cornell.edu/~srm/publications/EGSR07-vol.html): precomputed shell-transport solutions let paths stride through discrete random media. Meng et al. 2015 (https://studios.disneyresearch.com/wp-content/uploads/2019/03/Multi-Scale-Modeling-and-Rendering-of-Granular-Materials.pdf): explicit grains near the surface, volumetric deeper; 12× faster high-order scattering than brute force on a ~2-billion-grain sandcastle.
- **Real-time SSS**: snowflow_demo uses wrapped diffuse plus "a back-scatter subsurface term with depth-dependent blue tint", SH ambient "with a solved snow bounce", GGX specular and grazing-gated glints. Thickness-based translucency (Barré-Brisebois GDC 2011, search only) is the cheap option for cornices.
- **Glints**: Zirr & Kaplanyan 2016 (https://research.nvidia.com/sites/default/files/pubs/2016-02_Real-time-Rendering-of/ZirrKaplanyan_MultiscaleI3D2016.pdf): biscale NDF, stable antialiased sub-pixel glints; grainy snow on terrain at 7.8 ms/frame on a GTX 980. Wang & Bowles 2016 (https://inria.hal.science/hal-01327604): snow sparkle shipped in a game; jittered 3D grid of seed points intersected with the surface; handles aliasing so sparkle can be about 1 pixel without flicker. Deliot & Belcour 2023 (https://arxiv.org/abs/2306.05051): correct binomial counts for arbitrary footprints on anisotropic grids, 1.5–5× faster than prior work, teaser includes snow. Chermain et al. 2021 (https://xavierchermain.github.io/publications/glint-anti-aliasing): geometric glint anti-aliasing, +0.6–4.2% time, 1/3 more memory, compatible with LEAN normal-map filtering.
- **Exposure**: B&H (https://www.bhphotovideo.com/explora/photography/tips-and-solutions/how-to-expose-for-snow-properly/BI/19115/KBID/10779): meters render snow as middle grey; 1–4 stops extra exposure; Adams's zones: IX glaring snow, VIII textured snow, VII shadows in snow with side light, VI shadows on snow. Plough devlog (https://www.ploughgame.com/devlog/nicer-snow/): "Before you add detail... check whether it's clipping"; shadows as a share of the sun's colour (blue in the morning, mauve in the evening).
- **Overcast vs sun**: Digital Foundry, "The Evolution of Snow Rendering" (https://www.youtube.com/watch?v=j3fLyhOm7X8): under an omnidirectional white sky, path-traced snow looks powdery and diffuse; lighting accuracy dominates snow appearance.

## C. Shipped games and engines

- **Batman: Arkham Origins** (Barré-Brisebois, GDC 2014, https://colinbarrebrisebois.com/wp-content/uploads/2022/06/gdc2014-deformable_snow_rendering.pdf): runtime heightmaps; render actors in white from an ankle-high orthographic frustum under the surface; blur and accumulate ping-pong, subtracting a little to replenish; relief mapping on consoles, DX11 tessellation on PC.
- **Rise of the Tomb Raider** (SIGGRAPH 2015, https://history.siggraph.org/learning/rendering-techniques-in-rise-of-the-tomb-raider-by-michels-sikachev-delmont-doyon-maheux-et-al/; GPU Pro 7 "Deferred Snow Deformation", search only).
- **Red Dead Redemption 2** (Digital Foundry, https://www.digitalfoundry.net/articles/digitalfoundry-2018-red-dead-redemption-2-tech-analysis): deformation "similar to that seen in Rise of the Tomb Raider", applied to snow and mud.
- **Death Stranding** (frame analysis, https://mamoniem.com/behind-the-pretty-frames-death-stranding/): top-view depth pass 1024² R16 around Sam, a Snow Interaction Update compute (prev deformation 1024² R8, normal 512² BC5), outputs a deformation buffer and an RGB10A2 texture that deform the tessellated terrain during the G-buffer.
- **God of War Ragnarök** (80.lv interview, link above): screen-space parallax replaced by geometry displacement with hardware tessellation; displacement plus normal map plus a detail normal from a runtime top-down mask written by VFX as characters move; "select the mesh, check a checkbox".
- **Assassin's Creed Valhalla: Dawn of Ragnarök** (https://victorivanov.artstation.com/projects/qQvvmn): precipitation material system projecting tiling materials onto the top surfaces of world geometry.
- **Microsoft Flight Simulator 2024** (https://docs.flightsimulator.com/msfs2024/retail/devmode/menus/debug_info/biome-debug/): ground and plant snow from camera location, date and time, and biome.
- **Disney Frozen / Matterhorn** (https://alexey.stomakhin.com/research/snow.html): MPM elasto-plastic snow sim; rendering via Hyperion as above.
- Horizon Forbidden West: no snow-specific talk found (its GDC 2022 talk was on volumetric superstorms; search only).

## D. Open-source code (licences checked on GitHub)

| Repo | Licence | What to take |
|---|---|---|
| Noniv/snowflow_demo (636★) | MIT | WebGPU + WGSL: clipmap terrain, wind-anisotropic heightfield, multi-scale normals, blue SSS, glints, toroidal deformation buffer |
| danemadsen/realistic_forest | none (ideas only) | Rust/Bevy/wgpu closed-form deterministic snow coverage in WGSL |
| gokayfem/glsl-studies (1670★) | MIT | corniced ridge, sastrugi and pressure-ice GLSL studies |
| Cryszzz/CIS-5650-WebGPU-SNOW | BSD-3-Clause | WebGPU snow accumulation and melt on terrain from temperature, precipitation and solar radiation |
| luoluobuli/WebGPU-MPM-based-Snow-Simulation | none | WebGPU MLS-MPM snow with marching cubes and volumetric raymarching |
| Azmisov/snow (239★) | GPL-2.0 | MPM snow (Stomakhin) in OpenGL and Houdini |
| LLNL/Rescal-snow | GPL-3.0 | CA sastrugi and dunes |
| ASTex-ICube/aa_real_time_glint | MIT | Chermain glint anti-aliasing |
| joshbrew/BabylonJS-Glint-Shader | MIT | WebGPU port of a Shadertoy glint shader |
| WeakKnight/GlintsPlayground | none | Deliot–Belcour glints in Slang |
| tomix1024/IBLGlints-Demo | none | image-based lighting of glints, Unity HDRP |
| thnewlands/unity-deformablesnow (208★) | MIT | deformable snow workshop |
| JustCreature/dem-renderer | MIT | Rust + wgpu DEM raymarcher |

## E. Validation against the reference photos

Measured on the lower 55% of each photo (ground), 800 px thumbnails, sRGB values:
- Clipped ground pixels (any channel ≥ 250): under 5% in 38 of 39 photos; the one exception, #26, is a 1975 film scan (31%).
- 90th-percentile ground luma: median about 183 of 255 across the 38; range 65 (#37, blue hour) to 238 (#01).
- Blue/red ratio in mid-dark snow (20th–50th luma percentile): ≥ 1.5 in 15 sunny or low-light photos (#09, 10, 13, 17, 19, 20, 22, 24, 25, 33, 34, 35, 37, 38, 39); ≤ 1.12 in 13 flat-light or bright frames (#01, 04, 05, 06, 08, 15, 18, 27, 28, 29, 30, 31, 32).

### Visual traits checklist
1. Blue shade under clear sky, neutral lit snow: 09, 10, 12, 13, 24, 25, 35.
2. Warm lit crests beside blue shade at low sun: 13, 17, 25, 39; pink alpenglow 22.
3. Soft rounded caps over boulders; rock shows only on tops and steep sides: 10, 28, 32.
4. Wind scoops and drift walls beside obstacles: 04, 12.
5. Sastrugi and ripples aligned with the wind, following terrain curvature: 01, 14, 15, 16, 19, 20, 21.
6. Cornices overhanging lee edges (needs geometry beyond a heightfield): 11, 27, 28, 29, 30.
7. Sparse point sparkle in sun, denser toward the light: 06, 07, 09.
8. Refrozen crust plates with sharp, undercut edges: 02, 08.
9. Overcast flat light, with form read only from faint shading: 05, 18, 30, 38.
10. Blue hour, with the whole scene blue and snow still the brightest surface: 37.
11. Detail fades with distance, haze over far snow: 03, 36, 38, and the horizon in 10.
12. Hollows and gullies filled, small terrain smoothed out: 26, 31, 34, 36.
13. Steep rock stays bare: 31, 32, 35.
14. Lit snow is bright but not clipped: all 38 digital frames have under 5% clipped ground pixels.
15. Smooth broad gradients on fresh drifts: 09.

### Headless tests
- **White furnace**: non-absorbing snow BRDF in a uniform white environment returns 1 (https://lousodrome.net/blog/light/2023/10/21/the-white-furnace-test/).
- **Analytic albedo**: the renderer's hemispherical albedo vs Kokhanovsky r_s for grain sizes 50 µm–1 mm, per RGB band.
- **Fast vs reference**: real-time snow vs a volumetric path-traced reference of the same tile at 3 sun angles plus overcast (FLIP/SSIM thresholds).
- **Clip fraction**: under 5% of lit snow pixels clip at the default exposure.
- **Blue-shadow ratio**: clear-sky render's shade B/R ≥ 1.5, overcast render's ≤ 1.12 (same script as above).
- **Sparkle stability**: static camera gives identical frames; under sub-pixel camera motion, glint count per area changes by less than a set tolerance and no glint appears and disappears within a frame.
- **Determinism and seams**: hash every snow-depth tile across runs, GPU vendors and tile orders; adjacent tiles agree exactly on shared borders; total snow mass is conserved by the redistribution pass.
- **Physical sanity**: no snow thicker than a threshold on slopes > 55°; lee-side depth > windward depth for a test ridge; deep holes trend blue then dark.

## Community finds
- Noniv/snowflow_demo: see table. Convincing because every system is consistent (geometry in shadow passes, berms from displaced mass, wind infill refills trails; ~71% of trail depth survives a minute).
- danemadsen/realistic_forest: deterministic Rust/wgpu coverage function.
- Aressera / Astrolith (gamedev.net): planetary-scale snow via talus.
- Plough devlog (Sascha Heyer): un-clipping lit snow and coloured shadows did more than geometry.
- Hugo Leblanc (https://hugoleblanc.fr/devlog/unity-snow-trails/): R16 ping-pong trail texture, 384×384 grid, displacement in shadow passes, rebuilt normals and raised rims.
- Stijn Hernalsteen (https://stijnhernalsteen.wordpress.com/2024/01/01/snow-tech/): UE5.4 Nanite tessellation snow, R16f 1k render targets, rim remap f(x) = −3.4766x³ + 6.508x² − 2.231x + 0.215 (from Hanák's thesis), and a post-process sparkle pass.
- Adrián Ferrando (https://adrianfm.dev/projects/snow-shaders/): coverage = saturate((dot(N, −snowDir) − (1 − amount)) / blend).
- Adam Dudley via 80.lv (https://80.lv/articles/how-to-make-a-snow-material-in-substance-designer): a height-first snow material with wind ridges.
- Konstantin Magnus (Houdini), World of Zero (Unity), Gaea Dusting: see A.
- HN "Snow Simulation Toy" (https://news.ycombinator.com/item?id=46691548): a commenter notes windward features stay bare, the lee accumulates, and tall abrupt features leave snow-free zones behind them.
- X: @LosSantosMP Volumetric Snow for GTA V, deformable from dusting to deep snow (https://x.com/LosSantosMP/status/2130314770515743004); @JussiKemppainen, virtual texturing finally cracked high-detail procedural snow terrain in Unity URP (https://x.com/JussiKemppainen/status/2132275946241642986); @ashthornton, snow with SPOM (silhouette parallax occlusion mapping) and no extra geometry in three.js/WebGPU (https://x.com/ashthornton/status/2123072108385435740); @jettelly, Sakura_Rabbiter's spreading-snow coverage shader, Unity URP mobile (https://x.com/jettelly/status/2125967820517445832); @cgboost, Blender snow shader (https://x.com/cgboost/status/2127695384935842068).
- Digital Foundry "The Evolution of Snow Rendering" (YouTube, link above).
- Not reachable: Reddit threads (r/GraphicsProgramming, r/proceduralgeneration, r/Unity3D) came up in search, but every fetch failed, so they aren't cited. GitHub repository search returned 503 throughout, so repos were found through web search and checked one by one.
