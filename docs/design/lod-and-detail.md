# Brainstorm: LOD, progressive detail, materials, lighting, optimization

Status: **brainstorm, for discussion.** Nothing here is decided or built. Claims are marked "verified" when checked against a source this session, and "believed" otherwise.

- Builds on [core-model.md](core-model.md) and [materials.md](materials.md).
- Quality targets: [reference-images/](../../reference-images/) (§10).

## 1. The problem

An adventure game has to:
- show the trees on a mountain 20 km away, moving in the wind, **before** the player gets close;
- show a planet from orbit with forests, snow and deserts in the right colours, instead of the bare ground colour.

**The failure to avoid:** detail that only exists once you're near it.
- Far content is either missing, so the land looks bald, or wrong: the wrong colour, popping in or shimmering.
- Most engines handle trees by drawing instances out to a cutoff and fading them out beyond it. Past the cutoff the land is bald.

## 2. The organizing idea: aggregate first, one hierarchy

### 2.1 Every content layer can answer "what do I look like from far away?"

A **content layer** is anything that covers the land: terrain rock and soil, grass, flowers, shrubs, trees, boulders, snow, water, roads, buildings.

**The rule:** every layer can cheaply produce an **aggregate** for any tile at any level, before a single instance of it exists. That aggregate is the averaged appearance of everything the layer would place there:

| Aggregate channel | Why |
|---|---|
| Coverage fraction | How much of the ground it hides |
| Mean albedo and roughness (and later spectral) | Its colour from far away |
| Normal distribution (mean + variance, LEAN-style) | Lighting stays correct and doesn't shimmer as detail averages out |
| Height / volume contribution | A forest raises the silhouette and casts shadows; the ridgeline isn't bald |
| Self-shadowing / view dependence | Forest looks darker looking toward the sun than away (the "hot spot") |
| Wind response | So far canopy can move with the same wind (§4) |
| Seasonal / state parameters | Autumn colour, snow load, wetness |

**Prior art:** this is the idea behind Bruneton & Neyret, *Real-time Realistic Rendering and Lighting of Forests* (Computer Graphics Forum 31(2), 2012) (verified). It uses individual trees near the camera and a view- and light-dependent shader mapped on the terrain for "the cumulated subpixel effects" far away, with a seamless transition between them.

We would generalize that from forests to every content layer.

### 2.2 One invariant makes it seamless

**Every level evaluates the same functions; only the resolution changes.**
- The aggregate at a coarse level is, by definition, the average of what the fine levels will produce.
- When you get close and the real trees appear, their average colour already matches what you saw from far away.
- That is how transitions avoid colour shifts and popping.
- This extends the rule terrain already has (shared edges from one position function) to everything on the terrain.

There are two ways to keep the invariant:
1. **Analytic:** the layer computes its aggregate from the same parameters it uses to place instances. For example, a tree species' mean crown colour × density × coverage.
2. **Measured:** at bake time, render or average a layer's real instances and store the result per species or asset. This is what the material "mean appearance" in [materials.md §6](materials.md#6-terrain-materials) already does for textures.

A test checks every layer: render a tile at the distance where both representations apply, then compare.

### 2.3 "Without delay" becomes an invariant too

- **The coarse levels of every layer for the whole planet are always resident.** This set has a memory budget in MB per tier, and is loaded or generated at startup.
- Nothing is ever "not started": a far mountain always shows its forest aggregate, and closer views only refine it.
- Refinement is prioritized and predicted from camera motion (§5). If it's late, you see a slightly softer version, never a bald one.

## 3. Representation chain per layer

Each layer goes through the same steps as the camera approaches. All of them are selected by **one error metric** (projected error in pixels) against **one shared budget** (§6).

| Distance | Trees | Grass and flowers | Rocks | Buildings |
|---|---|---|---|---|
| Orbit to far | Aggregate in terrain shading (colour, normal distribution, height) | Aggregate in terrain shading | Aggregate in terrain shading | Aggregate (roofs, lights at night) |
| Far to mid | Impostors (octahedral, believed standard) over a canopy height layer | Aggregate + shaded "fuzz" | Cluster geometry, coarse | Cluster geometry, coarse |
| Mid to near | Cluster geometry, simplified | Instanced cards/blades, GPU-generated | Cluster geometry | Cluster geometry |
| Near | Full cluster geometry, leaf-level wind | Full blades, interaction | Full detail + displacement | Full detail |

**Transitions:** geometric morphing where topology allows (terrain, clusters), dithered or temporal cross-fades otherwise. The cross-fade range comes from the same error metric, so every layer transitions at the same perceptual point.

## 4. Wind: one field for every distance

- **One global wind field:** `wind(position, time) → velocity, gust strength`. It's a deterministic function, with optional host input (weather, explosions, helicopters).
- **Every level samples the same field:**
  - **Near trees and grass** bend with it: trunk sway, branch and leaf flutter (vertex shader, per-instance phase).
  - **Impostors** tilt and shift with it.
  - **The far canopy aggregate** perturbs its normal distribution and sheen with it. You can see gust fronts travel across a distant forest as waves of brightness. That's what a real forest looks like from far away, and it's what you asked for.
- Because it's one field, the gust that rolls over the far hill is the same gust that reaches the trees next to you seconds later. Phase stays continuous across LOD transitions.
- **Interaction** (a player pushing through grass, a vehicle flattening it): a small displacement field the host or a feature writes, sampled by the near levels.

## 5. Procedural progressive detail: the controller model

You want controllers to plug into nearly every aspect, efficiently, and add detail progressively without delay. Three verbs cover it.

### 5.1 Provide: supply data at any level

- Providers (already in [core-model §8](core-model.md#8-providers)) produce a tile's data at a level: heights, layer weights, aggregates, instance placements.
- **The key extension: refinement providers.**
  - A provider takes the parent tile's data and refines it into the child's.
  - Detail is *added on top* of coarser data, never computed from scratch.
  - Providers stack: simulator data → a procedural detail provider → a game-specific provider (paths, settlements, hand-placed areas).
- **GPU providers.** A provider may be a compute shader instead of CPU code.
  - Refining a tile on the GPU takes microseconds and needs no upload, so this is how "without delay" is achieved for procedural detail.
  - CPU providers suit data that comes from disk, the simulator, or game logic.
  - Both kinds use the same keys, priorities and budgets.
- **Determinism:** providers are functions of (seed, tile, level), so a tile can be dropped and regenerated identically instead of stored.

### 5.2 Modify: change parameters on any layer

- Any feature or host system can write per-tile or per-instance parameter buffers, from the CPU or directly on the GPU. Examples:
  - season;
  - snow line;
  - burn scars;
  - wetness after rain;
  - a player's dug hole;
  - wind;
  - a building's lights at night.
- Changes go through the same update queue or GPU buffers, so they apply to the aggregates as well as the near detail. A burned forest looks burned from orbit too.

### 5.3 Observe: a per-frame feedback channel

This is the piece our docs were missing. Each frame the renderer publishes:
- per instance or character: visibility and projected screen size;
- per tile: requested and resident levels, and what was degraded;
- picking and ray queries.

Who uses it:
- **Detail controllers** spend effort only where it's visible.
- **Animation** (§8): tick distant characters less often.
- **Game logic:** simulate only what the player sees, in more detail.
- **RL:** observation metadata.

## 6. LOD selection and budgets

- **One error metric everywhere:** projected geometric and shading error in pixels, per view. Terrain tiles, scatter layers and virtual-geometry clusters all use it.
- **One shared budget per frame:** triangles and clusters drawn, tile generations, upload bytes, memory pools. Layers don't each get their own fixed distances.
- **Priority:** screen error × visibility × predicted approach (camera velocity, look direction). Tiles the camera is heading toward are refined first.
- **Hysteresis** stops levels flickering at the boundary.
- **Multiple views:** use the maximum projected error across views that see a tile. The view that needs the most detail drives a shared cut for split-screen and batched rendering.
- **Quality scale per tier:** a single error target (pixels) per tier, plus each layer's density scale.

## 7. Virtual geometry (Nanite-like) for authored assets

**What it is:** each mesh is pre-split into clusters (~128 triangles) built into a hierarchy (a DAG) of simplified cluster groups. At runtime the GPU picks, per region, the coarsest clusters whose error is under a pixel. Clusters stream in by page.

**What exists to build on:**
- **Cluster building:** the `meshopt` crate 0.7.0 (MIT/Apache, updated 2026-10) bundles meshoptimizer 1.3 (verified). It exposes `build_meshlets`, `partition_clusters`, `simplify_with_locks` and `compute_cluster_bounds`, which are the pieces for building the DAG offline. We'd write the grouping and DAG glue.
- **Bevy's meshlet module** (`bevy_pbr/src/meshlet`, about 7,200 lines of Rust and WESL; verified) is a working reference implementation:
  - BVH culling;
  - two-pass occlusion;
  - hardware and software rasterization into a visibility buffer;
  - material resolve.
- **Its GPU requirements matter** (verified in source): `SHADER_INT64`, `TEXTURE_INT64_ATOMIC` (64-bit atomic max on textures, used for the software rasterizer), `SUBGROUP`, `IMMEDIATES`.
  - Whether wgpu exposes 64-bit texture atomics on M3 under Metal: believed yes (Apple9 family), **to verify**.

**Our plan:**
- **Hardware-rasterized clusters are the baseline** on every tier. That's GPU culling plus indirect draws, which we're building for terrain anyway.
- **Software rasterization of tiny triangles is an optional upgrade** where 64-bit texture atomics exist.
- **The same culling path serves terrain patches, scattered instances and virtual-geometry clusters,** so there's one GPU-driven pipeline, not three.

**Foliage is the hard case.** Clusters with alpha-tested leaves overdraw badly, and simplification destroys canopies. Trees therefore use the representation chain in §3: real geometry near, impostors mid, aggregate far. They don't rely on the cluster DAG to simplify themselves away.

## 8. Animation: the renderer consumes poses

Your friend uses MotionBricks, NVIDIA's real-time neural motion generator.
- Per the [project page](https://nvlabs.github.io/motionbricks/) and [paper](https://xbpeng.github.io/projects/MotionBricks/MotionBricks_2026.pdf), it produces motion for a skeleton.
- Third-party guides say fitting a given character depends on skeleton and retargeting, which happens on the game side.

The renderer shouldn't integrate MotionBricks or any animation system. It should make **any** of them easy to plug in:

| Piece | Design |
|---|---|
| **Pose input** | Per skinned instance, a joint palette (matrices or dual quaternions). Written from the CPU via the update queue, **or** written by the host directly into a GPU buffer we expose (for GPU-side animation or ML inference). |
| **Skinning** | GPU compute or vertex skinning (port Bevy's `skinning.wesl`). Motion vectors come from the previous palette, so TAA and motion blur work. |
| **Morph targets** | Faces, cloth-like blends (port Bevy's `morph.wesl`). |
| **Attachments** | Instances anchored to a joint (weapons, hats). |
| **Animation LOD** | The observe channel (§5.3) reports each character's screen size and visibility, so the host can tick MotionBricks less often for distant NPCs. |
| **Crowds far away** | Vertex-animation textures or animated impostors, baked from the same skeletal clips. |
| **Procedural motion** | Wind (§4) and interaction fields for vegetation are renderer-side. Anything else (cloth, hair, physics) is host-side and writes poses or vertex buffers. |

**The rule for "integrate just about whatever":** the renderer exposes typed GPU buffers with documented layouts (poses, per-instance parameters, displacement fields) plus the observe channel.

## 9. Materials: a more comprehensive model

> **Superseded by [materials.md draft 2](materials.md).** It adopts OpenPBR 1.1 layering, environment layers, subsurface scattering, fabrics and carpets, and the far-field contract. The list below is kept as the image-driven motivation.

What the reference images ask for that [materials.md](materials.md) doesn't yet cover, roughly in priority order:

| Addition | Needed by |
|---|---|
| **Far-field representation as part of every material's contract:** mean appearance, normal distribution, and how it filters | Every distant image; the LOD invariant (§2.2) |
| **Foliage:** thin-surface translucency (light through leaves), subsurface-like wrap, per-instance colour variation | Forest sunbeams, autumn ridges, meadow |
| **Layered materials** generalizing overlays: moss, lichen, wet, snow, dust, mud as stacked layers on **any** base, with masks from slope, curvature, exposure, simulator fields | Mushrooms and moss, alpine ridge, alley |
| **Porosity-driven wetness:** darkening, roughness, puddles filling low spots, ripples (the simulator's porosity field feeds this directly) | Wet alley, mountain lake shore |
| **Water as a participating volume:** absorption and scattering by depth, refraction, caustics, Fresnel reflection; reflections of off-screen mountains, which screen-space reflections can't do | Mountain lake, coastal cliffs |
| **Snow:** sparkle (glints), subsurface-like softness, sun-cup and wind textures | Alpine ridge panorama |
| **Seasonal and state parameters** per species or layer (green → autumn colour, leaf loss) driven by the modify channel | Both autumn images |
| **Sheen** (cloth, dust, moss velvet) | Mushrooms and moss |
| **Emissive with physical units** (street lamps, windows) | Wet alley |
| **Spectral reflectance** (hook already exists) | Remote sensing, later |

**What we keep from materials.md:**
- one surface-sample contract;
- pipelines per shading model;
- bounded permutations.

**What this adds:**
- the far-field contract;
- foliage and water as first-class shading models;
- overlays becoming a general layer stack.

## 10. Lighting: what the images need

Bevy gives us direct lighting, shadows, clustered lights, SSAO, SSR, volumetric fog and the atmosphere. Here's what the images need beyond that.

| Need | Images | Candidate approaches |
|---|---|---|
| **Indirect light / GI:** green bounce under canopy, skylight blocked in valleys | Forest sunbeams, green valley, mushrooms | **Open decision.** Candidates: horizon/sky-visibility maps per terrain tile (cheap; fits providers; works on the low tier); probe grids near the camera; screen-space GI on high tiers; hardware ray tracing later |
| **Distant terrain shadows:** mountains shadowing valleys kilometres away | Green valley, autumn ridges | Horizon maps from the heightfield (also give the sky visibility above); cascaded shadows only near |
| **Canopy shadowing and light shafts** | Forest sunbeams | Volumetric fog (Bevy port) + canopy shadow from the aggregate's volume |
| **Cloud shadows** moving over the land | Green valley | Cloud layer's transmittance projected from the sun (clouds, feature priority 2) |
| **Aerial perspective and layered/valley fog** | Misty autumn ridges, alpine panorama | Atmosphere port (aerial perspective) + height fog layers driven by the simulator's humidity and temperature |
| **Many local lights at night, wet reflections** | Wet alley | Clustered lights (Bevy); SSR + planar reflections for puddles |
| **Physical sun and sky** | All | Atmosphere port; star illuminance from simulator flux |

**The honest gap:** there is no off-the-shelf, cross-platform GI that scales down to the low tier. This is the biggest open lighting decision.

## 11. Optimization themes

- **GPU-driven everything:** one culling path, indirect draws, no per-object CPU work.
- **Generate on the GPU** (§5.1) so detail costs no upload and no CPU round trip.
- **Amortize over time:**
  - far shadow cascades, horizon maps and probes update over several frames;
  - temporal accumulation (TAA, upscaling) for volumetrics and noisy effects at reduced resolution.
- **One budget,** and degrade by raising the error target, never by dropping a layer. The frame report says what was degraded.
- **Prewarmed pipelines** and bounded permutations (no stutter).
- **Single queue on wgpu/Metal:** no async compute, so large generation work is time-sliced within the frame budget.
- **Measure first:** every technique enters through the lab with a budget and a measurement on low- and mid-tier numbers (philosophy §2).

## 12. Reference images as quality targets

Each image tests something different:

| Image | What it tests |
|---|---|
| autumn-forest-ridges-at-sunset | Canopy aggregate at all distances, autumn variation, low sun, aerial perspective, ridge shadows |
| misty-autumn-ridges-under-orange-sky | Same + valley fog layers, dramatic sky |
| sunbeams-over-green-mountain-valley | Distant terrain shadows, cloud shadows, sky lighting in valleys, roads |
| snow-covered-alpine-ridge-panorama | Snow material, huge view distance, atmosphere, rock/snow layering by slope |
| alpine-wildflower-meadow-and-snowy-peak | Dense ground cover near → far, flowers, tree line, distant mountain |
| gravel-trail-through-ridgeline-meadow | Grass and gravel materials, mid-distance forest, haze |
| forested-coastal-cliffs-and-village | Cliffs, dense vegetation, sea, buildings at distance |
| forest-sunbeams-and-fern-understory | GI under canopy, light shafts, foliage translucency |
| clear-mountain-lake-with-rocky-shallows | Water volume, refraction, reflection of off-screen terrain |
| forest-floor-mushrooms-and-moss | Macro detail, layered materials, wet surfaces, depth of field |
| wet-stone-alley-at-night | Local lights, wetness and puddles, emissive |

**Suggested first target: `autumn-forest-ridges-at-sunset`.**
- It exercises exactly the hardest problem: forest aggregate from mid to far, plus an atmosphere with a low sun.
- It doesn't need water, macro close-ups or GI as the main effect.
- The misty version is a natural follow-on (adds fog layers).

## 13. Decisions this raises

**Adopted 2026-12-10 (1–5):** folded into [core-model §8–8a](core-model.md#8-providers) and [system.md](system.md). 6 and 7 stay open.

1. **Adopt "aggregate first" and the shared-function invariant** as the core LOD principle for every content layer.
2. **The far-field representation becomes part of the material contract.**
3. **GPU providers** are first-class, not an optimization added later.
4. **The observe channel** gets added to core-model.
5. **Virtual geometry:** hardware-rasterized clusters as the baseline, software rasterization optional.
6. **GI approach:** open; horizon/sky-visibility maps are the cheap baseline candidate.
7. **First recreation target:** proposed above.

## Sources

- Bruneton & Neyret 2012, [Real-time Realistic Rendering and Lighting of Forests](https://diglib.eg.org/handle/10.1111/v31i2pp373-382)
- [MotionBricks project page](https://nvlabs.github.io/motionbricks/), [MotionBricks paper](https://xbpeng.github.io/projects/MotionBricks/MotionBricks_2026.pdf), [Tripo: MotionBricks in Unity](https://www.tripo3d.ai/blog/ai-animation-unity-third-person-controller)
- Local source review: Bevy 0.20.1 `bevy_pbr/src/meshlet`; `meshopt` 0.7.0 crate source
