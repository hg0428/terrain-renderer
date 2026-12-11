# Sketch: level of detail and far content

**This is a sketch. None of it is built.** It records the idea the slices in [plan.md §5](../plan.md#5-slices) will test, starting with the forest in slice 2. It is not a contract.

## The problem

A mountain 20 km away should show its forest, moving in the wind, before the player gets close. A planet from orbit should show forests, snow and deserts in the right colours. Most engines draw instances out to a cutoff and leave the land bald beyond it.

## The idea: aggregate first

A **content layer** is anything that covers the land: rock and soil, grass, trees, boulders, snow, water, roads, buildings.

- Every layer can cheaply answer "what do I look like averaged over this tile?" at any level, before any instance of it exists. The answer is an **aggregate**: coverage, mean colour and roughness, a normal distribution, added height (a forest raises the silhouette and casts shadows), and its response to wind and season.
- Every level evaluates the same functions at a different resolution. The far aggregate is the average of what the near detail will produce, so getting closer refines the picture without changing its colour.
- The coarse levels of every layer for the whole planet are always resident. Late data means a softer picture, never a bald one.

Prior art: Bruneton and Neyret, *Real-time Realistic Rendering and Lighting of Forests* (2012), which does this for trees.

## Representation by distance

| Distance | Trees | Grass and flowers | Rocks and buildings |
|---|---|---|---|
| Orbit to far | Aggregate in terrain shading | Aggregate in terrain shading | Aggregate in terrain shading |
| Far to mid | Impostors over a canopy height layer | Aggregate | Coarse cluster geometry |
| Mid to near | Simplified geometry | GPU-generated blades | Cluster geometry |
| Near | Full geometry with leaf-level wind | Full blades with interaction | Full detail |

- One error measure (projected error in pixels) and one shared budget choose the representation for every layer. Layers do not get their own distances.
- Transitions morph where topology allows and cross-fade otherwise.
- Foliage does not rely on cluster simplification: it destroys canopies. Trees use the chain above.

## Wind

One deterministic wind field, `wind(position, time)`, sampled by every representation. Near trees bend with it, impostors tilt with it, and the far canopy aggregate shifts its brightness with it, so a gust crossing a distant hill is the same gust that reaches the player. A small local field adds interaction (a player pushing through grass).

## Providers

- A **provider** supplies a tile's data at a level. A refinement provider adds detail on top of its parent's data instead of starting over. Providers stack: source data, then procedural detail, then game-specific content.
- A provider may be CPU code (data from disk or game logic) or a compute shader that writes tile pages directly on the GPU, which avoids the upload.
- Providers are functions of (seed, tile, level), so a tile can be dropped and regenerated.
- Any system may change a layer's parameters per tile (season, snow line, burn scars, wetness). The change reaches the aggregates too, so a burned forest looks burned from orbit.
- The renderer reports back what was visible and at what size, so the host can spend animation and simulation effort where it shows.

## Ground cover

Grass, flowers and ferns beyond trees (G12). Built across slices 3, 4 and 6. Numbers are starting estimates from research, none measured here.

- **Placement is the biggest lever.** Clumps, not uniform scatter: each clump shares height, lean and colour, with several forms and flowers mixed in. Every production source says this matters more than blade shape.
- **Instance fields:** position, facing, clump id, type, height and width, colour variation, wind phase. The fields are the design. Whether they are generated on the GPU each tile or read from a packed stream is open; a 10-byte packed stream was proposed on a single social-media claim, so it is a cooked variant at most.
- **Near generation on the GPU:** a tile compute pass writes indirect draws and regenerates from seed and tile, which is the provider model and needs no upload. Ghost of Tsushima did about 1M blades considered, 83k drawn, 2.5 ms end to end on PS4-era hardware.

| Distance | Representation |
|---|---|
| Near | Full blades, with interaction |
| Mid | Fewer, widened blades that keep coverage, then tight impostor cards trimmed to the alpha hull with a dithered crossfade |
| Far | No geometry. The aggregate in the terrain shader, blended toward ground colour. Reserve a canopy volume and coverage channel now; it later feeds shadow proxies |
| Ferns and understory | Instanced masked cards with a fixed chain of levels. The cluster route only if alpha-locked simplification passes a lab test, since simplification destroys canopies |

- **Wind** is the one gust field at every distance. Local interaction is a splat written where something pushes through, as in Ghost of Tsushima. A simulated velocity grid is unproven for this and costs a grid, so it is not the start.
- **Light:** two-sided transmission for backlit blades. Grass shadows itself with contact shadows or ambient occlusion, not cascades. Tree and fern canopies use cached cascades refreshed over several frames, with shadow deformation decoupled from the visible wind (about 1 ms at 1080p claimed).
- **Cost note:** foliage through the visibility buffer shades visible pixels only. Horizon Forbidden West's gain there depended on async compute overlap that wgpu on Metal does not have, so budget it as serial cost and claim no overlap.
- **Build order:** far aggregate in the terrain shader, GPU-generated near blades, widened and impostor mid levels, fern cards, cached canopy cascades.

Gate: at the matched meadow view (`alpine-wildflower-meadow-and-snowy-peak`) on the M3 Max, measure windy static-camera shimmer with temporal resolve on and off, ground-level overdraw, blade count against milliseconds, and cascade refresh cost. The picture beside the photograph shows no shimmer and no bald ring.

## Open questions

- How the aggregate's height and self-shadowing feed the heightfield tracing in [foundations §5](../foundations.md#5-one-way-to-ask-what-does-this-ray-hit).
- Whether a measured aggregate (baked from real instances) or an analytic one holds the "far equals average of near" rule better for forests.
- Instance formats for ground cover (GPU-generated against packed streams).
