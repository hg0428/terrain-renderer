# Sketch: cliffs, roads, wet ground and content

**This is a sketch. None of it is built.** It records research and review results for [plan.md §5](../plan.md#5-slices) slice 4 (cliff skin tiles), slice 3 (road mask), slice 7 (wet film and puddles), and the content track that starts in slice 2 (village in slice 5, mushrooms and ferns in slice 6, alley in slice 7). The tile format work lands with terrain in GPU textures ([§4.2](../foundations.md#4-world-data-and-streaming)). Numbers are starting estimates from research; none was measured on this machine.

## Cliffs and overhangs (G11)

A heightfield cannot make a vertical wall. The format question is settled early because the tile record is cheap to change now and a migration later.

| Part | Sketch |
|---|---|
| Representation field | The tile record gains `repr`: heightfield, cliff skin (cluster reference, strata layer), mesh tile (cluster reference), voxel tile (reserved) |
| Not in the tile key | A representation in the key breaks hashing, child paths, the catalog and tile selection. The key stays; the record changes (catalog v2) |
| Cooker statistics | Maximum slope, cliff fraction, overhang flag, stored on the record so selection needs no mesh |
| Aggregates | Every representation answers the same aggregate: coverage, albedo, normal variance that allows two peaks (a wall and its ledge are not one lobe), height and volume contribution |
| Surface query | The game query interface gets a surface query returning heightfield height, mesh hit, slope or walkable flag, and material. A bare height is ambiguous on a mesh tile |
| Skin | The near-term build is a cliff skin over a retained heightfield, as in Far Cry 5: a tool deletes terrain above a slope threshold, remeshes, slices random strata, extrudes and displaces per stratum, decimates per 64 m sector (about 2 ms GPU there). A cliff mask and strata are cast back onto the terrain shader so triplanar strata shading survives when the skin unloads |
| Heightfield under the skin | The skin tile keeps its heightfield as fallback and as the aggregate source. Suppressing the base triangles under the skin is a later, edge-stitched optimisation |
| Skin is not replacement | A skin cannot make true 90 degree walls, ledges or overhangs the source heightfield lacks, and close silhouettes stay quantised to the heightfield. It works at the matched distant view only if the source is already steep, about 70 to 85 degrees. Docs and code must not call it tile replacement |

| Alternative | Why rejected |
|---|---|
| Representation enum inside the tile key | Breaks hashing, child paths, catalog and selection |
| True mesh terrain or voxels now | Unreal's Mesh Terrain is experimental and its parity claim was measured without its new features; Far Cry 5 proves skins, not replacement; no photograph needs caves or overhangs. Voxels and caves are deferred |
| Heightfield only, with triplanar rock | Kept as the A/B baseline, not a candidate for the Dolomites view |

Gate: the matched Dolomites view (`sunlit-alpine-cliffs-and-wildflowers`) three ways beside the photograph: heightfield with triplanar, skin, mesh tile. Measure seam pixels, silhouette error in pixels and milliseconds on the M3 Max. Promote to a mesh tile only if the skin fails.

## Roads and trails (G15)

| Part | Sketch |
|---|---|
| Road-mask field | A tile field like wetness, rasterised from provider splines. Not a weight among the top four palette layers |
| Flattening refiner | A deterministic elevation refiner flattens the ground along the spline, through the modify channel ([lod-and-detail.md](lod-and-detail.md)). City roads in Unreal level terrain the same way |
| Queries | The game query interface returns the road surface where a road lies |
| Painted detail | Decals, later |
| Coast road | The Amalfi road runs along the cliff skins of `forested-coastal-cliffs-and-village`. It is tested there, not on flat ground |

| Alternative | Why rejected |
|---|---|
| Road as a palette weight | Loses camber and edges, spends a palette slot, floats on slopes |

Photographs: `gravel-trail-through-ridgeline-meadow`, `sunbeams-over-green-mountain-valley` (roads). Gate: the trail view beside the photograph, with the road reading as cut into the slope; then the coast view, where road and skin agree at their seam.

## Wet ground (G15)

Wet film is an environment layer in the stack ([materials.md](materials.md)). The constants come from Lagarde's wet-surface notes and are adopted as written; they are starting estimates until compared with the alley photograph.

| Part | Sketch |
|---|---|
| Darkening | Wet albedo equals dry albedo times lerp(1, 0.2, porosity), weighted by the wet level. The simulator's porosity feeds it |
| Gloss | Wet gloss moves toward water's |
| Ground states | Four: dry, wet, drenched, puddle. They come from wetness, flatness and concavity of the terrain field. The sources give no thresholds between states |

Gate: `wet-stone-alley-at-night` beside the photograph, with puddles filling the low stones and porous stone darker than dense stone.

## Content (G13)

The renderer owns formats and acceptance. It does not own art.

| Part | Sketch |
|---|---|
| Who makes assets | The content track beside the renderer: asset and species library formats, generator crates, the host's art. The game developer's asset work is host content |
| Generators | Pure functions of seed, simulator fields, splines and kit recipes. They return instance lists, splines or cluster sources, through provider values only. They run on host jobs or offline, never on threads the renderer spawns |
| Settlement pipeline | Boundary, roads, lots, footprints, building clusters. Unreal PCG and the Far Cry 5 Houdini tools show it is a separate discipline |
| Hero assets | Authored glTF, not generated: the mushroom cluster |
| Order | Formats and one vertical slice (vegetation scatter from simulator fields) first; the settlement generator with slice 5 |
| Checking output | Compare cooked output by hash or tolerance and by eye in the explorer; cross-machine bit-exact regeneration is not required |

Per-photograph asset checklist. Acceptance for each: it cooks through the cluster cook and renders in the explorer at the matched viewpoint.

| Photograph | Assets it needs |
|---|---|
| `forest-floor-mushrooms-and-moss` | Mushroom cluster (authored hero), gills, mycelium filaments |
| `forest-sunbeams-and-fern-understory` | Fern species |
| `alpine-wildflower-meadow-and-snowy-peak`, `sunlit-alpine-cliffs-and-wildflowers`, `gravel-trail-through-ridgeline-meadow` | Lupine, buttercup, other meadow species |
| `autumn-forest-ridges-at-sunset`, `misty-autumn-ridges-under-orange-sky` | Autumn broadleaf crowns |
| `forested-coastal-cliffs-and-village` | Village kit (cliff village) |
| `wet-stone-alley-at-night` | Alley kit: stone facades, shutters, flower boxes |

Gate: each row's photograph, with the asset in place, beside the photograph. A row with no asset is listed as missing in the capture log.

## Provider rules

[lod-and-detail.md](lod-and-detail.md) describes providers. Three rules for content and terrain data:

- Placeholder detail carries a provenance label, as the simulator appearance table's defaults are labelled placeholders. A picture made from placeholders says so.
- Regenerate, do not store. A provider is a function of seed, tile and level, so a dropped tile is rebuilt identically.
- Only edits persist. What must be saved is what was changed through the modify channel (a dug hole, a burn scar), not the generated data. This follows from the second rule; the sources do not state it.

## Changed by the 2026-12-11 reset

- History and bit-exact output are no longer constraints, so cooked output is checked by hash or tolerance and by eye.
- No low tier is chosen; the heightfield-only path is the fallback for cliffs.
- Gates are pictures and measured numbers in the explorer.
- Old track names are gone: the tile format is "terrain in GPU textures", the surface query belongs to "the game query interface", and the generators belong to the content track.
