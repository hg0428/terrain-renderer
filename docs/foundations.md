# Renderer — Foundations

Status: **design, 2026-12-11, second pass.** This is the one design for the core: how geometry, the scene, materials, world data, the frame, lighting, colour and streaming are structured, and where the module boundaries are. [plan.md](plan.md) says when each part is built. [architecture.md](architecture.md) says what the code is today.

- Nothing here is built unless it says "today".
- **(lab)** marks a choice that a named measurement decides. Until that measurement exists it is a direction.
- Numbers are starting estimates unless they carry a date and "measured".
- A part that no reference scene needs is cut. A part whose measurement fails is redesigned.
- This is a plan, not a promise. It changes when a measurement or a slice says so, and the change is written here.
- The second pass takes up the findings R1 to R12 of the [second review](plan.md#second-review-2026-12-11), named where they land, and an independent critique of its own first draft, which found errors in the pass order, ray hits, mesh drawing and height precision. Those are corrected here.

## 1. What the scenes need

Every foundation part below exists because of a row in this table. The slices are in [plan.md §5](plan.md#5-slices).

| Need | Scenes that need it | Foundation part |
|---|---|---|
| Land to a 200 km horizon, with detail under your feet | All outdoor scenes | Terrain in GPU pages (§4) |
| Millions of small things: trees, grass, flowers, rocks, leaves | Slices 2, 3, 4, 6 | One GPU scene (§3); visibility buffer (§2); content generated on the GPU (§4) |
| Dense hand-sized detail: bark, moss, mushrooms, cobbles | Slices 6, 7 | Cluster geometry through the same visibility buffer (§2, §3) |
| Shape that isn't a heightfield: cliffs, overhangs, buildings | Slices 4, 5, 7 | Meshes in the same scene, first as a skin over the heightfield (§4) |
| Sun shadows from a grass blade to a ridge 100 km away | All daylight scenes | Virtual shadow maps at every distance (§6); one tracing interface for hits off screen (§5) |
| Sky light that valleys, canopies and alleys block | All | Tracing interface; ambient occlusion; probes (§5, §6) |
| Bounce light with colour: green under leaves, warm off stone | Slices 5, 6, 7 | Global illumination through the tracing interface (§6) |
| Many small lights, glowing surfaces | Slice 7 | Light table in the scene; clustered lists (§3, §6) |
| Air: haze, fog, clouds, shafts of light | Slices 1, 2, 3, 5, 6 | Media described once (§6) |
| Water: see-through, reflecting things outside the view, moving | Slice 5 | Transparent pass reading opaque colour and depth (§2); tracing interface |
| Skin-like and leaf-like materials, wet and snowy ground | Slices 1, 4, 5, 6, 7 | Layered materials with split diffuse and specular (§8) |
| A camera: focus blur, bloom, exposure, tone | Slices 1, 3, 4, 6 | Lens and display stages (§2, §15) |
| Clean edges and fine detail at 40 fps | All | Temporal resolve and upscaling as core (§7) |
| No hitches while flying, turning or loading | All; the game | Streaming with one budget (§4); pipelines compiled ahead (§9) |
| Proof that the picture is right | All | Path tracer on the same scene (§5, §11) |
| A game can embed it and extend it | Game prototype | Extension points (§16); product surface (§12) |

### The five choices everything else hangs on

Most of this document can change without much damage. These five cannot, so each has a measurement that must pass before code piles up on it.

| # | Choice | What it buys | What decides it |
|---|---|---|---|
| 1 | Three shared shader functions: surface at a point, material evaluation, light response (§8) | Raster, transparent surfaces, ray hits and the path tracer cannot drift apart. They work the same from a forward pass or from a visibility buffer. Both ways of rendering, rasterized and path traced ([plan §2](plan.md#2-how-this-plan-works) item 7), are built on them | The path tracer agreeing with the real-time frame on the material reference set (§8) |
| 2 | A visibility buffer for opaque geometry (§2) | Small triangles and cut-out foliage shaded once per pixel; a few dozen raster pipelines whatever the materials; one surface function for raster and rays | It is an architectural choice. A whole-frame benchmark (§2) must show it wins on a dense scene and fits the budget on the snow scene. Forward stays working until then |
| 3 | One GPU scene whose geometry is hidden behind "vertex N" functions (§3) | Culling, tracing and shading written once; vertex encodings can change without touching them | Decode cost and precision labs (§13) |
| 4 | World data in fixed-size pages with one streaming policy (§4) | Terrain, generated detail, cached light and scatter all stream, evict and report the same way. Missing data is blur, never a hole | The return-turn replay at three memory budgets with two page kinds competing (§4, R1) |
| 5 | Extension points with clear boundaries, turned into registries when a second user arrives (§16) | A new material model, geometry kind, light method or pass is added without editing the core | Each second user arriving without an edit to `render-core`, the resolve or lighting |

Everything else (which global illumination method, which upscaler, which shadow method, how water is done) sits behind those five and can be swapped.

## 2. The frame

### Direction: the opaque path is a visibility buffer

Opaque geometry is drawn once into a buffer that stores **which triangle of which visible thing** covers each pixel. A second step, the **resolve**, works out the surface at every pixel and lights it.

This is an architectural choice. The reasons:

- **One surface function for raster and rays.** The resolve needs "the surface at this triangle of this thing, at this point". A ray hit needs exactly the same thing.
- **Small triangles and cut-out foliage are shaded once per pixel.** Forward shading pays for every 2×2 block a small triangle touches, and for every overlapping leaf card.
- **Raster pipelines stop depending on materials.** There are a few dozen: per geometry kind, opaque and alpha-tested, each with a depth-only form, times culling and depth-bias variants. That makes "compile everything before the first frame" easy to guarantee.
- **The full layered material is available when lighting runs.** It is 100 values today. A classic G-buffer has to flatten it.
- **Any later pass can ask for the full material again,** because the ids stay available all frame.
- **The hard prerequisite is already built:** material code takes screen derivatives as inputs and never asks the GPU for them. The shader build rejects material code that does.
- Motion vectors, decals, debug views and picking all fall out of the resolve.

Costs and risks:

- The resolve re-derives triangle positions per pixel.
- **The M3 will flatter forward shading.** It is a tile-based GPU that already shades each opaque pixel once, so on a sparse scene the visibility buffer has little to win there. Consoles and desktop GPUs do not work that way.
- Alpha-tested foliage samples its texture in the visibility pass.
- No multisample anti-aliasing. Edges, including alpha-tested ones, rely on temporal resolve (§7). This is a deliberate rejection.

**How it is checked (lab, R6 and the review's order item 3).** Two scenes, each rendered both ways with motion vectors, shadows, sky light and history on:

1. The first snow-and-rock terrain patch with a coated mesh. The visibility path must fit the frame budget here.
2. A dense scene: pixel-sized triangles, alpha-tested cards, four or more layers of depth. The visibility path must win here.

Forward stays working until both hold. Because of choice 1 in §1, both paths call the same three functions, so nothing but the two passes themselves is at stake.

### What the resolve writes, and what later passes can know (R6)

The resolve has the whole material. Passes after it do not, unless we arrange it. A coated or snow-covered surface has more than one reflecting interface, each with its own normal and roughness.

- **The response describes its own lobes.** One call returns a short list: for each lobe, its frame, its roughness and how much it reflects in total from this view (§8). The surface buffer, looked-up light, area lights and denoiser guides are all filled from that list, so none of them is written against one particular layer stack.
- **Direct light** goes to two targets, diffuse and specular. Diffuse is stored without the surface colour, so subsurface scattering and denoisers work on light alone. Emission goes with specular.
- **Indirect light has its own pair of targets,** also without surface colour, with a confidence. The resolve fills them with looked-up light (sky, probes), read per lobe with that lobe's own normal. A per-pixel method (traced reflections, a gather) overwrites them where it is confident. They are combined with direct light exactly once. Nothing is added twice.
- When no per-pixel method runs, as in slice 1, the resolve sums in place and the indirect targets do not exist.
- **Depth-only helpers run before the resolve.** Ambient occlusion and bent normals need only depth, which the visibility pass has already written.
- **The surface buffer** holds the two strongest lobes (frame, roughness, weight, anisotropy), the diffuse colour, flags and a subsurface profile. A pass that needs more calls the material function again from the ids.
- **(lab)** On a coated mesh, mapped rock and snow under a moving bright sky: is the two-lobe buffer enough, or must reflections re-evaluate? Count everything each way moves through memory.

### Passes, in order

Today the frame is: upload, cull, shadows, forward opaque, sky tables, sky composite, tonemap. At the old valley view that was 18 passes and 2.8 ms of GPU time when settled (measured 2026-12-11; §13). The order is fixed in `render-core` as twelve named phases.

| # | Pass | Reads | Writes | Notes |
|---|---|---|---|---|
| 1 | Scene update | Change queue | Scene tables (§3), page pools (§4) | Cost follows what changed, not scene size |
| 2 | Generate | Page requests | Pages written by GPU refiners | A fixed amount of work per frame, counted in texels and instances and calibrated offline. The M3 cannot time a pass inside a normal frame, and there is one GPU queue |
| 3 | Cull, first phase | Scene, last frame's depth pyramid | Visible lists | Draws what was visible last frame (§3) |
| 4 | Shadow pages | Depth (from 5), caster changes | Virtual shadow pages | After depth: pixels request pages, only new or changed pages are drawn (§6) |
| 5 | Visibility, first phase | Visible lists | Depth, ids | |
| 6 | Cull and visibility, second phase | This frame's depth pyramid | Depth, ids | Re-tests what phase one rejected and draws what is now visible |
| 7 | Depth helpers | Depth | Final depth pyramid, ambient occlusion with bent normals | Before the resolve, so the resolve can apply them |
| 8 | Resolve | Ids, depth, scene, frame inputs | Direct light, indirect light, surface buffer, motion, stable ids | Material evaluation, decals, environment layers, direct light, looked-up indirect light |
| 9 | Per-pixel indirect | Surface buffer, traces | Indirect light, where confident | §6 |
| 10 | Subsurface and combine | Light targets, surface buffer | Opaque radiance, free of air | Subsurface from slice 6 |
| 11 | Sky and air on opaque | Opaque radiance, depth, media inputs | Colour | The air-free opaque radiance is kept |
| 12 | Transparent | Colour, air-free opaque radiance, depth, media inputs | Colour; water also writes depth and motion to a copy | Forward shading through the same three functions |
| 13 | Temporal resolve and upscale | Colour, motion, depth, masks, history | Output-size colour | §7 |
| 14 | Lens | Colour, depth | Colour | Depth of field, bloom with aperture spikes |
| 15 | Display | Colour | Host target | Exposure, white balance, the camera response, sharpening (§15) |
| 16 | Overlay | | Host target | Debug views. The host draws its interface here, inside the view's viewport |

- **Air.** Sky and air are applied to opaque pixels before anything transparent is drawn, so a transparent surface over the sky or a far ridge blends with finished colour. Each transparent fragment then looks up the air between itself and the camera at its own depth. **Water is the one special case (R11):** it refracts the air-free opaque radiance through its own medium, because the stretch from the water surface to the bed is water, not air. Today air is baked into the only colour target there is.
- **Decals** change material inputs inside the resolve, before lighting, from a per-tile decal list. They work on terrain and meshes alike.
- **Environment layers** (snow, wetness) are applied inside the resolve after decals, from world state (§8). Snow therefore lies on terrain, rocks and roofs by the same rule.
- **Transparent surfaces** are sorted back to front per instance; a bounded order-independent method is the upgrade if sorting artefacts show in slice 5. Only a single water layer writes depth and motion, to a copy made after the opaque passes, so reflections and the temporal resolve have something to hold on to.
- **Depth of field and a combined upscaler.** MetalFX and FSR resolve and upscale in one step, which leaves no slot between them. **(lab)** Depth of field before the upscaler with its own stabilisation, against after it at output size with render-size depth spread outward ([sketch](design/post.md)).
- **Debug views** are a mode of the resolve (any surface value, level of detail, overdraw, light count, page residency). They are built with the resolve, because every later step is debugged with them.

### Targets

Passes declare their targets. Today every view gets three fixed full-size targets (colour, depth, motion). At the internal render size:

| Target | Format | Bytes per pixel | Notes |
|---|---|---|---|
| Depth | 32-bit float, reversed, infinite far plane | 4 | As today |
| Ids | Two 32-bit integers: visible draw item, triangle | 8 | Packed into one later. Private to the visibility pass and the surface function. They are not stable from frame to frame |
| Direct diffuse, direct specular | 16-bit float RGBA each | 16 | Narrower formats only if memory traffic is measured as the cost |
| Indirect diffuse, indirect specular | 16-bit float RGBA each; alpha is confidence | 16 | Only when a per-pixel indirect method runs |
| Surface buffer | Two lobes, diffuse colour, flags, subsurface profile | About 20 | A cache for later passes. It never drives material evaluation |
| Motion | Two 16-bit floats | 4 | As today |
| Stable id | 32 bits: a hash of the thing's lasting identity and the primitive | 4 | Kept one frame, for history rejection (§7) |

- That is about 56 bytes a pixel for the opaque path in slice 1, and 72 with per-pixel indirect.
- Colour, the air-free copy, the depth pyramid, ambient occlusion, histories and output-size targets roughly double it. A view at 1920×1080 is therefore about 250 to 300 MB. This matters for many-view use.
- The fragment form of the resolve writes about 44 bytes across seven attachments. The M3 allows 64 and eight; wgpu's default limit is 32 bytes, so the renderer publishes the features and limits it requires for hosts that supply their own device (§9).

## 3. The scene on the GPU

One set of tables that raster, culling, ray tracing and the resolve all read. Today each feature keeps its own, and the explorer uses neither `mesh` nor `material`: its fixture scene has a private 24-byte vertex and a private pipeline. Those two crates have only tests as users.

### A scene reference

Anything that can be shaded has a **scene reference** that lasts: a placed instance's slot, a scatter page and an index in it, or a position on a terrain body. The surface function (§8) takes a scene reference and a triangle. It builds the transform itself when it has to.

- A ray can hit something off screen or culled, so a hit cannot be described as "an entry in this view's visible list".
- The visible list (below) is a cache for raster: the same reference with its transform already worked out for one view.
- The stable id used for history (§7) and for picking is derived from the scene reference.

### Geometry kinds

A geometry kind is a way of turning an id into triangles. Each kind supplies three shader functions, and nothing else in the frame knows how its data is stored:

1. the position of vertex N (visibility and shadow passes);
2. the three vertices of triangle T, with the exact face normal (resolve and ray hits);
3. the attributes of vertex N: shading normal, tangent, UVs, colour (resolve and ray hits).

On the CPU side a kind supplies bounds, what it streams, and how it is traced ([plan §2](plan.md#2-how-this-plan-works) item 7). The generated kind has no trace source designed (plan §7 PT6).

| Kind | Vertices come from | Stored per vertex | First user |
|---|---|---|---|
| Terrain grid | Height pages (§4), sampled by grid position | Nothing | Slice 1 |
| Mesh | The geometry pool | 24 bytes | Slice 1 (the explorer's fixtures) |
| Cluster | The geometry pool, in streamed cluster pages | About 20 bytes | Slice 2 |
| Generated | A formula over a tile's parameters (a grass blade) | Nothing | Slice 3 or 4 |

Later kinds, such as curves for hair, fit the same three functions.

### How vertices are stored

Four rules:

1. **Shaders read vertices by index from storage buffers.** No pipeline carries a vertex layout. Both `mesh` and terrain do this now.
2. **Positions are one stream, attributes another.** Depth-only passes, culling and acceleration-structure builds touch positions alone.
3. **Where neighbours must agree exactly, both sides use one shared grid.** Cluster borders and terrain page edges decode to the same bits on each side, so no pixel leaks between them.
4. **The encoding belongs to the kind and its cooker.** It can change without touching the resolve, lighting or tracing.

**Separate the piece used for culling from the way it is drawn.** The candidate cooker cuts pooled meshes into pieces of at most 128 triangles and 256 vertices. Seven bits identify a triangle within a piece. Local indices take three bytes per triangle plus a vertex list. Keep hardware indexing available when choosing the draw path. On the M3 Max, issuing 384 unindexed corners per piece cost more than indexed drawing even when reading plain u32 indices (§13). Regular grids share an index template. For irregular geometry, measure the cost of producing indexed draws alongside the mesh shader and unindexed alternatives before choosing a cooker layout.

**Mesh kind.** For characters, props and anything that deforms or is traced directly.

| Stream | Encoding | Bytes | Today |
|---|---|---|---|
| Position | Three 32-bit floats, object-local | 12 | 12 |
| Shading frame | Normal as two 16-bit octahedral values. Tangent as a 15-bit angle about the normal plus handedness and reference-axis bits. 15 bits spare | 8 | 28 (two float vectors) |
| UV0 | Two 16-bit values over the mesh's UV box. The cooker falls back to floats when a step would exceed a sixteenth of a texel on the largest texture, which is the case for most tiling surfaces | 4 (or 8) | 8 |
| Optional | UV1 (4), colour (4), skin joints and weights (12) | | Not present |
| Piece data | Local indices, three bytes a triangle; a vertex list per piece | About 5 a triangle | None |
| Trace index | 16-bit or 32-bit, for traced meshes only | 6 or 12 a triangle | Always 12 |

- A plain prop vertex is **24 bytes against 48 today**. A tiling surface with float UVs is 28.
- Positions stay as floats because the M3 accepts nothing else as acceleration-structure input (§5). The position stream is handed to the build directly, with no second copy.

**Cluster kind.** For dense static geometry.

- Positions are three 16-bit values on a grid shared by the whole mesh, offset from the cluster's corner. Shared border vertices are therefore identical in both clusters.
- Shading frame and UV as in the mesh kind to start. The cooker may spend fewer bits where the error bound allows; that is a change inside the kind.
- Clusters are not traced directly. A fixed coarser cut is decoded to floats when its pages arrive and built into an acceleration structure (§5).

**Terrain grid kind.** No vertices are stored. Vertex N of a patch is a grid position; its height comes from the page pool. Keep the shared index buffer with a range per edge transition pattern, as in today's terrain cache. The unstitched lab template alone cannot join different levels. The [GPU slot pool](../crates/terrain/README.md#resident-surface-pages) stores the height plane. The vertex shader reconstructs the displaced position from a level-13 cell shared by every patch that samples that point. Each draw still addresses its own patch. Sampling a page the draw does not own, and morphing between levels, remain open.

**Generated kind.** Vertex N of blade B is a formula over the blade's parameters, which come from a scatter page (§4).

**(lab)** Before this is trusted, on the M3:

- Repeat the indexed position comparison with real page reads, visible primitive IDs and the Explorer camera. The isolated grid showed no speedup from a tighter position stride.
- Compare hardware indexing, 384 unindexed corners per piece and mesh shaders on irregular meshes with primitive IDs. The M3 reports both features (measured 2026-12-11); neither has been used here.
- Whether the packed shading frame is visible against the 48-byte vertex on the material reference set.

### Deformation

A **deformer** is a function from a rest position, the instance's parameters and a time to an offset. Every geometry kind calls the registered deformers the same way, and last frame's position is the same call at last frame's time. Wind is the first deformer; a game can add its own without writing a geometry kind.

| How | Where it happens | Traced as |
|---|---|---|
| None | | Itself |
| By deformer (wind) | In the kind's position function | Its rest pose. The bound grows by the largest displacement |
| By buffer (skinning, morph targets) | A compute pass writes float positions and packed frames for this frame and keeps last frame's. The instance points at its range | Rebuilt on a per-frame budget for a few hero characters (about 10 ms per million triangles, measured). Otherwise shadow maps only. wgpu 31 cannot refit in place |

### Placed instances

For things placed one at a time: props, buildings, characters, cliff meshes. Tens of thousands, not millions.

| Field | Encoding | Bytes |
|---|---|---|
| Origin | Exact 64-bit fixed point per axis (`GpuPos`, [decision 0004](decisions/0004-precision.md)) | 24 |
| Space | Which reference frame the origin is in (a planet, a ship), as today | 4 |
| Rotation | Quaternion, four 32-bit floats | 16 |
| Scale | Three 32-bit floats. Shear is baked into the mesh | 12 |
| Geometry | Index into the geometry table | 4 |
| Materials | Offset of this instance's material list, one entry per mesh section | 4 |
| Flags and layer mask | Shadow casting, mirrored winding, layers | 4 |
| Parameters | Offset into a per-instance parameter pool: tint, wind phase, skin range, a game's own values | 4 |
| Previous | Index of last frame's transform, or none. Only things that moved have one | 4 |

- **76 bytes against 224 today,** declared as plain 32-bit words so the shader's layout rules add no padding. Today's record stores two 48-byte matrices and a full copy of last frame's transform for every instance, moved or not.
- A mesh with several materials is cut into sections by the cooker. Each piece belongs to one section.

### Scattered instances

For trees, rocks, tufts and flowers: millions. They are never in the instance table. They live in **scatter pages** (§4), 16 bytes each: position inside the tile on the tile's grid, yaw, scale, geometry variant, seed. An instance's lasting identity is its tile and its index.

There are two classes, because they have different owners:

| Class | Examples | Made by | Why |
|---|---|---|---|
| **Held on the CPU** | Trees, boulders, anything a game collides with, edits, traces or sees shadows from at a distance | Generators on the host's jobs, or the cooker. The page is uploaded | wgpu takes acceleration-structure instances from the CPU only. A game needs these for collision and edits |
| **GPU only** | Grass, pebbles, flowers, litter | A compute pass from the tile's seed and fields, each frame or cached | Too many to hold, and nothing needs them but the picture |

Grass and similar are not stored per blade by default: the generated kind derives them from the tile ([sketch](design/lod-and-detail.md)).

The GPU-only class is not traced, but a path-traced picture needs it too ([plan §7](plan.md#7-register-every-known-problem-and-where-it-is-handled) PT6). This is not designed.

### Materials, lights, layouts

| Table | One entry per | Holds | Today |
|---|---|---|---|
| Geometry | Mesh, cluster group, terrain grid, generator | Kind, stream offsets, pieces, sections, bounds, trace source | Per feature |
| Materials | Material | 16-byte header and an offset into a parameter pool (§8) | 192 bytes fixed, one model |
| Lights | Light | About 64 bytes: exact origin, space, colour and strength in physical units, kind, shape, range, shadow slot | 48 bytes per (view, light), directional only, with the index of its shadow clipmap. Local lights (§6): 96 bytes per (view, light), being built |
| Sun-class lights | Sun, moon | Direction, angular size, illuminance, shadow clipmap | Inside the light record |

- **Updates** are a change queue applied in ranges. Handles are typed and catch stale use. A million idle instances cost nothing per frame.
- **Layouts have one source.** Each record is a Rust struct, and the build generates the shader functions that read it. Several tables share one large buffer (§9), which a shader cannot view as several struct types, so generated readers are the only way to keep the two sides in step. Today the Rust and shader copies are written by hand and only total sizes are checked.

### Culling and visible lists

- Runs over the scene once per frame for all views. Instances and scatter tiles are grouped in spatial cells; cells are tested first, and output is compacted, so memory follows what is visible instead of items × views (today's layout).
- Tests: frustum, then occlusion in two phases (§2 passes 3 and 6), then "smaller than a pixel". Boxes replace spheres.
- **The occlusion bound must be conservative (R8).** Today's sphere bound in the unused two-phase culler takes radius over distance as the projected radius, which is too small: a sphere of radius 3 at distance 5 projects to 0.75, not 0.6. Before occlusion is switched on, rendered ids are compared with culling off across grazing occluders, jitter and fast turns.
- **Visible lists have two levels.** A *visible thing* (an instance, a terrain patch, a scatter tile) carries its camera-relative transform in 32-bit floats, worked out once; the exact 64-bit arithmetic runs here and nowhere else. A *visible draw item* is 8 bytes: which visible thing, and which piece, patch or scattered instance of it. Two million visible scattered rocks are then 16 MB of draw items, not 128 MB of transforms. Today the exact arithmetic runs per vertex in every pass.
- When jitter is on, frustum side planes widen by half a pixel.
- The M3 has no draw-count indirect call (confirmed 2026-12-11). Each geometry kind draws once, instanced over its visible draw items.

## 4. World data and streaming

### Pages

Everything about the world that varies over the ground lives in fixed-size pages in GPU pools, found through a page table. A page kind says what a texel holds and who fills it.

| Page kind | A texel holds | Filled by | Used by |
|---|---|---|---|
| Height | A 32-bit float in memory. Two pages that share an edge hold the same value there, so edges agree exactly | Disk, then GPU refiners below the source data | Terrain grid kind, heightfield tracing, queries |
| Surface state | Snow depth, wetness, and later road and track masks | World state, the simulator, the game | **Geometry, normals, material coverage and shadows alike** |
| Shape normal and roughness | Derived on the GPU from height and snow depth. Not stored on disk | A compute pass | Resolve |
| Material layers | 4 bytes: two layer ids from the body's palette and a blend | Cooker (land cover), refiners | Terrain shading model (§8) |
| Composed material | Layer results blended ahead of time, for gentle ground and far levels | A GPU refiner | Terrain shading model (§8) |
| Sky visibility | 4 bytes: cosine-weighted sky visibility, a bent normal in two octahedral bytes, and a quality byte | A bake over height pages | Diffuse sky light (§5) |
| Scatter | 16-byte instances | Generators, cooker | Culling |

- **Why heights are 32 bits in memory.** Sixteen bits over a steep page gives normals that step by about a tenth of a degree, which is a visible 2% contour on smooth snow under a low sun. Sixteen bits is fine on disk, as a difference from the parent level.
- **Sampling falls back to the finest page that is resident.** A lookup that finds no page at the wanted level uses the nearest ancestor. Missing data therefore shows as blur, never as a hole, and no change of level has to wait for a set of pages to be complete. A per-vertex level limit, taken as the minimum across page edges, keeps neighbouring patches on the same data so their shared edge still agrees.
- **Starting page size:** 128 cells a side plus a border wide enough for the filter that reads it (one sample for height, more for anisotropic or block-compressed colour). **(lab)** Compare 64, 128 and 256 by streaming time and wasted texels.
- **Coarse levels of every kind are always resident,** inside a stated memory budget.
- Colour pages written by refiners are block-compressed on the GPU if the encode is cheaper than the memory traffic it saves **(lab)**.

### One snow depth drives everything

**First implementation, 2026-12-12.** [Shared terrain surface](../crates/terrain/README.md#shared-terrain-surface). Version 2 of the static elevation asset publishes ground and snow in the same sibling page. The cooker evaluates the displaced position before calculating the error hierarchy and bounds. The GPU pool separates position, bare height and optional snow planes. A sample costs 20 bytes decoded and 36 bytes on the compact GPU path. Elevation-only assets cost 4 and 20 bytes respectively. Both add 256 bytes of shared boundary normals per 16-quad patch. On larger bodies the exact fallback adds eight bytes per sample. Keep these sampling semantics through the migration to larger pages. These are transitional storage costs. Live edits still need conservative bounds, history invalidation and a budget for regenerating dependent pages.

The terrain grid's position function adds snow depth to height, so the silhouette, the normal, the snow coverage in the material and the cast shadow all come from the same number (the review's order item 2). What follows from that:

- **Snow is live state.** When it changes, the pages derived from it are remade in order: shape normals, then the height pyramid that rays march, then sky-visibility pages. Shadow pages under a changed caster are redrawn (§6), so sun shadows follow snow without a page chain. The lab baked sky visibility for a 41 km crop at 20 m in 58 s with 128 directions on the CPU, so these pages are a cook-time or amortised GPU job, never a per-frame one. That chain is part of the page model, with a budget.
- **Height and snow change level together,** or a seam would open between a fine height page and a coarse snow page.
- **Meshes do not move with snow.** A snow layer on a mesh is a material effect; it cannot change the mesh's silhouette. Where a cliff mesh meets the ground, snow depth tapers to zero over a short band so no step shows.

### Terrain

- **One grid mesh** per view, instanced per patch. The position function reads height and snow depth and blends towards the parent level near patch edges, so levels morph instead of popping. Last frame's blend factor is kept, so motion vectors stay right while a patch morphs.
- **Shared placement.** Use the dyadic sample address to choose a common evaluation cell, including across face boundaries and level transitions. Both sides must use the same decoded height, displacement and morph. Independent float origins produced a full-height crack on Metal. In the [precision lab](../lab/precision-spike/README.md#terrain-placement-and-shared-edges), a shared quadratic cell with integer elevation bands matched every shared edge. Test this on resident height pages with addresses derived from the vertex ID. Keep exact fixed positions as the reference. An unshifted 32-bit integer local offset is lossless when it fits, with full positions for larger patches. Never mix exact and approximate positions on one edge without proving agreement.
- **Cube-to-sphere mapping.** Keep the current tangent warp. The [mapping experiment](../lab/precision-spike/README.md#cube-to-sphere-mapping) found that COBE CSC improves cell area uniformity but increases the largest directional spacing by 13% at equal face resolution. Changing the projection would also invalidate cooked addresses. Reconsider only if a different mapping improves the worst sampling direction or measured page cost.
- **Shape that is not a heightfield** starts as a cliff mesh over a heightfield that is kept ([sketch](design/terrain-and-content.md)). The tile record says what covers the tile, with bounds and cooker statistics. Replacing a tile outright waits until the skin fails its gate.
- **Selection stays on the CPU.** It is a few hundred to a few thousand patches. Shadow and reflection views choose their own cut.
- **A page is not a draw.** One 128-cell page feeds 64 patches of today's size, so far fewer requests are in flight than today, when every 17×17 tile is its own request.

### One streaming policy

All streamed data (pages of every kind, cluster pages, texture detail) follows one policy.

- **Nothing drawn depends on a set of pages arriving together (R1).** Sampled data falls back to an ancestor, as above. Today the selector needs all four siblings to descend, the cache can evict one of them, and a still camera can upload forever under memory pressure.
- **Where a set really is all-or-nothing** (a cut through a cluster hierarchy), the whole replacement is reserved before the cut changes, and a change that cannot be afforded is declined.
- **Kinds depend on each other,** and eviction follows those edges: shape normals need height and snow; composed material needs layers and asset textures. A page is not evicted while something resident was derived from it and would have to be remade.
- **One time budget, a memory budget per pool.** Upload and generation time per frame is shared by every kind. Memory is not interchangeable between pools of different formats, so each pool has its own limit.
- **Priority is image gain per byte and per millisecond (R4),** not error alone. Gain is measured by the cooker against a denser cut: silhouette error, and change in normals and coverage, in output pixels. A material page, a shadow caster off camera and a geometry page compete on the same scale.
- **Source limits are tracked apart from error.** Today a leaf tile reports zero error whatever the spacing of its source data, which hides where refiners must take over.
- **At rest, uploads stop,** and the frame report says at what quality the scene settled.
- Requests are predicted from camera motion, not only reacted to. Hysteresis stops flicker at thresholds. When over budget the quality target falls; a layer is never dropped.
- The resolve reports what was visible and at what size. That feedback drives requests.
- Streaming work is cut into bounded pieces per frame. A frame never waits for a page.
- **Measured in every flight capture:** request-to-resident time, time to full detail after a camera jump, eviction churn, upload bytes per frame, and the return turn (look away, look back) at three memory budgets with at least two page kinds competing.

### On disk

Today a cooked region is one JSON catalog loaded whole before the first frame (138,802 entries in 24.7 MB for the Dolomites region) and one file per four tiles (34,699 files, raw floats, no compression).

- Pages are packed into a few large files with an index, compressed in a format that decodes on the host's jobs.
- Metadata is paged like the data: a coarse directory is always resident, and subtree records load with their pages (R5).
- **(lab)** Before the wide-area cook: time to first usable frame, peak host memory and read count on a representative region, for today's layout against indexed packs.
- Cooked data is checked by a tolerance and by eye, and carries its sources and licences.

### Textures for assets

- **Formats:** block-compressed, chosen per use at cook time. BC7 for colour, BC5 for normals, BC4 for single channels, BC6H for high-dynamic-range light. Full mip chains are made by the cooker. The M3 supports these (measured). ASTC is a second cook target when a machine needs it. The `gpu` crate has no compressed formats today and there is no texture import path at all.
- **The bindless table** holds asset textures. Any create or drop rebuilds the whole table (2.4 ms at 16,000 textures, measured 2026-12-10). **(lab, slice 2)** Stream texture detail without rebuilding: fixed-size pages in array textures with an indirection, or a static table beside a small streaming one.

## 5. One way to ask "what does this ray hit?"

Shadows, ambient occlusion, reflections, global illumination and the path tracer all call one interface.

**Four questions (R7).** A triangle id cannot say "half the light got through this canopy", and most callers want light, not a triangle.

| Question | Answer | Asked by |
|---|---|---|
| Closest hit | A scene reference (§3), a triangle and a position on it; or miss; or "don't know" | Path tracer, anything that shades the hit itself |
| Is the way clear? | Yes or no | Shadow rays, ambient occlusion |
| How much gets through? | A colour between nothing and everything | Shadows and bounce through canopy, grass, fog and other aggregates |
| What light comes back? | Radiance, with a confidence | Reflections, gather. Built from the three above plus the rule for lighting a hit |

- A closest hit goes into the same surface function the resolve uses (§8).
- **Every ray carries its footprint** (a cone). The surface function turns it into the derivatives that texture filtering needs, so a secondary hit reads the right mip.
- **Backends are combined, not chained.** A closest hit is the nearer of what the heightfield march and the acceleration structure each found. Only "don't know" passes a ray on: a screen-space march that leaves the view says so.
- **How a hit is lit.** Shadow maps cover only what the camera sees, so a hit off screen is lit by: sun and moon through the "is the way clear?" question, sky and bounce from the probe volume, and a cheaper form of the material function (base layers only, coarser textures). A screen-space hit returns last frame's colour instead of a surface.

| Backend | Covers | State |
|---|---|---|
| Heightfield march | Terrain and the height of vegetation cover, at any distance. A hit is a ground position, which the terrain kind turns into a grid triangle | Exact and cheap per ray, too costly per pixel (measured 2026-12-12, §13). For sparse rays (probes, the path tracer, queries) and for baking the caches below. Not a per-pixel, per-frame path |
| Hardware ray query | Meshes, cluster stand-ins, hero characters, CPU-held scatter | Works on the M3 through wgpu 31 (measured 2026-12-11, §13), with the limits below. First user: the path tracer |
| Screen-space march | Fine contact detail near the camera | With ambient occlusion |

- **Cached answers (measured in [lab/heightfield-tracing](../lab/heightfield-tracing/README.md), §13).** Because per-pixel marching is too costly, terrain light at a distance comes from pages baked by the march:
  - **Diffuse sky** reads one preintegrated sky-visibility texel and its bent normal (§4). Integrating raw horizon directions per pixel was measured at 1.2 to 1.7 ms and is rejected.
  - **Far sun shadows** are the sun's virtual shadow pages (§6): the clipmap's coarse levels cover the distance, so there is no separate far method. The current-direction horizon map built first on 2026-12-13 (levels of 2048² texels doubling from 4 m, rastered from the drawn cut and swept each frame; its measurements are in §13) and the cascade hand-off to it were removed the same day (pre-removal snapshot: commit 6462d7d). The far-shadow cost of the pages is in plan §7 X9.
  - **Bounce from sunlit terrain onto shadowed snow is not a cached constant.** It averaged 4.2% of skylight on shadowed snow (13.8% at the 95th percentile), and a constant approximation's error was as large as the signal. It comes from the indirect-light method (§6), with the march supplying visibility.
- **The march must work in body or tile coordinates.** The lab was planar, in absolute coordinates, and had to raise its step tolerance to 2 cm because smaller steps rounded away 40 km from the origin. Production terrain is radial and curvature matters at 50 to 100 km.
- **The acceleration structure is built in an anchor frame,** not the camera's. The anchor moves only when the camera has travelled a few kilometres, and rays are transformed into it. The top level is then rebuilt when instances change, not because the camera moved. Measured rebuild cost: 1.1 ms for 10,000 instances and about 6 ms for 100,000. **(lab)** How large the traced set can be once rebuilds are spread over frames.
- Alpha-tested geometry works: a shader can accept or reject a candidate hit (measured, 0.3 to 1.0 ms more per full-screen dispatch).
- **What the measurement rules out or constrains:**
  - Positions must be 32-bit floats (§3).
  - No in-place update, so deforming geometry follows the table in §3.
  - Instances are supplied from the CPU, so only CPU-held scatter can be traced (§3).
  - In 6 of 13 runs, one configuration (a million triangles, 1,000 instances) returned an image where every ray missed, with no error, until the top level was rebuilt. The cause is unknown. Any real-time use must detect this, and no effect may depend on ray query without a fallback.
  - About 79 bytes of structure per triangle, so the traced set has a memory budget of its own.
  - wgpu calls the feature experimental. Only coherent rays over one simple scene were timed; scattered rays are **not measured**.

### The path tracer

A progressive compute path tracer. It is one of the engine's two ways of rendering ([plan §2](plan.md#2-how-this-plan-works) item 7) and the ground truth for every comparison. Today it is only a capture mode in the explorer.

- **Shared with the real-time frame:** the scene, the surface function, material evaluation, and the response functions of §8.
- **Its own (R7):** light sampling, the transport loop, and how media are integrated. A mistake in the real-time light loop therefore shows up as a difference.
- **In a comparison it must trace what raster drew.** First hits may come from the visibility buffer, so silhouettes are identical; path-traced rendering traces its own and needs no raster pass. For a comparison the scene is held still: one level-of-detail cut, no streaming, wind stopped, and an acceleration structure with no size cap built from that same cut. Otherwise differences in shape would be counted as errors in light.
- **A shared function can be wrong in both images.** So the response functions keep checks that do not depend on either renderer: energy in a uniform white surround, symmetry when light and view swap, and closed-form cases. The tests that compare shaders with hand-written Rust copies are deleted only where one of those checks covers the same function.
- It reports two scores that are never mixed: **transport error** (our frame against the path tracer, same scene) and **missing reality** (either image against photographs).

## 6. Light and air

The methods, sizes, rejected alternatives and gates are in [design/lighting-and-media.md](design/lighting-and-media.md) and [design/water.md](design/water.md). This section fixes only what the core must provide.

- **Frame inputs.** Shadow maps, sky tables, probes, froxel volumes, cloud shadows, light lists and ambient occlusion are all "frame inputs": data a feature produces and any shading code may read. They are registered by name (§16).
- **A pass names the inputs it reads (R9).** Its bind group holds exactly those, and the graph takes its ordering from the same list. Today group 2 is lighting's ten fixed bindings, every lit shader must bind all ten, and the sky's own bake declares a read of the environment it is producing.
- **Shared and per-view inputs are different things.** An atmosphere's parameters are shared; sky light as seen from a camera belongs to that view. Today the sky's ambient light is taken from the first view that shares a slot. Checked by swapping the order of two cameras at different heights.
- **Sun and moon: one shadow method at every distance, virtual shadow maps** (as in Unreal Engine 5), and one shared multiplier for anything between the sun and the ground (clouds, water caustics). Chosen 2026-12-13 and now the only method; it replaced cascades, the screen-space shadow, the sun horizon map and the per-pixel rules that combined them: each hid the receiver's own facets with a tuned rule of its own, and where they met (the Säntis mound) the corner showed.
  - Per camera and shadowed light, a clipmap of levels whose texels double from millimetres outward, each a window of 128² pages around the camera. The pixels in the depth buffer request the pages their lookups read, so texel size follows pixel size at every distance; only requested pages get memory and only new or changed pages are drawn.
  - Pages are fixed to an anchor at rest with the receivers and cached across frames. Casters say where they changed (bounds on the blackboard), and a configuration change drops everything; a light turning or moving, appearing or going drops only its own maps (per-map runs of the page table). Anything a page depends on is computed in f64 and handed to the GPU as integers and small numbers, depth included, so a cached page and a freshly drawn one agree however far the anchor is. A full pool coarsens every pixel evenly.
  - A lookup compares against the flat facet the casters were drawn with, from the point lifted onto the smooth surface by the same terminator lift the path tracer uses (Hanika), so a coarse mesh's facets don't shadow each other at the terminator. Penumbrae follow blocker distance and the light's angular size; levels blend continuously.
  - State on 2026-12-13: built and the only sun and moon shadow method, for terrain and meshes. The cascades, shadow atlas, screen-space shadow and horizon map are removed (pre-removal snapshot: commit 6462d7d). Every shadowed light gets a clipmap per view (any number: virtual maps live in runtime-sized tables bounded by a page-table budget, `VirtualShadowConfig::page_table_entries`), and registration needs `CLIP_DISTANCES` and `INDIRECT_FIRST_INSTANCE`. Terrain and meshes always run a depth prepass to mark pages. The visibility the lit shader uses is the page lookup times the material's own micro-relief visibility. Not built: the shared multiplier for clouds and water caustics, contact shadows, and shadow pages for casters other than terrain and meshes (`crates/lighting/README.md`; plan §7 X9). Measured in the slice capture log.
- **Light kinds** are entries in a registry (§16): each supplies "how much light arrives at this point" and "pick a point on me". Sun, sphere, spot, rectangle, glowing mesh. All are in physical units, as the sun is today.
- **Local lights:** light table in the scene, lists per screen cluster. Area lights must light every material layer. Design set 2026-12-13, being built:
  - **Kinds and units.** Sphere (a point is radius 0), spot (a sphere with a smooth cone, inner and outer half-angles), rectangle (one-sided, width × height). Sphere and spot give luminous intensity in candela; a rectangle gives luminance in cd/m²; any of them may give luminous power in lumens instead, converted once on the CPU. Each is placed in a space like any instance and moves with it.
  - **Range** is a culling bound, not a look: by default where the light's peak illuminance falls to 10⁻³ lx (starlight), with one smooth window, (1 − (d/range)⁴)², shared by the raster path and the path tracer so they agree.
  - **Records.** One record per (view, light) of 96 bytes: directional records first, then local ones, whose position is the light's centre relative to the view's camera, computed in f64. A view's range says how many of each.
  - **Arrival.** One shader module holds, per kind, "light arriving here" and "pick a point on me". Raster direct light and the path tracer both call it. The path tracer samples a light per bounce (next-event estimation, chosen by estimated contribution) and a point on it by solid angle. Lights are invisible to rays in both, since a visible emitter is a glowing mesh.
  - **Every layer.** Point and sphere lights evaluate the layered response at the light's direction, with the sphere's size widening each specular lobe. Rectangle lights integrate the polygon over each lobe of the lobe list (§8): exactly for the cosine lobes, and through linearly transformed cosines for the GGX lobes. One integral then serves the coat, the base and both environment layers.
  - **Lists.** A compute pass bins each view's local records into froxels (screen tiles × exponential depth slices). The lit shader reads its froxel's list from one buffer.
  - **Shadows.** Virtual shadow maps generalise from "a clipmap" to "virtual maps, each a projection and a chain of levels":
    - A sun clipmap level is an orthographic map whose window slides.
    - A spot light is one perspective face, or the faces of a cube when its cone is wider than 90°. A point light is six faces; a rectangle is the five faces in front of it.
    - Faces have a fixed grid, 128² pages at level 0 halving per level. Pixels request pages as for the sun, so a face nobody sees costs nothing.
    - Map descriptors live in a storage buffer, so the number of maps is set by a table-size budget, not a constant.
    - Penumbrae come from the light's size, (d_receiver − d_blocker) / d_blocker × size, in the same filter as the sun.
    - A light's pages are fixed to its own space and cached. A moved light or caster invalidates them through the same moved-space mechanism as the sun.
    - State on 2026-12-13: built for spot, sphere and rectangle lights, on mesh scenes (`crates/mesh/tests/local_shadows.rs`, against the path tracer); not run on terrain or in the explorer. Two measured departures from the sketch above: a face reaches about 10% past its cube edge so a filter near the edge stays in its own face, and a face softens penumbrae only up to 9% of the distance along its axis (6% at a cube edge). A light moving inside its own space, or appearing or going, redraws only its own faces (per-map cache runs). Local lights in fog are not shadowed.
  - **Not in this step:** light from local lights in fog (needs the froxel medium), glowing meshes as lights, and stochastic light selection for hundreds of shadowed lights (§17).
- **Indirect light:** an irradiance probe volume fed by the tracing interface is the baseline. Per-pixel gathering and radiance cascades are challengers, decided on forest and alley captures. **(lab)**
- **Media are described once.** A medium is one function: "at this point, how dense, what colour, how does it scatter". The path tracer samples that function directly. Real-time code needs to know more, so a medium also declares its class: density that depends on height only can go into sky tables; anything else goes through the froxel volume or the cloud marcher. Atmosphere, haze layers, fog and clouds are media. Today the atmosphere's maths is written for the table bake only.
- **Media outputs stay apart (R11):** how much of the background survives, and how much light the air adds. Any pass can look both up at a depth. Opaque pixels get them in the sky-and-air pass, transparent fragments at their own depth (§2).

Known gaps in today's lighting code that slice 1 touches: indirect light ignores the snow layer's own surface reflection; the snow layer has no grain size, forward scattering or surface normals of its own; only directional lights exist.

## 7. Temporal core

Built once, used by anti-aliasing, upscaling, and every effect that accumulates over frames.

- Sub-pixel jitter per frame. Motion vectors for every opaque pixel, written by the resolve. Terrain already writes camera and body motion today.
- **A history is valid only if its writer ran last frame for this view (R3).** The graph records the successful writing frame separately from the last declaration. A disabled pass or abandoned frame invalidates the next read. The graph test verifies the value in the texture on re-entry.
- **Motion is not the only reason to reject history (R3).** When a finer page arrives, the ground changes under a still camera with zero motion. History is rejected per pixel when depth disagrees or the **stable id** changed. The stable id (§2) comes from the thing's lasting identity, not from this frame's visible list, whose order changes every frame. Morphing (§4) spreads a level change over frames so there is little to reject. Checked with a still camera through a page swap, and with a slow pan.
- **The upscaler interface carries masks.** MetalFX and FSR accept no per-pixel history rejection, only a reactive mask and a transparency mask. Both are targets the frame writes.
- **Water writes depth and motion** to a post-opaque copy (§2), or a lake filling half the screen would smear under any temporal upscaler.
- **Exposure.** Histories store pre-exposed values and are rescaled by the ratio of this frame's exposure to the last. A camera cut, teleport or mode change resets history explicitly.
- Each view owns its history. **(lab)** A port of FSR against MetalFX through a native path.
- Dynamic resolution: the render size may change per frame; today it is fixed to the output size.
- **Reproducible captures** use fixed seeds, a history reset and a stated number of accumulated frames. Bit-exact output is not a goal.
- Measured on camera-path captures: time for indirect light to settle after a cut, and shimmer on foliage and ridgelines.

## 8. Shaders and materials

### Three functions, written once

| Function | Turns | Into | Today |
|---|---|---|---|
| **Surface** | A scene reference, a triangle and a point on it (from the resolve, a forward fragment or a ray hit), with its footprint | Surface inputs: position, exact face normal, shading normal, tangent, UVs with derivatives, colour, material | Each drawing shader builds this itself. `mesh` passes the shading normal where the face normal belongs (R6) |
| **Material** | Surface inputs and the material's parameters, at full or reduced quality | The **layer stack**: base, thin film, coat, two environment layers, fuzz, emission. 100 values since the environment layers gained a normal, scattering and forward strength (2026-12-12) | `openpbr_evaluate` and `evaluate_terrain`, each called from one fixed place |
| **Response** | The layer stack and directions | Reflected light, and the answers below | `layered_reflection`, and a six-part query for indirect light |

The resolve, the forward transparent pass, ray hits and the path tracer all call the same three. None of them knows whether the surface point came from a visibility buffer, a fragment or a ray.

### What a response must answer

High-quality integration needs more than "light from direction L". Today only the first exists; the GGX sampling routine was explicitly left out of the port.

| Entry | Question | Needed by |
|---|---|---|
| Evaluate | How much light from this direction reaches the eye? | Direct light (today) |
| Sample | Give me a likely direction to look for light. Returns the direction, its weight, its probability, and what kind of bounce it was (mirror-sharp or not, reflected or passed through) | Path tracer, traced reflections, any gather |
| Probability | How likely was that direction? | Combining light sampling with direction sampling |
| Lobes | List your lobes from this view: each one's frame, roughness, anisotropy and total reflectance | Surface buffer, looked-up sky and probe light, area lights, denoiser guides |
| Interior | What is inside: refractive index, absorption, scattering | Water, glass, snow and skin in the path tracer; the subsurface pass |

- **The lobe list is what keeps the resolve general.** The code that applies looked-up light, fills the surface buffer and integrates area lights loops over lobes. It does not know the layer stack's fields. Without it, a second kind of response would mean editing the resolve.
- Media have the matching pair for scattering in air (§6).

### Shading models

A shading model is a parameter layout and one material function that fills the layer stack. It registers itself (§16); the resolve finds it through the material's header. Today there is no model id: `mesh` is wired to one function and terrain to another.

| Model | Fills the stack from | First needed |
|---|---|---|
| Layered | OpenPBR parameters and textures | Slice 1 (fixtures), slice 2 |
| Terrain | Layer pages and the body's palette (below) | Slice 1 |
| Foliage | Thin, two-sided, light passing through | Slice 2 |
| Water | A see-through body with depth | Slice 5 |
| Unlit, and a game's own | | When asked for |

There is no node-graph editor, and the layer stack stays bounded.

### How a material is stored

| Part | Holds | Bytes |
|---|---|---|
| Header | Model id, feature bits, alpha mode and cutoff, parameter offset and length | 16 |
| Core block (layered model) | Base colour and weight, metalness, roughness, specular weight and index, emission, normal scale; texture slots for base colour, normal, occlusion-roughness-metal, emission | About 64 |
| Optional blocks, present when their feature bit is set | Coat (with its own normal map), fuzz, thin film, subsurface (colour, radius, profile, thickness map), transmission, anisotropy, height map, a detail texture set with its own tiling | 8 to 24 each |

- A **texture slot** is 8 bytes: a texture index, a sampler, which UV set, and a UV transform index. So each texture can have its own sampler and tiling. Today a material has four slots, one sampler and one transform for all of them, and no occlusion or height input.
- The point of variable size is **room to grow**, not bytes saved: a model can have any parameters, and a material can have any number of textures. Today's fixed 192-byte record allows one model and four textures.
- Which format a colour texture uses is the cooker's job and is recorded with the texture. Today nothing checks that a colour map is in an sRGB format.

### Environment layers come from the world

Snow, wetness, frost, dust and moss are layers that the world puts on a surface, not properties an artist paints into each material.

- The resolve applies them after the material function, from surface-state pages (§4), the instance's parameters, and the surface's slope and facing.
- So the same snowfall covers the terrain, the boulder on it and the roof beside it. A material can mask a layer out (under an overhang, indoors).
- Today the stack has two slots and a snow implementation, and no material ever sets them.

### Terrain model

- A body has a **palette** of up to 256 layers. A layer is a layered-model material plus a tiling scale, a projection and a height-blend contrast. Layer pages hold two layer ids and a blend per texel.
- **The base path evaluates layers per pixel:** the two strongest layers, triplanar projection on steep ground, stochastic tiling, detail normals. Steep rock is the subject of slice 1, and a texture laid out over a heightfield stretches on it, so this path has to carry the hero view.
- **Composed-material pages are an optimisation** for gentle ground and for far levels, where they are mips with normal variance folded into roughness. They hold more than colour, normal and roughness when a layer needs it (a class id and a few stack parameters), or coats and fuzz in the palette would be lost.
- **A slope rule** sends steep pixels to the per-pixel path whatever their distance.
- Snow depth does not average linearly and keeps its own distribution ([sketch](design/materials.md)).
- **(lab)** Whether composed pages earn their place at all: texel density, the slope and distance at which per-pixel evaluation takes over, by per-pass time and by eye.

### Cost and correctness

- **Cost follows the material.** Values that depend only on the view are computed once per pixel, before the light loop. The resolve starts as one shader that branches on feature bits. It is split into a few classes by layers present only if per-pass time shows the branches cost; the number of classes is then capped and reported at start-up.
- **Known errors in today's layer maths** are tracked in [plan.md §7](plan.md#7-register-every-known-problem-and-where-it-is-handled): energy lost at zero specular weight, anisotropic compensation, thin-film colour, transmission that reflects nothing.
- **Reference set.** The OpenPBR example materials are rendered by the real-time path and the path tracer. The differences are the material regression measure, beside the independent checks of §5.

## 9. GPU layer and plumbing

- **Bind groups by lifetime.** Group 0: asset textures and samplers (as today). Group 1: scene tables and page pools. Group 2: the view, and the frame inputs this pass named (§6). Group 3: the pass's own. That fits today's limit of one bindless group plus three. The M3 allows only 29 buffers per stage with acceleration structures counted among them (measured), so scene tables share a few large buffers.
- **Passes replace phases.** A pass declares what it reads and writes, by name, and the graph orders passes from that. Adjacent passes on the same targets merge into one render pass. A feature places a pass relative to a named point when order matters beyond data flow. Today order is twelve fixed phases, then the order features were added in, and the explorer has a comment saying lighting must be added first.
- **Named frame inputs replace the typed blackboard.** Today a feature reads another's data by its Rust type and fails at run time with a message if that feature is absent.
- **Generated glue.** Each registry (§16) produces one small shader module at start-up: a `switch` over the registered ids that calls the registered functions. The composer already accepts text built at run time; nothing uses that yet. Composed shaders are cached on disk. **(lab)** With every planned shading model stubbed at a realistic size: Metal compile time, shader size, and resolve time when a 100-value struct passes through generated calls.
- **Generated readers.** The same build step writes the shader functions that read each scene record from the shared buffers (§3).
- **Required features and limits are published** as one list. The renderer asks for more than wgpu's defaults (colour attachment bytes per sample, binding array sizes, ray query), and a host that supplies its own device must meet it.
- **Graph.** Per-mip lifetimes for pyramids and bloom chains. Unused targets alias memory. The compiled graph is reused while its structure is unchanged, as today.
- **Pipelines.** All are declared at registration and compiled on host jobs before the first frame. A quality change compiles first and switches at a frame boundary. The count of pipelines created after warm-up is reported and must be zero. Today creation is already at registration only, but on the calling thread.
- **`gpu` grows by first use:** block-compressed formats, signed-normalised formats, stencil, depth bias, ray query, separate blend factors and dual-source blending (slice 5), clip distances, mesh shaders (present on the M3; no user yet), async readback. There is no pipeline cache on Metal through wgpu, so start-up compiles every pipeline unless Metal's own cache helps **(lab)**. Resource creation stops blocking on an error check per call in release builds.
- **Per-pass GPU time (R2).** The M3 reports no timestamps inside passes. Explorer drains whole submissions by frame and repeats the last pose with one submission per pass. Each pass has a frame and ordinal. Incomplete timed replays fail. The second run includes extra submission costs.
- **Not built until someone needs it:** a second GPU queue, multisampling, sparse textures, variable-rate shading, a fallback for hardware without bindless.

## 10. The CPU side of a frame

Measured 2026-12-11 at the old valley view: a settled frame takes 2.1 to 2.9 ms on the calling thread and makes about 385 heap allocations. A frame that streams takes up to 64 ms. See §13.

- **Target:** under 3 ms on the calling thread with a full scene, no heap allocation in a settled frame, and streaming frames inside the same budget. A game needs the rest of the frame.
- The scene is retained. A frame does work in proportion to changes and to what is visible.
- Recording is single-threaded and costs 0.4 to 0.5 ms today. It stays that way unless a later measurement shows otherwise.
- The renderer starts no threads. Streaming, decoding and cooking run on the host's jobs.

## 11. Evidence

Built early because every later step leans on it.

- **Captures:** fixed views and camera paths, with settings, timings and streaming measures beside each image.
- **Two scores, kept apart:** transport error against the path tracer at the same view, with a perceptual difference measure; and missing reality against photographs, by element and by blind test ([plan §6](plan.md#6-what-done-means-for-a-slice)). The scene is of the same kind as the photograph, not a copy of it.
- **A second, untuned view and sun angle (R12),** a slow pan and a turn. A still panorama can pass while the first turn fails. Clips are reviewed at playback speed.
- **Per-pass times** by frame and pass instance (§9), CPU time by stage, allocations per settled frame, pipelines created after warm-up. The worst frame is kept with its neighbours.
- **Frame report** lists anything the frame degraded and why (a lowered quality target, a declined split, a skipped pass).
- **Debug views and toggles:** force a level of detail, override a material, switch a single feature off.
- **Hitch measures:** cold and warm 99th-percentile frame, worst frame, time to first usable image, the return turn.
- Reference captures are kept per backend and are replaced only with a stated reason.
- `./check.sh` runs the captures and fails on a blown frame budget. Today that gate is coarse: it reads the median GPU time of a run that includes streaming frames.

## 12. What a game touches

Needed by the game prototype; nothing here shapes slice 1.

- **Embedding:** the host owns the window, loop, threads, memory, files, time, logging and crash reports. No entity system is imposed. Game-specific code stays out of the core. Quality tiers are settings on one pipeline, not separate pipelines.
- **Extending:** a game adds its own shading model, pass or geometry kind through the same registries the built-in features use (§16).
- **Lifecycle:** resize, suspend and resume, display change, device loss and recovery.
- **Interface drawing:** the host's interface goes in the overlay pass.
- **Quality settings** changeable at run time without a hitch.
- **Queries:** height, normal, material and ray casts against the finest terrain level regardless of what is drawn. Picking through the visibility buffer.
- **Collision with generated detail is not solved.** Terrain below the source data exists only on the GPU, and a readback arrives frames late. Two candidates, to be chosen with the game prototype: a ring of terrain around the player read back continuously, or CPU copies of the refiners (allowed by the working rules, since CPU code would need them at run time). Scatter that a game collides with is CPU-held already (§3).
- **Characters:** skinning, morph targets and attachments from host-supplied poses into the deformed-vertex buffer.
- **Edits:** a provider's output is regenerated, never stored; only the player's edits persist.
- **Cameras:** perspective today. Orthographic comes with the first view that needs it.

## 13. Measurements this design rests on

Results are filled in as they arrive. Each has a lab or capture behind it.

| Question | Result |
|---|---|
| Hardware ray query on the M3 through wgpu 31 | Measured 2026-12-11 in [lab/rayquery-spike](../lab/rayquery-spike/README.md). It works: 2,000 sampled rays matched a CPU reference with no hit or miss disagreements. Wall-clock medians, coherent rays, one simple scene: 1920×1080 primary rays 1.4 to 2.4 ms; one shadow ray per pixel 1.6 to 2.9 ms; bottom-level build about 10 ms per million triangles; top-level build 1.1 ms at 10,000 instances and about 6 ms at 100,000. About 79 bytes per triangle. Shader-side candidate rejection works. Problems: an intermittent all-miss image with no error; no in-place update; float positions only; no structure arrays |
| GPU limits on the M3 | Measured 2026-12-11, same lab. 8 bind groups; 96 sampled textures, 32 storage textures and 29 buffers per stage; binding arrays to 1,000,000 elements. Present: BC and ASTC compression, dual-source blending, mesh shaders, first-instance indirect draws. Absent: draw-count indirect, timestamps inside passes, pipeline cache, conservative rasterisation |
| Where today's GPU frame goes, per pass | Measured 2026-12-11, old valley view, 1080p, settled, one submission per pass. Forward terrain 1.81 ms (768 patches, 393,000 triangles; 1.23 ms at 720p, so less than half of it scales with pixels). Sky composite 0.37 ms. Aerial volume 0.20 ms (64×64×64 cells, 32 steps each). Shadow cascades 0.06 ms each, four per frame. Every other pass under 0.01 ms. Whole frame in one submission: 2.77 ms. The second review found faults in how this mode sums and labels (R2), so treat the per-pass split as approximate |
| Where today's CPU frame goes | The old valley profile attributed 39% of calling-thread samples to hashing. After the terrain changes, two summit turns cost 0.61 and 0.62 ms median CPU preparation, down from 1.37 and 1.48 ms. A pre-change allocation trace found wgpu in 338 of 340 stacks. See the [capture log](plans/snow-panorama.md#capture-log). |
| What streaming costs | In two 1080p summit runs, frames staging meshes took at most 7.36 ms CPU and 3.90 ms GPU. The worst CPU frame waited for the first submission, which had no detail upload. The initial Metal interval remains unexplained. |
| Whole lit frame: visibility buffer against forward, on the snow patch and on a dense scene (§2) | Not started |
| Whether a two-lobe surface buffer is enough for passes after the resolve (§2) | Not started |
| Indexed geometry and packed frame (§3) | [Grid and shading experiment](../lab/precision-spike/README.md#indexed-geometry-and-packed-shading-frames), 2026-12-12, M3 Max Metal, 1080p. At 1.18M triangles the shared indexed grid took 0.357–0.370 ms median against 0.523–0.573 ms for packed unindexed pieces. All six paths matched fragment depth, coverage and vertex tags. Peak synthetic shading error was one RGB8 code. Mesh shaders and the material reference set remain open. |
| Patch-local vertices and seam cracks, on smooth snow in grazing light (§4) | 2026-12-12, [precision lab](../lab/precision-spike/README.md#terrain-placement-and-shared-edges), M3 Max. Float offsets disagreed in 97,648 of 119,880 observations and left 4,967 uncovered pixels in magnified views. Shared split-elevation grid had zero mismatches and zero uncovered pixels, maximum position error 0.173 mm in a separate sample. Production cost and morphs are untested. |
| Cube-to-sphere mapping (§4) | 2026-12-12, [precision lab](../lab/precision-spike/README.md#cube-to-sphere-mapping), 512² cells on one face. Max/min area 1.412 tangent vs 1.214 COBE CSC. Worst spacing relative to square root of mean area 1.252 vs 1.415. Retain tangent. |
| Heightfield tracing exactness and cost (§5) | 2026-12-12, [lab/heightfield-tracing](../lab/heightfield-tracing/README.md), M3 Max, planar 4096² crop of Rosengarten at 10 m. The hierarchical exact tracer matched the leaf-by-leaf reference on 2,000 rays with no disagreements, at about 1.6 µs per ray on the CPU against 102 µs. On the GPU at 1920×1080, a march for every pixel took 7.99 ms median for closest hit and 8.28 ms for visibility: ruled out as a per-frame path |
| Preintegrated sky visibility (§4, §5) | Same lab. A 20 m RGBA8 cache baked with 256 directions: cosine error 0.0035 mean. Rendered against a direct 128-direction image: combined display error 0.00064 mean, 0.0026 at the 95th percentile. Marginal GPU cost of the lookup about 0.02 ms. One static crop; paging, receiver bias at finer detail and a held-out view are untested |
| Far sun shadows from a cached horizon (§5) | Same lab. Refining near horizon edges with a direct march, 20 m cache, idealised 1 km cascade hand-off: 0.62 ms median for 3,902 rays in the camera view, against a 0.17 ms floor for an empty dispatch of the same shape and a 0.3 ms budget. Over budget before lookup, classification and compaction costs. Superseded by the current-direction map below |
| Far sun shadows from a current-direction horizon map (§5) | 2026-12-13, explorer, M3 Max at 1920×1080 under a load average of 80–160, Säntis closeup and winter views, sun only against `--path-direct` at 256 paths per pixel. Pixels off by more than 0.15 display luminance in the far band of the closeup: 2.46% with cascades and the screen-space shadow, 0.51% with the map; whole image 0.37% → 0.12% (closeup), 0.55% → 0.08% (winter). Reading the threshold at the receiver (no reach) left 1.30%; finer 2 m texels made it worse (1.87%). Rosengarten summit panorama with the default 1 km cascades: 7.29% → 0.02%. Horizon raster 0.2–0.5 ms and sweep 0.34–0.54 ms median a frame; the screen-space shadow, skipped where the map shades alone, fell from 1.1 ms to 0.07–0.3 ms in the winter view. The map, the cascades and the screen-space shadow were all removed later the same day |
| Terrain bounce onto shadowed snow (§5, §6) | Same lab, 512 points, 32 directions. On sun-shadowed snow (33 points) one bounce was 286 nits mean, 4.2% of skylight mean, 13.8% at the 95th percentile. A constant approximation erred by 309 nits mean, as large as the signal |
| Valley fog volume against a fine-step reference (§6) | `lab/valley-fog` is running. It has no written question or answer yet |
| Where a dense terrain pass goes with procedural materials (§2, §8) | 2026-12-12, ledge view, 975,000 triangles at 1080p, M3 Max, heavily loaded machine ([slice log](plans/snow-panorama.md#capture-log)). Terrain pass 12–14 ms: rasterisation under 0.5 ms, lighting about 1.9 ms once per pixel, snow and limestone about 4.7 ms once per pixel (estimated from large-triangle runs), and about 5 ms more because small triangles shade in 2×2 blocks. A visibility buffer addresses the last part only; the material needs its own work. CPU preparation grows with the patch count, to 3.6–6.9 ms at 7,614 draws |
| Page size; pack files and paged metadata against today's layout (§4) | Not started |
| Return turn at three memory budgets (§4, R1) | Full sibling reservations stop upload churn on the current mesh path. Narrow patch indices reclaim 1,920,000 bytes on the 16-quad grid. Settled errors at 24, 12 and 6 MiB are 10.55, 17.21 and 80.91 px. Repeat on competing page kinds. |
| Generated dispatch with every planned model stubbed: compile time, shader size, resolve time (§9) | Not started |
| Scattered rays through ray query; traced-set size with an anchored structure (§5) | Not started |
| Whether composed-material pages earn their place (§8) | Not started |
| Depth of field before or after a combined upscaler (§2) | Not started |
| Block compression of refiner output on the GPU (§4) | Not started |
| Working colour space: one bounce case computed spectrally offline, against both spaces (§15) | Not started |

## 14. How the parts arrive

The order is in [plan.md](plan.md) and the slice plans. The rules:

- A part is built in the slice that first needs it, with that slice's scene as its first user.
- Every step moves the picture or a measured number.
- The measurements in §13 that a part depends on come before the part.
- A registry counts as proven when its second user arrives without an edit to the core.

## 15. Colour, units and the camera

- **Units are physical throughout,** as today: illuminance for the sun, luminance for emission, exposure from a camera's settings. Auto-exposure is a metering step that picks those settings; it does not rescale the scene.
- **One working colour space, defined in one place.** Texture decode, light colours, sky coefficients and the display stage all take it from there. Today it is linear Rec.709, stated in comments and assumed everywhere.
- **Direction: move the working space to ACEScg** when the display stage is rebuilt (slice 1 step 11), before any look is tuned. Reasons:
  - Colours outside Rec.709 exist in these scenes: sunset skies, sodium and neon light, deep foliage greens.
  - Light that bounces several times is closer to a spectral result when multiplied in wider primaries.
  - It costs one 3×3 matrix after a colour texture sample and a refit of the sky's coefficients now. Later it would shift every tuned value in the project.
  - This is the one place in this document where the reason is outside evidence, not our own measurement. A side-by-side cannot settle it, because our path tracer is three-channel too. **(lab)** One case computed spectrally offline (leaf and snow reflectance under daylight, a few bounces), compared with the same case in each space.
  - With a wide working space the display stage must say how out-of-range colours are brought into the display's range, and composed colour pages (§4) must be stored in an encoding that holds them.
- **The display stage is a camera, not a neutral curve.** A photograph has been through a lens, a sensor response and sharpening; to sit beside one, our image must too. The stage is: exposure, white balance, a filmic response with highlight roll-off, then sharpening. Today the default is a transform made for accurate product colours, which keeps highlights flatter than any camera.
- The response curve is chosen beside the photographs and recorded in every capture.
- **Wide-gamut and high-dynamic-range output** is another display transform on the same scene-referred image. Not built until a slice needs it; nothing upstream has to change for it.
- **Not designed:** spectral rendering. The sky is computed in three channels.

## 16. Modules and extension points

### The rule

A core crate never names a feature. A feature never imports another feature's shader module by path or reads another feature's Rust type. Everything crosses through a registry.

Today: `mesh` and `terrain` import lighting's shader modules by path and rebuild lighting's bind-group layout themselves; lighting is hard-wired to the layered model; cross-feature data is found by Rust type.

### An extension point is not a registry until it has a second user

An abstraction with one user is a guess. Each row below starts as a plain module with a clear boundary. It becomes a registry, with generated dispatch (§9), in the slice where its second user arrives.

| Extension point | A registrant supplies | Read by | First user | Becomes a registry |
|---|---|---|---|---|
| Geometry kind | Three shader functions (§3); bounds; trace source | Visibility, shadows, resolve, tracing | Terrain grid | Slice 1, with the mesh kind |
| Shading model | Parameter layout; one material function | Resolve, transparent pass, ray hits, path tracer | Terrain | Slice 1, with the layered model |
| Frame input | A name, its resources, shared or per-view, and an accessor module | Any pass that names it | Sun shadows | Slice 1, with sky tables |
| Pass | Reads, writes, and optional placement | Graph | Every feature | Slice 1 |
| Page kind and provider | What a texel holds; who fills it, on the CPU or GPU | Page pools, streaming policy | Height from disk | Slice 1, with the first GPU refiner |
| Trace backend | The questions of §5 over what it covers | Tracing interface | Heightfield march | Slice 1, with ray query in the path tracer |
| Deformer | Offset from rest position, parameters and time (§3) | Every geometry kind | Wind | Slice 2, when a second deformer or kind uses it |
| Scatter generator | Instances for a tile from its seed and fields, on the CPU or GPU | Scatter pages | Trees | Slice 2 or 3 |
| Aggregate provider | What a layer looks like from far away: coverage, colour, height | Terrain shading, far shadows | Forest | Slice 2 or 3 |
| Surface-state writer | Changes to snow, wetness, tracks | Surface-state pages | Simulator snow | With the second writer (the game's tracks) |
| Environment layer | One function that alters the layer stack from world state | Resolve | Snow | Slice 3 or 7, with wetness |
| Medium | Density, colour and scattering at a point, and a declared class: depends on height only, or a full volume | Sky tables, froxels, cloud marcher, path tracer | Atmosphere | Slice 2, with fog |
| Light kind | Arriving light at a point; a sampled point on the light | Direct light, path tracer | Sun | Slice 7, with sphere and rectangle lights |
| Response | The five entries of §8 | Every integrator | Layered stack | When a second response has a slice. The foliage sheet is a candidate; hair comes with characters |
| Decal kind | How it alters material inputs | Resolve | | Slice 5, or when the game needs one |
| Upscaler | Temporal resolve and upscale (§7) | Post chain | Built-in | With MetalFX or FSR |
| Display transform | The camera response (§15) | Display stage | Built-in | With a second output (HDR) |

- **Area lights are a product, not a row.** A rectangle light on a coated surface needs the light's shape and each lobe of the response together. The lobe list (§8) is what lets one integral serve every response.
- A medium's class matters because real-time code cannot treat all media alike: sky tables only work for density that depends on height, and clouds need their own marcher.

### What you touch to add something

| To add | You write | You do not touch |
|---|---|---|
| A new look within the layered model | Data | Any code |
| A shading model (a game's ice, a stylised model) | One shader file, one parameter struct, one registration | Resolve, lighting, tracing, path tracer |
| A geometry kind (hair curves, a voxel surface) | Three shader functions, a Rust feature, a cooker | Resolve, culling, materials, lighting |
| Vertex animation of the game's own | One deformer | Any geometry kind |
| A global illumination method | Passes that write the indirect-light targets | Materials, resolve, other light features |
| An upscaler | One stage | Anything else |
| A light shape | Two functions | Materials, resolve |
| An environment layer (ash, pollen) | One function and a surface-state channel | Materials |
| A new response (hair) | The five entries of §8 | Resolve and integrators, **if** the lobe list holds up. This is the costly one and the least proven: no second response has a slice yet |

### What is not cheap to change

Said plainly, so nobody is surprised later: the layer stack's shape; the page model; the exact-position format; reversed depth with an infinite far plane; the working colour space once looks are tuned. Each is single-sourced so a change is mechanical, but it touches data, not only code.

### Crates

| Level | Crates | Change from today |
|---|---|---|
| 0 | `host`, `precision`, `determinism`, `lod`, `shaders` | `shaders` gains the response entries and the medium functions |
| 1 | `gpu` | Grows by first use (§9) |
| 2 | `graph`, **`scene`** (tables, change queue, handles, geometry pool), **`pages`** (pools, page table, streaming policy, provider interface) | Two new crates. `scene` takes over the per-feature tables in `mesh`; `pages` takes over the streaming in `terrain` |
| 3 | `render-core` (renderer, registries, views, histories), `material` (models, material table, textures), `lighting` (light kinds, shadows, indirect), `cull`, **`trace`** (tracing interface, path tracer) | `render-core` loses the fixed phase list and fixed targets. `lighting` stops owning a bind group |
| 4 | `terrain`, `mesh` (mesh and cluster kinds, import), `sky`, `post`, and later `media`, `water`, `vegetation`, `skinning` | The explorer's private fixture path is removed; fixtures go through `mesh` |

A new crate arrives with its first user, not before.

## 17. Against the quality ceiling

For each thing a top-tier image needs: what it asks of the foundation, and whether the foundation has it.

| Needs | Asks of the foundation | Provided by | State |
|---|---|---|---|
| Geometry denser than pixels | Clusters with a hierarchy, streamed; one shading per pixel | Cluster kind, visibility buffer, streaming policy | Designed. Software raster for the smallest triangles is a slice 6 question |
| Sharp shadows at every range | Many shadow views culled cheaply, or traced shadow rays; far terrain shadows | Culling for all views at once; tracing interface; virtual shadow maps (§6) | Sun and moon shadows from terrain and meshes: built (plan §7 X9). Traced shadow rays and other lights' shadows: designed |
| Many shadowed lights | A sampled light table; a history of chosen lights per pixel; "is the way clear?" rays | Light kinds with sampling; temporal core; tracing; the sample and probability entries | Designed in outline. Not needed before slice 7 |
| Bounce light with colour, moving | Rays into the scene returning lit surfaces; denoising inputs | The "what light comes back" question; the lobe list; light stored apart from surface colour, direct apart from indirect; motion; histories | Designed. Method chosen at the end of slice 2. Scattered-ray cost is not measured |
| Reflections of what is off screen | Material evaluation at a ray hit with correct filtering | Ray footprints; the three functions | Designed |
| Layered materials: coats, sheen, thin film, skin, leaves | Full stack at lighting time; separate diffuse for scattering | Visibility buffer; response entries; subsurface pass | Stack built. Sampling, subsurface and transmission not built |
| Fog, clouds, shafts that agree with the reference | One description of air for both renderers | Media registry | Designed. Today only the atmosphere exists, for the table bake |
| Water | Refraction through its own medium; reflections; caustics | Air-free opaque radiance; tracing; shared sun multiplier | Designed ([sketch](design/water.md)) |
| A believable camera | Lens blur, glare, exposure, response, sharpening | Lens and display stages | Designed. Only a tone curve exists |
| Stable fine detail in motion | Jitter, motion, history rules, upscaling | Temporal core | Designed. None built |
| Terrain detail from orbit to boot print | Pages refined on the GPU below source data; one snow depth for shape and shade | Page kinds and refiners | Designed |
| Knowing the picture is right | A reference that shares the scene but not the shortcuts | Path tracer with its own transport | Designed. Ray query measured working |

**Not covered by this design,** and needed for some top-tier images: hair and fur (a curve kind and a fibre response, to be designed with characters); spectral rendering; clouds you can fly through; fine displacement on meshes; snow that changes the silhouette of a mesh; large-scale destruction (no in-place refit); collision with GPU-generated terrain detail (§12); frame generation. None has a slice yet. As far as we can tell none is blocked by anything above, but that has not been tested by building one.
