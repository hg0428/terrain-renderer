# Renderer — Foundations

Status: **design, 2026-12-11, second pass.** This is the one design for the core: how geometry, the scene, materials, world data, the frame, lighting, colour and streaming are structured, and where the module boundaries are. [plan.md](plan.md) says when each part is built. [architecture.md](architecture.md) says what the code is today.

- Nothing here is built unless it says "today".
- **(lab)** marks a choice that a named measurement decides. Until that measurement exists it is a direction.
- Numbers are starting estimates unless they carry a date and "measured".
- A part that no reference scene needs is cut. A part whose measurement fails is redesigned.
- This is a plan, not a promise. It changes when a measurement or a slice says so, and the change is written here.
- The second pass takes up the findings R1 to R12 of the [second review](plan.md#second-review-2026-12-11). Each is named where it lands.

## 1. What the scenes need

Every foundation part below exists because of a row in this table. The slices are in [plan.md §5](plan.md#5-slices).

| Need | Scenes that need it | Foundation part |
|---|---|---|
| Land to a 200 km horizon, with detail under your feet | All outdoor scenes | Terrain in GPU pages (§4) |
| Millions of small things: trees, grass, flowers, rocks, leaves | Slices 2, 3, 4, 6 | One GPU scene (§3); visibility buffer (§2); content generated on the GPU (§4) |
| Dense hand-sized detail: bark, moss, mushrooms, cobbles | Slices 6, 7 | Cluster geometry through the same visibility buffer (§2, §3) |
| Shape that isn't a heightfield: cliffs, overhangs, buildings | Slices 4, 5, 7 | Meshes in the same scene, replacing terrain tiles (§4) |
| Sun shadows from a grass blade to a ridge 100 km away | All daylight scenes | One tracing interface (§5); shadow maps near (§6) |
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
| 1 | Three shared shader functions: surface at a point, material evaluation, light response (§8) | Raster, transparent surfaces, ray hits and the path tracer cannot drift apart. They work the same from a forward pass or from a visibility buffer | The path tracer agreeing with the real-time frame on the material reference set (§8) |
| 2 | A visibility buffer for opaque geometry (§2) | Each pixel shaded once; a handful of raster pipelines; one surface function for raster and rays | A whole-frame benchmark against the forward path (§2). Forward stays working until it loses |
| 3 | One GPU scene whose geometry is hidden behind "vertex N" functions (§3) | Culling, tracing and shading written once; vertex encodings can change without touching them | Decode cost and precision labs (§13) |
| 4 | World data in fixed-size pages with one streaming policy (§4) | Terrain, generated detail, cached light and scatter all stream, evict and report the same way | The return-turn replay at three memory budgets (§4, R1) |
| 5 | Extension through registries assembled at start-up (§16) | A new material model, geometry kind, light method or pass is added without editing the core | Adding the second user of each registry without touching `render-core`, the resolve or lighting |

Everything else (which global illumination method, which upscaler, which shadow method, how water is done) sits behind those five and can be swapped.

## 2. The frame

### Direction: the opaque path is a visibility buffer

Opaque geometry is drawn once into a buffer that stores **which triangle of which visible thing** covers each pixel. A second step, the **resolve**, works out the surface at every pixel and lights it.

Why this and not forward shading (what the code does today) or a classic G-buffer:

- **One surface function for raster and rays.** The resolve needs "the surface at triangle T of instance I, at this point". A ray hit needs exactly the same thing.
- **Each pixel is shaded once,** however many triangles overlap it and however small they are. Forests and distant terrain are small triangles.
- **Raster pipelines stop depending on materials.** There are about a dozen: one per geometry kind, opaque and alpha-tested, each with a depth-only form for shadows. That makes "compile everything before the first frame" easy to guarantee.
- **The full layered material is available when lighting runs.** It is about 90 values today (measured from the struct, 2026-12-11). A classic G-buffer has to flatten it.
- **Any later pass can ask for the full material again,** because the ids stay available all frame.
- **The hard prerequisite is already built:** material code takes screen derivatives as inputs and never asks the GPU for them. The shader build rejects material code that does.
- Motion vectors, decals, debug views and picking all fall out of the resolve.

Costs and risks:

- The resolve re-derives triangle positions per pixel.
- Alpha-tested foliage samples its texture in the visibility pass. Apple GPUs lose some hidden-surface efficiency on such fragments.
- No multisample anti-aliasing. Edges, including alpha-tested ones, rely on temporal resolve (§7). This is a deliberate rejection.

**How it is decided (lab, R6 and the review's order item 3).** One scene with the first snow-and-rock terrain patch and a coated mesh, rendered both ways with motion vectors, shadows, sky light and history on. The visibility path replaces forward only if the whole lit frame is cheaper at an equal image. Because of choice 1, both paths call the same three functions, so nothing but the two passes themselves is at stake.

### What passes after the resolve can know (R6)

The resolve has the whole material. Passes after it do not, unless we arrange it. A coated or snow-covered surface has more than one reflecting interface, each with its own normal and roughness; a single "normal and roughness" per pixel would light the coat with the base's normal.

- **Looked-up light is applied inside the resolve.** Sky light, probe light and anything else that can be fetched by position and direction is read per layer, with that layer's own normal.
- **Depth-only helpers run before the resolve.** Ambient occlusion and bent normals need only depth, which the visibility pass has already written. The resolve applies them.
- **Per-pixel traced or screen-space light** (reflections, a final gather) runs after the resolve and needs a description of the surface. The surface buffer carries **two reflecting interfaces** (the top one and the base), each with normal, roughness and specular colour, plus diffuse colour.
- A pass that needs more than that calls the material function again from the ids.
- **(lab)** Compare the three ways on a coated mesh, mapped rock and snow under a moving bright sky: light applied only in the resolve, the two-interface buffer, and re-evaluation. Count everything each one moves through memory.

### Passes, in order

Today the frame is: upload, cull, shadows, forward opaque, sky tables, sky composite, tonemap. At the summit view that is 18 passes and about 2.5 ms of GPU time when settled (measured 2026-12-11; breakdown in §13). The order is fixed in `render-core` as twelve named phases.

| # | Pass | Reads | Writes | Notes |
|---|---|---|---|---|
| 1 | Scene update | Change queue | Scene tables (§3), page pools (§4) | Cost follows what changed, not scene size |
| 2 | Generate | Page requests | Pages written by GPU refiners | Time-sliced inside a fixed share of the frame; there is one GPU queue |
| 3 | Cull | Scene, last frame's depth pyramid | Per-view visible lists | Two phases with occlusion (§3) |
| 4 | Shadow depth | Visible lists | Shadow maps | Same pipelines as 5, depth only |
| 5 | Visibility | Visible lists | Depth, ids | One draw per geometry kind per view |
| 6 | Depth helpers | Depth | Depth pyramid, ambient occlusion with bent normals | Before the resolve, so the resolve can apply them |
| 7 | Resolve | Ids, depth, scene, frame inputs | Lit diffuse, lit specular, surface buffer, motion | Material evaluation, decals, environment layers, direct light, looked-up indirect light |
| 8 | Per-pixel indirect | Surface buffer, traces | Added to lit diffuse and specular | Traced or screen-space reflections and gather (§6) |
| 9 | Subsurface | Lit diffuse, surface buffer | Lit diffuse | Slice 6 |
| 10 | Transparent | Opaque radiance, depth, frame inputs | Radiance | Forward shading through the same three functions. Water, glass, particles |
| 11 | Sky and media | Radiance, depth, media inputs | Colour | Sky behind everything; air applied once per pixel, to the nearest surface (R11) |
| 12 | Temporal resolve and upscale | Colour, motion, depth, history | Output-size colour | §7 |
| 13 | Lens | Colour, depth | Colour | Depth of field, bloom with aperture spikes. Depth of field runs at the size where depth exists ([sketch](design/post.md)) |
| 14 | Display | Colour | Host target | Exposure, white balance, the display transform, sharpening (§15) |
| 15 | Overlay | | Host target | Debug views. The host draws its interface here, inside the view's viewport |

- Passes 10 and 11 swap from today's order on purpose. Opaque radiance stays **free of air** until pass 11. A transparent surface refracts that air-free radiance through its own medium, and pass 11 then applies air once, up to whichever surface is nearest (R11). Today air is baked into colour before anything transparent could read it.
- **Decals** change material inputs inside the resolve, before lighting, from a per-tile decal list. They work on terrain and meshes alike.
- **Environment layers** (snow, wetness) are applied inside the resolve after decals, from world state (§8). Snow therefore lies on terrain, rocks and roofs by the same rule.
- **Transparent surfaces** never write depth or motion. They are sorted back to front per instance; a bounded order-independent method is the upgrade if sorting artefacts show in slice 5.
- **Debug views** are a mode of the resolve (any surface value, level of detail, overdraw, light count, page residency). They are built with the resolve, because every later step is debugged with them.

### Targets

Passes declare their targets. Today every view gets three fixed full-size targets (colour, depth, motion). At the internal render size:

| Target | Format | Bytes per pixel | Notes |
|---|---|---|---|
| Depth | 32-bit float, reversed, infinite far plane | 4 | As today |
| Ids | Two 32-bit integers: entry in the visible list, triangle | 8 | Packed into one when clusters fix the bit counts. Private to the visibility pass and the surface function |
| Lit diffuse, lit specular | 16-bit float RGBA each | 16 | Kept apart for subsurface scattering and denoisers. Narrower formats only if memory traffic is measured as the cost |
| Surface buffer | Two interface normals (octahedral), two roughnesses, two specular colours, diffuse colour, flags, subsurface profile | about 20 | A cache for later passes. It never drives material evaluation |
| Motion | Two 16-bit floats | 4 | As today |

That is about 52 bytes a pixel: 108 MB at 1920×1080, 48 MB at 1280×720.

## 3. The scene on the GPU

One set of tables that raster, culling, ray tracing and the resolve all read. Today each feature keeps its own, and the explorer uses neither `mesh` nor `material`: its fixture scene has a private 24-byte vertex and a private pipeline. Those two crates have only tests as users.

### Geometry kinds

A geometry kind is a way of turning an id into triangles. Each kind supplies three shader functions, and nothing else in the frame knows how its data is stored:

1. the position of vertex N (visibility and shadow passes);
2. the three vertices of triangle T, with the exact face normal (resolve and ray hits);
3. the attributes of vertex N: shading normal, tangent, UVs, colour (resolve and ray hits).

On the CPU side a kind supplies bounds, what it streams, and how it is traced, if at all.

| Kind | Vertices come from | Stored per vertex | First user |
|---|---|---|---|
| Terrain grid | Height pages (§4), sampled by grid position | Nothing | Slice 1 |
| Mesh | The geometry pool | 24 bytes | Slice 1 (the explorer's fixtures) |
| Cluster | The geometry pool, in streamed cluster pages | About 20 bytes | Slice 2 |
| Generated | A formula over a tile's parameters (a grass blade) | Nothing | Slice 3 or 4 |

Later kinds, such as curves for hair, fit the same three functions.

### How vertices are stored

Four rules:

1. **Shaders read vertices by index from storage buffers.** No pipeline carries a vertex layout, so one raster pipeline serves a whole kind. `mesh` already works this way; terrain still binds a vertex buffer.
2. **Positions are one stream, attributes another.** Depth-only passes, culling and acceleration-structure builds touch positions alone.
3. **Where neighbours must agree exactly, both sides use one shared grid.** Cluster borders and terrain page edges decode to the same bits on each side, so no pixel leaks between them.
4. **The encoding belongs to the kind and its cooker.** It can change without touching the resolve, lighting or tracing.

**Mesh kind.** For characters, props and anything that deforms or is traced directly.

| Stream | Encoding | Bytes | Today |
|---|---|---|---|
| Position | Three 32-bit floats, object-local | 12 | 12 |
| Shading frame | Normal as two 16-bit octahedral values. Tangent as a 15-bit angle about the normal plus a handedness bit | 8 | 28 (two float vectors) |
| UV0 | Two 16-bit values over the mesh's UV box. The cooker falls back to floats when a step would exceed a sixteenth of a texel on the largest texture | 4 (or 8) | 8 |
| Optional | UV1 (4), colour (4), skin joints and weights (12) | | Not present |
| Index | 16-bit when the mesh has at most 65,536 vertices, else 32-bit | 2 or 4 | Always 4 |

- A plain vertex is **24 bytes against 48 today**. With indices that is roughly 18 bytes a triangle against 36.
- Positions stay as floats because the M3 accepts nothing else as acceleration-structure input (§5). The position stream is handed to the build directly, with no second copy.

**Cluster kind.** For dense static geometry.

- A cluster has at most 128 triangles and 256 vertices, so a triangle is three bytes of local indices.
- Positions are three 16-bit values on a grid shared by the whole mesh, offset from the cluster's corner. Shared border vertices are therefore identical in both clusters.
- Shading frame and UV as in the mesh kind to start. The cooker may spend fewer bits where the error bound allows; that is a change inside the kind.
- Clusters are not traced directly. A fixed coarser cut is decoded to floats when its pages arrive and built into an acceleration structure (§5).

**Terrain grid kind.** No vertices are stored. Vertex N of a patch is a grid position; its height comes from the page pool. Today terrain builds 40-byte vertices on the CPU, each carrying a 24-byte exact position, about 25 MB at the summit view.

**Generated kind.** Vertex N of blade B is a formula over the blade's parameters, which come from a scatter page (§4).

**(lab)** Two measurements before this is trusted: the cost of reading packed vertices by index against today's layout in the visibility pass, and whether the packed shading frame is visible against the 48-byte vertex on the material reference set.

### Deformation

| How | Where it happens | Traced as |
|---|---|---|
| None | | Itself |
| By formula (wind) | Inside the kind's position function, from time and a wind field. Last frame's position is the same function at last frame's time | Its rest pose. The bound grows by the largest displacement |
| By buffer (skinning, morph targets) | A compute pass writes float positions and packed frames for this frame and keeps last frame's. The instance points at its range | Rebuilt on a per-frame budget for a few hero characters (about 10 ms per million triangles, measured). Otherwise shadow maps only. wgpu 31 cannot refit in place |

### Placed instances

For things placed one at a time: props, buildings, characters, cliff meshes. Tens of thousands, not millions.

| Field | Encoding | Bytes |
|---|---|---|
| Origin | Exact 64-bit fixed point per axis (`GpuPos`, [decision 0004](decisions/0004-precision.md)) | 24 |
| Rotation | Quaternion, four 32-bit floats | 16 |
| Scale | Three 32-bit floats. Shear is baked into the mesh | 12 |
| Geometry | Index into the geometry table | 4 |
| Materials | Offset of this instance's material list, one entry per mesh section | 4 |
| Flags and layer mask | | 4 |
| Parameters | Offset into a per-instance parameter pool: tint, wind phase, skin range, a game's own values | 4 |
| Previous | Index of last frame's transform, or none. Only things that moved have one | 4 |

- **72 bytes against 224 today.** Today's record stores two 48-byte matrices and a full copy of last frame's transform for every instance, moved or not.
- A mesh with several materials is cut into sections by the cooker. The surface function finds a triangle's section with a short search; a cluster has one material.

### Scattered instances

For trees, rocks, tufts and flowers: millions. They are never in the instance table.

- They live in **scatter pages** (§4), 16 bytes each: position inside the tile on the tile's grid, yaw, scale, geometry variant, seed.
- A page is filled by a generator from the tile's seed and fields, or cooked. Culling expands the visible ones straight into the visible list.
- Grass and similar are not even stored per blade by default: the generated kind derives them from the tile each frame ([sketch](design/lod-and-detail.md)).

### Materials, lights, layouts

| Table | One entry per | Holds | Today |
|---|---|---|---|
| Geometry | Mesh, cluster group, terrain grid, generator | Kind, stream offsets, sections, bounds, trace source | Per feature |
| Materials | Material | 16-byte header and an offset into a parameter pool (§8) | 192 bytes fixed, one model |
| Lights | Light | About 64 bytes: exact origin, colour and strength in physical units, kind, shape, range, shadow slot | 432 bytes, directional only, four cascades inline |
| Sun-class lights | Sun, moon | Direction, angular size, illuminance, cascade set | Inside the light record |

- **Updates** are a change queue applied in ranges. Handles are typed and catch stale use. A million idle instances cost nothing per frame.
- **Layouts have one source.** Each record is a Rust struct. The shader build checks the shader's field offsets against it. Today only total sizes are checked, and the Rust and shader copies of limits such as "four cascades" are kept in step by hand.

### Culling and visible lists

- Runs over the scene once per frame for all views. Instances and scatter tiles are grouped in spatial cells; cells are tested first, and output is compacted, so memory follows what is visible instead of items × views (today's layout).
- Tests: frustum, then occlusion against last frame's depth pyramid in two phases, then "smaller than a pixel". Boxes replace spheres.
- **The occlusion bound must be conservative (R8).** Today's sphere bound in the unused two-phase culler takes radius over distance as the projected radius, which is too small: a sphere of radius 3 at distance 5 projects to 0.75, not 0.6. Before occlusion is switched on, rendered ids are compared with culling off across grazing occluders, jitter and fast turns.
- It writes one **visible-list entry** per visible thing per view: a camera-relative transform in 32-bit floats, geometry, materials, parameters, and last frame's transform if it moved. The exact 64-bit arithmetic runs here, once per thing. Today it runs per vertex in every pass.
- When jitter is on, frustum side planes widen by half a pixel.
- The M3 has no draw-count indirect call (confirmed 2026-12-11). Draw lists use a fixed number of draws: one instanced draw per geometry kind, with clusters pulled by index in the vertex shader.

## 4. World data and streaming

### Pages

Everything about the world that varies over the ground lives in fixed-size pages in GPU pools, found through a page table. A page kind says what a texel holds and who fills it.

| Page kind | A texel holds | Filled by | Used by |
|---|---|---|---|
| Height | 2 bytes: an integer on a grid shared by the whole level, so edges shared by two pages agree exactly | Disk, then GPU refiners below the source data | Terrain grid kind, heightfield tracing, queries |
| Surface state | Snow depth, wetness, and later road and track masks | World state, the simulator, the game | **Geometry, normals, material coverage and shadows alike** |
| Normal and roughness of shape | Derived on the GPU from height and snow depth when a page arrives. Not stored on disk | A compute pass | Resolve |
| Material layers | 4 bytes: two layer ids from the body's palette and a blend | Cooker (land cover), refiners | Terrain shading model (§8) |
| Composed material | Base colour, normal and roughness after layer blending | A GPU refiner, near the camera and for far levels | Terrain shading model |
| Horizon | Sky visibility in 16 directions, 8 bits each | A compute pass over height pages | Sky light, far shadows (§5) |
| Scatter | 16-byte instances | Generators, cooker | Culling |

- **One snow depth drives everything (the review's order item 2).** The terrain grid's position function adds snow depth to height, so the silhouette, the normal, the snow coverage in the material and the cast shadow all come from the same number. A snow layer on a mesh is a material effect only; it cannot move the mesh's silhouette.
- **Starting page size:** 128 cells a side plus a one-sample border. **(lab)** Compare 64, 128 and 256 by streaming time and wasted texels.
- **Coarse levels of every kind are always resident,** inside a stated memory budget.
- Colour pages written by refiners are block-compressed on the GPU if the encode is cheaper than the memory traffic it saves **(lab)**.

### Terrain

- **One grid mesh** per view, instanced per patch. The position function reads height and snow depth and blends towards the parent level near patch edges, so levels morph instead of popping.
- **Exact placement.** Each patch has an exact origin, and culling turns it into one camera-relative transform. Vertices are small offsets from it. **(lab)** Adjacent patches must agree on shared edge vertices to the last bit. The experiment compares patch-local arithmetic against today's exact per-vertex path. Fallbacks: compute edge vertices only from the edge's two corners, or skirts.
- **Cube-to-sphere mapping.** The cooker already warps the cube, with corner cells stretched up to about 1.4×. **(lab)** Compare that with the relaxed mapping in the research notes before pages are cooked at scale, since it changes every tile.
- **Tile record** carries what kind of thing covers the tile (heightfield, or heightfield plus a cliff mesh), bounds, and cooker statistics ([sketch](design/terrain-and-content.md)).
- **Selection stays on the CPU.** It is a few hundred to a few thousand patches. Shadow and reflection views choose their own cut.
- **A page is not a draw.** One 128-cell page feeds 64 patches of today's size, so far fewer requests are in flight than today, when every 17×17 tile is its own request.

### One streaming policy

All streamed data (pages of every kind, cluster pages, texture detail) follows one policy.

- **A change of cut is a transaction (R1).** The complete replacement is reserved before the cut changes: all the children, and the parent they fall back to until they are ready. A split that cannot be afforded is declined. Eviction never removes a page that a visible descendant's path depends on. Today the selector needs all four siblings to descend, the cache can evict one of them, and a still camera can upload forever under memory pressure.
- **At rest, uploads stop,** and the frame report says at what quality the scene settled.
- **Priority is image gain per byte and per millisecond (R4),** not error alone. Gain is measured by the cooker against a denser cut: silhouette error, and change in normals and coverage, in output pixels. A material page, a shadow caster off camera and a geometry page compete on the same scale.
- **Source limits are tracked apart from error.** Today a leaf tile reports zero error whatever the spacing of its source data, which hides where refiners must take over.
- Requests are predicted from camera motion, not only reacted to. Hysteresis stops flicker at thresholds. When over budget the quality target falls; a layer is never dropped.
- The resolve reports what was visible and at what size. That feedback drives requests.
- Streaming work is cut into bounded pieces per frame. A frame never waits for a page.
- **Measured in every flight capture:** request-to-resident time, time to full detail after a camera jump, eviction churn, upload bytes per frame, and the return turn (look away, look back) at three memory budgets.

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

**Three questions, not one (R7).** A triangle id cannot say "half the light got through this canopy".

| Question | Answer | Asked by |
|---|---|---|
| Closest hit | (visible thing, triangle, position on it), or miss, or "don't know" | Reflections, gather, path tracer |
| Is the way clear? | Yes or no | Shadow rays, ambient occlusion |
| How much gets through? | A colour between nothing and everything | Shadows and bounce through canopy, grass, fog and other aggregates |

- A closest hit goes into the same surface function the resolve uses (§8).
- **Every ray carries its footprint** (a cone). The surface function turns it into the derivatives that texture filtering needs, so a secondary hit reads the right mip.
- **"Don't know" is an answer.** A screen-space march that leaves the view reports it, and the next backend takes over.

| Backend | Covers | State |
|---|---|---|
| Heightfield march | Terrain and the height of vegetation cover, at any distance | First to build (slice 1). Marches the height page pyramid |
| Hardware ray query | Meshes, cluster stand-ins, hero characters | Works on the M3 through wgpu 31 (measured 2026-12-11, §13), with the limits below. First user: the path tracer |
| Screen-space march | Fine contact detail near the camera | With ambient occlusion |

- **Cached answers.** Horizon pages (§4) hold broad sky visibility per terrain texel. Sixteen directions are 22.5° apart, so a sun ray near a horizon edge is refined by a direct march instead of trusted (R10). Checked by moving the sun across a narrow saddle.
- The acceleration structure is built from the scene tables. Transforms are camera-relative, so the top level is rebuilt each frame from things near the camera. Measured: 1.1 ms for 10,000 instances and about 6 ms for 100,000, so the traced set is kept to the low tens of thousands.
- Alpha-tested geometry works: a shader can accept or reject a candidate hit (measured, 0.3 to 1.0 ms more per full-screen dispatch).
- **What the measurement rules out or constrains:**
  - Positions must be 32-bit floats (§3).
  - No in-place update, so deforming geometry follows the table in §3.
  - In 6 of 13 runs, one configuration (a million triangles, 1,000 instances) returned an image where every ray missed, with no error, until the top level was rebuilt. The cause is unknown. Any real-time use must detect this, and no effect may depend on ray query without a fallback.
  - About 79 bytes of structure per triangle, so the traced set has a memory budget of its own.
  - wgpu calls the feature experimental. Only coherent rays over one simple scene were timed.

### The path tracer

A progressive compute path tracer, as a mode in the explorer. It is the ground truth for every comparison.

- **Shared with the real-time frame:** the scene, the surface function, material evaluation, and the response functions of §8.
- **Its own (R7):** light sampling, the transport loop, and how media are integrated. A mistake in the real-time light loop therefore shows up as a difference.
- **A shared function can be wrong in both images.** So the response functions keep checks that do not depend on either renderer: energy in a uniform white surround, symmetry when light and view swap, and closed-form cases. The tests that compare shaders with hand-written Rust copies are deleted only where one of those checks covers the same function.
- It reports two scores that are never mixed: **transport error** (our frame against the path tracer, same scene) and **missing reality** (the path tracer or our frame against photographs).

## 6. Light and air

The methods, sizes, rejected alternatives and gates are in [design/lighting-and-media.md](design/lighting-and-media.md) and [design/water.md](design/water.md). This section fixes only what the core must provide.

- **Frame inputs.** Shadow maps, sky tables, probes, froxel volumes, cloud shadows, light lists and ambient occlusion are all "frame inputs": data a feature produces and any shading code may read. They are registered by name (§16).
- **A pass names the inputs it reads (R9).** Its bind group holds exactly those, and the graph takes its ordering from the same list. Today group 2 is lighting's eight fixed bindings, every lit shader must bind all eight, and the sky's own bake declares a read of the environment it is producing.
- **Shared and per-view inputs are different things.** An atmosphere's parameters are shared; sky light as seen from a camera belongs to that view. Today the sky's ambient light is taken from the first view that shares a slot. Checked by swapping the order of two cameras at different heights.
- **Sun and moon:** shadow maps near the camera, the heightfield march beyond them, one shared multiplier for anything between the sun and the ground (clouds, water caustics).
- **Light kinds** are entries in a registry (§16): each supplies "how much light arrives at this point" and "pick a point on me". Sun, sphere, spot, rectangle, glowing mesh. All are in physical units, as the sun is today.
- **Local lights:** light table in the scene, lists per screen cluster. Area lights must light every material layer.
- **Indirect light:** an irradiance probe volume fed by the tracing interface is the baseline. Per-pixel gathering and radiance cascades are challengers, decided on forest and alley captures. **(lab)**
- **Media are described once.** A medium is one function: "at this point, how dense, what colour, how does it scatter". The sky tables, the froxel volume and the path tracer all sample that function. Atmosphere, haze layers, fog and clouds are media. Today the atmosphere's maths is written for the table bake only.
- **Media outputs stay apart (R11):** how much of the background survives, and how much light the air adds. They are applied once per pixel, in pass 11.

Known gaps in today's lighting code that slice 1 touches: indirect light ignores the snow layer's own surface reflection; the snow layer has no grain size, forward scattering or surface normals of its own; only directional lights exist.

## 7. Temporal core

Built once, used by anti-aliasing, upscaling, and every effect that accumulates over frames.

- Sub-pixel jitter per frame. Motion vectors for every opaque pixel, written by the resolve (terrain writes none today).
- **A history is valid only if its writer ran last frame for this view (R3).** Today the graph can report a history as valid after its pass was absent for a frame. Checked by running on, off, on.
- **Motion is not the only reason to reject history (R3).** When a page replaces its parent, the ground changes under a still camera with zero motion. History is rejected per pixel when the ids, the depth or the source page changed, and morphing (§4) spreads a level change over frames so there is little to reject. Checked with a still camera through a page swap, and with a slow pan.
- **Exposure.** Histories store pre-exposed values and are rescaled by the ratio of this frame's exposure to the last. A camera cut, teleport or mode change resets history explicitly.
- Each view owns its history. The upscaler is behind one interface. **(lab)** A port of FSR against MetalFX through a native path.
- Dynamic resolution: the render size may change per frame; today it is fixed to the output size.
- Moving water gets its own temporal signal in slice 5; it has no motion vectors.
- **Reproducible captures** use fixed seeds, a history reset and a stated number of accumulated frames. Bit-exact output is not a goal.
- Measured on camera-path captures: time for indirect light to settle after a cut, and shimmer on foliage and ridgelines.

## 8. Shaders and materials

### Three functions, written once

| Function | Turns | Into | Today |
|---|---|---|---|
| **Surface** | A triangle of a visible thing and a point on it (from the resolve, a forward fragment or a ray hit), with its footprint | Surface inputs: position, exact face normal, shading normal, tangent, UVs with derivatives, colour, material | Each drawing shader builds this itself. `mesh` passes the shading normal where the face normal belongs (R6) |
| **Material** | Surface inputs and the material's parameters | The **layer stack**: base, thin film, coat, two environment layers, fuzz, emission. About 90 values | `openpbr_evaluate` and `evaluate_terrain`, each called from one fixed place |
| **Response** | The layer stack, a view direction and a light direction | Reflected diffuse and specular light | `layered_reflection`, and a six-part query for indirect light |

The resolve, the forward transparent pass, ray hits and the path tracer all call the same three. None of them knows whether the surface point came from a visibility buffer, a fragment or a ray.

### The response has four entry points

High-quality integration needs more than "light from direction L". Today only the first exists; the GGX sampling routine was explicitly left out of the port.

| Entry | Question | Needed by |
|---|---|---|
| Evaluate | How much light from this direction reaches the eye? | Direct light (today) |
| Sample | Give me a likely direction to look for light | Path tracer, traced reflections, any gather |
| Probability | How likely was that direction? | Combining light sampling with direction sampling |
| Albedo | How much does each layer reflect in total, seen from here? | Probes, looked-up sky light, denoisers (today's six-part query) |

- A second kind of response (hair fibres, when characters arrive) supplies the same four and the integrators need no other change.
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
- Each layer kind registers its own function (§16). Today the stack has two slots and a snow implementation, and no material ever sets them.

### Terrain model

- A body has a **palette** of up to 256 layers. A layer is a layered-model material plus a tiling scale, a projection (triplanar on steep ground) and a height-blend contrast.
- Layer pages hold two layer ids and a blend per texel. Blending across texels and across layers happens **once, when a composed-material page is made** (§4), not at every screen pixel. Screen pixels sample the composed page with ordinary filtering.
- Right under the camera, where composed pages run out of resolution, the two strongest layers are evaluated per pixel with stochastic tiling and detail normals.
- Far levels are mips of composed pages, with normal variance folded into roughness, so the far look is the average of the near one. Snow depth does not average linearly and keeps its own distribution ([sketch](design/materials.md)).
- **(lab)** The texel density of composed pages and the distance at which per-pixel evaluation takes over, by per-pass time and by eye.

### Cost and correctness

- **Cost follows the material.** Values that depend only on the view are computed once per pixel, before the light loop. The resolve starts as one shader that branches on feature bits. It is split into a few classes by layers present only if per-pass time shows the branches cost; the number of classes is then capped and reported at start-up.
- **Known errors in today's layer maths** are tracked in [plan.md §7](plan.md#7-register-every-known-problem-and-where-it-is-handled): energy lost at zero specular weight, anisotropic compensation, thin-film colour, transmission that reflects nothing.
- **Reference set.** The OpenPBR example materials are rendered by the real-time path and the path tracer. The differences are the material regression measure, beside the independent checks of §5.

## 9. GPU layer and plumbing

- **Bind groups by lifetime.** Group 0: asset textures and samplers (as today). Group 1: scene tables and page pools. Group 2: the view, and the frame inputs this pass named (§6). Group 3: the pass's own. That fits today's limit of one bindless group plus three. The M3 allows only 29 buffers per stage with acceleration structures counted among them (measured), so scene tables share a few large buffers.
- **Passes replace phases.** A pass declares what it reads and writes, by name, and the graph orders passes from that. Adjacent passes on the same targets merge into one render pass. A feature places a pass relative to a named point when order matters beyond data flow. Today order is twelve fixed phases, then the order features were added in, and the explorer has a comment saying lighting must be added first.
- **Named frame inputs replace the typed blackboard.** Today a feature reads another's data by its Rust type and fails at run time with a message if that feature is absent.
- **Generated glue.** Each registry (§16) produces one small shader module at start-up: a `switch` over the registered ids that calls the registered functions. The composer already accepts text built at run time; nothing uses that yet. Composed shaders are cached on disk.
- **Graph.** Per-mip lifetimes for pyramids and bloom chains. Unused targets alias memory. The compiled graph is reused while its structure is unchanged, as today.
- **Pipelines.** All are declared at registration and compiled on host jobs before the first frame. A quality change compiles first and switches at a frame boundary. The count of pipelines created after warm-up is reported and must be zero. Today creation is already at registration only, but on the calling thread.
- **`gpu` grows by first use:** block-compressed formats, signed-normalised formats, stencil, depth bias, ray query, separate blend factors and dual-source blending (slice 5), clip distances, mesh shaders (present on the M3; no user yet), async readback. There is no pipeline cache on Metal through wgpu, so start-up compiles every pipeline unless Metal's own cache helps **(lab)**. Resource creation stops blocking on an error check per call in release builds.
- **Per-pass GPU time (R2).** The M3 reports no timestamps inside passes, so per-pass times need one submission per pass (the explorer's `--pass-times`). Today that mode labels the last submission as the whole frame, counts four shadow cascades once, and normal captures keep only the newest sample. Timings are to be drained by frame and by pass instance, with coverage reported, and a budget run with missing samples is rejected.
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
- **Queries:** height, normal, material and ray casts against the finest terrain level regardless of what is drawn, through async readback. Picking through the visibility buffer.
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
| Where today's CPU frame goes | Measured 2026-12-11, same view, settled, 2,790 samples of the calling thread. Terrain preparation 70% (level selection 32%, stitching 21%, stream requests 7%, mesh bookkeeping 7%). About 39% of all samples are hashing tile keys with the standard library's default hasher. Command encoding in wgpu 20%. Submit 3%. Allocation sources: not found |
| What streaming costs | Measured 2026-12-11 over the 106 frames it took the old view to settle: CPU 20 ms at the 99th percentile and 64 ms worst; GPU 82 ms worst. Not yet broken down |
| Whole lit frame: visibility buffer against forward (§2) | Not started |
| What passes after the resolve need (§2) | Not started |
| Packed vertices read by index: cost, and whether the packed frame shows (§3) | Not started |
| Patch-local vertices and seam cracks; integer heights on a shared grid (§4) | Not started |
| Cube-to-sphere mapping: today's warp against the relaxed one (§4) | Not started |
| Page size; pack files and paged metadata against today's layout (§4) | Not started |
| Return turn at three memory budgets (§4, R1) | Reproduced by the second review at default budgets (see the [capture log](plans/snow-panorama.md#capture-log)); the fix is not designed in code |
| A `switch` over registered models in the resolve: cost against a hard-wired call (§9) | Not started |
| Block compression of refiner output on the GPU (§4) | Not started |
| Working colour space: sunset sky and green bounce in both spaces (§15) | Not started |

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
  - This is the one place in this document where the reason is outside evidence, not our own measurement. **(lab)** The sunset sky and the forest's green bounce in both spaces, side by side, before the switch is kept.
- **The display stage is a camera, not a neutral curve.** A photograph has been through a lens, a sensor response and sharpening; to sit beside one, our image must too. The stage is: exposure, white balance, a filmic response with highlight roll-off, then sharpening. Today the default is a transform made for accurate product colours, which keeps highlights flatter than any camera.
- The response curve is chosen beside the photographs and recorded in every capture.
- **Wide-gamut and high-dynamic-range output** is another display transform on the same scene-referred image. Not built until a slice needs it; nothing upstream has to change for it.
- **Not designed:** spectral rendering. The sky is computed in three channels.

## 16. Modules and extension points

### The rule

A core crate never names a feature. A feature never imports another feature's shader module by path or reads another feature's Rust type. Everything crosses through a registry.

Today: `mesh` and `terrain` import lighting's shader modules by path and rebuild lighting's bind-group layout themselves; lighting is hard-wired to the layered model; cross-feature data is found by Rust type.

### The registries

Each is filled at start-up. Each produces its Rust tables and, where shaders are involved, one generated module (§9).

| Registry | A registrant supplies | Read by | First two users |
|---|---|---|---|
| Geometry kind | Three shader functions (§3); bounds; trace source | Visibility, shadows, resolve, tracing | Terrain grid, mesh (slice 1) |
| Shading model | Parameter layout; one material function | Resolve, transparent pass, ray hits, path tracer | Terrain, layered (slice 1) |
| Response | Evaluate, sample, probability, albedo (§8) | Every integrator | Layered stack (slice 1); hair (with characters) |
| Environment layer | One function that alters the layer stack from world state | Resolve | Snow (slice 1); wetness (slice 3 or 7) |
| Light kind | Arriving light at a point; a sampled point on the light | Direct light, path tracer | Sun (slice 1); sphere and rectangle (slice 7) |
| Medium | Density, colour and scattering at a point | Sky tables, froxels, path tracer | Atmosphere (slice 1); fog (slice 2) |
| Frame input | A name, its resources, shared or per-view, and an accessor module | Any pass that names it | Sun shadows, sky tables (slice 1) |
| Pass | Reads, writes, and optional placement | Graph | Every feature |
| Page kind and provider | What a texel holds; who fills it, on the CPU or GPU | Page pools, streaming policy | Height from disk, a GPU refiner (slice 1) |
| Trace backend | The three questions of §5 over what it covers | Tracing interface | Heightfield march, ray query (slice 1) |
| Display and upscale stage | One stage of §7 or §15 | Post chain | Built-in temporal resolve (slice 1); MetalFX or FSR |

### What you touch to add something

| To add | You write | You do not touch |
|---|---|---|
| A new look within the layered model | Data | Any code |
| A shading model (a game's ice, a stylised model) | One shader file, one parameter struct, one registration | Resolve, lighting, tracing, path tracer |
| A geometry kind (hair curves, a voxel surface) | Three shader functions, a Rust feature, a cooker | Resolve, culling, materials, lighting |
| A global illumination method | Passes, and the indirect-light frame inputs under their existing names | Materials, resolve, other light features |
| An upscaler | One stage | Anything else |
| A light shape | Two functions | Materials, resolve |
| An environment layer (ash, pollen) | One function and a surface-state channel | Materials |
| A new response (hair) | Four functions, and its area-light integral | Integrators call it through the generated switch. **This is the costly one:** every integrator's quality depends on the four being right |

### What is not cheap to change

Said plainly, so nobody is surprised later: the layer stack's shape; the page model; the exact-position format; reversed depth with an infinite far plane; the working colour space once looks are tuned. Each is single-sourced so a change is mechanical, but it touches data, not only code.

### Crates

| Level | Crates | Change from today |
|---|---|---|
| 0 | `host`, `precision`, `determinism`, `lod`, `shaders` | `shaders` gains the response entry points and the medium functions |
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
| Sharp shadows at every range | Many shadow views culled cheaply, or traced shadow rays; far terrain shadows | Culling for all views at once; tracing interface; horizon pages | Designed. Method chosen by a slice 2 lab |
| Many shadowed lights | A sampled light table; a history of chosen lights per pixel; "is the way clear?" rays | Light kinds with sampling; temporal core; tracing | Designed in outline. Not needed before slice 7 |
| Bounce light with colour, moving | Rays into the scene returning lit surfaces; denoising inputs | Tracing with the surface function at hits; albedo entry; split diffuse and specular; surface buffer; motion; histories | Designed. Method chosen at the end of slice 2 |
| Reflections of what is off screen | Material evaluation at a ray hit with correct filtering | Ray footprints; the three functions | Designed |
| Layered materials: coats, sheen, thin film, skin, leaves | Full stack at lighting time; separate diffuse for scattering | Visibility buffer; response entries; subsurface pass | Stack built. Sampling, subsurface and transmission not built |
| Fog, clouds, shafts that agree with the reference | One description of air for both renderers | Media registry | Designed. Today only the atmosphere exists, for the table bake |
| Water | Refraction through its own medium; reflections; caustics | Air-free opaque radiance; tracing; shared sun multiplier | Designed ([sketch](design/water.md)) |
| A believable camera | Lens blur, glare, exposure, response, sharpening | Lens and display stages | Designed. Only a tone curve exists |
| Stable fine detail in motion | Jitter, motion, history rules, upscaling | Temporal core | Designed. None built |
| Terrain detail from orbit to boot print | Pages refined on the GPU below source data; one snow depth for shape and shade | Page kinds and refiners | Designed |
| Knowing the picture is right | A reference that shares the scene but not the shortcuts | Path tracer with its own transport | Designed. Ray query measured working |

**Not covered by this design,** and needed for some top-tier images: hair and fur (a curve kind and a fibre response, to be designed with characters); spectral rendering; clouds you can fly through; fine displacement on meshes; large-scale destruction (no in-place refit); frame generation. None is blocked by anything above. None has a slice yet.
