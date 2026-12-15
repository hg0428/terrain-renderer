# Planetary elevation assets

The cooker reads elevations in metres, samples the shared cube-sphere grid, and builds complete sibling pages. The catalog contains a bound for each subtree and a conservative mesh deviation in metres. The cooker measures deviations between nested Cartesian triangle meshes and accumulates the bound down to the finest cooked mesh. The finest level is only as accurate as the input samples and the chosen grid.

```sh
mkdir -p target/elevation
cargo run --release -p terrain --features heightmap --bin cook-elevation -- \
  lab/data/earth_elevation.png target/elevation/earth --quads 16 --levels 6
cargo run --release -p terrain --example stream_elevation -- target/elevation/earth
```

The PNG uses the simulator’s 16-bit grayscale export and its JSON sidecar. The cooker requires a new output directory and publishes the catalog after the pages. Applications with another source can call `cook::bake` with their own elevation function and refine only selected regions.

## Shared terrain surface

The producer entry point is `terrain::cook::bake_surface(directory, layout, max_level, sample, refine)`. The sample callback receives a body-local unit direction (`glam::DVec3`). Return the same physical sample for every occurrence of that direction across faces, tiles and levels. Simulate transport on a connected grid before sampling it. A callback must be independent of visit order.

```rust
use terrain::{SnowState, TerrainSurface};

let drift = TerrainSurface {
    ground_m: 2420.0,
    snow: SnowState {
        depth_m: 0.65,
        density_kg_m3: 310.0,
        grain_radius_m: 0.0004,
        crust: 0.2,
    },
};
assert!((drift.height_m() - 2420.65).abs() < 1e-6);
```

- **Elevation producers** supply bare metres above the reference sphere. Use `TerrainSurface::bare(ground_m)` for exposed rock. The legacy `cook::bake` remains elevation-only.
- **Snow producers** supply radial depth in metres, bulk density in kg/m³, effective grain radius in metres and crust coverage from zero to one. Positive snow requires positive density and grain radius. Bare samples zero all four channels. Keep transport, wind and weather history on the producer side.
- **Lighting and queries** use `Patch::surface(x, y)` and `TerrainSurface::height_m()` or `Patch::position(x, y)` for the displaced surface. Grid indices are inclusive through `layout.quads()`, x varies fastest. `Patch::heights()` is always bare ground. Never add depth twice. Missing patches require the resident ancestor for both fields together.
- **Materials** receive `terrain::surface::TerrainSurface` in WESL with `ground_m`, `snow.depth_m`, `snow.density_kg_m3`, `snow.grain_radius_m` and `snow.crust`. Interpolate snow properties weighted by depth to prevent bare vertices diluting the optics. Use the displaced world position from `SurfaceInput`.
- **Fog** uses opaque depth for view termination. For terrain constraints use displaced height in the same body frame. The GPU height lookup and ray hierarchy remain future work.

This first representation is a static bake. Version 2 publishes the ground and snow columns together with one checksum and one residency decision. Each patch holds row-major f32 ground followed by row-major four-f32 snow columns, all little endian. Version 1 stays at 4 bytes per point and carries no snow. Use the typed API rather than parsing files in consumers.

## Regional alpine materials

Call `PlanetTerrain::set_alpine_region(origin, radius_m, pocket_depth_m)` before registration on a version 2 asset. The origin is a body-fixed point on the reference sphere. [Explorer presets](../../apps/explorer/README.md#alpine-captures) specify its latitude and longitude independently of the camera. The radius is a 3D distance in metres. Limestone fades to the regional substrate over the outer fifth. Authored snow uses the layered response across the asset. Without a region, authored snow retains its physical optics and binary point coverage. Only version 1 elevation assets infer snow from elevation and slope.

- **Coordinates.** Subtract the anchor from each displaced vertex in fixed point. Interpolate the difference and rotate into local east, north and up with explicit screen derivatives. Evaluate material directions in this basis and rotate normals back into render axes. Position for lighting stays camera relative. The anchor and two scalar settings bring draw immediates to 128 bytes. This is one regional frame. Representing millimetre detail across many distant regions still needs multiple continuous frames.
- **Coverage.** The simulation provides radial mean depth. On a slope, multiply by the cosine between the displaced shape normal and radial up to estimate equivalent depth perpendicular to the surface. At each vertex the fraction covered is this depth divided by the pocket depth, capped at one. Zero pocket depth selects binary coverage for resolved samples. Interpolate coverage separately from radial volume and divide normal depth by coverage to obtain the optical slab thickness where covered. A 65 mm pocket depth is a local assumption for unresolved rock relief. It has no effect on displacement, bounds, shadow geometry or the simulation. The estimate cannot replace area statistics from the snow producer or filtered page levels.
- **Detail.** The regional limestone uses metre-scale relief, joints and bedding. The snow interface starts from the displaced shape, independent of rock detail. The filtered relief between 2.4 m and 15 cm affects shading only. Wind ripples use a fixed direction for phase and project the resulting slope onto the surface. The shader fades rock detail as the upper bound on the visible substrate falls from 2% to 0.5%, using the nonabsorbing slab limit and the uncovered area. Physical transmission still reaches the regional substrate.

## Authored limestone relief

`refine-limestone` makes a regional raster for both the snow simulation and terrain cook. See the [recipe](examples/limestone-relief.json) and [Explorer reproduction](../../apps/explorer/README.md#limestone-ledge-and-ridge). This is a procedural interpretation of the survey. The generated sidecar carries attribution, parameters and the payload CRC. Keep the original survey alongside the derivative.

- The input must cover every output sample and its 5 m east, west, north and south slope taps. Missing survey data fails the cook. Metres are measured locally on the 6,371 km sphere. The recipe uses a fixed longitude and latitude origin for the material phase.
- Each sample starts at the bilinear survey height. A slope mask leaves flats unchanged. Two sets of warped blocks create joint breaks. Height relative to inclined beds sets ledge position, with irregular shared horizons and varying hardness. Shelf strength falls as the bed spacing projected onto the horizontal grid approaches two samples. The 6 m bound applies at output raster centres. Resampling both rasters on a third grid can give a larger difference.
- The overlay must extend beyond the simulation by more than the cooker's feather width so both consumers see the same ground. Inspect `snow-bake-report.json` after cooking. Require a mounted asset, ground disagreement below 1 mm on this site, nonzero audited coverage and zero sample and shared-edge mismatches. The heightfield cannot represent overhangs. Relief is static and limited to the selected window.

## Resident surface pages

Each GPU slot holds bare ground and optional snow. It does not hold a position. A hardware index plus base vertex identifies the slot and sample. The vertex shader derives the sample's address from that index, finds the shared level-13 cell, and adds the displaced height in fixed point. Displaced height is bare ground plus snow depth. The same buffer continues past the pages with the cube-face neighbor pairs, an open-addressed cell lookup, the quadratic cells and each slot's tile key. The opaque pass, the shadow-page pass and the trace export call that function. This is still one slot per patch. Resolving a missing page at the vertex and sharing a larger sampling page across draws remain open.

**Storage.** The cell is the split-elevation grid from the precision lab (2026-12-12): one quadratic of the tangent warp, owned by the sample's dyadic address, including across a cube edge. The CPU evaluates the same function for the border join, so shared vertices match on the host. The shader is what the raster and the trace export run.

| Per sample | Elevation only | Authored ground and snow |
|---|---:|---:|
| CPU decoded | 4 B | 20 B |
| GPU page | 4 B | 12 B |

**Cell lifetime and sizing.** A cell is 144 bytes plus two to four 8-byte lookup pairs. It lives exactly as long as a resident slot addresses it. Each slot records the distinct cells its tile touches; replacing the tile (`set_slot`) releases them, a cell nobody holds leaves the hash and its id returns to a free list. The lookup is linear probing with backward-shift deletion, so it never holds a tombstone and the shader's probe (stop at the first empty pair) is unchanged. Only the cells and lookup pairs changed since the last submitted upload are written, and an abandoned submission keeps them dirty. A patch addresses at most `a² + 4a` cells, never more than its samples, where `a` is `min(quads, 2^(13 − level)) + 1` for a patch coarser than the cell level (one cell per sample, almost nothing shared with its neighbours) and 2 for a finer one (`cells_per_patch`). `cell_demand` takes the coarsest tiles of the catalog first to give a hard bound for a slot count, and `slot_capacity` splits the mesh budget between slots and cells in proportion to that bound at the selector's working set (the cut's draw budget plus four siblings for each replacement). Where the budget covers the working set the table is exactly the bound and nothing can be declined; below it, a patch that finds no free cell is declined like an unaffordable upload (`placement.declines`, with live and peak cells, slot count and probe lengths, in the capture's `terrain.report.placement`). The hard bound is far above any measured use (below), so the proportional split, not the bound, sets the table on a tight budget. The boundary plane is unchanged.

Measured on the sandbox rock terrain (quads 16, `mesh_mib` 48, 1280×720 `--terrain-replay`, 2026-12-14): see the capture log row of the same date in [snow-panorama](../../docs/plans/snow-panorama.md#capture-log) for the numbers per view. A level-9-or-coarser patch costs 289 cells (41,616 bytes) against a 1,156-byte page, so the cells of the coarse far field, not the fine near field (about one cell per patch), fill the table. A coarser cell level for coarse patches would remove that; it changes the shared-grid addresses and is not done.

**Shading.** Interior normals use central differences between displaced fixed positions on the GPU. For a patch of Q quads on a side, the CPU retains 4Q boundary samples per resident slot. It groups active copies by their exact fixed position, averages outward normals from incident patches and publishes one octahedral value to every copy. A corner has half the weight of a straight edge. Only changes to the drawn cut update these groups. Adjacent changed ranges share an upload and abandoned submissions retain their dirty ranges. The separate GPU boundary plane costs 16Q bytes per slot, included in the terrain mesh budget. The replay field `boundary_upload_bytes` counts its updates separately from streamed `upload_bytes`. The CPU perimeter cache and join table are additional host memory.

This solves the flat triangle shading on a settled grid. It does not add geometric detail or smooth the change of shape and lighting when LOD switches. The source limit, temporal morph and material microstructure remain visible constraints.

### Trace export and frozen cut

`PlanetTerrain::request_trace_export(view)` makes the next frame run one compute pass that decodes every grid point of every patch of the selected cut with the same WESL function as the raster vertex stage (`terrain_vertex`) and rebases the raster's own index patterns, stitching included, into one flat triangle list. Culling does not apply, so patches behind the camera are included. The cut is a partition of the sphere, so far terrain is present but coarse: refinement follows the views, and on the Säntis closeup every selected patch's bounding sphere still touches the frustum. `trace_geometry()` then returns it as the path tracer's `trace::TraceGeometry`: positions at 12 bytes per vertex and u32 indices (`BLAS_INPUT` when the device has ray query), 64-byte attribute records (radial, height, weighted snow, shape normal, region offset and coverage), an 80-byte constants buffer (body axes, alpine anchor and radius, whether vertices carry snow state), counts, the view, and the export frame as its generation. Terrain registers `trace::hit` (`trace_hit.wesl`): it interpolates those attributes at a hit and calls `evaluate_terrain` and `face_viewer`, the same functions `terrain_fs` calls; sky occlusion, the screen-space shadow and `alpine_extra_radiance` are left out because the tracer computes that light. Positions are relative to the camera at export time, so request again after it moves. `set_frozen(true)` stops selection, streaming and slot replacement; the raster keeps drawing the held cut with live cameras, so rays and raster see the same triangles. The raster index buffer is also bound as storage to be read here.

Measured on the Säntis closeup at 1920×1080 (M3 Max, final cut): 1792 patches, 517,888 vertices, 909,721 triangles (917,504 before stitching), 0.44 ms p50 and 0.85 ms p99 GPU for the pass when exporting every frame, about 57 MB of export buffers. Not covered: a wide (32-bit) index grid, the exported attributes through `evaluate_terrain`, and an acceleration structure built from these buffers.

### Summit working set, 2026-12-12

How far does lifting the draw cap take this layout? A CPU-only sweep used the surface probe in the [capture log](../../docs/plans/snow-panorama.md#capture-log). Use the final 1920×1080 camera pose from its capture report and the cooked catalog. Expose every tile as `Residency::Ready`, use the real `max_projected_error`, start a fresh selector with a 2 px target and unlimited checks and triangles for each row, then run `BalancedCut`. The cold selection has no hysteresis history. Each replacement needs all four children in addition to the six permanent roots.

| Draw cap | Group limit | Drawn | Resident slots needed | Maximum drawn error |
|---:|---:|---:|---:|---:|
| 768 | 543 | 768 | 1,498 | 10.566338 px |
| 10,000 | 543 | 1,328 | 2,178 | 5.561944 px |
| 10,000 | 900 | 2,344 | 3,606 | 3.004660 px |
| 10,000 | 1,200 | 3,201 | 4,806 | 2.020611 px |
| 100,000 | Unlimited | 3,222 | 4,834 | 1.999422 px |

The first row reproduces the settled Explorer metric on the layout that stored a position in every sample. The last row's 53,450,440 bytes included those positions. Of those 4,834 patches, 1,390 have no snow, 347 have uniform nonzero state and 3,097 have varying state in this synthetic bake. The page is now 4 or 12 bytes per sample, with one shared cell table. That sweep was not repeated. Sampled ancestor fallback and independently allocated optical data are still open. The selector measures deviation from the cooked surface. It cannot detect missing geological or snow detail.

## Regional elevation

Prepare one or more georeferenced GeoTIFFs with [prepare_region.py](tools/prepare_region.py). The tool accepts ZIPs containing a single GeoTIFF, reprojects to a bounded EPSG:4326 raster, and writes metres of elevation as little-endian float32 samples and a JSON sidecar. Crop bounds are west, south, east, north in degrees. Supply tiles in priority order, highest priority last. Missing pixels fall back to lower-priority inputs.

```sh
uv run crates/terrain/tools/prepare_region.py \
  --output target/regional-elevation/rosengarten.f32 \
  --bounds 11.42 46.27 11.92 46.64 \
  --source 'Tarquini et al. (2023), TINITALY 1.1, INGV, https://doi.org/10.13127/tinitaly/1.1 (CC BY 4.0)' \
  target/regional-elevation/tinitaly/*.zip
cargo run --release -p terrain --features heightmap --bin cook-elevation -- \
  lab/data/earth_elevation.png target/regional-elevation/rosengarten-terrain \
  --quads 16 --base-level 5 --levels 16 --region target/regional-elevation/rosengarten.f32
```

For Rosengarten, place TINITALY tiles `w51065_s10`, `w51070_s10`, `w51565_s10`, and `w51570_s10` in the illustrated input directory. The 10 m bare-earth DEM is by S. Tarquini, I. Isola, M. Favalli, A. Battistini, and G. Dotta, published by INGV under CC BY 4.0. This recipe crops and resamples their data. [Dataset and attribution](https://doi.org/10.13127/tinitaly/1.1) · [Official tile downloads](https://tinitaly.pi.ingv.it/Download_Area1_1.html)

For areas of thousands of swissALTI3D tiles, [prepare_swissalti3d.py](tools/prepare_swissalti3d.py) lists the newest 2 m tile of each square kilometre through the swisstopo STAC API, caches the downloads, box-averages each tile on its own LV95 grid and reprojects the mosaic once. Samples outside Switzerland are left missing for a lower-priority raster to fill. The Säntis view region below took 6,980 tiles (8.35 GB) and gives a 14,400 × 9,600 raster.

```sh
uv run crates/terrain/tools/prepare_swissalti3d.py \
  --output target/regional-elevation/saentis-view.f32 \
  --bounds 8.8 46.6 10.0 47.4 --arc-seconds 0.3 --block 4 \
  --cache target/elevation-src/swissalti3d-2m
```

Repeat `--region` to composite multiple rasters, highest priority last. The cooker fades through missing samples and blends overlay edges over 2,500 m by default. Set `--blend-width-m` to change that distance. `--base-level` gives the global hierarchy a minimum depth, while regions refine to `--levels`. Leave room in the crop for the blend. Use a global DEM of the same planet for geographically coherent distant terrain. This recipe uses the simulator export as a placeholder outside the Rosengarten crop. Regional attributions accompany the cooked catalog in `regional-sources.json`.

At startup, `ElevationAsset::load` reads the catalog and the six root patches through host I/O. Each frame, `StreamingElevation::begin_frame` publishes completed work, `lod::Selector` chooses a resident cut, and `StreamingElevation::request` queues missing detail through the host. The cache validates pages before publishing their four children together, reserves bytes for pending work, and retains selected patches and their fallback ancestors. An I/O error leaves the parent available while the child page waits for retry.

`BalancedCut` preserves mixed-resolution detail up to the largest transition ratio exactly representable in the patch grid: `log2(quads)` levels, or four levels for the usual 16-quad patches. It coarsens only boundaries beyond that exact geometric limit. `patch_indices` removes intermediate vertices from the finer edge so its triangles meet the coarse edge at the same dyadic vertices. Retain the selected cut’s ancestors through rendering. The CPU tests check mesh orientation and coverage for exact transition-ratio combinations, and compare baked seam vertices across both resolution and cube-face boundaries.

For GPU rendering the mesh pool already holds the displayed cut and fallback ancestors. `request_uploads` retains CPU pages still needed by upload requests. It can evict the CPU copy of a displayed patch while its GPU slot remains protected. With both copies pinned a full 361-page CPU cache stopped all reads in a 4,096-patch test despite 64 pending requests. CPU-only callers still use `request` and retain their fallback paths. The selector also reports rejected splits at the actual draw and triangle limits. A complete group may exceed a budget even when one draw still fits.

The CPU replay exercises two cameras and measures selection and balancing. Its reservation covers height payloads and pending pages. Catalog metadata and host I/O buffers are accounted separately.

`PlanetTerrain` takes a loaded asset, a body-fixed space, and the terrain budgets. Install `Lighting` before adding the feature. Terrain uses the standard HDR and depth targets, and casts and receives directional shadows through lighting's virtual shadow maps. Patches are frustum-culled on the GPU, one indirect draw per stitched patch, and the forward pass writes motion vectors. Occlusion culling is not used. The feature keeps a bounded surface page pool and a bounded, least-recently used cache of shared stitched index patterns sized from the selection budget. Indirect draws use a patch-local index plus a base vertex. Grids through 128 quads use 16-bit indices. The 256-quad grid needs 32 bits. The selection reserves complete child groups including the off-camera siblings needed for later descent. Only unprotected slots can be reclaimed, in age and key order. Uploads enter the drawable set after the frame is submitted. Roots and active fallback ancestors stay resident. `TerrainReport` distinguishes selector depth and error, post-balancing draw depth and error, GPU residency depth, balance coarsening, stitch ratios, unfulfilled requests, and page/transfer state. The GPU test aborts a frame after recording an upload and verifies that the abandoned slots remain unavailable. It also checks for uncovered pixels while crossing a mixed-resolution cube-face edge, including an exact multi-level seam.

**Virtual shadow pages** (the only sun and moon shadow method; configured with `Lighting::set_virtual_shadows`). In `Phase::ShadowPages` terrain bins its patches into the pages lighting listed (`cull::Binner`, up to 2^20 patch-page pairs) and draws them with `terrain_page_vs` (`page.wesl`): positions as in the depth prepass, placed and clipped by `vsm_page_vertex`, one multi-draw. It needs `CLIP_DISTANCES` and `INDIRECT_FIRST_INSTANCE`. Each frame it compares its drawn patches (key, mesh slot, stitched index range) with last frame's and reports the bounds of those that appeared or vanished in `ShadowCasterChanges`; a patch without a published bound drops every cached page. The depth prepass always runs, in `Phase::Prepass`, so lighting can mark the pages it needs from it, and culling moved to `Phase::Cull`. `terrain_fs` passes a `ShadowReceiver`: the point lifted onto the smooth surface by the interpolated terminator lift (three extra varyings) and the flat facet normal from screen derivatives.

Far sun shadows come from the same pages: the clipmap's coarse levels cover the distance. Removed on 2026-12-13 (pre-removal snapshot: commit 6462d7d): the sun horizon map (`TerrainSettings::horizon`), the screen-space shadow and the cascade atlas draws.

[Explorer](../../apps/explorer/README.md#streamed-terrain) exposes a window, PNG capture, LOD colors, and a reproducible GPU replay. Terrain currently uses CPU selection, realtime streaming, and a choice of the preview ramp or regional alpine materials.
