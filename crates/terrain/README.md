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

## Resident surface pages

Each GPU slot holds the exact displaced positions, bare ground and optional snow in separate arrays. A hardware index plus base vertex identifies the slot and sample. The opaque shader reads ground and snow independently of position. Shadow draws only fetch the positions. This is still one slot per patch. Resolving a missing page at the vertex, sharing a larger sampling page across draws and moving the position calculation to the GPU are open.

**Storage.** The CPU converts displaced positions to the same fixed coordinates used for frame transforms. A compact point keeps all 96 low bits. When the cooked leaf spheres fit inside the cube with half extent 812 × 8192 m (with one precision step of margin), all three high words fit as digits in base 1624 in one u32. Every parent sample is also a leaf sample. The encoder checks each high word. Larger bodies use the complete 24-byte position everywhere. No edge changes precision at a transition.

| Per sample | Elevation only | Authored ground and snow |
|---|---:|---:|
| CPU decoded | 4 B | 20 B |
| GPU compact | 20 B | 36 B |
| GPU wide | 28 B | 44 B |

**Shading.** Interior normals use central differences between displaced fixed positions on the GPU. For a patch of Q quads on a side, the CPU retains 4Q boundary samples per resident slot. It groups active copies by their exact fixed position, averages outward normals from incident patches and publishes one octahedral value to every copy. A corner has half the weight of a straight edge. Only changes to the drawn cut update these groups. Adjacent changed ranges share an upload and abandoned submissions retain their dirty ranges. The separate GPU boundary plane costs 16Q bytes per slot, included in the terrain mesh budget. The replay field `boundary_upload_bytes` counts its updates separately from streamed `upload_bytes`. The CPU perimeter cache and join table are additional host memory.

This solves the flat triangle shading on a settled grid. It does not add geometric detail or smooth the change of shape and lighting when LOD switches. The source limit, temporal morph and material microstructure remain visible constraints.

### Summit working set, 2026-12-12

How far does lifting the draw cap take this layout? A CPU-only sweep used the surface probe in the [capture log](../../docs/plans/snow-panorama.md#capture-log). Use the final 1920×1080 camera pose from its capture report and the cooked catalog. Expose every tile as `Residency::Ready`, use the real `max_projected_error`, start a fresh selector with a 2 px target and unlimited checks and triangles for each row, then run `BalancedCut`. The cold selection has no hysteresis history. Each replacement needs all four children in addition to the six permanent roots.

| Draw cap | Group limit | Drawn | Resident slots needed | Maximum drawn error |
|---:|---:|---:|---:|---:|
| 768 | 543 | 768 | 1,498 | 10.566338 px |
| 10,000 | 543 | 1,328 | 2,178 | 5.561944 px |
| 10,000 | 900 | 2,344 | 3,606 | 3.004660 px |
| 10,000 | 1,200 | 3,201 | 4,806 | 2.020611 px |
| 100,000 | Unlimited | 3,222 | 4,834 | 1.999422 px |

The first row reproduces the settled Explorer metric. The last requires 53,450,440 bytes including 625 transition patterns and boundary normals. Holding both those overheads fixed, 24 MiB leaves **15.75 bytes per grid sample**, less than the 16-byte compact position alone. Of those 4,834 patches, 1,390 have no snow, 347 have uniform nonzero state and 3,097 have varying state in this synthetic bake. Uniform-state compression alone cannot close the gap. Measure shared GPU placement, sampled ancestor fallback and independently allocated optical data before increasing draw limits. The selector measures deviation from the cooked surface. It cannot detect missing geological or snow detail.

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

Repeat `--region` to composite multiple rasters, highest priority last. The cooker fades through missing samples and blends overlay edges over 2,500 m by default. Set `--blend-width-m` to change that distance. `--base-level` gives the global hierarchy a minimum depth, while regions refine to `--levels`. Leave room in the crop for the blend. Use a global DEM of the same planet for geographically coherent distant terrain. This recipe uses the simulator export as a placeholder outside the Rosengarten crop. Regional attributions accompany the cooked catalog in `regional-sources.json`.

At startup, `ElevationAsset::load` reads the catalog and the six root patches through host I/O. Each frame, `StreamingElevation::begin_frame` publishes completed work, `lod::Selector` chooses a resident cut, and `StreamingElevation::request` queues missing detail through the host. The cache validates pages before publishing their four children together, reserves bytes for pending work, and retains selected patches and their fallback ancestors. An I/O error leaves the parent available while the child page waits for retry.

`BalancedCut` preserves mixed-resolution detail up to the largest transition ratio exactly representable in the patch grid: `log2(quads)` levels, or four levels for the usual 16-quad patches. It coarsens only boundaries beyond that exact geometric limit. `patch_indices` removes intermediate vertices from the finer edge so its triangles meet the coarse edge at the same dyadic vertices. Retain the selected cut’s ancestors through rendering. The CPU tests check mesh orientation and coverage for exact transition-ratio combinations, and compare baked seam vertices across both resolution and cube-face boundaries.

The CPU replay exercises two cameras and measures selection and balancing. Its reservation covers height payloads and pending pages. Catalog metadata and host I/O buffers are accounted separately.

`PlanetTerrain` takes a loaded asset, a body-fixed space, and the terrain budgets. Install `Lighting` before adding the feature. Terrain uses the standard HDR and depth targets, and casts and receives directional shadows through the shared atlas. Patches are frustum-culled on the GPU, one indirect draw per stitched patch, and the forward pass writes motion vectors. Occlusion culling is not used. The feature keeps a bounded surface page pool and a bounded, least-recently used cache of shared stitched index patterns sized from the selection budget. Indirect draws use a patch-local index plus a base vertex. Grids through 128 quads use 16-bit indices. The 256-quad grid needs 32 bits. The selection reserves complete child groups including the off-camera siblings needed for later descent. Only unprotected slots can be reclaimed, in age and key order. Uploads enter the drawable set after the frame is submitted. Roots and active fallback ancestors stay resident. `TerrainReport` distinguishes selector depth and error, post-balancing draw depth and error, GPU residency depth, balance coarsening, stitch ratios, unfulfilled requests, and page/transfer state. The GPU test aborts a frame after recording an upload and verifies that the abandoned slots remain unavailable. It also checks for uncovered pixels while crossing a mixed-resolution cube-face edge, including an exact multi-level seam.

[Explorer](../../apps/explorer/README.md#streamed-terrain) exposes a window, PNG capture, LOD colors, and a reproducible GPU replay. Terrain currently uses CPU selection, realtime streaming, and an elevation-and-slope material.
