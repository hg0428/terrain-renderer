# Planetary elevation assets

The cooker reads elevations in metres, samples the shared cube-sphere grid, and builds complete sibling pages. The catalog contains a bound for each subtree and a conservative mesh deviation in metres. The cooker measures deviations between nested Cartesian triangle meshes and accumulates the bound down to the finest cooked mesh. The finest level is only as accurate as the input samples and the chosen grid.

```sh
mkdir -p target/elevation
cargo run --release -p terrain --features heightmap --bin cook-elevation -- \
  lab/data/earth_elevation.png target/elevation/earth --quads 16 --levels 6
cargo run --release -p terrain --example stream_elevation -- target/elevation/earth
```

The PNG uses the simulator’s 16-bit grayscale export and its JSON sidecar. The cooker requires a new output directory and publishes the catalog after the pages. Applications with another source can call `cook::bake` with their own elevation function and refine only selected regions.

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

`PlanetTerrain` takes a loaded asset, a body-fixed space, and the terrain budgets. Install `Lighting` before adding the feature. Terrain uses the standard HDR and depth targets, and casts and receives directional shadows through the shared atlas. Patches are frustum-culled on the GPU, one indirect draw per stitched patch, and the forward pass writes motion vectors. Occlusion culling is not used. The feature keeps a bounded vertex arena and a bounded, least-recently used cache of shared stitched index patterns sized from the selection budget. Uploads enter the drawable set after the frame is submitted. Roots and active fallback ancestors stay resident. `TerrainReport` distinguishes selector depth and error, post-balancing draw depth and error, GPU residency depth, balance coarsening, stitch ratios, unfulfilled requests, and page/transfer state. The GPU test aborts a frame after recording an upload and verifies that the abandoned slots remain unavailable. It also checks for uncovered pixels while crossing a mixed-resolution cube-face edge, including an exact multi-level seam.

[Explorer](../../apps/explorer/README.md#streamed-terrain) exposes a window, PNG capture, LOD colors, and a reproducible GPU replay. Terrain currently uses CPU selection, realtime streaming, and an elevation-and-slope material.
