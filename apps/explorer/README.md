# Explorer material sandbox

Explore a white floor under a procedural sky, with a directional light and material spheres for comparing roughness, metallic response, and shadows.

The crate contains two binaries. Use `--bin explorer` for the viewer and capture tool, and `--bin compare-captures` for PNG comparison.

Run from the renderer workspace.

```sh
cargo run -p explorer --bin explorer
```

| Control | Action |
|---|---|
| Hold right mouse | Look around |
| W, A, S, D | Fly horizontally |
| Space, Ctrl | Move up or down |
| Shift | Fly faster |
| R | Reset the camera, lighting angle, and exposure |
| Tab | Switch between the empty floor and material fixtures |
| L | Toggle shadows |
| Left, Right arrows | Rotate the light |
| Brackets | Adjust exposure in half-stop steps |
| F5 | Reload the current file when started with `--scene`, keeping the current camera |
| P | Save the current view to `target/explorer-captures/` |
| Esc | Close the window |

## Repeatable captures and metadata

```sh
cargo run -p explorer --bin explorer -- \
  --shot target/explorer-captures/baseline.png --width 1920 --height 1080
cargo run -p explorer --bin explorer -- \
  --shot target/explorer-captures/empty.png --empty
cargo run -p explorer --bin explorer -- \
  --shot target/explorer-captures/shadows-off.png --no-shadows
cat target/explorer-captures/baseline.capture.json
```

Every saved PNG writes a JSON sidecar beside it: `baseline.png` produces `baseline.capture.json`. This includes fixed `--shot` output, terrain replay output, and interactive captures saved with P. The `explorer.capture/v1` sidecar records:

- output path (as passed and canonicalized when available), PNG format, width, height, and the internal capture resolution policy;
- the exact camera coordinate frame, position, orientation quaternion, forward vector, projection, and exposure actually used;
- fixture scene lighting or terrain-view sun parameters, including physical sun constants, effective sun direction, shadow state, and the exact atmosphere medium coefficients used by terrain captures;
- the terrain-view preset, terrain asset path, reference radius, patch grid, stitch transition limit, and a non-cryptographic FNV-1a fingerprint of the cooked asset catalog when terrain is active (the catalog carries the CRC32s for root and child height pages);
- simulation time, replay frame and timestep when applicable, and the constant `Seed(0)` frame-seed policy;
- CPU p50/p99/worst timing, per-stage p99 CPU timing, final-frame renderer counters, GPU timing when the device reports completed frames, and quiet-frame heap-allocation counts for terrain replays;
- the complete terrain report (`drawn`, `deepest`, `selected_deepest`, `selected`, `cost_draws`, `cost_triangles`, `selected_error_pixels`, `drawn_error_pixels`, `balance_coarsened`, `balance_loss_levels`, `stitched`, `max_stitch_difference`, `requests`, `awaiting_mesh_upload`, `staged_meshes`, `reads`, `failures`, `ready_pages`, `pending_pages`, `failed_pages`, `upload_bytes`, `refining`, `mesh_bytes`, `resident`, and `resident_deepest`) plus run totals for streamed captures;
- for terrain captures, heap allocations per `render` call over the frames in which streaming read and uploaded nothing (`terrain.run.quiet_frame_allocations`; absent when no frame was quiet). The allocation counter is process-wide and includes other threads, so treat it as a diagnostic rather than isolated proof of render-thread behavior;
- terrain validation status and factual issues such as non-finite or negative error values, unfinished refinement, page failures or pages still in retry backoff, selection-budget saturation while error exceeds the quality target, edge-balance coarsening, committed-resident depth below selected depth, or drawn depth below selected depth, plus the terrain quality and streaming budgets used by the capture;
- invocation arguments, platform OS/architecture, adapter/backend/driver, crate version, rustc version, git commit/branch, dirty state, renderer-scoped working-tree porcelain status, a non-cryptographic FNV-1a fingerprint of runtime source, shader, scene, manifest, and lockfile bytes as `fnv1a64:<hex>:<file-count>`, and a non-cryptographic fingerprint of the executable that rendered the capture;

The capture command uses the fixed camera and lighting in the scene and renders without a window. Interactive captures record the current camera and settings. Run `cargo run -p explorer --bin explorer -- --frames 60` for a window and presentation smoke test. Fixed terrain captures render at fixed 1/60 s steps until streaming stops refining, so host I/O latency can change the number of warmup frames and final replay timestamp; the sidecar records both. CPU/GPU percentiles are nearest-rank values over the recorded samples. Once `refining` is false, the final terrain cut and PNG are intended to be deterministic on the same backend.

A failing metadata write fails a headless capture. The image pixels are the deterministic comparison artifact; the sidecar intentionally contains wall-clock capture time and working-tree state, so do not byte-compare two sidecars as part of an image determinism check.

### Terrain error budgets

Terrain captures print the complete final terrain report and validation status. Run totals also preserve the requested/actual frame counts, optional settled-frame count, read and failure counts, uploaded bytes, staged mesh count, and peak request, mesh-upload, page-backlog, stitch, and screen-error values from the replay. Use `--max-drawn-error-pixels` to make a run exit nonzero when the final maximum drawn terrain screen error exceeds the selected budget:

```sh
cargo run --release -p explorer --bin explorer -- \
  --terrain target/regional-elevation/rosengarten-terrain \
  --terrain-view apps/explorer/scenes/rosengarten-reference.json \
  --width 1620 --height 1080 \
  --shot target/regional-elevation/rosengarten-study.png \
  --max-drawn-error-pixels 1.0
```

The image and `rosengarten-study.capture.json` are still written before the validation error is reported, so a failed run keeps the evidence needed for diagnosis. A zero threshold is valid. Without a threshold, unresolved refinement, page failures, and a deepest drawn level below the deepest selected resident level are still printed and recorded; page failure events remain fatal to headless terrain replays. Those facts identify coarse or incomplete terrain input; they do not by themselves prove whether residency, balancing, or selection caused it.

For a repeatable summit run, use the cooked Rosengarten dataset.

```sh
cargo run --release -p explorer --bin explorer -- \
  --terrain target/regional-elevation/rosengarten-terrain \
  --terrain-view apps/explorer/scenes/summit-panorama.json \
  --width 1920 --height 1080 --terrain-replay --pass-times --shot target/summit.png
```

After startup, the camera turns 180° in 120 frames, holds 180, reverses over 120, holds 240, pans 6° and back over 240, then holds 120. Steps use 1/60 s. Use `--mesh-mib 12` or `6` for pressure runs. Leave `summit-holdout.json` unchanged as an independent camera and lighting check.

`--replay-every N` also saves every Nth frame of the motion, after warmup, as `FILE.replay-STEP.png` (not during path tracing), to look for artifacts that only show while the camera moves. `--vsm` shadows the sun with virtual shadow maps instead of cascades; the printed VSM line gives pool use, the pool-pressure level bias, cache resets and peak drawn/pending pages.

The JSON sidecar has one row per terrain frame in `timing.evidence.frames`, including phase, CPU and completed GPU times, streaming counters and allocations. Frame IDs start at one. The replay index starts at zero. `retained` locates the slowest CPU and GPU images, the return with fewest patches and their available neighbours. Readback happens after timing. A timed replay fails on missing samples.

For each terrain row, `completed_reads` counts successful CPU page completions. `max_read_frames` measures the longest dispatch-to-decode interval observed by the selector in that row, or null when none completed. This excludes waiting for a mesh slot or submission. `page_evictions` and `mesh_evictions` distinguish CPU and GPU pressure. Quiet allocation samples exclude pending work, completions, failures, evictions and refinement.

Headless shots on timed devices repeat the last pose separately for pass times. `--pass-times` adds 120 ordinary settled terrain frames before motion and 120 diagnostic frames after it. `EXPLORER_SETTLED_FRAMES=N` overrides the settled count and, with profiling, the diagnostic count (minimum one). Each entry in `diagnostic_passes` identifies the diagnostic frame and submission ordinal. These timings include split submission overhead and are excluded from whole-frame statistics.

## Reference path trace

`--path-trace SAMPLES` on a fixed terrain `--shot` renders the same view with the reference path tracer (`crates/trace`) instead of raster surface shading. When terrain stops refining, the cut is frozen and exported. The tracer builds a hardware acceleration structure over the cut and adds 4 paths per pixel per frame until it reaches SAMPLES. The image is saved only once every pixel has that many. Sky, aerial perspective, bloom and tonemap run as for raster. SSAO and TAA are not added, and temporal jitter is off.

- **Options:** `--path-bounces N` (default 6), `--path-direct` (sun at the first hit only; sky light arrives only on paths that bounce, so this has none), `--path-no-sky`, `--path-no-sun`.
- **Outputs:** the PNG and its `.capture.json`, which gains a `path_trace` object: samples, settings, frames and wall time spent tracing, the last frame's coverage check, and the relative standard error of pixel luminance at p50 and p95. Beside the PNG, `FILE.pathtrace.f32` holds linear radiance in nits and per-pixel standard error. The layout is given in the JSON.
- **Coverage check:** the capture fails if traced centre rays and the raster's depth disagree on more than 1% of geometry pixels. This catches a structure that misses every ray.

```sh
target/release/explorer --terrain target/saentis/saentis-snow-v5 \
  --terrain-view apps/explorer/scenes/saentis-snow-closeup.json \
  --width 1920 --height 1080 --path-trace 1024 --shot target/pathtrace/closeup-ref1024.png
```

`--linear` on a `--shot` also writes `FILE.radiance.f32`: the raster's linear radiance in nits (the HDR colour before bloom, tonemap and grading, divided by the view's pre-exposure), in the `.pathtrace.f32` layout with the fourth float 0; the sidecar's `radiance` object records the file and layout.

## Compare PNG references and renders

For different scenes use `compare-captures --photo PHOTO.png RENDER.png apps/explorer/scenes/summit-regions.json SHEET.png`. Each panel is resized to 1920 pixels wide before padding. Rectangles are [left, top, width, height] in that unpadded panel. Re-annotate when the scene changes. The JSON output uses linearized sRGB relative luminance for standard deviation in manually chosen ridge regions, mean shadow over sun in labelled snow and whole-image horizontal RMS differences at four pixel spacings. These are image statistics. The ridge bins are ordinal, the snow ratio is display-referred and detail includes aliasing. Use null for absent snow.

`compare-captures` compares two same-sized PNGs after decoding them to RGBA8. It writes an amplified visual difference image, optionally writes a contact sheet, and prints machine-readable metrics as JSON on stdout. The metrics are exact encoded-channel errors, not a perceptual metric such as FLIP. `rgb_psnr_db` is `null` for exactly matching images.

```sh
cargo run -p explorer --bin compare-captures -- \
  reference-images/snow-covered-alpine-ridge-panorama.png \
  target/explorer-captures/snow-render.png \
  target/explorer-captures/snow-diff.png \
  --contact-sheet target/explorer-captures/snow-contact.png \
  > target/explorer-captures/snow-compare.json
```

The difference image is black where pixels match. Absolute red, green, and blue channel error is multiplied by `--amplify` (default `8`) and clamped to the output range; any nonzero error has at least one output level. Alpha-channel error is blended into the diff as magenta, and the diff itself is opaque. The contact-sheet layout is `reference | render | difference` with one-pixel separators. When either input has an adjacent `.capture.json` sidecar, the comparison report links it as that image's `capture_metadata_path`, keeping the metrics tied to the render settings and provenance without embedding another copy of the sidecar.

Use the reference dimensions when a direct full-frame metric is needed. The snow panorama reference is 2048 × 1010:

```sh
cargo run --release -p explorer --bin explorer -- \
  --terrain target/regional-elevation/rosengarten-terrain \
  --terrain-view apps/explorer/scenes/rosengarten-reference.json \
  --width 2048 --height 1010 \
  --shot target/explorer-captures/snow-render.png \
  --max-drawn-error-pixels 1.0
cargo run -p explorer --bin compare-captures -- \
  reference-images/snow-covered-alpine-ridge-panorama.png \
  target/explorer-captures/snow-render.png \
  target/explorer-captures/snow-diff.png \
  --contact-sheet target/explorer-captures/snow-contact.png \
  --amplify 8 \
  > target/explorer-captures/snow-compare.json
```

Dimension mismatches, unreadable inputs, and output write failures exit nonzero. Different pixels do not make comparison fail; inspect the JSON metrics or use them in a wrapper that defines the image-quality budget.

## Add or change a fixture

Use [material-sandbox.json](scenes/material-sandbox.json) as a starting point and open your file with `cargo run -p explorer --bin explorer -- --scene path/to/scene.json`. Press F5 after editing it. A failed reload leaves the current scene available and reports the error in the terminal. The scene uses metres, a Y-up local coordinate system, and linear RGB colors. Meshes are a unit plane spanning −1 to 1 in X and Z or a sphere of radius 1, scaled and placed per object. Base color, roughness, and metallic values are in the 0–1 range. For diagnostic pairs, keep separate scene files with a shared camera and reference lighting.

Explorer hosts the shared `render-core` renderer for both the window and PNG captures. The floor and spheres are a diagnostic feature that writes the engine's HDR color and depth, with the shared tone mapping feature handling display output. Its diagnostic lighting uses GGX direct lighting, an analytic sky and reflections, and a single directional shadow map. Scene reload replaces fixture data in the existing renderer, preserving the live camera and reusing the compiled pipelines.

```sh
cargo test -p explorer
cargo run -p check-layers
```

## Streamed terrain

Open a [cooked elevation asset](../../crates/terrain/README.md) with the same window and capture tools.

```sh
cargo run -p explorer --bin explorer -- \
  --terrain target/elevation/earth
cargo run -p explorer --bin explorer -- \
  --terrain target/elevation/earth --altitude-m 9000000 --pitch -90 \
  --width 1920 --height 1080 --shot target/explorer-captures/earth-orbit.png
cargo run -p explorer --bin explorer -- \
  --terrain target/elevation/earth --terrain-flight 180 \
  --width 1920 --height 1080 --lod-colors --shot target/explorer-captures/terrain-lod.png
```

`--latitude`, `--longitude`, `--altitude-m`, and `--pitch` set the starting view and the flight endpoint. In the window, F2 colors patches by LOD. Terrain rendering uses the shared `sky` feature for atmosphere-driven background, finite sun disc, and aerial perspective, with the sun represented as a physical body at 1 AU. The headless flight reports CPU and GPU frame-time percentiles. Those timings describe the current terrain, material, sky, and shadow passes for the selected resolution and asset, and are also written to the capture sidecar when `--shot` is used.

### Alpine captures

The terrain view's optional `alpine` object selects [regional limestone and layered snow](../../crates/terrain/README.md#regional-alpine-materials). This requires a cooked surface with authored snow. Example from the renderer directory with the local simulation and regional survey available:

```sh
cargo run --release -p snow --bin snow-cook -- bake \
  --snow target/snow/final/rosengarten-10m-stagedtest/aged.snowgrid \
  --out target/alpine/staged --heightmap lab/data/earth_elevation.png \
  --region target/regional-elevation/rosengarten.f32 --base-level 5 \
  --region-level 13 --detail-level 16 --quads 16 --semantic-audit-tiles 96
cargo run --release -p explorer --bin explorer -- \
  --terrain target/alpine/staged --terrain-view apps/explorer/scenes/snow-mid.json \
  --width 1920 --height 1080 --shot target/alpine/mid.png --terrain-replay --pass-times
```

Use `snow-mid-west.json` for the same pose with higher western light and EV100 14.5. For `snow-ledge.json`, bake `target/snow/final/rosengarten-core-2p5m-production/aged.snowgrid` to `target/alpine/core` at detail level 18. These are local inputs. The 2.5 m spacing describes the snow simulation, with ground from the same TINITALY survey.

### Säntis snow detail

With the local v5 surface and its sky visibility DEM, capture the walkable drift from the renderer directory. The v6 surface (`target/saentis/saentis-snow-v6`) is the same bake with `--coarse target/climate/coarse-wide-6s`, so snow beyond the fine grid comes from the [coarse climate cook](../../crates/snow/README.md#commands); use it for `saentis-winter.json`.

```sh
cargo run --release -p explorer --bin explorer -- --terrain target/saentis/saentis-snow-v5 \
  --terrain-view apps/explorer/scenes/saentis-snow-closeup.json \
  --width 1920 --height 1080 --pass-times --shot target/saentis/drift.png
```

The optional `first_shadow_split_m` sets the first cascade boundary independently of total sun shadow reach. This view uses 90 m and 45 km. Omitting it retains automatic spacing. Check both the crest shadow and the middle distance when adjusting it.

### Snow sandbox

A procedural test terrain for comparing snow at every scale without survey data. [`tools/snow-sandbox/sandbox.py`](../../tools/snow-sandbox/sandbox.py) samples one height function into three rasters. It places a carved horn, an arête, a mesa with a cliff band, a dome, a flat plain and basin, rolling hills, and a 3.2 km near zone with a knoll and a steep sunlit hill face. The floor sits at 1,600 m inside the Swiss climate forcing, so the climate cook covers it fully. The 2 m weather cook runs on the near zone. Build it from the renderer directory (about 10 minutes):

```sh
uv run --no-project --with numpy python -I tools/snow-sandbox/sandbox.py target/sandbox/rasters
cargo run --release -p snow --bin snow-cook -- coarse --forcing target/climate/saentis-forcing.json \
  --raster target/sandbox/rasters/wide.f32 --crop 7.7056 46.5803 8.4944 47.1197 \
  --out target/sandbox/coarse --block 2
cargo run --release -p snow --bin snow-cook -- simulate --terrain target/sandbox/rasters/near.f32 \
  --crop 8.0795 46.8217 8.1205 46.8495 --spacing-m 2 \
  --scenario target/saentis/weather-c1/scenario.json --out target/sandbox/weather
cargo run --release -p snow --bin snow-cook -- bake --snow target/sandbox/weather/final.snowgrid \
  --out target/sandbox/asset --region target/sandbox/rasters/wide.f32 \
  --region target/sandbox/rasters/mid.f32 --region target/sandbox/rasters/near.f32 \
  --region-levels 15,17,18 --detail-level 18 --base-level 3 --coarse target/sandbox/coarse
```

Views: `sandbox-macro` (0.6 m above the plain), `sandbox-walk`, `sandbox-lee` (steep sunlit hill face), `sandbox-ridge` (arête from 25 m), `sandbox-summit` (panorama from the horn) and `sandbox-far` (22° telephoto of the horn from 10 km). Use `--snow-form` on any of them to try surface forms.

### Powder reference controls

[09](scenes/powder-09.json) looks across two overlapping mounds. [12](scenes/powder-12.json) looks into a broad scoop. The [generator](../../tools/snow-sandbox/powder.py) authors the supporting terrain in metres under one snowfall scenario. Both use the standard cooker, surface pages and renderer. These are separate test assets. They measure appearance and framing. The snow solver has yet to generate these landforms unaided.

Run from the renderer directory with Python, NumPy and Pillow. Use a fresh output folder for each cook. Keep the capture names below for the crop configurations.

```sh
cargo build --release -p explorer --bin explorer -p snow --bin snow-cook
out=target/powder-study
form='rms_mm=1.5,wavelength_m=0.095,hurst=0.72,crest=-0.25,elongation=1.6,azimuth=85,presence=1,regularity=0'
for n in 09 12; do
  python3 tools/snow-sandbox/powder.py "$n" "$out/controls/$n" || break
  target/release/explorer --terrain "$out/controls/$n/asset" --terrain-view "apps/explorer/scenes/powder-$n.json" \
    --width 1620 --height 1080 --linear --shot "$out/study$n.png" || break
  target/release/explorer --terrain "$out/controls/$n/asset" --terrain-view "apps/explorer/scenes/powder-$n.json" \
    --width 1620 --height 1080 --linear --shot "$out/extra$n.png" --snow-form "$form" || break
  python3 tools/reference-study/texture.py --config "tools/snow-sandbox/powder-$n.texture.json" --out "$out/metrics$n" || break
done
```

Repeat without `--linear` and add `--pass-times` for settled timings. The 3:2 framing approximates the photos. Keep performance runs at 1920×1080 separate. Photo pixel footprints are estimates. Recheck crop boxes after camera or geometry changes. [Interpretation and next tests](../../docs/plans/snow-panorama.md#powder-texture-review).

### Limestone ledge and ridge

Reproduce the [authored relief](../../crates/terrain/README.md#authored-limestone-relief) experiment from the renderer directory using the local TINITALY survey and global elevation PNG. Use an unused output directory. The prescribed 10 m ripple wavelength resolves on the 2 m snow grid.

```sh
d=target/limestone
mkdir -p "$d"
cargo build --release -p snow -p terrain -p explorer --features terrain/heightmap --bins
target/release/refine-limestone target/regional-elevation/rosengarten.f32 \
  crates/terrain/examples/limestone-relief.json "$d/rock.f32"
target/release/snow-cook simulate --terrain "$d/rock.f32" \
  --crop 11.657 46.446 11.683 46.464 --spacing-m 2 \
  --seed 42 --wind-deg 235 --ripple-wavelength-m 10 --out "$d/weather"
target/release/snow-cook bake --snow "$d/weather/aged.snowgrid" --out "$d/asset" \
  --heightmap lab/data/earth_elevation.png --region target/regional-elevation/rosengarten.f32 \
  --region "$d/rock.f32" --blend-width-m 180 --base-level 6 --region-level 14 \
  --detail-level 20 --quads 8 --semantic-audit-tiles 128
target/release/explorer --terrain "$d/asset" --mesh-mib 48 \
  --terrain-view apps/explorer/scenes/limestone-ledge.json \
  --width 1920 --height 1080 --terrain-replay --pass-times --shot "$d/ledge.png"
target/release/explorer --terrain "$d/asset" --mesh-mib 48 \
  --terrain-view apps/explorer/scenes/limestone-ridge.json \
  --width 1920 --height 1080 --pass-times --shot "$d/ridge.png"
```

For a control, run the same simulation on the original survey and omit the second region during baking. Keep the same view, grid and mesh pool. The optional view field `patch_budget` sets the visible patch limit, with triangle capacity for that many full patches and two selection checks per patch. For small grids Explorer scales simultaneous reads with page size up to 32 groups. GPU storage remains independently bounded by `--mesh-mib`. Omitting the patch budget preserves the standard selector settings.

## Compare a terrain reference

Use `--terrain-view` with a JSON preset to save the camera and lighting together. Camera heading and sun azimuth are degrees clockwise from geographic north. Pitch and sun elevation are positive above the local horizon. Altitude is in metres above the body's reference radius. The preset also sets vertical field of view, extraterrestrial sun illuminance at 1 AU in lux, linear RGB tint, and exposure in EV100. Use either a saved preset or the individual terrain position flags.

Set `"display": "neutral"` in a terrain view to use Khronos PBR Neutral without sharpening, contrast or saturation adjustments. Omitting the field preserves the existing photographic preset. Use linear captures to compare radiance before the output transform.

The [Rosengarten study](scenes/rosengarten-reference.json) is a provisional camera for the sunlit alpine cliffs reference. Cook the [regional terrain](../../crates/terrain/README.md#regional-elevation) first. Render at 1620 × 1080 for a composition close to the photo's aspect ratio, or at 1920 × 1080 for the render budget comparison.

```sh
cargo run --release -p explorer --bin explorer -- \
  --terrain target/regional-elevation/rosengarten-terrain \
  --terrain-view apps/explorer/scenes/rosengarten-reference.json \
  --width 1620 --height 1080 --shot target/regional-elevation/rosengarten-study.png
```
