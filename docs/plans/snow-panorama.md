# Slice 1: Snow panorama

Status: **active, rewritten 2026-12-11** against [plan.md](../plan.md) §4 and §5. Reference photograph: `reference-images/snow-covered-alpine-ridge-panorama.png`.

## Goal

A winter mountain panorama in the explorer that a stranger has a hard time telling from a photograph, at 1920×1080 and at least 40 fps on the M3 Max, stable along a camera path. "Done" is defined in [plan.md §6](../plan.md#6-what-done-means-for-a-slice).

**We are not reproducing the photograph.** It shows what a real scene of this kind looks like, and it is where we look to name what ours is missing. The place, viewpoint and light in our scene are ours to choose. The loop for every step: put the capture beside the photograph, name the largest thing that gives ours away, fix that, look again.

All that is known about the photograph is its original title, "Swiss Alps 100km visibility mountain panorama". Its row of tilted slab peaks on the right looks like the Churfirsten seen from the Säntis, but that is a guess from the picture, and nothing depends on it.

## What makes the photograph read as real

Every capture is scored against this list. An item comes off the "gives it away" column of the log only when a side-by-side look says so. The list grows when a reviewer names something new.

| # | Element in the photograph | Needs (step) |
|---|---|---|
| 1 | **Depth.** Five or more ridge lines, one behind another, out to about 100 km. Contrast falls and colour moves to blue with distance, yet the farthest peaks still have a crisp edge against the sky | Wide-area data (10); sky tables (built); tone (11) |
| 2 | **Sky.** Deep blue overhead, pale at the horizon, no banding | Sky (built), lens (11) |
| 3 | **Valley haze.** A fog bank lies in one valley with a flat, soft top, and ridges rise out of it | A low haze layer in the atmosphere's medium (11). A true fog bank with shape is volumetrics, slice 2 |
| 4 | **Sunlit and shadowed snow.** Sunlit snow is nearly white but keeps its surface detail. Shadowed snow is clearly blue, lit by the sky, and never black | Snow material (9); sky light and occlusion (6, 7); exposure and tone (11) |
| 5 | **Snow surface.** Wind ripples, ski and foot tracks, drift edges and cornices. No square metre is smooth | Snow material and GPU refinement (4, 9) |
| 6 | **Rock.** Grey-brown limestone wherever it is too steep for snow, in bands that follow the strata, with snow on every ledge | Rock material and slope-driven snow cover (9); elevation fine enough to carry ledges (10) |
| 7 | **Forest.** Dark conifers on the middle slopes below a tree line, breaking into single trees at the edges, with white clearings | Forest cover as far-field tint and height (10). Trees as geometry are slice 2 |
| 8 | **Valley floor.** Fields, roads and buildings as fine specks that give the scale | Not planned in this slice. Likely to be named in the blind test; decide then |
| 9 | **Terrain shadows.** Ridges throw long, hard-edged shadows across snowfields, near and far | Heightfield tracing (7) |
| 10 | **Detail at every distance.** Nothing looks interpolated: near ground, mid slopes and far ridges all carry fine structure | Terrain pages and refinement (4); data (10); temporal resolve (6) |
| 11 | **The camera.** High contrast, bright highlights that roll off, a little sharpening, no visible noise, a wide 2:1 frame | Lens (11) |
| 12 | **People and their things.** A fence, a path, a few figures, a contrail | Out of scope. A panorama without them is still plausible |

This slice also carries most of the structural changes in plan §4, so later slices start from the corrected structure.

## Where it stands

Built by the earlier workstreams (W0 to W4 of the previous version of this file):

- **Captures:** repeatable offscreen captures with a metadata file, and `compare-captures` for reference, render and difference images.
- **Sky:** sky and aerial perspective from tables, a sun disc, and diffuse ambient light from the sky each frame.
- **Snow layer maths:** the layered shading code has a snow environment layer. Terrain doesn't use it; terrain is still a height-and-slope colour ramp.
- **Terrain:** streamed elevation to about 10 m, GPU frustum culling. A selected-against-drawn level mismatch was under investigation (`crates/terrain/tests/w3_investigation.rs`).
- **Data:** a written dataset plan ([alpine-snow-datasets.md](../research/alpine-snow-datasets.md)). Nothing wide-area is downloaded or cooked.

Not built: everything in the steps below.

## Steps

Each step ends with a capture at the reference view and a row in the capture log at the bottom of this file. Every step moves the picture or a measured number; the "Moves" column says which. The design behind each step is in [foundations.md](../foundations.md) (F§n).

| # | Step | Design | Moves | Done when |
|---|---|---|---|---|
| 1 | **Evidence.** A summit viewpoint of the same kind as the photograph's, a second view and sun angle that are never tuned, and a fixed camera path with a slow pan and a return turn (look away, look back). Timings drained by frame and by pass instance, with incomplete runs rejected (R2). Per-pass times and streaming measures in every capture report. A side-by-side sheet (capture beside photograph) from `compare-captures`. The three measures that can be taken from both images: contrast against distance, shadowed against sunlit snow, detail at each scale. Move capture bookkeeping out of the explorer's `main.rs`. | F§11 | Numbers: a trustworthy baseline. Picture: the right kind of view | The log has a full baseline row scored against the list above |
| 2 | **Experiments.** Ray query on the M3 (done 2026-12-11: it works, with limits; F§13). Packed vertices read by index. Seam cracks with patch-local vertices and integer heights. Cube-to-sphere mapping. Page size and pack files. The opaque-path benchmark waits for the snow patch in step 4. | F§13 | Numbers: each has a measured answer | Each answer is in its lab README and in F§13. A failed one changes the design before anything is built on it |
| 3 | **What the profile already shows.** Tile-key hashing in terrain selection and stitching. Where the 385 allocations per frame come from. What makes streaming frames cost up to 64 ms. | F§10 | Numbers: calling-thread time, allocations, worst streaming frame | Settled CPU time and allocations are down and recorded; the streaming cost is broken down by cause |
| 4 | **Scene tables and terrain in GPU pages.** Instance, geometry and material tables with terrain as the first user. Bind groups by lifetime. Height, surface-state, normal and layer pages in a pool; one grid mesh; morphing; horizon culling; a first GPU refiner; cut changes as transactions (R1); streaming in bounded pieces per frame. **A small snow patch comes forward from step 9:** a wind-loaded lip above bare rock, where one snow depth sets the silhouette, the normal, the coverage and the cast shadow. | F§3, F§4, F§9 | Picture: smooth shading, no level pops, detail below the source data. Numbers: vertex memory, streaming frame time | No pops or seams on the camera path; streaming frames fit the frame budget; the selected-against-drawn level mismatch is gone or explained |
| 5 | **The opaque path, chosen by benchmark.** The surface, material and response functions are made callable from either path. The whole lit frame is measured both ways on the snow patch and a coated mesh (F§2). If the visibility buffer wins: terrain first, then the explorer's fixture meshes through `mesh`. Motion vectors, the surface buffer and debug views come out of the resolve. Passes ordered by what they read and write. Shader reload without restart. | F§2, F§9 | Numbers: opaque cost against the forward path. Picture: debug views | Both scenes shade through the resolve at or below the forward cost measured in step 2. If the resolve loses that comparison, the design changes here |
| 6 | **Temporal core.** Jitter, temporal resolve, upscaling, history rules, screen-space ambient occlusion with bent normals. | F§7 | Picture: clean edges, contact shading. Number: frame time at a lower internal size | No shimmer on ridgelines on the camera path |
| 7 | **Heightfield tracing.** A march through the height pyramid. Far sun shadows and sky visibility, cached per tile. | F§5; [sketch](../design/lighting-and-media.md) | Picture: ridge shadows, darker valleys | Shadows at any distance with no banding at the reference view |
| 8 | **Path tracer, version 1.** Terrain and sky through the shared surface, material and lighting functions, as a mode in the explorer. | F§5 | Picture: the ground-truth image beside ours | The two images are in the capture report with their difference; the shader-against-twin tests and the twins they cover are deleted |
| 9 | **Snow and rock.** Terrain shading model: snow from depth, slope and aspect; rock with triplanar detail and stochastic tiling; sparkle that filters with distance; the snow layer's own surface reflection, grain and forward scattering; a far-field look that matches the near one. | F§8; [sketch](../design/materials.md) | Picture: the materials | Near, middle and far captures keep the same mean colour; the result agrees with the path tracer under the same light |
| 10 | **Wide-area data.** Elevation to the horizon, snow depth and forest cover, cooked into pages by a cooker that uses all cores. Forest as a far-field tint and height. | F§4; [dataset plan](../research/alpine-snow-datasets.md) | Picture: distant ranges | Distant silhouettes are real terrain with no missing coarse data. Location chosen 2026-12-11: the Säntis, eastern Switzerland (see below). Needs the owner's go-ahead for the download, about 8 to 10 GB |
| 11 | **Sky and lens.** A low haze layer in the medium, specular sky light, the sky's full-screen copy removed, sky updates spread over frames, a twilight check image, auto-exposure, bloom, display transform with grading and sharpening. | F§6; [sketch](../design/post.md) | Picture: exposure and tone | The capture can sit beside the photograph without an exposure or tone excuse |
| 12 | **Budget and blind test.** Every pipeline compiled before the first frame. Frame time, memory and allocations along the camera path. Runs with budgets cut to half and a quarter, and with delayed and failed page requests. The frame report says what was degraded. The blind test of plan §6, with every reason given written into the log. | F§9, F§11; plan §6, §8 | Numbers: the budget table, filled in | Plan §6 is met and the register in plan §7 is updated |

Step 10 depends only on the download, so it can run beside steps 3 to 9.

**Where the scene is.** The Säntis (47.249°N, 9.343°E, 2,502 m), the dataset plan's first recommendation. Reasons: limestone with snow on ledges, a valley that fills with fog, ridge lines out past 100 km, and one country's open data for everything near (swissALTI3D at 2 m, Copernicus GLO-30 beyond). It is the same kind of place as the photograph, which makes the side-by-side fair; it does not have to be the same place. Until that data is cooked, captures use the Dolomites data already on disk (`apps/explorer/scenes/summit-panorama.json`, from the Kesselkogel looking east), which ends about 20 km from the camera.

## Not in this slice

- Trees as geometry, impostors, wind (slice 2).
- Clouds, volumetric fog, water, local lights.
- Cluster geometry and imported assets (slice 2).
- Hardware ray-traced lighting in the real-time frame. Step 2 only finds out whether it works.

## Working rules

- No scene-specific shader, photo projection or image compositing. Everything added is the general system.
- Other sessions edit this checkout. Don't revert or overwrite work you didn't write; say so when a failure comes from someone else's change.
- `./check.sh` passes before a step is called done.

## Capture log

| Date | Step | Capture | CPU p50 / p99 ms | GPU p50 / p99 ms | What gives it away, beside the photograph |
|---|---|---|---|---|---|
| 2026-12-11 | 1 (partial) | `target/check/snow-panorama.png`, from `./check.sh` | 6.7 / 20.0 | 8.8 / 81.8 | The viewpoint is wrong: a valley floor looking up at one ridge, where the photograph looks across and down from a summit. No snow or rock: a green and tan colour ramp. No distant ranges, no valley haze, no visible ridge shadows. Smooth low-detail terrain. A dark wedge in the bottom-left corner is unexplained. |
| 2026-12-11 | 1 (partial), second run | same command | 1.8 / 9.9 | 2.9 / 12.0 | Same picture. The figures differ from the first row only because less was streaming (files were already cached): worst CPU frame 81 ms, worst GPU frame 93 ms. |
| 2026-12-11 | 1 (partial), summit view | `summit-panorama.json`, now the view `./check.sh` captures | 1.8 / 8.7 | 2.5 / 4.1 | Scored against the list. **1 Depth:** three ridge lines, then the data ends at about 20 km and a flat blue band of bare planet shows at the horizon. **2 Sky:** plausible. **3 Haze:** none in the valleys. **4, 5 Snow:** none; a tan and green ramp. **6 Rock, 7 Forest, 8 Valley floor:** none. **9 Shadows:** one cast shadow in the foreground that stops at a straight edge; none beyond. **10 Detail:** the largest tell. Every terrain cell is a visible flat facet tens of metres across, and ridgelines are stair-stepped. **11 Camera:** flat tone, no anti-aliasing. |
| 2026-12-11 | 1 (review) | `target/critic2/normal.png`, release summit, 150 extra frames | 2.65 / 7.03 | 2.52 / 3.87 | Same visual defects as the summit row above. At rest, 768 patches reach 10.55 px against a 2 px target. |
| 2026-12-11 | 1 (review) | `target/critic2/scale8.png`, increased capacity | 5.67 / 15.94 | 4.56 / 8.20 | **10 Detail** improves on the middle ridges. Foreground facets and the shadow boundary remain obvious even at 1.999 px. Other cues unchanged. |
| 2026-12-11 | 1 (review) | `target/critic2/repro1.png`, return turn, default budgets | 2.35 / 4.69 | 2.40 / 4.02 | **1 Depth** collapses. At the original camera pose the mountains vanish, leaving sky and a nearly flat planet. The final frame of a longer replay hides this failure. |
| 2026-12-11 | 1 (diagnostic) | `target/critic2/back426.png`, same return frame with sibling protection | 3.02 / 5.49 | 2.68 / 4.47 | **1 Depth** recovers. Same camera, light, exposure, budgets and replay frame 530 as the row above. The 768-patch baseline's other defects remain. GPU samples cover 460/531 frames. |
| 2026-12-11 | 1 (review check) | `target/check/snow-panorama.png` after concurrent sky changes | 1.87 / 16.12 | 2.58 / 22.95 | Same summit defects. 10.55 px reported error. Worst CPU 68.23 ms, worst GPU 75.82 ms, 103/105 GPU samples. The median gate passes. |

**Review measurements.** M3 Max, Metal, 1920×1080, Rosengarten asset and summit preset. Rows above include streaming. GPU percentiles cover the reported samples only (215/255, 393/398 and 464/531 respectively). The normal run used `EXPLORER_SETTLED_FRAMES=150`. Its settled medians were 2.487 ms CPU and 2.403 ms GPU. A separate `--pass-times` run measured terrain at 1.409 ms and sky composite at 0.356 ms. Its printed 0.007 ms whole frame is invalid (plan §7, R2).

The other runs used isolated release builds of Explorer with diagnostic changes under `target/critic2/`. Files there are local build outputs. Reproduce from the settings and path below. Use the trace for frame indices, since the diagnostic path repurposes the extra-frame loop and the early stop leaves the requested length in the sidecar.

- **Capacity sweep.** Multiply draw, triangle, selection-check, height-cache and mesh budgets together. Leave requests and uploads unchanged. Allow up to 1,400 frames to settle, then run 90 more. At 1×, 2×, 4× and 8× the submitted cuts contained 768, 1,536, 3,072 and 3,222 patches. Reported errors were 10.55, 4.86, 2.13 and 1.999 px. Settled CPU medians were 3.28, 4.39, 4.99 and 5.82 ms, GPU medians 2.71, 3.51, 4.37 and 4.56 ms. One run per setting. The 1× PNG matched the normal run. This measures the current implementation, not a minimum memory requirement.
- **Return turn.** Hold the summit up to 360 frames or until refinement ends. At fixed 1/60 s steps yaw +180° over 120 frames, hold 180, reverse over 120, hold 240. Keep position, pitch, sun and exposure fixed. Record every cut, including the first frame back below 100 patches if it occurs. Three runs stopped there at 39, 33 and 38 patches, all at maximum drawn level 4 with level 16 resident. A full run dropped to 31 after returning and recovered after 17 frames. In a diagnostic variant protecting siblings along each touched ancestor path, all three full runs stayed at or above 766 patches during the return hold and settled after eight frames. Large transient projected errors remained. This is evidence for R1, not a shipping fix.
- **Memory pressure.** Repeat the full turn changing only the 24 MiB mesh pool to 12 or 6 MiB. Neither run settled in 1,020 frames. The last 240 stationary frames uploaded 49,603,960 and 32,899,760 bytes respectively, with no page failures. The 12 MiB run ended at 48 patches. Test this during the page design, before step 12.

The local sheet `target/critic2/return-comparison.png` shows the failure, the diagnostic variant and the amplified difference. Against the settled summit, 1,435,689 of 2,073,600 pixels changed in the failure and 602 changed in the variant. The unmodified terrain code's full-turn final image differed by zero pixels. These are encoded PNG differences, not a perceptual score.

Notes on the first row:
- The capture runs until terrain streaming settles (106 frames), so every figure in this row, the medians included, is for frames that were streaming. The worst CPU frame was 64 ms.
- A settled frame at this view, measured the same day with `--pass-times`: GPU 2.8 ms, CPU 2.1 to 2.9 ms. Forward terrain is 1.8 ms of the GPU time.
- Settled frames make about 385 heap allocations each (364 and 385 over two frames in this run; 385 again over 120 settled frames later the same day).
- The two rows show that this capture's timing depends on how much it streams. Until step 1 gives it a fixed camera path with cold and warm runs reported apart, its medians are not comparable between runs.
- The first two rows are from a valley-floor view (`rosengarten-reference.json`), which was made for a different photograph. The third is the first from a summit.
- At the summit view the terrain reports a drawn error of 10.6 pixels against a target of 2, with its budget of 768 patches used up. From a summit far more ground is in view than the budget covers. Steps 3 and 4 own this.
- Step 1 isn't done: it still needs a fixed camera path so settled and streaming frames are reported apart, the side-by-side sheet, and the three measures.
