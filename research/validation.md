# Tools, benchmarks, and reference scenes

## Tools worth keeping in the loop

| Tool or source | Use it for |
|---|---|
| [First-light lab](../lab/first-light/README.md) | Existing offscreen shots, capture settings, golden images, and a reproducible camera path. Extend the harness as foundation features appear. |
| [NVIDIA FLIP](https://github.com/NVlabs/flip) | Perceptual error maps for matched stills. Pair them with a motion sequence to catch flicker, ghosting, or LOD instability. |
| [Tracy](https://github.com/wolfpld/tracy) and [Apple Metal performance tools](https://www.youtube.com/watch?v=sWQCjzG2fTg) | CPU spans and frame correlations, plus native GPU captures and timing sanity checks. Record the adapter, backend, driver or OS, and whether a number measures CPU, GPU, or wall-clock time. |
| [Khronos glTF sample assets](https://github.com/KhronosGroup/glTF-Sample-Assets) and [glTF Validator](https://github.com/KhronosGroup/glTF-Validator) | Import, material, texture, and edge-case fixtures. Check asset-level licenses before copying samples into the repo. |
| [Poly Haven](https://docs.polyhaven.com/en/faq) and [NASA Blue Marble](https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-map/) | Small, attributable reference datasets. Use a known HDR environment for light and material checks and satellite imagery for orbit-scale visual checks. |
| [SIGGRAPH 2026 Advances course](https://www.advances.realtimerendering.com/s2026/) and [AMD Advanced Rendering Research](https://gpuopen.com/advanced-rendering-research/) | Primary reading lists for periodic frontier reviews. Follow published talks and paper results into their measured workloads before adding tracker entries. |

## First benchmark set

| Exercise | What to record |
|---|---|
| **Autumn ridges, cold view to crowns** | Cold and warm frame traces, loss of visible forest area, silhouette errors, gust continuity, shadow cost, and time between finer detail being requested and drawn. [Reference](../reference-images/autumn-forest-ridges-at-sunset.png) |
| **First-person alpine meadow** | Repeatable ground-level views and lateral motion. Compare clumping, foliage translucency, overdraw, shadow work, moiré, and performance with objects visible at several depths. [Reference](../reference-images/alpine-wildflower-meadow-and-snowy-peak.png) |
| **Misty ridges and a bright camera cut** | Fog depth, indirect lighting settling time, terrain shadow continuity, and any history reset artifacts. [Reference](../reference-images/misty-autumn-ridges-under-orange-sky.png) |
| **Reflective pool, peak leaves the camera** | Match reflection and refraction behavior over a moving view. Compare extra-camera cost and the loss of detail with screen-space only. [Reference](../reference-images/reflective-alpine-pool-beneath-cloudy-peaks.png) |
| **Wet alley, many small lights** | Head-on and grazing captures, material differences, reflection stability, local-light cost, and thin transparent overlap where relevant. [Reference](../reference-images/wet-stone-alley-at-night.png) |

For each run, keep camera path, time, seed, quality preset, resource cache state, renderer revision, internal and output dimensions, and the output images or timings together. Report p50, p99, and worst frame time, plus time to first usable image. The project [stretch challenge](../docs/plan.md#reference-scene-stretch-challenges) is 1920 × 1080 output at 40 rendered frames per second. Original photographs guide appearance. Controlled scene captures with known inputs isolate regressions.

## Reference comparison workflow

1. **Name the visible difference and where it occurs.** Pin the camera, crop, time, and exposure across engine captures. Describe the symptom precisely enough to find it again, such as a distant ridge losing canopy texture or a creek reflecting too much sky at a steep viewing angle.
2. **Test the likely cause.** Use the simplest check that distinguishes competing explanations. Inspect depth, normals, coverage, or a lighting contribution when available. A temporary material override, forced LOD, or single-feature toggle can reveal which part of the renderer to change.
3. **Make a targeted change and recapture.** Keep the baseline, changed image, and reference together. Record the suspected cause, what the diagnostic showed, what changed, whether the mismatch improved, and what remains.
4. **Check the fix in motion.** Replay the same path and compare frame time and related artifacts, especially LOD transitions, shimmer, and reflections leaving the view. A later blind review can help surface remaining tells in a scene that already looks close.

For example, if the far autumn ridge looks bald, capture it with the coarse representation and again with fine crowns forced. Compare canopy coverage and silhouette. If the shape matches but the coarse view is too pale, inspect coverage-weighted color and shading separately, then recapture the same view and approach after changing the responsible input.
