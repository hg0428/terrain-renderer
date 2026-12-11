# first-light

The week-one lab from `docs/plan.md` §3: a simulator planet rendered by our own code. Since F1 it runs on the [`gpu`](../../crates/gpu/README.md) crate and has no wgpu dependency of its own (`cargo run -p check-layers` checks this). Since F3 the planet is a `RenderFeature` (`PlanetFeature`) on [`render-core`](../../crates/render-core): its depth buffer is a render-graph transient, its camera is placed in the planet's space, and `renderer::Renderer` is a thin lab host over `render_core::Renderer`.
Lab code has no quality bar (`docs/philosophy.md` §2). Its job is to be the harness the foundations
(F1–F13) are built and measured in, and to answer early hardware questions.

## Run it

From `renderer/`:

```bash
cargo run --release -p first-light
```

The default heightmap is `lab/data/earth_elevation.png` plus its `.json` sidecar, both gitignored. Without them the app falls back to a synthetic planet and prints the export command. To make one from a simulator world (simulator repo root):

```bash
./target/release/planet export WORLD --field elevation --gray16 --width 4096 --out renderer/lab/data/earth_elevation.png
```

| Command | What it does |
|---|---|
| `first-light` | Window. Left-drag moves over the ground, right-drag turns and tilts, scroll or Q/E change altitude, W/A/S/D travel, arrows turn/tilt, 1–4 set vertical exaggeration (1×, 5×, 20×, 50×), T cycles time speed, P saves a screenshot to `lab/out/`, Esc quits. `--exit-after N` quits after N frames (smoke test); add `--resize-test` to resize the window at a third and back at two thirds, failing if any frame mismatches the surface or render-target memory grows. |
| `first-light shot --out F.png --lat D --lon D --alt-km A [--heading D --tilt D --exag X --time-h H --width W --height H]` | One offscreen render. Tilt 0 looks straight down, 90 at the horizon. |
| `first-light bench [--width W --height H --views N]` | 240 frames along a fixed orbit-to-5-km path, N views per frame (default 1). Prints GPU (per submission), CPU and wall-clock frame times. |
| `first-light cracks [--width W --height H --out DIR]` | Counts background pixels showing through the terrain (crack pixels) from 64 grazing views at chunk corners over open ocean, four ways: exact or legacy positions, skirts on or off. `--out` saves every image that has any. |
| `first-light caps` | What `gpu` reports: adapter, optional features, limits, timer status. On a GPU without bindless it prints the missing features instead. |
| `first-light stats [--out preview.png]` | Elevation statistics (hypsometry) for the heightmap. |

Every command also takes `--no-skirts` (drop the skirts under chunk edges) and `--legacy-positions` (the pre-F2 f32 chunk offsets; for comparison only).

Time (`--time-h`) is hours since 00:00 "UTC" on the vernal equinox. The sun is overhead at longitude 0 at 12:00.

## What is in it

- **Heightmap** (`heightmap.rs`): 16-bit equirectangular export plus sidecar, using the simulator's conventions (+z north, +x through longitude 0, pixel centres). Bilinear sampling by direction, wrapping in longitude.
- **Mesh** (`mesh.rs`): a tangent-warped cube sphere, 6 × 32 × 32 chunks of 16 × 16 quads (~20 km quads on an Earth-sized planet). Height, direction and land-height gradient (for normals) are per vertex. Chunk edges have skirts (below); skirt triangles come after all surface triangles, so they can be left out of the draw.
- **Precision (F2, [decision 0004](../../docs/decisions/0004-precision.md)):** each chunk origin is a `precision::GpuPos`, aligned to its local unit and uploaded once. Each vertex stores its sea-level position as an exact i32 offset from it (`Sint32x3`); one shift (6, a local unit of 0.12 mm) covers every chunk. Each view carries one `FrameView` (the camera in the planet's frame; the planet doesn't rotate, so that is the world frame). The vertex shader adds the offset exactly (`fixed3_add_local`) and converts to render space once (`frame_to_render`), and clip position is `@invariant`. The CPU does no per-chunk work per view. The old form (f32 offset per vertex, added to a per-chunk f32 origin) remains as `--legacy-positions`, only for comparison. It is not the pre-F2 code: its chunk origins are aligned and converted on the GPU. Its f32 offsets are a second vertex stream bound only by that pipeline, so the exact path's vertices stay 48 bytes.
- **Projection:** reversed-Z, infinite far plane, Depth32Float, `Greater` compare.
- **API shape:** `Renderer::render(&FrameDesc { time, views })` takes a batch of views and an explicit time. Pipelines for every target format are created up front. Nothing reads a wall clock.
- **GPU layer:** everything goes through `gpu`. Group 1 holds the view array and the chunk origins (read-only storage); a 4-byte immediate selects the view for each pass. Group 0 (the bindless tables) is unused. Needs a GPU with bindless and immediates.
- **Shading:** placeholder. Lambert sun, an elevation/latitude/slope albedo ramp tuned to this export's hypsometry, an ocean depth ramp with a Fresnel glint, and ACES-fitted tone mapping. No atmosphere, shadows or materials.

## Tests

`cargo test -p first-light` runs 14 tests:
- 12 unit tests: map round-trip and wrap; exact face-edge sharing; outward winding; skirts (and that they come last); shared vertices reconstruct to the same `GpuPos` from every chunk and face; gradient solve; camera orientation; north-up/east-right projection; reversed depth; deterministic sun.
- 2 GPU tests in `tests/golden.rs`:
  - three views of the synthetic planet compared with `tests/golden/*.png` (the output also counts pixels that differ at all);
  - a bit-exact repeatability check.

Bless the goldens after an intended visual change:

```bash
FIRST_LIGHT_BLESS=1 cargo test -p first-light --test golden
```

On failure the test writes `*.actual.png` and `*.diff.png` to `lab/out/golden/`. The goldens were blessed on an M3 Max. The tolerance is 0.2% of pixels differing by more than 6/255, and other GPUs may need it revisited. A deliberate small change (snow tint) fails the test, at 1.2% of pixels in the orbit view. Without a GPU that has bindless and immediates, the GPU tests print `SKIPPED` and pass. (Before the port they needed only an adapter.)

**The port onto `gpu` (F1) is not quite bit-identical.**
- Compared with the goldens, which the pre-port renderer made: the orbit and regional views match exactly.
- In the terminator view, **one pixel** of 57,600 differs, by 1/255 in one channel.
- The pre-port build, run on the same machine the same day, matches all three exactly, so the port caused it.
- With the view index replaced by a constant (`views[0]`), the port matches exactly too. So the cause is indexing the view array by the immediate: the data are the same, and Metal compiles the floating-point code around the bounds-checked index differently.
- Storage vs uniform for the view array made no difference.
- The goldens were not re-blessed: they remain the record of the pre-port renderer.

**The port onto `render-core` (F3, 2026-12-11) changed no pixels.**
- Goldens before and after the port, same session: 1 and 3 pixels off by 1/255 in the orbit and terminator views, 0 in the regional view, identical in both builds.
- `--exit-after 120 --resize-test`: 2 resizes, 0 mismatched frames, render-target memory (host targets plus graph transients) 14.7 MB after the first frame and at the end. The old-size depth buffer is released by the graph's pool after 3 unused frames, so the app's `forget_size` call is gone.
- `bench` at 1280×720 (load average ~5): 1 view, CPU 0.058 ms and GPU 1.10 ms median; 16 views, CPU 0.32 ms and GPU 11.7 ms. These are in the range of the pre-port measurements above. It was not an alternating same-session A/B, so treat it as "no visible cost", not a precise delta.

**F2's precision port is not bit-identical either, and is not expected to be.** Positions now come from a different (exact) sum, so rasterization along some edges moves by a rounding step. Against the same goldens: orbit 1 pixel differs, terminator 3 (1 of them already moved by F1's port, so F2 added 2), regional 0, each by 1/255 in one channel. Still not re-blessed, so the goldens stay the pre-F1 record; the next intended visual change should re-bless them.

## Findings (M3 Max, macOS 27.2, wgpu 31.0.1, 2026-12-10)

| Question | Answer | Consequence |
|---|---|---|
| 64-bit texture atomics? | Yes (`TEXTURE_INT64_ATOMIC`, `SHADER_INT64`, `SHADER_INT64_ATOMIC_MIN_MAX`) | F9's software raster can exist on the mid tier. |
| `MULTI_DRAW_INDIRECT_COUNT`? | **No** | F6 must not depend on GPU-written draw counts. |
| Bindless (`TEXTURE_BINDING_ARRAY`, `BUFFER_BINDING_ARRAY`)? | Yes; 1,000,000 binding-array elements per stage | F1's binding model is available. |
| `SUBGROUP`, `IMMEDIATES`? | Yes | |
| Timestamp queries? | `TIMESTAMP_QUERY` yes; `…_INSIDE_ENCODERS` and `…_INSIDE_PASSES` no. **Pass timestamps are wrong on Metal** (below; `lab/timing-spike`). | `gpu` times each submission with Metal command-buffer markers instead; `bench` reports them. |
| Cost of this mesh | 4.7M triangles, 1920×1080: ~1.3 ms median wall time per frame (render + submit + wait), CPU `render` ~0.13 ms. Pre-port and ported builds, same session: 1.32 vs 1.34 ms wall, 0.128 vs 0.131 ms CPU. An earlier session measured 1.1 / 0.06 ms; that gap is between sessions, not builds. | Far from a limit. Not a meaningful benchmark of anything yet. The port costs nothing measurable. |
| First frame | 44–132 ms wall time | Not yet explained (buffer uploads, depth allocation, possibly lazy driver work). F1's prewarm work must account for it. |

**Features `caps` no longer prints** (it reports through `gpu` since F1; these are the M3 Max values from before):
- yes: `BUFFER_BINDING_ARRAY`, `STORAGE_RESOURCE_BINDING_ARRAY`;
- no: `TIMESTAMP_QUERY_INSIDE_ENCODERS`, `TIMESTAMP_QUERY_INSIDE_PASSES`, `PIPELINE_CACHE`;
- limits: 1,000,000 binding-array elements and 500,000 sampler elements per stage; 16 samplers, 29 storage buffers and 96 sampled textures per stage; 8 bind groups; 256 bytes of immediates.

**Timestamps on Metal.** *Resolved by `lab/timing-spike`:* the tick is right (1 ns, calibrated), compute passes alone time correctly, render passes alone come back end-before-begin every time, and passes in one encoder overlap and reorder. `gpu` now times each submission with marker command buffers (verified against wall time within 0.06 ms), and `bench` and the window title show that. The original notes:
- Render-pass timestamps are sampled at start-of-vertex and end-of-fragment. They came back with end before begin in most frames.
- Bracketing the frame with one-thread compute passes gave out-of-order or implausibly small values. The likely cause is that Metal overlaps encoders that have no dependency between them.
- A wrong number is worse than none, so on Metal the window title says "n/a" and `bench` reports wall-clock time.
- Other backends use render-pass timestamps; this is untested there.
- A lead for F4: in the debug log (`RUST_LOG=first_light=debug`, before the change), |end − begin| sat around 0.5–1 ms and shrank along the bench path, in line with the wall-clock times. That suggests a systematic ordering or stage-sampling problem rather than noise. Another lead, not verified: Metal's per-command-buffer `GPUStartTime`/`GPUEndTime`, reached through the `gpu::interop` seam.

**Cracks between chunks.**
- Before F2, neighbouring chunks shared edge vertices that were bit-identical in f64, but each chunk added its own f32 camera offset, so they could round differently and leave background pixels showing through.
- Skirts (edge copies dropped by 0.2% of the chunk edge length, ~600 m, drawn double-sided) hid most of it, for 50% more triangles on these small chunks.
- F2 removes the cause: shared vertices are the same `GpuPos` in every chunk, so the GPU computes the same bits for them. `first-light cracks` (64 views, 1280×720, 2026-12-10):

  | Positions | Skirts | Crack pixels | Views with any |
  |---|---|---|---|
  | exact (F2) | off | 0 | 0 |
  | exact (F2) | on | 0 | 0 |
  | legacy f32 (emulates pre-F2) | off | 2663 | 18 |
  | legacy f32 (emulates pre-F2) | on | 11 | 6 |

  The legacy cracks are lines along chunk edges, and single pixels at chunk corners that skirts don't cover. An earlier version of the test, with views from 1.5–80 km, found 0 in every mode: the cracks need a camera within metres of the seam.
- Skirts stay on by default: F7's neighbours at different resolutions will still need them, or stitching.

**Cost of views (F2's measurement).** `bench --views 16`: 16 views per frame into one 1280×720 target, 240 frames, the pre-F2 build (commit `d528540` plus the `--views` flag) and the F2 build run alternately. Both have 48-byte vertices. The machine was not idle and load was not controlled (load average 7–10 during the run below, ~11–20 in an earlier one).

| Pair | CPU `render`, pre-F2 → F2 (median) | Wall time, pre-F2 → F2 (median) |
|---|---|---|
| 1 | 0.57 → 0.40 ms | 11.55 → 12.81 ms |
| 2 | 0.46 → 0.28 ms | 11.45 → 12.20 ms |
| 3 | 0.73 → 0.32 ms | 12.86 → 12.56 ms |

- **CPU:** a third to a half less with 16 views (an earlier, more loaded run agreed: 32–51% less). Pre-F2 work per view was 6,144 f64 subtractions and a 98 KB upload; F2 does one `FrameView::new` (~9 ns) and uploads 192 bytes. With 1 view the difference is within noise (0.04–0.10 ms either way).
- **GPU**, measured once `gpu` had trustworthy Metal timing (both builds with the same timer, three alternating pairs): 1 view 0.98–1.01 → 1.05–1.07 ms; 16 views 10.8–11.1 → 11.7–11.8 ms. Exact positions cost **6–9% of GPU frame time** here, where the frame is nearly all vertex work. (The wall-time comparison above couldn't separate this from noise.)

## Known problems and limits

- **Detail stops at ~20 km quads.** The source data is ~28 km cells. Below a few hundred kilometres altitude the planet looks like large smooth facets, and straight triangle edges show through the ocean depth colour. Fixing this is the LOD and provider work (F7, F8), not this lab.
- The simulator's current continents are a plateau. Median land elevation is 1,248 m, so most land falls in one colour band. That is the data, not the renderer.
- Snow and land/sea boundaries have hard, faceted edges. They come from per-vertex height at 20 km spacing.
- No atmosphere, so the terminator and the limb look harsh. The orbit shots are not a quality reference.
- The window app is lightly tested. `--exit-after N` runs N frames and saves the last *presented* surface frame to `lab/out/window-last.png`. That was checked at 2560×1440 (Bgra8UnormSrgb, vsync), before the port and again after it (150 frames through `gpu::Surface`), and matches the offscreen renders. The resize path runs in `--exit-after 120 --resize-test`. It produced frame sizes 2560×1440 → 1994×742 → 2560×1440, 0 frames mismatched the surface, and render-target memory was the same at the end as after the first frame (14.7 MB). No person has tried the interactive controls yet.
- The ocean sun glint is a placeholder: a blown-out white disc (specular × 40, no proper BRDF or exposure). It is not a feature.
- Golden tolerance is set from a single GPU.
