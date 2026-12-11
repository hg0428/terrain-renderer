# first-light

The week-one lab from `docs/plan.md` §3: a simulator planet rendered by our own code on wgpu 31.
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
| `first-light` | Window. Left-drag moves over the ground, right-drag turns and tilts, scroll or Q/E change altitude, W/A/S/D travel, arrows turn/tilt, 1–4 set vertical exaggeration (1×, 5×, 20×, 50×), T cycles time speed, P saves a screenshot to `lab/out/`, Esc quits. `--exit-after N` quits after N frames (smoke test). |
| `first-light shot --out F.png --lat D --lon D --alt-km A [--heading D --tilt D --exag X --time-h H --width W --height H]` | One offscreen render. Tilt 0 looks straight down, 90 at the horizon. |
| `first-light bench [--width W --height H]` | 240 frames along a fixed orbit-to-5-km path. Prints CPU and wall-clock frame times. |
| `first-light caps` | Adapter, and the features later foundations depend on. |
| `first-light stats [--out preview.png]` | Elevation statistics (hypsometry) for the heightmap. |

Time (`--time-h`) is hours since 00:00 "UTC" on the vernal equinox. The sun is overhead at longitude 0 at 12:00.

## What is in it

- **Heightmap** (`heightmap.rs`): 16-bit equirectangular export plus sidecar, using the simulator's conventions (+z north, +x through longitude 0, pixel centres). Bilinear sampling by direction, wrapping in longitude.
- **Mesh** (`mesh.rs`): a tangent-warped cube sphere, 6 × 32 × 32 chunks of 16 × 16 quads (~20 km quads on an Earth-sized planet). Vertices are f32, relative to their chunk's f64 origin. Height, direction and land-height gradient (for normals) are per vertex. Chunk edges have skirts (below).
- **Precision:** every frame the CPU computes `chunk origin − camera` in f64 and uploads it as f32. The GPU never sees absolute planet coordinates.
- **Projection:** reversed-Z, infinite far plane, Depth32Float, `Greater` compare.
- **API shape:** `Renderer::render(&FrameDesc { time, views })` takes a batch of views and an explicit time. Pipelines for every target format are created up front. Nothing reads a wall clock.
- **Shading:** placeholder. Lambert sun, an elevation/latitude/slope albedo ramp tuned to this export's hypsometry, an ocean depth ramp with a Fresnel glint, and ACES-fitted tone mapping. No atmosphere, shadows or materials.

## Tests

`cargo test -p first-light` runs 13 tests:
- 11 unit tests: map round-trip and wrap; exact face-edge sharing; outward winding; skirts; gradient solve; camera orientation; north-up/east-right projection; reversed depth; deterministic sun.
- 2 GPU tests in `tests/golden.rs`:
  - three views of the synthetic planet compared with `tests/golden/*.png`;
  - a bit-exact repeatability check.

Bless the goldens after an intended visual change:

```bash
FIRST_LIGHT_BLESS=1 cargo test -p first-light --test golden
```

On failure the test writes `*.actual.png` and `*.diff.png` to `lab/out/golden/`. The goldens were blessed on an M3 Max. The tolerance is 0.2% of pixels differing by more than 6/255, and other GPUs may need it revisited. A deliberate small change (snow tint) fails the test, at 1.2% of pixels in the orbit view. Without a GPU adapter the GPU tests print `SKIPPED` and pass.

## Findings (M3 Max, macOS 27.2, wgpu 31.0.1, 2026-12-10)

| Question | Answer | Consequence |
|---|---|---|
| 64-bit texture atomics? | Yes (`TEXTURE_INT64_ATOMIC`, `SHADER_INT64`, `SHADER_INT64_ATOMIC_MIN_MAX`) | F9's software raster can exist on the mid tier. |
| `MULTI_DRAW_INDIRECT_COUNT`? | **No** | F6 must not depend on GPU-written draw counts. |
| Bindless (`TEXTURE_BINDING_ARRAY`, `BUFFER_BINDING_ARRAY`)? | Yes; 1,000,000 binding-array elements per stage | F1's binding model is available. |
| `SUBGROUP`, `IMMEDIATES`? | Yes | |
| Timestamp queries? | `TIMESTAMP_QUERY` yes; `…_INSIDE_ENCODERS` and `…_INSIDE_PASSES` no. **Not trustworthy, see below.** | Per-pass GPU timing on Metal is an F4 question. |
| Cost of this mesh | 4.7M triangles, 1920×1080: ~1.1 ms median wall time per frame (render + submit + wait), CPU `render` ~0.06 ms | Far from a limit. Not a meaningful benchmark of anything yet. |
| First frame | 44–132 ms wall time | Not yet explained (buffer uploads, depth allocation, possibly lazy driver work). F1's prewarm work must account for it. |

**Timestamps on Metal.**
- Render-pass timestamps are sampled at start-of-vertex and end-of-fragment. They came back with end before begin in most frames.
- Bracketing the frame with one-thread compute passes gave out-of-order or implausibly small values. The likely cause is that Metal overlaps encoders that have no dependency between them.
- A wrong number is worse than none, so on Metal the window title says "n/a" and `bench` reports wall-clock time.
- Other backends use render-pass timestamps; this is untested there.
- A lead for F4: in the debug log (`RUST_LOG=first_light=debug`, before the change), |end − begin| sat around 0.5–1 ms and shrank along the bench path, in line with the wall-clock times. That suggests a systematic ordering or stage-sampling problem rather than noise. Another lead, not verified: Metal's per-command-buffer `GPUStartTime`/`GPUEndTime`, reached through the `gpu::interop` seam.

**Cracks between chunks.**
- Neighbouring chunks share edge vertices that are bit-identical in f64. Each chunk adds its own f32 camera offset, so they can round differently.
- At close range this left 1–2 background pixels per frame showing through.
- Fix: skirts, edge copies dropped by 0.2% of the chunk edge length (~600 m), drawn double-sided. They removed the cracks in the test shots and left the golden views bit-identical. They cost 50% more triangles on these small chunks.
- The real crack policy is part of F2/F7, which must also stitch neighbours at different resolutions.

## Known problems and limits

- **Detail stops at ~20 km quads.** The source data is ~28 km cells. Below a few hundred kilometres altitude the planet looks like large smooth facets, and straight triangle edges show through the ocean depth colour. Fixing this is the LOD and provider work (F7, F8), not this lab.
- The simulator's current continents are a plateau. Median land elevation is 1,248 m, so most land falls in one colour band. That is the data, not the renderer.
- Snow and land/sea boundaries have hard, faceted edges. They come from per-vertex height at 20 km spacing.
- No atmosphere, so the terminator and the limb look harsh. The orbit shots are not a quality reference.
- One flagged background pixel remains in the regional test shot, where an island's tip meets the horizon. It is probably real background visible past the silhouette, not a crack. Not proven.
- The window app is lightly tested. `--exit-after N` runs N frames and saves the last *presented* surface frame to `lab/out/window-last.png`. That was checked at 2560×1440 (Bgra8UnormSrgb, vsync) and matches the offscreen renders. The resize path is written but has not run, and no person has tried the interactive controls yet.
- The ocean sun glint is a placeholder: a blown-out white disc (specular × 40, no proper BRDF or exposure). It is not a feature.
- Golden tolerance is set from a single GPU.
