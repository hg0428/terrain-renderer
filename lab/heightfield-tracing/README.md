# Heightfield tracing lab

Owned experiment for snow-panorama step 7. It answers three questions in a controlled planar crop before anything is wired into production:

1. Can an exact bilinear-cell reference tracer be accelerated by a conservative min/max height pyramid without changing visibility answers?
2. Can cached far sun shadows and preintegrated sky visibility meet their quality and runtime requirements?
3. Is terrain-to-snow bounce large enough to matter, and is a single constant bounce tap a defensible approximation?

This is **not production integration**. The lab grid is a 40.96 km square orthographic crop around the Rosengarten data at 10 m spacing. It does not include Earth curvature, cube-sphere radial displacement, vegetation/building height, overhangs, production streaming/residency, or the production cascade shadow implementation.

## Current answer at a glance

| question | current evidence-backed answer |
|---|---|
| Exact hierarchical tracing | **Yes, in the planar lab.** CPU and GPU hierarchical tracers match the exact reference on validation rays. Full-screen direct tracing is nevertheless about 8 ms at 1920×1080 and is ruled out as the routine frame path. |
| Preintegrated sky visibility | **Promising positive result.** A 20 m RGBA8 sky-visibility/bent-normal cache has about 0.0035 cosine MAE at high directional sample counts, rendered combined p95 error about 0.0026 display units, and a measured marginal texture-tap cost of roughly 0.02 ms in the conservative stream benchmark. This still needs production paging, receiver-bias, temporal and holdout validation. |
| Cached/refined sun shadows | **Not ready and not within budget.** Finer 20 m horizon texels greatly reduce visual error, and distance-aware near/far ownership can reduce the refinement set in an idealised experiment. Even then the isolated sparse GPU dispatch is about 0.62 ms median in the camera view, before horizon taps, classification/compaction and production cascade interactions. A trivial same-shaped dispatch control already costs about 0.17 ms. The naive sparse-refinement architecture does not meet the 0.3 ms tap budget. |
| Snow bounce | **Real but not constant.** Shadowed-snow mean one-bounce luminance is 286 nits, mean 4.17% of skylight, p95 13.8%. The simple horizon-weighted constant approximation error is comparable to the whole signal; use the GI/probe system instead. |

## Build and reproduce

From `renderer/`:

```sh
cargo test -p heightfield-tracing --lib
cargo build --release -p heightfield-tracing

# Writes the 64 MiB source crop and builds its 42.7 MiB f32 min/max pyramid.
target/release/heightfield-tracing bake-grid \
  --cells 4096 --spacing 10 \
  --out target/heightfield-tracing/rosengarten-4096x4096-10m.grid

# Exactness/performance checks.
target/release/heightfield-tracing validate \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid --rays 2000
target/release/heightfield-tracing validate-horizon \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --positions 32 --azimuths 16 --max-distance 25000

# Exact horizon bakes. `--stride 2` is 20 m per cache texel; version-2 artifacts
# also carry the u8 upper-bound distance of the horizon-forming feature.
target/release/heightfield-tracing bake-horizon \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --azimuths 32 --stride 2 --max-distance 25000 \
  --out target/heightfield-tracing/horizon-exactdist-32x20m.horizon
target/release/heightfield-tracing measure-horizon \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --horizon target/heightfield-tracing/horizon-exactdist-32x20m.horizon \
  --positions 128 --directions 48 --quantized8

# Fixed-sun refinement stress measurement. `--cascade-distance` enables the
# idealised near/far ownership experiment and requires distance metadata.
target/release/heightfield-tracing measure-sun-refinement \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --horizon target/heightfield-tracing/horizon-exactdist-32x20m.horizon \
  --positions 512 --azimuth 200 --quantized8 --cascade-distance 1000

# Preintegrated sky-cache bake, validation, tap cost and rendered output.
target/release/heightfield-tracing bake-sky \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --texel 20 --samples 256 --offset 0.08 \
  --out target/heightfield-tracing/sky-256samples-20m-off008.sky
target/release/heightfield-tracing measure-sky \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --sky target/heightfield-tracing/sky-256samples-20m-off008.sky \
  --positions 256 --samples 256
target/release/heightfield-tracing gpu-sky-tap-bench \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --sky target/heightfield-tracing/sky-256samples-20m-off008.sky \
  --width 1920 --height 1080 --iterations 30
target/release/heightfield-tracing render \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --sky target/heightfield-tracing/sky-256samples-20m-off008.sky \
  --width 1920 --height 1080 --stem summit-skycache256-20off008-1080

# Camera-view sparse-refinement benchmark. This is intentionally pre-compacted;
# production classification/compaction/indirect dispatch is additional cost.
target/release/heightfield-tracing gpu-sparse-refinement \
  --grid target/heightfield-tracing/rosengarten-4096x4096-10m.grid \
  --horizon target/heightfield-tracing/horizon-exactdist-32x20m.horizon \
  --width 1920 --height 1080 --iterations 30 --elevation 24 --margin 1 \
  --cascade-distance 1000 --camera-view
```

Large artifacts are written under `target/heightfield-tracing/`. The 20 m/32-azimuth distance-aware horizon artifact is about 641 MiB in the lab's f32-angle serialization; it is a measurement artifact, not a proposed production memory footprint.

## What is implemented

### Heightfield core

`src/heightfield.rs` stores vertex heights over a power-of-two square grid. The surface inside a cell is the exact bilinear interpolation of its four corners. Three tracing modes exist:

- `trace_reference`: walks every horizontal leaf cell and analytically solves the ray/bilinear-surface quadratic in each cell;
- `trace_hierarchical`: root-restart min/max pyramid traversal;
- `trace_hierarchical_persistent`: persistent quadtree cursor, retaining the current level and ascending only across parent boundaries actually crossed.

The hierarchical tracers use the same analytic leaf solve as the reference. They are exact closest-hit/visibility tracers in this planar heightfield, not fixed-step marches. Horizon queries are also exact: a leaf maximises the analytic bilinear `(height - origin_z) / horizontal_distance` ratio, while pyramid nodes are skipped only when their maximum height cannot beat the best slope. Version-2 horizon bakes additionally record the horizontal distance of the horizon-maximising point, conservatively quantized upward to one u8.

### Sky, horizon cache, and rendering

`src/sky.rs` implements deterministic hemisphere samples, direct cosine-weighted visibility and bent normals, horizon-map baking/loading/sampling, preintegrated sky-cache baking/loading/sampling, and end-to-end cache error measurement.

`src/render.rs` is an offline CPU lab renderer. Primary visibility, sun visibility, direct sky visibility, and a simple one-bounce measurement all use the heightfield tracer. Materials are intentionally simple diffuse snow/rock/forest classifiers; they make light-transport errors visible and are not the slice-9 snow BRDF.

`src/gpu_bench.rs` contains isolated GPU measurements through the sanctioned `gpu` crate:

- direct hierarchical visibility/closest-hit tracing;
- a trivial-write dispatch control so small sparse-dispatch timing floors are visible;
- horizon-cache taps;
- preintegrated RGBA8 sky-cache taps using bilinear texture sampling and octahedral bent-normal decoding;
- pre-compacted sparse marginal sun-ray tracing over either a synthetic full-grid receiver lattice or primary hits from the lab camera.

## Measured results on the Rosengarten crop

Machine: the same M3 Max target used by the slice plan. Main output size: 1920×1080 (2,073,600 pixels). Grid: 4096×4096 cells at 10 m, 67,141,636 bytes of f32 heights plus 44,739,240 bytes of f32 min/max pyramid.

### Exactness and CPU cost

On 2,000 deterministic real-terrain visibility rays (`validate-persistent.out`):

| method | result |
|---|---:|
| leaf-by-leaf reference | about 102 µs/ray (102–106 µs repeated) |
| persistent hierarchical exact tracer | about 1.6 µs/ray (1.4–1.7 µs repeated) |
| fixed-step rejected approximation | about 5.6 µs/ray |
| reference/accelerated boolean mismatches | 0 / 2000 |
| maximum closest-hit distance error | 0.0 m |
| fixed-step false-lit rays | 2 / 2000 |

The miss-inclusive traversal means are 1,428 leaf tests/ray for the reference and 39.4 node tests plus 2.35 leaf tests/ray for the persistent hierarchy. On 512 long horizon queries, leaf-by-leaf exact evaluation costs 72.8 µs/query versus 13.3 µs/query for branch-and-bound, with maximum slope error 3.55e-15.

A fixed-step march is retained only as a measured rejected approximation.

### Raw horizon-cache error

The raw horizon-cache error study uses 128 positions × 48 hemisphere directions (6,144 direct binary rays), with positions almost never on cache texel centres. Cache texels are baked from a 5 cm vertical offset while validation/shading origins use a 5 cm surface-normal offset. These are therefore end-to-end shading errors including that deliberate receiver-bias mismatch; they are not pure spatial/azimuth decompositions.

For the exact hierarchical bake at 80 m texels and 16 azimuths:

| encoding | binary error | false lit | false shadow | cosine MAE | bent-normal mean error |
|---|---:|---:|---:|---:|---:|
| f32 | 1.73% | 0.716% | 1.009% | 0.00682 | 0.578° |
| conservative u8 | 2.00% | 0.521% | 1.481% | 0.00764 | 0.641° |

The u8 format uses levels 0–254 over ±90° (0.709° steps), reserves byte 255 for future no-data metadata, and rounds outward/upward. As expected, this reduces false light while adding false shadow. Angle quantization is not the dominant continuous error.

Azimuth count matters more for distant sun occlusion at 80 m texels:

| azimuths | binary error | false lit | cosine MAE | false-lit occluders ≥500 m |
|---:|---:|---:|---:|---:|
| 8 | 2.75% | 1.074% | 0.00959 | 43/6144 |
| 16 | 1.73% | 0.716% | 0.00682 | 28/6144 |
| 32 | 1.32% | 0.374% | 0.00510 | 10/6144 |

With conservative u8 at 80 m, 32 azimuths leave 17 false-lit rays/6,144, four with occluders beyond 500 m. The 16-azimuth numbers are 32 and 20. For sun-critical pages, 32 packed azimuths remain the quality target; 16 is only a memory-saving fallback.

Texel size matters at least as much. For conservative-u8 32-azimuth caches:

| texel | binary error | false lit | false shadow | cosine MAE | bent mean error |
|---:|---:|---:|---:|---:|---:|
| 80 m | 1.660% | 0.277% | 1.383% | 0.00686 | 0.559° |
| 20 m | 0.911% | 0.146% | 0.765% | 0.00494 | 0.390° |

The 20 m/32-azimuth version-2 bake took 308 s in parallel for the full crop and serializes to 671,744,160 bytes in the lab format. A production packed representation would be one angle byte plus one distance byte per azimuth texel: about 268.7 MB for this crop, or about 1 MiB for a 128×128 tile before compression/metadata. Memory and LOD hierarchy are therefore first-order production problems, not footnotes.

### Fixed-sun refinement stress measurement

`measure-sun-refinement-q8-32az*.out` evaluates uniform surface positions at one sun azimuth and elevations 5°, 10°, 20° and 30°. This is a stress distribution, not a camera-frame acceptance sample. “Residual” counts are out of 2,048 sun rays.

Without near/far cascade ownership:

| cache | margin | refined | residual false-lit | residual false-shadowed | mean node tests/refined ray |
|---|---:|---:|---:|---:|---:|
| 80 m, 32 az, u8 | 2° | 10.5% | 5 (all <500 m) | 10 | 73.2 |
| 80 m, 32 az, u8 | 4° | 19.9% | 2 (all <500 m) | 8 | 65.7 |
| 80 m, 32 az, u8 | 8° | 38.3% | 0 | 0 | 57.2 |
| 20 m, 32 az, u8 | 1° | 4.98% | 3 (two <500 m, one 500 m–2 km) | 6 | 81.8 |
| 20 m, 32 az, u8 | 2° | 10.25% | 1 (<500 m) | 2 | 74.8 |
| 20 m, 32 az, u8 | 4° | 20.1% | 0 observed | 0 observed | 66.5 |

Zero in this table means zero in this 2,048-ray sample, not a proof of strict correctness.

The distance-aware experiment then models an **idealised** near cascade: exact terrain visibility is known inside a chosen range, and a horizon-forming feature inside that range is treated as owned by the near system. The comparison converts the 3D cascade range to horizontal distance using the sun elevation. This skip is an optimistic heuristic, not a conservative proof: the cache stores the distance of each endpoint's maximum horizon, but a lower far horizon can still emerge through spatial/azimuth interpolation. A correct production variant needs a far-only horizon layer, range/uncertainty metadata bounding lower far horizons, or explicit refinement. At a 1° margin:

| ideal near range | refined | residual false-lit | residual false-shadowed | mean node tests/refined ray |
|---:|---:|---:|---:|---:|
| 500 m | 3.66% | 1, in the 500 m–2 km bin | 4 | 55.1 |
| 1 km | 3.08% | 0 observed | 4 | 50.4 |
| 2 km | 2.49% | 0 observed | 3 | 44.1 |

This is an optimistic upper-bound architecture experiment, not a claim about the current shadow cascades or a conservative algorithm. Production cascades are camera/view-distance based, currently end at about 1 km, are not exact binary ray oracles, and do not provide per-receiver occluder-distance ownership for distant receivers. The experiment nevertheless shows that correct near/far ownership is one of the few levers large enough to matter; the next experiment should use a far-only horizon layer or a conservative uncertainty representation rather than the argmax-distance skip.

### Rendered sun-cache comparison

The following compares binary sun-visibility images against an exact-sun render at 1920×1080. Both use the same preintegrated sky cache; the comparison isolates sun visibility. False-lit means cache/hybrid white where exact is black. Rates below are fractions of the 1,430,223 terrain-hit pixels.

| configuration | refined hit pixels | false-lit | false-shadowed |
|---|---:|---:|---:|
| 80 m cache, no cascade, 1° margin | 4.35% | 4,729 px / 0.331% | 28,343 px / 1.982% |
| 80 m cache, no cascade, 2° margin | 8.51% | 2,919 px / 0.204% | 18,039 px / 1.261% |
| 20 m cache, no cascade, 1° margin | 3.39% | 1,769 px / 0.124% | 2,038 px / 0.142% |
| 20 m cache, no cascade, 2° margin | 6.61% | 706 px / 0.049% | 770 px / 0.054% |
| 20 m cache, ideal 1 km ownership, 1° margin | 0.264% | 13 px / 0.00091% | 580 px / 0.041% |

The 80 m difference image contains visible terminator regions, not just isolated single-pixel noise. The 20 m image reduces most error to thin ridge/terminator features. The ideal-ownership image is close in this static view, but it depends on the oracle caveat above and still is not exactly zero-error.

### GPU cost at 1920×1080

Direct hierarchical tracing over the full synthetic receiver set (`gpu-bench-final.out`):

| mode | median | p95 | validation |
|---|---:|---:|---|
| boolean conservative | 8.28 ms | 8.57 ms | 0/768 mismatches against CPU hierarchy |
| exact closest hit | 7.99 ms | 8.71 ms | 0/768 mismatches; max hit-distance error 0.020 m |

This rules out tracing every receiver every frame at this quality on the current implementation.

The sparse benchmark measures only direct tracing of pre-compacted marginal rays. It excludes horizon lookup, classification, compaction/indirect dispatch and production integration. New reports include a trivial-write control using the same dispatch shape. On one-ray/tiny control shapes that floor is about 0.15–0.17 ms median; it is a submission/small-dispatch measurement floor, not proof of production pass overhead.

Camera-view sparse direct tracing with the 20 m cache:

| configuration | refined valid receivers | trivial floor median | sparse median | sparse p95 |
|---|---:|---:|---:|---:|
| no cascade ownership, 1° margin | 3.92% | not separately in that run | 1.18–1.41 ms | 2.33–2.39 ms |
| ideal 1 km ownership, 1° margin | 0.273% (3,902 rays) | 0.168 ms | 0.619–0.625 ms | 1.02–1.16 ms |

Even after subtracting the control floor as a rough mental adjustment, the best case is around 0.45 ms median before all missing production costs. Small sparse dispatches are latency/occupancy bound: the ideal-camera case has only 3,902 rays but up to 151 node tests on checked rays. The uniform-receiver ideal-1 km case selects 1.28% of receivers and costs 1.27–1.57 ms median, so the camera result is view-dependent rather than a general guarantee.

**Conclusion:** the current naive sparse-refinement design does not pass the 0.3 ms p95 tap budget. Production needs a different cost model: temporal/spatial amortisation of marginal rays, much tighter error-aware reconstruction, a faster lower-memory tracer, integration into a larger pass where latency is hidden, or an explicitly larger budget. It also needs the real cascade ownership contract before the idealised measurements can be used.

### Cache-tap cost

Horizon-cache taps using the 80 m cache (`gpu-tap-bench-final80.out`):

| dispatch | median | note |
|---|---:|---|
| surface-stream baseline | 0.527 ms | same synthetic input/output streams, no cache lookup |
| f32 manual sun lookup | 0.590 ms | eight scalar cache reads and shader interpolation |
| u8 3D-texture sun lookup | 0.519 ms | one trilinear texture sample; within noise of baseline |
| f32 manual 24-direction sky integration | 1.468 ms | manual lookup per sample |
| u8 3D-texture 24-direction sky integration | 1.185 ms | one texture sample per hemisphere direction |

At 32 azimuths the u8 sun lookup was 0.535 ms median, while raw 24-direction sky integration rose to 1.682 ms. The correct conclusion is not to use fewer sun azimuths; it is to avoid integrating raw horizon azimuths per pixel for diffuse sky.

The 20 m whole-crop horizon artifact exposes the memory/locality side of that conclusion. Its packed angle texture alone is 134.2 MB (distance metadata is not needed for the tap), and the lab crop has width 2049, one texel over Metal's 2048 texture-dimension limit; the benchmark crops the unused outer edge for this whole-crop artifact. Production pages would be small tiles and would not need that workaround. With synthetic receivers spread over the entire crop, the u8 sun tap cost 0.986 ms versus a 0.586 ms stream baseline. With compacted primary-hit receivers from the lab camera, the same tap cost 0.410 ms versus a 0.415 ms baseline—within noise of baseline—at 1.43 million surface taps. One of 512 checked texture pixels differed at a horizon threshold because of fixed-point texture filtering. The right interpretation is nuanced: a coherent/tiled sun horizon tap can be cheap, but large uncompressed horizon working sets are not free, and the sparse refinement dispatch remains the blocking cost either way.

### Preintegrated sky-visibility cache

Because a heightfield's surface normal is itself a function of horizontal position, broad diffuse sky visibility can be baked as a two-dimensional surface term. `SkyMap` stores cosine-weighted sky visibility and a bent normal per texel. The tested production-style packing is RGBA8: one visibility byte, two octahedral bent-normal bytes, and one reserved/page-quality byte. A 128×128 tile costs about 64 KiB before metadata, independent of the texel spacing chosen for that tile.

Resolution is the main quality knob. These CPU measurements use 64 bake/truth samples (`measure-sky-64samples-*m-truth64.out`):

| texel | parallel bake | packed crop bytes | cosine MAE | cosine p95 error | cosine max error | bent mean error | steep-slope cosine MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 m | 140.84 s | 67.14 MB | 0.00370 | 0.0140 | 0.0564 | 0.35° | 0.00740 |
| 20 m | 28.66 s | 16.79 MB | 0.00545 | 0.0196 | 0.0534 | 0.72° | 0.00991 |
| 40 m | 6.71 s | 4.20 MB | 0.00921 | 0.0337 | 0.0833 | 1.65° | 0.01871 |
| 80 m | 1.90 s | 1.05 MB | 0.01528 | 0.0556 | 0.1349 | 3.33° | 0.02908 |
| 160 m | 0.51 s | 0.26 MB | 0.02032 | 0.0675 | 0.2057 | 5.68° | 0.04626 |
| 320 m | 0.13 s | 0.07 MB | 0.02887 | 0.1036 | 0.2467 | 8.37° | 0.05703 |

Directional quadrature matters. At 20 m:

- 64-sample cache versus 128-sample truth: cosine MAE 0.00757;
- 128-sample cache versus 128-sample truth: cosine MAE 0.00424;
- 256-sample cache versus 256-sample truth: cosine MAE 0.00347;
- 256-sample cache versus 512-sample truth: cosine MAE 0.00355.

Thus 64 directional samples are not enough for the best quality; 128 are a sensible minimum and 256 are close to the measured spatial-interpolation floor in this crop. The full-crop parallel CPU bakes at 20 m took 58.1 s for 128 samples and 120.9 s for 256 samples. Those are offline bake costs, not streaming update budgets.

Receiver-bias sensitivity is small in this dataset. For the 20 m/256-sample cache baked with a 0.08 m normal offset, changing only the direct truth offset from 0.03 m to 0.12 m changed cosine MAE only from 0.003467 to 0.003481. This does not settle the production bias contract for higher-resolution snow/terrain detail, but it does show that centimetre-scale offset magnitude is not the dominant error in the 10 m Rosengarten crop.

The 256-sample, 20 m cache rendered at 1920×1080 and compared with a 128-sample direct-sky render (`summit-skycache256-20off008-1080` versus `summit-direct128-1080`):

- mean sky cosine visibility: cache 0.7882 versus direct 0.7867;
- sky-visibility display error: mean 0.00757, p95 0.02745, max 0.2549;
- combined display error: mean 0.000644, p95 0.00261, max about 0.0353;
- for comparison, the raw 32-azimuth 80 m horizon cache integrated per pixel had sky error mean 0.0236/p95 0.0824 and combined error mean 0.00202/p95 0.00784 against the same direct128 image.

The preintegrated image still smooths high-frequency creases, and maximum error remains at terrain transitions. This is one static crop, not acceptance.

The preintegrated GPU tap benchmark (`gpu-sky-tap-bench-256samples-20m.out`):

| dispatch | median | p95 |
|---|---:|---:|
| surface-stream baseline | 0.594 ms | 0.729 ms |
| preintegrated RGBA8 sky texture tap | 0.615 ms | 0.755 ms |

The median marginal cost is about **0.021 ms**, with packed GPU/CPU validation mean visibility error 5.6e-5 and mean bent-normal decode difference 0.017°. Production should reuse existing position/normal data rather than paying the synthetic stream, so this is not a final frame cost. It is strong evidence that routine diffuse sky lookup is not the bottleneck; marginal sun refinement is.

### Snow indirect measurement

`measure-indirect-final.out` uses 512 points and 32 hemisphere directions, with sunlit emitters found by the exact tracer within 1 km:

- all-point one-bounce mean luminance: 76.4 nits; p95 560 nits;
- all-point mean ratio to direct+skylight: 1.07%; p95 5.96%;
- sun-shadowed snow subset: 33 of 512 points;
- shadowed-snow bounce mean luminance: 286 nits; p95 985 nits;
- shadowed-snow mean ratio to skylight alone: 4.17%; p95 13.8%;
- crude constant/horizon-weighted bounce approximation error on that subset: mean 309 nits, comparable to the entire mean bounce signal.

Conclusion: snow bounce is visually material in shadowed snow but a single constant bounce tap is not accurate enough. The production answer belongs in the GI/probe system with terrain-coloured radiance, with heightfield visibility supplying occlusion/hit information rather than pretending to be GI.

## Current limitations and non-claims

- There is **no production integration**. Nothing here implements the production terrain pyramid, tile residency, streaming invalidation, render-graph pass or lighting shader hook.
- The tracer is planar. Production terrain positions are radial (`direction * (radius + ground_m + snow.depth_m)`), so production needs a body-local/cube-sphere formulation or a rigorously bounded tiled local-frame approximation. Earth curvature is not optional at 50–100 km.
- The bilinear-cell tracer does not by itself settle the production geometry contract. If rasterised terrain triangulates cells, production must choose triangle-pair tracing, bilinear tracing everywhere, or a conservatively padded surface and validate silhouettes/self-shadowing accordingly.
- Vertical rays are outside the horizontal tracer's hit semantics. Vertical/near-vertical rays need either a separate surface query or a robust degenerate-case contract.
- The GPU lab uses absolute planar coordinates. Its traversal epsilon had to be raised to 2 cm because a smaller f32 increment rounds away at 40 km coordinates; before that fix, marginal grazing rays iterated pathologically even though visibility often remained correct. Production must use origin-relative/tile-local ray coordinates and a precision test with long grazing rays, not copy this epsilon blindly.
- The lab crop ends at 40.96 km. The production panorama target needs real terrain to roughly 100 km; no horizon-scale validation is claimed.
- No vegetation, buildings, canopy transmission, overhangs, cliffs, caves, or local mesh occluders are represented.
- The Rosengarten crop has `snow_depth = 0`. Snow-inclusive height semantics are mandatory interface requirements (`ground_m + snow.depth_m` plus revision invalidation), but this dataset did not validate them.
- The idealised cascade-ownership experiment is not the current production cascade. Current cascades are view-distance based, end around 1 km, have finite resolution/bias, and do not act as an exact per-receiver near-occlusion oracle. Its argmax-distance skip is also not conservative because lower far horizons can hide behind nearer maxima under interpolation. The 13 false-lit-pixel render is therefore not a production acceptance result.
- Sparse-refinement GPU numbers exclude cache taps, classification/compaction, indirect dispatch, page residency and integration with the rest of the frame. They are already over budget, so missing costs make the result worse, not better.
- The sky cache and sun cache are measured on one static crop/view. The required moving-camera and holdout-scene acceptance has not been performed.
- The 0.3 ms versus 0.5 ms budget inconsistency in the source documents remains unresolved. This report treats 0.3 ms p95 at 1920×1080 as the stricter contract.

## Reproducing the core measurements

Generated artifacts live in `target/heightfield-tracing` and are not source. The current artifact set is large (about 1.9 GB), dominated by the whole-crop 20 m horizon and sky caches. Commands below assume they are run from `renderer/` after:

```bash
cargo build --release -p heightfield-tracing
HF=target/release/heightfield-tracing
OUT=target/heightfield-tracing
GRID=$OUT/rosengarten-4096x4096-10m.grid
HORIZON20=$OUT/horizon-exactdist-32x20m.horizon
SKY20=$OUT/sky-256samples-20m-off008.sky
```

Bake/validate the planar heightfield:

```bash
$HF bake-grid \
  --asset target/regional-elevation/rosengarten-terrain \
  --out $GRID --cells 4096 --spacing 10 \
  > $OUT/bake-grid-final.out
$HF validate --grid $GRID --rays 2000 > $OUT/validate-full.out
```

Bake and measure the key horizon and sky caches. These are the expensive steps: the 20 m/32-azimuth horizon bake took about five minutes on this machine and the 256-sample 20 m sky bake about two minutes.

```bash
$HF bake-horizon --grid $GRID --out $HORIZON20 \
  --stride 2 --azimuths 32 --max-distance 25000 \
  > $OUT/bake-horizon-exactdist-32x20m.out
$HF bake-sky --grid $GRID --out $SKY20 \
  --texel 20 --samples 256 --offset 0.08 \
  > $OUT/bake-sky-256samples-20m-off008.out

$HF measure-horizon --grid $GRID --horizon $HORIZON20 \
  --positions 128 --directions 48 --quantized8 \
  > $OUT/measure-horizon-exactdist-q8-32x20m.out
$HF measure-sky --grid $GRID --sky $SKY20 \
  --positions 256 --samples 256 \
  > $OUT/measure-sky-256samples-20m-off008-truth256.out
$HF measure-sun-refinement --grid $GRID --horizon $HORIZON20 \
  --positions 512 --azimuth 200 --quantized8 \
  > $OUT/measure-sun-refinement-q8-32az20dist-nocascade.out
$HF measure-sun-refinement --grid $GRID --horizon $HORIZON20 \
  --positions 512 --azimuth 200 --quantized8 --cascade-distance 1000 \
  > $OUT/measure-sun-refinement-q8-32az20dist-cascade1000.out
```

Render the exact-sun reference and the best idealised hybrid. `--sun-cache` selects the refined horizon path; omitting it keeps exact sun tracing. The exact reference's binary `sun-visibility.png` is independent of which sky cache is used.

```bash
$HF render --grid $GRID --sky $SKY20 \
  --width 1920 --height 1080 \
  --stem summit-exactsun-skycache256-20off008-1080 \
  > $OUT/summit-exactsun-skycache256-20off008-1080-render.json.out
$HF render --grid $GRID --sky $SKY20 --horizon $HORIZON20 \
  --quantized8 --sun-cache --sun-margin 1 --sun-cascade-distance 1000 \
  --width 1920 --height 1080 \
  --stem summit-hybridsun-q8-32az20dist-m1-c1000-1080 \
  > $OUT/summit-hybridsun-q8-32az20dist-m1-c1000-1080-render.json.out
$HF compare-images \
  --a $OUT/summit-hybridsun-q8-32az20dist-m1-c1000-1080-sun-visibility.png \
  --b $OUT/summit-exactsun-skycache256-20off008-1080-sun-visibility.png \
  --out $OUT/summit-hybridsun-q8-32az20dist-m1-c1000-1080-sun-diff.png \
  > $OUT/summit-hybridsun-q8-32az20dist-m1-c1000-1080-sun-diff.out
```

GPU measurements. The sparse command automatically includes the trivial-write control in current reports. Do not benchmark while compiling or running other heavy GPU/CPU work.

```bash
$HF gpu-bench --grid $GRID --width 1920 --height 1080 --iterations 30 \
  > $OUT/gpu-bench-final.out
$HF gpu-tap-bench --grid $GRID --horizon $HORIZON20 \
  --width 1920 --height 1080 --iterations 30 \
  > $OUT/gpu-tap-bench-exactdist-32x20m.out
$HF gpu-tap-bench --grid $GRID --horizon $HORIZON20 \
  --width 1920 --height 1080 --iterations 30 --camera-view \
  > $OUT/gpu-tap-bench-exactdist-32x20m-camera-compact.out
$HF gpu-sky-tap-bench --grid $GRID --sky $SKY20 \
  --width 1920 --height 1080 --iterations 30 \
  > $OUT/gpu-sky-tap-bench-256samples-20m.out
$HF gpu-sparse-refinement --grid $GRID --horizon $HORIZON20 \
  --width 1920 --height 1080 --iterations 30 \
  --azimuth 200 --elevation 24 --margin 1 --camera-view \
  > $OUT/gpu-sparse-refinement-q8-32az20dist-e24-m1-camera.out
$HF gpu-sparse-refinement --grid $GRID --horizon $HORIZON20 \
  --width 1920 --height 1080 --iterations 30 \
  --azimuth 200 --elevation 24 --margin 1 \
  --cascade-distance 1000 --camera-view \
  > $OUT/gpu-sparse-refinement-q8-32az20dist-e24-m1-cascade1000-camera-final.out
```

Indirect measurement:

```bash
$HF measure-indirect --grid $GRID --points 512 --directions 32 --distance 1000 \
  > $OUT/measure-indirect-final.out
```

The report JSON embedded in each `*.out` file is the measurement record. Image stems produce `combined`, direct sun, direct sky, sky visibility, bent normal, indirect, material, sun-hit-distance and sun-refined debug PNGs where applicable.
