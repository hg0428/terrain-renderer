# Snow-system validation report

Date of this artifact set: 2026-12-12. Measurements were collected on an Apple M3 Max MacBook Pro, macOS 27.2.1, arm64, with `rustc 1.98.0 (88d9e12ae 2026-08-18)` and `cargo 1.98.0 (797e8a9bc 2026-08-05)`. Runtime numbers are machine-dependent; determinism, mass closure and artifact hashes are the important gates.

## Honest status

The deterministic offline snow foundation is **validated and ready for integration experimentation**. It produces a real mass/depth/density/grain/crust surface, survives quantitative regression tests, bakes into the terrain asset format, mounts through the terrain asset loader, and shows the expected alpine features in matte diagnostic renders.

It is **not yet final production snow rendering**. The production renderer does not consume this asset in a finished snow BRDF here, and the model has not been field-calibrated against measured Rosengarten snow depths. Treat the results as a strong physically constrained procedural foundation, not as a validated scientific snowpack forecast.

### Pass/fail summary

| Gate | Status | Evidence |
|---|---:|---|
| Snow output contract and exact interpolation | **Pass** | `snow_state_contract_and_boundary_interpolation` passes; bake payload exactly matches pure callback at all 29,759 audited detail tiles |
| Mass conservation | **Pass** | relative f64-process closure-error magnitudes `7.3e-16` core, `8.6e-15` broad forward, `7.5e-15` reversed, `6.5e-16` high-resolution piste |
| Byte determinism | **Pass on the validation host** | independent core runs A/B are byte-identical for every snapshot; broad forward runs A/B are byte-identical; independent piste v4/repeat states are byte-identical for all nine snapshots; worker-count unit test is bit-exact |
| Wind reversal | **Pass** | opposite winds move mass centroid and deposition/stripping patterns deterministically and conservatively |
| Steep-face shedding / ledge retention | **Pass** | regression test passes; in core aged snow, 82.2% of >=50 deg cells are below 5 cm and median steep depth is 1.35 cm, while benches/couloirs retain snow |
| Deep-drift numerical stability | **Pass with physical-calibration caveat** | no isolated one-cell tower; maximum is embedded in a contiguous avalanche/couloir fill. Magnitudes are high-end and not field-calibrated |
| Track formation and ageing | **Pass at validated resolution** | continuous sharp/faint tracks are visible in the 0.25 m piste control; conservative depth/density changes are measured |
| Ripple/sastrugi formation | **Pass at validated resolution** | 6 m control produces a 5.47 cm fundamental amplitude and visible cross-lit relief; it is real mass displacement |
| Real asset bake and mount | **Pass** | 52,178 tiles / 13,044 pages / 287.6 MiB; zero semantic mismatches; zero shared-edge discontinuity; mount validation succeeds |
| Production shading / BRDF / vegetation / atmosphere | **Not done** | matte lab renderer only |
| Measured field-data validation | **Not done** | no observed snow-depth or avalanche dataset was assimilated |
| Sub-cell tracks and far-field snow detail | **Not done** | requires future semantic/detail channels, not fake normal maps |

## Canonical artifacts

Canonical simulation/asset outputs:

- `target/snow/final/rosengarten-core-2p5m-production` — 2.5 m real Rosengarten core crop;
- `target/snow/final/rosengarten-core-2p5m-production-b` — independent byte-identical core repeat;
- `target/snow/final/rosengarten-10m-production-a` — broad forward determinism/reference run;
- `target/snow/final/rosengarten-10m-production-b` — independent byte-identical forward repeat;
- `target/snow/final/rosengarten-10m-production-reversed` — reversed-wind control;
- `target/snow/final/rosengarten-10m-boundary-curtain` plus `broad-boundary-curtain-comparison-{fresh,wind-loaded,aged}.json` — open-boundary sensitivity control;
- `target/snow/final/piste-highres-v4` — 0.25 m track/ripple resolution control;
- `target/snow/final/piste-highres-v4-repeat` — independent byte-identical piste repeat with the final binary;
- `target/snow/final/rosengarten-core-snow-asset` — baked mountable terrain asset;
- `target/snow/final/rosengarten-core-snow-asset-repeat` — independent byte-identical bake repeat;
- `target/snow/final/validation-gates.json` — consolidated machine-readable evidence;
- `target/snow/final/piste-v4-ripple-phase-analysis.json` — phase-resolved ripple measurement;
- `target/snow/final/source-manifest.json` — source/config provenance manifest for the final binaries;
- `target/snow/final/final-consistency-check.json` — final cross-artifact hash/report/provenance audit (all checks passing).

Canonical visual artifacts:

- `target/snow/final/render-coreprod-{fresh,wind,aged}`;
- `target/snow/final/render-coreprod-drift-aged`;
- `target/snow/final/render-reversalprod-{forward,reversed}`;
- `target/snow/final/render-piste-v4-trackzone-{before,after,preripple,aged}`;
- `target/snow/final/render-piste-v4-ripplezone-cross-{pre,aged}`;
- `target/snow/final/visual-validation` — small side-by-side contact sheets.

Other files under `target/snow/final` are development/regression artifacts, not the canonical evidence set.

Key artifact SHA-256 fingerprints:

| artifact | SHA-256 |
|---|---|
| core `fresh.snowgrid` | `41bb5f639290322da56fffaa72349b6cfe8f42650f74a4ba83cd917638218e84` |
| core `wind-loaded.snowgrid` | `b3d58e7bfa42340babfb8d43422881c9a8a9dd3b1f927074459d300514e04d9e` |
| core `aged/final.snowgrid` | `49d98ce88ec1016d03bbc02cbd05b040a15ced0205856dc2de758520b117037b` |
| broad forward/repeat `fresh.snowgrid` | `e5cd74747237c9b72b143013997ee1852a57b8420062084256c5d104bb233d6e` |
| broad forward/repeat `wind-loaded.snowgrid` | `bc4cc87438f7774ee56f91f37cd73498ddbe6603d78ed4508402e149e04b220f` |
| broad forward/repeat `aged/final.snowgrid` | `54bc2907daaa3b7dc8ab0cf30f4b3183845cf3ea4ef314bfef591aed7011a163` |
| piste v4 `before-ripples.snowgrid` | `e72c5b708e5f9fc9fa0b4981a2a783e6a51fde7bf9f2fc1380e5ac79c4c9ec94` |
| piste v4 `aged/final.snowgrid` | `f89304ecb7978a14f9ccd38dc1537dba769861cace975f2f390c668c2c0c4381` |

`final.snowgrid` is currently the end-of-scenario snapshot and is byte-identical to `aged.snowgrid` in these scenarios. That is not independent determinism evidence.

## Input data and provenance

Inputs required by the exact commands below:

| input | SHA-256 | provenance |
|---|---|---|
| `target/regional-elevation/rosengarten.f32` | `17ea3684e0c7c30c844dc1352b2445502022739334cdb7d8172c90e7e39cfe9b` | TINITALY 1.1, Tarquini et al. 2023, INGV, CC BY 4.0, EPSG:4326, bounds `[11.42, 46.27, 11.92, 46.64]` |
| `target/regional-elevation/rosengarten.json` | `001083162462e5857426df004de1dd5632886082b66119f01bc8b6299c91e25b` | regional raster metadata |
| `target/elevation-src/earth_elevation.png` | `61504154cc175031631966a9a2725fad0d7437209553e79025c3ccc09d5fd3c2` | ETOPO 2022 v1 60s surface, stride-4 validation subsample, EGM2008 orthometric metres |
| `target/elevation-src/earth_elevation.json` | `162ee8815d4f107f09f3fb1c3cf6647d0356fb032301a178567c3a11b0840569` | global PNG range/projection metadata |
| `crates/snow/scenarios/piste-validation.json` | `9977fc7dab538c5618ee5f4612c6dd07d8af8c258084b625507698a0eec8bc1c` | controlled chronological piste scenario |
| `lab/snow-validation/configs/rosengarten-cameras.json` | `bae8332010e47f55502c30e1c9c6e1f891f087a885320c09b1848975a6161ec2` | core camera/sun config |
| `lab/snow-validation/configs/piste-cameras.json` | `821120f6f70131321edf08a64353aac5b5ab1f7db250a316148c08efc662ee4c` | piste camera/sun config |

The ETOPO input is explicitly a stride-4 validation subsample, not the final full-resolution global production source. Inside the Rosengarten region the regional TINITALY raster dominates the composited ground. `target/elevation-src/earth_elevation.provenance.json` records its exact source URL, cell registration, vertical datum, quantization and stride. The simulator and baker both consume `terrain::regional::RegionalHeightmap`'s shared continuous reconstruction: C1 Catmull-Rom bicubic interpolation inside the survey, clamped border stencils, and a controlled bilinear fallback for small rasters or otherwise unusable wide stencils. There is no separate simulator-side interpolation implementation.

Source provenance for the final binaries is consolidated in `target/snow/final/source-manifest.json`: 214 source/config/tool files across the local dependency closure, combined SHA-256 `5e47c4f04a629c462d7219ae04e0e73b7dba0214328afa308bc25b74b1b48160`. The manifest records the exact file-list construction rule; Markdown evidence documents and target outputs are deliberately excluded so the source hash is stable when this report is edited.

## Exact reproduction commands

### Input preparation

If `target/regional-elevation/rosengarten.f32` must be regenerated, place the four TINITALY ZIPs named in `crates/terrain/README.md` under `target/regional-elevation/tinitaly` and run:

```bash
uv run crates/terrain/tools/prepare_region.py \
  --output target/regional-elevation/rosengarten.f32 \
  --bounds 11.42 46.27 11.92 46.64 \
  --source 'Tarquini et al. (2023), TINITALY 1.1, INGV, https://doi.org/10.13127/tinitaly/1.1 (CC BY 4.0)' \
  target/regional-elevation/tinitaly/*.zip
```

The remaining commands assume the input files above are present; their hashes are the reproducibility anchor.

### Build

```bash
cargo build --release -p snow -p snow-validation
```

Simulation outputs are immutable evidence directories: `snow-cook simulate` refuses a non-empty output directory rather than mixing a new run with stale snapshots. Use a fresh directory name, or remove the old directory only after preserving any evidence you still need. The bake cooker is stricter still: the underlying asset writer creates a new directory and fails if the output path already exists.

### Core 2.5 m Rosengarten run

```bash
target/release/snow-cook simulate \
  --terrain target/regional-elevation/rosengarten.f32 \
  --crop 11.6376 46.4325 11.7024 46.4775 \
  --spacing-m 2.5 \
  --wind-deg 235 \
  --seed 42 \
  --out target/snow/final/rosengarten-core-2p5m-production \
  --regular-partition-cells 100 \
  --ripple-wavelength-m 10
```

For the independent core byte-determinism repeat, run the same command again with `--out target/snow/final/rosengarten-core-2p5m-production-b` and compare same-named `.snowgrid` artifacts byte-for-byte.

### Broad 10 m forward runs A/B

Run this twice, changing only `--out` to `rosengarten-10m-production-a` and `rosengarten-10m-production-b`:

```bash
target/release/snow-cook simulate \
  --terrain target/regional-elevation/rosengarten.f32 \
  --crop 11.605 46.41 11.735 46.5 \
  --spacing-m 10 \
  --wind-deg 235 \
  --seed 42 \
  --out target/snow/final/rosengarten-10m-production-a \
  --diagnostic-level 16 \
  --ripple-wavelength-m 40
```

### Broad reversed-wind control

```bash
target/release/snow-cook simulate \
  --terrain target/regional-elevation/rosengarten.f32 \
  --crop 11.605 46.41 11.735 46.5 \
  --spacing-m 10 \
  --wind-deg 55 \
  --seed 42 \
  --out target/snow/final/rosengarten-10m-production-reversed \
  --diagnostic-level 16 \
  --ripple-wavelength-m 40
```

The reversal is 180 degrees: 235 deg forward versus 55 deg reversed. The scenario writer propagates that base direction to the ripple-forming wind as well. Compare the two same-grid aged artifacts with:

```bash
target/release/snow-cook compare \
  --snow-a target/snow/final/rosengarten-10m-production-a/aged.snowgrid \
  --snow-b target/snow/final/rosengarten-10m-production-reversed/aged.snowgrid \
  --out target/snow/final/wind-reversal-production-compare.json
```

### Open-boundary curtain sensitivity control

```bash
target/release/snow-cook simulate \
  --terrain target/regional-elevation/rosengarten.f32 \
  --crop 11.590 46.400 11.750 46.510 \
  --spacing-m 10 \
  --wind-deg 235 \
  --seed 42 \
  --out target/snow/final/rosengarten-10m-boundary-curtain \
  --diagnostic-level 16 \
  --ripple-wavelength-m 40
```

Compare each snapshot with the original broad forward run; repeat with `fresh` and `wind-loaded` for the complete sensitivity set:

```bash
target/release/snow-cook compare-curtain \
  --snow-a target/snow/final/rosengarten-10m-production-a/aged.snowgrid \
  --snow-b target/snow/final/rosengarten-10m-boundary-curtain/aged.snowgrid \
  --margins 0,250,500,1000,1500 \
  --out target/snow/final/broad-boundary-curtain-comparison-aged.json
```

### High-resolution piste control

```bash
target/release/snow-cook simulate \
  --terrain synthetic:piste \
  --width 1280 \
  --height 576 \
  --spacing-m 0.25 \
  --seed 42 \
  --scenario crates/snow/scenarios/piste-validation.json \
  --out target/snow/final/piste-highres-v4 \
  --regular-partition-cells 48
```

### Bake the real snow asset

```bash
target/release/snow-cook bake \
  --snow target/snow/final/rosengarten-core-2p5m-production/aged.snowgrid \
  --out target/snow/final/rosengarten-core-snow-asset \
  --heightmap target/elevation-src/earth_elevation.png \
  --region target/regional-elevation/rosengarten.f32 \
  --base-level 5 \
  --region-level 12 \
  --detail-level 18 \
  --quads 16 \
  --snow-edge-blend-width-m 500 \
  --semantic-audit-tiles 40000
```

Level 18 with 16 quads gives about 2.4 m spacing at Earth radius, closely matching the 2.5 m core simulation grid. That is the reason for the level choice, not an arbitrary quality knob. The 500 m snow-edge blend is an explicit asset-compositing feather: the interior snow state is exact, while the finite connected simulation domain fades smoothly to bare ground instead of ending in an artificial vertical snow wall.

### Standard core renders

Repeat for `fresh`, `wind-loaded` and `aged` by changing the input snapshot and output directory:

```bash
target/release/snow-validation render \
  --snow target/snow/final/rosengarten-core-2p5m-production/aged.snowgrid \
  --out target/snow/final/render-coreprod-aged \
  --cells 512 \
  --spacing-m 2.5 \
  --width 768 \
  --height 432 \
  --sky-samples 16 \
  --config lab/snow-validation/configs/rosengarten-cameras.json
```

### Core drift/ledge closeup

```bash
target/release/snow-validation render \
  --snow target/snow/final/rosengarten-core-2p5m-production/aged.snowgrid \
  --out target/snow/final/render-coreprod-drift-aged \
  --cells 256 \
  --spacing-m 2.5 \
  --center-x-fraction 0.4932 \
  --center-y-fraction 0.8891 \
  --width 768 \
  --height 432 \
  --sky-samples 16 \
  --config lab/snow-validation/configs/rosengarten-cameras.json
```

### Reversal renders

Repeat for `rosengarten-10m-production-a/aged.snowgrid` and `rosengarten-10m-production-reversed/aged.snowgrid`, changing the output directory accordingly:

```bash
target/release/snow-validation render \
  --snow target/snow/final/rosengarten-10m-production-a/aged.snowgrid \
  --out target/snow/final/render-reversalprod-forward \
  --cells 256 \
  --spacing-m 10 \
  --center-x-fraction 0.4734 \
  --center-y-fraction 0.5035 \
  --width 768 \
  --height 432 \
  --sky-samples 16 \
  --views ledge-close,mid-distance \
  --suns low-south,high-west \
  --config lab/snow-validation/configs/rosengarten-cameras.json \
  --no-bare-comparison
```

### Piste track-zone renders

The track-zone comparison uses `before-fresh-tracks.snowgrid`, `after-fresh-tracks.snowgrid`, `before-ripples.snowgrid` and `aged.snowgrid`. Repeat this command while changing `--snow`, `--out`, `--views` and `--suns` as follows: before/after fresh tracks use `track-overhead,track-close` with `low-south`; the pre-ripple track-zone control uses `track-overhead,track-close` with `low-south`; the final aged matrix uses `track-overhead,track-close,track-grazing` with `low-south,high-west`:

```bash
target/release/snow-validation render \
  --snow target/snow/final/piste-highres-v4/aged.snowgrid \
  --out target/snow/final/render-piste-v4-trackzone-aged \
  --cells 256 \
  --spacing-m 0.25 \
  --center-x-fraction 0.45 \
  --center-y-fraction 0.25 \
  --width 768 \
  --height 432 \
  --sky-samples 16 \
  --views track-overhead,track-close,track-grazing \
  --suns low-south,high-west \
  --config lab/snow-validation/configs/piste-cameras.json \
  --no-bare-comparison
```

### Piste ripple-zone cross-light renders

Repeat for `before-ripples.snowgrid` and `aged.snowgrid`:

```bash
target/release/snow-validation render \
  --snow target/snow/final/piste-highres-v4/aged.snowgrid \
  --out target/snow/final/render-piste-v4-ripplezone-cross-aged \
  --cells 256 \
  --spacing-m 0.25 \
  --center-x-fraction 0.1129 \
  --center-y-fraction 0.6675 \
  --width 768 \
  --height 432 \
  --sky-samples 16 \
  --views track-overhead,track-close,track-grazing \
  --suns cross-wind-low \
  --config lab/snow-validation/configs/piste-cameras.json \
  --no-bare-comparison
```

## Quantitative gates

### Independent byte determinism

Two independent complete core simulations produced byte-identical `fresh`, `wind-loaded`, `aged` and `final` artifacts. SHA-256 fingerprints for both runs:

| core artifact | SHA-256 in run A and run B |
|---|---|
| `fresh.snowgrid` | `41bb5f639290322da56fffaa72349b6cfe8f42650f74a4ba83cd917638218e84` |
| `wind-loaded.snowgrid` | `b3d58e7bfa42340babfb8d43422881c9a8a9dd3b1f927074459d300514e04d9e` |
| `aged.snowgrid` / `final.snowgrid` | `49d98ce88ec1016d03bbc02cbd05b040a15ced0205856dc2de758520b117037b` |

The first core run took 643.196 s and the repeat took 425.766 s on the same host while validation work was running. Runtime differs with machine load and allocator behavior; bytes do not. The independent core, broad and piste repeats also have exactly equal feature-analysis and mass-budget report objects, so the equality is not merely a quantized-file coincidence. Broad forward A/B evidence and the all-snapshot high-resolution piste repeat evidence are consolidated in `validation-gates.json`; the piste repeat runtimes were 75.385 s and 89.229 s under differing validation load. This is same-host/same-toolchain bitwise determinism; see the cross-platform note in the limitations.

### Runtime, memory and mass closure

Closure errors below are reported as absolute magnitudes; the signed ledger values are preserved in the machine-readable reports.

| run | grid | runtime | peak RSS | final mass | snowfall input | closure-error magnitude | worst partition closure |
|---|---:|---:|---:|---:|---:|---:|---:|
| core forward 2.5 m, runs A/B | 1987x2002 | 425.766-643.196 s | 1.388-1.507 GiB | 5,205,619.441 Mg | 5,643,750.613 Mg | `3.815e-6 kg` (`7.328e-16` relative) | `2.794e-6 kg` |
| broad forward A 10 m | 997x1001 | 52.404 s | 0.343 GiB | 22,126,329.993 Mg | 22,654,531.900 Mg | `1.907e-4 kg` (`8.620e-15` relative) | `2.142e-7 kg` |
| broad reversed 10 m | 997x1001 | 51.826 s | 0.350 GiB | 21,926,532.285 Mg | 22,654,531.900 Mg | `1.640e-4 kg` (`7.481e-15` relative) | `2.570e-7 kg` |
| piste highres v4/repeat | 1280x576 | 75.385-89.229 s | 0.380-0.479 GiB | 7,210.850 Mg | 7,326.720 Mg | `4.657e-9 kg` (`6.458e-16` relative) | `3.020e-10 kg` |

The closure errors are floating-point roundoff scale, not modeling error. These closure values measure the `f64` transport ledger before export quantization. A separate compensated-sum audit of the exported `f32` `final.snowgrid` mass arrays found representation differences of `+0.075 kg` core (`1.45e-11` relative), `-1.966 kg` broad forward (`8.89e-11`), `+2.290 kg` broad reversed (`1.04e-10`) and `+0.00026 kg` piste (`3.61e-11`). That is deterministic export precision, not a transport leak; it is also far below physical parameter uncertainty. Mass leaves the crop only through explicit melt, wind-export and gravity-export ledger terms:

| run | melt loss | wind export | gravity export |
|---|---:|---:|---:|
| core | 77,836.679 Mg | 320,630.243 Mg | 39,664.249 Mg |
| broad forward | 300,199.111 Mg | 184,865.654 Mg | 43,137.142 Mg |
| broad reversed | 301,093.072 Mg | 363,750.486 Mg | 63,156.058 Mg |
| piste | 101.128 Mg | 13.556 Mg | 1.186 Mg |

Wind export is physically real transport out of the finite connected crop, not a hidden mass sink. It is large in the alpine reference scenario because the scenario has long transport lengths and the crop boundaries intersect real transport paths.

The broad forward/reversed runs use 5,978 nonempty cube-tile-level-16 diagnostic partitions, so their worst-partition closure includes donor/receiver transport across cooked cube-page-style boundaries rather than only a global total. The core run uses 420 regular 100-cell partitions and the piste control 324 regular 48-cell partitions as rectangular controls. In every case the measured worst-partition closure remains at floating-point roundoff scale.

### Depth/state chronology: core 2.5 m

| state | mean depth | max depth | visual coverage >=5 cm | mass-weighted density | grain radius | crust |
|---|---:|---:|---:|---:|---:|---:|
| fresh | 1.760 m | 29.309 m | 0.9332 | 107.1 kg/m3 | 0.120 mm | 0.000 |
| wind-loaded | 1.264 m | 53.004 m | 0.8745 | 176.4 kg/m3 | 0.105 mm | 0.079 |
| aged | 0.582 m | 26.473 m | 0.8485 | 369.4 kg/m3 | 0.501 mm | 0.229 |

Aged depth percentiles: p50 `0.493 m`, p90 `1.099 m`, p95 `1.542 m`, p99 `3.002 m`, p99.9 `6.542 m`, max `26.473 m`. The extreme maximum is therefore a very rare tail cell, not the general snowpack.

### Steep-face retention

The steep-cell diagnostics use bare slopes >=50 deg. Core results:

| state | steep cells bare <5 cm | steep cells <10 cm | steep mean depth | steep median depth |
|---|---:|---:|---:|---:|
| fresh | 42.6% | 66.8% | 0.127 m | 0.062 m |
| wind-loaded | 69.2% | 82.2% | 0.155 m | 0.024 m |
| aged | 82.2% | 90.9% | 0.074 m | 0.014 m |

This is the intended behavior: very steep interfaces shed most snow, while lower-angle benches, ledges and couloirs retain or collect it. The remaining thin snow on steep cells is visible as plaster/patchy cover rather than a binary texture mask.

### Numerical tower regression

The obsolete flawed core development output had a 215.3 m one-cell wind-loaded depth spike and snow-surface slope excess tangent `37.917` over bare ground. The current core aged output has:

- max depth `26.473 m`;
- bare max slope tangent `10.573202`;
- snow-surface max slope tangent `10.573185`;
- maximum cellwise snow-minus-bare slope excess tangent `1.745476`.

The current aged maximum cell `(917, 1115)` is not isolated. In the surrounding square with an 80 m half-width, 307 cells are at least 5 m deep, 148 at least 10 m, 63 at least 15 m and 26 at least 20 m. It is a contiguous avalanche/couloir fill, not a one-cell numerical tower.

The transient wind-loaded maximum is larger, `53.004 m` at cell `(1000, 1039)`. It is also spatially supported: within the same 80 m half-width box there are 343 cells at least 5 m deep, 169 at least 10 m, 69 at least 15 m, 23 at least 20 m and 3 at least 30 m. This is not a spike artifact, but it is a very high-end avalanche/drift parameterization output. Later melt/ageing reduces the final maximum to 26.473 m. Neither magnitude is field-calibrated; they should be treated as upper-end procedural consequences of the chosen alpine scenario, not measured Rosengarten avalanche depths.

### Feature-scale content

The scale report is a difference-of-box-filters band measure, not a rigorous spectral power estimate. It nevertheless guards against “all detail is cell noise” and “all detail is a broad smooth trend” failures.

Core aged RMS depth relief:

| band | RMS | max abs |
|---|---:|---:|
| 5-20 m | 0.181 m | 9.180 m |
| 20-80 m | 0.314 m | 15.010 m |
| 80-320 m | 0.296 m | 2.552 m |
| 320-1280 m | 0.158 m | 0.792 m |

Piste aged RMS depth relief:

| band | RMS | max abs |
|---|---:|---:|
| 1-4 m | 0.042 m | 0.178 m |
| 4-16 m | 0.028 m | 0.138 m |
| 16-64 m | 0.018 m | 0.075 m |
| 64-256 m | 0.025 m | 0.054 m |

The piste 1-4 m and 4-16 m bands contain both track and ripple relief. The isolated ripple phase measurement below separates them.

### Ripple measurement

The piste ripple event uses wavelength `6 m`, requested zero-to-peak amplitude `0.09 m` and irregularity `0.72` at `0.25 m` spacing (24 cells per wavelength). In a track-free 60 m square centered at metric `(-123.88, 24.12)`, direct `aged - before-ripples` depth differences have:

- mean absolute difference inside the square `0.0432 m`;
- RMS difference about the mean inside the square `0.0511 m`;
- maximum absolute difference inside the square `0.126 m` (the full-grid maximum is `0.171 m`);
- 6 m fundamental phase amplitude `0.0547 m`;
- second harmonic `0.0454 m`;
- phase-profile min/max `-0.053/+0.104 m`.

The strong second harmonic is expected: the conserved displacement form is asymmetric and irregular rather than an ideal sine. The important result is that the requested forming-wind wavelength dominates the depth change and mass is conserved.

### Track measurement

High-resolution piste track events:

| event | paths | mean continuous length | affected cells | requested depression mean/max | berm mass |
|---|---:|---:|---:|---:|---:|
| old buried tracks | 20 | 134.85 m | 66,046 | 0.0953 / 0.120 m | 33,634 kg |
| fresh sharp tracks | 16 | 125.05 m | 36,312 | 0.1210 / 0.160 m | 27,064 kg |

The requested 680 m mean path length is an input upper/typical length, not a guarantee inside a finite crop. Paths terminate at crop boundaries, unsuitable slope/depth conditions, or after their downhill course. The report now exposes actual continuous length and bounds rather than hiding that fact.

Direct before/after depth differences reach the requested `0.12 m` and `0.16 m`; mass is conserved by compaction plus lateral berms rather than deletion.

### Wind reversal

Forward versus reversed broad aged snow:

| measure | value |
|---|---:|
| mean absolute depth difference | 0.2701 m |
| max absolute depth difference | 14.0172 m |
| changed bare-cell fraction at 5 cm threshold | 0.03642 |
| forward bare/nearly bare fraction | 0.16189 |
| reversed bare/nearly bare fraction | 0.15576 |
| forward mass centroid | `(-68.40, -22.55) m` |
| reversed mass centroid | `(-40.83, +3.73) m` |
| mass mean absolute difference | 120.19 kg/m2 |
| mass RMS difference | 247.67 kg/m2 |
| maximum local gain/loss | `+4992 / -6877 kg/m2` |

This is a real directional control: the reversed run is not a negated image or mirrored texture. It reruns the entire chronology conservatively with opposite transport directions.

### Open-boundary curtain sensitivity

A separate broad forward sensitivity run enlarged the crop from `[11.605, 46.410, 11.735, 46.500]` to `[11.590, 46.400, 11.750, 46.510]`, adding roughly a kilometre-scale curtain on every side. It remains mass-conservative (`1.501848M` cells, 81.332 s, closure-error magnitude `8.774e-5 kg`, relative `2.628e-15`). The generalized nested-crop comparison samples both fields in the original run's cell-centre frame. Aged-state agreement is:

| comparison region inside the original crop | mean abs depth difference | max abs depth difference | changed <5 cm fraction | mean signed difference |
|---|---:|---:|---:|---:|
| full original crop | 0.0473 m | 8.848 m | 1.84% | +0.0095 m |
| excluding outer 1 km | 0.0399 m | 8.848 m | 1.95% | +0.0024 m |
| excluding outer 1.5 km | 0.0415 m | 8.848 m | 2.04% | +0.0024 m |

The aged maximum occurs at original cell `(563, 729)`, about 2.7 km from the nearest original boundary, where a 12.20 m original deposit becomes 3.35 m in the larger-curtain run. Fresh and wind-loaded states show the same nonlocal sensitivity before melt/ageing, with maximum differences of 10.55 m and 11.75 m respectively; complete margin-dependent statistics are in `broad-boundary-curtain-comparison-{fresh,wind-loaded,aged}.json`.

This is not a mass-conservation failure and not an edge-feather artifact. It measures genuine sensitivity of the nonlinear wind/avalanche chronology to missing upstream terrain plus the fact that snowfall input is normalized to the area mean of whichever finite crop is selected. The correct interpretation is that absolute regional snow distributions are boundary-condition dependent; production use needs a deliberately oversized curtain, nested/coarse upstream forcing, or eventually planetary-scale snow input. The validation artifact remains valid as a deterministic process/asset test, not as a measured Rosengarten snow forecast.

## Visual validation matrix

The renderer is exact at primary visibility and camera placement, but intentionally matte. It uses a fixed exposure for every compared pair. “Changed pixel fraction” uses a mean linear-radiance threshold of 250 nits per channel against the bare control. RMSE values below are normalized ImageMagick RMSE fractions for the final 8-bit tone-mapped PNGs; they are visibility measures, not physical error tolerances. A final-binary rerun of the complete core-aged render matrix produced byte-identical PNGs for all 18 matte/depth images.

The canonical final-aged, fresh, drift and piste matte images contain no exact black RGB pixels. The intermediate wind-loaded core has two unique exact-black pixel positions, repeated in both sun images (four image pixels across the pair; each image has 331,776 pixels). They are primary-ray hits inside deep narrow wind/avalanche furrows at roughly 13.5-14.6 m local snow depth, not misses, holes or NaNs. Direct vertical rays escape, but every deterministic finite tangent-hemisphere sky sample remains occluded even at 4,096 samples; because the matte validator integrates direct uniform sky only and has no indirect bounce light, those zero-sample-visibility crevice samples tone-map to black. This is an explicit narrow-aperture finite-sampling/direct-lighting caveat in the intermediate state, not a snow-state hole and not a defect in the final-aged canonical images.

| visual gate | result | measured/observed evidence |
|---|---|---|
| Core fresh/wind/aged, 3 views x 2 suns, snow vs bare | **Pass** | cameras exactly equal across states; changed pixel fractions 0.669-0.793; hit mismatches below `6.3e-4`; mean hit-distance differences 0.196-0.981 m in the standard crop |
| Core aged low-south standard matrix | **Pass** | 68.8-70.9% pixels differ from bare; hit mismatch `2.2e-4` to `3.5e-4`; snow-covered hit fraction 0.502-0.537 |
| Core drift/ledge target | **Pass with mesh caveat** | close view 100% changed from bare, 99.18% snow-covered hits, mean hit-distance difference 3.182 m; mid view 96.8-97.3% changed and 82.18% snow-covered |
| Wind reversal close/mid, both suns | **Pass** | forward/reversed cameras exactly equal; close inspection shows shifted deposition/exposure patterns, while the quantitative reversal differences above are large and localized |
| High-resolution tracks | **Pass** | before/after fresh-track RMSE 3.12% close and 3.40% overhead; continuous sinuous tracks are visually obvious, with fresh tracks sharper than buried old tracks |
| High-resolution ripples | **Pass** | pre/ripple cross-wind RMSE 1.28% close and 1.46% grazing; post-ripple surface shows coherent irregular undulations while pre-ripple control is smooth |
| Core native-resolution microrelief | **Pass with resolution caveat** | real physical relief is present, but 2.5 m cells cannot represent sub-cell sastrugi or separate ski ruts; closeups show bilinear snow-mesh facets |

Explicit visual observations:

- The continuous Catmull-Rom reconstruction of the source DEM removes the input-raster stair-stepping that was visible in earlier development renders. The remaining close-range facets come from the exported/rendered 2.5 m bilinear snow-surface mesh.
- The standard core views show continuous snow on moderate terrain, exposed steep rock ribs, snow retained in benches/couloirs, and convergent runout/drift fans at slope bases. There are no floating sheets or isolated tower artifacts in the canonical final-aged images.
- Fresh snow is thicker and smoother; wind-loaded snow scours crests and exposes more steep rock while filling lee/couloir pockets; aged snow is thinner and denser but preserves the drift/rock pattern.
- The dedicated drift target shows a broad deep bank and incised wind/avalanche furrows. At native 2.5 m close range the bilinear simulation mesh is visible. Those facets are a resolution/shading limitation, not missing snow samples or NaNs.
- The piste before/after pair shows old tracks as shallow rounded lines and fresh tracks as sharper continuous sinuous depressions with lateral berms. They do not appear as disconnected dots or a repeating stamp.
- In the ripple zone, the pre-ripple control is smooth apart from broad terrain form. The post-ripple cross-lit surface has coherent irregular wave-like undulations oriented consistently with the forming wind. Light nearly parallel to crests hides much of this relief, which is why the cross-wind sun is part of the validation config.
- Low and high sun controls are geometrically consistent: shadowed hollows become blue under the uniform sky. Apart from the two investigated wind-loaded crevice positions described above, no inverted-shadow, black-hole or exact-black artifacts appear.

Contact sheets for quick inspection:

- `target/snow/final/visual-validation/core-bare-left-aged-right.png`;
- `target/snow/final/visual-validation/core-fresh-wind-aged-left-to-right.png`;
- `target/snow/final/visual-validation/core-drift-bare-left-aged-right.png`;
- `target/snow/final/visual-validation/wind-forward-left-reversed-right.png`;
- `target/snow/final/visual-validation/piste-tracks-before-left-after-right.png`;
- `target/snow/final/visual-validation/piste-ripples-before-left-after-right.png`.

## Bake validation

Canonical bake measurements:

| measure | value |
|---|---:|
| tiles | 52,178 |
| pages | 13,044 |
| payload | 287.6 MiB (`301,588,840` bytes) |
| asset file bytes | about 296.5 MiB |
| representative bake wall clock | 6.769-7.483 s |
| max level / quads | 18 / 16 |
| mount validation | pass |
| detail tiles in crop | 29,759 |
| semantic tiles audited | 29,759 (all crop detail tiles) |
| exact semantic mismatches | 0 |
| pages checksum/read checked | 7,708 |
| east-west / north-south shared-edge pairs | 29,996 / 29,932 |
| cross-face / total shared-edge pairs | 0 / 59,928 |
| max shared-edge ground difference | 0.0 m |
| max shared-edge snow-depth difference | 0.0 m |
| snow-edge blend width | 500 m |
| max post-compositing boundary snow depth | `6.44e-23 m` |
| snowy audited samples | 6,689,306 |
| simulation/composited ground max difference | `1.22e-4 m` |
| simulation/composited ground RMS difference | `5.36e-5 m` |

The small nonzero ground difference is quantization/resampling-level agreement between the connected input raster and the composited planetary ground. It is not snow mass loss. The exact callback/payload audit verifies tile payload ordering, snow presence, checksums and shared-edge continuity, including the deterministic edge-feathered compositing callback. `ElevationAsset::load` then remounts the catalog/root through the normal host I/O path and confirms that the layout exposes `SnowState`. A repeated independent bake produced byte-identical bytes for all 13,046 payload/catalog/root files (excluding only the run report); the final canonical rewrite took 25.060 s only because it overlapped render validation, while the representative repeat measurements above were uncontended.

Asset hashes:

- `catalog.json` SHA-256: `6806c8d4a920f2432e54d8d1a3af03bf1d94b843dba1a5664fd410ea25df46b0`;
- `roots.bin` SHA-256: `f244c299f516b84d2cb0a88cf1efacf0cdba6b7df1346c5b1e04ad522d9bf18f`.

## Automated test evidence

Final visible test run:

- `snow` unit tests: **9/9 pass**;
- `snow` integration tests: **11/11 pass**;
- `snow-cook` CLI unit tests: **2/2 pass**;
- `snow-validation` tests: **3/3 pass**.

`target/snow/final/final-consistency-check.json` reran the cross-artifact consistency audit after the final build: input hashes, repeat artifact byte identity, report equality, bake payload equality, render PNG equality, source-manifest freshness and binary/source timestamps all pass. `cargo check` passes for both snow crates, `cargo doc -p snow` completes, and rustfmt checks are clean for the `snow`/`snow-validation` packages and the terrain/lod files touched by this work. `cargo clippy -p snow -p snow-validation --all-targets --no-deps -- -D warnings` is clean. Applying `-D warnings` to the entire local dependency graph still trips a pre-existing unrelated `too_many_arguments` lint in `crates/lighting`; that warning is outside this snow work and is not a snow diagnostic.

Important coverage includes:

- exact snow-state contract/interpolation;
- byte-exact `.snowgrid` round trip and corruption rejection;
- conservative ripple depth modulation with a Fourier-wavelength check;
- conservative gravity and steep-interface shedding with ledge retention;
- conservative compacted/bermed tracks;
- deterministic conservative wind reversal;
- worker-count bit determinism for parallel wind integration;
- spatially diverse continuous track placement;
- surface bake smoke coverage, including a zero-depth post-compositing simulation boundary;
- per-regional-input refinement levels reflected in the actual cooked hierarchy, with orphan level configuration rejected;
- simulation and bake use the same continuous regional-DEM reconstruction, with residual centre differences limited to quantization scale;
- cross-face shared-edge auditing on a crop straddling a cube-face boundary;
- exact validation-heightfield extraction;
- bit-deterministic threaded matte rendering;
- camera clearance in rising terrain.

## Remaining limitations and non-goals

1. **No production renderer integration here.** The asset mounts and carries `SnowState`, but final production shading, filtering, texture/detail blend, vegetation interaction and atmosphere remain future work.
2. **No field-data calibration.** Depth means, drift maxima, avalanche volumes and density/crust values are physically constrained parameterization outputs, not validated measurements for Rosengarten.
3. **Finite-crop export, missing inflow and crop normalization are significant.** Wind and gravity export are explicit and conservative, but there is no compensating snow transport into the crop from outside terrain, and snowfall normalization is crop-area dependent. The curtain sensitivity run shows multi-centimetre mean and metre-scale local differences even 1-2.7 km inside the original crop. A production region therefore needs a deliberately oversized curtain, nested upstream forcing, or planetary-scale snow input. The baked asset additionally uses a 500 m smooth edge feather. That feather is necessary because the rest of the planet has no independent large-scale snow field yet; do not interpret the outer feather zone as physical snowpack.
4. **Tracks are resolution-limited and procedurally placed.** The 2.5 m core grid cannot resolve separate ski rails. The 0.25 m piste control proves the conservative compaction/berm model, but path placement is an explicit infrastructure-like procedural input, not an emergent physical skier/traffic model. Sub-cell track masks/detail are a future extension.
5. **Core microrelief is resolution-limited.** Ten-metre ripples are only four cells wide at 2.5 m. They are real displacement but inherently coarse. High-resolution validation uses 6 m waves over 24 cells.
6. **Native-resolution closeups show mesh facets.** The source DEM is continuously reconstructed, but the snow surface itself is exported and rendered as a 2.5 m bilinear heightfield. This is visible in matte closeups and should be handled deliberately in production filtering/normal reconstruction rather than mistaken for holes.
7. **The surface is a single-valued heightfield.** It cannot represent overhangs, true cornices, ice-cave ceilings or vertical snow/rock walls. The aged core maximum cellwise snow-surface slope excess over bare ground is `1.745` in dimensionless tangent; extreme interfaces are therefore resolution/heightfield representations, not literal cliff-face snow mechanics.
8. **Wind/avalanche parameterizations are simplified.** They are deterministic conservative models with explicit deposition/runout lengths, not CFD, slab-fracture mechanics or a complete snowpack model. Wind trajectories are straight in horizontal grid coordinates over a frozen event surface; avalanche runout likewise uses a snapshot surface for each event rather than two-way coupled simultaneous flow.
9. **Bitwise determinism is proven on the validation host, not yet across platforms.** Independent same-host runs are byte-identical, and scheduling/order is fixed. However transcendental `f64` functions may differ in final bits across operating-system math libraries. A future cross-platform bitwise requirement should use a pinned deterministic math implementation and a multi-platform artifact gate.
10. **Geodesy is local and spherical.** The connected grid uses an exact spherical transverse-Mercator projection and fixed metric cell area. This is appropriate for the alpine validation crops and the scale error is far below process uncertainty, but it is not ellipsoidal geodesy for planetary-scale survey accuracy.
11. **The global base elevation is a validation subsample.** ETOPO stride-4 is adequate for this regional asset test; production planetary cooking should use the full-resolution source.
12. **No temporal climate forcing.** The weather history is a crafted chronological scenario, not driven by measured weather time series.
13. **The matte validator is direct-lighting only.** It has finite deterministic sky samples and no indirect bounce illumination. The two investigated narrow-crevice black pixels in the intermediate wind-loaded render are therefore a sampling/lighting caveat, even though primary intersection and vertical visibility are valid. This does not affect the mass or asset data, but production lighting must not copy that simplification.

## Bottom line

The foundation now does what it claims to do: it forms a deterministic, mass-conservative, multiphase snow surface; exposes it in the shared terrain contract; validates steep shedding, drifts, wind reversal, ripples, tracks and avalanche behavior; and bakes a mountable real terrain asset without seams or payload mismatches. The next correct step is production renderer consumption and shading validation, not more cosmetic tuning of this offline evidence set.
