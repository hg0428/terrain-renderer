# Terrain refinement lab

**Question.** Can statistical detail, generated on the GPU below a raster's spacing, make terrain look like the real survey? And would more source detail improve the Säntis picture at all?

**Answer, 2026-12-13: not with isotropic noise.** Real 2 m detail improves the picture a little. A refiner that matches the survey's statistics does not look like the survey. Nothing in `crates/` uses this lab. Plan register item T4 is still open.

## Data

- **Truth.** 100 swissALTI3D 2 m tiles around the Säntis (LV95 2740–2748 E, 1230–1240 N), the same tiles `saentis-near.f32` averaged. They are under `target/regional-elevation/swissalti3d-2m/`, about 114 MB, downloaded with the owner's approval.
- **Mosaic and raster.** `analysis/mosaic.py` mosaics them and `analysis/to4326.py` reprojects them to `saentis-truth2m.f32`: 0.1 × 0.0667 arcsec, cubic resampling.
- **Sources for testing.** Block averages of the truth stand in for the sources: 8 m for the 0.3″ near raster and 32 m for GLO-30.
- **What the proxy does not cover.** GLO-30 is a radar surface model with errors of its own. The real near raster is about 6.3 × 9.3 m, not square.
- **Holdout.** Constants were chosen on the west half and checked on the east half.

## 1. Does more source detail help? (oracle)

Built with the same scenario, flags and today's code, coarse snow `target/climate/coarse-wide-6s`. Path traced at 512 paths per pixel on the closeup view (M3 Max, 1920×1080):

- the 9 m control (`saentis-near`, level 16)
- the 2 m truth (level 18), with snow re-simulated on each ground

Images are in `target/oracle/` (`c-ref-*.png`, `three-*.png`).

- **What improves.** Middle-distance relief (1–5 km) is crisper, the rock skyline is craggier, and the drift shapes change.
- **What doesn't.** The rock face still reads as painted, because the blotched snow cover and drawn strata are material, not geometry. The far ranges are identical, because they come from GLO-30 outside the 2 m block.
- **Cost at the 1792-patch budget.** Drawn error rises from 6.16 px to 9.71 px, and the asset grows from 497 MB to 868 MB.

## 2. What the missing detail looks like

`analysis/measure.py`, `fit.py`, `rough.py`, `kurt.py` and `octave.py`. Residual = truth minus Catmull-Rom of the block means, on the held-out half unless noted.

| | 8 m source | 32 m source |
|---|---|---|
| Residual rms | 1.12 m | 3.52 m |
| Residual rms / spacing, slope 0–10° … >60° | 0.034 … 0.58 | 0.041 … 0.39 |
| Pointwise gain from linear sharpening (Laplacian) | 1.343 → 1.340 m | 4.02 → 3.98 m |
| Local rms predicted from the source's finest-octave rms ρ: constant, log correlation | 0.515, 0.96 | 0.530, 0.96 |
| Gradient along / across the fall line, 5–50° slopes | 0.95–0.97 | 0.89–0.98 |
| Gradient along / across the fall line, >50° slopes | 1.37 | 1.45 |
| Residual gradient kurtosis (Gaussian = 3) | 86–172 | 51–73 |

- **The missing detail can't be predicted pointwise.** Linear sharpening gains 0.3%.
- **Its amplitude can be predicted.** The local rms follows the source's own finest-octave roughness, with the same constant at both spacings.
- **Its spectrum is scale-free.** Divided by the source spacing, the residual spectrum is the same curve at 8 m and 32 m: it peaks at 1–2 spacings and falls by half per octave below the spacing.
- **It is extremely intermittent, and it is structured.** Ledges, gullies, crests and paths follow the landforms. The measures above (rms, slope fractions, gradient anisotropy) do not capture that structure.

## 3. The refiner

`src/refine.wesl`, driven by `src/refine.rs`, gives the tool `refine-elevation`. It computes

    D = P[ C ρ P[ N_H · exp(σ g) ] / rms ]

where:

- N_H is quintic gradient noise on integer body-fixed lattices, at power-of-two wavelengths from 4 spacings down to twice the output spacing.
- g sets the patches.
- P subtracts the Catmull-Rom interpolation of the field's own block means, repeated three times.

Defaults are C = 0.7, H = 1, σ = 1.5. Refining the 1080 × 960 near raster four times takes 0.19 s on the GPU.

```sh
cargo build --release -p terrain-refinement
target/release/refine-elevation validate target/regional-elevation/saentis-truth2m.f32 target/refine/v.json \
  --factor 4 --hillshade target/refine/hs --crop 2200,2300
```

Held-out east half. Slope fractions are given as truth / interpolated / refined.

| | 8 m, σ 1.5 | 8 m, σ 0 | 32 m, σ 1.5 | 32 m, σ 0 |
|---|---|---|---|---|
| >45° | .203 / .198 / .219 | .265 | .203 / .195 / .229 | .375 |
| >60° | .068 / .066 / .077 | .099 | .068 / .047 / .067 | .132 |
| >70° | .028 / .023 / .028 | .034 | .028 / .006 / .015 | .028 |
| >80° | .0059 / .0022 / .0034 | .0032 | .0059 / 0 / .0018 | .0002 |
| Added / missing detail rms, whole half | 0.86 | 1.00 | 0.89 | 1.06 |
| Same, 8×8-cell windows, p10/p50/p90 | .18/.58/2.07 | .87/1.36/2.45 | .16/.48/1.44 | .81/1.21/2.04 |
| Block-mean error, rms (interpolation alone: .428 / 1.473 m) | .429 m | .429 m | 1.477 m | 1.476 m |

- **Which part works.** Amplitude prediction, aggregation (the refined surface averages back to the source), the scale-free spectrum, and the slope tail with σ = 1.5. A single projection added 0.18 m (8 m) and 0.71 m (32 m) of block-mean error in quadrature; three projections remove it.
- **Which part fails: the picture.**
  - With σ = 1.5 (`target/refine/hs-f4-s1.5.png`), the detail sits in isolated clumps of speckle wherever the independent patch field is high.
  - With σ = 0 (`hs-f4-s0.png`), it is a uniform orange peel that buries the real landforms. The plain interpolation looks closer to the truth than either.
  - Path traced in the closeup with snow re-simulated (`target/oracle/three-*.png`), the refined image is further from the 2 m truth than the 9 m control in every crop. Mean |luminance − truth| is 0.055 vs 0.045 on rock, 0.021 vs 0.013 in the middle distance and 0.194 vs 0.149 in the foreground. Refinement also raises a large artificial wall in front of the camera.
- **Why.** No independent random field can make linear landforms. The intermittency real terrain has is tied to its structure.

## What is not answered

- **A refiner whose detail follows the landform.** Candidates:
  - breaks of slope sharpened where the source curves;
  - ledges along contours on steep rock;
  - drainage-aligned gullies;
  - a model learned from survey pairs.
- **Metrics that see structure.** Each candidate needs a check against the hillshade and the held-out path trace, not only against these statistics.
- **Refining GLO-30 for the far ranges.** That raster is 6120 × 2521. Four times larger exceeds one storage binding and would need tiling.
- **One site only.** The constant agreement between 8 m and 32 m is on a single site, and no second site has been tested.
