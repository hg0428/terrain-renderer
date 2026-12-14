# `snow-validation`: matte heightfield validation renderer

This lab crate renders exported `.snowgrid` files so the snow formation model can be inspected without confusing physics validation with production shading work.

It is deliberately a diagnostic renderer:

- exact primary-ray intersection against the bilinear heightfield;
- analytic bilinear-patch normals;
- hierarchical deterministic sun visibility;
- deterministic uniform-sky occlusion;
- matte rock/snow coverage derived from sampled snow depth;
- fixed exposure and tone mapping;
- no production BRDF, texture detail, vegetation, atmosphere or runtime LOD blending.

The renderer is still strict enough to be useful as a gate. Snow and bare comparison renders use the same bare-ground camera datum, so fresh/wind-loaded/aged/bare comparisons do not move the camera merely because snow depth changed. Camera positions are also clamped above both the target datum and the bare ground below the camera; a validation capture must not begin inside rising terrain.

## Command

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

Useful overrides:

- `--center-x-fraction`, `--center-y-fraction` — extraction centre in source-grid fractions;
- `--views` and `--suns` — comma-separated selections from the camera config;
- `--no-bare-comparison` — skip rendering the bare control pair;
- `--exposure` — override only the diagnostic tone-mapping exposure, never the geometry.

Each output directory contains linear-depth PNGs, matte PNGs and `render-report.json`. The report includes effective cameras, wall-clock render times and, when enabled, snow-vs-bare metrics for changed radiance, hit mismatch, hit-distance difference, sun visibility, sky visibility and snow-covered pixel fraction.

## Camera configs

- `configs/rosengarten-cameras.json`: close/mid/wide views and low/high sun controls for the Rosengarten crop.
- `configs/piste-cameras.json`: overhead/close/grazing track views plus low/high suns and a low cross-wind sun aligned across the ripple-forming direction. The cross-wind sun is intentional: light parallel to ripple crests can hide real relief, so cross-light is required when judging anisotropic ripples.

## Does the local slab reproduce grazing illumination and shadow spread?

Run the optical experiment independently of the matte renderer.

```sh
cargo test --release -p snow-validation --example snow_slab
cargo run --release -p snow-validation --example snow_slab -- 100000 > target/snow-slab.csv
```

The example compares the production two-flux volume response to a three-dimensional photon walk in a laterally infinite layer with free exits. Both use the same optical state. The walk samples exponential scattering distances and [Henyey–Greenstein directions](https://pbr-book.org/4ed/Volume_Scattering/Phase_Functions) and integrates absorption along each trajectory. It treats geometric asymmetry as the phase-function mean cosine. Returned and transmitted flux are integrated over their respective hemispheres. The beam enters in the positive x direction and positive depth. No dielectric boundary, returning substrate light, grain shape distribution or atmospheric term is included. These are model comparisons, not optical measurements of real snow.

**Reading the CSV.** Each row is one channel. R, T and A are fractions of incident energy. The standard error describes sampling uncertainty in R. Paths are shared across RGB and the same seed starts each case, so errors need not be independent. The radial column is conditional on reflection. For an illuminated half-plane x < 0, the edge columns give reflected flux at signed offsets from the cutoff, normalized by the incident flux on the bright side. Divide by walk R for the fraction of fully illuminated reflected flux.

**Result, 2026-12-13.** At 300 kg/m³ with 200 µm grain radius and a 2 mm layer, the two-flux green reflectance was 0.551 at every incidence. For incidence cosines 1, 0.5 and 0.15, 100,000 photons per case gave 0.367, 0.560 and 0.728 respectively, with standard errors below 0.0016. At 20 mm depth and cosine 0.5 the 10 mm shadow-side sample retained 3.7% of fully lit reflected flux with 200 µm grains and 21.5% with 800 µm grains. A constant screen-space blur cannot reproduce both. Validate more phase functions and held-out optical depths before fitting a production response. This experiment neither samples outgoing radiance by view angle nor calibrates glints.

## How far does reflected light travel sideways?

This decides how much small-scale relief the light inside the snow hides. The same photon walk records where reflected photons leave, measured from the entry point, weighted by surviving energy per RGB channel.

```sh
cargo run --release -p snow-validation --example snow_slab -- reach 200000 core > target/snow-reach.csv
```

Without `core` the command runs the full grid (incidence cosines 1, 0.5, 0.15; radii 0.1, 0.2, 0.5, 1 mm; densities 150, 320, 450 kg/m³; depths 2 m and 20 mm; g 0.75 and 0.875). `core` runs only the four cases below. The count is photons per case in the first round. Cases are then extended in 10,000-photon batches until every reported radius has a standard error under 0.8% of itself.

**Which g does the code use?** In `crates/material/src/snow.wesl` (and the same line in `snow.rs`):

```
let extinction = 1.5 * concentration * material_refined_reciprocal(state.grain_radius_m);
let scattering = (1.0 - p.geometric_asymmetry) * extinction;
```

The field `geometric_asymmetry = 0.75` is used as the mean cosine g of the phase function itself, so `scattering` is the transport coefficient μs′ = (1 − g) μext. The walk does the same (μs = μs′/(1 − g), Henyey–Greenstein with mean cosine 0.75). That matches reading 0.75 as g, not as the geometric-optics g_G. If 0.75 were g_G, Libois et al. 2013 give g ≈ (g_G + 1)/2 = 0.875, and μs′ would be half as large (0.125 μext). The g = 0.875 rows use that value in both places, so they have half the μs′ and a transport mean free path twice as long. Which reading is right is not settled here. The code names the field g_G but uses it as g.

**Result, 2026-12-13.** Semi-infinite depth (2 m; transmitted fraction at most 3.4e-5), density 320 kg/m³, grain radius 0.2 mm. ℓ* = 1/μs′. L is 1/√(3 μa(μa + μs′)) and depends on the channel. Radii are in mm, with the standard error in brackets. Reflectance is 0.97 to 0.995.

| g | cos | ch | ℓ* | L | r50 | r90 | r99 |
|---|---|---|---|---|---|---|---|
| 0.75 | 0.5 | R | 1.53 | 82 | 2.66 (0.004) | 14.9 (0.04) | 74.0 (0.32) |
| 0.75 | 0.5 | G | 1.53 | 119 | 2.68 (0.004) | 15.6 (0.04) | 87.2 (0.44) |
| 0.75 | 0.5 | B | 1.53 | 218 | 2.71 (0.004) | 16.4 (0.04) | 109.6 (0.70) |
| 0.75 | 0.15 | R | 1.53 | 82 | 1.49 (0.002) | 9.8 (0.02) | 56.6 (0.29) |
| 0.75 | 0.15 | G | 1.53 | 119 | 1.50 (0.002) | 10.1 (0.03) | 64.7 (0.38) |
| 0.75 | 0.15 | B | 1.53 | 218 | 1.51 (0.002) | 10.4 (0.03) | 77.8 (0.57) |
| 0.875 | 0.5 | R | 3.06 | 116 | 5.26 (0.011) | 28.1 (0.09) | 123.5 (0.66) |
| 0.875 | 0.5 | G | 3.06 | 169 | 5.33 (0.011) | 29.8 (0.10) | 148.1 (0.88) |
| 0.875 | 0.5 | B | 3.06 | 308 | 5.41 (0.011) | 31.9 (0.11) | 190.5 (1.41) |
| 0.875 | 0.15 | R | 3.06 | 116 | 2.68 (0.005) | 18.3 (0.04) | 95.5 (0.46) |
| 0.875 | 0.15 | G | 3.06 | 169 | 2.70 (0.005) | 19.0 (0.05) | 111.4 (0.60) |
| 0.875 | 0.15 | B | 3.06 | 308 | 2.73 (0.005) | 19.9 (0.05) | 138.0 (0.90) |

Half of the reflected energy leaves within 1.5 to 5.4 mm, 90% within 10 to 32 mm, and 99% within 57 to 190 mm. The 99% radius is a tail effect: it grows with the channel's absorption length and is set by rare long paths. A radius that contains 50% is about 1 to 2 ℓ*. L is the wrong length for the central spread; it is 50 to 100 times ℓ*.

Shadow edge, g = 0.75, fraction of the fully lit reflected flux at distance x into the shadow. "Down" is the side the beam travels toward. Standard errors are at most 0.0006. Green is shown here; red and blue differ by under 10% at 10 mm and by up to 60% at 50 mm. The full table, with all channels, both sides and g = 0.875, is in the program output.

| cos | side | 0.5 | 1 | 2 | 5 | 10 | 20 | 50 mm |
|---|---|---|---|---|---|---|---|---|
| 0.5 | down | 0.590 | 0.471 | 0.312 | 0.129 | 0.058 | 0.024 | 0.0068 |
| 0.5 | up | 0.207 | 0.177 | 0.136 | 0.077 | 0.043 | 0.020 | 0.0061 |
| 0.15 | down | 0.584 | 0.418 | 0.240 | 0.086 | 0.037 | 0.016 | 0.0044 |
| 0.15 | up | 0.129 | 0.110 | 0.084 | 0.048 | 0.026 | 0.013 | 0.0037 |

Run time: 406 s on 8 threads of a machine at load average about 100 (1081 s of CPU), 0.55 to 1.07 million photons per case. The full grid was started and stopped unfinished, so only the four cases above have results.

**Limits.** No dielectric boundary: photons leave and enter freely, so total internal reflection, which keeps light in the snow, is missing and the radii could change with it. The medium is homogeneous: no layers, no density change with depth, no substrate. The phase function is Henyey–Greenstein, which has no backscatter lobe; a real grain phase function would change the near-surface spread. Radii are conditional on reflection. The lit-side profile and the other cases in the grid were not run.

## Tests

Current lab tests cover:

1. exact extraction of interpolated snow depth onto the bare-ground heightfield;
2. bit-deterministic threaded matte rendering;
3. camera clearance above bare ground in rising terrain.

## Interpretation limits

Matte images are evidence about geometry and coverage, not final art direction. Native-resolution closeups expose the piecewise-bilinear simulation mesh and input-DEM facets. That is useful for detecting numerical holes, towers and discontinuities, but it should not be read as the final production snow material.
