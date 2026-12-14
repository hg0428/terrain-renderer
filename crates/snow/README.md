# `snow`: deterministic offline snow formation and surface baking

`snow` is the offline producer for the renderer's shared terrain-surface snow contract. It simulates a connected metric terrain grid through an ordered weather history, then optionally bakes the resulting physical surface into the versioned terrain elevation asset format.

This is not a shader trick and not a production runtime snow BRDF. The important outputs are actual conserved mass, depth, density, grain size and crust fields. The matte validation renderer in `lab/snow-validation` exists only to inspect those fields honestly.

## Output contract

Every exported snow sample maps directly to:

```rust
terrain::SnowState {
    depth_m,
    density_kg_m3,
    grain_radius_m,
    crust,
}
```

Contract rules:

- `depth_m` is radial snow depth in metres and equals mass per horizontal area divided by bulk density.
- `density_kg_m3`, `grain_radius_m` and `crust` are bulk column properties; crust is in `[0, 1]`.
- Bare samples are exactly zero in every snow channel.
- Terrain `ground_m` remains bare ground. Snow never rewrites the bare-ground channel.
- Bilinearly sampled states independently mix mass and volume, then recompute density as mass/volume; depth remains exact under that interpretation.
- The mutable simulation uses `f64` mass per horizontal area as its primary state. `.snowgrid` artifacts quantize the five exported arrays to `f32` and carry a CRC plus exact dimensions/projection metadata.

## Formation model

Events run in explicit chronological order from a serializable `WeatherScenario`:

1. orographic/spatially variable snowfall;
2. wind erosion and downwind deposition with exposure, shelter, wind packing and crust formation;
3. conservative local sloughing plus interface-triggered avalanche runout fans on very steep bedrock;
4. settlement and grain metamorphism;
5. melt/refreeze loss, densification and crust growth;
6. conservative ski/piste track compaction and lateral berm displacement;
7. resolved wind ripples/sastrugi as real mass displacement rather than normal-map detail;
8. named snapshots such as `fresh`, `wind-loaded`, `before-ripples` and `aged`.

Determinism is a hard design constraint. Mutable updates use fixed row-major order. Wind trajectory integration may use worker threads, but only for independent read-only work; all mutable deposits are applied afterwards in exact row-major donor order. The unit tests compare multiple worker counts bit-for-bit with the one-worker schedule.

Georeferenced crops use an exact spherical transverse-Mercator frame with south-to-north rows and west-to-east columns. Regional DEM sampling deliberately calls `terrain::regional::RegionalHeightmap` rather than duplicating interpolation code, so the simulator and terrain baker share the same continuous ground reconstruction.

Ripple wavelengths must be resolved by at least four grid cells. The erosion/deposition displacement is one quarter wavelength, so long ripples remain resolution-independent rather than weakening as the mesh is refined.

## Commands

Build:

```bash
cargo build --release -p snow -p snow-validation
```

Simulate:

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

Simulation output directories are immutable evidence directories; choose a fresh empty path. The command refuses to mix a new run with stale artifacts. Terrain asset baking likewise requires an output path that does not already exist.

Bake:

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

`--region` may be repeated in compositing priority order. Without further options every regional input refines to `--region-level`. For heterogeneous inputs, supply one comma-separated level per input with `--region-levels`, for example `--region wide.f32 --region detailed.f32 --region-levels 10,14`; regional file paths are never parsed for magic suffixes.

Coarse climate cook (snow sequence C). The forcing file holds climate statistics: monthly normals with their lapse rates, daily wet-day and anomaly statistics, snowfall wind, body orbit and atmosphere. A seeded weather generator turns it into days, and the cook runs every cell of a lon/lat grid through the winter. Each cell carries phase, accumulation, horizon-shaded energy balance and melt, refreeze and crust, settlement, shelter-driven drift and gravity transport, with a mass ledger. `--reference-raster` calibrates the sub-grid slope variance against a finer survey.

```bash
uv run crates/snow/tools/forcing_from_meteoswiss.py   # writes target/climate/saentis-forcing.json
target/release/snow-cook coarse \
  --forcing target/climate/saentis-forcing.json \
  --raster target/regional-elevation/saentis-wide.f32 \
  --reference-raster target/regional-elevation/saentis-near.f32 \
  --crop 5.5 44.5 13.5 48.6 --block 2 \
  --out target/climate/coarse-wide-6s
```

`crates/snow/tools/procedural_body.py` writes a generated terrain, body and forcing that share no numbers with the Säntis, for the same command. Pass the cook to `bake` with `--coarse DIR`. Outside the fine grid, the bake decides each vertex covered or bare, so the covered share follows the cook. It compares the vertex's slope (at 30 m or the source raster's pixel, plus body-fixed noise for the unresolved variance) with the cell's holding threshold, and a covered vertex takes the cell's conditional depth. The fine snow feathers into it by choosing one side per vertex, never by mixing depths. The bake report's `coarse_cover` lists cooked against baked cover by elevation band.

Useful validation subcommands:

```bash
target/release/snow-cook analyze --snow FILE.snowgrid --out FEATURES.json
target/release/snow-cook compare --snow-a A.snowgrid --snow-b B.snowgrid --out COMPARE.json
target/release/snow-cook compare-curtain --snow-a INNER.snowgrid --snow-b CURTAIN.snowgrid --out CURTAIN_COMPARE.json
target/release/snow-cook fingerprint FILE ...
```

Every simulation output directory contains:

- `scenario.json` — the effective scenario after command-line overrides;
- `fresh.snowgrid`, `wind-loaded.snowgrid`, `aged.snowgrid`, `final.snowgrid` and any scenario-specific snapshots;
- `report.json` — mass ledger, artifact fingerprints, event timings, memory estimates, feature analysis and output-contract metadata.

## Validation status and reproduction

The consolidated evidence is in:

- `crates/snow/VALIDATION.md` — human-readable gates, exact commands, visual assessment and limitations;
- `target/snow/final/validation-gates.json` — machine-readable measurements collected from the canonical artifacts.

The current canonical test status is:

- `snow` unit tests: 9/9 pass;
- `snow` integration tests: 11/11 pass;
- `snow-cook` CLI unit tests: 2/2 pass;
- `snow-validation` tests: 3/3 pass.

## Current limits

- The coarse cook is uncalibrated. The summit cell holds about 360 kg/m² of SWE at the scene day, probably low: there is no gauge-undercatch correction and no spin-up before 1 August. Thin-snow cover in the forelands is overstated, because there's no ground-roughness input. Latent heat and sublimation are missing, and rain does not enter the pack. One weather sequence drives the whole domain, and 84 % of the Säntis forcing cells lie outside Swiss coverage and are extrapolated. Above 1,400 m, south-facing slopes hold as much snow as north-facing ones; this hasn't been diagnosed. There is no satellite comparison yet.

- The formation model is a deterministic parameterized snow system, not a calibrated avalanche-dynamics or blowing-snow CFD solver. Byte-identical artifacts are proven for independent runs on the validation host; cross-platform bitwise identity is not yet guaranteed because transcendental floating-point library implementations can differ.
- Wind export at the connected crop boundary is real mass loss for the crop, and there is no compensating inflow from outside terrain. Larger crops are needed if near-boundary snow distribution matters. Baking uses an explicit snow-edge feather (500 m in the canonical asset). With `--coarse` the fine snow feathers into the coarse cook; without it, into bare ground. The transition zone is compositing, not interpreted physical snowpack.
- Core 2.5 m terrain cells cannot resolve the separate ruts of sub-metre ski tracks. Tracks are still conservative there, but the high-resolution piste validation crop is the meaningful close-up gate.
- Native-resolution heightfield closeups still expose the 2.5 m bilinear simulation mesh. The regional input DEM is continuously reconstructed, but production shading will still need deliberate filtering/normal treatment; mesh facets are not snow-state holes. The single-valued heightfield also cannot represent overhangs, true cornices or vertical snow/ice walls.
- The matte validation renderer is not the production renderer and does not implement the final snow BRDF, vegetation, texture detail, atmosphere or runtime LOD blending. Its lighting is direct sun plus finite-sampled uniform sky without indirect bounce; narrow fully sample-occluded crevice pixels can therefore be black even when the primary geometry intersection is valid.
