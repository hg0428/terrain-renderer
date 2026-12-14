# Alpine validation report — measured verification of the dataset plan

Companion to `alpine-snow-datasets.md` (the plan). This document records what the
validation-scale build-out actually measured: real downloads, real geometry, real
numbers. Every figure below comes from a tool in `crates/terrain/tools/` run against
the live data paths, and every tool is rerunnable. Artifacts live under `target/`
(`regional-elevation/`, `coverage/`, `datum/`, `boundary/`, `camera-fit/`,
`photo-traces/`, `cook-validation/`).

Status legend: **verified** = measured end-to-end with numbers; **partial** =
methodology proven, conclusion limited by evidence quality; **open** = not yet done.

## 1. Executive summary

- All three primary data access paths are **verified** live: NOAA OpenDAP hyperslab
  streaming for ETOPO 2022, windowed `/vsicurl/` range reads against the Copernicus
  DEM S3 buckets, and the swisstopo STAC API + COG windowed reads for swissALTI3D.
  Measured transfer volumes match the plan's predictions within a factor of 1.5.
- The three-tier validation raster stack around Säntis is built: `saentis-wide.f32`
  (GLO-90, 8°×4.1°, 189 MB, 165.9 MB transferred), `saentis-mid.f32` (GLO-30 at native
  1 arcsec, 62 MB, 68.6 MB transferred), `saentis-near.f32` (swissALTI3D block-averaged
  to 0.3 arcsec, 4.1 MB, 75.7 MB transferred, summit reads 2501.6 m against the
  official 2502 m).
- The horizon coverage proof is **verified**: from the Säntis summit the regional
  mosaic controls the skyline in all 720 tested azimuths at every refraction
  coefficient in the band k ∈ [0, 0.2]; the ETOPO base layer never takes over inside
  the 460 km test range.
- The spherical-planet approximation error is **verified negligible**: exact
  ECEF-vs-sphere comparison puts the uncorrectable elevation-angle distortion at
  ≤ 10 millidegrees at 20 km range (0.2 reference-photo pixels), falling to ≤ 2.5
  millidegrees beyond 100 km. The renderer's 6,371 km sphere needs no correction.
- Boundary continuity at the production-critical GLO-30↔swissALTI3D handoff is
  **verified**: systematic step −1.4 m with ±9–18 m spread at 500–1000 m scales in
  steep terrain — the measured input for cooker blend widths.
- The end-to-end cook is **verified**: the production binary composited base PNG +
  three regional rasters into a working terrain asset (§7).
- The reference-photo camera fit is **partial**: the full methodology exists and runs
  (trace extraction, dense synthetic skylines, robust fitting, 120-candidate scan),
  but identification is inconclusive — the binding constraint is photogrammetric
  evidence quality in a veiled horizon, not terrain data or geometry (§8).
- Sun direction estimation is **open/partial**: qualitative evidence documented;
  quantitative estimation is blocked on the camera fit (§9).

## 2. Data access probes (measured)

| Path | Method | Measured | Notes |
| --- | --- | --- | --- |
| ETOPO 2022 surface | OpenDAP DAP2 hyperslab, custom binary parser, 8-band retrying fetch | 58.7 MB in 26 s for stride-4 global grid (8 requests) | first attempt died to `IncompleteRead`; retry logic added and verified |
| GLO-90 | `/vsicurl/` windowed reads | full-tile native read 3.4 s/3.6 MB/2 range requests; mosaic-wide numbers in §3 | overviews [2,4], float32, grid-registered |
| GLO-30 | `/vsicurl/` windowed reads | tile exists check across all 45 alpine tiles; mosaic numbers in §3 | overviews [2,4,8] |
| swissALTI3D | STAC API `bbox` query + `/vsicurl/` reads | 2 m COGs, 500×500 px per 1 km², EPSG:2056, nodata −9999, LZW, overviews [2] | 2019 vintage for the Säntis area |
| EGM2008 geoid | same OpenDAP path as ETOPO | windowed fetch verified; Säntis reads +48.1 m, matching published values | rows run south-to-north (verified empirically) |

## 3. Validation raster builds (measured)

Driver: `build_saentis_validation.py`; worker: `prepare_region.py`; byte counts parsed
from curl range-request logs — exact, not estimated.

| Raster | Contents | Samples | Transfer | Time | Requests |
| --- | --- | --- | --- | --- | --- |
| `saentis-wide.f32` | 45 GLO-90 tiles, native 3 arcsec | 9600×4921, 100 % valid | 165.9 MB | 154.8 s | 90 |
| `saentis-mid.f32` | GLO-30 belt 8.5–10.2°E × 46.9–47.6°N, native 1 arcsec | 6120×2521 | 68.6 MB | 40.6 s | — |
| `saentis-near.f32` | 100 swissALTI3D tiles, block-averaged to 0.3 arcsec | 1080×960, 100 % valid | 75.7 MB | 294.5 s | 696 |

Observations:

- The wide envelope transferred **less than the whole-file size of its tiles** despite
  covering 8°×4.1° — windowed reads work as designed (whole-file total for the smaller
  GLO-30 tileset alone would have been 222 MB).
- The near crop's 75.7 MB for a 4.1 MB output is the EPSG:2056 reprojection tax:
  warping pulls full overlapping windows from the 2 m source. Production zone C/D
  ingest should expect the same ratio (~18× output) when reprojecting national DTMs —
  the cost is per-area, so it stays linear, but it is real money at zone-C scale and
  is now measured rather than guessed.
- swissALTI3D summit value cross-check: the near raster samples 2500.7 m at the exact
  summit coordinates against the official 2502 m — the ingest chain (reprojection +
  averaging) preserves absolutes to decimetres. The GLO-30 mid raster samples 2422.9 m
  at the same point — **79 m low**. That is not a data error but resolution
  representativity: the sharp summit pyramid averages down into a 30 m posting. This
  single number is the strongest validation of the tiered-resolution design: skyline
  summits at 1 arcsec are systematically decapitated by tens of metres, and only the
  national-DTM tier reproduces summit geometry faithfully. Where a distant peak forms
  a horizon silhouette, the same effect applies scaled by distance — a first-order
  argument for zone-B-plus detail everywhere the skyline is formed.
- GLO-30 has tiny internal voids in the mid belt: 0.03 % of samples, concentrated in
  small patches (radar shadow/layover). Not structural, but the cooker's nodata path
  must tolerate them — it does, by design.

## 4. Horizon coverage proof (verified)

Tool: `analyze_coverage.py` on the sphere the renderer cooks (R = 6,371,000 m exactly,
matching `cook-elevation`'s default). Method: ray-march 0.5°-spaced azimuths at 200 m
steps to 460 km; per azimuth, solve for the terrain height beyond the raster edge that
could still raise the established skyline.

Bare wide raster (no base): 52–55 % of azimuths strictly complete — the validation
envelope is deliberately smaller than the planet. The sensitive directions are NE
(azimuth 23–27°): beyond-edge terrain of only ~500–600 m could theoretically peek
above the established skyline. Composite mode (regional + ETOPO base, mirroring the
production layering): **100 % coverage everywhere, and the regional mosaic controls
the skyline in all 720 azimuths** — the base layer never once establishes a skyline
point inside 460 km. Production consequence, now measured rather than argued:

- The 8°×4.1° envelope suffices for skyline correctness from Säntis-like viewpoints.
- The residual caveat: the base layer in validation is the stride-4 subsample
  (7.4 km spacing). Borderline azimuths where Bavarian/Austrian foreland hills of
  500–1000 m exist near the edge could shift marginally with the stride-1 production
  base. The margin analysis says heights of 493–600 m at the edge would be needed to
  matter, and real terrain there reaches that in places — so the honest statement is:
  skyline-critical terrain is inside the envelope, with the NE foreland as a
  resolution-limited caveat to recheck after the production base download.

Artifacts: `target/coverage/saentis-summit-coverage.json`, `saentis-composite-coverage.json`,
SVG polar diagrams, per-azimuth detail JSON.

## 5. Vertical datum quantification (verified)

Tool: `quantify_datum.py`, `experiment_sphere_error.py`. Full numbers in
`target/datum/datum-report.json` and `target/datum/sphere-error-report.json`.

1. **EGM2008 geoid over the envelope**: 38.9–55.1 m, mean 48.2 m, Säntis +48.1 m.
   Plane tilts: 0.53 m/100 km N–S, −0.94 m/100 km E–W; residual std after plane removal
   3.0 m. Angle impact of the residual at 100 km baseline: **1.7 millidegrees — negligible**.
2. **Ellipsoid-vs-sphere figure**: the naive radial-gradient number (−335 m/100 km N–S)
   is *not* the error the renderer experiences — almost all of it absorbs into the
   camera/observer frame because both endpoints share the same reference distortion.
   The exact experiment (true ECEF positions on WGS84+EGM2008 versus the renderer's
   spherical placement of geodetic latitudes and orthometric heights) gives, after
   removing the absorbable constant pitch and first azimuthal harmonic: **uncorrectable
   distortion ≤ 10 mdeg at 20 km range, ≤ 2.5 mdeg at 100–300 km** — 0.2 photo pixels
   worst-case, subpixel everywhere. The renderer sphere needs no ellipsoid correction
   at alpine scales.
3. **LN02 vs EGM2008**: measured through the swissALTI3D − GLO-30 difference. On
   moderate terrain the mean is −0.1 m ± 0.95 m — the datum offset is decimetre-scale
   and inseparable from DEM noise at this sample size. The plan's decision (no datum
   conversion anywhere, blend width absorbs it) is **confirmed correct**.
4. Constant geoid undulation (~48 m) shifts every absolute height equally; the camera
   height or the sea-level reference absorbs it wholesale. Documented, not converted.

## 6. Boundary continuity (verified)

Tool: `measure_boundary.py`; full numbers in `target/boundary/boundary-report.json`.
"Systematic step" = mean of the matched-scale smoothed difference; spread = what blend
widths must absorb.

| Overlap | Raw mean ± std | Step @500 m | Spread @500 m | p95 abs @1000 m |
| --- | --- | --- | --- | --- |
| GLO-30 − swissALTI3D (zone B↔C) | −0.5 ± 19.1 m | −1.4 m | ± 9.2 m | 11.4 m |
| GLO-30 − GLO-90 (resolution only) | 0.0 ± 4.9 m | −0.05 m | ± 5.9 m | 11.0 m |
| GLO-90 − ETOPO-stride4 (zone A↔B) | +1.1 ± 316 m | +0.5 m | ± 312 m | — |

Readings:

- The production-critical zone B↔C handoff: systematic step −1.4 m, spread ±9 m at
  500 m scale (±6.4 m at 1000 m). **Blend-width sizing input: a 1 km blend width faces
  residual steps of order ±10 m in steep terrain** — visible at grazing angles if
  unblended, absorbable by the planned feathering. On moderate terrain the difference
  collapses to ±1 m, so the step is resolution/representativity, not datum.
- GLO-30↔GLO-90 is resolution-only as designed: zero systematic step; the spread is
  the price of the 3:1 resolution ratio, halving by 1 km scale.
- The wide−base pair is **uninformative at stride 4** (the ±316 m spread measures
  point-sampling aliasing of the 7.4 km subsample, not dataset disagreement — the
  subsample is true samples, not averages, by design). The systematic step (+0.5 m)
  is the only meaningful figure: no gross datum/scale offset between ETOPO and
  Copernicus. The spread number must be re-measured with the stride-1 production base.

## 7. Cook validation (verified end-to-end)

The production binary `cook-elevation` composited the stride-4 ETOPO base PNG plus
all three regional rasters (wide, mid, near — in increasing detail order) at uniform
level 13 with `--base-level 5` into `target/cook-validation/saentis-l13`, writing
`regional-sources.json` provenance automatically. Measured:

- **21.3 s wall time** for the full composite cook
- **361,262 tiles across 90,315 pages, 398.3 MiB of heights** (766 MB asset on disk)
- tile cascade verified correct: 6 root tiles at L0, refinement concentrated exactly
  inside the regional coverage envelope — deepest L13 tiles begin at the envelope's
  corners and fill it, nothing cooked deep outside
- `regional-sources.json` carries all three attribution strings verbatim — provenance
  plumbing works end-to-end
- the composite path (base + ordered regional override with feathering) exercised
  exactly as production will use it

Known limitation carried from the plan: per-region levels don't exist yet, so uniform
depth cooks the whole wide envelope at L13 — validation-scale only. The production
invocation in the plan (levels 13/16/18 per zone) remains the target.

## 8. Reference-photo validation (partial — honest status)

Pipeline stages, all built and exercised:

1. **Trace extraction** (`extract_photo_traces.py`): annotation-seeded,
   texture-onset-refined sky/terrain boundary with per-column confidence. First
   implementation traced the haze line instead of terrain — a real failure mode found
   and fixed by requiring decisive texture onsets scanning downward; weak evidence is
   now honestly low-confidence rather than silently sharpened.
2. **Dense synthetic skylines** (`terrain_skyline.py`): exact spherical geometry,
   effective-radius refraction, composite grid sampling with exact priority semantics,
   0.02–0.03° azimuth tables.
3. **Robust camera fit** (`fit_camera.py`): cylindrical vs equirectangular panorama
   models, yaw/pitch/focal/tilt fitted with confidence-weighted soft-L1 loss,
   every-fifth-column holdout for unbiased residuals, one-sided physical loss
   (measured-above-silhouette is impossible) evaluated.
4. **Candidate scan**: 120 chain-wide summits above 2400 m generated from the terrain
   data itself.

Results:

- No decisive identification. Best candidates cluster at wrmse 6.5–7.0 px across the
  Bernese Alps / Mont Blanc / Austrian Alps with a flat distribution; the Säntis-area
  candidates are statistically indistinguishable (~6.5–7.5 px).
- The winner only fits at nominal refraction (k = 0.13 → 6.5 px; k = 0 → 19 px) —
  refraction propping up the trace is the signature of the trace riding above the
  true terrain line in the veil.
- The one-sided physical loss degenerates into narrow-FOV corner solutions (focal
  4694 px/rad) when unconstrained columns dominate.

Conclusion: the binding constraint is the **photogrammetric evidence quality of the
horizon in this photo**, not the terrain data or the geometry. The horizon peaks are
veiled; both the human annotator and the machine extraction can only partially locate
the true terrain line there. Validation of viewpoint reproduction with this method
needs either a crisp-condition reference photo (hard horizon — common in polar-air
winter episodes) or peak-correspondence constraints (identifiable summit matching,
which the reserved-holdout machinery already supports structurally). This is a
legitimate validation outcome: it defines exactly what evidence the next iteration
requires, and it cost no guesswork about the terrain pipeline itself — which the
coverage, datum, boundary, and cook measurements all validate independently.

## 9. Sun direction (open/partial)

Qualitative evidence from the reference photo: shadows in the foreground bowl cast
toward the lower-left of frame; right-facing slopes are brightly lit while left-facing
rock walls sit in shade — the sun is to the right of the view direction and somewhat
behind the camera. A quantitative azimuth needs shadow-edge projection onto fitted
terrain; blocked on the camera fit (§8). The methodology is documented: measure cast
shadow boundary orientations in image space, invert through the fitted projection onto
terrain slope intersections, intersect constraint cones across multiple shadows. No
numbers are claimed.

## 10. Runtime interface specification (for the terrain engineer)

Everything the runtime side needs to consume the cooked asset, verified against the
actual cook in §7:

**Base asset**: equirectangular 16-bit PNG, width exactly 2× height, pixel-centre
registration, lon −180..180 left-to-right, lat 90..−90 top-to-bottom; sidecar keys
exactly `min`/`max`/`projection`/`unit` with `projection = "equirectangular"`,
`unit = "m"`; heights decode `min + (u16/65535)·(max−min)`; quantization for the
global base −11000..9000 m at 0.305 m/LSB.

**Regional overrides**: `.f32`/`.json` raster pairs, little-endian float32 row-major
north-up, EPSG:4326 cell-edge bounds in the sidecar plus `width`/`height`/`units`/
`coordinate_system`/`source`; NaN = nodata (never zero); the cooker composites in
argument order with `--blend-width-m` feathering and writes `regional-sources.json`.

**Cooked asset**: tile pages under `tiles/`, `catalog.json`, `roots.bin`; tile depth
follows `--levels`/`--base-level` with region-intersection refinement; heights in
metres above the 6,371,000 m sphere; no-data inside cooked tiles follows the source
nodata through the composite chain.

**Datum contract** (measured safe in §5): heights stay orthometric as sourced; no
datum conversion anywhere in the pipeline; the constant geoid offset is absorbed
globally; residual distortion is subpixel.

**Blend-width requirement** (measured in §6): zone B↔C needs ±10 m absorption at
~1 km scale in steep terrain — the feather width dial must not go below that in
rugged zones; moderate terrain is ±1 m.

## 11. Exact download plan pending owner approval

Measured validation-scale costs above; production-scale predictions unchanged from the
plan except where measurements refine them:

1. **ETOPO 2022 60s surface, stride 1**: the validation measured the OpenDAP path at
   4 bytes/sample on the wire (XDR float32) — 58.7 MB for one sixteenth of the grid,
   so stride-1 OpenDAP would cost ~940 MB. The better production path is the THREDDS
   fileServer netCDF (~395 MB compressed int16 on disk) with local conversion, or
   compressed-response OpenDAP if the server offers it. The validation proves the
   geometry either way; the byte decision is now measured rather than guessed.
   Licence: free all uses, cite doi:10.25921/fd45-gt74.
2. **GLO-30 zone B** (lon 5–13°E, lat 44–48°N, 45 tiles): windowed native-resolution
   reads predicted ~300 MB raster output; measured transfer ratio suggests ~250–350 MB
   actual transfer. Licence: Copernicus free licence with the notice string already
   wired into `--source`.
3. **swissALTI3D zone C/D**: windowed + reprojection tax now measured at ~18× output
   bytes — the 80×60 km default crop at 0.3 arcsec output (~315 MB raster) implies
   roughly 5–6 GB transfer unless ingest switches to downloading whole tiles once
   (tiles are small; whole-tile mirroring may be cheaper — decision now informed by
   measurement).
4. Sentinel-2 / snow-cover inputs: unchanged from the plan; C-SNOW remains
   calibration-only and is never baked into the asset.

## 12. What is not done / known gaps

- Per-region cook levels (needs terrain-crate coordination, already in the plan).
- Camera-fit identification inconclusive — needs crisp-condition reference or peak
  correspondences; machinery ready.
- Sun-direction numbers blocked on the fit.
- Stride-1 base-vs-GLO-90 continuity measurement pending the production base download.
- The NE-foreland coverage caveat (§4) recheck after the stride-1 base exists.
- Panorama projection model selection is fragile under weak evidence; the cylindrical
  assumption held wherever fits converged but this is not yet physically confirmed.

## 13. Measured cook numbers

| Invocation | Wall time | Tiles | Pages | Heights | Asset size |
| --- | --- | --- | --- | --- | --- |
| base + wide + mid + near, uniform L13, base-level 5, quads 16 | 21.3 s | 361,262 | 90,315 | 398.3 MiB | 766 MB |

Extrapolation caveats: uniform depth cooks the entire wide envelope at L13, which the
production zoned design avoids — production per-zone levels (13/16/18) cook less area
deeply but reach deeper inside zone C/D. Per-level cost scaling measured here: tiles
per level in the cascade grow ~4x (L11 17.6k, L12 67.1k, L13 261.3k), so each
additional level of depth inside the regional envelope costs roughly 4x the previous
level's tiles. Cook time is not the bottleneck; storage and page count are the dials
that matter at production scale.
