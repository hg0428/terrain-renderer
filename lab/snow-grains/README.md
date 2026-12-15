# `snow-grains`: grain-resolved snow reference renderer

The real-time snow is a Kubelka–Munk slab under a GGX interface (`crates/material/src/snow.wesl`, `crates/shaders/wesl/pbr/layered.wesl`). It was checked against a continuum photon walk (`lab/snow-validation/examples/snow_slab.rs`), but nothing in the repository says what snow does below a few millimetres. This crate is a CPU path tracer of explicit, packed ice grains. It answers four questions with numbers:

1. **Lateral transport.** How far from a narrow beam's entry point does the reflected energy leave (radii holding 50%, 90% and 99%, per RGB channel, at incidence cosines 1, 0.5 and 0.15)? How does that compare with the continuum walk the production slab is checked against?
2. **Brightness variance against footprint.** What is the coefficient of variation (CV) of pixel radiance for square footprints from 0.02 mm to 20 mm, and does the non-specular part follow 1/√N in the number of grains N under the footprint?
3. **Glints.** What fraction of pixels is above 5×, 20× and 100× the mean, per footprint and grain shape, including refraction glints (the 22° halo)?
4. **Bright surface layer.** Does the explicit packing reflect differently near the surface than the matched continuum (total albedo and reflectance at view zeniths 0°, 60° and 80°, sun zeniths 30° and 70°)?

It is a lab experiment, not part of the renderer. Nothing in `apps/explorer` uses it. Every number below is a CPU measurement on one machine (Apple M3 Max, 14 threads, release build), run 2026-12-13. Output files are in `lab/out/snow-grains/` (git-ignored); the exact command for each table is given with it.

## Model

- **Ice.** n = 1.31, no dispersion. Bulk absorption per RGB is `ice_absorption_rgb_m` from `snow_optics` (0.135, 0.064, 0.019 per m), applied along the path length inside ice with no enhancement factor. Air does not absorb. Fresnel is unpolarised, with total internal reflection. Each interface event picks reflection or refraction stochastically, so one geometric path serves all three channels and only its weight differs.
- **Grains**, four runs, each with the same equivalent optical radius 3V/S = 0.2 mm (also 0.1 and 0.5 mm for spheres): (a) lognormal spheres, σ = 0.25; (b) sintered clusters of 2–4 overlapping spheres (exact union geometry); (c) hexagonal prisms, aspect 1, random orientation; (d) hexagonal plates, aspect 0.2, tilt from the vertical |N(0, σ)| with σ a parameter (`--tilt-deg`, default from `pack.rs`). The lognormal size spread makes the Sauter radius 3ΣV/ΣS about 0.2256 mm, and that is the radius the continuum is given.
- **Packing.** Monte Carlo compression (shake, grow past touching, push overlaps apart) to a periodic cell, volume fraction 0.35 (also 0.17 and 0.49), 12.8 mm × 12.8 mm by 3.2–6.2 mm tall. The cell is repeated downward in z; the surface is z = 0 and a grain is kept when its centre is below z = 0. Rays see laterally unwrapped true positions through a voxel grid with a DDA, so the periodic images are not visible as a repeating tile in one ray, though a long path does revisit the same tile. `PACK_MARGIN` 1.001 leaves a hair of air between grains.
- **Hybrid depth.** The explicit region is `--depth-mm` deep (default 10 mm, rounded up to whole tiles: 12.8 mm for a 3.2 mm tile). Below it, a continuum "tail" returns photons upward through the plane. The default tail uses the extinction, g and absorption measured by this same tracer on isolated grains (`--tail grain`); `--tail production` uses the production formulas; `--tail none` discards them. A photon re-entering the explicit region inside a grain is backed out along its own path to the grain surface first (an arbitrary direction inside a sphere traps it in whispering-gallery orbits).
- **Continuum comparators**, both with the production walk's rules (free entry and exit, no air–snow interface, Henyey–Greenstein): **production** is extinction 1.5 c/r, g = 0.75, absorption k_ice · 1.6 · c, read from `material::snow::snow_default_optics_params()`; **isolated grain** is the extinction, g and B measured here by tracing single grains (below). c = density/917. The comparator radius is the Sauter radius.

Isolated-grain optics measured by this tracer (geometric optics only, diffraction not included, so g is the ray part g_ray; with diffraction the total g would be about (g_ray + 1)/2):

| shape | extinction (c/r_Sauter) | g_ray | B (absorption enhancement) |
|---|---|---|---|
| sphere | 0.750 | 0.782 | 1.25 |
| cluster | 0.717 | 0.731 | 1.54 |
| prism | 0.750 | 0.543 | 1.72 |
| plate | 0.750 | 0.747 | 1.72 |
| production | 1.5 | 0.75 | 1.6 |

The extinction is the Cauchy value 0.75 c/r, half the production 1.5 c/r. So the production μs′ is about 2.3× the sphere's measured one (using total g ≈ 0.89 for the sphere). This matters for every comparison below.

## Check against the dilute limit

Before trusting the explicit tracer it was run where the continuum is exact: volume fraction 0.03, 40 mm cell, 40 mm tile, 160 mm explicit depth, 20,000 photons per case (`transport --shape sphere --phi 0.03 --cell-mm 40 --cell-z-mm 40 --depth-mm 160 --photons 20000 --cos 1,0.15`). Green channel, r50 / r90 / r99 in mm:

| cos | explicit | continuum, isolated grain | continuum, production |
|---|---|---|---|
| 1 | 118.7 / 617.7 / 2771 | 116.3 / 607.6 / 2681 | 50.5 / 282 / 1456 |
| 0.15 | 43.1 / 294 / 1757 | 44.3 / 290 / 1710 | 19.9 / 131 / 875 |

The explicit tracer agrees with the continuum built from its own measured grain optics within 2–3% (bootstrap sd 1–2% on r50, 3–5% on r99), and an earlier run at the same density gave total albedo 0.9688 explicit against 0.9701 for the isolated-grain continuum. The mean free path in air in the dense packing was 0.587 mm measured against 0.559 mm expected for 4(1−φ)ρ/(3φ) at φ = 0.35 (exact only for non-overlapping convex grains placed independently). This is evidence that geometry, the DDA, Fresnel and absorption are consistent. It does not validate the dense packing, which has no analytic answer. In dilute small cells (12.8 mm cell with a 3.2 mm tile) a periodic channelling artefact doubled r50; the dense runs have a tile height of 5 or more mean free paths and are not affected, and cell sizes 6.4, 12.8 and 25.6 mm give the same r50 within 0.3% (below).

## Q1: how far does reflected light travel sideways?

```sh
target/release/snow-grains transport --shape sphere --photons 100000   # also cluster, prism, plate
```

Sphere, φ = 0.35, r = 0.2 mm, 100,000 photons per incidence, 12.8 mm cell and explicit depth, grain tail. Radii in mm (r50 / r90 / r99). The bootstrap sd is under 1% on r50, 1–2% on r90 and 1–3% on r99.

| cos | ch | explicit | continuum, production | continuum, isolated grain |
|---|---|---|---|---|
| 1 | R | 10.65 / 52.0 / 198 | 4.33 / 22.9 / 99 | 9.82 / 49.5 / 189 |
| 1 | G | 10.87 / 56.0 / 242 | 4.39 / 24.4 / 118 | 10.02 / 53.7 / 231 |
| 1 | B | 11.11 / 61.2 / 324 | 4.47 / 26.2 / 149 | 10.23 / 58.6 / 310 |
| 0.5 | R | 8.05 / 40.7 / 169 | 2.99 / 16.6 / 81 | 6.74 / 36.0 / 159 |
| 0.5 | G | 8.17 / 43.1 / 202 | 3.02 / 17.4 / 95 | 6.84 / 38.2 / 189 |
| 0.5 | B | 8.30 / 46.1 / 262 | 3.05 / 18.4 / 119 | 6.93 / 40.9 / 239 |
| 0.15 | R | 6.40 / 34.9 / 154 | 1.66 / 10.8 / 62 | 3.68 / 23.8 / 125 |
| 0.15 | G | 6.48 / 36.7 / 182 | 1.67 / 11.1 / 71 | 3.72 / 24.8 / 147 |
| 0.15 | B | 6.57 / 38.9 / 231 | 1.69 / 11.5 / 86 | 3.76 / 26.0 / 182 |

Green radii for the other shapes (explicit | isolated-grain continuum; the production column is the same as above):

| shape | cos 1 | cos 0.5 | cos 0.15 |
|---|---|---|---|
| cluster | 8.03 / 44.9 / 198 \| 8.45 / 45.5 / 199 | 6.27 / 34.2 / 168 \| 5.84 / 32.5 / 158 | 4.88 / 27.7 / 153 \| 3.27 / 21.4 / 124 |
| prism | 5.11 / 28.1 / 131 \| 4.62 / 26.3 / 122 | 4.20 / 22.3 / 111 \| 3.29 / 18.9 / 103 | 3.79 / 19.6 / 101 \| 2.09 / 12.7 / 78 |
| plate | 11.34 / 61.0 / 231 \| 8.55 / 45.3 / 193 | 6.12 / 33.3 / 152 \| 5.90 / 32.6 / 157 | 5.46 / 25.5 / 128 \| 3.30 / 21.4 / 123 |

Red and blue for these shapes are in `transport-<shape>.json`. The non-specular and all-reflected radii differ by under 6% (first-surface reflection carries 0.4% of the energy at cos 1 and about 4% at cos 0.15).

What this says:

- The production continuum (the walk the slab is validated against) puts the median reflected photon 2.4–3.9× closer to the entry point than explicit spheres do: green r50 4.4, 3.0, 1.7 mm against 10.9, 8.2, 6.5 mm. Even the continuum built from this tracer's own measured grain optics is closer at grazing incidence (3.7 mm against 6.5 mm at cos 0.15, a factor 1.74).
- At normal incidence most of the production gap comes from the optical parameters, not the packing: the continuum built from this tracer's measured grain optics (extinction 0.75 c/r, g_ray 0.78) is within 8% of the explicit r50. The production extinction 1.5 c/r is twice the geometric-optics value, and its g = 0.75 is below the total g of a sphere with diffraction. This tracer has no diffraction, so it cannot say whether diffraction (a forward-peaked part of the extinction that barely changes transport) justifies 1.5 c/r. What it does say is that the production parameters, read as extinction and Henyey–Greenstein mean cosine, give a reach 2.4–3.9× shorter than packed ice grains in geometric optics.
- Beyond that, the explicit packing spreads light further than the grain-matched continuum at grazing incidence (×1.08 at cos 1, ×1.19 at 0.5, ×1.74 at 0.15 for spheres, same ratios at 0.1 mm and 0.5 mm radius). A near-surface layer with real gaps between grains is not a homogeneous continuum, and the air–snow interface (present in the explicit run, absent in both continua) also acts. This experiment does not separate those two.
- The 99% radius is a tail quantity set by rare long paths and by absorption length per channel, as in the continuum study.
- Shape matters a lot: at cos 1 prisms spread 2.1× less than spheres (g_ray 0.54 against 0.78), plates slightly more.

Sensitivity (sphere, green, cos 1 unless stated; 100,000 photons):

| change | r50 | r90 | r99 | note |
|---|---|---|---|---|
| baseline (12.8 mm cell, depth 12.8 mm, grain tail) | 10.87 | 56.0 | 242 | 37% of green energy passes through the tail |
| explicit depth 25.6 mm | 10.92 | 57.4 | 239 | 21% through tail |
| explicit depth 51.2 mm | 10.95 | 58.4 | 247 | 10% through tail |
| production tail, depth 12.8 mm | 10.41 | 38.6 | 128 | tail optics change r90 by 30% |
| cell 6.4 mm / 25.6 mm | 10.89 / 10.89 | 56.2 / 56.2 | 239 / 243 | |
| φ = 0.17 | 22.31 | 117.2 | 500 | 60% through tail; r90/r99 depend on the tail |
| φ = 0.49 | 8.31 | 41.2 | 171 | |
| r = 0.1 mm / 0.5 mm | 5.53 / 26.5 | 29.6 / 125.7 | 142 / 473 | scales with r |

r50 does not depend on the tail model (within 5% across the four tail choices); r90 and r99 do, at the explicit depth used here. Quote r90 and r99 for the default case as "with the grain tail below 12.8 mm". With 50 mm explicit depth they change by 1–2%. The φ = 0.17 row should be read with its 60% tail share in mind.

## Q2: pixel brightness variance against footprint

```sh
target/release/snow-grains variance --shape sphere --cell-mm 25.6 --spp 8   # cluster, prism, plate likewise
```

Orthographic camera, sun zenith 30° (0.53° diameter), uniform sky 0.12 (sun radiance π/Ω_sun, so the sun's normal irradiance is π), view zeniths 0°, 60° and 80°, azimuth 90° from the sun. Base pixel 0.02 mm, 8 samples per pixel (13.1 M camera paths per view for 25.6 mm). Footprints are block means of the base pixels at powers of 2, 0.02 to 5.12 mm; the largest reportable is the cell side divided by 5 (25 blocks). Both Fresnel children of the first interface are followed. Paths are cut after 16 events. The exact sun disc is evaluated only for exits after one interface event (depth 1, the first-surface part and the plain exit); deeper exits use a smoothed (10°) sun, calibrated by a pilot run. Cut paths use a closure (their remaining weight times the pilot's mean return). The sampler variance (variance inside the 8 samples of a pixel) is subtracted from the block variance; the "noise share" column in the JSON is its fraction.

N is the number of distinct first-hit grains per footprint (visible grains per mm² × area). Visible grains per mm² at views 0° / 60° / 80°: sphere 19.7 / 10.9 / 4.2, cluster 15.0 / 7.7 / 3.1, prism 12.7 / 6.8 / 2.8, plate 4.5 / 3.0 / 1.6.

CV of the non-specular green radiance, sphere (mean 1.012, 0.880, 0.748 at the three views):

| footprint mm | N (view 0) | CV view 0 | N (60) | CV 60 | N (80) | CV 80 |
|---|---|---|---|---|---|---|
| 0.02 | 0.01 | 0.062 | 0.003 | 0.130 | 0.001 | 0.253 |
| 0.08 | 0.13 | 0.046 | 0.07 | 0.100 | 0.03 | 0.210 |
| 0.32 | 2.0 | 0.0223 | 1.1 | 0.055 | 0.43 | 0.135 |
| 1.28 | 32 | 0.0074 | 17.8 | 0.0165 | 6.9 | 0.054 |
| 5.12 | 516 | 0.0017 | 285 | 0.0043 | 111 | 0.0116 |

Rows at every footprint, for all four shapes, are in `variance-<shape>.json`. The footprint goes only to 5.12 mm in the 25.6 mm cell (25 blocks) and to 10.24 mm for spheres in a 51.2 mm cell. The 20 mm footprint of the brief was not measured: it needs a cell of at least 100 mm, and anything larger than 10 mm is an extrapolation of the fitted law. Fit over footprints with N ≥ 4 and at least 16 blocks (log CV against log N; c is the median of CV·√N over those rows):

| shape | view 0: slope, c | view 60: slope, c | view 80: slope, c |
|---|---|---|---|
| sphere | −0.49, 0.041 | −0.49, 0.070 | −0.56, 0.143 |
| cluster | −0.46, 0.011 | −0.46, 0.037 | −0.53, 0.084 |
| prism | −0.50, 0.051 | −0.51, 0.044 | −0.48, 0.063 |
| plate | −0.37, 0.009 | −0.47, 0.097 | −0.45, 0.257 |

Where N ≥ 4, CV follows N^(−1/2) within ±0.1 on the slope for sphere, cluster and prism, with constant c = CV·√N between 0.011 and 0.14 (0.04–0.07 for spheres and prisms at views 0° and 60°). Below one grain per footprint the CV flattens (single-pixel CV 0.06–0.25 at 0.02 mm for spheres) and an all-row fit gives slopes of −0.2 to −0.35, which is not a 1/√N law and should not be quoted as one. At view 80° the constant is larger (0.12–0.17 for spheres, two independent runs) and the slope is the least steep (−0.46 to −0.56); at that angle visible grains shadow each other, which breaks the independence the 1/√N law assumes. The constant also varies by about 30% between the 25.6 mm and 51.2 mm cells at view 60° (0.072 against 0.045 at the largest footprint), which is the size of the uncertainty on c. The plate's c at view 0° is small because most visible plates lie nearly flat and share the same orientation bias. The plate's slope at N ≥ 4 has only 2–3 usable rows and is the least certain.

Checks:

- Same constants at r = 0.1, 0.2 and 0.5 mm, with the footprint in grain units: c = 0.041 / 0.041 / 0.041 (view 0), 0.054 / 0.045 / 0.052 (60), 0.124 / 0.123 / 0.123 (80). The statistics are scale-free in footprint/r as they should be.
- Cell 25.6 mm (footprints to 5.12 mm) against 51.2 mm (to 10.24 mm, N up to 1700), CV·√N at the largest footprint for views 0°/60°/80°: 0.038 / 0.072 / 0.122 against 0.037 / 0.045 / 0.168. Slopes over N ≥ 4 in the 51.2 mm cell: −0.44 / −0.57 / −0.46.
- Path cut at 8, 16 (25.6 mm cell), 32 and 64 events: view-0 c = 0.039 / 0.041 / 0.040 / 0.042 and view-80 c = 0.122 / 0.143 / 0.127 / 0.128 (12.8 mm cell except the 16-event run). Not sensitive to the cut.
- Exact sun to 4 events instead of 1 (`--nx-sun 4`, 12.8 mm cell): sphere c = 0.071 (view 60, was 0.067), 0.129 (view 80, was 0.127); prism c = 0.070 / 0.105 / 0.140 (views 0/60/80) against 0.062 / 0.064 / 0.103 at depth 1. So for prisms the first-surface-only sun omits up to 40% of the CV at 60°. The CVs in the main table are a lower bound for faceted grains.
- Specular part (the first-surface mirror reflection of the sun and sky, event 1): for the true sun, CV is 21–32 at 0.02 mm and falls to 0–0.6 at 1.28 mm for spheres. It is a rare-event quantity and the per-view numbers are in the JSON (`specular` column of each row).

Time: sphere 66 s, plate 200 s, prism 114 s, cluster 628 s (the cluster pack is serial and slow, 4–6 minutes; the render itself is about 10 s) for the 25.6 mm cell with 8 samples per pixel on 14 threads.

## Q3: glints

```sh
target/release/snow-grains glints --shape sphere --halo 1 --spp 16 --sun-radius-deg 0.265,2    # cluster, prism, plate likewise
```

Same camera as Q2 at 16 samples per pixel (13.1 M camera paths per case, 12.8 mm cell), views 0°, 60°, 80° and a halo case (sun zenith 79°, view zenith 79°, azimuth 180°, a 22° deviation for refraction through 60° facets). Exact sun disc is evaluated to 3 interface events; deeper exits use the smoothed sun. Each case is run with the real sun radius (0.265°) and a 2° radius sun, because the real sun gives almost no hits (below).

Exact sun-disc hits among 13.1 M camera paths, real sun (0.265°) / 2° sun:

| shape | view 0 | view 60 | view 80 | halo (79°) |
|---|---|---|---|---|
| sphere | 41 / 2069 | 45 / 2413 | 58 / 3456 | 90 / 5116 |
| cluster | 25 / 1957 | 42 / 2259 | 57 / 3262 | 99 / 5163 |
| prism | 0 / 1559 | 0 / 6257 | 0 / 123 | 0 / 213 |
| plate | 0 / 194 | 0 / 411 | 0 / 0 | 96 / 180,629 |

At the real sun size, the number of camera paths that hit the sun exactly is 0 to 99 in 13 million. The glint distribution at a given footprint is a rare-event measurement with 0–99 events behind it. Rows for exceedance fractions at each footprint are in `glints-<shape>.json` (`fraction_above_5x`, `_20x`, `_100x`, and a histogram `fraction_above_2_pow_k_times_mean`), together with `max_over_mean`. A typical row, sphere view 0° with the true sun: at 0.02 mm, 1.0e-4 of pixels above 5×, 1.0e-4 above 20×, 1.2e-5 above 100×; at 0.32 mm, 3.1e-3 above 5× and none above 20×; none at 0.64 mm and above. For spheres at views 60° and 80° and for the halo case the same pattern holds (exceedance of 1e-4 to 1e-2 below 0.2 mm, zero at 1.28 mm and above, except the halo, where 1–2% of 0.32–0.64 mm pixels stay above 5×). The above-5×, 20× and 100× fractions are nearly equal at the smallest footprint because a pixel is either hit by the sun disc (then it is thousands of times the mean) or not. Maximum over mean at 0.02 mm is 178 to 13,000 (spheres). The 2° sun puts the 5× fraction at 0.3–1.7% at 0.02–0.08 mm in the halo case, and 5e-4 to 1.4e-3 at views 60° and 80°, with the 100× fraction below 1e-3.

Isolated-grain glint probe: a ray along −view through each of 2 million freshly drawn grains (packed size and orientation law, 50 rays each, 100 M rays), neighbours ignored, counting rays whose exit direction is inside the sun disc after 1, 2 and 3 interface events. Fraction of the grain's projected area that glints, real sun:

| shape | halo (events 1 / 2 / 3) | view 0 | view 60 | view 80 |
|---|---|---|---|---|
| sphere | 1.8e-6 / 4.0e-5 / 0 | 5e-8 (ev 1), 8e-7 (ev 3) | 1.4e-7 | 1.8e-7 |
| cluster | 1.6e-6 / 3.8e-5 / 4e-8 | 8e-8 / 0 / 4e-7 | 1.1e-7 | 2.5e-7 |
| prism | 1.4e-6 / 7.3e-5 / 1.4e-6 | 1.7e-7 | 4.6e-8 (ev 1), 1.1e-6 (ev 3) | 1.1e-7, 1.5e-6 (ev 3) |
| plate | 1.2e-3 / 0 / 1.5e-3 | 3.1e-7 | 9.4e-8 | 2.1e-8 |

With the 2° sun the prism halo share is 2.2e-3 (event 2, the 22° ring) and the plate halo share is 8.7e-3 / 1.1e-2 (events 1 and 3, a plate lying flat mirrors the low sun into the low camera).

What this says:

- At the real sun size, glinting is rare. The share of grain projected area that sends the sun into the camera is of order 1e-7 to 1e-6, except in the plate halo geometry (1e-3, flat plates mirror a low sun), and 4–7e-5 for the prism 22° ring at 22° deviation (events 2). Because this probe ignores neighbours, it is an upper bound for the packed surface; the camera run at the true sun size found 0 exact hits for prism and plate in all but the plate halo case, which is consistent with a few expected hits (about 4 expected for the prism halo given the 213 hits at 2°, 0 observed).
- Sphere "glints" are small bright caustic points from refraction through the grain; their hit counts are 41 to 99 per 13 M paths at the real sun.
- Consequently, for spheres at the real sun size, 1e-4 of pixels at 0.02 mm and 3e-3 at 0.32 mm (about two grains per footprint) are above 5× the mean at view 0°, and nothing at 0.64 mm and above. At footprints of 1.28 mm and above (more than 17 visible grains at views 0° and 60°) no pixel exceeded 5× in the sphere and cluster runs. The prism and plate runs have exceedances at large footprints only in the halo geometry (plate: 1–5% of the 25–100 blocks at 1.28 and 2.56 mm, maximum about 20× the mean, flat plates lying in the sun's mirror direction) and one block in the prism 2° run. This agrees with the CV falling as 1/√N for spheres.
- The flat facets of prisms and plates produce no exact sun hits at 0.265° in any view except the plate halo. The images below show it: the prism has no sparkle at all at the real sun size. Reality has them (the reference photo), which says that prism and plate shapes with perfectly planar facets and exact orientations are too clean, or that sun-hit probability needs a measure the 0.53° disc misses (roughness, curvature, facet normals within a few degrees). This tracer cannot say which.
- The 2° runs are a diagnostic of facet-glint behaviour at a larger solid angle; they are 57 times the solid angle and the hit counts do not scale linearly with solid angle (the halo ring concentrates), so the exceedance fractions of the 2° sun are not an extrapolation to the real sun.

The 22° halo as seen in the halo geometry: prism, 2° sun, mean radiance 0.42 against 0.41 for the real sun; plate 10.05 against 1.14. In the sphere and cluster the halo-case mean radiance is 0.86 / 0.91 (real sun). These are single geometries, not scans over scattering angle.

Time: sphere 74 s, plate 185 s, prism 238 s, cluster 1905 s (alongside other heavy runs on the machine; the cluster scene is slower to trace).

## Q4: is the bright surface layer different?

```sh
target/release/snow-grains albedo --shape sphere --photons 300000   # cluster, prism, plate likewise
```

Forward photons from a plane beam (sun zenith 30° and 70°) and a uniform sky, 300,000 photons per case, 12.8 mm cell, grain tail. The reflectance factor (RF = πΣW / (N ∫cosθ dΩ), 1 for a Lambertian white surface) is averaged over a bin ±2.5° in zenith and ±15° in azimuth around the view (±5° cap at zenith 0°), azimuth measured from the sun's side (0° looks back toward the sun, 180° is forward). Standard error is 0.02 at views 0° and 60°, 0.03 to 0.06 at 80°.

Total albedo (RGB), explicit minus production continuum:

| shape, sun | explicit R / G / B | production R / G / B | isolated-grain continuum R / G / B | first-surface part G |
|---|---|---|---|---|
| sphere, 30° | 0.9584 / 0.9712 / 0.9842 | 0.9700 / 0.9792 / 0.9885 | 0.9592 / 0.9716 / 0.9842 | 0.0061 |
| sphere, 70° | 0.9708 / 0.9798 / 0.9889 | 0.9810 / 0.9869 / 0.9928 | 0.9743 / 0.9821 / 0.9900 | 0.0172 |
| cluster, 30° | 0.9575 / 0.9705 / 0.9838 | 0.9699 / 0.9792 / 0.9885 | 0.9588 / 0.9714 / 0.9842 | 0.0059 |
| prism, 30° | 0.9650 / 0.9757 / 0.9866 | 0.9700 / 0.9792 / 0.9885 | 0.9675 / 0.9774 / 0.9876 | 0.0062 |
| plate, 30° | 0.9542 / 0.9681 / 0.9823 | 0.9699 / 0.9791 / 0.9885 | 0.9559 / 0.9694 / 0.9830 | 0.0128 |
| plate, 70° | 0.9753 / 0.9828 / 0.9905 | 0.9809 / 0.9868 / 0.9928 | 0.9722 / 0.9808 / 0.9895 | 0.0389 |

(Cluster 70°, prism 70° and the uniform-sky rows are in `albedo-<shape>.json`. Albedo standard error is 0.0002.) The explicit green albedo is 0.004 to 0.011 lower than the production continuum at 30° sun (sphere 0.0080, cluster 0.0087, prism 0.0035, plate 0.0110) and 0.004–0.007 lower at 70°. As a fraction of what the production slab absorbs (1 − A, green), the explicit snow absorbs 1.2–1.5 times as much at 30° (sphere 0.0288 against 0.0208). The grain-matched continuum reproduces the explicit total to 0.0004 (sphere), 0.0009 (cluster), 0.0017 (prism) and 0.0013 (plate) at 30° and to 0.002–0.004 at 70°, so the total-albedo difference from production is mostly the continuum parameters (extinction, B), not the explicit packing.

This is a partial test of B = 1.6: the explicit tracer measures B = 1.25 for spheres, 1.54 for clusters and 1.72 for prisms and plates (the production value 1.6 sits inside this range, so the aggregate absorption enhancement is not obviously wrong, but it is shape dependent). Absorbed fraction (1 − A) of the explicit runs relative to the production continuum, green, 30° sun: ×1.4 (sphere), ×1.4 (cluster), ×1.2 (prism), ×1.5 (plate). So the production B = 1.6 is not too small for the albedo of the grain shapes tried; the production albedo is higher than any explicit run mostly through its extinction.

Reflectance factor, green, explicit / production continuum / isolated-grain continuum (sphere), view zenith and azimuth from the sun side (standard error 0.02 at 0° and 60°, 0.03 at 80°):

| sun | view 0° | view 60°, az 0 | view 60°, az 180 | view 80°, az 0 | view 80°, az 180 |
|---|---|---|---|---|---|
| 30° | 1.041 / 1.046 / 1.055 | 0.904 / 0.891 / 0.875 | 0.962 / 1.035 / 1.063 | 0.792 / 0.658 / 0.604 | 0.870 / 0.917 / 0.841 |
| 70° | 0.777 / 0.835 / 0.791 | 0.925 / 0.749 / 0.690 | 1.660 / 1.688 / 1.744 | 0.867 / 0.654 / 0.632 | 2.887 / 3.795 / 3.948 |

Other shapes (explicit only, production above for comparison):

| shape, sun | view 0° | 60°, az 0 | 60°, az 180 | 80°, az 0 | 80°, az 180 |
|---|---|---|---|---|---|
| cluster 30° | 1.040 | 0.898 | 0.966 | 0.784 | 0.872 |
| cluster 70° | 0.890 | 0.966 | 1.426 | 0.990 | 2.197 |
| prism 30° | 1.134 | 0.909 | 1.070 | 0.830 | 0.871 |
| prism 70° | 0.901 | 0.902 | 1.182 | 1.115 | 1.950 |
| plate 30° | 1.142 | 0.738 | 1.056 | 0.615 | 1.040 |
| plate 70° | 0.625 | 0.671 | 3.383 | 0.616 | 6.782 |

What this says:

- **At moderate view angles (0° to 60°) with the sun at 30°, the explicit surface and the production continuum agree within 0.005 to 0.07 in RF** for spheres (the largest difference is the forward view at 60°, 0.96 against 1.04). For a sun at 70° and a view at 0°, explicit spheres are 7% darker than production (0.777 against 0.835).
- **At grazing view (80°) away from the sun, explicit snow is brighter than the continuum**: 0.79 against 0.66 (sphere, sun 30°) and 0.87 against 0.65 (sun 70°), 20–33% higher; cluster 0.78 / 0.99, prism 0.83 / 1.12; the plate shows no excess (0.62 / 0.62). The grain-matched continuum is lower still (0.60, 0.63). So the surface layer scatters more to grazing views on the sun's side than any continuum here, whatever its parameters.
- **At grazing view in the forward direction with a low sun (sun 70°, view 80°, az 180), spheres, clusters and prisms are darker** than the production continuum: 2.89 (sphere), 2.20 (cluster), 1.95 (prism) against 3.80, which is 24–49% less. Plates are brighter, 6.78 against 3.80, because flat plates mirror the low sun forward.
- **Part of this is the air–snow interface, which the continuum comparators lack** (both continua have free entry and exit; the production shader adds a GGX interface on top). The explicit run has the real interface (flat sphere, facet and plate surfaces at grain scale), whose first-surface fraction is 0.6% to 3.9% of incident energy for the shapes at the sun zeniths above. The "non-specular" columns in the JSON remove it: they differ from the totals by 0.005 to 0.07 in RF, up to 0.28 at the grazing forward view with plates. The explicit grazing-backward excess is not first-surface reflection (non-specular 0.787 against total 0.792 for spheres).
- The explicit snow depends on φ little: sphere green albedo at sun 30° is 0.9714 / 0.9712 / 0.9705 for φ = 0.17 / 0.35 / 0.49, view-0 RF 1.05 / 1.04 / 1.06. The production continuum does not depend on φ in these quantities at all (extinction and absorption both scale with density), which is itself an assumption; this experiment finds it holds for spheres to within the noise.
- The grain radius dependence is the expected one: green albedo at sun 30° is 0.9793 / 0.9712 / 0.9538 for r = 0.1 / 0.2 / 0.5 mm, against production 0.9852 / 0.9792 / 0.9672: the explicit absorbs 1.4× the production amount at 0.1 mm and 1.4× at 0.5 mm.
- At φ = 0.49 the prisms and plates did not reach the target: the compression jammed at φ = 0.46 (prisms, r 0.197 mm) and 0.42 (plates, r 0.19 mm), and the cluster at 0.447 (r 0.195), in a 6.4 mm cell with 779–1739 grains. These rows (`sens/phi049-*`) are at the achieved density. The 12.8 mm cell attempts at φ = 0.49 for prisms, plates and clusters were stopped after 20+ minutes of serial packing and are not reported.

## Macro image

```sh
target/release/snow-grains macro --shape sphere --cell-mm 21 --spp 32   # cluster, prism, plate likewise
```

512 × 512 pixels of 0.02 mm (a 10.24 mm square), orthographic camera at 60° from the vertical looking toward the sun, sun elevation 16° (zenith 74°), uniform sky 0.12, 32 samples per pixel, 21 mm cell. Tone: pixel = sRGB(1 − exp(−0.8 · L)), a fixed exposure of 0.8 on linear radiance (one exposure for all four shapes, nothing fitted to the reference). `macro-<shape>.png` and `.json` in `lab/out/snow-grains/`. Mean green radiance: sphere 0.587, cluster 0.522, prism 0.394, plate 1.245 (maximum 1426, 1306, 0.72, 7239).

Compared with `reference-images/real-snow/all/40-closeup-macro-snow.png` (a photograph that is out of focus and compressed, taken with an unknown lens):

- **Sphere and cluster**: grain-scale texture in the right range (each grain about 20 pixels across), with a fine bright speckle from glints and refraction caustics on a soft grey field. The photograph's sparkles are sparse, small, round, and bright against a smooth surface. The render's speckle is denser and the field between sparkles is darker and more textured, because the exact-sun disc is only evaluated for the first three interface events and the closure smooths the rest; deeper sun glints are not in the picture.
- **Prism**: flat grey facets with no sparkle at all, since no facet reflects the real sun disc into the camera (max green radiance 0.72). It looks like crushed grey paper. It is not like the photo.
- **Plate**: large bright white facets (flat plates mirroring the low sun toward a camera facing it). Mean radiance is 2.1× the sphere's. Not like the photo's fine sparkle.
- The explicit tracer at the real sun size does not by itself reproduce the photo's sparkle count. It would need grain shapes with curved or rough faces, or a much larger set of sun-seeking samples. This is stated as a limit, not a finding about snow.

## Curved patch under a low sun

Can the same packed grains produce fine texture in direct sun and a quiet
hollow behind a crest? The patch command crops the packing with a periodic
ridge envelope in grain-centre space. Grain normals and refraction remain
unchanged. The camera and emitter rays intersect the same grains, including
on either side of the crest. The first control uses a 12 mm crest with a 64 mm
wavelength and an orthographic camera at 24° elevation. It is a small geometry
control for 09. Its light, lens and dimensions are independent of the photograph.

```sh
cargo build --release -p snow-grains --locked
for depth in 256 512; do
    target/release/snow-grains patch --shape cluster --phi 0.1636 --r-mm 0.18 \
        --cell-mm 8 --crest-cells 8 --width 36 --height 24 --pixel-mm 1.2 \
        --spp 384 --nx "$depth" --grain-rays 50 --disc-samples 0 \
        --out "target/snow-patch-review/cluster-events-$depth"
done
for samples in 32 128; do
    target/release/snow-grains patch --shape cluster --phi 0.1636 --r-mm 0.18 \
        --cell-mm 8 --crest-cells 8 --width 128 --height 96 --pixel-mm 0.30 \
        --spp 1 --nx 2 --disc-samples "$samples" --grain-rays 50 \
        --out "target/snow-patch-review/disc-$samples"
done
```

The first loop measures camera-path convergence. It saves skylight, first
solar reflection, later solar interactions and combined linear films. A 16°
diagnostic source uses the same paths. It gives a readable shadow control and
cannot be used to extrapolate glint counts for the 0.53° sun. The green weight
still in flight at the cutoff is saved separately. The 256 to 512 event
comparison raised skylight 12.3% and wide-source direct radiance 7.5%, so the
camera films are unconverged.

The second loop isolates first-interface solar reflection. Use
`conditioned-first.radiance.f32` from this run. Its 1-spp camera films are
smoke tests only. For sphere and cluster packs the estimator samples the
finite sun and maps incident directions to mirror points on the sphere
surfaces. It tests internal surfaces in the unions and occlusion along the
camera and light directions. Sphere projected area supplies the weight.
Flat facets and refraction require separate estimators. Mean return between
32 and 128 samples per sphere changed 0.05% on this pack. The source visibility
and projected area have an analytic, single-sphere test.

The [slice notes](../../docs/plans/snow-panorama.md#powder-patch-and-pore-slope-experiment)
record the independent Explorer ablation and the remaining acceptance gates.

## Forward photon films for the 09 texture study

Can the same grain pack explain the dense shoulder texture and the flatter,
directional bands in 09? `photon-film` launches from the 0.53° solar disc and
the sky. It records first reflection, transmission through one spherical
component, and the other paths separately. The camera is orthographic. It bins
the last interaction in the central view and records results for several
acceptance cones. Finite cones blur directional response and can include
surfaces hidden from the central camera. The stored images include independent
raw component films at each cone radius.

```sh
target/release/snow-grains photon-film --shape cluster --phi 0.1636 \
    --r-mm 0.18 --cell-mm 10 --crest-mm 13 --crest-cells 6 --across-cells 3 \
    --bend 0.14 --width 168 --height 112 --pixel-mm 0.22 --view-zen 70 \
    --view-az 170 --sun-zen 76 --sun-az 10 --nx 384 --photons 3600000 \
    --sky-photons 1200000 --disc-samples 24 --grain-rays 48 \
    --out target/snow-photon-film/reproduction
```

Add `--ripple-mm 0.18 --ripple-count 21` for shallow geometric bands.
`--disc-samples` estimates the first reflection and single-sphere transmission
in the exact camera direction. Both entry and exit are visibility tested
against the pack. The transmission estimator uses the analytic inversion of
Snell refraction through a sphere and weights by the projected-area Jacobian.
When compositing the conditioned films, omit the corresponding solar photon
films. Retain the solar `other` component and all the sky components. The
conditioned single-sphere film excludes any intervening boundary between two
separate grains.

`--roulette-after` starts probabilistic continuation in 64-event intervals.
Survivors carry reciprocal probability weights. The final `--nx` cap still
drops unfinished paths. The sidecar reports that remaining weight by
illuminant. The received-photo comparison and current measurements are in
the [slice notes](../../docs/plans/snow-panorama.md#reference-09-texture-reconstruction).

### Paired bank study

Does halving the radius still help when every optical component uses the
same pack? Does the crest carry texture beyond the bright points?
Rebuild from the renderer root. The analysis needs NumPy and Pillow.

```sh
cargo build --release -p snow-grains
for case in coarse fine wave drift shoulder variable; do
    SNOW_GRAINS_THREADS=10 sh lab/snow-grains/study.sh "$case"
    p=lab/out/powder-pairs/$case
    for cone in 1 2; do
        ../.venv/bin/python lab/snow-grains/reconstruct.py "$p/451" "$p/672" \
            "$p/disc" "$p/eye$cone" --cone "$cone" --eye-sky "$p/207" "$p/819"
    done
    ../.venv/bin/python lab/snow-grains/reconstruct.py "$p/451" "$p/672" \
        "$p/disc" "$p/c2" --cone 2
done
cargo test --release -p snow-grains
../.venv/bin/python lab/snow-grains/test_reconstruct.py
```

Each case has two independent forward traces, a conditioned finite-disc
trace and two uniform sky camera traces. `--camera-sky-spp` traces each
subpixel along the viewing direction. An escaping ray sees the uniform sky
in every direction. Save unfinished throughput separately. `--eye-sky`
substitutes both camera estimates for all forward sky terms. The `c2`
comparison retains the forward sky, including its angular projection error.
An auxiliary run can specify zero forward photons. The reconstruction checks
the two film seeds, path limits, camera, field size, light, pack, relief and
medium before reading radiance. Render all components from the same revision.

`coarse` and `fine` compare scaled packs with identical bank geometry and
physical depth to the continuum. `wave` and `drift` explore field size and
lighting. `shoulder` and `variable` isolate phase variation at fixed ripple
height and carrier frequency. `--phase-rms` controls a periodic displacement
of the phase using orthogonal modes. This tests a geometric hypothesis about
crest spacing. The pack has no wind history.

For each broad source, estimate power shared across two traces and noise
from their half-difference in a multiscale decomposition. Reject chance
agreement with a stationary white-noise approximation, then constrain the
result to a convex combination of low-pass estimates. This is a biased
display reconstruction. Inspect the raw samples and `report.json` before
interpreting a band. The exact-direction solar terms bypass this filter.
`sharp` combines them with the broad estimate, `preview` also applies a
0.63 px Gaussian lens. Both use the previous study's exposure 1.5 and
exponential display curve. Linear RGBA files precede display mapping.

The [paired results](../../docs/plans/snow-panorama.md#paired-grain-and-relief-study)
show denser transmission highlights and a sky-only bias in the forward
estimate. The broad component still lacks the fine detail seen in 09.

### Native solar film

Can the grain pack predict texture between highlights on a fresh solar
trace? Reuse the previous `variable` disc and sky films. Change only ripple
relief for the `soft` control. Run from the renderer root after the paired
study. The `plain` control removes all small ripples. The `mound` case
replaces the periodic ridge with a round bump and frames just its shoulder.
These runs require several minutes per bank on an M3 Max.

```sh
export SNOW_GRAINS_THREADS=10
for bank in variable soft plain mound deposited grazing; do
    if [ "$bank" != variable ]; then
        sh lab/snow-grains/study.sh "$bank" disc
        sh lab/snow-grains/study.sh "$bank" eye
    fi
    sh lab/snow-grains/study.sh "$bank" native
    sh lab/snow-grains/study.sh "$bank" repeat
    p=lab/out/powder-pairs/$bank
    for cone in 0 1 2; do
        for run in guided repeat; do
            seed=6412
            if [ "$run" = repeat ]; then seed=7329; fi
            ../.venv/bin/python -B lab/snow-grains/reconstruct.py "$p/1223" "$p/9887" \
                "$p/disc" "$p/$run$cone" --cone "$cone" --eye-sky "$p/207" "$p/819" \
                --guides "$p/guide" "$p/escape-$seed" --holdout "$p/29105"
        done
    done
done
../.venv/bin/python -B lab/snow-grains/compare.py
../.venv/bin/python -B lab/snow-grains/compare.py --layer
../.venv/bin/python -B lab/snow-grains/compare.py --grazing
```

The two 3.2M-photon films now measure the remaining solar paths at 504 × 336.
At each pixel, measure geometry with 32 camera samples and estimate escape
toward a 9° neighbourhood of the sun with 384 rays stopped after nine events.
Exclude the same two conditioned path classes from both the solar target and
the escape channels. Never use the truncated sky estimate as illumination.
The sky still uses the separate 1024-event camera pair at 168 × 112.

Use the multiscale estimate as a pilot. Fit a single log-linear gain across
the film by matching photon-weighted moments of local guide detail at two
scales. The Poisson objective approximates weighted photon arrivals. It
preserves positivity and renormalizes each channel to the raw pair total.
This remains a biased estimator. `broad-preview` omits both conditioned
terms under the same lens as `preview`. The validation film (2.4M launches)
never enters the fit. Compare all candidates against its 3° measurement
in linear luminance. Positive MSE gain in `native.json` means a reduction
relative to the unguided 3° pilot, in squared lab units. The two seeds
only reroll the short escape paths. Correlation measures their added detail
after subtracting the common pilot and a 6 px Gaussian mean.

The [results](../../docs/plans/snow-panorama.md#native-solar-film) separate
this transport check from display comparisons against 09. The photograph
is only input to `compare.py`. In each 504 × 336 shoulder view discard 24 px
at each edge. Divide inverse-sRGB luminance by its local 6 px Gaussian mean,
subtract one, measure the RMS and compute normalized autocovariance in
one-pixel annuli. This measures the width of fine bright groups without
assuming a preferred direction. The lens sweep uses three Gaussian widths
on exactly the same linear film. A photo can't fix the physical grain size
or lens response from these measurements alone.

`shoulder-7.png` shows the fixed-source comparison. `grain-7.png` uses
one estimated uniform sky RGB from a separate shadow region of 09. The
incident color is recovered by inverting the lab exposure curve and
dividing by mean camera sky throughput. Reuse that throughput for the
new source before adding sunlight. The measurement file records the
region and estimated source. No photographic pixel supplies grain texture.
The directional cases show why the earlier ripple interpretation fails
for 09. Use the single mound for follow-up cluster measurements.

### Accumulation and pixel footprint

Does admitting adjacent exposed grains together keep groups visible under
minification? Compare `mound` to `deposited`, then lower the camera from
20° to 14° in `grazing` without resampling the layer. Use the same 7° detector
setting chosen in the preceding study. Each run reuses the source RGB
estimated on the original mound. Physical scale, camera response and sun
direction are still estimates.

The layer consists of independent randomly placed circular deposits on the
periodic domain. A deposit of radius R and peak height H contributes
H(1 − r²/R²)² inside its footprint. The integral is πR²H/3. Truncate the
last load to preserve the requested volume before discretization. Bin
periodic images and query this envelope once per grain column. The occupancy
table feeds camera rays, sunlight, intersections inside ice and both exact
solar terms. No additional material response or image-space modulation.

The study adds 0.18 mm mean bulk depth with 0.13 mm peaks and uniformly
distributed radii of 0.36–1.08 mm. This is a spatial hypothesis about
accumulation. It retains the original packed grain positions and does not
solve impact, contact, compaction or subsequent bonding. Volume conservation
of the envelope does not imply exact conservation after including whole grains.

Inspect `guided1/scales.png`, `guided1/detail.png` and `scales.json` in
each bank directory. For 1, 2, 4 and 8 px footprints, average inverse-sRGB
luminance and its local 6 px Gaussian mean separately before division.
Keep the same cutoff in the native image. Centre statistics cover
[128,84,376,252), two pixels inside each side of the magnified crop so
all blocks are complete. These are display-size tests, not new physical
distances. The separate `narrow_gain_over_same_angle_pilot` measurement
averages linear solar radiance before computing squared error at each
footprint. Both repeats share the same geometry and forward photons.
See the [results and limitations](../../docs/plans/snow-panorama.md#accumulation-and-pixel-footprint).

### Connected highlights

Do individual highlights share an irregular region of moderately bright
pixels? Can changing grain geometry restore the missing regions? Run
the accumulation study first, including its 14° view. From the renderer root
run the following commands to add the faceted bank and the paired camera measurements.

```sh
cargo build --release -p snow-grains
sh lab/snow-grains/study.sh facets forward
sh lab/snow-grains/study.sh facets eye
for bank in deposited facets grazing; do
    sh lab/snow-grains/study.sh "$bank" short
    sh lab/snow-grains/study.sh "$bank" reciprocal
done
sh lab/snow-grains/study.sh deposited prefix
sh lab/snow-grains/study.sh deposited middle
../.venv/bin/python -B lab/snow-grains/test_reconstruct.py
../.venv/bin/python -B lab/snow-grains/paths.py
```

Replay each forward launch with the original seed and a stop at nine
explicit interface events. The walk checks the limit before testing for
escape. Exits with zero through eight events therefore belong to the prefix.
Tail visits can occur within this interval. The split measures event count,
which does not specify physical depth. Subtract the replay from the original
measurement before filtering the later exits. The first two conditioned
terms must cancel exactly. The two training films supply the late transport
at the 7° detector. Preserve their mean in each channel. The third film
is reserved for checking the predictions.

For early exits, both cameras measure **all** path classes including direct
reflections and refractions. Do not add the separate conditioned films.
Each of the two independent seeds traces 384 paths per pixel. The same paths
measure three source radii with constant angular integral. Only the early
paths see the enlarged source. This is an angular sensitivity test. A broad
source at the light and a broad detector at the eye do not have identical
responses. Keep the same complete 1024-event sky pair per bank, using the
illumination estimate saved in `deposited/scales.json`. Neither the photograph
nor the measurements of its highlights participate in transport.

The `paths-{3,7,9}.png` comparisons repeat the 20° round-grain test with
an additional camera interval. Two independent 160-sample films record
exits after 9 through 32 interface events. Subtract the forward prefix
ending before event 33 so the tail contains only exits at event 33 or later.
Apply the paired estimator independently to this middle interval and the
tail, preserving each measured mean. Compare the sum to the unsplit later
estimate on the held-out forward film for events 9 and above. Positive
`mse_gain_over_unsplit` indicates less squared error. Entries for each
footprint are in order of increasing detector radius (3°, 7°, 13°).

Compare `grains-{3,7,9}.png` and `angles-{3,7,9}.png` in
`lab/out/powder-pairs`. The paired difference in `paths.json` estimates
sampling noise in the mean early radiance after the lens and before display
encoding. It cannot detect angular bias or errors in the shared late estimate.
The connected-area test uses the central window defined above. Join pixels
at least 15% above the local mean in eight directions and keep a region
only if it contains a pixel at least 50% above the mean. Count each region
once regardless of peak count. Repeat at 10% and 20% support and with the
brightest 20% and 5% by rank. See the [findings](../../docs/plans/snow-panorama.md#connected-highlights).

## Limits and approximations

- **Optics.** Ray optics only. No diffraction (so extinction is the geometric 0.75 c/r and g is g_ray), no polarisation (unpolarised Fresnel), no dispersion, no thin-film or interference, no scattering inside ice, no impurities. The sun is a uniform disc.
- **Hybrid medium.** Beyond the explicit depth (12.8 mm by default) the medium is a continuum with the isolated-grain optics, and 10–60% of the energy goes through it (37% for spheres at cos 1; 60% for φ = 0.17). r50 and total albedo are insensitive to it (tables above); r90 and r99 are not (30% between tails at 12.8 mm depth).
- **Continuum comparators** have no air–snow interface. The Q4 and Q1 differences contain the interface and the packing together, and the comparison with the production shader would also need the GGX interface term.
- **Packing.** Monte Carlo compression, not a physical deposition. φ = 0.35 is point-sampled at 0.344 for spheres and 0.345 for prisms and plates (the top r of the cell is depleted because grains with centres above z = 0 are removed, so the near-surface layer is looser than the bulk). Plates are not rotated during packing (their orientation is fixed by the tilt distribution). Contacts are not sintered except inside a cluster; grains have a 0.1% gap. The initial layout is isotropic and has no deposition layering. Periodic cell: a long path revisits the same tile, and 12.8 mm is 64 grain radii, the periodic artefact is not visible in the cell-size test above.
- **Camera paths** (Q2, Q3, macro): paths are cut after 16 events, and exact sun is evaluated only up to 1 (variance) or 3 (glints, macro) events. Deeper exits use a smoothed (10°) sun and the closure assumes the exit direction of a deep path is independent of its start position. For faceted grains this omits part of the variance (prism CV rises up to 40% at 60° view when 4 events are used).
- **CV method.** Sampler variance is subtracted, so a CV with a noise share over 0.5 is not used in fits. CV beyond the largest block count (footprint above the cell side divided by 5) is not measured. 1/√N fits use N ≥ 4. Footprints above 5 mm were measured only with the 51.2 mm cell and spheres. Green channel only.
- **Glint probe** ignores neighbours, so it overestimates the share of glinting grains in a packed surface. Exact glints at the real sun size are rare events (0–99 hits per run) and exceedance fractions at those sizes are noisy.
- **Statistics.** Forward-photon RF has a standard error of 0.02 to 0.06; differences below that are not results.
- **Not measured**: depth-dependent profiles of the surface layer thickness, wet snow, non-ice media, glint statistics of rough (non-planar) facets, any comparison with real measurements beyond the single photograph, and anything about the production shader's GGX interface.

Run times (M3 Max, 14 threads, release): albedo 57–88 s per shape; transport 25–50 s; variance 66–628 s; glints 74–1905 s; macro 26–674 s (packing 21 mm cells is serial and is 4–6 minutes for clusters). A rerun of every subcommand at a 6.4 mm cell takes under a minute each.
