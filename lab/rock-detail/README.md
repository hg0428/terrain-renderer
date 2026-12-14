# `rock-detail`: mid/far rock relief and directional micro-shadowing

Phase 4.1 of `docs/plans/rock-realism.md` needed two decisions measured on the M3 Max GPU
before committing the renderer to either path:

1. **Mid/far detail representation.** Should rock detail at 0.3–12 m pixel footprints stay a
   pure scale-continuous 3D procedural evaluation (option A), or move to 3D macro/meso
   structure plus Mikkelsen-style hex-tiled stochastic micro-detail textures (options B1/B2)?
   The criteria are full-screen GPU cost at 1920×1080, zoom-sweep mean-albedo/luminance
   stability, and retained contrast at large footprints.
2. **Directional micro-shadowing.** The shipped isotropic `rock_micro_vis` cavity heuristic
   darkens seams symmetrically; physically, bedding ledges and joint crevices cast
   sun-direction-dependent micro-shadows. How much accuracy does a cheap 2/3/4-tap
   heightfield horizon approximation recover against a 64-step dense heightfield march, what
   does it cost, and which tap layout is best?

It is a lab experiment, not part of the renderer. Nothing in `apps/explorer` uses it.
Every number below was measured on one machine (Apple M3 Max, Metal, release build), run
2026-12-13, 25 interleaved runs per cell. Diagnostic images are in `target/rock-detail/`
(git-ignored). GPU validation reported zero errors for both WESL modules.

## Method notes and caveats

- The benchmark material is a stand-in for the rock detail problem (fbm/worley/voronoi-style
  octaves in `bench.wesl`), not the full production `evaluate_rock_surface`. Numbers are
  comparative between the candidates, not absolute production costs.
- The hex path synthesizes one seamless 512×512 RGBA8 archetype (1.33 MiB with a full mip
  chain; production would need several, ~6.7 MiB for five) and samples it per Mikkelsen JCGT
  2022 (3 taps) or triplanar hex (heavier).
- Question 2's candidates sample noise-generated heightfield taps; the production
  implementation in `crates/material/src/rock.wesl` evaluates the *analytic* bed-protrusion
  and joint-crevice profile directly, so its marginal cost is below the noise-tap cost
  measured here — the accuracy transfer is the part that carries over.
- `LipFD` is *false darkening* of lips the dense march calls fully lit (lower is better).
  `UC_Rec%` is recall of true undercut shadow (higher is better).

## Question 1A: GPU pass time at 1920×1080 (median ms)

| Mode | fp 0.02 m | fp 0.15 m | fp 1.2 m | fp 8 m |
|---|---|---|---|---|
| Baseline (detail cut off < 0.2 m) | 1.666 | 2.156 | 2.177 | 0.548 |
| (A) Pure 3D procedural | 1.713 | 2.194 | 2.236 | 0.614 |
| (B1) 3D + hex 3-tap | 1.482 | 2.103 | 2.366 | 0.734 |
| (B2) 3D + triplanar hex | 1.637 | 2.349 | 2.573 | 0.919 |

Hex tiling is **not** cheaper. At the mid footprints that dominate real frames (0.15–1.2 m)
all options sit within ±0.2 ms of each other; at far footprints the texture paths are *more*
expensive (0.73/0.92 ms vs 0.61 ms) because hex sampling runs three filtered fetches where
the procedural path has already filtered most octaves away.

## Question 1B: zoom-sweep stability (40 m × 40 m patch)

| Mode | fp | albedo drift | luminance drift | global RMS | local 5×5 RMS |
|---|---|---|---|---|---|
| Baseline | 8 m | +14.45% | +20.60% | 0.048 | 0.002 |
| (A) procedural | 8 m | +8.18% | +12.89% | 0.085 | 0.016 |
| (B1) hex 3-tap | 8 m | +3.55% | +6.95% | 0.086 | 0.017 |

The hex path's mip chain preserves mean cavity/albedo energy, so it drifts least — but note
(A) and (B1) retain essentially the *same* contrast at 8 m (RMS 0.085/0.016 vs 0.086/0.017):
the hex advantage is mean-energy preservation, not sharpness. The baseline hard cutoff both
drifts worst and destroys all contrast (RMS 0.002 — the airbrushed-peak tell).

The procedural path's drift is not intrinsic: it comes from filtering detail away *without
folding the lost cavity/occlusion energy into the aggregate moments*. A correct
minification of the procedural model transfers unresolved cavity depth into a mean cavity
term and unresolved slope into roughness variance — the same mechanism the hex mips bake in
for free, but analytic. Shimmer at extreme close-up (fp 0.02 m) is 17–19% for **all**
candidates including baseline — a shared noise-sampling property, not a differentiator.

## Question 1 answer

**Stay with pure scale-continuous 3D procedural detail, and add energy-conserving
minification.** Hex tiling costs the same or more GPU, adds texture memory and synthesis/
pipeline complexity, breaks the CPU/WGSL mirror property the trace crate depends on, and
buys only mean-energy stability that the procedural path can recover analytically. The
baseline hard cutoff below 0.2 m footprints is conclusively wrong on every axis and is
already removed.

## Question 2A: directional micro-shadowing vs 64-step ground truth (mean over 9 sun angles)

| Candidate | RMSE | undercut RMSE | undercut recall | lip false-dark |
|---|---|---|---|---|
| Isotropic `rock_micro_vis` (shipped heuristic) | 0.427 | 0.746 | 43.6% | 0.027 |
| 3-tap [0.12, 0.42, 1.15] × feature-scale, k = 8 | **0.352** | **0.661** | **53.5%** | 0.000 |
| 4-tap [0.12, 0.35, 0.85, 1.85], k = 8.5 | 0.342 | 0.645 | 55.7% | 0.000 |
| 3-tap + crack-floor clamp | 0.369 | 0.693 | 45.6% | 0.004 |

Directional asymmetry at 22° sun (mean |up-dip − down-dip| visibility): ground truth 0.287,
isotropic **0.000** (it cannot represent direction at all), 3-tap 0.132 — about half the
true asymmetry recovered by three taps. A fourth tap buys 0.01 RMSE.

Standalone full-screen cost of the noise-tap implementations at 1920×1080: 2-tap 0.389 ms,
3-tap 0.481 ms, 4-tap 0.619 ms — before production's analytic-profile discount.

## Question 2 answer

**Directional micro-shadowing is justified and the isotropic heuristic is measurably wrong**:
it has zero directional asymmetry where the truth has 0.29, and it false-darkens lit lips.
The best cheap scheme is 3 taps at [0.12, 0.42, 1.15] × feature scale with slope-scaled
penumbra k ≈ 8, but even it carries RMSE ≈ 0.35 against the dense march — micro-shadowing is
inherently approximate, so it should modulate direct light gently rather than gate it, and
the crack-floor clamp is not worth its cost. The production implementation evaluates the
same stepped-slab protrusion profile analytically (shared between the shading gradient and
`rock_directional_micro_visibility` in `crates/material/src/rock.wesl`), which is both
cheaper than noise taps and exact by construction within the bed model; this lab validates
the sampling geometry that profile implements.
