# g4 final report — water / fog / foam group

Agent g4. Images: `dynamic-fog-rising-over-rocky-water` (1200x800, sRGB),
`alpine-waterfall-and-wildflower-stream` (2121x1414, sRGB),
`forested-coastal-cliffs-and-village` (4032x3024, ICC-tagged Display P3 — see caveats).

Final pipeline state: `run.py --group g4` → **3 image(s) processed, 0 problem(s)**.
All overlays visually verified against the images; two polygons (coastal wake strips)
were reshaped after verification and the run repeated clean.

Totals: 23 ok + 2 unavailable (fog), 22 ok + 1 unavailable (waterfall), 15 ok + 1
unavailable (coastal). 7 realness elements per image.

All luminance values are relative display luminance (1.0 = encoded white),
linear-light, 0.2126R+0.7152G+0.0722B. Nothing below is a physical unit.

---

## 1. dynamic-fog-rising-over-rocky-water

**Occlusion contrast (the deep-blacks finding).** Shadowed rock against bright
water/mist is extreme, and the median ratio is far above the mean ratio because the
rock masses carry large areas of near-black:
- left silhouette rocks vs sunlit water: ratio of means 18.2, ratio of medians 107.7
  (rock median 0.006, n=66890, conf 0.6)
- foreground rock vs calm mirror water: means 4.2, medians 45.2 (n=30492, conf 0.72)
- mist-veiled rock vs silhouette rock: means 4.2, medians 27.7 (n=40849)
- rim-lit boulder vs silhouette rock: means 2.7, medians 22.3 (n=25229)
Renderer consequence: fog-scene occlusion needs per-pixel blacks near zero, not a
uniform darkening; mean-based tuning undershoots the typical contrast by ~10-25x.

**Mist luminance and edge structure.**
- mist core mean 0.251, median 0.229 (n=18080, conf 0.7)
- dense plume band vs shadowed bank behind it: means 2.0, medians 3.6 (n=46628)
- mist glow vs shadow rock: means 2.2, medians 19.4 (n=32160)
- mist edge vertical softness: 10-90% transition over 55px within a 76px profile,
  endpoint ratio 2.86, monotonicity 0.87 (conf 0.6) — a genuinely soft wide ramp
- rock-veil edge (crossing into black silhouette rock): transition 105px over a
  134px profile, endpoint ratio 11.7, monotonicity 0.63 — very soft but noisy;
  mixes mist veiling with the rock's diagonal curved flank (documented limitation)

**The inverted-wisp finding (question reframed honestly).** Thin foreground wisps
are NOT brighter than the open calm water: ratio of means 0.22 (wisp surface mean
0.109 vs open calm water mean 0.49). The wisps drift in the shadowed corridor
between the foreground rocks while the open calm water is a bright mirror of the
backlit fog bank. In fog, calm open water is a bright reference, not a dark one.
The local brightening the wisps do contribute is captured within-region:
wisp_local_contrast p95/p25 = 27.9 (wisp streaks vs dark water showing through,
n=12197, conf 0.5).

**Detail spectra (rms/mean by scale).** Mist core structure peaks at 16px
(0.039→0.168 rising). Sparkle water peaks at 16px (up to 0.29). Calm water peaks
at 8px, low overall (0.047 max) — smooth mirror. Wet rock rivulets rise monotonically
to 32px (0.62) — the coarsest structure of any measured water-adjacent surface.
Glitter spikiness p95/median 1.42 with max 0.80 — the sun glitter is spiky but
nothing clips near 1.0.

**Chromatic direction.** Mist essentially neutral (B/R 0.98, G/R 1.04); shadow rock
slightly warm (B/R 0.85); calm mirror water warm-ish (B/R 0.89) — the water inherits
the warm backlit fog, not a blue sky.

**Far bank.** Sun-vs-shade ratio of means only 1.28 because the bank is heavily
dappled; reported honestly as dapple spread p95/p25 = 4.73, std/mean 0.69 (conf 0.6).

**Unavailable, with reasons:**
- `mist_density_physical` — no calibrated extinction/droplet density inferable from a
  display-referred photograph.
- `foam_coverage_fog` — no resolvable aerated foam in this scene; the bright water is
  specular/mirror reflection, so a coverage fraction would be a label error.

## 2. alpine-waterfall-and-wildflower-stream

**Foam coverage — the two estimators disagree by ~6x, and that gap is the finding.**
Polygon-traced foam coverage of the rapids water body: 6.4%; luminance-classified
coverage at the foam-reference-derived threshold: 36.5% (n=69826, conf 0.5). Thin
diluted foam streaks brighten far more area than they densely cover. Both numbers
reported; do not collapse them into one.

**Foam luminance.** Foam vs pool ratio of means 2.89, medians 2.30 (n=46465);
foam vs glassy inflow means 2.98, medians 4.77. Foam is blue-shifted relative to the
pool (foam B/R 1.47 vs pool B/R 1.32) — sky reflection dominates aerated water.

**Flow direction measured, not guessed.** 18-angle along/across scan:
rapids anisotropy strength 2.58 with streak axis at 0° (horizontal in image);
glassy pool streaks strength 3.51, axis at 10°. The long-exposure streaks run
near-horizontal in both, stronger in the pool. Cross-check at a fixed 20° axis
gives along/across 0.69 at 4px offset — consistent.

**Waterfall column is non-uniform.** Band means top→bottom 0.165, 0.147, 0.108,
0.136, 0.244 — dips mid-fall, brightest at the bottom. Linear gradient slope
1.36 per image height is a poor model for it (slightly negative intercept);
the banded profile is the usable output. Lower cascade is darker than the column
(ratio of means 0.64). Cascade head mean 0.22 with wide spread (std 0.19) —
mixed white water and shadowed rock, documented.

**Spray.** Impact spray vs cliff behind it: ratio of means 1.95 but medians only
1.04 — the spray is thin and mean-driven; median rock barely differs.
`airborne_spray_separation` unavailable: spray, fall column and wet rock are not
spatially separable in the impact zone at this resolution.

**Detail spectra.** Foam impact structure peaks at 16px (rms/mean up to 0.53);
rapids foam and streaks flat-ish peaking 8-16px (~0.18-0.27); the glassy pool rises
monotonically to 32px (0.19) — streaky, not fine-grained; wet boulders peak at 8px
(0.39); stream tail very smooth overall.

**Flowers vs grass (meadow separation reference).** Flowers mean luminance 0.55x the
grass; flowers B/R 0.15 vs grass 0.92 — yellow flowers are massively red-dominant.

## 3. forested-coastal-cliffs-and-village

ICC profile is Display P3 (annotated `png_tag: "icc"`); the pipeline treats it as
sRGB display-referred regardless. P3-in-sRGB misreading mostly compresses saturation;
luminance ratios within the image are only weakly affected, but chroma ratios
(B/R etc.) carry this caveat.

**Wake foam (polygons re-traced by row-luminance probing in final iteration).**
The wake is a thin diagonal streak descending ~5px over its length; original
horizontal strips missed the descent. Final: wake p95/sea mean 1.81, wake core
mean/sea mean 1.33, wake p90 0.71 over sea mean 0.45 (n=28493, conf 0.6). Thin
wake foam is diluted: even the core rows are far below white.

**Sea foam coverage.** Polygon coverage 2.9% vs luminance-classified 0.44% in tail
mode — the inverse ordering of the waterfall case, because the tail-mode threshold
(0.578) only passes the densest cores. Truth lies between; both reported (conf 0.5).

**Wake chroma.** Wake B/R 1.38 vs open sea B/R 1.54 — foam is warmer/less blue than
the sea it floats on (sky-reflection dominated sea).

**Detail spectra.** Open sea very smooth, peaks at 2px with low amplitude (0.019).
Wake foam peaks at 2px with rms/mean 0.18 — fine-scale streaks (scales 4/8 dropped,
no support in a 5-6px strip — reported honestly). Cliffs: bedded cliff peaks 8px
(0.24), bare cliff rises to 32px (0.29). Forest mid peaks 4px (0.33) — the finest
dominant texture of all measured surfaces. Sky cirrus rises to 32px (0.031) — smooth.

**Occlusion/landcover.** Cliff vs forest ratio of means 1.79. White villa mean 0.51
(p75 0.93 — near-white walls) vs village-left 0.28 vs forest 0.17 — clean landcover
separation for renderer reference.

**Aerial perspective.** Blue/red ratio near 1.47 → mid 1.79 → far 1.79 — strong chroma
progression. Luminance does NOT progress monotonically (0.43 → 0.30 → 0.43): the mid
headland is dark forested cover. Aerial perspective here is a chroma phenomenon, not
a luminance one — the honest headline.

**Foreground motion blur.** Anisotropy strength 1.45, min ratio at 170° — blur
streaks near-horizontal (verified visually), correcting an initial 35° guess.

**Sky.** Vertical gradient slope 0.65 per image height — brightens toward horizon.

**Unavailable:** `sea_spray_at_cliff_base` — no resolvable spray at the cliff base at
this distance/resolution; the waterline is a thin line with no separable spray region.

---

## Verification record

- Waterfall overlay: rapids/foam/falls regions visually verified in overlay crops;
  `foam_cascade_impact` re-tightened twice after contamination was caught by an
  inverted mean/median red flag; final placement confirmed on the white fan.
- Fog overlay: rock/calm-water regions verified; stone exclusions confirmed covering
  the stones; `foreground_calm_water` exclusions redrawn.
- Coastal overlay: sea/wake regions re-traced to the exact coastline; wake strips
  verified by rasterizing the actual masks onto the raw image (overlay labels
  obscure regions this small) — final strips follow the measured wake descent.

## Shared-infra bugs found

None. validate.py, api.py, stats.py, regions.py all behaved as documented. One
usability note for the lead: overlay labels completely cover very small regions
(the coastal wake strips are 3-6px tall), so small-region verification requires
rasterizing masks manually — a future infra improvement, not a bug.

## Honest limitations (all also in the measurement records)

- The waterfall and rapids are long-exposure integrated: luminance streaks encode
  time-averaged flow, not instantaneous water state. Directionality and coverage
  numbers inherit this.
- Thin-feature measurements (wake, wisps, spray) are dilution-dominated: the measured
  luminance of a 2-4px streak over dark water is a mixture, never pure foam/mist.
  All such measurements carry conf ≤ 0.6 and say so.
- The fog foreground wisp inversion means the naive "wisps brighten water" model is
  wrong for shadowed corridors; renderer should decide per-pixel whether water is
  mirror-bright (open fog reflection) or dark (shadowed corridor) before adding wisps.
- Display P3 treated as sRGB in the coastal image: chroma ratios carry a small
  systematic error; luminance ratios are robust.
- All numbers are display-referred and ordinal. No physical units anywhere, by design.
