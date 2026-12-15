# Plan: General Rock, Terrain & Lighting Realism (v2 — Foolproof Visual-Gated Execution)

Status: **active plan, reset & hardened 2026-12-14.** Derived from the visual diagnosis in [sedimentary-rock-critique.md](../design/sedimentary-rock-critique.md) and aligned with [AGENTS.md](../../AGENTS.md), [CLAUDE.md](../../CLAUDE.md), [philosophy.md](../philosophy.md), [foundations.md](../foundations.md), [plan.md](../plan.md) §4, and [rock-across-scales.md](../design/rock-across-scales.md).

---

## 0. Post-Mortem of the v1→v20 Regression & Preserved Inventory

Before changing a single line of code, every agent executing this plan must understand **why the first execution regressed visually in every dimension** so it can never be repeated:

### What broke in v1→v20 (the 5 root causes)
1. **Stripped surface relief before its replacement beat baseline:** Replacing `rock_ridged_octave` with plain noise and multiplying macro/meso amplitudes down by 78–88% (`worm0_scale`, `worm1_scale`) while making systematic joint sets sparse/weak turned crunchy fractured sandstone into smooth clay.
2. **Bulk-dyed base rock colour instead of widening inter-bed contrast:** Multiplying the entire bulk sandstone `base_color` by an aggressive exponential hematite stain (`G *= 0.45^1.25`, `B *= 0.25^1.25`) turned natural warm buff sandstone into flat neon orange instead of creating contrast between pale chalk/ivory beds, buff beds, rust marker beds, and dark shale seams.
3. **Shipped broken refiner geometry behind passing proxy metrics:** `refine_strata` v6/v7 carved sub-3 m bedding onto a ~1.5 m DEM grid (creating diagonal washboard corrugation across planar slopes) and suffered single-cell steep-slope erosion instability (vertical cliff spikes up to −142 m). Because slope histograms and tile-edge checks passed, the broken asset was wired into scenes anyway.
4. **Self-inflicted whorls:** High-frequency lateral bedding warp combined with thresholded `smoothstep` iron staining created concentric fingerprint/woodgrain rings absent from the baseline.
5. **Process failure ("boiling the frog"):** Each iteration was compared only against the previous iteration (`v14 → v15 → v20`) instead of directly against **Golden Baseline (Image 1)**, and visual defects were rationalized as "documented remaining problems" rather than immediately reverted.

### Honest Inventory: Preserved Infrastructure vs. Reset Surface
Nothing genuinely validated is thrown away:

- **Preserved (verified clean, stays in tree):**
  1. `L3` indirect-only GTAO (`crates/post/src/ssao.*`, `crates/lighting/src/lights.wesl`, `crates/terrain/src/terrain.wesl`) — verified 0.0% direct-light darkening on terrain.
  2. DEM-derived canyon-scale sky occlusion bake (`crates/terrain/src/sky_occlusion.rs`, `SKYOCC03`) — verified 4.4× → 1.5× enclosed-gully over-lighting fix vs. converged path tracer (must bake from clean DEMs only, never broken v7).
  3. Perlin gradient noise with exact analytic derivatives (`material_gradient_noise3` in `crates/material/src/noise.wesl` & `noise.rs`, finite-difference + isotropy + GPU/CPU mirror conformance verified).
  4. Shared `RockEval` / `RockMicroRelief` / `rock_directional_micro_visibility` ABI (`crates/material/src/rock.wesl`, `crates/terrain/src/terrain.wesl`, `crates/terrain/src/trace_hit.wesl`) — wired to both raster and `crates/trace`.
  5. `lab/rock-detail` benchmark & written decision — pure scale-continuous 3D beats hex-tiled micro-textures on cost/complexity; 3-tap analytic directional micro-shadowing cuts RMSE 0.427 → 0.352 vs. 64-step reference.
  6. Shared `CloudLayer` medium (`crates/lighting/src/atmosphere.*`, `crates/sky/src/sky*.wesl`, `crates/trace/src/path.wesl`) — optional per-scene (`optical_depth == 0` is an exact no-op).
  7. 208-byte 16-byte-aligned `RockDescriptorGpu` ABI (`light_color`, `debris_color`, `formation_scale_m`, `repose_cos`).
  8. Exact-match path-tracer validation workflow (`--path-match`, exact camera-cut pixel coverage).

- **Reset to verified Golden Baseline (Image 1) on 2026-12-14:**
  - `crates/material/src/rock.wesl`: restored 4-octave anisotropic ridged-multifractal relief, clean strata/colour/cavity baseline (keeping `RockEval`/`RockMicroRelief` ABI).
  - `crates/material/src/rock_model.rs`: removed bulk orange hematite stain; restored clean mineral-compiled reflectance and baseline sedimentary parameters.
  - `apps/explorer/scenes/rock-sunset-*.json`: detached from broken `rock-strata-v7.f32`; captures run on clean `target/relief/grid8-asset`.
  - Verified reproduction in `/tmp/restored-baseline.png` side-by-side against `target/rock-realism-baseline/primary-rt.png`.

---

## 1. Guiding Rules (from `AGENTS.md` and `CLAUDE.md`)

Every phase and every subagent in this plan is governed by non-negotiable engineering rules:

1. **The picture in `apps/explorer` is the only thing that counts as status.** Frame time, reference comparison, and side-by-side visual inspection beat every proxy metric.
2. **General engine capabilities only.** Every mechanism works across arbitrary planets, rock classes (`sedimentary`, `igneous_plutonic`, `igneous_volcanic`, `metamorphic`, `unconsolidated`, `ice`), climates, biomes, camera scales, and lighting. Zero scene-keyed shader branches, hardcoded elevation bands, hardcoded biome colours, or prevailing-wind constants in engine crates or shaders.
3. **Fix root causes in core architecture (`docs/plan.md` §4), never corrective layers.** Never mask material or lighting errors with display contrast/saturation/sharpen boosts, arbitrary radiance multipliers, or post-pass darkening over direct sunlight.
4. **Clean core crate boundaries.** Never leak terrain-, rock-, snow-, or scene-specific structs or bindings into `lighting`, `sky`, `post`, `render-core`, or `gpu`.
5. **Replace, do not accumulate.** Every phase names the workaround or duplicate path it removes in the same change. Zero dead code left behind.
6. **Shared transport with `crates/trace`.** Every material, micro-occlusion, indirect-lighting, geometry, and cloud-shell mechanism runs through shared WESL evaluated by both raster and `crates/trace` (`--path-match` / `--path-trace`).
7. **No test-only Rust shader twins.** Shader maths lives once in WESL. CPU Rust mirrors are permitted strictly where CPU cook/runtime genuinely needs them (e.g. macro formation resistance during terrain refinement) and must be minimal and justified.
8. **Shared-checkout safety (`CLAUDE.md`).** Other sessions edit this tree concurrently. Never run `git stash`, `git checkout -- <path>`, `git reset`, or `git restore`. Make small exact edits only in files owned by this slice. Name concurrent-session failures plainly; never hide or work around them.
9. **Fixed document set (`CLAUDE.md`).** Do not create extra markdown documents; all plan updates and capture logs live in this file (`docs/plans/rock-realism.md`) and `docs/plan.md` §7.

---

## 2. Hard Anti-Regression & Anti-Speedrun Laws (Zero Exceptions)

These rules exist specifically so **no agent or subagent can speed-run, cut corners, or silently degrade the image**:

### Law 1 — Immutable Golden Baseline Lock
`target/rock-realism-baseline/` (`primary-rt.png`, `holdout-rt.png`, `zoom-near.png`, `zoom-far.png`, `primary-matte.png`, `primary-pt.png`) and its verified restoration `/tmp/restored-baseline.png` are the permanent visual floor. **Every sub-step** is compared side-by-side against **BOTH**:
- **(a) Golden Baseline (Image 1)** — forbids cumulative drift ("boiling the frog"), AND
- **(b) The immediately preceding accepted checkpoint** — proves this specific sub-step moved the image forward.

### Law 2 — Single-Variable Reversible Sub-Steps
Each sub-step (`1A`, `1B`, `2A`, `2B`, …) implements **one isolated visual mechanism** and runs its own capture gate before the next sub-step begins. Bundling multiple unverified material, geometry, and lighting rewrites into one capture is forbidden.

### Law 3 — Mandatory 6-View + 4-Crop Inspection Protocol
No sub-step may be declared accepted until the agent visually inspects ALL of the following at 1920×1080:
1. **Primary view** (`apps/explorer/scenes/rock-sunset-cliff.json`)
2. **4 fixed 2× 1:1 pixel crops** of the Primary view:
   - **Crop A (Lower-left sunlit wall):** checks for worms, rectangular lattice quilt, whorls, mudcrack polygons.
   - **Crop B (Central sunlit fractured rib):** checks for crisp fracture relief, chipped shadows, granular grit.
   - **Crop C (Central shadowed gully & terminator):** checks for canyon enclosure darkness, warm indirect bounce, crevice separation, shadow edge quality.
   - **Crop D (Distant right peak):** checks for mid/far relief preservation, stepped silhouette vs. smooth dome, washboard aliasing.
3. **Untuned Holdout view** (`apps/explorer/scenes/rock-sunset-holdout.json` — different heading & 22° sun; never tune parameters against it).
4. **Close & Far Zoom views** (`rock-sunset-zoom-near.json`, `rock-sunset-zoom-far.json`).

### Law 4 — Immediate Revert Rule (No "Documented Regressions")
If a sub-step causes ANY of the following in ANY view or crop:
- Loss of stone crispness or granular grit (reads smoother/clay-like than Image 1),
- Unnatural bulk colour cast (e.g. monotone neon orange or washed-out plaster),
- ANY new visual artifact (diagonal washboard terracing, vertical cliff spikes, concentric whorls, rectangular patch quilt, mudcrack polygons, LOD shimmer/popping),

then that sub-step **FAILS and MUST BE REVERTED OR FIXED IMMEDIATELY before proceeding**. Rationalizing a visible regression as a "remaining problem" and continuing to the next step is strictly forbidden.

### Law 5 — Objective Non-Proxy Guardrails
Every sub-step must also satisfy hard numerical guardrails directly tied to the visual defects:
1. **Crispness Floor:** Luminance Laplacian RMS on Crop B (sunlit rib) and Crop D (distant peak) must remain **≥ 0.95× Golden Baseline** (mechanically prevents stripping relief into clay).
2. **Colour Range & Hue Guardrail:** After Stage 2B, sunlit rock reflectance `p90 / p10` must widen strictly above Golden Baseline while keeping median R/B chroma ratio within natural mineral bounds (mechanically prevents both monochrome tan AND bulk neon-orange dye).
3. **Zoom-Drift Cap:** After Stage 4A, `zoom-near → zoom-far` mean albedo & shaded luminance drift must be **≤ 3%** (down from measured +8.2% / +12.9%).
4. **Geometry Artifact Zero-Tolerance Gate** (mandatory BEFORE any refined terrain asset may be referenced by any scene JSON):
   - **Spike gate:** Zero single-cell elevation spikes (`max(|z − median_3x3(z)|) ≤ 8.0 m` above raw DEM difference on slopes > 35°; zero −100 m needle tears).
   - **Washboard gate:** Directional spatial-frequency check on 20–45° planar slopes shows zero periodic grid-aligned terracing spike above background terrain spectrum.
   - **Convergence gate:** Angle-of-repose talus relaxation reaches physical convergence (`final_max_cell_motion < 0.05 m`, not an unconverged mid-flight time slice).
   - **Matte-Grey Silhouette Pass:** In `--matte-rock`, both Primary and Holdout views visibly improve stepped cliff-and-bench topography over `grid8-asset` with zero spikes, zero washboard striping, and zero tile-edge cracks.
5. **Path-Tracer Parity Gate:** Every lighting, occlusion, micro-shadowing, and cloud step is verified with `--path-match` (≥ 128 spp, pixel coverage agreement ≥ 99.9%) logging sunlit and shaded luminance + chroma ratios.
6. **Clean Idle-Machine Performance Gate:** Every stage records absolute M3 Max 1920×1080 settled-frame p50 / p99 / worst GPU ms, per-pass times, quiet-frame heap allocations, draw calls, and VRAM on an idle machine (never citing contended runs or startup-contaminated single-sample diagnostic rows as budget evidence). Final settled budget: **≤ 25 ms p50/p99**, zero mid-play pipeline compiles, `./check.sh` green.

---

## 3. Complete Issue-to-Stage Traceability (All 15 Original Critique Defects)

| Critique defect (`sedimentary-rock-critique.md`) | General engine fix | Stage |
|---|---|---|
| Cool/muddy shadows & over-lit enclosed gullies (P1 #4) | DEM-derived canyon sky occlusion (`SKYOCC03`) on clean DEM + complete `L3` indirect-only GTAO + generalized `EnclosureFill` / micro-cavity split | **Stage 1** |
| Rectangular lattice quilt on value-noise relief | Amplitude-matched swap to `material_gradient_noise3` (zero amplitude suppression) | **Stage 1** |
| Monotonous wallpaper strata / no macro formations (P2 #1) | Two-tier non-stationary formation column (massive quiet slabs / blocky benches / thin laminated units — all 3 tiers verified reachable) | **Stage 2A** |
| Perlin-wobble beds (P2 #3) | Planar tectonic dip + long-wavelength coherent folding (> 150 m) + discrete fault offsets (zero meso Perlin wiggle, zero whorl-inducing tight lateral warp) | **Stage 2A** |
| Narrow monochromatic tan albedo/hue range (P1 #1) | Multi-phase inter-bed mineral palette (pale chalk/ivory, buff, warm terracotta marker beds, dark charcoal seams) with **natural un-dyed `base_color`** | **Stage 2B** |
| Blobby/wormy isotropic noise on lower-left wall (P2 #5) | Anisotropic cleaved fracture field + bed-bounded systematic planar joints + sparse master chimneys **preserving full fine grit (`oct2`/`oct3`) & Crispness Floor ≥ 0.95× baseline** | **Stage 3A** |
| Missing vertical desert varnish / runoff / rockfall scars (P2 #6) | Gravity-vertical two-scale varnish curtains (10–30 m macro + 0.5–2 m drip lines) + sparse fresh angular spall scars (zero closed contours/whorls) | **Stage 3B** |
| Uniform spatial busyness / stationarity (P2 #7) | Formation contrast + tectonic damage-belt spacing modulation + talus burial | **Stages 2–3, 5** |
| Airbrushed/clay distant peaks & +8–13% zoom brightening (P1 #2) | Remove hard `footprint < 0.20` cliff & coarse `grain_octaves` clamp + energy-conserving minification (aggregate cavity + directional slope-variance folding) | **Stage 4A** |
| Flat painted seams lacking undercut micro-shadows (P1 #3) | Feed stepped-bed protrusion + joint crevices into shared `rock_directional_micro_visibility` (raster + `crates/trace`) | **Stage 4B** |
| Compressed midtones / weak local micro-contrast (P1 #6) | Physical inter-bed albedo range + directional micro-shadowing + `L3` indirect-only GTAO (zero display hacks) | **Stages 1, 2B, 4B** |
| Smooth dome silhouette decoupled from strata (P2 #2) | **Band-limited macro-formation-only** structural refiner (≥ 15 m features only — Nyquist-safe, zero washboard) + CFL-stabilized spike-free erosion | **Stage 5A** |
| Vacuumed gullies / zero talus, scree, or dust burial (P2 #4) | Converged angle-of-repose talus relaxation + terrain debris-thickness page + clastic regolith/scree burial erasing bedrock stripes in gullies/saddles/benches | **Stage 5A–5B** |
| Pure heightfield slope tell / zero true verticals or overhangs (P2 #8) | Volumetric-shaded non-heightfield cliff-skin / overhang cluster meshes (`crates/cull` + `crates/mesh` + `crates/trace` TLAS) | **Stage 6A** |
| Sterile bare rock / missing scale anchors (P1 #5) | General GPU-culled instanced scatter (`ScatterRule`): clastic boulders/talus blocks + host-supplied arid ledge scrub rules (zero engine biome hardcoding) | **Stage 6B** |
| Featureless empty sky (P1 #7) | Shared parameterized `CloudLayer` medium shell (`crates/sky` + `crates/trace`) | **Stage 7A** |
| Frame time over 25 ms budget (~36 ms settled) | Non-startup-contaminated settled-frame pass profiler + targeted bottleneck optimization to ≤ 25 ms p50/p99 | **Stage 7B** |

---

## 4. Pass / Shader Gate Audit (`AGENTS.md` 3-Question Check)

| Planned addition | (1) General capability across arbitrary worlds | (2) Why it belongs here vs. existing foundation | (3) How `crates/trace` shares or validates it |
|---|---|---|---|
| **Extended `RockDescriptor` + formation/fracture/patina/energy-conserving minification** (`crates/material`) | Represents arbitrary stratified, plutonic, volcanic, metamorphic, unconsolidated, and ice lithologies from `planet-core`. | Extends existing `RockDescriptorGpu` & `evaluate_rock_surface` (zero new passes). | `trace_hit.wesl` unpacks the exact same descriptor and evaluates `evaluate_rock_surface` + `rock_directional_micro_visibility`. |
| **Band-limited structural terrain refiner + debris thickness channel** (`crates/terrain`) | Refines any heightfield using macro formation resistance (Nyquist-safe) + converged angle-of-repose talus relaxation. | Advances `plan.md` 4.2 (terrain GPU pages & refiners); removes ad-hoc `refine_limestone` math. | `crates/trace` traces the exact displaced terrain triangles & debris state exported by `trace_export.wesl`. |
| **Depth-helper GTAO + generalized `EnclosureFill` / micro-cavity split** (`crates/post`, `crates/lighting`, `crates/mesh`) | General indirect hemisphere occlusion & multi-bounce fill for all opaque geometry (terrain + meshes). | Completes `foundations.md` §2 pass #7 (`L3`), removing `TerrainFill` struct leak from `crates/lighting`. | Validated directly via `--path-match` indirect & full radiance diffs (exact 0.0 error on direct sunlight). |
| **GPU-culled cliff-skin & scatter draw path** (`crates/cull`, `crates/mesh`, `crates/terrain`) | Non-heightfield overhangs, boulders, talus blocks, and host-configured biome scatter on any planet. | Advances `plan.md` 4.1 (unified GPU scene) & `foundations.md` §3–§4 rather than adding a private renderer. | Cliff-skin & boulder instances enter the shared BLAS/TLAS exported to `crates/trace`. |
| **Parameterized `CloudLayer` shell** (`crates/lighting/atmosphere`, `crates/sky`) | Thin high-altitude or stratiform cloud layers for any atmospheric body (`optical_depth = 0` exact no-op). | Part of `plan.md` 4.7 / `foundations.md` §6 general media inputs inside existing sky passes. | Shared WESL cloud evaluator sampled by both `crates/sky` and `crates/trace/src/path.wesl`. |

---

## 5. Stage-by-Stage Implementation Plan & Exit Gates

### Stage 0 — Verified Baseline Restoration & Comparison Harness (**DONE 2026-12-14**)
- Restored `rock.wesl`, `rock_model.rs`, and `apps/explorer/scenes/rock-sunset-*.json` to clean Golden Baseline (Image 1) on `target/relief/grid8-asset` while preserving all verified non-regressive infrastructure.
- Verified visual match: `/tmp/restored-baseline.png` matches `target/rock-realism-baseline/primary-rt.png`.
- **Remaining before Stage 1 edits:** Capture full restored baseline set (`holdout`, `zoom-near`, `zoom-far`, `matte-grey`, `--path-match` 128 spp) + record baseline Laplacian RMS on Crops A–D and reflectance p10/p50/p90 in §7.

---

### Stage 1 — Clean Lighting, Canyon Occlusion & Lattice-Free Noise Foundation
**Objective:** Lock in three zero-regression foundational wins that make the baseline strictly better before adding new geology.

- **Sub-step 1A — Canyon-scale sky occlusion on clean DEM (`target/relief/rock.f32`):**
  - Point `rock-sunset-*.json` `sky_occlusion_dem` to `"target/relief/rock.f32"` (clean unrefined DEM, zero washboard/spikes) using the already-validated `SKYOCC03` DEM-derived bake.
  - **Gate 1A:** Visually inspect all 6 views + Crops A–D vs. Golden Baseline. Shaded gully (Crop C) deepens naturally without altering sunlit rock crispness or colour; `--path-match` shaded ratio ≤ 1.6×, sunlit ratio within 0.97–1.03.
- **Sub-step 1B — Amplitude-matched Perlin gradient noise swap (`rock.wesl`):**
  - Replace `material_noise3` with `material_gradient_noise3` (`0.5 + g.value`, `g.gradient * 0.66`) on the 4 relief octaves **at 100% baseline amplitude** (zero `worm_scale` attenuation, keeping `rock_ridged_octave` intact).
  - **Gate 1B:** Crop A & Crop B show zero rectangular lattice discontinuities; Crispness Floor ≥ 0.98× Golden Baseline; `cargo test -p material` passes all rock/noise tests.
- **Sub-step 1C — Finish `L3` & clean `crates/lighting` crate boundary:**
  - Wire indirect-only GTAO into `crates/mesh/src/mesh.wesl` + `feature.rs` so meshes and terrain share identical indirect occlusion.
  - Generalize `TerrainFill` in `crates/lighting/src/lights.wesl` into scene-agnostic `EnclosureFill` (remove terrain-specific naming from `crates/lighting`), verifying macro `occ.w * gtao` drives bounce fill while `rock_cavity` attenuates BOTH sky and bounce separately.
  - Update `docs/plan.md` §7 row `L3` to `done` the same day.
  - **Gate 1C:** GTAO toggle gives exact 0.0 difference on direct sunlit pixels on both terrain and meshes; `./check.sh` passes all owned crates; logged in §7.

**Replaces / deletes:** Removes terrain-specific `TerrainFill` naming in `crates/lighting` and remaining lattice-degenerate value noise in rock relief octaves.

---

### Stage 2 — Multi-Scale Geological Formations, Planar Bedding & Lithological Dynamic Range
**Objective:** Eliminate monotonous wavy wallpaper stripes and monochrome tan **without** touching surface relief crispness or bulk sandstone naturalism.

- **Sub-step 2A — Two-tier macro formations & planar tectonic bedding (`rock.wesl`):**
  - Implement 2-tier formation column in `rock_strata_detail`:
    - Tier 1 macro formations (`0.4×–2.8× formation_scale_m`): **all 3 tiers unit-tested reachable** — *massive quiet cliff* (~40%, thick spacing, subtle sub-beds, high resistance), *blocky bench/caprock* (~35%, medium beds, proud lips), *thin laminated recessive unit* (~25%, fine beds, darker seams, low resistance).
    - Tier 2 sub-beds with variable horizon thickness inside each formation.
  - Replace `0.32 * (warp_val * 2.0 - 1.0)` meso Perlin wobble with **planar tectonic dip + long-wavelength coherent folding (> 150 m scale)** + sparse discrete step offsets across master fracture planes. **Do NOT add high-frequency lateral warp or thresholded contour warps** (root cause of v20 whorls).
  - **Gate 2A:** Primary + Holdout show clear alternation of thick massive slabs and finely laminated intervals; bedding lines read straight/gently folded with zero woodgrain wobble and zero circular whorls; Crop B Crispness Floor ≥ 0.98× Golden Baseline.
- **Sub-step 2B — Natural inter-bed lithological contrast (`rock_model.rs`, `rock.wesl`):**
  - Keep `base_color` cleanly derived from mineral optics (**NEVER bulk-stain `base_color` orange**).
  - Compile physically distinct mineral end-members in `rock_model.rs`: pale felsic/chalk/ivory (`light_color`), primary buff (`base_color`), rich warm ferric terracotta/rust (`oxide_color` via nonlinear trace-Fe pigment response applied to marker beds & crevices only), and dark recessed shale/mafic (`secondary_color`).
  - Blend across these 4 phases per formation + per bed in `rock.wesl` so adjacent beds naturally span pale cream → warm buff → rust/terracotta → dark charcoal parting seams (~0.05–0.52 linear reflectance).
  - **Gate 2B:** Primary + Holdout clearly break monochrome tan into believable multi-lithology bands while preserving natural sandstone balance (zero neon orange cast); sunlit reflectance `p90 / p10` strictly exceeds Golden Baseline; all 5 rock archetypes (`sandstone`, `limestone`, `granite`, `basalt`, `gneiss`) verified distinct.

**Replaces / deletes:** Removes single-spacing `±0.27` uniform wallpaper jitter, meso Perlin bedding wobble, and the restrictive `0.28 / 0.45` `bed_hue` clamp.

---

### Stage 3 — Additive Brittle Fracture Mechanics & Cross-Cutting Vertical Weathering
**Objective:** Replace the blobby/wormy mid-scale ridged rings on the lower-left wall with authentic angular brittle rock cleavage and add realistic vertical desert-varnish curtains — **while strictly keeping crisp rocky relief on every rib**.

- **Sub-step 3A — Crisp brittle planar joints + angular cleavage without losing grit (`rock.wesl`):**
  - **Critical safeguard against v20 failure:** Do **NOT** gut `oct2` or `oct3` fine granular/fracture relief, and do **NOT** replace `oct0`/`oct1` with sparse near-invisible lines!
  - On stratified brittle rock (`fabric_kind == 0u`):
    1. Keep crisp multi-scale granular & micro-spall relief (`oct2` + `oct3`) at full strength (using gradient noise so there is zero lattice quilt).
    2. Replace ONLY the wormy isotropic zero-crossing rings of `oct0`/`oct1` with:
       - **Intersecting systematic planar joint sets** (two near-orthogonal families per bed, re-keyed at bedding seams so vertical cracks terminate/step cleanly at parting planes, with bevelled dihedral edge relief, asymmetric proud/recessed block step, coherent per-block normal tilt, and crevice cavity darkening),
       - **Sparse through-going master joints / chimneys** (25–70 m spacing cutting cleanly across multiple formations),
       - **Tectonic damage-belt spacing modulation** (shattered dense-block belts beside broader quiet planar slabs — modulating *block size*, never deleting surface grit!).
    3. Tune joint edge normal/cavity energy against Crop B & `zoom-near` so the total fractured stone relief is **as crisp or crisper than Golden Baseline**.
  - **Gate 3A:** Crop A (lower-left wall) shows zero blobby/wormy/brain-coral rings and zero mudcrack polygons; Crop B (central sunlit rib) & `zoom-near` pass **Crispness Floor ≥ 0.95× Golden Baseline** with unmistakable angular cleaved rock blocks; `granite`, `basalt`, `gneiss` unregressed.
- **Sub-step 3B — Gravity-vertical two-scale desert varnish & spall scars (`rock.wesl`):**
  - Replace the tiny baseline `runoff_mask` with:
    - **Macro vertical varnish curtains** (8–30 m wide, 30–120 m vertical fall along gravity-vertical coordinates, strictly independent of closed 3D iso-contours so whorls cannot form), tinted from rock chemistry (`oxide_color` / darkened host) and slightly lowering roughness (varnish patina sheen).
    - **Meso vertical drip streaks** (0.5–2.5 m) weeping from bedding seams on steep walls.
    - **Sparse angular spall / rockfall scars** exposing fresher interior rock (`light_color`/`base_color` mix) on steep walls.
  - **Gate 3B:** Steep sunlit walls show unmistakable vertical manganese/oxide tapestries cross-cutting 10+ horizontal beds; zero circular whorls or diagonal blotches in Crops A–D, Holdout, or `zoom-near`.

**Replaces / deletes:** Replaces blobby mid-frequency `rock_ridged_octave` on stratified brittle fabric and replaces the tiny-scale baseline `runoff_mask`.

---

### Stage 4 — Scale-Continuous Far Relief, Energy-Conserving Minification & Shared Directional Micro-Shadowing
**Objective:** Make the distant right peak read as crisp layered stone (zero airbrushing), eliminate the measured +8–13% distant zoom brightening, and cast genuine directional undercut shadows beneath resistant bedding lips.

- **Sub-step 4A — Scale-continuous detail & energy-conserving minification (`rock.wesl`, `terrain_material.wesl`):**
  - Remove the hard `footprint < 0.20` cliff on `close_w` (`rock.wesl`) and ad-hoc `min(grain_octaves, 1u/2u)` attenuation (`terrain_material.wesl`).
  - Implement exact **area-mean energy conservation** across footprint filtering: as each relief/seam/joint octave filters out (`w → 0`), preserve its analytic mean cavity darkening (`mean_cavity`) and fold its unresolved directional slope variance into `folded_slope_variance` (roughness) instead of letting cavity relax toward `1.0` (which caused the +8.2% albedo / +12.9% luminance distant brightening measured in `lab/rock-detail`).
  - **Gate 4A:** Crop D (distant right peak) shows crisp readable strata and vertical fracture structure (Laplacian RMS ≥ 1.15× Golden Baseline on Crop D); `zoom-near → zoom-far` mean albedo & shaded luminance drift **≤ 3%** (verified in both `lab/rock-detail` and explorer zoom shots); slow pan & zoom motion shows zero TAA shimmer or popping.
- **Sub-step 4B — Shared directional micro-horizon shadowing (`rock.wesl`, `terrain.wesl`, `trace_hit.wesl`):**
  - Populate the already-wired `RockMicroRelief` struct with the real stepped-slab bed protrusion profile (`bed_h`, `thick`, `f`, `crevice`, `bn`) so `rock_directional_micro_visibility` casts sharp directional undercut shadows beneath proud resistant lips and inside grazing-lit joints in **both raster and `crates/trace`**.
  - Verify against the displaced-slab reference in `lab/rock-detail` and `--path-match` control pair.
  - **Gate 4B:** Sunlit bedding seams on Primary & `zoom-near` read as physically recessed ledges with crisp directional undercuts (bright upper treads, dark shaded undersides); `--path-match` agrees within ≤ 5% sunlit median; zero raster-only `rock_micro_vis` left in `terrain.wesl`.

**Replaces / deletes:** Removes the hard `footprint < 0.20` cutoff, coarse `grain_octaves` pixel clamp, and any remaining raster-only isotropic micro-shadow heuristic.

---

### Stage 5 — Artifact-Free Coupled Structural Geometry & Physical Talus Burial
**Objective:** Transform smooth rounded dome silhouettes (especially the distant right peak) into stepped geological cliffs, incised couloirs, and talus aprons — **with mathematically enforced zero washboard terracing and zero cliff spikes**.

- **Sub-step 5A — Fix the structural refiner at its mathematical root (`crates/terrain/src/refine.rs`, `strata.rs`, `bin/refine_strata.rs`):**
  1. **Band-limit structural carving strictly to macro formations (Nyquist-safe):**
     - **Why v7 produced diagonal washboard stripes:** carving 1–3 m Tier-2 sub-beds onto a ~1.5 m DEM grid creates severe grid-quantization stair-stepping wherever beds intersect 20–45° slopes.
     - **The principled fix:** The heightfield refiner consumes ONLY **Tier-1 macro formation resistance (wavelength ≥ 15 m, smooth transition width ≥ 3 grid postings ≈ 4.5 m)** — carving genuine 15–60 m cliff risers, caprock benches, and soft recessive slopes, while leaving 0.5–4 m sub-beds to `rock.wesl` normals & directional micro-shadowing where they are analytically antialias-free at every pixel!
  2. **Spike-proof CFL-stabilized differential erosion:**
     - **Why v7 produced −142 m vertical needle spikes:** unconstrained per-cell slope-amplified retreat blew up on single-cell steep DEM cliffs.
     - **The principled fix:** Enforce local CFL stability (`dt` bounded by max wave speed), clamp per-cell retreat against the 3×3 neighborhood relief envelope, and add physically motivated curvature diffusion on acute convexities so single-cell needles are mathematically impossible (`max(|z − median_3x3(z)|)` change strictly bounded).
  3. **Converged angle-of-repose talus relaxation:**
     - Run thermal/gravity talus transport derived from descriptor repose angle (`repose_cos`) to **actual convergence** (`final_max_cell_motion < 0.05 m`) with strict mass conservation, outputting a clean **debris thickness raster** alongside refined elevation.
  4. **Automated Geometry Gate Binary / Test:**
     - Build the Spike Gate + FFT Washboard Gate + Convergence Gate directly into the refiner validation report so an artifacted asset **fails validation automatically** before it can ever be cooked or referenced.
- **Sub-step 5B — Terrain debris thickness page & clastic burial (`crates/terrain/`, `crates/material/src/rock.wesl`):**
  - Store debris/talus thickness in terrain surface state (defaulting cleanly to `0` on unauthored assets).
  - In `terrain_material.wesl` / `rock.wesl`, blend chaotic unbanded clastic scree/dust/regolith over bedrock proportional to physical debris thickness (+ fine micro-shelf dust on flat upward-facing ledges), **erasing horizontal stripes on gully floors, saddles, and shallow aprons**.
- **Sub-step 5C — Matte-Grey Gate & Scene Integration:**
  - Cook refined asset + bake matching `SKYOCC03` sky occlusion from the refined DEM.
  - Inspect `--matte-rock` Primary + Holdout side-by-side against `grid8-asset` matte-grey.
  - **Only after ALL 4 Geometry Artifact Zero-Tolerance Gates pass** (Spike Gate, Washboard FFT Gate, Convergence Gate, Matte-Grey Silhouette Pass) wire the asset into captures/scenes.
  - **Gate 5:** Distant right peak reads unmistakably as stepped sedimentary benches + risers in matte-grey AND lit renders; zero washboard stripes anywhere on the central slope; zero vertical needle spikes anywhere on cliff edges; zero horizontal stripes marching across gully floors or saddles; `--path-match` pixel coverage ≥ 99.9%.

**Replaces / deletes:** Replaces the un-bandlimited Tier-2 heightfield carving and unconverged v7 refiner passes; deletes ad-hoc `refine_limestone` math if still present.

---

### Stage 6 — Non-Heightfield Cliff Skins & General GPU-Culled Scale Anchors
**Objective:** Break the reclining heightfield-only silhouette with true 90° vertical faces / undercut overhangs and populate talus aprons & recessed ledges with physically placed boulders and host-supplied arid scrub.

- **Sub-step 6A — Volumetric-shaded cliff-skin / overhang cluster meshes (`crates/cull`, `crates/mesh`, `crates/terrain`, `crates/trace`):**
  - Generate/place modular stepped rock & overhang cluster meshes along steep resistant formation risers (`slope > 62°`) and sharp ridge crests via the unified GPU scene (`plan.md` 4.1).
  - Shade cliff skins with the **exact same body-fixed volumetric `evaluate_rock_surface`** (`Dual3` body coordinates) — zero UV seams, identical strata/joint/varnish phase across terrain-to-mesh boundary.
  - Include cliff skins in depth prepass, VSM shadow pages, indirect GTAO, and `crates/trace` TLAS so overhangs cast genuine jagged shadows.
  - **Gate 6A:** Ridge crests and steep resistant faces exhibit true 90° verticals and undercut overhangs casting real shadows; zero visible seam between terrain and cliff-skin meshes; `--path-match` renders identical overhang geometry.
- **Sub-step 6B — General GPU-culled instanced scatter (`crates/cull`, `crates/mesh`, `crates/terrain/src/placement.rs`, `apps/explorer`):**
  - Data-driven GPU placement & culling reading terrain height, normal, concavity, debris thickness, and substrate against host-supplied `ScatterRule` descriptors (zero biome/colour hardcoding in engine crates):
    - **Clastic boulders & talus blocks** placed on debris aprons, gully floors, and cliff bases (inheriting local `RockDescriptor` + terrain contact blending).
    - **Host-supplied arid/alpine ledge scrub** registered in `apps/explorer` targeting recessed low-slope bedding ledges, crevices, and saddles — establishing immediate physical scale.
  - **Gate 6B:** Zero floating or cliff-clipping instances; instant human-scale readability on Primary and Holdout views; instance count, draw count, VRAM, and GPU ms logged in §7; `crates/trace` TLAS includes boulder instances.

**Replaces / deletes:** Removes any private preview/fixture mesh path superseded by unified GPU-culled instancing.

---

### Stage 7 — Shared Cloud-Shell Polish, Settled-Frame Performance Optimization & Blind Realism Audit
**Objective:** Complete the atmospheric sky with shared high-altitude clouds, hit the ≤ 25 ms 1920×1080 M3 Max settled frame budget honestly, and pass the `docs/plan.md` §6 blind realism audit.

- **Sub-step 7A — Shared `CloudLayer` verification (`crates/sky`, `crates/lighting/src/atmosphere.*`, `crates/trace/src/path.wesl`):**
  - Enable parameterized high-altitude cirrus/stratiform `"cloud"` parameters in `rock-sunset-*.json` (general media descriptor, `optical_depth = 0` no-op when omitted).
  - Verify sky-view LUT, ambient SH/irradiance probe, and `crates/trace` sky rays match within bounded error.
  - **Gate 7A:** Sky notch shows natural wispy sunlit clouds that harmonize with 11° sunset lighting; `--path-match` sky radiance matches raster.
- **Sub-step 7B — Settled-frame profiling & ≤ 25 ms optimization (`apps/explorer`, `crates/terrain`, `crates/lighting`, `crates/material`):**
  - Add/use settled-frame per-pass GPU timing (excluding startup/streaming frames) on an **idle** M3 Max at 1920×1080.
  - Profile every pass honestly (terrain depth, VSM mark/alloc/pages, GTAO trace/upsample, terrain opaque, cliff-skin/scatter draws, sky, TAA, bloom, tonemap) and optimize the actual measured bottlenecks (not guesses) until settled **GPU p50 ≤ 25.0 ms and p99 ≤ 25.0 ms** with zero mid-play pipeline compiles.
  - **Gate 7B:** 3 consecutive idle-machine 1920×1080 runs measure settled GPU p50 ≤ 25.0 ms, p99 ≤ 25.0 ms, quiet allocs & VRAM logged in §7.
- **Sub-step 7C — Final Verification & Blind Realism Audit (`docs/plan.md` §6):**
  - Full `./check.sh` green across workspace (confirming zero regression on snow panorama, alpine presets, and fixtures; any unrelated concurrent-session issue explicitly named and resolved before final sign-off).
  - Capture 1920×1080 Primary, untuned Holdout + alternate sun angle, `zoom-near`, `zoom-far`, `--path-match` reference diff, and slow pan/orbit motion clips.
  - Blind side-by-side audit against real sedimentary cliff photographs (Zion, Capitol Reef, Dolomites, Moab). Record every remaining tell honestly in §7 and update `docs/plan.md` §7 the same day.

---

## 6. Parallel Subagent Execution Map (Disjoint Ownership + Mandatory Gate Barriers)

Parallel subagents accelerate implementation **ONLY** inside strictly disjoint file sets and **NEVER** bypass the single-variable visual gate. Subagents implement and unit-test their modules; the Barrier Integrator lands **one sub-step at a time**, captures all 6 views + 4 crops, checks Golden Baseline + Crispness Floor + Zero-Tolerance Gates, and reverts any step that regresses.

```
[Stage 0: Verified Baseline Restoration — DONE]
                      │
                      ▼
   ═══════════════════════════════════════════════════════════════
   WAVE 1 (3 strictly disjoint tracks in parallel)
   ═══════════════════════════════════════════════════════════════
        │                         │                         │
        ▼                         ▼                         ▼
   Subagent A                Subagent B                Subagent C
   Material Evolution        Lighting & Occlusion      Refiner Root-Cause Fix
   ------------------        --------------------      ----------------------
   Owns ONLY:                Owns ONLY:                Owns ONLY:
   - crates/material/src/    - crates/post/src/ssao.*  - crates/terrain/src/
     rock.wesl               - crates/lighting/src/      refine.rs
   - crates/material/src/      lights.wesl             - crates/terrain/src/
     rock_model.rs           - crates/mesh/src/          strata.rs
   - crates/material/tests/    mesh.wesl, feature.rs   - crates/terrain/src/
                                                         bin/refine_strata.rs
   Delivers sequentially     Delivers:
   gated sub-steps:          - Stage 1C: mesh GTAO     Delivers:
   1B -> 2A -> 2B -> 3A ->     wiring + EnclosureFill  - Stage 5A: macro-only
   3B -> 4A -> 4B              generalization            band-limited refiner
   (each sub-step verified   - Validates Stage 1A        + CFL spike-free
    against Golden Baseline    SKYOCC03 on clean         erosion + converged
    before next!)              rock.f32                  talus + automated
                                                         Spike/FFT/Convergence
                                                         gate test
                                                         (DOES NOT edit scenes!)
        │                         │                         │
        └─────────────────────────┴─────────────────────────┘
                                  ▼
   ═══════════════════════════════════════════════════════════════
   BARRIER 1 (Main Agent Integrator — Sequential Visual Gates)
   Land & visually verify one by one against Golden Baseline:
     1A (clean SKYOCC03) → 1B (gradient noise) → 1C (L3 + EnclosureFill)
     → 2A (formations/planar beds) → 2B (lithology palette)
     → 3A (brittle fractures, Crispness ≥ 0.95×) → 3B (vertical varnish)
     → 4A (far relief + ≤3% zoom drift) → 4B (directional micro-shadows)
     → 5A/5B/5C (refiner Spike+FFT+Matte-Grey Gate + debris burial)
   Any sub-step failing Law 3/4/5 is REVERTED & fixed immediately.
   ═══════════════════════════════════════════════════════════════
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
               Subagent D                  Subagent E
               Non-Heightfield & Scatter   Cloud & Settled-Frame Perf
               -------------------------   --------------------------
               Owns ONLY:                  Owns ONLY:
               - crates/cull/src/          - crates/sky/src/
               - crates/mesh/src/          - crates/lighting/src/
               - crates/terrain/src/         atmosphere.*
                 placement.rs              - apps/explorer/src/
               - crates/trace/               capture* (settled pass
                 (TLAS export)               profiler)
               Delivers:                   Delivers:
               - Stage 6A: volumetric      - Stage 7A: shared cloud
                 cliff-skin overhangs        verification vs trace
               - Stage 6B: GPU-culled      - Stage 7B: idle-machine
                 boulders + host scrub       pass breakdown & perf
                                             plan to ≤ 25 ms
                    │                           │
                    └─────────────┬─────────────┘
                                  ▼
   ═══════════════════════════════════════════════════════════════
   BARRIER 2 (Main Agent Integrator — Final Audit)
   Integrate 6A → 6B → 7A → 7B (each gated vs Golden Baseline)
   → Idle M3 Max ≤ 25 ms p50/p99 → ./check.sh green
   → --path-match parity + motion clips + blind photo audit
   → Update docs/plan.md §7
   ═══════════════════════════════════════════════════════════════
```

### Strict Subagent Rules (Anti-Conflict & Anti-Corner-Cutting)
1. **No overlapping file writes:** Only the Barrier Integrator edits `crates/terrain/src/terrain.wesl`, `crates/terrain/src/terrain_material.wesl`, `crates/terrain/src/trace_hit.wesl`, `apps/explorer/scenes/rock-sunset-*.json`, and `docs/plans/rock-realism.md`.
2. **No subagent may declare a visual stage "done" from tests alone:** Every subagent hands back exact build/test verification plus renders/crops; acceptance happens only after visual comparison against Golden Baseline (Image 1).
3. **Zero scene-file edits by geometry/refiner subagents:** Refined assets live under `target/relief/` and are wired into scenes ONLY after passing all 4 Geometry Artifact Zero-Tolerance Gates at Barrier 1.

---

## 7. Capture Log (1920×1080, M3 Max)

Every completed stage or sub-step appends a measured row here. No row = stage not done.

| Date | Phase / Stage | View | GPU p50 / p99 / worst (ms) | Key passes (opaque / shadow / ao / sky) | Quiet allocs | Peak VRAM / Mesh | `crates/trace` diff | Visual verdict vs. Golden Baseline & largest remaining tell |
|---|---|---|---|---|---|---|---|---|
| _baseline_ | Phase 0 (Golden Baseline — Image 1) | `target/rock-realism-baseline/primary-rt.png` + holdout + zoom | — | — | — | `grid8-asset` ~25 MB | — | **Golden Baseline floor:** crisp fractured ribs, natural warm buff sandstone, clean geometry. Tells: monotonous wavy wallpaper strata, smooth right dome, airbrushed far peak, blobby lower-left noise, vacuumed gullies, narrow monochrome tan, no varnish/overhangs/scale anchors, empty sky |
| 2026-12-13 | Phase 2 partial (v1 attempt — **SUPERSEDED/RESET**) | v6 strata bake 960×540 | contended | — | — | 279.4 MiB asset | 486,100/486,118 px | **Failed visual gate:** dense corduroy benches, −141 m single-cell erosion spikes, unconverged relaxation |
| 2026-12-13 | Barrier B checkpoint — `L3` indirect-only GTAO (**KEPT**) | rock-sunset-cliff 1080p | 23.551 / 26.009 / 26.899 settled | 12.111 / 2.066 screen + 0.288 cascade / 0.496 trace + 0.562 upsample / 1.560 composite + 0.427 ambient | 620 median, 725 worst | terrain mesh 25,164,636 B | direct >2% darkening 0.0% on GTAO toggle | **Kept:** fixes `L3` direct-light darkening on terrain; remaining: wire `crates/mesh` |
| 2026-12-13 | Phase 5 measurement — raster vs 256spp tracer (**KEPT METHOD**) | rock-sunset-cliff full + indirect-only | reference run | — | — | — | sunlit p50 1.02 (0.98–1.05); open sky indirect 1.00; enclosed gully indirect 4.36× (p90 6.11×) | Localized shadow error cleanly to 73 m/px occlusion bake unable to resolve 10–80 m canyons |
| 2026-12-14 | Artifact diagnosis — Perlin gradient noise (**KEPT in `noise.wesl`**) | rock-sunset-cliff + crops | contended | — | — | — | bit-mirror + finite-diff + isotropy < 2% verified | Proved rectangular quilt came from value-noise lattice derivative degeneracy; `material_gradient_noise3` kept for Stage 1B at 100% amplitude |
| 2026-12-14 | Phase 5 partial — `SKYOCC03` DEM-derived occlusion bake (**KEPT in `sky_occlusion.rs`**) | 960×540 `--path-match` 128spp | reference run | — | — | 4.19 MB `.skyocc` | coverage 486,118/486,118 exact; sunlit p50 1.011; shaded p50 1.50× (down from 4.36×) | **Kept:** min sky vis 0.027 vs 0.557; must bake from clean DEMs only. Found `--path-match` mandatory for exact camera-cut reference |
| 2026-12-14 | v20 combined checkpoint (**REVERTED — REGRESSION**) | `/tmp/show-v20-final.png`, `/tmp/zoom-v20.png` 1080p | 29.4 / 37.6 / 68 (settled last-30 36.4 ms) | lab material 2.4–3.2 ms near / 0.7 ms far | 939 median | terrain mesh 50.3 MB, 1.05M tris | — | **FAILED VISUAL GATE vs. Image 1:** diagonal washboard terracing + vertical cliff spikes (v7 refiner), smooth clay surface (78–88% relief suppression), monotone neon orange (bulk stain), circular whorls. Root causes documented in §0; material & scenes reset |
| 2026-12-14 | **Stage 0 — Verified Baseline Restoration** | `/tmp/restored-baseline.png` (`grid8-asset`, `rock-sunset-cliff.json`, 1920×1080) | contended (196.4 ms under concurrent session load — not budget evidence) | startup diagnostic sample contaminated — not budget evidence | 842 | terrain mesh 25,164,980 B, 7,614 patches / 974,592 tris / 2.000 px | pending Stage 0 full baseline capture on idle machine | **PASSED vs. Image 1:** visually matches `target/rock-realism-baseline/primary-rt.png` — crisp fractured ribs, natural warm buff sandstone, clean geometry restored; L3 indirect-only GTAO + VSM + `SKYOCC03` + gradient noise + shared ABI preserved |
