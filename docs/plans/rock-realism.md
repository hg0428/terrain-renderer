# Plan: General Rock, Terrain & Lighting Realism

Status: **active plan, 2026-12-13.** Derived from the visual diagnosis in [sedimentary-rock-critique.md](../design/sedimentary-rock-critique.md) and aligned with [AGENTS.md](../../AGENTS.md), [CLAUDE.md](../../CLAUDE.md), [philosophy.md](../philosophy.md), [foundations.md](../foundations.md), [plan.md](../plan.md) §4, and [rock-across-scales.md](../design/rock-across-scales.md).

## 1. Guiding rules (from `AGENTS.md`)

Every phase in this plan is governed by the repository's non-negotiable engineering rules:

1. **General engine capabilities only.** Every change must work across arbitrary planets, rock classes (`sedimentary`, `igneous_plutonic`, `igneous_volcanic`, `metamorphic`, `unconsolidated`, `ice`), climates, biomes, camera scales, and lighting conditions. Zero scene-keyed shader branches (`if alpine`, `if sandstone`), hardcoded elevation bands, hardcoded biome colours, or prevailing-wind constants in engine crates or shaders.
2. **Build on the core architecture (`docs/plan.md` §4), not corrective layers on top.** Fix root causes in `material`, `terrain`, `lighting`, `post`, `sky`, and `cull`/`mesh`. Never mask material or lighting errors with display contrast/saturation/sharpen boosts, arbitrary radiance multipliers, or post-pass darkening over direct sunlight.
3. **Keep core crate boundaries clean.** Never leak terrain-, rock-, snow-, or scene-specific structs or bindings into `lighting`, `sky`, `post`, `render-core`, or `gpu`. Core crates consume general `SurfaceSample`, frame/lighting, and medium descriptors.
4. **Replace, do not accumulate.** Every phase names the workaround or duplicate path it removes in the same change.
5. **Shared transport with `crates/trace`.** Every material, micro-occlusion, indirect-lighting, geometry, and cloud-shell mechanism runs through shared WESL evaluated by both the real-time path and `crates/trace` (`--path-trace`). No unvalidated raster-only stand-ins.
6. **No test-only Rust shader twins.** Shader maths lives once in WESL. Rust copies are permitted only where CPU code genuinely needs them at cook/runtime, and must be justified explicitly.
7. **Every phase lands with its first live user in `apps/explorer`**, measured at 1920×1080 on M3 Max (target ≤ 25 ms p50/p99, zero mid-play pipeline compiles, `./check.sh` green, capture log updated). Unproven technique choices go in `lab/` with a written question and measured answer before landing.

---

## 2. Issue-to-Phase Traceability

Every defect identified in [sedimentary-rock-critique.md](../design/sedimentary-rock-critique.md) maps to a general engine fix:

| Critique defect | General engine fix | Phase |
|---|---|---|
| Monotonous wallpaper strata / no macro formations (P2 #1) | Multi-scale geological column (macro formations + sub-beds) in `RockDescriptor` / `rock.wesl` | **Phase 1** |
| Perlin-wobble beds (P2 #3) | Long-wavelength tectonic dip/fold + discrete fracture offsets replacing meso Perlin warp | **Phase 1** |
| Narrow monochromatic albedo/hue range (P1 #1) | Multi-phase mineral lithology palette compiled in `rock_model.rs` | **Phase 1** |
| Smooth dome silhouette decoupled from strata (P2 #2) | Shared structural terrain refiner carving differential cliff-and-bench erosion profiles | **Phase 2** |
| Vacuumed gullies / zero talus, scree, or dust burial (P2 #4) | Physical angle-of-repose slope relaxation & regolith/debris burial layer | **Phase 2** (+ boulders in **Phase 6**) |
| Blobby/wormy isotropic noise fractures (P2 #5) | Bed-bounded piecewise-planar Voronoi/joint facets + through-going master joints | **Phase 3** |
| Missing vertical desert varnish / runoff / rockfall scars (P2 #6) | Two-scale gravity runoff/patina curtains, curvature spall scars, exposure dust | **Phase 3** |
| Uniform spatial busyness / stationarity (P2 #7) | Formation contrast + tectonic damage-belt modulation + debris burial | **Phases 1–3** |
| Airbrushed/clay distant peaks (P1 #2) | Scale-continuous filtered relief (lab-benchmarked vs. hybrid hex-tiled micro-detail) + aggregate directional moments | **Phase 4** |
| Flat painted seams lacking undercut micro-shadows (P1 #3) | Shared directional micro-horizon shadowing in material/lighting (replacing raster-only `rock_micro_vis`) | **Phase 4** |
| Cool/muddy shadows & washed-out crevices (P1 #4) | Decoupled general macro sky visibility vs. material micro-cavity; calibrated indirect bounce; `L3` indirect-only GTAO | **Phase 5** |
| Compressed midtones / weak local micro-contrast (P1 #6) | Physical albedo range + directional micro-shadowing + `L3` fix (no display hacks) | **Phases 1, 4, 5** |
| Pure heightfield slope tell / zero true verticals or overhangs (P2 #8) | General cliff-skin / extruded rock cluster meshes on steep walls sharing volumetric `rock.wesl` | **Phase 6** |
| Sterile bare rock / missing scale anchors (P1 #5) | General GPU-culled instanced scatter (boulders, cobbles, host-supplied biome vegetation rules) | **Phase 6** |
| Featureless empty sky (P1 #7) | General parameterized `CloudLayer` medium shell shared by `crates/sky` and `crates/trace` | **Phase 7** |

---

## 3. Pass / Shader Gate Audit (pre-check per `AGENTS.md`)

Any new pass, shader module, or binding introduced by this plan must pass all three `AGENTS.md` questions:

| Planned addition | (1) General capability across arbitrary worlds | (2) Why it belongs here vs. existing foundation | (3) How `crates/trace` shares or validates it |
|---|---|---|---|
| **Extended `RockDescriptor` + formation/fracture/patina fields** (`crates/material`) | Represents arbitrary stratified, plutonic, volcanic, metamorphic, and unconsolidated lithologies from `planet-core` or regional inputs. | Extends existing `RockDescriptorGpu` & `evaluate_rock_surface` (no new pass). | `trace_hit.wesl` unpacks the exact same descriptor and calls `evaluate_terrain` / `evaluate_rock_surface`. |
| **Generalized structural terrain refiner + debris state** (`crates/terrain`) | Refines any heightfield using rock formation resistance + physical angle-of-repose talus relaxation (Earth, Mars, Moon). | Advances `plan.md` 4.2 (terrain GPU pages & refiners) and replaces `refine_limestone.rs` ad-hoc math. | `crates/trace` traces the exact displaced terrain triangles exported by `trace_export.wesl`. |
| **Depth-helper GTAO pass feeding indirect lighting** (`crates/post` + `crates/lighting`) | General screen-space indirect hemisphere occlusion for all opaque geometry (terrain + meshes). | Implements `foundations.md` §2 pass #7 (`L3`), **deleting** the post-pass darkening overlay (`ssao.wesl` `fs_apply`). | Validated directly against `crates/trace` indirect diffuse/specular radiance (zero error on direct sun). |
| **Hybrid micro-detail texture/page binding (conditional on Phase 4 lab)** (`crates/material`) | Sub-metre stone/regolith micro-facets across any rock archetype without blowing ALU budget. | Only lands if the `lab/` benchmark proves it beats pure-procedural 3D on 1080p M3 Max frame time & zoom quality; lives inside `material` page/binding table (`plan.md` 4.8). | Same micro-detail sampling function runs inside `evaluate_rock_surface` for both raster and `crates/trace`. |
| **GPU-culled cliff-skin & scatter draw path** (`crates/cull` + `crates/mesh` + `crates/terrain`) | Non-heightfield overhangs, boulders, cobbles, and host-configured biome scatter on any planet. | Advances `plan.md` 4.1 (unified GPU scene) & `foundations.md` §3–§4 rather than adding a private renderer. | Cliff-skin & boulder instances enter the same BLAS/TLAS exported to `crates/trace`. |
| **Parameterized `CloudLayer` shell in atmosphere/sky** (`crates/lighting` / `crates/sky`) | Thin high-altitude or stratiform cloud layers for any atmospheric body (`optical_depth = 0` when clear/airless). | Part of `plan.md` 4.7 / `foundations.md` §6 general media inputs; evaluated inside existing `sky_bake` / `sky.wesl` passes (no extra fullscreen pass). | Shared WESL cloud-shell function evaluated by both `crates/sky` (pixels + env probe) and `crates/trace` sky rays. |

---

## 4. Universal Phase Exit Checklist

**No phase may be marked complete** until every item below AND the phase-specific gate pass:

1. **Generality check:** Zero scene-specific shader branches, hardcoded altitudes, hardcoded biome colours, or display-grade masking hacks.
2. **Cleanup check:** Every superseded workaround, ad-hoc heuristic, or duplicate code path named in the phase's *Replaces/deletes* line is removed in the same change.
3. **Trace parity check:** `crates/trace` compiles and runs on the updated shared shaders with measured diff against real-time where transport/shading changed.
4. **Measured M3 Max 1080p numbers logged:** Absolute p50, p99, worst-frame GPU ms, per-pass times, memory footprint, draw calls, and quiet-frame heap allocations recorded in §7 Capture Log. Total frame stays ≤ 25 ms (≥ 40 fps) with zero mid-play pipeline compiles.
5. **Holdout & motion check:** Verified on both the primary view AND an untuned second view / sun angle, plus camera motion (no shimmer, popping, or seams).
6. **Repository hygiene:** `./check.sh` passes; zero dead code, zero test-only Rust shader twins, every `unsafe` block has a soundness comment, and `docs/plan.md` §7 updated the same day any register item changes status.

---

## 5. Phased Implementation Plan

### Phase 0 — Reproducible Capture Harness & Baseline Measurements
**Objective:** Lock down reproducible multi-angle captures and baseline M3 Max timings before modifying any shader or terrain code.

**Scope & files:**
- `apps/explorer/src/` (`scene.rs`, `capture.rs`, `main.rs`, `planet.rs`) and scene JSON presets in `apps/explorer/scenes/`.

**Work:**
1. Add reproducible sedimentary rock scene presets in `apps/explorer/scenes/`:
   - **Primary cliff view:** Sunlit foreground face, deep shadowed central gully, distant sunlit peak, sky notch.
   - **Untuned holdout view + alternate sun elevation/azimuth** (strictly never tuned against).
   - **Zoom-sweep camera path** (`10 m → 150 m → 1.5 km → 5 km`) to quantify albedo/roughness drift and temporal shimmer.
2. Wire a general **matte-grey geometry diagnostic mode** in `apps/explorer` / `terrain.wesl` (locks diffuse albedo to neutral 0.18 linear grey with micro-texture bypassed so pure geometry, normals, and cast shadows can be inspected objectively).
3. Capture baseline real-time, `crates/trace` (`--path-trace`), matte-grey, holdout, and zoom-sweep outputs, and log Row 0 in §7 Capture Log.

**Replaces / deletes:** None (measurement foundation).

**Phase 0 Exit Gate:**
- All baseline images (real-time, `crates/trace`, matte-grey, holdout, zoom sweep) and absolute per-pass M3 Max 1080p metrics are recorded in §7.
- `./check.sh` passes cleanly.

---

### Phase 1 — Multi-Scale Geological Formations & Lithological Dynamic Range
**Objective:** Replace stationary single-spacing wavy stripes with non-stationary geological formations, planar/tectonically coherent bedding, and physically rich mineral albedo/hue contrast.

**Scope & files:**
- `crates/material/src/rock_model.rs`
- `crates/material/src/rock.wesl`
- `crates/terrain/src/trace.rs` & `crates/terrain/src/trace_hit.wesl` (descriptor packing parity)

**Work:**
1. **Extend `RockDescriptor` / `RockDescriptorGpu`** (generalized across all rock classes, compiled from `planet-core` mineral optics in `compile_rock_descriptor`):
   - Add formation-scale parameters (`formation_scale_m`, `formation_contrast`, `bed_warp_scale_m`, `talus_color` / `light_phase_color` compiled from mineral light/dark/oxide phases, zero hardcoded scene RGBs).
   - Keep `RockDescriptorGpu` 16-byte aligned and update `trace_hit.wesl` + `trace.rs` packing in lockstep.
2. **Two-tier stratigraphic column in `rock_strata_detail` (`rock.wesl:400-480`):**
   - **Macro formations** (variable thickness spanning e.g. `0.4×–3.0× formation_scale_m`): each formation hashes a unit character spanning *massive quiet cliff* (thick, faint/absent sub-bedding, high resistance), *blocky bench/caprock* (medium-thick beds, sharp protruding lips), *thin laminated recessive unit* (dense fine beds, darker seams, low resistance), and optional *oblique cross-bedding* within massive clastic units.
   - **Sub-beds inside each formation:** Thickness, relief, and seam contrast modulate by enclosing formation—producing natural visual rhythm of broad quiet slabs alternating with finely banded intervals.
3. **Eliminate Perlin woodgrain wobble:**
   - Remove the `0.32 * (warp_val * 2.0 - 1.0)` meso-scale isotropic wiggle (`rock.wesl:432`).
   - Drive bedding geometry from a planar dip frame perturbed only by **long-wavelength tectonic folding** (`> 150 m` scale) plus **discrete step offsets** across master fracture/fault planes (integrated with Phase 3).
4. **Widen physically valid mineral hue/value range:**
   - Remove the restrictive `0.28 / 0.45` clamp on `bed_hue` (`rock.wesl:747-751`) and blend across the rock's compiled light-mineral, primary, Fe-oxide, and dark-recessive phases so adjacent beds span realistic linear reflectance contrast (~0.04–0.55) without ever exceeding physical albedo bounds.

**Replaces / deletes:**
- Removes single-spacing `±0.27` uniform horizon jitter and meso-scale sinusoidal bedding warp in `rock_strata_detail`.

**Phase 1 Exit Gate:**
- Primary and holdout views display distinct macro formations (thick quiet massive units + thin laminated bands) with zero uniform repeating barcode.
- Bedding planes read as straight/tectonically folded with zero rubbery Perlin wobble.
- All 5 rock archetypes (`limestone`, `sandstone`, `granite`, `basalt`, `gneiss`) validated; `crates/trace` matches updated `RockDescriptorGpu` layout; zoom-sweep mean-albedo drift measured.

---

### Phase 2 — Coupled Structural Terrain Refiner & Physical Talus/Debris Burial
**Objective:** Make terrain macro-geometry obey the stratigraphic column (cliff-and-bench erosion) and bury gullies, saddles, and shallow slopes under gravity-transported talus/regolith so stripes never drape over smooth domes or cross vacuumed gullies.

**Scope & files:**
- `crates/terrain/src/bin/refine_limestone.rs` → generalized structural refiner (`crates/terrain/src/refine.rs` / cooker integration, structured to migrate directly into GPU page refiners for `plan.md` 4.2)
- `crates/terrain/src/surface.rs`, `crates/terrain/src/terrain_surface.wesl`, `crates/terrain/src/terrain_material.wesl`
- `crates/material/src/rock.wesl` (clastic debris / regolith layer evaluation)

**Work:**
1. **Shared deterministic formation-resistance elevation field:**
   - Drive terrain refinement from the **exact same `RockDescriptor` formation column & dip** used by `rock.wesl` (single schema; keep CPU cooker function strictly to the minimal shared formation/resistance height query needed at cook time, or run the refiner on GPU via WESL).
   - **Differential erosion:** Resistant massive/caprock formations protrude to form near-vertical cliff risers and flat benches; soft laminated units recede into gentler slopes—replacing smooth dome/loaf silhouettes with stepped geological topography.
2. **Physical angle-of-repose slope relaxation & debris burial:**
   - Run a general **gravity talus/regolith relaxation pass** in the refiner (critical repose angle derived from the rock/regolith descriptor's angularity & porosity, e.g. ~32–38°, never a scene constant) that sheds eroded mass from steep faces into concave gullies, saddles, benches, and cliff bases.
   - Store resulting **debris/talus thickness** in the terrain surface state (general substrate-debris channel alongside ground elevation & snow, defaulting cleanly to `0` on unauthored assets).
   - In `terrain_material.wesl` / `rock.wesl`, blend a general **clastic regolith/scree substrate** over exposed bedrock wherever debris thickness is present (plus fine wind/gravity dust on upward-facing micro-shelves), **physically burying and erasing horizontal bedrock stripes** on shallow slopes, saddles, benches, and gully floors.
   - Scour steep concave drainage chutes along the fall line so gullies cut *across* bedding rather than carrying unbroken horizontal bands.

**Replaces / deletes:**
- Deletes the old ad-hoc axis-aligned `blocks()` + separate `0.48 * noise` strata formula in `crates/terrain/src/bin/refine_limestone.rs`.

**Phase 2 Exit Gate (Matte-grey gate — mandatory):**
- In **matte-grey diagnostic mode** (zero albedo/micro-texture), the right peak and cliff walls read unmistakably as **stepped sedimentary benches, resistant cliff risers, and smooth concave talus aprons**—not a smooth rounded dome.
- In full lit captures (primary + holdout), zero horizontal stripes run uninterrupted across saddles, gully floors, or shallow talus slopes.
- `crates/trace` renders the exact same displaced mesh and debris burial; settled terrain error and streaming budgets stay within `./check.sh` gates.

---

### Phase 3 — Brittle Planar Fracture Mechanics & Macro Cross-Cutting Weathering
**Objective:** Eliminate blobby/wormy isotropic noise on rock walls and break horizontal bedding dominance with realistic brittle joint blocks and large-scale vertical weathering curtains.

**Scope & files:**
- `crates/material/src/rock.wesl`
- `crates/material/src/rock_model.rs` (generalized patina/fracture parameters)

**Work:**
1. **Mechanically coupled brittle fracture field (`rock.wesl`):**
   - Replace the blobby isotropic mid-frequency `rock_ridged_octave` (`rock.wesl:589-606`) on brittle/stratified fabrics with:
     - **Bed-bounded piecewise-planar joint blocks:** 3D sheared Voronoi / intersecting cleavage planes in the fabric frame whose lateral cell phase re-seeds per bed (so vertical cracks fracture one hard bed and **terminate or step cleanly at horizontal parting seams**), with joint spacing scaling with bed thickness and resistance. Each block contributes a clean planar facet normal tilt, crisp bevelled dihedral crevice (`F2 - F1`), and slight per-block reflectance shift.
     - **Through-going master joints / chimneys:** Sparse, long, planar fracture sets (20–80 m spacing) cutting cleanly across multiple formations, optionally applying small discrete step offsets to the bedding coordinate across the crack.
     - **Tectonic damage-belt modulation:** Macro non-stationary strain field so **broad, clean planar rock faces** sit naturally beside **densely shattered fracture belts** (ending constant visual busyness).
2. **Two-scale gravity weathering, desert varnish & spall scars (`rock.wesl`):**
   - Replace the small-scale `runoff_strength` streak (`rock.wesl:754-771`) with **two-scale gravity runoff / patina curtains**:
     - *Macro curtains* (8–35 m wide, 30–120 m vertical fall): seeded at resistant overhanging bed lips and steep concave pour-offs, weeping downslope along gravity across 10+ beds as dark manganese/biofilm/oxide streaks (tinted by rock chemistry / `oxide_color`, never hardcoded biome tints) that partially obscure horizontal stripes and modulate surface roughness.
     - *Meso drip lines* (0.5–3 m): local weeping beneath individual bedding seams.
   - **Fresh spall / rockfall scars:** Sparse angular block-detachment masks exposing fresher, unweathered interior mineral albedo and sharper edges.
   - **Exposure patina:** Upward-facing micro-shelves accumulate fine dust/bleaching; sheltered undersides stay darker.

**Replaces / deletes:**
- Replaces isotropic mid-frequency `rock_ridged_octave` on stratified/brittle rock and replaces the old tiny-scale `runoff_strength` streak (`rock.wesl:754-771`).

**Phase 3 Exit Gate:**
- 1:1 crops of the sunlit left wall and central buttress show **planar cleaved facets, angular corners, and bed-bounded joints** with **zero wormy/brain-coral noise patterns**.
- Vertical runoff/varnish curtains clearly cross-cut horizontal strata on steep walls, with clear spatial contrast between quiet slabs and shattered belts.
- Non-stratified presets (`granite`, `basalt`, `gneiss`) remain visually distinct and accurate; `crates/trace` matches; opaque terrain GPU ms logged against budget.

---

### Phase 4 — Scale-Continuous Mid/Far Relief & Shared Directional Micro-Shadowing
**Objective:** Restore crisp, shimmer-free rock relief on mid/far cliffs (such as the distant right peak) and cast true directional undercut shadows beneath resistant bedding lips and inside joints—shared with `crates/trace`.

**Scope & files:**
- `lab/rock-detail/` (new focused experiment with question + written measured answer before locking the detail method)
- `crates/material/src/rock.wesl`, `crates/material/src/noise.wesl`
- `crates/terrain/src/terrain_material.wesl`, `crates/terrain/src/terrain.wesl`
- `crates/lighting/src/lights.wesl` (general micro-shadow input, not rock-specific)

**Work:**
1. **`lab/rock-detail` benchmark (decides pure-procedural vs. hybrid micro-detail):**
   - Question: *At 1920×1080 on M3 Max across 10 m → 5 km, which method achieves higher mid/far diffuse relief sharpness with zero TAA shimmer at lower GPU ms: (A) scale-continuous 3D procedural relief with directional tread/riser slope moments, or (B) 3D volumetric macro/meso structure + hex-tiled stochastic micro-detail maps (Mikkelsen JCGT 2022, normal/height/cavity/roughness) modulated by `RockDescriptor`?*
   - Record measured GPU ms, VRAM, and side-by-side 1:1 distant-peak crops + motion shimmer check; adopt the winner and delete the losing prototype.
2. **Fix mid/far diffuse relief collapse (`terrain_material.wesl:404-468`, `rock.wesl:597-621`):**
   - Remove the hard `footprint < 0.20` cliff on `close_w` and the coarse `min(grain_octaves, 1u/2u)` attenuation that turns mid-range matte rock into smooth clay.
   - Preserve **directional aggregate diffuse contrast & mean cavity darkening** across scales so matte rock retains crisp stratigraphic/joint readability as individual facets go subpixel, while keeping exact area-mean conservation across zoom.
3. **Shared directional micro-horizon shadowing (replaces raster-only `rock_micro_vis`):**
   - Implement a general **directional height-field micro-shadowing** function in `crates/material` (2–3 cheap analytical steps along the light vector `l` in the local rock structural height function: protruding resistant bed lip + joint crevice depth) that casts **crisp directional undercut shadows** below ledges while keeping sunlit upper lips bright.
   - Wire this through the **shared light-response evaluation** used by both raster and `crates/trace` (validated against a high-resolution geometrically displaced rock slab in `crates/trace` inside `lab/rock-detail`), so micro-shadowing is physically grounded and not a raster-only hack.

**Replaces / deletes:**
- Deletes the raster-only isotropic `rock_micro_vis` heuristic in `crates/terrain/src/terrain.wesl:399-408`.
- Deletes the hard `footprint < 0.20` cutoff (`rock.wesl:612`) and ad-hoc `desc.grain_octaves` pixel clamp (`terrain_material.wesl:408`).

**Phase 4 Exit Gate:**
- 1:1 crop of the **distant right peak** displays crisp readable strata ledges, vertical joints, and directional undercut micro-shadows—no airbrushed/clay look.
- Pan and zoom-sweep motion clips show **zero temporal shimmer, crawl, or LOD-fade popping**.
- `lab/rock-detail` written result exists with measured M3 Max ms and displaced-slab `crates/trace` comparison.

---

### Phase 5 — General Indirect Lighting, Crevice Occlusion & `L3` SSAO Fix
**Objective:** Separate macro indirect bounce from micro crevice occlusion and fix `L3` (SSAO darkening direct sunlight) using clean, general core-crate interfaces verified pixel-for-pixel against `crates/trace`.

**Scope & files:**
- `crates/shaders/src/surface.rs` / `surface.wesl` (general `SurfaceSample` micro-cavity field, if not already present)
- `crates/lighting/src/lights.wesl` (generalize indirect occlusion & bounce interface—remove terrain-specific coupling)
- `crates/post/src/ssao.rs`, `crates/post/src/ssao.wesl` (move GTAO to depth-helper pre-pass feeding indirect lighting only)
- `crates/terrain/src/terrain.wesl`, `crates/terrain/src/feature.rs`, `crates/mesh/src/mesh.wesl` (consume indirect GTAO uniformly across all opaque geometry)

**Work:**
1. **Fix `L3` in core architecture (`foundations.md` §2 pass #7):**
   - Run half-res GTAO trace (`ssao.wesl` `fs_trace`) + bilateral upsample **after depth prepass and before opaque shading/resolve** as a general indirect-occlusion texture in the frame's lighting/depth-helper inputs (consumed by both terrain and meshes).
   - Apply GTAO **strictly to indirect diffuse & specular** (`environment_surface_occluded`), never to direct sunlight.
   - **Delete** the post-pass darkening overlay (`ssao.wesl` `fs_apply` blending `(0,0,0,darken)` over the lit HDR buffer).
2. **Decouple general macro sky visibility from material micro-cavity (`terrain.wesl:390-419`, `lights.wesl:213-294`):**
   - Stop folding `rock_cavity` into `sky_vis_eff` before calling indirect bounce fill (which currently injects fake sunlit bounce *inside* tight dark cracks!).
   - Feed **macro hemisphere visibility** (`occ.w * gtao`) into the indirect bounce irradiance calculation so open shadowed canyon walls receive physically calibrated **warm multi-bounce radiance** from opposing sunlit walls (eliminating cool flat slate-grey shadow wash).
   - Apply **material micro-cavity** (`sample.base.cavity` or general `micro_ao`) separately as a physically bounded multi-bounce attenuator (`A_cavity`) on **both sky light and indirect bounce**—making tight joints and undercuts drop to genuine deep dark contrast without muddying open shadows.
   - Generalize `TerrainFill` in `lights.wesl` into a scene-agnostic `IndirectBounce` / `EnclosureFill` input (removing terrain-specific naming/assumptions from `crates/lighting`, preparing cleanly for the full indirect-light pass in `plan.md` 4.7).
3. **Calibrate against `crates/trace` & verify display transform (`tonemap.wesl`):**
   - Measure linear luminance and chromaticity error between real-time and converged `crates/trace` across sunlit walls, open shadowed gullies, and deep crevices.
   - Confirm neutral display transform (`AgX` / configured transform) produces crisp micro-contrast with **zero** artificial saturation/contrast/sharpen boosts (`contrast = 1.0`, `saturation = 1.0`).

**Replaces / deletes:**
- Deletes `ssao.wesl` `fs_apply` post-pass darkening over direct light (`L3`).
- Deletes the broken `sky_vis_eff = occ.w * mix(1.0, rock_cavity, ...)` conflation in `terrain.wesl:395` and terrain-specific `TerrainFill` struct leak in `crates/lighting`.

**Phase 5 Exit Gate:**
- Real-time vs. `crates/trace` diff on the primary and holdout views shows bounded luminance & chroma error in sunlit faces, open shadows, and crevices.
- Toggling GTAO produces **exact 0.0 difference on direct sunlit radiance** and clean grounding in indirect shadows.
- `docs/plan.md` §7 row `L3` updated to `done` the same day.

---

### Phase 6 — Non-Heightfield Cliff Skins & General GPU-Culled Scale Anchors
**Objective:** Break the reclining heightfield-only silhouette with true 90° verticals / undercut overhangs and add physically placed scale anchors (boulders, talus blocks, and host-supplied biome scatter) through the unified GPU scene foundation.

**Scope & files:**
- `crates/cull/`, `crates/mesh/` (advance `plan.md` 4.1 unified GPU scene / instanced cluster draws)
- `crates/terrain/` (cliff-skin cluster placement on steep walls & GPU scatter generation from terrain surface state)
- `crates/trace/` (export cliff-skin & boulder instances into shared TLAS)
- `apps/explorer/` (host-supplied biome scatter & boulder assets—zero biome hardcoding in engine crates)

**Work:**
1. **General cliff-skin / extruded rock cluster meshes (`rock-across-scales.md` Stage F, `terrain-and-content.md`):**
   - On steep terrain cells exceeding a configurable slope threshold (e.g. `> 60–65°`) aligned to resistant formation horizons and sharp ridge crests, place modular stepped rock/overhang cluster meshes.
   - Shade cliff skins with the **exact same body-fixed volumetric `evaluate_rock_surface`** function (`Dual3` body coordinates) so terrain-to-cliff transitions have zero UV seams and identical strata/varnish phase.
   - Include cliff skins in depth prepass, shadow cascades, screen-space shadows, and `crates/trace` TLAS so overhangs cast real jagged shadows.
2. **General GPU-culled instanced scatter (`plan.md` 4.1 / `foundations.md` §3–§4):**
   - Build a **data-driven GPU placement & culling pipeline** reading terrain surface height, normal, curvature/concavity, debris thickness, and substrate id against host-supplied `ScatterRule` descriptors (slope range, concavity preference, density, scale distribution, mesh/material handle):
     - **Clastic boulders & talus blocks:** Placed on debris aprons, gully floors, and cliff bases; inherit local `RockDescriptor` + terrain-base contact blending (works on Earth, Mars, Moon).
     - **Biome ledge vegetation (host-supplied asset/rule, zero engine hardcoding):** In arid/alpine scenes, the host registers sparse low scrub rules targeting recessed low-slope bedding ledges, crevices, and saddles—instantly establishing true physical scale.

**Replaces / deletes:**
- Removes any remaining private preview/fixture mesh path superseded by unified GPU-culled instancing (if touched in `apps/explorer`).

**Phase 6 Exit Gate:**
- Ridge crests, shadow-casting fins, and steep resistant walls show true 90° vertical faces, stepped silhouettes, and real shadow-casting undercut overhangs.
- Zero floating or wall-clipping boulders/shrubs; zero visible material seam between terrain and cliff-skin meshes.
- `crates/trace` includes cliff-skin and boulder TLAS geometry; full frame stays ≤ 25 ms p50/p99 at 1920×1080 on M3 Max with instance count, draw count, and VRAM logged.

---

### Phase 7 — General Cloud-Shell Medium & Blind Realism Audit
**Objective:** Replace the sterile empty-sky gradient with a general, physically shared high-altitude cloud-shell medium and execute the full `docs/plan.md` §6 blind realism gate.

**Scope & files:**
- `crates/lighting/src/atmosphere.rs`, `crates/lighting/src/atmosphere.wesl` (general `CloudLayer` descriptor in atmosphere/media frame inputs)
- `crates/sky/src/sky_bake.wesl`, `crates/sky/src/sky.wesl`
- `crates/trace/src/path.wesl` (shared cloud-shell evaluation on sky rays)

**Work:**
1. **General `CloudLayer` medium shell (`foundations.md` §6, `plan.md` 4.7):**
   - Add an optional `CloudLayer` parameter block to the general atmosphere/media frame input (`altitude_m`, `thickness_m`, `optical_depth`, `coverage`, `scale_m`, `wind_shear`, `phase_g`, `seed`; `optical_depth == 0` is an exact no-op for clear or airless bodies).
   - Write one shared WESL evaluator for thin fibrous/cirrus optical depth + single/multi-scatter sunlight attenuated by `atmosphere_transmittance` and planet-limb shadowing.
   - Sample it inside both `crates/sky` (`sky_bake.wesl` / `sky.wesl`, automatically feeding the sky-view LUT and environment SH/irradiance probe) AND `crates/trace` (`path.wesl`) so real-time sky radiance and path-traced sky rays match.
2. **Full verification & blind test (`docs/plan.md` §6):**
   - Run `./check.sh` across the full repository (verifying zero regression on snow panorama, alpine presets, and fixtures).
   - Capture 1920×1080 M3 Max outputs: primary view, **untuned holdout view + alternate sun angle**, **real-time vs. `crates/trace` perceptual diff**, and **slow pan & orbit motion clips**.
   - Run a **blind test** placing our captures alongside real sedimentary cliff photographs (Zion, Capitol Reef, Dolomites, Moab). Record every remaining tell honestly in §7.

**Replaces / deletes:** None (extends existing atmosphere/sky/trace medium path cleanly with zero extra passes).

**Phase 7 Exit Gate (Done):**
- Blind-test reviewers cannot reliably pick our stills or motion clips from real photographs on both primary and untuned holdout views.
- Real-time vs. `crates/trace` sky + terrain diff is bounded and logged.
- 1920×1080 M3 Max holds ≤ 25 ms p50/p99 (≥ 40 fps), zero mid-play pipeline compiles, memory within host budget, `./check.sh` green, `docs/plan.md` §7 updated.

---

## 6. Parallel Subagent Execution Map

To execute efficiently with multiple subagents on a shared checkout without merge conflicts or overwriting each other's work, phases split into **strictly disjoint file-ownership tracks** separated by explicit **synchronization barriers**:

```
[Phase 0: Baseline harness & captures]  (sequential — establishes ground truth)
              │
              ▼
   ═══════════════════════════════════════════════════════════════
   BARRIER A: Agree on `RockDescriptorGpu` struct layout +
              `SurfaceSample` micro-cavity field (small upfront PR)
   ═══════════════════════════════════════════════════════════════
              │
     ┌────────┼────────────────────┬─────────────────────┐
     ▼        ▼                    ▼                     ▼
  Track 1   Track 2             Track 3               Track 4
  Material  Lighting/SSAO       Sky / Media           Lab Benchmark
  --------  ----------------    ----------------      ----------------
  Phases    Phase 5 (`L3`       Phase 7.1             Phase 4.1
  1 + 3     indirect GTAO +     (`CloudLayer` in      (`lab/rock-detail`
  in        general bounce/     `atmosphere.wesl`,    pure-3D vs.
  `crates/  cavity split in     `crates/sky`,         hex-tiled +
  material` `crates/post`,      `trace/path.wesl`)    displaced-slab
            `crates/lighting`)                        trace ref)
     │        │                    │                     │
     └────────┴─────────┬──────────┴─────────────────────┘
                        ▼
   ═══════════════════════════════════════════════════════════════
   BARRIER B: Integrate Track 1–4 in `crates/terrain/terrain.wesl`
              & `trace_hit.wesl`, verify `./check.sh` + capture
   ═══════════════════════════════════════════════════════════════
                        │
          ┌─────────────┴──────────────┐
          ▼                            ▼
       Track 5                      Track 6
       Terrain Refiner & Talus      Unified GPU Scatter & Cliff Skins
       -----------------------      ---------------------------------
       Phase 2 (`crates/terrain`    Phase 6 (`crates/cull`,
       refiner + debris pages +     `crates/mesh`, cliff-skin &
       `terrain_material.wesl`)     boulder/scrub instancing)
          │                            │
          └─────────────┬──────────────┘
                        ▼
   ═══════════════════════════════════════════════════════════════
   BARRIER C: Phase 4.2–4.3 (wire winning detail + shared micro-
              shadowing) → Full Integration → Phase 7.2 Blind Audit
   ═══════════════════════════════════════════════════════════════
```

### Disjoint file-ownership rules for parallel subagents
- **Track 1 (`crates/material`):** Owns `crates/material/src/rock_model.rs`, `crates/material/src/rock.wesl`, `crates/material/src/rock.rs` (only if CPU rock helper needed). Does **not** edit `crates/lighting`, `crates/post`, or `crates/sky`.
- **Track 2 (`crates/post` + `crates/lighting`):** Owns `crates/post/src/ssao.*`, `crates/lighting/src/lights.wesl` (indirect occlusion/bounce split). Does **not** edit `crates/material/src/rock.wesl` or `crates/sky`.
- **Track 3 (`crates/sky` + atmosphere cloud shell):** Owns `crates/sky/src/*`, cloud-shell additions in `crates/lighting/src/atmosphere.*`, and sky-ray hook in `crates/trace/src/path.wesl`. Does **not** edit `lights.wesl` surface shading or `crates/material`.
- **Track 4 (`lab/rock-detail/`):** Completely isolated under `lab/rock-detail/` — zero conflict with any crate.
- **Barrier integrators (`terrain.wesl`, `terrain_material.wesl`, `trace_hit.wesl`, `apps/explorer`):** Only ONE agent edits the integration files at Barrier A, B, and C, running `./check.sh` and logging captures before fanning out the next wave.

---

## 7. Capture Log (1920×1080, M3 Max)

Every completed phase appends a measured row here. No row = phase not done.

| Date | Phase | View | GPU p50 / p99 / worst (ms) | Key passes (opaque / shadow / ao / sky) | Quiet allocs | Peak VRAM | `crates/trace` diff | Largest remaining tell |
|---|---|---|---|---|---|---|---|---|
| _pending_ | Phase 0 (baseline) | primary + holdout | — | — | — | — | — | Stationary wavy wallpaper strata, smooth dome silhouette, blobby mid-noise, airbrushed far peak, cool flat shadows |
| 2026-12-13 | Barrier B checkpoint — SSAO indirect-only terrain wiring (not phase completion; first clean run) | rock-sunset-cliff | 23.551 / 26.009 / 26.899 settled | 12.111 / 2.066 screen + 0.288 cascade / 0.496 trace + 0.562 upsample / 1.560 composite + 0.427 ambient (diagnostic p50) | 620 median, 725 worst | not measured; terrain mesh 25,164,636 B | not measured | Meshes do not consume GTAO yet; trace/reference integration and an SSAO on/off diff remain |
