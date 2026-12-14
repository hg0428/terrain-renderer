# Renderer — Plan and status

Status: **reset, 2026-12-11.** This follows [philosophy.md](philosophy.md). It is the plan and the only status register. The design of the core is in [foundations.md](foundations.md); "F§3" below means section 3 of that file.

Nothing in this plan is built unless §1 says so. Technical choices marked **(lab)** are directions to verify by experiment, not facts.

## 1. Where we are

**On screen today (`apps/explorer`, Metal on an M3 Max, the only machine tested):**
- A planet from orbit to about 10 m ground spacing: 17×17-vertex patches with smooth shape normals, with a height-and-slope preview or regional procedural limestone and layered snow. Level changes pop.
- One sun with cascaded shadows out to 1 km. Nothing beyond that is shadowed. Terrain outside the camera's view casts no shadow.
- A sky with a sun disc and aerial perspective. The current composite samples a sky table and an aerial volume. An atmosphere environment's ambient comes from that sky each frame: diffuse from an irradiance table, specular from band-2 SH (no sun disc, and no prefiltered reflection).
- The Säntis capture runs screen-space ambient occlusion, temporal antialiasing, bloom and tonemapping with fixed exposure.
- Terrain patches are frustum-culled on the GPU and drawn with one multi-draw per view. Occlusion culling is written but nothing uses it.
- A separate lit-mesh path (OpenPBR materials, motion vectors) that the planet view does not use.

**Measured 2026-12-11** at the snow slice's current view, 1920×1080 ([log](plans/snow-panorama.md#capture-log)):
- The default elevation-only check still uses a tan and green ramp. From a summit (the view the check now captures) it shows three ridge lines, then the data ends 20 km out. Nobody would take it for a photograph.
- **Summit, settled** measured 2.42 ms GPU and 2.44 ms CPU medians. A separate profiling run measured opaque terrain at 1.391 ms. Complete sibling reservations kept the summit return at 767–768 patches, up from a minimum of 31. Settled error is still 10.55 px against a 2 px target.
- **Summit replay** recorded 1,245/1,245 GPU frames. CPU and GPU p99 were 4.37 and 3.31 ms. Startup peaked at 36.96 and 51.11 ms respectively. The holdout also hit 42.13 ms recording on frame 72.
- **CPU preparation** during a 180° turn fell from 1.37–1.48 ms to 0.61–0.62 ms in two runs per build. Quiet allocations fell from 340 to 339. In a pre-change sample, 338 stacks passed through wgpu.

**Terrain surface, 2026-12-12.** [Producer and consumer API](../crates/terrain/README.md#shared-terrain-surface). Explorer accepts a static ground and snow bake. The cooker, bounds, CPU queries, opaque pass and shadow pass share displacement. All authored snow uses layered optics. The [alpine presets](../apps/explorer/README.md#alpine-captures) also enable filtered detail and a regional limestone substrate. The existing regional data is elevation-only. The [GPU slot pool and shared edge normals](../crates/terrain/README.md#resident-surface-pages) work with both asset versions. GPU generation of positions, larger independently sampled pages, live state and measured subgrid snow coverage remain open.

**Snow shadow, 2026-12-13.** The close-up's diagonal bands came from screen-space occlusion. The corrected half-resolution trace and reconstruction take 0.37 and 0.38 ms median on M3 Max at 1080p. The [slab experiment](../lab/snow-validation/README.md#does-the-local-slab-reproduce-grazing-illumination-and-shadow-spread) now measures how much light travels across a shadow boundary. It runs offline.

**Drift penumbra, 2026-12-13.** The raw sunlight mask also showed a jagged cast edge. Surface shadows now fit the receiver plane over a bounded radial filter, using blocker separation and disc angle. Fog shares the cascades with a cheaper volume lookup. [Matched captures](plans/snow-panorama.md#capture-log) show less serration at the bottom of the drift. A small notch remains on the right, even at 1.997 px drawn error. The close-up measured 11.82 ms median GPU and 14.24 ms p99 on M3 Max at 1080p.

**Snow detail, 2026-12-13.** [Full snow plan](plans/snow-panorama.md#snow-across-scales-2026-12-13), [powder texture review and controlled captures](plans/snow-panorama.md#powder-texture-review), [paired reproduction targets 09 and 12](plans/snow-panorama.md#paired-reproduction-targets-09-and-12), [sandbox experiments from grains to mountains](plans/snow-panorama.md#sandbox-plan-from-grains-to-mountains), [implementation sequence and acceptance criteria](plans/snow-panorama.md#snow-implementation-sequence) and [reproduction](../apps/explorer/README.md#säntis-snow-detail). The Säntis drift has filtered powder relief and skylight follows the snow normal. The 1080p M3 Max close-up settled at 14.85 ms GPU median and 15.64 ms p99. The 6.16 px terrain error remains open. The standard holdout passed in the subsequent occlusion run. Verify the same budget under motion on authored snow.

**Snow transport, 2026-12-13.** Shared snow evaluation filters procedural slopes for the diffuse volume and keeps full resolved slopes for the ice interface. [Powder captures and calibration](plans/snow-panorama.md#transport-filtered-powder-relief) record the 09 and 12 results. The [grain-first experiment](plans/snow-panorama.md#grain-first-powder-material) separates microscopic brightness from surface relief. The [first Explorer implementation](plans/snow-panorama.md#grain-response-in-explorer) replaces deposition wrinkles with footprint-filtered variation of direct scattered light. Grain-scale radiance variation, crystal glints and spatial transport at shadow edges remain open.

**Authored ledge, 2026-12-12.** [Commands](../apps/explorer/README.md#limestone-ledge-and-ridge) and [capture evidence](plans/snow-panorama.md#capture-log). A local limestone overlay feeds both snow transport and the terrain cooker. With 8-quad grids and a 48 MiB mesh pool this ledge returns at 1.994 px. The standard summit and fast camera motion still miss the target.

**Terrain lab, 2026-12-12.** The [precision study](../lab/precision-spike/README.md#terrain-placement-and-shared-edges) reproduced cracks with independently rounded patch origins and demonstrated a shared grid with zero paired edge disagreements on Metal. Explorer still calculates exact grid positions on the CPU. The tangent cube projection stays.

**Geometry lab, 2026-12-12.** Keep hardware indexing available. The [grid trial](../lab/precision-spike/README.md#indexed-geometry-and-packed-shading-frames) measured 0.357–0.370 ms for a shared template with address arithmetic and 0.523–0.573 ms for packed unindexed corners at 1.18M triangles on M3 Max. The 24-byte vertex passed a synthetic shading probe. Explorer still uses its existing layouts.

**Worth keeping:** the `gpu` wrapper, the precision maths, the render graph's resource and load/store handling, the feature and frame loop, the OpenPBR layer maths, the explicit-derivative material inputs, physical units and pre-exposure, cascade snapping, the atmosphere and sky tables, the capture tooling.

**Being replaced:** forward opaque shading, the terrain data path, per-feature instance tables, bind groups split by owning crate, phase-only pass ordering, the single uber-shader, the hand-written Rust twins of shaders.

**Not started:** everything else in §7.

## 2. How this plan works

1. **Foundations are designed once, from what the scenes need** ([foundations.md](foundations.md)). §4 lists the parts and when each is built.
2. **Slices.** Each slice ends with a scene of the same kind as its reference photographs that is hard to tell from them, in the explorer at 1920×1080 and at least 40 fps (25 ms) on the M3 Max, stable in motion (§6). The photographs are not copied; they are what we compare against to see what is missing.
3. **Each part is built in the slice that first needs it,** with that slice's scene as its first user. Slice 1 carries most of them on purpose, so later slices build on the right structure.
4. **Every step moves the picture or a measured number.**
5. **Budgets.** Every pass has a time line in the 25 ms frame (§8). A technique that can't fit its line loses to its fallback.
6. **Technique detail** for systems not yet built is in the sketches under `docs/design/`: [lighting and media](design/lighting-and-media.md), [water](design/water.md), [lens and post](design/post.md), [terrain and content](design/terrain-and-content.md), [level of detail](design/lod-and-detail.md), [materials](design/materials.md).

## 3. Stage 0: clear the ground

The delete lists were approved on 2026-12-11.

| # | Task | Status |
|---|---|---|
| 0.1 | Checkpoint | **Owner's call.** Nothing is committed. A snapshot of the whole working tree from before the cuts is at the git ref `refs/backup/pre-reset-2026-12-11` (on no branch; `git show` or `git checkout <ref> -- <path>` restores anything). |
| 0.2 | One set of rules | **Active.** `CLAUDE.md` (and `AGENTS.md`, which points to it) now gives every session and subagent the same rules. Sessions already running were started under the old ones and were still editing `crates/sky`, `cull`, `mesh` and the explorer on 2026-12-11; telling them to re-read the rules is the owner's call. |
| 0.3 | Cut documents | **Done.** Deleted `plan-gaps/`, `docs/plans/opaque-frame-core.md`, `docs/design/system.md`, `core-model.md`, `opaque-adjacent-interfaces.md`. Decisions 0002, 0003, 0005, 0006 and 0008 to 0012 were retired, with what was still true moved into the READMEs of `gpu`, `graph`, `render-core`, `shaders`, `material`, `lighting` and `cull`. `design/lod-and-detail.md` and `design/materials.md` are one-page sketches. `architecture.md` and `README.md` are rewritten. Kept: decisions 0001, 0004, 0007. Left: about 170 code comments still cite retired decision numbers. |
| 0.4 | Cut tests | **Done for now.** Deleted the three allocation-equality tests (`gpu`, `graph`, `render-core`); the explorer's capture report now gives heap allocations per quiet frame. Deleted the `precision` CPU benchmark. Kept two benchmarks because open questions read them: `gpu` (table rebuild cost, 4.8) and `conformance` (per-vertex position cost, 4.1). No mutation-check gate existed as a file, so there was nothing to delete; it is a rule in the philosophy. **Still to delete when the path tracer lands (4.6):** the GPU-against-Rust-twin tests in `tools/conformance` and `crates/shaders/tests`, with the twins. |
| 0.5 | Slice plan | **Done.** [plans/snow-panorama.md](plans/snow-panorama.md) is rewritten against §4 and §5. |
| 0.6 | A check that runs | **Done.** On 2026-12-11 `./check.sh` passed layering, tests, fixtures, summit at three mesh budgets, holdout and photo comparison. It gates sample completeness, return and recovery stability, default summit detail regression and a 25 ms GPU median. Summit startup still reached 51.11 ms GPU. No CI service runs it. |

## 4. Core parts

The design, with its reasons, is in [foundations.md](foundations.md). This table says what each part fixes and when it is built. Ids in "Fixes" are from §7.

| # | Part | Design | Fixes | First built in | Done when |
|---|---|---|---|---|---|
| 4.1 | One GPU scene: geometry kinds, vertex storage, instances, culling | F§3 | A1, C1, P1, E3, X11, X12, D22 | Slice 1 step 4 | Terrain and meshes both draw through it; no feature has its own instance buffer |
| 4.2 | Terrain in GPU pages; one streaming policy | F§4 | T1–T4, D11, X13, G11 (format) | Slice 1 step 4 | Smooth shaded terrain with no pops or seams on the camera path; streaming frames stay inside the frame budget |
| 4.3 | Visibility buffer, resolve, surface buffer | F§2 | A7, E1, D2, D3 (room), X20 | Slice 1 step 5 | Terrain and the fixture meshes shade through the resolve, at or below the forward path's measured cost |
| 4.4 | Temporal core and upscaling | F§7 | A6, X17 | Slice 1 step 6 | No shimmer on ridgelines on the camera path; frame time below the pre-step figure |
| 4.5 | One tracing interface | F§5 | S5, G2, G6, L2 | Slice 1 step 7 (heightfield); ray query when its lab result allows | Ridge shadows and valley sky occlusion at any distance |
| 4.6 | Path tracer on the shared code | F§5, F§11 | S2, S3, S4, X14 | Slice 1 step 8 | Its image of the same view sits beside the real-time one in the capture report, with their difference; twin tests deleted |
| 4.7 | Light and air as frame inputs | F§6 | S6, A2, L1–L4, G1–G4, X9, X16 | Each row in the slice that first needs it (§5) | Each is in its slice, inside its budget |
| 4.8 | Shading models, material storage, response entry points | F§8 | E1, M1–M4, X10, X15 | Slice 1 step 9 | Snow and rock are terrain-model materials; a plain material costs measurably less than a coated one |
| 4.9 | Registries, bind groups by lifetime, passes ordered by data, pipelines ahead of time | F§9, F§16 | A2–A4, E4, E5, O6, X1, X5–X7, X18 | Slice 1 steps 4, 5 and 12 | Sky, transparent and overlay passes merge; zero pipelines created after warm-up |
| 4.10 | Evidence tooling | F§11 | D10, D12, D13, D19, X2, X8, O2, O8 | Slice 1 steps 1 and 12 | Per-pass times and streaming measures are in every capture report; each capture is scored against the slice's list of what makes its photograph read as real |
| 4.11 | Assets and formats | F§3, F§4 | E3, M2, X19, D20, G13 | Slice 2 | A cooked glTF scene draws through clusters |
| 4.12 | What a game touches | F§12, F§16 | D1, D4–D9, D14, D18, X3 | Game prototype | The game developer's first scene runs |

## 5. Slices

Order is a recommendation. Every photograph in `reference-images/` belongs to a slice. A slice builds a scene of that kind; the place, viewpoint and composition are ours to choose.

| # | Slice (photographs) | Core parts first needed (§4) | New features |
|---|---|---|---|
| 1 | **Snow panorama** (`snow-covered-alpine-ridge-panorama`) | 4.1 to 4.6, 4.8 to 4.10; from 4.7: sun, sky, far shadows, ambient occlusion | Wide-area elevation and snow data; auto-exposure, bloom, display transform |
| 2 | **Forest ridges** (`autumn-forest-ridges-at-sunset`, `misty-autumn-ridges-under-orange-sky`) | 4.11 assets and clusters; from 4.7: volumetrics, cached shadows; the indirect-light bake-off | Forest aggregate, impostors, trees with wind; cached foliage shadows; height fog; first cloud layer |
| 3 | **Valley light** (`sunbeams-over-green-mountain-valley`, `gravel-trail-through-ridgeline-meadow`) | From 4.7: clouds, shafts | Cloud shell and cloud shadows; light shafts; road mask; grass; aperture spikes in bloom |
| 4 | **Meadow and cliffs** (`alpine-wildflower-meadow-and-snowy-peak`, `sunlit-alpine-cliffs-and-wildflowers`) | 4.2 cliff tiles | GPU-generated ground cover and flowers; cliff skin tiles; depth of field |
| 5 | **Water** (`clear-mountain-lake-with-rocky-shallows`, `reflective-alpine-pool-beneath-cloudy-peaks`, `alpine-waterfall-and-wildflower-stream`, `forested-coastal-cliffs-and-village`, `dynamic-fog-rising-over-rocky-water`) | 4.5 reflections; transparent pass (4.3); from 4.7: volumetrics | Lakes, streams and ocean as one water system; caustics; waterfall; marched mist; transparency; village content |
| 6 | **Forest interior** (`forest-sunbeams-and-fern-understory`, `forest-floor-mushrooms-and-moss`) | 4.5 ray query; from 4.7: indirect light in full | Coloured bounce light; subsurface scattering; leaf translucency; ferns; macro detail with virtual geometry |
| 7 | **Night street** (`wet-stone-alley-at-night`) | From 4.7: local lights | Clustered and stochastic local lights; wet film and puddles; emissives; traced reflections |

**The game prototype** runs alongside. It needs slices 1 and 2, the embedding API, skinned characters driven by outside poses, and terrain queries for gameplay. Its date is set by when the game developer is ready, and its needs jump the queue when that date is known.

## 6. What "done" means for a slice

- **The blind test.** The capture is shown among real photographs of similar scenes to someone who has seen none of them. The slice is done when they can't reliably pick ours. Picks and explanations are recorded apart: a pick that repeats is a tell that stays open, even when nobody can say what it is (R12). The owner is the final judge.
- The test covers a second view and sun angle that were never tuned, and clips of a slow pan and a turn at playback speed, not only the still.
- Between owner reviews, a fresh reviewer with no knowledge of the project does the same test and must give reasons. This is a stand-in, not the test. Each reason it gives goes on the slice's list.
- The slice file lists what makes its photograph read as real, element by element. Every capture is scored against that list, and the log names the largest thing that still gives ours away.
- The scene is not a copy: the place, viewpoint and light are ours. A pixel difference against the photograph means nothing. Where an element can be measured in both images (how contrast falls with distance, shadowed snow against sunlit snow, how much detail there is at each scale), it is measured.
- The same view is compared against the path tracer (4.6), pixel against pixel, with a perceptual difference measure.
- 1920×1080 output at 40 fps or better on the M3 Max, with p50, p99 and worst frame recorded along a camera path.
- The camera path shows no popping, shimmer or missing data.
- No pipeline is created after warm-up. Memory stays inside its budgets. Streaming frames stay inside the frame budget.
- The capture records the quality settings and the internal render size.
- The status in §7 is updated the same day.

## 7. Register: every known problem and where it is handled

Status: **open** (not started), **active**, **done**, **deferred** (with the reason). "Handled by" names a core part in §4, a slice in §5, or a step of [slice 1](plans/snow-panorama.md). Four audits on 2026-12-11 compared the deleted plans, design documents, retired decisions, research notes and the original review against this register; everything they found missing is now a row below or a line in a sketch.

### From the 2026-12-11 review

| Id | Problem | Handled by | Status |
|---|---|---|---|
| S1 | "Freeze" and "zero retrofits" language; contracts fixed before use | Philosophy §3, §10; `CLAUDE.md` | done |
| S2 | No real ground truth; tests compare a shader with its own twin | 4.6 | active: `crates/trace` path tracer on the shared surface, material and atmosphere functions, run with `explorer --path-trace`; first converged reference of the Säntis closeup on 2026-12-13; its sky term checked against a direct integral the same day. Twins not yet deleted |
| S3 | About 3,500 lines of hand-kept Rust twins | 4.6 | open |
| S4 | Bevy used as the quality yardstick | 4.6 | open |
| S5 | Ray tracing treated as an extra; absent from the GPU wrapper | 4.5, 4.9 | active: in the `gpu` wrapper (BLAS/TLAS, ray-query bindings) and used by the reference path tracer (`crates/trace`) since 2026-12-13; BLAS and TLAS must be built in separate submissions on Metal (gpu README) |
| S6 | Lighting architecture undecided | 4.7; [sketch](design/lighting-and-media.md) | open |
| A1 | No global GPU scene | 4.1 | open |
| A2 | Bind groups split by owning crate; lighting's group becoming a catch-all | 4.9 | open |
| A3 | GPU-written textures barred from the bindless table; any texture change rebuilds the whole table | 4.2 keeps streamed and generated data in page pools. The rebuild cost for asset textures is a lab question (§9) | open |
| A4 | Graph runs in declaration order inside closed phases | 4.9 | open |
| A5 | Many views multiply every pass and every full-size target; view set-up scans are quadratic in views | With the first many-view user | deferred: the game is the driver. Targets declared per pass (F§2) keep room |
| A6 | "Stable without history" rule blocks modern techniques | 4.4; philosophy §4 | active: Halton jitter (`render-core`) and `post::Taa` (YCoCg variance clip, Catmull-Rom, exposure rescale) live in Explorer; upscaling and stable-id rejection remain open |
| A7 | No surface buffer for screen-space passes | 4.3 | open |
| T1 | Terrain positions are generated on the CPU | 4.1, 4.2 | Active. GPU cuts can outgrow the CPU staging cache. Both raster passes use indexed storage pages. Compact grid points cost 20 B or 36 B with snow, plus 256 B per 16-quad patch for shared normals. The surface probe recovered from 644 to 767 patches minimum on return at 24 MiB. Independent sampling and GPU reconstruction remain open. |
| T2 | Shape normals on terrain | 4.2 | Active. Displaced-grid normals and shared edge values replace per-triangle normals. Review moving LOD transitions, sharp breaks and detail below the grid spacing. |
| T3 | No morphing, horizon culling or filtered terrain material pages. Shadows replay the camera's cut. | 4.2, 4.3, 4.8 | active. Static surface pages drive displacement and the regional limestone and snow shaders. Coverage still uses an estimated pocket depth. Terrain writes camera and body motion. Changes to the surface itself need R3. |
| T4 | Terrain path cannot host GPU refinement | 4.2 | open. [Lab](../lab/terrain-refinement/README.md), 2026-12-13: a statistical GPU refiner validated against held-out 2 m swissALTI3D matches amplitude, slope tail and aggregation but looks wrong (speckle, no landform structure) and is further from the survey than plain interpolation in the path-traced closeup. Real 2 m data gains little at the 1792-patch budget (drawn error 6.16 to 9.71 px). A structure-following refiner is unanswered. Real 2 m data over the whole view does help: swissALTI3D at 8 m over 8.8–10.0° E, 46.6–47.4° N cooked to level 16 (`saentis-view.f32`, 767,990 tiles, 4.23 GiB) gives crisp far ridges in both Säntis views, at the cost of drawn error at the scene budgets (closeup 6.16 to 12.33 px at 1,792 patches; winter 1.99 to 6.88 px at 3,584) |
| E1 | One uber-shader; view-only terms recomputed per light; no depth-first pass | 4.3, 4.8 | open |
| E2 | Cost of sky and aerial perspective | 4.7 | active. The composite reads tables and directly marches the grazing band for correctness; that raises its cost. The full-screen copy remains. |
| E3 | Fat vertex, instance, material and light records | 4.1, 4.11 | 24-byte mesh vertices passed a synthetic probe. Material fixtures, the other records and integration remain open. |
| E4 | GPU wrapper lacks compressed formats, stencil, depth bias | 4.9, by first use | open |
| E5 | No pipeline prewarm; creation is synchronous | 4.9 | open |
| E6 | Summit replay medians rose when terrain moved to indexed GPU pages. GPU p50 was 2.82 ms (step 4 baseline) and 2.81 ms (static surface probe) before, and 4.49 ms (indexed pages with the snow probe) and 4.86 ms (indexed elevation baseline) after. These are full replays of about 1,200 frames with turns and streaming, on the M3 Max at 1080p with a 24 MiB pool (slice log, 2026-12-12). CPU medians sit within 0.03 ms of GPU medians, so the CPU is waiting on the GPU. Opaque terrain per pass was 1.55 ms before and 2.17 to 2.35 ms after, but from runs with different settings. A like-for-like settled comparison has not been made and no cause is written down | Slice 1 step 4 | open |
| P1 | 64-bit position maths per vertex in every pass | 4.1 | open |
| C1 | Culling tests every item against every view, loose spheres, no mesh level of detail | 4.1 | active. Hi-Z and the two-phase culler have GPU tests. Explorer does not use occlusion. See R8. |
| L1 | Directional lights only; no spot or area lights | 4.7; slice 7 | open |
| L2 | Far terrain shadows | 4.5 | measured 2026-12-13. Past the cascades a sun horizon map built for the current sun direction shades terrain: one level of a 5-level, 4 m–64 m map is rastered from the drawn cut and swept each frame, 0.2–0.5 ms raster plus 0.34–0.54 ms sweep (M3 Max, 1920×1080, under heavy load). Against the path tracer's direct sun, pixels off by more than 0.15: Säntis closeup far band 2.46% → 0.51%; whole image closeup 0.37% → 0.12%, winter 0.55% → 0.08%, Rosengarten summit panorama with the default 1 km cascades 7.29% → 0.02%. The screen-space shadow no longer extends its clear distance through steps inside the terrain, which reduced the closeup mound notch but did not remove it (notch box mean error +0.0099 → +0.0022; the owner still sees a corner where a soft upper edge meets a hard lower one), and it skips pixels the map shades alone (winter view 1.1 → 0.07–0.3 ms). In that corner the cascades, the map and the screen shadow all call the receiver lit where the path tracer darkens it, at the terminator; a finer map (10 levels from 0.125 m), a one-texel cascade penumbra floor, a darker-of rule and no grazing normal offset each moved it only a little. With sun shadowing off, the sun term there already fades softly (the smooth normal turning from the sun), so the soft edge is that fade showing through where every raster source ignores the mound's own cast shadow: the map's half-quad reach, the cascades' normal offset and the screen shadow's tangent-plane guard all discard near self-occluders by design. A straight line across lit snow there comes from the screen shadow, not the sun term. Next: decide how near self-occlusion is told from own-facet noise, against the tracer's terminator offset. Open: the map sees only the drawn cut and the first camera; disc penumbrae in the cascades still saturate at three texels |
| L3 | Ambient occlusion | 4.7, slice 1 step 6 | Active. The screen-space pass measures blocked arcs relative to each slope, aligns depth taps in both passes, and publishes separate indirect visibility in the depth-helper phase. Raster terrain consumes it as indirect-only, with a white 1×1 fallback when no pass publishes it; the GPU plane-and-ledge test guards both the stripe regression and direct-light separation. Meshes do not consume the texture yet, and reference/quality validation remains open. |
| L4 | Ambient light not connected to the sky | 4.7; slice 1 step 11 | active: an atmosphere environment's diffuse reads a per-frame irradiance table (the SH gave upward ground 9% too much, fixed 2026-12-13), specular reads band-2 SH. There is no prefiltered sky probe. The explorer's ×1.35 on alpine scenes' sky light had no physical basis and was removed the same day. Snow shadows are now darker than the path-traced reference (capture log) |
| M1 | Subsurface, transmission and environment layers unreachable from material parameters | 4.8 | open |
| M2 | Four texture slots, one UV set, no occlusion or height input, arbitrary tangent frame | 4.8, 4.11 | open |
| M3 | No alpha test | 4.3, 4.11; slice 2 | open |
| M4 | Custom shading models and registration not built | 4.8 | open |
| O1 | Metal on one machine only; Windows and other GPUs untested | When a second machine runs `./check.sh` | open |
| O2 | No CI | 4.10 | active: `./check.sh` exists; no service runs it |
| O3 | No fallback for hardware without bindless | | deferred: no user needs it |
| O4 | Recording is single-threaded | F§10 | deferred: recording is 0.4 to 0.5 ms settled (measured 2026-12-11) |
| O5 | Several sessions editing under different rules; uncommitted work | 0.1, 0.2; `CLAUDE.md` | active: shared rules exist; the checkpoint commit is the owner's |
| O6 | Texture streaming would rebuild the table every frame | 4.9; lab in §9 | open |
| O7 | Stale and contradictory documents and comments | 0.3 | active: documents cut and rewritten; about 170 code comments still cite retired decision numbers, and `mesh/lib.rs` and `lighting/lib.rs` headers are stale |
| O8 | Quiet-frame heap activity | 4.10, slice 1 step 3 | Measured. Removed the terrain shadow list copy. 339 remain, primarily in the backend. Recheck after pass consolidation. |
| O9 | Startup and streaming hitches | 4.2, slice 1 steps 3 and 4 | Partial. The CPU spike on frame 3 is the in-flight wait for frame 1. No mesh staging on frame 1. Isolate first submission work on Metal and the intermittent holdout recording spike. |
| O10 | Tile-key hashing dominated the old profile | Slice 1 step 3 | Faster hashing and fewer lookups in selection, stitching, page pinning and upload. Turn preparation measured 0.61–0.62 ms. |
| O11 | Explorer integration for offline snow and procedural materials | Slice 1 steps 4 and 9 | Integrated 2026-12-12. [Explorer captures](plans/snow-panorama.md#capture-log) use a snow-cook bake. Every authored column uses layered optics. The regional presets also enable limestone and snow detail. Coverage filtering and scene quality remain open under T3. |
| O12 | Rule breaks in new work (found 2026-12-12): `./check.sh` stops at the layer check because `crates/snow` has no level; about 30 new tests in `material` and `snow` state no purpose; about 1,360 lines of Rust copies of the snow, rock and noise shader maths used only by tests; two `unsafe` blocks in `snow_cook.rs` with no soundness note; `lab/valley-fog` and `lab/snow-validation` have no README with a question and answer; `cull` reformatted unasked; two new documents (`docs/research/alpine-validation-report.md`, `docs/design/heightfield-tracing.md`) await the owner's approval; the two terrain render tests can collide on a temporary folder name and fail | The sessions that wrote them; `CLAUDE.md` | open |

### Found by the 2026-12-11 audits: frame and product surface

| Id | Item | Handled by | Status |
|---|---|---|---|
| D1 | The game's interface needs a place to draw: after the display transform, inside the view's viewport | 4.12; F§2 overlay pass | open |
| D2 | Debug views and toggles (level of detail, residency, overdraw, light count, forced level, material override, single feature off) | 4.3; slice 1 step 5 | open |
| D3 | Decals as material changes before lighting, on terrain and meshes, with per-tile lists | F§2; slice 5, sooner if the game needs them | open |
| D4 | Transparency: sorted per instance, a bounded order-independent upgrade, no depth or motion writes, a copy of opaque colour for refraction | F§2; slice 5; [sketch](design/water.md) | open |
| D5 | Picking and identity values for tools | 4.12 | open |
| D6 | Host lifecycle: resize, suspend and resume, display and HDR change | 4.12 | open |
| D7 | Quality settings changed at run time without a hitch; a cap and a start-up report on shader variants | F§8, F§9; with the first second preset (slice 2) | open |
| D8 | Only a perspective projection exists | 4.12; with the first view that needs another | open |
| D9 | Device loss is reported, and recovery drops all GPU state; never tested mid-flight | 4.12 | open |
| D10 | Failure checks: budgets cut to half and a quarter, delayed and failed page requests in a cold flight, forced device loss, a run with panics set to abort, two renderers in one process, no threads started | 4.10; first two in slice 1 step 12, the rest with the game prototype | open |
| D11 | One streaming policy and its measures: priority, hysteresis, prediction, request-to-resident time, time to full detail after a jump, eviction churn, triangles at the coarsest level | 4.2; F§4 | open |
| D12 | Hitch measures: cold and warm 99th percentile, time to first usable image; input-to-present latency and frame pacing | 4.10; latency with the game prototype (needs a windowed path) | open |
| D13 | The frame report doesn't say what was degraded or why | 4.10; slice 1 step 12 | open |
| D14 | Animation beyond skinning: morph targets, attachments, far crowds, a host-writable pose buffer, tick rate by on-screen size | 4.12 | open |
| D15 | Provider rules: regenerate instead of store, only edits persist, placeholder detail is labelled | [sketch](design/terrain-and-content.md); slice 2 | open |
| D16 | Iteration time as a budget: shader reload without restart, provider reload, cook time; a hook for an outside profiler | Shader reload in slice 1 step 5; cook time measured in step 10; profiler hook with the game prototype | open |
| D17 | Third-party notices must ship with games; each port adds its notice. The erosion filter in the research notes is MPL-2.0: reimplement it, don't port it | `THIRD_PARTY.md`, in the same change as the port | active |
| D18 | Documented public interface, examples, clear errors; stability labels and versioning | 4.12 for the first three; versioning at first publication | deferred: unpublished |
| D19 | Perceptual difference measure (FLIP) for comparing a capture with the path tracer's image of the same view, where a pixel comparison is fair. Against a photograph the comparison is by element and by blind test (§6). Adapter and driver recorded with each capture | 4.10; slice 1 steps 1 and 8 | open |
| D20 | Import fixtures (glTF sample assets and validator) and reference data sets | 4.11 | open |
| D21 | Terrain-to-object blending; persistent tracks in snow, sand and mud; a wind interaction field | Slice 4 for blending and wind; tracks with the game prototype | open |
| D22 | Shader record layouts are hand-kept copies checked by total size only | 4.1; F§3 | open |
| D23 | Move capture bookkeeping and terrain validation out of Explorer's `main.rs` | 4.10, slice 1 step 1 | done in `apps/explorer/src/capture.rs`. Timing issues tracked in R2. |
| D24 | Cooking is single-threaded and split across Python and Rust with outside tools; the cook report should show which regions must load together | Slice 1 step 10 | open |
| D25 | At most four atmospheres and one per view; sky is three-colour, not spectral | | deferred: no photograph has two atmospheres or needs spectral output |
| D26 | wgpu upgrades go through `gpu` first, pinned version | Rule in [architecture.md](architecture.md) | done |
| D27 | GPU generation must be time-sliced inside the frame: there is one queue and no async compute | F§2 generate pass; slice 1 step 4 | open |
| D28 | Cube-to-sphere mapping not chosen | Lab (§9) | open |
| D29 | OpenPBR example materials, and the lookup tables the shaders use, as a regression set against the path tracer | 4.6, 4.8; slice 2 | open |
| D30 | Draw the old representation until a replacement's pipeline is ready; record pipeline misses and skipped refinements apart | 4.9, 4.10 | open |
| D31 | Game queries must match the finest terrain level whatever is drawn; water height needs the inverse of wave displacement; wind and wave noise need a CPU copy for gameplay (a twin with a real user) | 4.12; [sketch](design/water.md) | open |
| D32 | "Cost follows change and visibility, not scene size" has never been measured: a million idle instances in a settled frame | 4.1; measured when the scene lands (slice 1 step 4) | open |
| D33 | The working colour space is assumed, not defined in one place; the default display transform is a neutral product-colour curve, not a camera response; nothing checks that a colour map is in an sRGB format | F§15; F§8; slice 1 step 11 | open |
| D34 | The explorer's fixtures bypass `mesh` and `material`, so those crates have only tests as users; there is no texture or mesh import | 4.1, 4.11; slice 1 step 5 for fixtures, slice 2 for import | open |

### Found by the 2026-12-11 audits: GPU layer and efficiency

| Id | Item | Handled by | Status |
|---|---|---|---|
| X1 | Every buffer and texture creation blocks twice on an error check; shader creation blocks on compile messages | 4.9; slice 1 step 4 | open |
| X2 | Per-pass GPU times need one submission per pass on Metal; wgpu's pass timestamps there are untrustworthy | 4.10; lab (§9) | active: `--pass-times` in the explorer uses the one-submission mode |
| X3 | Readback is blocking only | 4.12 (queries) | open |
| X4 | Four fixed blend modes; no dual-source blending, no separate alpha factors, colour write mask always on | 4.9; slice 5 | open |
| X5 | Not in the wrapper: occlusion queries, variable-rate shading, sparse textures, dynamic offsets, more present modes; `set_pipeline` rebinds group 0 every call | Rebinding in slice 1 step 4; the rest by first use | deferred: no user yet |
| X6 | When a pool grows, every binding set that names it must be rebuilt by its owner | 4.9 | open |
| X7 | Graph: reuse only on an exact descriptor match, textures created with every declared usage, no per-mip lifetimes, the whole frame structure hashed each frame, linear scans | 4.9; slice 1 step 5 | open |
| X8 | Some allocations are missing from the memory report | 4.10; slice 1 step 12 | open |
| X9 | Shadows: every cascade redrawn every frame, a 64 MiB atlas, no contact shadows, no soft-shadow widening, back-face casters | 4.7; cached and virtual shadow maps in slice 2, contact shadows in slice 4 | Active since 2026-12-13: cached virtual shadow maps (`explorer --vsm`), terrain and mesh casters, PCSS widening, within 0.11% of the path tracer on eight views. Opt-in: cascades, the horizon map and the screen shadow are still the default and not removed. Lookups cost about 6 ms at the summit view; not yet optimised. |
| X10 | Shader waste: the same fit evaluated twice, the whole surface struct copied per light, two `asin` per pixel for sun transmittance, repeated normalisation | 4.8; slice 1 step 9, judged by per-pass time | open |
| X11 | Culling internals: no small-instance test, 176-byte records loaded per item and view, empty batches take a draw, draw order varies by frame | 4.1 | open |
| X12 | The mesh vertex arena is first-fit and never merges free blocks | 4.1 (one vertex pool) | open |
| X13 | Terrain CPU selection and cache scans | Slice 1 step 3, then 4.2 | Partial. Page counts and deepest mesh level no longer walk the caches. One eviction scan per mesh upload batch. CPU eviction still scans per displaced page. Selection still uses sets and heaps. |
| X14 | Known errors in the layer maths: about 26% energy lost at zero specular weight, anisotropic compensation off by up to 5% over and a third under, thin film treats RGB as XYZ, transmission reflects nothing, one function duplicated between two shader files | 4.6 shows them, 4.8 fixes them; transmission in slice 5 | open |
| X15 | Snow response across scales | Slice 1 step 9 | Active. Grain radius, layer normals, interface reflection, forward scattering and filtered powder variance are in use. Direct and sky illumination use distinct normal handling. The terrain sparkle, wrap and local bounce approximations still need energy, motion and reference checks. Since 2026-12-13 those checks are snow sequence A and H. |
| X16 | Sky capture and cube bakes are not spread over frames; no specular sky probe | 4.7; slice 1 step 11 | open |
| X17 | Histories must be rescaled when exposure changes; culling planes must widen under jitter | 4.4; F§7, F§3 | open |
| X18 | Shader composition costs 10 to 40 ms on the calling thread and is cached only in memory | 4.9; slice 1 step 12 | open |
| X19 | Fifteen vertex formats; quantised vertices need more | 4.9, 4.11 | open |
| X20 | The explorer's fixture scene uses its own feature and shader, apart from the mesh path | 4.3; slice 1 step 5 | open |
| X21 | The frame waits on the GPU by blocking; locks on hot paths in handle checks and memory accounting | Slice 1 step 3, if the profile shows them | open |
| X22 | Multisample anti-aliasing | F§2 | done: rejected; edges rely on temporal resolve |
| X23 | A second GPU queue and async compute | | deferred: wgpu has one queue; generation is time-sliced (D27) |
| X24 | No colour grading or sharpening | Slice 1 step 11 | active: `post::Bloom` (4-mip Jimenez pyramid) and `post::Display::photographic()` (ACES, CAS sharpening, contrast/saturation) live in Explorer |
| X25 | Parallax-offset surfaces need a forward-only raster class | | deferred: no slice needs it |
| X26 | The M3 has no draw-count indirect call (confirmed 2026-12-11) | F§3 draw lists | open |
| X28 | Ray query through wgpu 31: an intermittent image where every ray misses with no error; no in-place update of a bottom-level structure; float positions only | F§5: detect and fall back; deforming geometry stays out of the traced set; report upstream | open |
| X29 | Only 29 buffers per shader stage on the M3, acceleration structures included | F§9: scene tables share a few large buffers | open |
| X27 | The deterministic culling mode (serial compaction, terrain refuses it) | 4.1 | open: removed with the culling rewrite; reproducible captures (F§7) replace it |
| X30 | Snow and forest beyond the snow-cook patch come from shader estimates with fixed Alpine elevations (snow line 400–650 m, forest 380–1,920 m), and snow coverage follows the drawn cut's slope (found 2026-12-13) | Slice 1 step 9, [snow sequence C to E](plans/snow-panorama.md#snow-implementation-sequence); climate from planet-core | in progress: snow on assets baked with `--coarse` comes from the climate cook (2026-12-13, capture log); unauthored terrain and forest still use the shader estimates |
| X31 | Snow surface texture comes from isotropic noise bands lit by the sun (the plaster look); the state has no wind, age or grain shape to condition surface forms; grain brightness statistics and glints are not measured (review 2026-12-13) | Slice 1 parts 6, 7 and 9, [steps A2 and H](plans/snow-panorama.md#snow-implementation-sequence) | in progress: per-term linear captures in the explorer (`--linear`, `--hide-light-terms`); the `micro_sky` term that put snow relief into the terrain fill is removed; grain-resolved reference built: [`lab/snow-grains`](../lab/snow-grains/README.md), 2026-12-13. Packed explicit grains put the median reflected photon 2.4–3.9× further from a beam than the production continuum (green r50 10.9, 8.2, 6.5 mm against 4.4, 3.0, 1.7 mm at cosines 1, 0.5, 0.15); non-specular pixel CV follows 1/√N for N ≥ 4 with CV·√N of 0.04–0.14 for spheres; sun glints at the real sun size are rare (about 1e-4 of 0.02 mm pixels above 5×). Open: diffraction and the production extinction 1.5 c/r are not testable by a geometric-optics tracer. Reading (2026-12-13): 1.5 c/r is the extinction with diffraction (efficiency 2); the tracer's 0.75 c/r is without it. Diffraction is a forward spike, so with it g = (1 + g_G)/2 ≈ 0.86–0.89 (Libois et al. 2013), not the 0.75 production pairs with 1.5 c/r. That makes production μs′ about 2× too large, which explains most of the 2.4–3.9× transport gap; changing it is not done. The surface-form generator in `material::snow` now replaces the noise bands (forms set by `--snow-form` until the cook writes them) |

### Second review, 2026-12-11

These are open findings and proposed acceptance checks. The [summit log](plans/snow-panorama.md#capture-log) records the runs. R1–R3 have reproductions. The rest are design or source findings.

**Recommended order within slice 1**

1. Put the return turn and frame-indexed timings into Explorer first (R1–R3). Measure the page design against that replay at the three mesh budgets before tuning steady-state selection.
2. Bring a small patch of step 9 forward to the first terrain pages. Use a wind-loaded lip above exposed rock. Have the same snow depth affect the silhouette, normals, coverage and cast shadow. At 1080p and 50° vertical field of view, a 2 m span parallel to the image plane at 100 m covers about 23 pixels. Source elevation alone cannot supply the foreground. Review it in grazing light through a level change.
3. Use that patch and a coated mesh together to choose the opaque path. Benchmark the whole lit frame with motion, shadows, indirect inputs and history enabled as they land. Keep the common surface evaluation usable from either forward or visibility shading. Require a win in the 25 ms frame at comparable quality before retiring a working path.
4. Check an untuned second view, sun angle and playback sequence before expanding the data footprint or moving on to forest. Keep separate scores for transport error against the reference integrator and missing physical detail against photographs.

| Id | Risk | What would close it |
|---|---|---|
| R1 | The selector needs all four siblings to descend. The mesh cache can evict a sibling outside the view and break the path to visible descendants. Even a stationary camera can keep uploading indefinitely under pressure. | Steps 1, 3 and 4. Reserve the complete replacement and its fallback before changing the cut. Decline unaffordable splits. Replay the return turn at 24, 12 and 6 MiB. Check every frame for lost ridge coverage, record worst recovery time and require uploads to stop at rest at a reported quality level. **Partial.** Mesh groups are reserved through selection and uploads stop at rest at 24, 12 and 6 MiB. Pixel coverage and competing page types remain open. |
| R2 | Profiling labels the last submission as the whole frame. Grouping by name counts four shadow cascades once in the sum. Normal capture keeps only the newest completed sample and can miss frames. | Step 1. Drain timings by frame and pass instance. Report sample coverage, separate diagnostic submissions from normal frames and reject incomplete budget runs. Keep the worst frame and its neighbours. **Fixed in headless replay.** 1,245/1,245 normal frames and 120 × 18 diagnostic passes verified, including four separate cascade ordinals. Peak images and available neighbours saved. |
| R3 | History on skipped passes and zero terrain motion on a static-camera page swap | Steps 4–6. Graph now checks the successful writing frame per scope. Skipped and abandoned frame tests pass. Per-pixel rejection on changed coverage, disocclusion and invalid projection is open. Verify with a static-camera page swap and slow pan. Water needs a separate temporal signal in slice 5. |
| R4 | Cooked geometric error ends at zero on leaf tiles, regardless of source spacing. It excludes stitch changes and future displacement. One pixel score cannot tell which material, caster or geometry page improves the picture most. | Steps 2–4. Measure silhouette error, normal and coverage changes against a denser cut at fixed output size. Track source limits separately. Compare marginal image improvement per byte and ms across competing requests. Include off-camera casters. |
| R5 | The elevation catalog loads all metadata before the roots. Rosengarten already has 138,802 entries in 24,750,360 bytes of JSON and 34,699 separate detail pages. A payload budget misses this cost. | Before the wide cook, measure first usable frame including open, peak host bytes and reads on a representative region. Compare indexed packs with a resident coarse directory and paged subtree metadata. |
| R6 | The proposed resolve keeps the full material only for direct light. Later indirect and reflection passes have no coat normal, anisotropy frame or snow interface in the surface buffer. Mesh shading also passes the interpolated normal as the geometric normal. | Steps 2, 5 and 9. Test mapped rock, snow and a coated mesh under a moving bright sky. Preserve the face normal separately. Compare fused lighting, compact per-lobe data and selective material re-evaluation. Include all downstream traffic and compare equal images with forward. |
| R7 | A shared evaluator can reproduce the same wrong BRDF in both images. A triangle ID cannot convey partial canopy transmission, a screen trace leaving the view, or the texture footprint at a secondary hit. | Steps 5, 7 and 8. Separate closest hit, visibility and transmittance. Carry footprint and confidence. Share surface inputs, give the reference integrator independent light sampling and transport, and keep independent energy, analytic and convergence checks before deleting equivalent tests. |
| R8 | The Hi-Z sphere bound uses the centre gradient as an exact perspective extremum. At unit focal length a centred sphere of radius 3 at depth 5 gives 0.6 instead of 0.75. The test repeats the formula. No dropped pixel demonstrated. Still so on 2026-12-12: the comment in `cull.wesl` calls the bound exact. | Before enabling occlusion, use conservative tangent bounds or decline the test. Compare rendered IDs with culling disabled across grazing occluders, odd sizes, jitter and rapid turns. |
| R9 | A global frame-input group can recreate today's coupling. Sky bakes declare all lighting reads, including the environment they help produce. Atmospheric SH uses the first view sharing a slot. | Steps 4–5. Derive each pass's bindings and graph reads from the same typed subset. Distinguish shared atmosphere parameters from view-dependent lighting. Reverse the order of two cameras at different heights and require unchanged lighting for each. |
| R10 | The horizon sketch samples 16 directions, 22.5° apart. A narrow peak can fall between directions or a broad maximum can close a pass. A single sun angle hides this. | Step 7. Move the sun across a narrow saddle and across the last cascade. Compare the shadow edge against direct heightfield traces. Use the cache for broad sky visibility and refine ambiguous sun rays. The heightfield lab (2026-12-12, F§13) confirmed the sky half and found refinement over budget: 0.62 ms best case against 0.3. |
| R11 | The water sketch refracts colour that already includes air to the bed. That segment should pass through water. A camera ray's bed point also need not be the refracted ray's hit. | Before fixing the media outputs, distinguish surface radiance from path transmittance and in-scattering. In slice 5 compare shallow pebbles at grazing angles in clear air and fog against the reference. Check air is applied once to the water surface. |
| R12 | A panorama can pass the still test while the first turn fails. Picking the render consistently without being able to explain why currently counts as a pass. | Step 1 onward. Keep a second, untuned view and light, a slow pan and a turn. Review clips at playback speed and stills at output size. Record blinded picks separately from explanations. A repeatable tell stays open. **Partial.** Untuned holdout, slow pan, return and still sheet run in the check. Playback and blinded review remain open. |

**Where the foundation design takes these up:** R1, R4, R5 in F§4. R2, R12 in F§9 and F§11. R3 in F§7. R6 in F§2 and F§8. R7 in F§5. R8 in F§3. R9 in F§6 and F§9. R10 in F§5. R11 in F§2 and F§6. The recommended order is taken into the [slice plan](plans/snow-panorama.md#steps).

### From the earlier gap audits (G1–G16)

The techniques, sizes, rejected alternatives and gates for these are in the sketches.

| Id | Gap | Handled by | Status |
|---|---|---|---|
| G1 | Global illumination; coloured bounce under a canopy | 4.7; [sketch](design/lighting-and-media.md); method chosen at the end of slice 2, needed in full by slice 6 | open |
| G2 | Distant terrain shadows and sky visibility | 4.5; slice 1 step 7; [sketch](design/lighting-and-media.md) | active: measured in `lab/heightfield-tracing` (F§13). A preintegrated sky-visibility cache works at about 0.02 ms. Far sun shadows are not solved: refinement near horizon edges is over budget. Nothing is in the explorer |
| G3 | Volumetrics: moving, self-shadowed fog; shafts shaped by the canopy | 4.7; slices 2, 3, 5; [sketch](design/lighting-and-media.md) | open |
| G4 | Clouds, cloud shadows, light under cloud | Slices 2, 3; [sketch](design/lighting-and-media.md) | open |
| G5 | Lakes, rivers, shallows, coast, waterfall | Slice 5; [sketch](design/water.md) | open |
| G6 | Reflections of scenery outside the view | 4.5; slice 5; [sketch](design/water.md) | open |
| G7 | Caustics on the lake bed | Slice 5; [sketch](design/water.md) | open |
| G8 | Depth of field | Slice 4, admitted only after its cost is measured; [sketch](design/post.md) | open |
| G9 | Sun stars and lamp spikes | Slice 3; [sketch](design/post.md) | open |
| G10 | Long-exposure water | Slice 5; [sketch](design/water.md). General motion blur is deferred: no photograph needs it | open |
| G11 | Cliffs and overhangs beyond a heightfield | 4.2 tile record; slice 4; [sketch](design/terrain-and-content.md). Voxels and caves deferred: no photograph needs them | open |
| G12 | Vegetation beyond trees | Slices 3, 4, 6; [sketch](design/lod-and-detail.md) | open |
| G13 | Who makes the content; the asset list per photograph | 4.11; a content track beside the renderer from slice 2; [sketch](design/terrain-and-content.md) | open |
| G14 | "In the plan" was not "in the first milestone" | §5: a feature is in exactly one slice | done |
| G15 | Ozone and twilight; wet ground and environment layers; roads | Ozone is in the medium: done, with a twilight regression image still to add in slice 1 step 11. Roads and wet ground: [sketch](design/terrain-and-content.md), slices 3 and 7 | open |
| G16 | No single status register | This section | done |

### Carried over from the old plan

| Item | Handled by | Status |
|---|---|---|
| Virtual geometry (cluster hierarchy, streaming, software raster) | Clusters start in slice 2 through the visibility buffer; slice 6 needs them dense | open |
| Provider interface with stacking and GPU refiners | 4.2 builds it for terrain; generalised when a second layer uses it (slice 2) | open |
| Content-layer aggregates ("what do I look like from far away"), with self-shadowing | Slice 2 (forest), then each layer in its slice; [sketch](design/lod-and-detail.md) | open |
| Game queries: height, normal, material, ray casts | 4.12 | open |
| Skinned characters from outside poses | 4.12 | open |
| Spaces cannot be re-parented; frame set-up costs views × spaces | 4.12 | open |
| Dynamic resolution | 4.4 | open |
| Particles and hair | Particles in slice 5 (splash; mist belongs to volumetrics); hair with characters | open |
| Local reflection probes | Fallback under traced reflections (4.5) | open |
| wgpu `finish()` cost | Measured 2026-12-11: about 20% of a 2.5 ms settled calling-thread frame | done (measured); revisit after the draw count drops |
| License, repository location | Owner's decision | open |

### Deferred or dropped on purpose

| Item | Why |
|---|---|
| Bit-exact output as a rule for every mode | Replaced by reproducible captures (F§7). Nothing in the game depends on bit-exactness |
| WebGPU limits as the baseline; a path for hardware without bindless | No user. A limit needs a user (philosophy §4) |
| Per-tier budgets and gates for a low-end machine | No low tier is chosen. The sketches keep the lower numbers as fallbacks |
| Console backends | The porter's work |
| Sensor outputs, typed identity outputs, fisheye and rolling-shutter cameras, Python, batched views, zero-copy to ML frameworks, same-frame observations | After the game prototype. The game is the design driver |
| Spectral and non-visible bands, remote sensing, disk-averaged planet views | Same |
| Simulator field viewer, strategy-map overlays, cutaway views, worldbuilding editor | Same. Say so if one of these should come sooner |
| Bevy bridge and a C interface | Until a user needs one |
| Physics, audio, input and networking crates | Not the renderer's work |
| DLSS | Needs a Windows machine with an NVIDIA GPU to test |
| General motion blur; HDR display output; voxels and caves; underwater camera | No photograph needs them |
| Gaussian splats and the research watch-list | Research notes only |

## 8. Starting frame budget

**Target (owner, 2026-12-12):** photorealism at 40 fps or better on the M3 Max, on real user machines. So every frame after startup is within 25 ms on the CPU and on the GPU, not the median; `./check.sh` fails on any frame over that. Startup is reported apart until it has its own budget. The lines below are for a 1920×1080 internal size. The machine's own panel is 3024×1964, so at native size the frame is rendered smaller and upscaled by the temporal resolve (F§7). Sustained runs of minutes, on battery and on mains, are still to be measured. On 2026-12-12 the frame used about 3 to 5 of the 25 ms; the picture looks old because lighting, materials and detail are missing, not because the budget is spent. Lines not marked "measured" are research estimates carried from the earlier proposals; each is replaced by a measurement in the slice that builds it.

| Pass | Budget ms | Today, measured 2026-12-11 |
|---|---|---|
| Scene update, generation, culling | 1.0 | Under 0.05 |
| Visibility pass and resolve | 6.0 | 1.8 (forward terrain, 768 draws, ramp shading) |
| Shadows, near | 2.0 | About 0.25 (four cascades, terrain only) |
| Far shadows and sky visibility taps | 0.3 | Not built. Lab, 2026-12-12: sky-visibility lookup about 0.02 ms; sun refinement 0.62 ms best case (F§13) |
| Ambient occlusion | 1.0 | Not built |
| Indirect light | 3.0 | Not built |
| Sky and aerial perspective | 0.5 | About 0.9 in the current noisy isolated-pass measurement |
| Volumetrics | 3.5 | Not built |
| Clouds | 2.5 | Not built |
| Water, its reflections and caustics | 3.5 | Not built |
| Temporal resolve and upscale | 1.2 | Not built |
| Depth of field | 1.2 | Not built |
| Bloom with spikes, exposure, display transform | 0.8 | Tonemap under 0.01 |

- The lines sum to more than 25 ms. No photograph uses every line at once; each slice's scene must fit in 25 ms with the lines it uses.
- A scene over budget degrades its costliest line first, and the frame report says so.
- **CPU** target under 3 ms on the calling thread and no heap allocation in a settled frame. Two summit runs measured 2.41 and 2.48 ms settled medians with 339 allocations.
- **Streaming** must fit the same 25 ms. In the alternating summit runs, the two new-build GPU peaks were 55.07 and 49.12 ms on frame 1. The slowest frame with mesh staging took 3.90 ms GPU. Keep both numbers visible.

## 9. Lab questions

| Question | Needed by |
|---|---|
| Ray query on the M3: **answered 2026-12-11** (F§13). Still open: incoherent rays, the cause of the intermittent all-miss image | 4.5, 4.6, 4.7 |
| Heightfield tracing, cached sky visibility, far sun shadows, terrain bounce on snow: **answered 2026-12-12** (F§13). Still open: a sun refinement within 0.3 ms; the march in body or tile coordinates on a curved planet; sky-visibility pages streamed and checked on a held-out view | 4.5, 4.7; slice 1 step 7 |
| Valley fog volume against a fine-step reference (`lab/valley-fog`) | Slice 1 step 11. Running; no written question or answer yet |
| Whole lit frame through a visibility buffer against forward shading, with motion, shadows, sky light and history on: it must fit the budget on the first snow-and-rock patch with a coated mesh, and win on a dense scene. The M3 favours forward on sparse scenes. Forward stays until both hold (F§2) | 4.3; before slice 1 step 5 |
| Whether a two-lobe surface buffer is enough for passes after the resolve, or reflections must re-evaluate the material (F§2, R6) | 4.3; with the row above |
| Indexed grid and synthetic frame measured 2026-12-12 (F§3, §13). Compare indexed draws, unindexed pieces and mesh shaders on irregular meshes. Check packed frames on material references | 4.1; before slice 1 step 4 |
| Page size; pack files with paged metadata against today's layout: first usable frame, peak memory, reads (F§4, R5) | 4.2; before wide-area data is cooked |
| Return turn at 24, 12 and 6 MiB with sampling that falls back to an ancestor page, two page kinds competing (F§4, R1) | 4.2; slice 1 steps 1 and 4 |
| Generated dispatch with every planned shading model stubbed: compile time, shader size, resolve time (F§9) | 4.8; slice 1 step 5 |
| Scattered rays through ray query, and traced-set size with an anchored structure (F§5) | 4.5; before any real-time traced effect |
| Whether composed-material pages earn their place on steep ground (F§8) | 4.8; slice 1 step 9 |
| Depth of field before or after a combined upscaler (F§2) | Slice 4 |
| Block compression of refiner output on the GPU (F§4) | 4.2; slice 1 step 9 |
| Working colour space: one bounce case computed spectrally offline, against Rec.709 and ACEScg (F§15) | Slice 1 step 11 |
| Seam cracks with patch-local vertices on smooth snow in grazing light | Measured 2026-12-12, F§13. Reject independent float offsets and per-page height ranges at shared borders. Test the common evaluation cell with morph and fallback in 4.2. |
| Cube-to-sphere mapping | Measured 2026-12-12, F§13. Keep the tangent mapping for 4.2. COBE CSC improved area uniformity but increased peak directional spacing. |
| Per-pass GPU times in a normal frame through a native counter path | 4.10 |
| FSR port against MetalFX through a native path | 4.4 |
| Probe volume against per-pixel gather against radiance cascades, on cost and on the forest scene | 4.7; end of slice 2 |
| Ray-queried sun shadows against virtual shadow maps | 4.7; slice 2 |
| Texture detail streaming without table rebuilds | 4.9; slice 2 |
| 64-bit atomics for software rasterisation of very small triangles | Slice 6 |
| What Metal's own shader cache covers across launches | 4.9 |
| Slang to WGSL, only if WESL blocks shader classes | 4.8 |

## 10. Decisions that are the owner's

1. Commit the checkpoint (0.1) and say what the other sessions should do (0.2). `CLAUDE.md` now gives every session the same rules.
2. Go-ahead for the snow slice's download, about 8 to 10 GB. The location is chosen (the Säntis). The owner said on 2026-12-11 to settle the foundation design first, so this waits. On 2026-12-12 another session fetched a validation sample of about 370 MB (three Säntis elevation rasters and a coarse global grid; [report](research/alpine-validation-report.md)). The production download was not started; the report estimates the Swiss near layer alone at 5 to 6 GB of transfer.
3. A veto, if wanted, on moving the working colour space to ACEScg (F§15). It is the one foundation choice resting on outside evidence.
4. Whether the best lighting may **require** hardware ray tracing on capable machines. The measurement says it works on the M3 but fails silently now and then, so the recommendation is: use it first in the path tracer, allow it in real-time effects only with a fallback, and don't require it yet.
5. Confirm the "deferred or dropped" table at the end of §7, in particular sensors and the non-game uses.
6. Slice order in §5.
7. License and repository location.
8. The far-shadow budget. Plan §8 gives 0.3 ms; the lab's best case for sun refinement is 0.62 ms. Either a cheaper method is found in step 7 or the budget grows.
