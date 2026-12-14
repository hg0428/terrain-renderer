# Rock across scales and worlds

Status: **design plan, 2026-12-13 (unbuilt; approved by owner).** Follows [philosophy.md](../philosophy.md) and [foundations.md](../foundations.md). What is built today is in [snow-rock-materials.md](snow-rock-materials.md) and [crates/material/src/rock.wesl](../../crates/material/src/rock.wesl). This is a plan, not a frozen contract; every choice marked **(lab)** is decided by measurement in `apps/explorer` against `crates/trace` and photographs.

## 1. Goal

Make rock read as real stone — its silhouette, fracture planes, texture, micro-shadowing, weathering, and lighting — across **any rock type**, **any environment** (alpine snow, warm grazing sun, wet/rainy/shoreline, underwater cobbles, moss/forest, arid canyon, airless planetary regolith), and **any scale** (millimetre mineral grain to 100 km mountain ranges), driven seamlessly by either surveyed geological inputs or procedural worlds from `planet-core`, inside the 25 ms @ 1080p M3 Max frame budget.

## 2. Diagnosis of the current limestone path (2026-12-13)

Observed in the Säntis winter capture beside `reference-images/snow-covered-alpine-ridge-panorama.png` and `reference-images/sunlit-alpine-cliffs-and-wildflowers.png`, verified against `crates/material/src/rock.wesl`, `crates/terrain/src/terrain_material.wesl`, and `crates/terrain/src/terrain.wesl`:

1. **Smooth heightfield + isotropic value-noise bump reads as wrinkled foam, not fractured stone.** `evaluate_limestone` stacks smooth trilinear value-noise fBm (`grain_scale_m = 20.0`, `grain_height_m = 3.8`), a 34 m gradient bump (`crag * 13.5`), sinusoidal bedding, and smoothstep creases onto a smooth heightfield. Real stone is governed by piecewise-planar cleavage facets, sharp dihedral corners, stepped ledges, and concave overhangs.
2. **Flat shadow contrast — missing cavity occlusion and micro-self-shadowing.** Shadowed rock collapses into one uniform dark slate band. Real shadowed cliffs keep strong local value hierarchy: upward/sky-facing facets catch bright blue skylight and snow bounce, while recessed joints and overhangs drop to near-black cavity occlusion. Today `rock.wesl` only multiplies albedo by `1 - 0.18 * crack_peak`, crevices do not occlude direct or sky light, and SSAO still darkens direct light (`L3` in [plan.md](../plan.md)).
3. **Isotropic weathering instead of gravity- and geometry-driven patina.** Two 3D value noises (`mineral`, `oxide_noise`) cannot produce vertical meltwater/runoff dark streaks below ledges, brighter freshly-spalled convex edges, dusty/lichen-covered upward micro-shelves, or iron-oxide staining along porous strata.
4. **Disconnected rock/snow contact.** `snow_pockets` cuts blobby noise patches on a smooth slope rather than resting snow on geometric bedding treads above dark fractured risers.
5. **Single-rock, single-situation hardcoding and high per-pixel cost.** `rock.wesl` is `LimestoneParams` only with hardcoded Säntis constants in `terrain_material.wesl`. In the 2026-12-12 ledge cost split (`snow-panorama.md`), snow + limestone added ~4.7 ms once per pixel plus ~5 ms from 2×2 quad overdraw on small triangles. Piling deeper 3D noise per fragment will blow the 25 ms budget.

## 3. Ownership and module boundaries

Mirrors the [Snow across scales](../plans/snow-panorama.md#snow-across-scales-2026-12-13) split. The renderer never imports `planet-core` directly; data crosses through renderer-defined geological inputs and pages.

| Layer | Owner | Responsibility | What must stay consistent |
|---|---|---|---|
| **Geology & lithology** | `planet-core` (or regional geological input file for surveyed sites) | Rock class (`igneous_plutonic`, `igneous_volcanic`, `sedimentary`, `metamorphic`, `unconsolidated`), mineral mass fractions, bulk porosity, hardness/erodibility, tectonic dip/strike/fold/stress orientation, exposure age, weathering regime. | Render-free. Same schema for surveyed sites and procedural planets. No site-specific constants in shaders. |
| **Appearance compiler** | Editable mineral/rock table + `crates/material` | Converts mineral composition + rock class + stress/weathering state into a compact `RockDescriptor`. | All 18 rocks in `planet-core`'s `materials.toml` (plus metamorphic additions) map through one table with no per-rock shader branches. |
| **Structural geometry & refiners** | `crates/terrain` (refiners, cliff skins) + scatter/cluster system | Turns `RockDescriptor` + height into geometric ledges, buttresses, fracture steps, and talus aprons *before* snow/water transport; extrudes cliff skins on >65° walls; scatters boulders, scree, and river cobbles. | Geometry, cast shadows, collision, snow treads, and surface shading derive from the same 3D structural field. |
| **Surface optics & micro-detail** | `crates/material` + `crates/shaders` (`layered.wesl`) | Evaluates generalized rock facets, hybrid micro-detail, mineral grain/glints, cavity AO, micro-shadowing, and far-field aggregate moments; stacks situation **Environment Layers** (snow, wet film/puddles, moss/lichen, dust) in the shared OpenPBR stack. | Resolved slopes, unresolved slopes, and micro-facets conserve energy and preserve exact area-mean colour and roughness across zoom (1 mm → 100 km). |
| **Lighting & reference** | `crates/lighting` + `crates/trace` | Separates indirect AO from direct light, applies micro-shadowing and bent-normal cavity sky occlusion, and validates bounce light against the shared path tracer. | Real-time transport is judged pixel-for-pixel against `crates/trace`; physical realism is judged against photographs. |

## 4. The generalized rock model (`RockDescriptor`)

Every rock type decomposes into **five composable physical axes** evaluated in stable, body-local metres with explicit `Dual3` derivatives:

1. **Structural fabric (macro organization):**
   - **Stratified (sedimentary: limestone, dolostone, sandstone, shale):** Non-periodic 1D stratigraphic column (hashed variable bed thicknesses, per-bed resistance/protrusion, albedo, porosity, thin recessive shale/marl seams) along a 3D warped bedding coordinate (`dip`, `strike`, fold warp), with optional oblique cross-bedding for sandstone.
   - **Massive / exfoliating (plutonic igneous: granite, granodiorite, gabbro, anorthosite):** Low bedding weight; topography-parallel sheeting joints and broad conjugate fracture sets.
   - **Columnar / flow-layered (volcanic: basalt, andesite, mare basalt):** 2D polygonal Voronoi column fractures perpendicular to cooling surfaces, crossed by horizontal cooling tiers and optional vesicular pitting.
   - **Foliated / folded (metamorphic: gneiss, schist, slate):** Tightly folded mineral banding + slaty/schistose cleavage and strong specular anisotropy (mica sheen).
   - **Clastic / fragmented (loose debris):** Continuous transition from bedrock → fractured bedrock → angular talus/scree → rounded river cobbles/gravel → regolith/sand driven by slope relaxation, fluvial abrasion, or impact gardening.
2. **Piecewise-planar fracture & facet geometry:**
   - Multi-set 3D sheared Voronoi / polyhedral fracture cells aligned to the fabric frame provide flat-to-gently-curved **planar facet normals**, **per-block relief offsets**, and sharp **dihedral crevices** (`F2 - F1`) with explicit crevice depth and cavity occlusion.
   - A continuous `angularity` parameter spans sharp cleaved stone (alpine limestone, basalt, talus) through weathered sandstone/granite to smooth water-worn cobbles.
3. **Mineralogy, crystal grain & hybrid micro-detail:**
   - A data-driven mineral optics table maps `planet-core`'s 46 minerals (`minerals.toml`: albedo, specular IOR, roughness, cleavage glint strength, Fe-oxidation potential) into base optics weighted by mass fraction and bulk `porosity`.
   - Grain regime scales from **phaneritic speckles & filtered cleavage glints** (granite/gabbro, reusing the snow footprint-filtered glint machinery) through **clastic rough Oren–Nayar sand** (sandstone) to **aphanitic/micritic matte stone** (limestone/basalt/shale).
   - **Hybrid micro-detail (lab):** To stay inside the 25 ms frame budget without losing millimetre sharpness, combine **3D volumetric macro/meso structure** (100 m – 0.5 m, zero UV seams) with **hex-tiled stochastic micro-detail maps** (Mikkelsen JCGT 2022, < 1 m: chipped fracture normals, height/cavity, roughness, mineral speckle) generated offline/at load per archetype (or baked on GPU into material pages) and tinted/modulated by the rock's mineral parameters. Benchmark pure-procedural vs hybrid hex-tiled vs GPU-baked rock pages on M3 Max before locking the path.
4. **Directional weathering & patina:**
   - **Gravity / runoff streaks:** Vertical/downslope staining seeded by ledges, overhangs, and concave gullies (dark alpine biofilm/manganese streaks, arid desert varnish).
   - **Curvature contrast:** Convex edges/spall zones expose brighter, fresher unweathered mineral colour; concavities accumulate dark grit, cavity occlusion, and oxides.
   - **Chemical & space weathering:** Driven by `Fe` mass fraction + moisture/O₂ (warm rust/ochre along porous beds and joints on Earth/Mars) or `planet-core` optical maturity (`FeO`, `TiO₂`, exposure age) on airless bodies.
5. **Situation independence via Environment Layers:**
   - Bare rock never hardcodes snow, rain, moss, or underwater tints. Those apply above bare rock in `layered.wesl`:
     - **Snow (`env0`):** Coupled to the rock's stratigraphic tread-and-riser geometry and fracture crevices.
     - **Wet film & puddles (`env1` / coat):** Lagarde porosity model (`wet_albedo = dry * lerp(1, 0.2, porosity)` directly from `planet-core`'s `porosity`, water IOR 1.33 coat, flattened puddles in horizontal concavities).
     - **Moss / lichen / dust:** Upward exposure, moisture, shade, and roughness driving diffuse + OpenPBR `fuzz`.
     - **Underwater:** Bare/wet rock unchanged; water refracts air-free radiance ([foundations.md §2](../foundations.md#2-the-frame), R11).

## 5. Multi-scale representation (orbit to millimetre)

| Scale | Geometry | Shading & lighting |
|---|---|---|
| **Orbit → Far (100 km – 2 km)** | Heightfield + lithology/dip pages | **Rock aggregate statistics:** mean albedo, mean cavity darkening, and directional slope moments (preserving two-peak tread+riser variance rather than one isotropic roughness). Matches the exact area average of near rock. |
| **Mid (2 km – 50 m)** | **Structural terrain refiner** writes real strata ledges, buttresses, fractures, and talus into height pages from the same 3D field | Macro fracture facets + **directional micro-shadowing** on direct sun + **bent-normal cavity AO** on skylight + bounce irradiance checked against `crates/trace`. |
| **Near steep cliffs (< 200 m, slope > ~65°)** | **Cliff skin / cluster meshes** ([terrain-and-content.md](terrain-and-content.md)) extruded along resistant strata | Exact same volumetric 3D rock material in body-fixed coordinates for a seamless terrain-to-cliff join. |
| **Near ground & debris (< 100 m)** | **Scattered boulders, talus blocks, scree, river cobbles** with terrain-to-object base blending | Same rock material + per-instance seed/age; hybrid hex-tiled micro-detail and optional near displacement. |

## 6. Foundational implementation order and exit gates

Order is governed by dependency and rework risk: **geological contract → reference harness → geometric form → lighting & cost-aware detail → situations & non-heightfield geometry**. Do not tune shaders on a smooth heightfield or under broken AO.

### Stage A — Geological contract & `planet-core` appearance table
Define `RockDescriptor`, the mineral optics table covering `planet-core`'s `minerals.toml`, and the compiler mapping all 18 entries in `materials.toml` (plus metamorphic placeholders) + tectonic dip/strain + exposure age into `RockDescriptor`. Define the regional geological input file format (same schema for surveyed sites like Säntis/Dolomites and procedural `planet-core` exports).
- **Exit A:** Every rock in `materials.toml` compiles cleanly with validated physical bounds (linear albedo, IOR, porosity, roughness). Zero site-specific constants in material or terrain shaders.

### Stage B — Multi-rock × multi-situation harness (real-time + `crates/trace`)
Add reproducible Explorer scenes / lab views rendering **5 rock archetypes** (bedded limestone, exfoliating granite, columnar basalt, porous sandstone, foliated gneiss) across **4 situations** (winter snow, warm grazing sunset, wet/rainy shoreline, close-up macro), each rendered both real-time and through `crates/trace`, plus a 1 cm → 5 km zoom sweep.
- **Exit B:** Automated capture sheet shows real-time beside `crates/trace` (with perceptual difference) and zoom-sweep mean-albedo / roughness-variance drift measurements.

### Stage C — Shared 3D structural field & geometric refiner (matte-grey first)
Build the shared deterministic 3D structural field (non-periodic stratigraphic column + piecewise-planar Voronoi fracture cells + slope-driven talus relaxation) and generalize `refine_limestone` into a structural refiner (offline cook first, then GPU refiner pass in Slice 1 step 4) that runs *before* snow transport.
- **Exit C (Matte-grey gate):** With all albedo/micro-texture disabled (plain matte grey diffuse), the Säntis ridge and archetype cliffs read unmistakably as fractured bedded limestone, exfoliating granite, and columnar basalt in silhouette, relief, and cast shadows. Re-running snow cook over refined terrain naturally seats snow on bedding shelves with sharp risers beneath — eliminating blobby `snow_pockets` patches.

### Stage D — Generalized rock shader, lighting truth & hybrid detail benchmark
Replace `evaluate_limestone` with the generalized `RockDescriptor` evaluator: planar facets, cavity AO + bent micro-normal, directional micro-shadowing for grazing sunlight, gravity/curvature weathering, mineral grain/glints, and analytical/measured far-field moment folding. Fix `L3` (SSAO on indirect light only) and calibrate snow-to-rock & cliff-to-gully bounce against `crates/trace`. Run the **(lab)** cost/quality benchmark comparing pure-procedural 3D vs hybrid 3D + hex-tiled micro-detail vs GPU-baked material pages at 1080p on M3 Max.
- **Exit D:** Side-by-side captures of the Säntis massif and grazing Dolomites cliff show crisp shadowed facet contrast, dark occluded crevices, natural runoff/weathering streaks, and zero zoom shimmer. Transport error against `crates/trace` is measured and bounded. Material cost drops measurably below the 2026-12-12 4.7 ms baseline and the full frame stays inside 25 ms @ 1080p on M3 Max.

### Stage E — Environment layers & `planet-core` end-to-end proof
Implement the **wet-film & puddles** environment layer (driven by `RockDescriptor.porosity`) and **moss/lichen/dust** layer in `layered.wesl` / `crates/material`. Export a real procedural mountain/volcanic/lunar slice from `planet-core` with lithology transitions and render it in `apps/explorer` with no shader changes.
- **Exit E:** Porous sandstone darkens visibly more than dense granite/basalt when wet; puddles flatten normals and gain sharp water reflections; a `planet-core` world renders believable multi-lithology transitions from orbit to close-up.

### Stage F — Beyond heightfields (Slices 2–5 integration)
Wire cliff skin / cluster meshes (>65° walls & overhangs) and scattered boulders/talus/river cobbles with terrain-to-object base blending into the same `RockDescriptor` shader.
- **Exit F:** Dolomites sunset cliff (`sunlit-alpine-cliffs-and-wildflowers.png`) passes its 3-way heightfield/skin/mesh gate ([terrain-and-content.md](terrain-and-content.md)) and rocky lake shallows (`clear-mountain-lake-with-rocky-shallows.png`) show grounded wet/submerged cobbles with zero seam against the bed.
