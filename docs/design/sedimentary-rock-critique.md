# Sedimentary rock visual critique (render vs. AI-enhanced pass)

Date: 2026-12-13.

Visual breakdown of a stratified sedimentary cliff capture from our current renderer compared side-by-side (including 1:1 crops of the sunlit left wall, shadowed central gully, and distant right peak) against an AI-enhanced pass of the exact same frame—followed by the structural reasons **both** frames still read as procedurally generated.

Related design doc: [rock-across-scales.md](rock-across-scales.md). Verified shader references point to `crates/material/src/rock.wesl`.

---

## Part 1: Why the AI-enhanced image looks better than our render

The AI pass leaves macro camera and silhouette mostly intact, and improves **seven specific cues**:

### 1. Much wider albedo value and hue contrast across strata
- **Our render:** Nearly every bed sits inside a narrow muted tan/ochre gamut (light tan vs. slightly darker tan). The cliff reads as one uniform beige material with faint stripes.
- **AI pass:** Expands the stratigraphic palette in both luminance and chroma—alternating **bright chalky cream/ivory beds**, **saturated terracotta / iron-oxide rust beds**, and **dark brown/charcoal parting seams** (especially obvious near the top of the right peak and the upper-left wall).
- **Current shader cause:** In `evaluate_rock_surface` (`crates/material/src/rock.wesl:744-751`), `bed_hue` blending is capped gently (`0.28 * abs(strata.bed_hue) * bedding_strength`, max `0.45`) and `strata.tone` only scales a single `base_color` multiplicatively.

### 2. High-frequency relief preserved on mid/far rock (especially the right peak)
- **Our render:** The distant right peak looks airbrushed and clay-like—smooth low-frequency gradients with bands that read as painted onto a smooth mesh. Even the closer sunlit left wall has soft, slightly blurry normal bumps.
- **AI pass:** Adds crisp 1–3 px angular facets, pitted grain, vertical joint cracks, and sharp sunlit edge highlights all the way out onto the right peak and lower-right sunlit slope.
- **Current shader cause:** Distance pre-filtering (`material_filter_weight`) attenuates `fine_w` and hard-cuts `close_w` at `footprint < 0.20` (`crates/material/src/rock.wesl:597-621`), folding that energy into specular roughness (`folded`). On matte, high-roughness rock (`roughness ~0.7+`), roughness folding produces almost no visible diffuse detail, so mid-range faces flatten out.

### 3. Strata behave as 3D physical ledges with micro-shadows, not painted lines
- **Our render:** Bedding partings read as faint grey hairlines drawn across independent, soft vertical bumps. Normal perturbation alone tilts `N·L` smoothly, so seams never cast crisp dark undercuts.
- **AI pass:** Each major bed boundary reads as a stepped rock slab:
  - A **dark recessed undercut / micro-shadow** on the underside of each resistant bed.
  - A **bright raking highlight** catching the low sun along the upper lip of the ledge.
  - **Bed-bounded vertical joints**—vertical cracks fracture individual hard beds and terminate or step at the horizontal parting seams (mechanical stratigraphy), turning smooth slopes into blocky rock.
  - Slightly rougher, stepped silhouettes along ridge crests and shadow-casting fins.

### 4. Warmer, more legible shadows with sharper crevice separation
- **Our render:** Deep shadows (central gully and right diagonal shadow wedge) collapse into a cool, muddy slate-grey/blue where surface structure washes out.
- **AI pass:**
  - Keeps **strata and fracture lines clearly legible inside shadows** (stronger albedo contrast + sharper crevice occlusion).
  - Shifts shadow fill **warmer / neutral-brown**, consistent with warm multi-bounce light reflecting off opposing sunlit sandstone walls rather than pure cool sky ambient.
  - Pushes **tight crevices and overhangs genuinely darker** while keeping open sky-lit shadow faces slightly lifted, restoring 3D depth inside shadow.

### 5. Scale anchors: tiny desert shrubs and ledge rubble
- **Our render:** 100% sterile rock. Without any familiar-sized object, the brain lacks a scale anchor—the cliff can read as either a 50 cm clay miniature or a 500 m canyon wall.
- **AI pass:** Places ~6–10 tiny dark olive scrub tufts exclusively in flat bedding ledges and cracks (4–5 on the central sunlit buttress, plus a small cluster and scree along the sunlit right saddle above the diagonal shadow). Even at a few pixels wide, these immediately establish real-world monumental scale.

### 6. Local micro-contrast ("clarity") and cleaner highlight rolloff
- **Our render:** Compressed, slightly muddy midtones with soft transitions between lit facets and shadowed crevices.
- **AI pass:** Higher local micro-contrast across the rock—brighter cream highlights on sun-facing facets, deeper blacks in tight cracks, and crisp raking-light relief right up to the shadow terminators.

### 7. Subtle sky breakup
- **Our render:** Featureless, slightly dark teal-blue gradient in the V-notch.
- **AI pass:** Slightly brighter, airier blue with faint wispy high-altitude cirrus streaks and gentle horizon haze in the notch, removing the empty-CG-sky cue.

### Diagnostic caveat from the AI pass
In the middle of the **left sunlit wall**, where our shader produced soft, blobby mid-frequency noise, the AI sharpened those exact contours into wormy, brain-like squiggles. Post-sharpening alone exposes non-geological noise shapes; the underlying mid-frequency fracture field needs to be more planar/angular and mechanically coupled to bedding seams.

---

## Part 2: Why both images still look procedurally generated

Because the AI pass preserved our underlying geometry and procedural layout, every deeper "generated" tell from our render survived into the enhanced image:

### 1. Monotonous "wallpaper" strata (no geological formations)
- From base to summit, both frames show one **statistically stationary barcode** of ~20–30 similar-thickness stripes repeating without interruption.
- Real stratified cliffs (Zion, Grand Canyon, Capitol Reef, Dolomites) are organized into **distinct macro formations** with vastly different thickness and character: e.g., a 40–60 m massive, almost stripe-free cliff unit over a finely laminated crumbly shale slope over a thick blocky caprock bench.
- **Current shader cause:** `rock_strata_horizon` jitters integer layer indices by `±0.27` (`crates/material/src/rock.wesl:400-455`), bounding every bed to roughly `0.46x–1.54x` of a single `bedding_spacing_m`, with `mega` fixed at `floor(layer * 0.25)`.

### 2. "Draped cloth" disconnect between macro geometry and strata
- Look at the **right peak**: a smooth, rounded dome/loaf silhouette with horizontal stripes slicing straight through it and zero slope-angle response.
- In reality, **lithology governs the macro profile**: resistant beds hold near-vertical cliff bands and flat benches, while soft beds recede into ~30–35° talus slopes (stair-step cliff-and-bench topography). Horizontal stripes gliding over a smooth curved mound immediately read as a 3D planar texture projected onto a heightfield.

### 3. Perlin-wobble beds instead of real geological structure
- Every stripe across the lower-right slope and left wall has the same gentle, rubbery sinusoidal wiggle.
- Real sedimentary beds are either **ruler-straight/planar** over long distances, bend coherently in **broad tectonic folds**, or offset cleanly across **discrete faults**. Isotropic low-frequency domain warp (`+ 0.32 * (warp_val * 2.0 - 1.0)` in `crates/material/src/rock.wesl:431-434`) reads immediately as procedural woodgrain.

### 4. Zero debris, talus, or gravity-driven burial
- Razor-clean horizontal stripes run uninterrupted through **every gully, saddle, concavity, and gentle shoulder**, as if the cliff were vacuumed clean.
- Real cliffs constantly shed rock: wherever slope relaxes (gully floors, ledges, saddles, cliff bases), talus, sand, and scree **bury the bedrock stripes** under chaotic, unbanded debris aprons. Vertical chutes also scour *against* horizontal bedding rather than letting neat stripes cross them untouched.

### 5. Organic/blobby noise fractures instead of brittle rock mechanics
- The middle vertical strip of the left sunlit wall shows meandering, cellular/melted-wax dimples rather than broken stone.
- Smooth lattice/ridged 3D noise (`rock_ridged_octave`, `crates/material/src/rock.wesl:589-606`) produces organic curves. Real brittle sedimentary rock breaks along **flat planar cleavage facets, sharp rectilinear corners, stepped block-fall alcoves, and long straight vertical joint cracks/chimneys** cutting continuously across dozens of meters of cliff.

### 6. Missing macro cross-cutting weathering (desert varnish, streaks, scars)
- Horizontal bands dominate everywhere with no large-scale vertical or irregular overlays cutting across them.
- Real arid walls exhibit strong **non-stationary weathering**:
  - **Vertical desert varnish / water-runoff curtains:** Broad dark streaks weeping down from pour-offs and overhanging lips across 10+ beds, partially masking the stripes underneath. (`runoff_strength` in `crates/material/src/rock.wesl:754-771` is too subtle/local here to break the horizontal dominance.)
  - **Fresh rockfall scars:** Isolated brighter, sharper angular patches where a slab recently detached.
  - **Aspect/exposure variation:** Dust and bleaching on upward-facing surfaces vs. darker sheltered undersides.

### 7. Constant visual busyness (spatial stationarity)
- Especially in the AI-enhanced image, every square meter carries roughly the same detail frequency and contrast.
- Real cliffs contrast **quiet areas** (broad smooth dust-covered slopes, clean massive joint faces) against **high-detail areas** (shattered fracture belts, talus chutes, undercut ledges). Uniform detail density across the whole frame is a strong procedural tell.

### 8. Heightfield slope tell (no true verticals or overhangs)
- Every wall reclines gently at ~50–70° and ridges read as smoothed heightfield fins. Real sedimentary cliffs feature **90° vertical faces, undercut shadow-casting overhangs** where soft beds eroded out beneath hard caprock, and angular broken ridge crests.

---

## Part 3: Priority engineering takeaways

Breaking the "generated" look requires addressing **stationarity and geometry/material coupling** first, then tightening **micro-relief and lighting**:

1. **Stratigraphic macro-units (formations), not one repeating spacing:** Introduce multi-scale formation layering (thick quiet massive units alternating with thin laminated units), drastically reduce isotropic Perlin wobble on beds, and widen per-unit albedo/hue range (chalky buff, terracotta oxide, dark shale).
2. **Couple geometry and debris to lithology & slope:** Step terrain slope/ledges by bed resistance (cliff-and-bench profiles) and mask out bedrock striping under talus/scree/dust wherever slope relaxes or gullies collect debris.
3. **Replace blobby mid-frequency noise with brittle planar fracture mechanics:** Favor piecewise-planar facets, bed-bounded vertical joints that terminate at parting seams, and long straight master joints/chimneys rather than isotropic wavy ridged noise.
4. **Add macro cross-cutting weathering:** Drive long, coherent vertical desert-varnish / runoff curtains from ledges and pour-offs, plus localized spall/rockfall scars and upward-surface dust.
5. **Preserve mid/far diffuse relief & ledge micro-shadowing:** Avoid letting matte rock go airbrushed when high-frequency normals fold into specular roughness; add micro-shadowing / horizon occlusion along bedding undercuts and crevices.
6. **Warm indirect bounce + crevice occlusion separation:** Lift open shadows with warm rock-to-rock interreflection while keeping tight joints and undercuts deeply occluded.
7. **Minimal scale anchors & sky realism:** Sparse ledge-hugging vegetation/scree clusters in concavities/benches and subtle high-altitude cloud/horizon haze breakup in the sky.
