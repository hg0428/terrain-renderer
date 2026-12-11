# Design: materials and lighting

Status: **draft 2, for review (2026-12-10).** Nothing is built. Code sketches are illustrative, not final.

**Priority (decided 2026-12-10): real-time games.** Both known prospective users build real-time games. So:
- **The real-time tiers are the product.** The reference path tracer is the measuring stick that keeps them honest, not a deliverable for offline users.
- **Every material feature needs a frame-time budget** on the mid tier (M3 Max) and a fallback on the low tier. Visual quality is judged at game frame rates, with TAA/upscaling on.
- **Offline-only techniques are out of scope** unless they bake into something real time can use (LUTs, profiles, impostors).

**What changed from draft 1:**
- **OpenPBR 1.1 replaces Bevy's StandardMaterial** as the parameter model. Draft 1 called OpenPBR "a reference, not adopted (unverified)". It is now verified and adopted (§3).
- The surface sample becomes a **bounded layer stack** (§2).
- Surface-state overlays (wet, snow, dust, frost) **become physical layers** in that stack instead of a separate mechanism (§7).
- New sections: **subsurface scattering** (§8), **fabrics and carpets** (§9), and the **far-field contract** for layered materials (§10).
- Layered evaluation has three tiers, all checked against the reference renderer (§4).
- No node editor (decided 2026-12-10).

Builds on [core-model.md](core-model.md) and [lod-and-detail.md](lod-and-detail.md).

## 1. What the material system has to serve

| Need | From |
|---|---|
| Authored objects (glTF PBR, DCC exports) | Games, tools |
| **Physically layered materials** (coat over metal, varnish over wood, water film over stone, dust on anything) | Games; the new prospective user; the reference images |
| **Subsurface scattering** (skin, marble, wax, leaves, snow, milk) | Characters, nature, product visualization |
| **Fabrics and carpets** (velvet, woven cloth, pile) | Interiors, characters, the new prospective user |
| Planet terrain whose look comes from simulated composition, seamless from orbit to ground | Planet use cases |
| Weather and surface state on any surface | Games, robot training |
| Data visualization, custom shading | Education, users |
| Sensor outputs (albedo, normals, IDs, later spectral bands) | RL, robotics, remote sensing |
| The reference path tracer using the same materials | Measured quality |
| Bounded pipeline set (prewarmed), GPU-driven, bindless | Performance, no stutter |
| Quality tiers down to a low-tier integrated GPU | Hardware span |

## 2. The central idea: evaluate a layer stack, then light it

Every material produces the same **surface sample**, now a **bounded stack of physical layers**. Lighting consumes only that.

```text
            ┌──────────────────────────────┐
 top        │ fuzz        (fibres, dust)   │  optional
            │ environment layers (≤ 2)     │  wet film, snow, frost, moss: optional
            │ coat        (absorbing)      │  optional
            │ thin film   (iridescence)    │  optional
            ├──────────────────────────────┤
 base slab  │ metal │ dielectric │         │  mixed by weights:
            │ subsurface │ translucent     │  metalness, transmission, subsurface
            └──────────────────────────────┘
 plus: emission (under coat and fuzz), geometry (normal, tangent, opacity, thin-walled)
```

```wgsl
// Sketch. Positions in render space (core-model §2).
struct SurfaceSample {
    geom: Geometry,           // position_rs, normals, tangent frame, radial up, opacity, thin_walled
    base: BaseSlab,           // OpenPBR base + specular + metal + transmission + subsurface params
    thin_film: ThinFilm,      // thickness, IOR (weight 0 = absent)
    coat: Coat,               // weight, colour (absorption), roughness, IOR, own normal, darkening
    env: array<EnvLayer, 2>,  // wet film / snow / frost / moss, each with coverage (§7)
    fuzz: Fuzz,               // weight, colour, roughness (Zeltner LTC sheen)
    emission: vec3<f32>,      // physical units
    ids: SampleIds,           // material, semantic, instance (ID outputs, reference renderer)
    profile: u32,             // which stack features are active (§5)
}
```

**Consumers of the same sample:**
- forward lighting, or a G-buffer / visibility-buffer resolve (core-model §7);
- sensor outputs;
- the subsurface pass (§8);
- the reference path tracer, via a Rust mirror of the struct and the layered BSDF.

**Bounded on purpose:**
- one base slab;
- at most one each of thin film, coat and fuzz;
- at most two environment layers.

This covers OpenPBR plus weather. Unbounded stacks (Unreal Substrate-style slab graphs) are **not** planned: they make pipeline counts and G-buffer size open-ended.

## 3. Parameters: OpenPBR 1.1

**OpenPBR Surface** (Academy Software Foundation; Apache-2.0; v1.1.2 released 2026-11-05; verified):
- It is an industry-standard layered "uber" material, designed for film and design tools. It is supported by renderers including Arnold, Redshift and Adobe's tools (per vendor docs).
- **Its layer structure is ours:**
  - a base that mixes metal, glossy dielectric, subsurface and translucent;
  - thin film;
  - an absorbing coat;
  - fuzz.
- The spec defines the physically ideal layering and lets implementations approximate it (believed, per the [2025 companion paper](https://arxiv.org/abs/2512.23696)). That is the honest framing for real time.
- **The repo ships a reference.** `reference/open_pbr_surface.mtlx` is a MaterialX node graph defining the model (verified). There are also **83 example materials** (verified), including metals by element, six skin tones (`skin_i`–`skin_vi`), velvet, snow, water, milk, honey, marble, blood, eye tissues, carpaint, glass and soap bubble.
  - We hand-translate the reference graph into WESL and Rust. MaterialX can't run in our pipeline directly.
  - The examples become our material test suite, rendered by every tier and the reference renderer.

**Why switch from StandardMaterial:**
- It is layered by design.
- It has subsurface and fuzz, which Bevy 0.20's StandardMaterial lacks (verified: no sheen, subsurface or thin-film fields). Bevy's glTF loader references those extensions, but what it does with them wasn't checked.
- It is a standard people already author for.

**What still comes from Bevy:** the BRDF building blocks:
- GGX with correlated Smith;
- multiscatter compensation;
- anisotropy;
- Burley diffuse;
- LTC area lights;
- transmission.

The parameter set and the layering change around them.

**Imports:**
- glTF PBR and its extensions (clearcoat, sheen, transmission, volume, iridescence, specular, IOR, anisotropy, emissive strength) map into OpenPBR.
- The mapping is **approximate in places**:
  - glTF sheen is the "Charlie" model;
  - OpenPBR fuzz is Zeltner's LTC model.

  Each approximate mapping is labelled, and checked by comparing renders.
- MaterialX/OpenPBR `.mtlx` files whose graph is a plain OpenPBR surface with texture inputs are importable. Arbitrary MaterialX node graphs are not (no node system).

## 4. Physical layering, honestly: three evaluation tiers

Real-time layered BSDFs are approximations. The reference renderer measures how good each one is.

| Tier | Method | Status |
|---|---|---|
| **Reference** (CPU path tracer) | Stochastic evaluation of the real layer stack: random walks between interfaces, through media. Position-free Monte Carlo (Guo et al. 2018) is believed to be the standard technique; to verify. | Ground truth |
| **High** | Belcour 2018, *Efficient Rendering of Layered Materials using an Atomic Decomposition with Statistical Operators* (SIGGRAPH 2018, verified). It tracks energy, mean and variance of light through each layer and maps them to lobes. A 2021 follow-up reports energy loss in layers with scattering media, so it gets its own parity budget there. | Candidate |
| **Default** | Albedo scaling: each layer attenuates what's below by its directional albedo, from precomputed energy-compensation LUTs. Believed to be what most real-time layered models do. | Baseline everywhere |

**The parity test** ([§12](#12-parity-with-the-reference-renderer)) renders every OpenPBR example material with each tier and with the reference. It reports the error per material, and fails if a tier regresses.

**For games, the default tier matters most:** it runs everywhere, so its error against the reference is the number we optimize first. The high tier must justify its cost per frame, not just its accuracy.

**The claim we make publicly:** physically based layering in real time, with a measured error against a physically layered reference. Not "physically exact".

## 5. Shading models, stack profiles and permutations

**Shading models** (pipelines are per model, not per material):

| Model | Used for |
|---|---|
| `Layered` | Every OpenPBR material: objects, characters, props |
| `TerrainLayered` | Planet terrain (§6) |
| `Water` | Oceans and lakes as participating volumes (feature priority 2) |
| `Foliage` | Thin translucent leaves, grass |
| `Hair` | Strands, fur (later) |
| `Unlit`, `FieldViz` | Debug, data visualization |
| `Custom(id)` | User-defined (§11) |

**Stack profiles** keep `Layered` bounded:
- A profile is a few bits: coat? fuzz? subsurface? thin film? environment layers? anisotropy?
- Pipelines are keyed by (model, profile class, pass, vertex layout, alpha mode, tier).
- Profiles are grouped into a few classes, for example "simple", "coated", "full". Inside a class, inactive layers are skipped by uniform branches (all pixels of a material take the same branch, so the cost is small).
- Every combination a build can use is in the prewarm manifest.

## 6. Terrain materials

Unchanged from draft 1 except that terrain layers are now OpenPBR-parameterized.

- **Per body, a `MaterialPalette`:** up to 64 layers (proposed). Each layer has:
  - parameters;
  - textures (albedo, normal, ARM, height);
  - macro variation;
  - a **precomputed far-field appearance** (§10).
- **Per tile, from providers:** the top 4 layer IDs with weights, and surface-state fields (wetness, snow depth, dust, frost, temperature).
- **Shading:**
  - height-based blending;
  - triplanar projection on steep slopes;
  - stochastic tiling;
  - detail normals near.
- **Environment layers come from the tile fields** (§7).
- **Tier scaling:**
  - low tier: top 2 layers, no triplanar;
  - mid tier: top 4;
  - high tier: adds parallax and detail.
- **Far away,** terrain shades with the far-field appearance under the same weights. A test checks the colour stays continuous.

## 7. Environment layers (replaces "overlays")

Weather and growth are **physical layers in the stack**, applied to **any** surface (terrain, rocks, vehicles, characters). Each has a coverage mask.

| Layer | Physical form | Coverage from |
|---|---|---|
| **Wet film** | Thin absorbing dielectric coat (water IOR 1.33). Darkens porous bases by filling pores (porosity reduces the base's scattering). Puddles where the film is thick. | Wetness field × porosity × flatness |
| **Snow** | Scattering slab (high albedo, subsurface-like softness), with glints at the high tier | Snow depth × slope relative to radial up |
| **Frost** | Thin rough scattering layer | Temperature, humidity |
| **Dust / sand** | Fuzz-like or diffuse layer | Deposition field × upward exposure |
| **Moss / lichen** | Fuzz plus diffuse layer with its own albedo | Moisture, shade, age |

- The simulator's porosity (already in its material database) feeds wetness directly.
- Coverage comes from terrain-tile fields, per-instance values, or a global weather state, through the modify channel ([lod-and-detail §5.2](lod-and-detail.md#52-modify-change-parameters-on-any-layer)).

## 8. Subsurface scattering

**Parameters (OpenPBR):**
- subsurface weight and colour;
- mean free path radius per RGB channel;
- scattering anisotropy.

**Real-time methods by case:**

| Case | Method |
|---|---|
| **Thick, curved** (skin, marble, wax, fruit, snow) | **Screen-space diffusion:** a separable blur of the diffuse lighting, using Burley's normalized diffusion profile, which is energy-conserving (Jimenez et al. 2015 *Separable Subsurface Scattering*, verified; Burley normalized diffusion per the SIGGRAPH 2018 course, verified). Under 0.5 ms per frame in the paper (their hardware, not ours). |
| **Thin** (leaves, paper, ears, fabric) | Diffuse transmission with thickness (Bevy has this), plus wrap lighting |
| **Low tier** | Pre-integrated, curvature-based diffuse falloff, no blur pass (believed standard) |
| **Reference** | Volumetric random walk inside the mesh |

**What this forces on the frame** (recorded in [core-model §7](core-model.md#7-the-gpu-scene-and-the-frame-graph)):
- Lighting writes **diffuse and specular separately**, so only diffuse gets blurred.
- Each pixel stores a profile index and radius.
- Blur jitter uses the explicit frame seed (deterministic mode).

**Licensing:** the reference implementation (`iryoku/separable-sss`) is BSD-style, requiring attribution (verified: the "Uses Separable SSS. Copyright (C) 2011 by Jorge Jimenez and Diego Gutierrez" notice). That's permissive, but the notice must appear in the documentation of **every binary that ships it**, which means every game built on us. The separable filter is small, so we'll likely write it from the papers instead and avoid passing that obligation downstream. Either way, the renderer generates a third-party notices file for games to ship.

## 9. Fabrics and carpets

Cloth is **a BSDF plus mesostructure** (the visible fibre and weave structure). The mesostructure part follows the same near → far chain as trees ([lod-and-detail §3](lod-and-detail.md#3-representation-chain-per-layer)).

### 9.1 BSDF pieces

| Piece | Source | Notes |
|---|---|---|
| **Fuzz / sheen** (velvet, felt, peach fuzz, dust) | Zeltner, Burley & Chiang, *Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines* (SIGGRAPH 2022 talk, verified). This is OpenPBR's fuzz model. | Code and LUTs at `tizian/ltc-sheen`, **Apache-2.0** (verified). Port with credit. |
| **Woven cloth specular** (silk, satin, denim) | Anisotropic GGX along thread direction + **weave-pattern maps** (warp/weft IDs, thread tangents) | Physically detailed woven-cloth models (Irawan & Marschner) are believed suitable for the reference renderer; to verify |
| **Thin translucent fabric** (curtains, shades) | Diffuse + specular transmission, thin-walled | |
| **Out of scope for now** | SpongeCake (Wang, Jin, Hašan & Yan, SIGGRAPH 2023, verified): layered volumetric microflakes for fabrics, leaves, wood | Its multiple-scattering parameters come from a neural network, so it's reference renderer and research, not a real-time default |

### 9.2 Mesostructure (how fibres and pile appear by distance)

| Distance | Carpet / rug / fur | Woven cloth |
|---|---|---|
| Near | **Shells** (every tier). Later, on the high tier only: fibre geometry generated on the GPU (Wu & Yuksel real-time fibre-level cloth, believed suitable; their results include over 100 million fibre curves at real-time rates on their hardware) or shells | Thread-level normal and tangent maps; fibres on the high tier |
| Mid | **Shells** (Lengyel et al. 2001, verified as the fur shell method): stacked textured layers, with self-shadowing from a precomputed term | Weave maps |
| Far | Fuzz + anisotropic BSDF with a **pile-direction map**, so brushed or walked-on carpet reads correctly | Averaged anisotropic BSDF |

**Hair and fur** share these pieces: strands near, shells or cards mid, fuzz far. A strand BSDF (Marschner-family) is a later shading model.

## 10. The far-field contract for layered materials

Every material declares how it looks averaged over a pixel footprint ([lod-and-detail §2](lod-and-detail.md#2-the-organizing-idea-aggregate-first-one-hierarchy)). Layers make this harder: averaging layer parameters isn't linear for coats or fuzz.

**Rules per layer:**
- **Coverage-weighted** averaging of each layer's parameters (wet film, snow, dust), not averaging their colours after shading.
- **Normal variance folds into that layer's roughness** (LEAN/Toksvig-style). Bumpy detail becomes rougher at distance, so highlights don't shimmer.
- **Mesostructure becomes BSDF:** pile becomes fuzz plus anisotropy; foliage canopy becomes the forest aggregate.
- **Subsurface fades into diffuse** when the scattering radius drops below a pixel.

**Test:** the mean-appearance test (render where near and far paths both apply, compare) runs over the OpenPBR example materials and the terrain palettes.

## 11. Storage, binding and custom materials

- **Parameters:**
  - one structured buffer per shading model, indexed by material ID;
  - layouts generated from Rust structs with `encase`;
  - OpenPBR's parameter set is large, so parameters are split into hot fields (always read) and per-layer blocks read only when that layer is active.
- **Textures:** one bindless table; materials store indices.
- **Samplers:** a small shared table (Apple7/8 GPUs allow 996 samplers).
- **Without binding arrays:** texture arrays by format and size class, or atlases (`etagere`), behind the same lookup function.
- **Formats:** BC on desktop, ASTC on Apple and mobile GPUs, from KTX2. `intel_tex_2` compresses BC offline; ASTC tooling is to evaluate.
- **LUTs:**
  - energy compensation for GGX and for each layer type;
  - LTC tables for sheen and area lights;
  - SSS profiles.

  They are generated offline by our tools, versioned, and their generator is tested against the reference renderer.

**Custom materials:** a user defines a parameter struct and a WESL function that **fills the layer stack**. They get lighting, layering, subsurface, shadows, every output and the reference path for free.

```rust
#[derive(MaterialParams)]
struct LavaParams { glow: LinearRgb, crust_roughness: f32, crust: TextureRef, flow_speed: f32 }
```

```wgsl
fn evaluate_surface(input: MaterialInput, params: LavaParams) -> SurfaceSample { ... }
```

- Registration declares its stack profile, passes and vertex layouts, so its pipelines join the manifest.
- No node-graph editor (decided 2026-12-10).

## 12. Parity with the reference renderer

- The layered BSDF, LUT generators and `SurfaceSample` exist in WGSL (GPU) and Rust (CPU path tracer).
- **BRDF parity:** both versions are evaluated on the same random inputs; they must match within tolerance.
- **Material parity:** every OpenPBR example material and every shipped material is rendered by each real-time tier and the reference. The error per material is tracked over time.
- Custom materials without a Rust mirror render in the reference as their stack's base parameters, labelled as approximated.

## 13. Lighting: ported from Bevy

| Area | Bevy source (0.20.1) | Notes for the port |
|---|---|---|
| BRDF building blocks: Burley diffuse, GGX with correlated Smith, multiscatter, clearcoat, anisotropy, transmission | `bevy_pbr/src/render/pbr_lighting.wesl`, `pbr_functions.wesl` | Becomes the lobes inside our layer stack |
| Punctual lights, clustered forward | `clustered_forward.wesl`, `bevy_pbr/src/cluster`, `bevy_light/src/{point,spot,directional}_light.rs` | Light positions in render space; clusters per view in the batch |
| Rect area lights (LTC) | `pbr_lighting.wesl` (`ltc_*`, `rect_light`), `bevy_pbr/src/ltc` | Area lights must light every layer |
| Shadows: cascades, filtering, contact shadows | `shadows.wesl`, `shadow_sampling.wesl`, `bevy_light/src/cascade.rs`, `contact_shadows.rs` | Cascades from orbit to ground (open) |
| Ambient: environment maps, light probes | `bevy_pbr/src/environment_map`, `light_probe`, `pbr_ambient.wesl` | Image-based lighting through layers uses the same albedo LUTs |
| SSAO, SSR, volumetric fog | `bevy_pbr/src/{ssao,ssr,volumetric_fog}` | Seeds from the explicit frame seed |
| Atmosphere (Hillaire) + lighting coupling | `bevy_pbr/src/atmosphere`; `sample_transmittance_lut` in `pbr_lighting.wesl` | Port lighting and atmosphere together |

**Not in Bevy, from other sources:**
- OpenPBR layering (ASF reference graph);
- LTC sheen (Zeltner, Apache-2.0);
- separable SSS (Jimenez, BSD-style);
- Belcour's layered operators (from the paper).

**Porting rules (unchanged):**
1. Render-space positions.
2. No Y-up assumptions.
3. Explicit seeds.
4. Our bindless tables and view array.
5. Keep every notice: Bruneton BSD, SMAA, AMD CAS, Playdead TAA, Stachowiak SSR, now also Separable SSS and LTC sheen.
6. Compare each port against its source.

**Sunlight:** star illuminance from the simulator's flux and luminous efficacy, attenuated by atmospheric transmittance.

The bigger open lighting questions (indirect light, distant shadows) are in [lod-and-detail §10](lod-and-detail.md#10-lighting-what-the-images-need).

## 14. Where simulator materials get their look

The simulator's material database has mineral mixtures, class and porosity, and **no** appearance data (verified).
- An editable **appearance table** (TOML) maps simulator materials to OpenPBR terrain layers.
- `planet-adapter` ships placeholder defaults, clearly labelled.
- Porosity feeds wetness directly (§7).
- Deriving appearance from mineralogy, and spectral reflectance, are future hooks.

## 15. Open questions

1. ~~Custom materials: node graph?~~ **Decided 2026-12-10: no node editor.**
2. **High-tier layering method:** Belcour 2018 vs albedo scaling with better LUTs. Decided by parity error **and** mid-tier frame cost.
3. **Opaque path:** visibility buffer + material resolve vs forward+ vs deferred. Subsurface (diffuse/specular split) and fat layered parameters push toward a visibility buffer, which the virtual-geometry path also uses. One connected decision (core-model §11).
4. **Terrain layer limit** and texture budgets per tier.
5. **ASTC tooling.**
6. ~~Fibre-level cloth on the mid tier?~~ **Decided 2026-12-10 (real-time games): no.** Shells + fuzz + weave maps are the game path on every tier. GPU fibres are a later high-tier option for close-ups (character clothing, cutscenes).
7. **Layer-stack frame budget:** what the "full" profile class costs on the mid tier, measured in a lab experiment before the stack is promoted to core.
