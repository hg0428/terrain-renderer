# 0009: The lit path's contracts: groups, light data, shadow casters, the layered BSDF

- **Status:** accepted, 2026-12-11. Builds on 0003 (binding model), 0005 (core API), 0006 (graph), 0008 (opaque path and material contract).
- **Scope:** how a feature that draws lit surfaces gets lights and shadows without knowing the lighting feature, how shadow casters reach the shadow maps, and where each piece of shading code lives.

## Context

Decision 0008 fixed the stages (geometry → `SurfaceInput` → material → `SurfaceSample` → lighting → `LitSample`). Building the first lit features exposed what it left open:

- **Pass-set groups:** which features own which groups.
- **Feature communication:** features must not hold references to each other (0005 §5). Lighting owns the lights and shadow maps. Terrain, meshes and foliage own the geometry, which must both cast shadows and receive light.
- **The BSDF:** the BRDF port from Bevy fails energy checks. Its polynomial `f_ab` lets specular albedo reach 2.21 with f0 = 1, and its Burley diffuse reaches 1.56 at grazing angles (`crates/shaders/tests/brdf.rs` pins both numbers). OpenPBR's own model uses energy-preserving Oren–Nayar diffuse and compensated GGX.

## Decision

### 1. Four groups, each with one owner

| Group | Owner | Holds |
|---|---|---|
| 0 | `gpu` | Bindless textures and samplers (0003) |
| 1 | `render-core` | Views and frame constants (`gpu_view`) |
| 2 | `lighting`, in lit passes | Per-view light ranges, light records with their cascades, the shadow atlas |
| 3 | the drawing feature | Its instances, material parameters, anything else |

- Four is wgpu's default `max_bind_groups`, so this layout runs everywhere. It spends the last group WebGPU guarantees: 0003 §3 had reserved group 3 without naming a use, and this decision releases it (0003 is annotated; `gpu::MAX_PASS_SETS` is now 3). A later need for a group uses groups 4 and up where the hardware reports them, and stays optional.
- **Libraries never declare bindings in the drawing feature's group.** `material::openpbr` exports `openpbr_evaluate(input, params)`; the drawing feature declares its parameter table at a binding of its choosing and indexes it. A pass that evaluates two shading models, or keeps its instances at binding 0, then has no collisions.
- Passes that don't light (shadow casters, post) may use groups 2 and 3 for their own data.
- **Sharing group 2 without sharing objects:** `lighting` publishes the group's entries as a constant. Each drawing feature creates its own layout from them. wgpu deduplicates layouts with equal entries (measured on wgpu 31: two such layouts compare equal; `crates/gpu/tests/layouts.rs`). Sets are built in `execute` from graph resources through `PassContext::binding_set`, which also caches them.

### 2. Lighting publishes this frame's light data on the blackboard

- In the `Upload` phase, `lighting` does three things:
  - uploads the frame's light buffers;
  - clears the shadow atlas;
  - inserts `LightingFrame { ranges, records, atlas, atlas_size }` (graph handles) and `ShadowViews` into the blackboard. The gather sampler's table id is in the ranges buffer's header, so shaders need no extra binding.
- Every lit pass declares reads of those resources, so the graph orders it after the shadow passes. Nothing is ordered by registration.
- **The record layout is a contract**, versioned in `lighting`'s WGSL module (`lighting::lights`):
  - one record per (view, light): direction toward the light in that view's render space, illuminance × colour in lux, angular radius, and up to four cascades;
  - `ranges[view]` gives each view's first record and count.
- Lights are resolved per view because render space differs per view (0004): direction, illuminance and cascades all depend on where the camera is.

### 3. Shadow casters draw into an atlas that lighting allocates

- `ShadowViews` lists, per cascade:
  - the view;
  - the light record;
  - the cascade index;
  - its rectangle in a single `Depth32Float` atlas.
- It is a fixed-capacity, `Copy` value, as the blackboard requires: 64 entries, enough for 16 views × 4 cascades. More is reported as dropped, not silently clipped.
- **In the `Shadows` phase, every feature whose geometry casts shadows**:
  - draws depth into each rectangle (`set_viewport` + scissor, depth `Keep`);
  - reads the cascade's `clip_from_render` from the light record.
- **Why an atlas, not a texture array:**
  - one texture and one pass for every view and light;
  - no per-layer attachment views needed;
  - batched views and many lights pack into the same texture.
- **Reversed-Z orthographic cascades:** the atlas clears to 0 (far).
- **Filtering is gather-PCF:**
  - `textureGather` with an ordinary sampler from the bindless table, compared in ALU;
  - the same result as hardware 2×2 comparison filtering, on every backend;
  - it keeps raw depths for PCSS blocker searches.
  - `gpu` also gained comparison samplers (tested). They stay available to features that build their own sets. The graph's `PassBinding` must stay `Copy` (the explorer relies on it), so it can't carry a sampler object.
- **The cascade snap grid is anchored to a space at rest with the receivers** (`lighting::cascade`, tested a million kilometres from the anchor).

### 4. Where shading code lives

| Piece | Crate (level) | Why there |
|---|---|---|
| `Dual2`/`Dual3`, `SurfaceInput`, `SurfaceSample`, `LitSample` (WGSL + Rust mirror) | `shaders` (0) | The contract types. The CPU reference renderer needs the mirror. |
| BSDF lobes (`shaders::pbr::microfacet`, from MaterialX) and the layered evaluation (`shaders::pbr::layered`) | `shaders` (0) | Pure math with Rust mirrors, conformance-tested |
| Shading models, material parameters and handles, each model's `evaluate_surface` | `material` (3) | Owns material data. Its WGSL fills `SurfaceSample`. |
| Light records, shadows, `light_surface` | `lighting` (3) | Owns lights. Calls the layered evaluation per light. |
| Drawing (meshes, terrain, foliage) | level 4 features | Fill `SurfaceInput`; cast shadows |

### 5. The BSDF follows OpenPBR's reference, not Bevy's

- **Lobes** are ported from MaterialX's shader library (Apache-2.0), which implements OpenPBR:
  - energy-preserving Oren–Nayar diffuse;
  - GGX with height-correlated Smith;
  - energy compensation from an analytic directional-albedo fit;
  - dielectric and conductor Fresnel;
  - Zeltner sheen.
- **The Bevy port stays** (`shaders::pbr::brdf`), with its energy numbers pinned, as a comparison point. Lit features use the MaterialX lobes.
- **Energy is a tested property:**
  - furnace tests bound each lobe's directional albedo;
  - conformance tests bound GPU-vs-mirror error.

## Consequences

- The opaque path's first features (a mesh feature, then terrain) need no new mechanism: groups, the blackboard and the atlas cover lights and shadows.
- **Atlas resolution is shared.** Many views mean smaller maps. Per-view budgets and virtual shadow maps are later options; the `ShadowViews` contract survives both.
- **Casters draw once per shadow view.** With 16 views × 4 cascades that is 64 draws per caster batch. F6's GPU culling will cull per shadow view and share cascades between nearby views.
- **The blackboard holds `Copy` values only,** so lists are fixed-capacity. It originally held 32 bytes per value; `ShadowViews` (64 entries with matrices) needed more, so values now go into an arena that keeps its capacity: up to 64 KiB, 16-byte aligned, still allocation-free once warm (0006, settled 2026-12-11).

## Settled while building it (2026-12-11)

- **Built:** `shaders::surface` (the contract types and their mirrors), `shaders::pbr::layered` (the OpenPBR stack after `open_pbr_surface.mtlx`), `material` (OpenPBR parameters, handles, `openpbr_evaluate`), lighting's GPU side (records, ranges, the atlas, `light_surface` with gather-PCF), and `mesh`, the first lit drawing feature. `crates/mesh/tests/lit_scene.rs` renders a sunlit sphere on a plane and matches the mirrors per pixel (plane within 3.2e-4, sphere within 4.9e-3); the shadow is black, as it must be without sky light.
- **Group 3 was released** from 0003's reservation for the drawing feature (§1); `gpu::MAX_PASS_SETS` is 3.
- **Table samplers for pass-set textures:** the `gpu` prelude gained `depth_gather(t, smp, uv)` and `pass_tex2d_sample_{level,grad}`. They take a texture bound in a pass set and a table sampler id, so only the prelude names the table (0003 §4 still holds). wgpu accepts a filtering-table sampler with a depth texture for `textureGather` (`crates/gpu/tests/layouts.rs`).
- **PCF:** 3×3 bilinear taps from four gathers over a 4×4 block, kept inside the cascade's rectangle; normal offset and slope-scaled depth bias from the cascade's texel size and depth range; cascades blend across their overlap.
- **Disk lights:** a light's angular radius floors GGX roughness at √(angular radius), so no highlight is smaller than the disk. It changes the highlight's size, not its position (a representative point would do both).
- **Deviations from MaterialX that change results** (all measured, `crates/shaders/tests/{microfacet,layered}.rs`):
  - EON gets the signed l·v; MaterialX's wrapper clamps it, which added up to 12 % energy;
  - the thin-film Schlick branch uses R23 = F, not 0.5·F, which had halved the reflectance;
  - subsurface (not thin-walled) is energy-compensated Oren–Nayar in the forward path; the subsurface pass will scatter it.
- **Known gap, pinned:** with `specular_weight` 0 (an interface of index 1) MaterialX's throughput still uses the GGX albedo fit with F90 = 1, so a white base loses 26 % at n·v 0.2. Fixing it needs the dielectric albedo tabulated by index.

## Rejected

- **Bevy's global view-bindings group** (lights, shadows, fog and probes together, 39 bindings): it ties every feature to every other.
- **A texture array of cascades:** needs per-layer views. It also doesn't pack batched views.
- **Lazy pipeline creation for new permutations at run time:** 0005 §5 keeps pipelines in `register`. `Tonemap` builds every (format × operator) pipeline there, and an undeclared target format is an error naming it.
