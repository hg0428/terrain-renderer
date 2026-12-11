# 0008: The opaque path's interfaces and the material contract

Status: **accepted 2026-12-11** (interfaces). The opaque path's *implementation* (visibility buffer encoding, resolve strategy) is still F10's measured decision; this record fixes what every material, lighting model and geometry path agrees on, so that decision can be made later without rewriting materials.

Builds on [materials.md](../design/materials.md) (layer stack, OpenPBR), [system.md §3.2](../design/system.md#32-the-frame-lifecycle) (frame order), [core-model §11](../design/core-model.md#11-open-questions) and the plan's rule that interfaces touching the opaque path are sketched before F10 freezes.

## Context

- Virtual geometry (F9) produces a visibility buffer: per pixel, a depth and a (cluster, triangle) id. Materials are then evaluated where no vertex shader ran, so there are no interpolated varyings and no 2×2 pixel quads. Implicit derivatives (`textureSample`, `dpdx`, `fwidth`) don't exist there. Nanite and Bevy's meshlet path both reconstruct the triangle per pixel and compute barycentric derivatives analytically (research notes 2026-12-11: Bevy `visibility_buffer_resolve.wesl` `resolve_vertex_output`, credited to The Forge; Nanite from secondary sources, the Karis slides still unread).
- Bevy shares one material path between forward and meshlet rendering by swapping the input struct and the texture call (`textureSampleBias` forward, `textureSampleGrad` meshlet). It left UV transforms without the derivative chain rule (a TODO in `pbr_fragment.wesl`): the gap appears exactly where a contract doesn't force it.
- Layered OpenPBR materials make G-buffers fat, subsurface needs diffuse and specular apart, and the whole frame must keep 32-bit-float-free positions (0004) and explicit seeds (0007).

## Decision

### 1. Three stages with fixed interfaces

```text
geometry ──SurfaceInput──▶ material ──SurfaceSample──▶ lighting ──LitSample──▶ view targets
(raster, resolve)          evaluate_surface             light_surface
```

1. **Geometry** produces a `SurfaceInput` per shaded point. Today: forward rasterization, whose fragment entry point fills it from varyings. Later: the visibility-buffer resolve, which fills it from the reconstructed triangle. Also the CPU reference renderer, from a ray hit with ray differentials.
2. **Materials** are one function per shading model: `evaluate_surface(input: SurfaceInput, material: u32) -> SurfaceSample`. They read their parameters from the model's buffer by `material` and textures from the bindless tables (0003). They know nothing about lights, passes or how the input was produced.
3. **Lighting** consumes only `SurfaceSample`: `light_surface(sample, view, lights) -> LitSample { diffuse, specular, emission, transmission }`. Diffuse and specular stay apart until composited (subsurface blurs diffuse only).

The same `SurfaceSample` feeds sensor outputs (albedo, normals, ids) and the reference renderer (materials.md §2).

### 2. `SurfaceInput`: values with their screen derivatives

```wgsl
// WGSL sketch; the shaders crate owns the real definition.
struct Dual2 { v: vec2f, dx: vec2f, dy: vec2f }   // a value and its change per pixel in x and y
struct Dual3 { v: vec3f, dx: vec3f, dy: vec3f }

struct SurfaceInput {
    position: Dual3,      // render space (camera at origin, 0004), metres
    normal: vec3f,        // interpolated geometric/vertex normal, render axes, unit
    tangent: vec4f,       // xyz render axes, w handedness; derived from position and uv derivatives when the mesh has none
    uv0: Dual2,
    uv1: Dual2,
    color: vec4f,         // vertex colour, or 1
    front_facing: bool,
    footprint: f32,       // world-space size of the pixel at this point (metres), for analytic filtering
    view_dir: vec3f,      // unit, from the point toward the camera
    instance: u32,
    material: u32,
    primitive: u32,       // triangle (or patch) id, for ids and stable per-primitive noise
}
```

- **Position derivatives are required,** not optional: triplanar terrain, procedural noise filtering and `footprint` all come from them.
- **The derivatives travel with the values** (`Dual2`, `Dual3`), and the shaders library provides chain-rule helpers (`scale`, `rotate`, `affine`, triplanar projection), so transforming a UV without its derivatives is a type error, not a silent mip bug.
- The struct may grow (more UV sets, curvature) by appending; materials that don't read a field pay nothing after inlining.

### 3. The derivative rule

Material code (any module in a material package, and everything it calls) **must not** use implicit-derivative operations: `textureSample`, `textureSampleBias`, `textureSampleCompare` (non-level), `dpdx`/`dpdy`/`fwidth` and their coarse/fine forms. Textures are read with `sample_2d(tex, smp, uv: Dual2)` (→ `textureSampleGrad`) or an explicit level. Quad and subgroup operations are also forbidden inside `evaluate_surface`: a resolve may run it on arbitrary lanes.

**Enforced, not documented:** pipeline creation checks the naga IR of every function reachable from a material entry and rejects these operations, naming the function. The forward path's fragment entry point (outside the material package) is the only place that may call `dpdx`/`dpdy`, to fill `SurfaceInput`.

### 4. Raster classes, declared at registration

| Class | What it allows | Path |
|---|---|---|
| `Opaque` | nothing beyond the contract | every path, including the visibility buffer |
| `Masked` | an opacity cutoff evaluated during raster | forward now; a programmable-raster bin later |
| `Deforming` | vertex displacement (wind, world-position offset) | forward now; programmable raster later |
| `DepthOffset` | per-pixel depth change (parallax occlusion) | forward only until F10 says otherwise |

The class is part of the pipeline key (materials.md §5). Only `Opaque` is guaranteed to stay cheap on every path. Transparent, volume and hair models are separate shading models with their own passes, not classes.

### 5. View targets: per-view HDR, then an output stage

Every view gets a standard set of graph textures, declared by `render-core` each frame and culled by the graph when unused (transients cost nothing unless a live pass touches them):

| Target | Format | Content |
|---|---|---|
| `color` | `Rgba16Float` | linear radiance × pre-exposure (below), alpha 1 |
| `depth` | `Depth32Float` | reversed-Z, infinite far (0004) |
| `motion` | `Rg16Float` | screen motion in pixels to last frame's position; 0 without history |

- Sized at the view's **render size**. Today that equals `ViewInfo::size`; dynamic resolution will make it smaller, and upscaling (F11/post) maps it to the output size.
- **Output stage:** a feature (tonemapping now, upscaling later) reads `color` and writes the host target inside the view's viewport. Nothing else writes host targets, which is what makes split screen, sensor atlases and upscalers compose (0005 §8 amendment). Lab features that write the target directly remain possible but don't compose.
- **Units and exposure:** shading works in physical units (lux for directional lights, candela for punctual, nits for emission; sun illuminance from the simulator's flux). Cameras carry exposure as **EV100**; the renderer computes `pre_exposure = 1 / (1.2 · 2^EV100)` (the saturation-based sensitivity convention, as Bevy and Frostbite) and every pass writing `color` multiplies by it, keeping half floats in range from starlight to sunlit snow. Histories store pre-exposed values and are rescaled by `pre_exposure / previous_pre_exposure`.

### 6. Phases order features

A frame is built in fixed **phases**, matching system.md §3.2: `Upload`, `Cull`, `Shadows`, `Opaque`, `Resolve`, `Lighting`, `Subsurface`, `Sky`, `Transparent`, `Post`, `Output`, `Overlay`. `build` is called once per phase a feature registered for, phases in that order, features in registration order inside a phase. A feature can contribute to several phases (terrain: `Cull`, `Shadows`, `Opaque`) without knowing which other features exist. `Phase` is `#[non_exhaustive]`; new phases are inserted by us, not by order-dependent user code.

### 7. What F10 still decides, by measurement

None of these changes §§1–6:
- visibility-buffer encoding (64-bit atomic min on Metal 3.1+/SM 6.6/Vulkan, or 32-bit with hardware raster only) and the fallback for devices without 64-bit atomics;
- resolve strategy (per-material full-screen pass with depth-equal, or compute shading bins);
- whether the resolve writes a packed G-buffer and lights deferred, or lights immediately per bin;
- whether forward rendering stays for small scenes and low-tier GPUs.

## Consequences

- Porting Bevy's PBR means splitting `pbr_input_from_standard_material` into our `evaluate_surface` (fills the layer stack) and `light_surface` (Bevy's `apply_pbr_lighting`, reworked for render space and the layer stack). Every texture read becomes `sample_2d` with derivatives. More work than a straight copy; the visibility buffer then needs no material changes.
- The forward path pays for derivative bookkeeping it could have got implicitly. Measured cost to be recorded with the first lit material; it is ALU on values already in registers.
- First-light's planet shader predates this and writes the host target directly; it stays a lab, and the terrain feature (F8/F11) replaces it.
- A shader-IR check (§3) becomes part of pipeline creation, so the shaders crate needs naga IR access: `gpu` already parses WGSL through naga via wgpu; the check runs in the shaders build step (see the WESL integration, pending its spike).

## Rejected

- **Materials as fragment shaders over varyings** (Bevy's forward model as-is): the retrofit F10 exists to avoid.
- **Unbounded material graphs or per-material lighting:** pipeline counts and G-buffer size become open-ended (materials.md §2).
- **A G-buffer fixed now:** would freeze layer-stack packing before the layered BSDF's tiers are measured.
- **Letting any feature write host targets:** breaks viewports, upscaling and sensor outputs as soon as two features do it.
