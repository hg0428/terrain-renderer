# Sketch: materials

**This is a sketch.** What is built is described in [crates/shaders](../../crates/shaders/README.md) and [crates/material](../../crates/material/README.md). The rest records the direction for [foundations §8](../foundations.md#8-shaders-and-materials). It is not a contract.

## Built

- **A bounded layer stack.** Every material fills the same surface sample, and lighting consumes only that. The stack follows OpenPBR 1.1: a base that mixes metal, dielectric, subsurface and translucent; then thin film, an absorbing coat, up to two environment layers, and fuzz on top.
- **Generalized rock plan.** [rock-across-scales.md](rock-across-scales.md) sets out the owner-approved plan for generalized rock geometry, `planet-core` lithology mapping, hybrid micro-detail, cavity/micro-shadow lighting, and environment-layer coupling across all rock types and scales.
- **Lobes ported from MaterialX**, with energy tested by furnace renders.
- **Explicit derivatives.** Material code receives values with their screen derivatives and never uses implicit ones.
- **Snow as the first environment layer.** Snow is a finite Kubelka–Munk scattering slab under a rough dielectric air/ice interface, not a white tint. Coverage is horizontal area coverage with exact linear mixing; depth is physical metres; colour is the optically deep volume albedo. The response carries explicit transport scattering, an interface normal and a bounded first-order forward-redistribution strength. Unsupported environment kinds and malformed active snow are validation errors and render black rather than falling back to another material. Reusable procedural limestone/snow material functions exist in `crates/material`. A regional Explorer terrain path now uses them for authored alpine surfaces; final visual acceptance, mesh integration and general material-table dispatch are not complete yet.

## Direction

**Shading models.** Pipelines are per model, not per material: `Layered` (every OpenPBR material), `Terrain`, `Water`, `Foliage`, `Hair`, `Unlit`, and user-defined models. A custom material is a parameter struct plus one shader function that fills the layer stack. There is no node-graph editor.

**Permutations.** The stack is compiled in a few classes (for example simple, coated, full) so a simple material doesn't pay for layers it lacks.

**Terrain materials.** Each body has a palette of layers. Each tile carries the top few layer ids with weights, plus surface state (wetness, snow depth). Shading uses height-based blending, triplanar projection on steep slopes, stochastic tiling and detail normals near the camera. Far away, terrain shades with each layer's precomputed mean appearance under the same weights.

**Environment layers.** Weather and growth are physical layers on any surface, each with a coverage mask.

| Layer | Form | Coverage from |
|---|---|---|
| Wet film | Thin absorbing coat; darkens porous bases; puddles where thick | Wetness, porosity, flatness |
| Snow | Scattering slab; filtered statistical glint/facet response | Snow depth, slope, aspect, accumulation state |
| Frost | Thin rough scattering layer | Temperature, humidity |
| Dust, sand | Diffuse or fuzz-like layer | Deposition, upward exposure |
| Moss, lichen | Fuzz plus diffuse | Moisture, shade |

**Subsurface scattering.**

| Case | Method |
|---|---|
| Thick (skin, marble, wax, snow) | Screen-space diffusion of the diffuse lighting with Burley's profile. Needs diffuse and specular kept apart |
| Thin (leaves, paper) | Diffuse transmission with thickness |
| Reference | Random walk in the path tracer |

Write the diffusion filter from the papers. The reference implementation's licence would oblige every game to print its notice.

**Fabrics and fur.** Fuzz for velvet and dust (Zeltner's sheen, which OpenPBR uses). Anisotropic specular with weave maps for woven cloth. Shells for carpet and fur at mid range, fuzz far away. Strand hair is a later shading model.

**Far field.** Every material says how it looks averaged over a pixel: layer parameters are averaged by coverage, normal variance folds into roughness, fine structure becomes fuzz or anisotropy, and subsurface fades to diffuse when its radius drops below a pixel. Snow coverage averages linearly, but depth does not: snow transmittance is nonlinear in depth, so aggregation needs a depth distribution or precomputed aggregate reflectance/transmittance rather than only a mean depth. Snow surface mesostructure folds into interface roughness, never into volume albedo.

**Layering accuracy.** The real-time stack scales each layer by the albedo of the layers above it. The path tracer ([foundations §5](../foundations.md#5-one-way-to-ask-what-does-this-ray-hit)) measures how far that is from a true random walk through the layers. Belcour's 2018 method is the candidate if the error matters.

**Simulator materials.** The simulator's material database has minerals and porosity but no appearance. An editable table maps its materials to terrain layers.

## Open questions

- What the "full" stack costs per pixel on the M3 Max.
- How many terrain layers per tile each hardware tier can afford.
- Texture compression tooling for ASTC.
