# material

Level 3 crate for materials. It owns the OpenPBR parameter record, material handles, the GPU table of records and the WGSL function that turns a record plus a `SurfaceInput` into a `SurfaceSample`. The types, the BSDF and the derivative rules are in the `shaders` crate (see its README). Lights and `light_surface` are in `lighting`.

## How it works now

**Parameters.** `OpenPbr` is the CPU description, with OpenPBR 1.1.2 names and defaults. Lengths are metres, emission is in nits, thin-film thickness in micrometres. It adds `porosity`, which is not OpenPBR: the pore fraction a wet film can fill. It covers base, specular (with anisotropy), coat, fuzz, thin film, emission, opacity and thin-walled.

**Texture slots.** Four, each optional: base colour (multiplies `base_color`, alpha multiplies opacity), tangent-space normal (scaled by `normal_scale`), roughness and metalness (glTF packing: green multiplies roughness, blue multiplies metalness) and emission (multiplies `emission_color`). One sampler serves all four. One UV transform (`uv = matrix * uv0 + offset`) applies to all of them, and only `uv0` is read. `TextureRef::new` fails for a texture without a bindless slot: it must be 2D, sampled and filterable float.

**GPU record.** `OpenPbrGpu` is 192 bytes (asserted at compile time). It mirrors `OpenPbrParams` in `openpbr.wesl` field for field. `flags` bit 0 is thin-walled. Bits 8 and up are the profile, which says which optional layers are active: coat, fuzz, thin film, anisotropy.

**Handles.** `Materials` is a render feature. `MaterialQueue` (cloneable, usable from any thread) creates, replaces and removes materials. A created handle is usable at once. Changes apply at the start of the next frame, in order. A removed material reads as a zeroed record (black, opaque). `Materials` publishes `MaterialFrame { openpbr }`, the table buffer, on the graph blackboard.

**Evaluation.** `openpbr_evaluate(input, params)` is the WGSL entry. Rust twin: `openpbr::evaluate`, compared with the GPU in `tests/openpbr.rs`. It transforms UVs with their derivatives, builds a frame from the normal and tangent (back faces flip the normal), applies the normal map, reads the textures with `sample_2d` (explicit gradients), and fills a `SurfaceSample`.

**Bindings.** The library declares none. The drawing feature declares the table at a binding in its own group 3 and passes `materials[input.material]`. `mesh.wesl` does this. `add_modules` registers `material::texture` and `material::openpbr` in a `ShaderLibrary`. `OPENPBR_PURE` names the function that `shader_checked` verifies has no implicit-derivative, quad or subgroup operations.

## Measured

- `tests/openpbr.rs` checks that the GPU result matches the Rust twin.
- `crates/mesh/tests/lit_scene.rs` renders a lit sphere and plane through `openpbr_evaluate` and compares them with the Rust twins per pixel. Tolerances are in that file.

## Not built / known limits

- One shader serves every material. Layers are run-time branches on the profile bits, not shader permutations.
- `OpenPbrParams` cannot set transmission, subsurface or environment layers (wet, snow, frost, dust, moss), although `SurfaceSample` carries them and the BSDF evaluates the environment ones. They need their passes first.
- Four texture slots and one UV set. `uv1` and vertex colour are in `SurfaceInput`, but `mesh` fills `uv1` from `uv0` and colour with 1. There is no separate coat normal map.
- The tangent comes from the mesh. Where it is zero or parallel to the normal, `openpbr_evaluate` picks an arbitrary tangent (Duff et al. 2017). Nothing derives a tangent from position and UV derivatives. Anisotropy and normal maps look wrong on meshes without tangents.
- No alpha test. Opacity is carried in `SurfaceSample`, but no pass discards on it, and there are no transparent, volume or hair models.
- No custom shading models. There is no registration of a user's parameter struct and WESL function. OpenPBR is the only model. The terrain model is not built.
- No material permutation or raster classes. Every material goes through the forward path.
