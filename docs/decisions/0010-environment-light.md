# 0010: Environment light: SH for diffuse light, prefiltered probes for reflections, room for atmospheres

- **Status:** accepted, 2026-12-11. Extends 0009 (lighting's group 2). Builds on 0003 (binding model), 0005 (core API), 0006 (graph, now with subresource views).
- **Scope:** light that arrives from every direction around a view, such as the sky, a studio environment or starlight: how it is described, baked, bound and evaluated. Light from nearby geometry (AO, reflections of the scene, GI) is out of scope.

## Context

Until now, lit surfaces received only the directional lights, so anything in shadow was black. Every scene the renderer targets has environment light:

- the sky on a planet;
- earthshine on the Moon;
- an HDRI in a product shot;
- a sensor simulation's calibrated light dome.

The BSDF already splits its response into lobes for this (`layered_indirect` in `shaders::pbr::layered`: a weight, a lookup direction and a roughness per lobe, split-sum). What was missing:

- a description of the environment;
- a GPU representation that every lit feature can read;
- a bake from a radiance cube to that representation;
- the binding layout, fixed once so that consumers change once. Atmospheres, which come next, need two more bindings, so they are reserved now.

## Decision

### 1. One environment per view, described in nits in a space's axes

- `EnvironmentDesc { space, radiance, intensity }`, with three kinds of `Radiance`:
  - `Uniform(nits)`;
  - `Sh9` (band-2 real SH);
  - `Cube(Texture)`.
- An environment is created, changed and removed through the `LightQueue`, from any thread, like lights.
- Views choose one with `set_view_environment`. Otherwise they use the default (`set_default_environment`). With neither, a view has no environment light.
- **Units:** radiance is in nits, absolute like everything else in lighting. Exposure stays in the camera, so a sky and a sun in the same units stay consistent at any exposure.
- **Axes:** the environment turns with its space. Each frame lighting writes the rotation from render axes to the environment's axes into its slot. A planet's sky therefore stays fixed to the ground as the planet turns, while a starfield in an inertial space does not.
- **Limits:** at most 16 environments (`MAX_ENVIRONMENTS`). At most 8 of them can have a prefiltered probe (`MAX_PROBES`, 128² × 8 mips each, Rgba16Float, 8.4 MiB in total). Exceeding either limit is reported, not fatal: an environment without a probe falls back to SH for reflections.

### 2. Diffuse light from SH, reflections from a probe

- **Diffuse and fuzz** use SH irradiance / π: band l is scaled by Â_l / π = 1, 2/3, 1/4 (Ramamoorthi and Hanrahan 2001). This is exact for environments up to band 2. Above band 2 the Lambertian kernel has very little energy, so the error is small (the usual bound is about 3% of the irradiance).
- **Specular and coat** sample the probe at lod = roughness × (mips − 1). Mip m is prefiltered for OpenPBR roughness m / (mips − 1), with α = roughness². The probe is trilinearly sampled.
  - Without a probe, they read the SH, blurred toward the cosine kernel as roughness grows. That is exact for uniform and linear environments and an approximation otherwise, and it is documented as such.
- **Horizon fade:** a specular lookup direction that dips below the geometric normal fades out, as `saturate(1 + 1.1·dot(dir, n_g))²` (Jimenez et al. 2016). Light from below a surface cannot reach it, and this stops normal-mapped surfaces from reflecting the sky through the ground.
- **No occlusion yet:** there is no ambient or specular occlusion from nearby geometry. Concave geometry is lit as if open to the sky until GTAO lands. This is the largest known error in this path.

### 3. The bake runs in the frame graph, with subresource views

A cube source is baked once, in the frame it is created or set, by compute passes that lighting declares in the `Upload` phase:

1. **Measure, then resample** the source into a 256² capture cube, from the source mip whose texels match the capture's size.
   - The measure pass finds the brightest channel the resample will read, with an atomic max on f32 bits, and stores it in the environment's bake record.
   - The capture and the probe then hold radiance × `probe_scale`, a power of two that puts that maximum near 16,384.
   - NaN and infinity become 0, and stored values are clamped to f16's maximum.
2. **Box-downsample** the capture to 1², one mip view at a time.
3. **Prefilter** each probe mip with GGX importance sampling, filtered by solid angle (Křivánek and Colbert 2008), under the split-sum n = v = r assumption.
   - Mip 1 takes 256 samples per texel, and each rougher mip takes 4× more, up to 16,384.
   - Each mip has a quarter of the texels, so every mip costs about the same, and broad lobes read finer capture mips.
4. **Project** the capture's 64² mip to band-2 SH with exact texel solid angles, unscaled, written straight into the environment's SH slot.
   - At 16² a sun disc in the source landed up to half a 5.6° texel away from its true direction. That put 6.9% of band 0 into the wrong coefficients.

**Range:** f16 holds normal values from 6e-5 to 65,504. Skies span from starlight (1e-5 nits) to the sun disc in an HDRI (1.6e9 nits). The per-environment power of two keeps every bake inside f16 without losing relative precision; it is exact, so unscaling adds no error. Lit passes divide probe reads by it. The SH stays absolute, in f32.

**Sources:**
- Any float cube is accepted.
- Filterable formats (`Rgba16Float`, ...) are sampled as a cube.
- `Rgba32Float`, which an HDRI holding the sun needs (f16 can't store 1.6e9), can't use the bindless filtering samplers. It is read as a 2D array of faces with `textureLoad`, bilinear inside each face and clamped at the face edges, from the mip nearest the capture's size.
- **Contract:** a cube must not contain the sun disc when a directional light already stands for the sun, or the sun is counted twice.

Because a bake is ordinary graph passes, it is ordered before every lit pass by the declared accesses (`LightingFrame::declare`), with no special case.

**Why a bake and not a per-frame filter:** a dynamic sky (time of day, weather) needs re-baking. The bake costs about 30M texture samples. That is fine for a one-time bake, too much every frame. Dynamic skies will re-bake time-sliced (a few mips per frame) or at a lower capture size; that is a scheduling change, not a format change.

### 4. Group 2, layout version 2: seven entries, filled by helpers

| Binding | Holds |
|---|---|
| 0 | `LightRanges`: the header (adds the filtering sampler and the probe mip count) and, per view, `vec4u(first record, count, environment slot, 0)` |
| 1 | light records (unchanged) |
| 2 | the shadow atlas (unchanged) |
| 3 | `Environments`: 16 slots (rotation, probe index, intensity), then 16 × 9 SH coefficients |
| 4 | the probes, `texture_cube_array<f32>` |
| 5 | transmittance LUTs, `texture_2d_array<f32>`, one layer per atmosphere |
| 6 | atmosphere parameters, storage |

- Bindings 5 and 6 are placeholders until atmospheres land: one texel of transmittance 1 and a 16-byte buffer. They are fixed now so the layout changes only once.
- **Consumers stop listing entries by hand.** `LightingFrame::bindings()` fills the set, `LightingFrame::declare(pass)` declares the reads, and `SHADOW_RECORD_ENTRIES` / `shadow_record_bindings()` serve shadow casters that read records.

## Measured (Metal, M3 Max; `crates/mesh/tests/lit_scene.rs`)

- **Errors are counted in steps:** one f16 step of the expected value plus 1e-4 relative. The HDR target is Rgba16Float, and Metal's conversion can land a full step away.
- **White furnace,** uniform 20,000 nits, sun removed:
  - 15,752 plane pixels: worst 0.90 steps against the CPU mirror (`layered_indirect` and the same lookups);
  - 460 sphere pixels: worst 2.8 steps. The sphere is a 96-segment mesh, so its interpolated normals differ slightly from the analytic sphere;
  - the same numbers through the probe path (a uniform cube source, baked on the GPU).
- **SH sky** with all bands, in a space turned 90° about x: plane worst 0.89 steps, sphere worst 1.96.
  - Mutation check: rotating by the inverse instead fails with 988 steps.
- **Bake of a smooth, all-band cube sky:**
  - the GPU SH matches the CPU projection to 7.7e-4 of band 0;
  - irradiance matches to 7.1e-4;
  - each probe mip matches a 16,384-sample reference prefilter at texel centres within 0.10% (mip 0), 0.32% (mip 1) and at most 0.25% for mips 2–7.
  - With a fixed 256 samples, the rough mips were off by up to 1.8%. That is why the sample count grows per mip.
- **Extreme range,** with the bake finite in every mip:
  - a 5,000-nit sky holding a 1e9-nit disc, given as `Rgba32Float`: stored at 2⁻¹⁶, and the SH is within 2.7e-3 of band 0;
  - starlight at 1e-5 nits: stored at 2³⁰, and the SH is within 1.3e-4.
- **Reflections in a lit render** read the right probe at the right lod. Two cube environments exist, and the view uses the second (probe 1). Metal plane at roughness 0.12, metal sphere at 0.6. Predicted from two-mip reference mixes at lod = roughness × 7:
  - plane: worst 0.34%;
  - sphere: worst 0.73%.
  - Mutation checks: forcing lod 0 fails with 6.8% on the sphere; forcing probe 0 fails with 92%.

## Consequences

- **Every lit feature must bind 7 entries,** and `mesh` and `terrain` now use the helpers. `terrain` is untracked and no session claims it, so its migration was kept to the call sites: the two layouts, the opaque pass's declared reads and the two binding sets.
- `gpu` readbacks now refuse sources without `COPY_SRC` instead of returning zeros. A readback test silently read zeros before this, which is how the gap was found. A lost device is still reported first.
- The CPU mirrors in `lighting::environment` match `probe.wesl` and `lights.wesl`: `cube_direction`, `sh_basis`, `sh_project`, `sh_irradiance`, `sh_radiance` and `horizon_fade`. Tests and hosts that make SH themselves use them.

## Not done

- **Ambient and specular occlusion** (GTAO, or bent normals) are not done. This is the biggest gap.
- **The atmosphere:** transmittance LUTs per atmosphere, a sky-view LUT, sky rendering, aerial perspective, and capturing the sky into the probe.
- **Local reflection probes** (parallax-corrected boxes) and screen-space reflections are not done.
- **Dynamic re-bake scheduling** (time slicing) is not done.
- **Probe filtering for anisotropic lobes** is not done: lookups use the dominant direction and the effective roughness.
- **Ownership:** a probe slot is released only when its environment is removed or changed to a non-cube source.
