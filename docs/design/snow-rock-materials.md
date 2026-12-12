# Snow and limestone material functions

Status: **design contract, before implementation** (2026-12-13). This document fixes the split of responsibilities before code. When the implementation lands, update this file with the measured evidence rather than rewriting history.

Scope: reusable material evaluation for the alpine snow-and-rock work in plan `snow-panorama.md` §3 and step 9. This is not the snow-formation simulator, the terrain streaming system, or a private renderer.

## Evidence being designed for

The reference study of `reference-images/snow-covered-alpine-ridge-panorama.png` is display-processed evidence, not a physical calibration. Its stable requirements are:

- sunlit snow is bright but not featureless: linearized luminance RMS detail in annotated sunlit snow falls from about `0.041` at a 2 px scale to `0.023` at 32 px;
- shadowed snow keeps at least as much detail (`0.052` to `0.029` over the same scales) and never reads as black;
- pooled shadowed/sunlit display luminance ratio is about `0.36`; this is a diagnostic only, never a shader multiplier;
- shadowed snow is blue in linearized display colour (blue/red about `1.78` versus about `0.99` sunlit); the blue belongs to illumination, not to a blue snow albedo hack;
- exposed limestone in the near massif is dark grey-brown, broken into strata and fracture bands; snow remains on ledges and partly buries steps;
- the binary display classifier in the annotated near mountainside assigns about 35% snow and 65% rock, with 12% low-confidence mixed pixels. It is a cover diagnostic, not geological truth.

Literature constraints used by the design:

- visible pure-snow reflectance depends only weakly on grain size, while near-infrared reflectance depends strongly on it; visible grain effects are still nonzero and increase with age/coarse grains;
- snow grain effective radius is the volume/projected-area optical radius, not a sieve diameter;
- Libois et al. recommend absorption enhancement `B ≈ 1.6` for snow grains; crystalline-cloud/snow geometric asymmetry is commonly around `g ≈ 0.75`;
- visible-light snow is multiply scattered and close to Lambertian on natural rough surfaces. Forward scattering becomes important mainly for coarse/crusted snow, grazing illumination, thin snow and shorter optical paths; it is not a licence for a large universal glossy boost;
- measured and kernel-model snow BRDF corrections are directional, but any correction used in the energy-conserving stack must not increase hemispherical reflectance.

## Architecture split

The existing three-function architecture is retained.

### `crates/shaders`: layer response only

The response layer owns the finite snow slab and its energy behaviour. `EnvLayer` gains only optical response fields, not formation state:

- `normal`: the snow surface/interface normal. A zero vector means “inherit the geometry normal”. Non-zero normals let wind ripples, compacted surface crust and subpixel-filtered relief shade snow without incorrectly rotating the rock substrate beneath thin coverage;
- `scattering`: transport scattering coefficient of the snow volume, in `m^-1`;
- `forward`: first-order forward-redistribution strength in `[0, 1]`, derived by material code from grain/crust state.

These fields are response fields. They do not expose density, grain radius or crust directly to lighting. This keeps the response independent of the snow-formation model.

The Kubelka–Munk slab uses `scattering · thickness` for optical depth. The previous fixed `300 m^-1` remains the compatibility/reference value used by `EnvLayer::snow`; explicit snow material evaluation computes its own coefficient.

The directional volume correction is the reciprocal tangent-correlation redistribution

```text
tangent_dot = clamp(dot(l, v) - dot(n, l) * dot(n, v), -1, 1)
shape       = 1 - forward * tangent_dot
```

For fixed `l`, `tangent_dot` has exactly zero cosine-weighted hemispherical mean over `v`: the `dot(l,v)` and `dot(n,l) dot(n,v)` hemispherical integrals cancel. Thus the correction redistributes volume energy toward the forward horizontal direction without changing the slab's hemispherical reflectance. It is intentionally a first-order correction, not a Henyey–Greenstein BRDF pretending to be exact after multiple scattering. Indirect hemispherical evaluation remains Lambertian because the correction's mean is zero.

### `crates/material`: physical parameters and procedural detail

The material crate owns reusable functions that turn physical snow/rock inputs into the bounded layer stack. They are callable by terrain, mesh fixtures, visibility resolve and ray hits. They do not own bindings or a terrain pass.

Planned modules:

- `material::noise`: deterministic lattice noise with analytic spatial gradients, mirrored in Rust and WGSL; explicit footprint filtering helpers;
- `material::snow`: snow formation input contract, optical mapping, surface detail and `apply_snow`;
- `material::rock`: limestone strata/fracture evaluation in stable volumetric material coordinates.

The material point is a `Dual3` in **stable material/body-local metres**, with explicit screen derivatives. It is not the render-space `SurfaceInput::position`: render space is camera-centred and procedural detail would swim as the camera moves. Producers must supply this point and its derivatives explicitly. For terrain the intended coordinates are body-local metres; for a mesh fixture object- or instance-space metres are acceptable if documented and stable.

### What terrain and formation own

The snow-formation workstream owns mass transport, settlement, crust evolution, wind redistribution and the depth/density/grain fields. Terrain owns storage, interpolation, displacement, page filtering and normals. The material functions consume their output; they do not infer snowfall from altitude or slope.

The production terrain code currently being built by another agent has the same first four point-state fields as this contract (`depth_m`, `density_kg_m3`, `grain_radius_m`, `crust`). That is intentional compatibility. This work must not edit `crates/terrain`.

## Snow input contract

Point state:

| field | units / range | meaning |
|---|---:|---|
| `depth_m` | metres, finite, `>= 0` | settled snow depth above bare ground along the terrain displacement direction. The same depth drives geometry, normals, shadows and material state |
| `density_kg_m3` | kg/m³, finite, positive | bulk mass density after compaction; mass per area is `density · depth` for a vertically simple column |
| `grain_radius_m` | metres, finite, positive | effective optical radius: volume/projected-area-equivalent radius, not sieve diameter |
| `crust` | `[0, 1]` | surface crust state/coverage produced by melt–refreeze or wind densification; not wetness |

Recommended physical validity range for production content is density `20..917 kg/m³` and grain radius `10 µm..10 mm`; the validator may accept the wider finite positive range but should flag implausible values in tooling rather than silently clamping them.

Aggregated state:

| field | meaning |
|---|---|
| `coverage` | horizontal fraction of the filtered footprint with snow present |
| `covered_depth_m` | mean optical/geometric depth conditional on snow being present |

At an unfiltered point sample, `coverage` is exactly 0 or 1 and `covered_depth_m == depth_m`. A coarse page or far-field producer must not average depth linearly into a uniform veneer: it must preserve the covered fraction and conditional covered depth, or a richer depth distribution when one becomes available. This is the contract boundary that separates uniform thin snow from patchy snow. Both are physical and both are representable:

- uniform thin snow: `coverage = 1`, small positive `covered_depth_m`, finite-slab transmission exposes rock;
- patchy snow: fractional `coverage`, possibly with deep snow inside the covered fraction;
- both can occur together.

If the current terrain storage can supply only point state, the integration is still correct at unfiltered resolution but its far-field thin-snow statistics are incomplete. That is a known integration limitation, not something material code may hide by a cosmetic lerp.

## Snow optical mapping

Snow optical parameters are computed from physical state with explicit constants:

```text
C       = density_kg_m3 / ice_density_kg_m3       // ice volume fraction approximation
sigma_e = 1.5 · C / grain_radius_m                 // geometric extinction scale, m^-1
S       = (1 - g) · sigma_e                        // transport scattering coefficient, m^-1
K_c     = B · alpha_ice,c · C + impurity_absorption_c
q_c     = K_c / S
a_c     = 1 + q_c
rho_c   = 1 / (a_c + sqrt(a_c^2 - 1))              // exact stable deep KM albedo
```

Defaults: ice density `917 kg/m³`, `B = 1.6`, `g = 0.75`, impurity absorption zero. Representative visible ice absorption coefficients are used at roughly 600/550/450 nm for linear RGB channels. This is a three-channel production approximation, not spectral rendering. Because pure ice absorption is low in the visible, pure-snow deep albedo remains high and slightly blue; grain radius changes it modestly, while density mainly changes optical depth through `S`. Impurities are explicit bulk absorption coefficients, not an albedo tint.

The empirical forward strength is bounded to at most `0.3`, consistent with the visible-light evidence that natural rough snow is nearly Lambertian:

```text
grain01 = smoothstep(0.15 mm, 1.5 mm, grain_radius)
forward = min(0.3, 0.04 + 0.14 · grain01 + 0.10 · crust)
```

Fresh fine snow is nearly isotropic. Coarse, aged or crusted snow receives a bounded forward redistribution. This parameter is measurable in the direct/indirect agreement and furnace tests; it is not an artistic brightness control.

The crust/density dependent interface roughness is a prior in the material parameters, then procedural unresolved normal variance is folded into it in slope-variance space. Crust lowers roughness; loose granular snow raises it. There is no discrete unfiltered sparkle path at subpixel scale.

## Filtered snow detail and glints

Snow detail has three physical components:

1. wind-directional ripples/sastrugi, in stable material coordinates;
2. fine granular height noise;
3. crystal-facet glints.

The glint model is a filtered statistical microfacet model. Near the viewer, a world-anchored lattice of facet slope perturbations can replace part of the snow normal. Once a glint cell approaches the pixel footprint, its contribution fades continuously and its slope variance is folded into the snow interface roughness. The target transition is full detail when the feature is at least two pixels wide, zero residual noise when it is one pixel or smaller, with the slope variance retained in roughness. There is no popping grid-scale change, no camera-space quantization and no crawling cell pattern.

This means distant sparkle is the correct mean directional specular energy rather than individual noisy bright pixels. Macroscopic close-up glitter with exact crystal shapes, multiple internal reflections and bloom is outside this step; the statistical model is the production representation for terrain-scale rendering.

Broad folds, tracks and compaction scars are geometry/surface-state detail owned by formation and terrain. The material function does not invent ski tracks. It accepts the displaced surface normal/depth already produced from the one depth field and filters only residual subpixel relief.

## Limestone input contract and detail model

`evaluate_limestone` fills the base layer stack from stable volumetric material coordinates. Inputs include:

- bedding-plane normal in the same stable material frame;
- a joint direction/reference vector, orthogonalized deterministically;
- bedding spacing and relief strength;
- joint spacing, width/depth and strength;
- mineral base colour and weathering variation scale/strength;
- grain scale/height and base roughness;
- a deterministic seed.

The model is volumetric procedural detail rather than a heightfield UV texture:

- strata are periodic/differential bands along the bedding normal, warped by low-frequency noise;
- two orthogonal joint systems create narrow directional crevices, jittered and amplitude-modulated by noise so the pattern does not read as a stamped texture;
- multiscale granular noise perturbs normal and roughness;
- mineral/weathering noise modulates colour independently of fracture darkening.

Because the scalar fields are volumetric, vertical faces do not suffer heightfield UV stretching. This is the “triplanar or better” path: no projection seam is introduced in the first place. Noise octave amplitudes are filtered by the explicit footprint. Unresolved normal variance is folded into roughness using the same slope-variance rule as snow.

Bitmap limestone albedo/normal textures are intentionally not required. The current material texture system has one shared transform and four slots; depending on it for hero terrain would hard-code a limitation. Procedural volumetric detail is also the correct fallback on steep terrain. Texture layers can later replace or modulate these scalar fields through the same input contract.

## Transition semantics

`apply_snow` never blends snow colour with rock colour. It writes a snow `EnvLayer` above the evaluated substrate. The layered response supplies the physics:

- finite thin snow transmits and couples to the rock response through the Kubelka–Munk slab;
- fractional coverage is horizontal area mixing;
- the snow interface reflection uses the snow normal/roughness;
- rock detail remains geometrically visible through shallow snow because depth transmission is finite;
- deep snow becomes optically opaque without a threshold pop.

This is the required physical transition. Any additional wetting, meltwater or dirt layer is a separate environment-layer kind and is explicitly out of scope here.

## Lighting and integration requirements

Lighting requirements:

- direct lighting must call the same `layered_reflection` for forward, visibility resolve and ray-hit paths;
- indirect lighting must consume all six indirect lobes, including `env0` and `env1` (now true in the lighting crate and must not regress);
- specular horizon fade must use the surface geometry normal while each environment lobe carries its own dominant direction;
- blue shadowed snow must come from sky illumination and visibility, not from blue albedo;
- area/path-traced lighting eventually needs sampling and interior answers. Those response entries are still absent and are a known limitation.

Terrain producer requirements:

1. supply stable body-local material positions with explicit screen derivatives;
2. displace geometry, normals, shadows and queries by the same snow depth passed to material evaluation;
3. preserve snow coverage/conditional-depth statistics when filtering or mipmapping state;
4. supply geologic bedding/joint orientation fields where limestone varies spatially;
5. do not interpolate crust/density/grain linearly across bare/snow boundaries without a coverage-aware rule;
6. keep deterministic seeds stable across streaming levels so detail does not crawl.

Mesh fixture requirements are the same except object/instance space may be the stable material frame.

## Validation, conformance and evidence requirements

Before acceptance the implementation must provide:

- exact CPU/WGSL mirrors for noise, snow optics/detail/application and limestone evaluation;
- layer validation for invalid scattering, forward strength and environment normals in addition to the existing fields;
- direct and indirect GPU conformance over thin/medium/deep snow, fractional coverage, grazing angles, forward strengths and non-inherited snow normals;
- numerical evidence that the forward redistribution has zero hemispherical mean and does not increase snow furnace albedo beyond the existing bounds;
- filtering evidence that spatial mean colour remains stable as footprint scales from near to far, with roughness increasing as detail fades;
- reproducible high-sun, grazing-sun and skylight-only renders beside reference crops;
- GPU cost at 1920×1080 for representative bare rock, deep snow and thin-snow/rock mixtures;
- a written acceptance statement against plan §3/step 9, including limitations.

## Explicit non-goals and known limits in this design

- no snow-formation simulator, wind transport, mass balance or track authoring;
- no terrain pass integration and no modification of `crates/terrain`;
- no spectral rendering; three representative visible wavelengths are used;
- no lateral BSSRDF transport or pore-scale wet metamorphism;
- no discrete macro crystal rendering/bloom; glints are filtered microfacet statistics plus resolved near-field facet normals;
- no bitmap rock texture pipeline dependency;
- no correlation model between the two compact environment-layer slots beyond the existing statistical-independence rule;
- no mesh silhouette change from snow. Meshes need their own displacement/geometry contract before snow can affect their outline.
