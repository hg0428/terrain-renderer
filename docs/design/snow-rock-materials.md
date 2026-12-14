# Snow and limestone material functions

Status: **implemented material library and regional Explorer terrain integration** (2026-12-12). See the [terrain implementation](../../crates/terrain/README.md#regional-alpine-materials) and [capture log](../plans/snow-panorama.md#capture-log). Mesh integration and material-table dispatch remain open.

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

- `normal`: the snow surface/interface normal. A vector whose squared length is at most 1e-12, including zero, means “inherit the geometry normal”; larger non-unit vectors are normalized. Non-zero normals let wind ripples, compacted surface crust and subpixel-filtered relief shade snow without incorrectly rotating the rock substrate beneath thin coverage;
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

Direct evaluation uses independent shading horizons for the buried substrate and the snow interface. This is required when wind or filtered relief makes a lit snow surface cover rock microstructure whose own normal faces away from the light. It is not a visibility model: cast shadows and geometric occlusion still belong to the caller. If the snow interface itself faces away from the light, its covered contribution is zero rather than leaking substrate illumination through an opaque slab. Because the interface normal is independent of the substrate frame, the interface tangent basis is re-orthogonalized with a stable fallback when the inherited tangent is parallel to it.

### `crates/material`: physical parameters and procedural detail

The material crate owns reusable functions that turn physical snow/rock inputs into the bounded layer stack. They are callable by terrain, mesh fixtures, visibility resolve and ray hits. They do not own bindings or a terrain pass.

Implemented modules:

- `material::noise`: deterministic lattice noise with analytic spatial gradients, mirrored in Rust and WGSL; explicit footprint filtering helpers;
- `material::snow`: snow formation input contract, optical mapping, surface detail and `apply_snow` / WGSL `snow_apply`;
- `material::rock`: limestone strata/fracture evaluation in stable volumetric material coordinates.

`material::feature::add_modules` registers all three shader modules beside `material::texture` and `material::openpbr`. `LIMESTONE_PURE` and `SNOW_PURE` name the entry points used by the shader-purity checker.

The material point is a `Dual3` in **stable material/body-local metres**, with explicit screen derivatives. It is not the render-space `SurfaceInput::position`: render space is camera-centred and procedural detail would swim as the camera moves. Producers must supply this point and its derivatives explicitly. The material frame must be rotationally aligned with render space and measured in the same metres; it may differ by a stable translation. This is not a limitation for rigid terrain or mesh instances: the producer can use world-oriented body/instance coordinates with the camera-centring translation removed. What the first contract does not support is a non-rigid or non-uniformly scaled material frame; that needs an explicit frame-transform extension rather than silent misuse. For terrain the intended coordinates are body-local/world-oriented metres.

Stability alone is not enough: the magnitude of the f32 material coordinate must also be small enough to represent fractions of the smallest requested feature. Dividing a metre position by a 1 cm feature size produces about 3,500 lattice cells at 35 m but ten million at 100 km; ordinary f32 lattice coordinates cannot support millimetre detail at planetary magnitude. Terrain/mesh integration must therefore derive local or periodic material coordinates from the high-precision fixed-point position before rounding to f32, while preserving exact continuity across whatever local coordinate tiles it chooses. Simply passing a huge body-local position is outside this contract even if that position is stable. The mirror stress sweep deliberately spans positions of roughly ±35 m; planetary continuity is a producer/precision problem, not something the material function can recover after precision has been discarded.

### What terrain and formation own

The snow-formation workstream owns mass transport, settlement, crust evolution, wind redistribution and the depth/density/grain fields. Terrain owns storage, interpolation, displacement, page filtering and normals. The material functions consume their output; they do not infer snowfall from altitude or slope.

Terrain provides the same four physical fields. The regional shader estimates coverage from unresolved pocket depth for simulation cell means. Point samples can select binary coverage.

## Snow input contract

Point state:

| field | units / range | meaning |
|---|---:|---|
| `depth_m` | metres, finite, `>= 0` | settled snow depth above bare ground along the terrain displacement direction. The same depth drives geometry, normals, shadows and material state |
| `density_kg_m3` | kg/m³, finite, positive when snow is present | bulk mass density after compaction; mass per area is `density · depth` for a vertically simple column |
| `grain_radius_m` | metres, finite, positive when snow is present | effective optical radius: volume/projected-area-equivalent radius, not sieve diameter |
| `crust` | `[0, 1]` | surface crust state/coverage produced by melt–refreeze or wind densification; not wetness |

The exact all-zero state is the production bare value, matching `terrain::SnowState::BARE`. Positive-depth snow, however shallow, must carry positive density and grain radius; zero depth with residual nonzero optical state is a validation error. `snow_optics` returns a finite inert placeholder for exact bare input only so inactive layers cannot become NaN payloads; it is never shaded because coverage is zero.

Recommended physical content range is density `20..917 kg/m³` and grain radius `10 µm..10 mm`. The validator enforces finite positive density no greater than ice and finite positive grain radius for snow; it does not silently clamp or reject every implausible-but-representable low density/grain value, so content tooling should flag values outside the recommended range.

Aggregated state:

| field | meaning |
|---|---|
| `coverage` | horizontal fraction of the filtered footprint with snow present |
| `covered_depth_m` | mean optical/geometric depth conditional on snow being present |

At an unfiltered point sample, `coverage` is exactly 0 or 1 and `covered_depth_m == depth_m`. A coarse page or far-field producer must not average depth linearly into a uniform veneer: it must preserve the covered fraction and conditional covered depth, or a richer depth distribution when one becomes available. Positive fractional coverage also needs conditional optical state: density and grain radius must describe the covered snow, and the `SnowState` passed with it must not be the exact bare zero state. `validate_snow_application` checks that combined contract. This is the contract boundary that separates uniform thin snow from patchy snow. Both are physical and both are representable:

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

Ripple phase is evaluated from the unprojected wind direction in the fixed material frame. Projecting the wind vector before the position dot product makes kilometre-scale phase depend on tiny surface-normal changes and produced contour rings on curved terrain. The geometric tangent projection still determines the visible surface slope; it is simply not allowed to rephase the fixed wind field. Ripple filtering also uses twice the footprint along the wind direction, so a sinusoidal train reaches full weight only at about four samples per cycle; this is intentionally stricter than the generic two-sample lattice-noise contract because phase warping and normal shading amplify near-Nyquist ripple error.

The glint model is a filtered statistical microfacet model. Near the viewer, a world-anchored lattice of facet slope perturbations can replace part of the snow normal. Once a glint cell approaches the pixel footprint, its contribution fades continuously and its slope variance is folded into the snow interface roughness. The target transition is full detail when the feature is at least two pixels wide, zero residual noise when it is one pixel or smaller, with the slope variance retained in roughness. There is no popping grid-scale change, no camera-space quantization and no crawling cell pattern.

This means distant sparkle is the correct mean directional specular energy rather than individual noisy bright pixels. Macroscopic close-up glitter with exact crystal shapes, multiple internal reflections and bloom is outside this step; the statistical model is the production representation for terrain-scale rendering.

The patchy ripple-train modulation is filtered too. It is broader than the ripples, but at distant footprints it eventually becomes subpixel. The material then converges to measured spatial first/second moments of the modulation distribution instead of point-sampling train presence as shimmer; the second moment preserves unresolved slope energy. The same treatment is used for joint-segment modulation in limestone, and positive oxide weathering converges to its nonzero spatial mean rather than disappearing. These are approximate low-pass/moment closures, but they remove the important incorrect alternatives: random subpixel modulation, or a far field that loses the mean weathering/fracture signal. Exact zero-weight phase or modulation lattice evaluations are skipped while their analytic/statistical folded contribution is retained.

Broad folds, tracks and compaction scars are geometry/surface-state detail owned by formation and terrain. The material function does not invent ski tracks. It accepts the displaced surface normal/depth already produced from the one depth field and filters only residual subpixel relief.

## Limestone input contract and detail model

`evaluate_limestone` fills the base layer stack from stable volumetric material coordinates. Inputs include:

- bedding-plane normal in the same stable material frame;
- a joint direction/reference vector, orthogonalized deterministically;
- bedding spacing and relief strength;
- joint spacing, width, depth, strength and unresolved crevice darkening;
- mineral base colour and weathering variation scale/strength;
- grain scale/height and base roughness;
- a deterministic seed.

The model is volumetric procedural detail rather than a heightfield UV texture:

- strata are periodic/differential bands along the bedding normal, warped by low-frequency noise;
- two orthogonal joint systems create narrow directional crevices, jittered by noise, with low-frequency presence and amplitude modulation so the pattern neither reads as a stamped texture nor persists as infinite perfectly uniform cracks;
- multiscale granular noise perturbs normal and roughness;
- mineral/weathering noise modulates colour independently of fracture darkening.

Because the scalar fields are volumetric, vertical faces do not suffer heightfield UV stretching. This is the “triplanar or better” path: no projection seam is introduced in the first place. Noise octave amplitudes are filtered by the explicit footprint. Directional fields do not use an isotropic footprint blindly: bedding uses the footprint component along the bedding gradient and each joint set uses the component along that joint direction. Thus strata parallel to the surface are not erased merely because a pixel is large, while strata intersected by a steep surface filter correctly. Joint presence/amplitude modulation is itself low-pass filtered toward its measured spatial moments, so distant rock keeps the mean fracture/roughness effect without sampling individual modulation noise. Positive oxide weathering likewise converges to its positive spatial mean. Unresolved normal variance is folded into roughness using the same slope-variance rule as snow.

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

1. supply stable body-local material positions with explicit screen derivatives, localized/periodized from high-precision positions so f32 coordinates resolve the finest enabled detail continuously;
2. displace geometry, normals, shadows and queries by the same snow depth passed to material evaluation;
3. preserve snow coverage/conditional-depth statistics when filtering or mipmapping state;
4. supply geologic bedding/joint orientation fields where limestone varies spatially;
5. do not interpolate crust/density/grain linearly across bare/snow boundaries without a coverage-aware rule;
6. keep deterministic seeds stable across streaming levels so detail does not crawl.

Mesh fixture requirements are the same. Object/instance coordinates must be world-oriented (or otherwise rotationally aligned with render space) and metrically uniform before they are passed as the material point.

### Current integration facts a producer must respect

These are facts about the current renderer snapshot, not permission to couple this crate to terrain internals:

- `material::feature::add_modules` already makes the procedural modules available to any production shader library. The missing production piece is validated invocation plus general dispatch/material-table representation, not shader-module registration.
- The existing material table is an OpenPBR-record table only. A production procedural-material path still needs an explicit parameter/dispatch representation rather than a private hard-coded terrain shortcut.
- `mesh.wesl` currently evaluates OpenPBR with camera-centred render-space `input.position`. That value has useful screen derivatives but is not a stable procedural coordinate value. Mesh integration needs stable object/body/material coordinates in addition to the render-space position.
- `terrain.wesl` reconstructs exact fixed-point grid positions before transforming them to render space, and `precision.wgsl` already provides stable fixed-point subtraction/cell/periodic coordinates. Terrain integration should derive material coordinates from those exact positions (or an equally stable producer contract), not from camera-centred fragment positions.
- Terrain's current snow interpolation depth-weights density/grain/crust and recovers conditional optical state. That is compatible with the material contract at point resolution. It is not aggregate horizontal coverage: depth interpolation alone still cannot distinguish uniform thin snow from patchy deep snow in a large footprint.
- Any frame whose orientation differs from render space needs either rotationally aligned material coordinates or an explicit frame-transform extension. Do not silently mix body-local noise gradients with render-space normals.

## Validation, conformance and measured evidence

The focused validation below measures the standalone library. Explorer captures measure terrain integration separately.

### CPU, GPU and energy evidence

- `crates/material/tests/procedural.rs`: 13/13 passing. The GPU procedural mirror sweep now uses 64 deterministic cases—16 each of lattice noise/FBM, limestone, snow in `env0` and snow in `env1`—with complete varied parameter records packed per case. It covers exact bare snow, thin/deep/fractional coverage, zero-amplitude detail branches, positions around ±35 m and footprints from about 0.1 mm to 1 m. Worst measured unit-scale `|GPU − Rust mirror|` on Apple M3 Max/Metal: **2.480e-5**; large scattering coefficients were within **0.498×** of their scale-aware tolerance.
- Input validation rejects negative/non-finite depth, residual optical state on exact bare points, positive coverage paired with bare optical state, non-positive or over-ice density, non-positive grain radius, invalid crust/coverage/covered depth, invalid optics constants, excessive octaves, invalid glint slopes, invalid limestone scales/colours/directions/joint widths/strengths/darkening/roughness/octaves.
- `thin_to_deep_snow_brightens_through_volume_transport_without_touching_the_substrate`: linear response luminance over dark limestone rises from bare **0.06082** to **0.08513, 0.15042, 0.24460, 0.27858, 0.28359** at depths 0.5 mm, 3 mm, 2 cm, 12 cm and 60 cm. The substrate record is bit-identical after application; the transition is volume transmission/coverage, not colour interpolation.
- `snow_forward_redistribution_is_directional_reciprocal_and_energy_bounded` in `crates/shaders/tests/layered.rs`: forward redistribution is directional and reciprocal; indirect evaluation is exactly unchanged. Measured directional furnace albedos at forward strength 0.3 differ from isotropic by only **-2.98e-6, +3.34e-6 and +7.75e-7** at `n·v` 0.2, 0.55 and 0.9, within the interface-selection error budget and with no energy creation.
- Snow grazing furnace worst direct albedo remains **1.0059** in the deliberately bounded legacy grid; the six-lobe indirect snow sweep sums to **1.0000** without thin film. Thin-film combinations have separate known indirect-split-sum errors documented in `crates/shaders/README.md` and are not snow-created energy.
- `tools/conformance/tests/layered.rs` on Apple M3 Max/Metal, 4096 deterministic cases including targeted edge cases: GPU/CPU worst margins were diffuse **0.011×**, specular **0.127×** and emission **0.169×** of their bounds; GPU coverage interpolation was **0.002×** its tighter algebraic bound. `layered_indirect.rs`: worst thin-film-active margin **0.253×**, otherwise **0.195×**; environment-lobe directions were within **0.195×** of bound. These sweeps include thin/medium/deep snow, fractional coverage, explicit scattering coefficients, forward strengths, non-inherited snow normals, a snow normal exactly parallel to the inherited tangent, grazing views and poisoned malformed inputs.

### Filtering evidence

- Limestone spatial mean colour sampled over a 48 m plane changed from `(0.26996, 0.22828, 0.18023)` at a 1 mm footprint to `(0.27007, 0.22838, 0.18032)` at 0.5 m and `(0.26946, 0.22804, 0.18033)` at 5 m. Worst 1 mm→5 m channel drift is **4.97e-4**; the regression bound is now 2e-3, not the earlier loose 1.8e-2. Mean roughness rises from **0.686** at 1 mm to **0.706** at 0.5 m and remains **0.704** at 5 m as unresolved relief is retained statistically.
- On a steep bedding-cutting plane, near/far mean-colour delta is `(5.05e-4, 4.54e-4, 3.99e-4)`, demonstrating directional footprint filtering rather than naive isotropic erasure.
- Snow detail filtering is spatially statistical at large footprints: at 5 m, folded slope variance is constant across the regression plane within **1e-7** instead of point-sampling subpixel ripple-train modulation, while resolved interface-normal deviation falls to zero. The measured 5 m mean folded variance in that test is **0.01401**.
- The filtering transition remains the design contract: full procedural detail when a feature is at least two pixels wide, zero residual noise at one pixel or below, cubic interpolation between. Ripple sinusoids use the stricter four-samples-per-cycle full-weight rule documented above. Subpixel detail is not sampled as noise; its slope variance or nonzero spatial mean is retained in roughness/colour. Noise evaluation is skipped only in the exact zero-weight limit, with the analytic/statistical folded contribution retained.

### Isolated visual evidence

`crates/material/tests/visual.rs` renders a reproducible analytic snow-covered limestone outcrop at 960×540 for fresh, wind-loaded and settled snow under high sun, grazing sun and skylight-only illumination, plus matte controls. Generate it with:

```sh
cargo test -p material --test visual write_material_demo_images -- --ignored --nocapture
```

Outputs and `README.txt` are written under `target/material-demo/`; reference crops are copied beside them when the ephemeral reference-study files exist. The display-encoded full-scene smoke means/variances are in that generated README. Current smoke-test values at 240×135 are high sun mean **0.7734** / variance **0.02788**, grazing **0.5185 / 0.02535**, skylight **0.3665 / 0.01978**, matte control **0.7704 / 0.00852**.

The same test has a controlled deep-snow measurement plane so formation patchiness does not confound material scale detail. Linear octave-band detail is defined exactly in `measure_plane_detail`: the 2 px band is `image − blur(1 px)` and the 32 px band is `blur(8 px) − blur(16 px)`, normalized by the fixed demo exposure. At 960×540 the current values are:

| case | mean | 2 px band | relative | 32 px band | relative |
|---|---:|---:|---:|---:|---:|
| fresh, high sun | 1.9745 | 0.02263 | 1.146% | 0.00888 | 0.450% |
| fresh, grazing sun | 0.4843 | 0.03589 | 7.409% | 0.01182 | 2.440% |
| fresh, skylight only | 0.2144 | 0.00058 | 0.271% | 0.00030 | 0.140% |
| wind-loaded, grazing sun | 0.4688 | 0.03398 | 7.248% | 0.02279 | 4.860% |
| settled, high sun | 1.9294 | 0.02528 | 1.310% | 0.01273 | 0.660% |

Interpretation matters. These are not direct matches to the reference panorama's display-processed absolute RMS values: the plane intentionally lacks formation-owned drifts, tracks, compaction scars, terrain shadows, occlusion texture and photographic noise. The measurements do show the required physical behaviour: wind-loaded snow gains broad directional detail at grazing incidence (4.860% versus 2.440% fresh), grazing light strongly amplifies resolved relief, skylight-only snow is smooth but nonzero, and high-sun detail remains bounded rather than sparkling noise. The outcrop renders supply the formation-proxy scene context; production terrain must supply real broad relief before reference-scale comparison is meaningful.

The demo itself is a single-ray analytic heightfield ray marcher with a simple sky and shadow ray. It is correct as isolated material infrastructure, but it is not a production terrain renderer: it has no production anti-aliasing, no real snow formation model, no terrain mesh/filtered normals, no atmospheric perspective and no production sky/occlusion. Residual close-range granular speckle, long redistribution-contour creases and sharp snow-edge sidewalls should be read as demo/input limitations first, not as evidence that production terrain should bake those artefacts.

### GPU cost evidence

`crates/material/tests/cost.rs` measures full-screen material evaluation plus one direct layered response at 1920×1080. It is a material-only compute microbenchmark, not production frame cost: no mesh/terrain visibility, depth, shadows, indirect lighting, textures, post-processing or pipeline overlap are included. Positions span 8 m across the frame, a near/macro footprint of about 4 mm per pixel, so this is a detail-heavy case rather than a distant-terrain average. The three modes are interleaved in back-to-back batches so clock ramping affects them equally; timings are Metal command-buffer marker spans on Apple M3 Max. Two measurements must not be conflated.

An earlier quiet run, before the late fixed-frame phase/fused-operation hardening, reported:

| case | median | min | max |
|---|---:|---:|---:|
| bare limestone | 0.988 ms | 0.969 ms | 1.235 ms |
| deep snow over limestone | 1.976 ms | 1.944 ms | 2.296 ms |
| thin mixed snow/limestone | 1.985 ms | 1.844 ms | 2.062 ms |

The final code could not be rerun on a quiet system because concurrent foreign validation work kept using the machine. Its latest contention-affected run reported:

| case | median | min | max |
|---|---:|---:|---:|
| bare limestone | 1.142 ms | 0.974 ms | 1.959 ms |
| deep snow over limestone | 2.311 ms | 2.076 ms | 2.825 ms |
| thin mixed snow/limestone | 2.316 ms | 2.109 ms | 2.698 ms |

External interference inflates execution time rather than reducing the work itself, so the minima are the least contaminated hardware-order evidence here (not strict theoretical lower bounds, because clocks and thermal state still vary): bare limestone remains about **1 ms**, and snow-covered evaluation about **2.1 ms** in this near/macro case. Whether the hardening changed true quiet median cost by the remaining few tenths of a millisecond is unresolved; do not use either median as a fixed production budget without a quiet rerun.

Repeated runs vary with GPU frequency/thermal state (bare medians around 1.0–1.3 ms and deep-snow medians around 2.0–2.4 ms have been observed). Runs overlapping other heavy GPU/CPU work have produced multi-millisecond medians and rare submission outliers far above those values, so only quiet-system runs are meaningful hardware-order evidence. Treat these as calibrated-order measurements on this hardware, not fixed budgets. The procedural detail cost is dominated by resolved lattice noise; exact zero-weight subpixel octaves, bedding/joint/ripple phases and modulation evaluations skip lattice noise while retaining folded statistical energy, and exact zero-coverage snow skips surface-detail lattice evaluation because its layer payload cannot shade. Material cost scales with producer-selected ripple/grain amplitudes and octave counts.

## Acceptance status

What is ready:

- the bounded snow environment-layer response, including scattering coefficient, interface normal and forward redistribution, with the measured small furnace/indirect deviations documented above;
- reusable deterministic limestone and snow material functions with CPU/WGSL mirrors and explicit derivative/filtering contracts;
- validation of physical input contracts and loud failure of malformed active layers;
- filtered normals/roughness that avoid camera-space implicit derivatives and subpixel noise popping;
- reproducible isolated visual and cost benchmarks.

What is not ready or not built:

- mesh integration and production material-table dispatch are open. The regional terrain pass calls the functions directly, but its current capture evidence does not close the final visual or performance gates.
- general multi-region planetary material-coordinate construction remains unsolved even though the regional terrain hook has one local frame. Camera-centred or huge-magnitude `SurfaceInput::position` values must not be used as noise coordinates;
- terrain filtering/mipmapping of snow coverage, conditional covered depth, density, grain and crust is unsolved. Linearly averaging depth into a uniform veneer would violate this contract;
- snow formation, wind transport, mass balance, crust evolution and track authoring are separate `crates/snow`/terrain workstreams;
- the demo's formation proxy is not evidence of final terrain silhouettes, snow-edge shape, shadows, anti-aliasing or reference-grade alpine composition;
- three-channel visible snow optics is a production approximation, not spectral validation; impurities are bulk coefficients rather than a full impurity/liquid-water model;
- lateral BSSRDF transport, pore-scale wet metamorphism, macro crystal geometry/bloom and mesh silhouette displacement remain outside this implementation.

## Explicit non-goals and known limits in this design

- no snow-formation simulator, wind transport, mass balance or track authoring;
- the reusable material-library step does not itself modify `crates/terrain`; the separate regional terrain integration is documented in `crates/terrain/README.md` and the capture log rather than being evidence for this library in isolation;
- no spectral rendering; three representative visible wavelengths are used;
- no lateral BSSRDF transport or pore-scale wet metamorphism;
- no discrete macro crystal rendering/bloom; glints are filtered microfacet statistics plus resolved near-field facet normals;
- no bitmap rock texture pipeline dependency;
- no correlation model between the two compact environment-layer slots beyond the existing statistical-independence rule;
- no mesh silhouette change from snow. Meshes need their own displacement/geometry contract before snow can affect their outline.
