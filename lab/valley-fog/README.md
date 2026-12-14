# Valley fog lab

This crate is an isolated, production-shaped valley-fog experiment. It is not a drop-in production
feature yet: the harness still owns terrain depth/radiance generation and the CPU reference, and
sun/terrain streaming update machinery is intentionally outside the lab. The renderer core in this
crate is nevertheless structured the way production integration should be structured, with no
private view-ray terrain interface in the low-resolution volumetric pass.

## Frozen candidate configuration

The validated real-time candidate is `IntegratorSettings::realtime()`:

| Setting | Value |
| --- | ---: |
| Volume resolution | full resolution / 4 in x and y |
| Fog primary nominal step | 128 m |
| Fog primary maximum steps | 320 |
| Fog vertical refinement step | 8 m of vertical motion |
| Air/aerosol nominal step | 1000 m, maximum 40 |
| In-volume lighting outside bake | 4 sun, 2 vertical direct samples |
| Surface fog lighting | 64 sun, 16 vertical direct samples |
| Volume terrain visibility | filtered 2048² orthographic shadow map |
| Validation surface visibility | exact heightfield oracle |
| Optical-depth/lighting bake | enabled |
| Sparse refinement | per pixel, no tile expansion |
| Optical-depth curvature trigger | 0.5 |
| In-scatter luminance curvature trigger | 0.015 |
| Exposure | 2.2e-5 |

The step cap is a numerical-performance bound, not a ray truncation: if it binds, the uniform
step length grows so the whole ray interval is still integrated. The 320-step cap preserves the
nominal 128 m step even for diagonal rays across the full 22×31 km fog bounds; measured validation
views stay below 18.4 km, so it does not change their cost. The integrator also has no
throughput early-out: dense rays are integrated to their actual termination depth rather than
artificially truncated once transmittance becomes small.

First-order variation is intentionally not a trigger by itself: bilinear reconstruction represents
planes exactly. The luminance trigger uses second differences, not the earlier broad first-gradient
term. Depth discontinuities use log-depth risk in the bilateral neighborhood and always trigger
full-resolution refinement when the low-resolution termination depth is materially unrepresentative.

## Runtime/data architecture

1. **Opaque input generation (validation only)** — `depth_prepass` intersects the validation
   heightfield and writes full-resolution opaque depth plus shaded opaque radiance. Production must
   replace this with its existing depth buffer and lit opaque framebuffer. Its cost is reported
   separately and is not fog marginal cost.
2. **Low-resolution volume** — `volume` runs at one quarter resolution. Each low-resolution ray is
   terminated by the corresponding centre texel of the full-resolution opaque-depth input, not by a
   private heightfield ray cast. It writes packed fp16 pairs: in-scatter RGB plus a spare channel in
   one `vec2u` (inscatter divided by 64), and spectral optical depth plus termination depth divided
   by 150,000 m in another. At 1920×1080/divisor 4 these two targets are 1.98 MiB total.
3. **Full-resolution composite** — `composite` bilaterally reconstructs luminance and optical
   depth, exponentiates optical depth after interpolation, selectively reintegrates only risky
   pixels at full resolution, and combines medium transmittance with opaque radiance.
4. **Direct control** — `render` remains as a full-resolution ablation/control path. It is not the
   production candidate.

Persistent data:

| Data | Dimensions/format | Approximate memory |
| --- | --- | ---: |
| Two-basin unit density | 256×96×192, interleaved f16 RG | 18.0 MiB |
| Unit optical depth | 256×48×256, f16 RGBA | 24.0 MiB |
| **Fog-owned persistent total** |  | **42.0 MiB** |
| Validation sun terrain shadow depth | 2048² f32 | 16.0 MiB |
| **Lab persistent total including shadow input** |  | **58.0 MiB** |

The shadow map is a terrain-lighting input rather than fog-owned memory; production should already
have an equivalent shadow atlas/cascade representation. It is included in the lab total so the
validation harness cost is not hidden.

The 256×48×256 optical-depth resolution is a measured quality/memory compromise. Horizontal
resolution matters most along the sloped sun rays; reducing the vertical dimension from 64 to 48
cost less than 0.02 percentage points of mean validation error in the measured views while saving
8 MiB, but 32 measurably regressed mean/p95 error in the validation views. The grid is still a
large static allocation; compression or sparse/bricked storage is a valid production optimization,
but the lab does not claim those savings without measuring them.

The optical-depth bake stores `(sun basin1, sun basin2, vertical basin1, vertical basin2)` for unit
valley strengths. Because extinction is linear in density strength, multiplying the reconstructed
unit optical depths by runtime strengths preserves independent valley control. The small height-
dependent aerosol is analytic and is not baked into those channels.

In this lab the lighting grid covers the entire density box, so the sparse 4/2 direct in-volume
fallback is effectively a boundary/streaming path rather than the normal dense-fog path. The
quality-scan comparison that forces it everywhere is therefore deliberately pessimistic; it is used
to measure how much work the bake is doing, not to claim the fallback is the candidate's normal
inside-volume behavior.

In-volume lighting uses the bake because direct optical-depth quadrature at every primary step is
too expensive. Opaque-surface lighting is different: there is at most one shaded surface per pixel,
so the validation harness uses the sparse direct 64-sun/16-vertical-sample quadrature for fog
attenuation and the exact terrain oracle for validation visibility. That choice keeps coarse bake
error out of the opaque input and makes the remaining image error a measurement of the volumetric
system. Production can use the same sparse interface, a higher-quality subset of its terrain
lighting/shadow system, or the bake where its error budget allows—but it must make an explicit
ownership choice rather than feeding clear-air terrain radiance into the composite.

The validation heightfield/noise/atmosphere tables are shared inputs rather than fog-owned memory.
At 1920×1080 the validation output, opaque depth, and opaque radiance targets add 94.92 MiB of
harness memory; those targets already exist in some form in a production frame graph.

## Production integration contract

Required inputs:

- full-resolution opaque depth, in the same camera/depth convention as the validation harness;
- full-resolution lit opaque radiance at the point fog composition happens. This radiance must
  already include the effect of fog on sun/sky illumination at the surface, or production must
  adopt the lab's explicit fog-aware surface-lighting interface; ordinary clear-air terrain
  radiance is not sufficient inside dense valley fog;
- camera, sun direction/illuminance, exposure, and shared atmosphere LUTs;
- terrain sun-shadow depth in an orthographic light-space basis;
- static or asynchronously updated two-channel fog density and unit optical-depth bakes;
- independent basin strength controls.

Required ownership decision: this pass integrates Rayleigh/Mie atmosphere, analytic aerosol, and
water-fog extinction/in-scatter in one unified medium march. If production already applies aerial
perspective in a separate atmosphere pass, enabling both will double-count air extinction and
in-scatter. The correct integration is either (a) let this unified pass own participating-media
composition or (b) move the fog density/lighting terms into the existing atmosphere/volume pass.
Do not simply add this as a post-process after an existing aerial-perspective pass.

Current limitations that must be solved before calling the feature production-complete:

- the lab terrain depth/color prepass is validation infrastructure, not the production terrain
  renderer interface;
- sun direction is fixed for a bake. Moving sun requires refreshing/reparameterizing the optical-
  depth bake or accepting a finite update cadence; terrain shadow depth itself is a normal shadow-
  map-style input;
- terrain is static in the bake/shadow inputs. Streaming or editing terrain requires the same kind
  of asynchronous shadow/bake update pipeline production terrain already needs;
- empty-space handling is only partial. Rays are split at the world fog box so clear atmosphere
  outside the box uses air steps, and the validation heightfield tracer uses hierarchical terrain
  block skipping, but there is no mipmapped/adaptive volumetric empty-space skipping inside the fog
  box. The clear control still pays measurable volume and composite cost; do not claim full
  volumetric empty-space skipping;
- the shading model for multiple scattering is an explicit one-stream approximation, not a full
  multiscattering solver;
- the illustrative terrain surface is deliberately simple. In particular its ambient term uses the
  atmosphere multiscattering field as an irradiance proxy rather than performing a separate cosine
  sky-irradiance integral. This affects the validation backdrop, not the volume-composition
  contract, and must not be copied as production terrain shading;
- the luminance-curvature refinement metric uses a fixed 2000 nit normalization floor chosen for
  this demo's sun/exposure range. It prevents black-sky ratios from exploding, but production must
  expose or derive that floor from its actual exposure/illumination units rather than treating the
  constant as universal;
- no temporal reprojection/accumulation is used. Motion evidence below is for the non-temporal
  candidate, so there are no temporal ghosting/trails by construction, but spatial noise/aliasing is
  not hidden by accumulation either.

## Validation truth model

There are two deliberately separate truth tiers:

1. **Algorithmic reference** — fine-step CPU integration using the same smooth production shadow-map
   visibility input. This is the default `validate` reference: nominal 9 m fog primary steps with
   a non-truncating 5000-step cap, 350 m air steps, and 1024/256 direct lighting quadrature. It
   isolates quadrature, bake, packing, reconstruction, and composition error without mixing in
   binary shadow representation error. The primary convergence ladder uses this convergent smooth
   input.
2. **Exact visibility audit** — `--exact-visibility-reference` uses the binary heightfield occlusion
   oracle in the CPU reference. This is much more expensive and is used at small resolution to audit
   the finite 2048² shadow map/PCF reconstruction. A pointwise binary oracle is not a complete
   physical pixel or sun-solid-angle truth, so this is an audit bound, not the only definition of
   correctness.

The CPU/GPU mirror consumes the same opaque-depth input read back from the validation depth prepass.
Small residual mirror differences are arithmetic/integration-order differences; edge-decision counts
are reported exactly rather than hidden. Both truth tiers also consume the same baked density and
atmosphere tables. Consequently validation measures integration/reconstruction of that finite scene
representation, not the artistic loss incurred by baking the original procedural density at
256×96×192; that resolution is part of the scene definition and would need a separate authoring-size
study before production use. A 38,400-sample jittered audit (`densityscan`) preserves mean density
almost exactly (0.6892 continuous vs 0.6890 baked in basin one), but local absolute density error
has mean/p95/worst 0.0139/0.0692/0.5360 in basin one and 0.0104/0.0537/0.4490 in basin two. Those
large local values occur where sharp inversion edges move by a fraction of a coarse horizontal
texel; they are authoring/filtering differences, not evidence of integrator error because both truth
and realtime integrate the same baked input.

## Current evidence

Final validated artifacts are under `target/valley-fog/` after running the commands below. The
numbers in the final report must be read with their resolution and truth tier; older experimental
results in the conversation history are not the candidate evidence.

All error numbers below are relative post-exposure luminance error unless stated otherwise. The
candidate settings are exactly those in the table above, including luminance-curvature refinement
trigger 0.015. No external product-specific numerical error or frame-time budget was supplied for
this experiment, so the tables are evidence for an integration decision rather than certification
against a production budget.

### 384×216 algorithmic-reference validation

| View | Mean | p95 | Worst | Surface-ray mean/p95 | Open-ray mean/p95 | GPU refined | CPU/GPU edge mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|
| outside | 4.1688e-4 | 1.3945e-3 | 9.7606e-3 | 4.9302e-4 / 1.5610e-3 | 2.9705e-4 / 9.6317e-4 | 58.0% | 48 |
| above | 4.3551e-4 | 1.5023e-3 | 6.9104e-3 | 5.6519e-4 / 1.9911e-3 | 2.7869e-4 / 6.4833e-4 | 34.7% | 0 |
| inside | 3.0062e-3 | 9.4717e-3 | 3.0159e-2 | 3.5305e-3 / 1.0398e-2 | 4.7687e-4 / 1.0362e-3 | 30.6% | 48 |
| descending | 7.2642e-4 | 2.0923e-3 | 1.4283e-2 | 8.7271e-4 / 2.5133e-3 | 5.4090e-4 / 1.0989e-3 | 40.0% | 32 |

CPU/GPU mirror mean error is 8.0e-5–3.2e-4 across these views. Mirror worst values are higher
(5.8e-3–8.8e-3) only where a borderline edge predicate flips one pixel between reconstruction and
sparse reintegration; there is no evidence of a systematic CPU/GPU integrator or composition bug.
The remaining descending mismatch count is a validation nuisance, not a production divergence: the
GPU path is the production-shaped path and both sides of the flip are close to the reference.

The divisor-1 full-resolution control at the same 384×216 resolution leaves the inside and
descending worst errors unchanged (3.0159e-2 and 1.4283e-2). It lowers the outside/above worst
errors only to 8.7364e-3/6.2444e-3 and has very similar means. Therefore low-resolution
reconstruction is not the dominant remaining error in the final candidate. The 0.015 luminance
trigger was chosen because 0.025 left avoidable unrefined low-res tails; lowering it to 0.015 moved
the candidate worst errors close to this full-resolution control for a measured sub-millisecond
composite cost increase.

The remaining error is mixed rather than attributable to one constant:

- Inside-view mean/p95 error is partly validation surface-lighting quadrature. A 192×108 scan with
  128/32 surface samples reduces inside mean/p95 from 2.9904e-3/9.4848e-3 to
  2.3344e-3/6.2489e-3, but does not move the worst pixel and costs roughly another 0.5–1.2 ms at
  1080p. Since opaque radiance is a production input owned by terrain/lighting, the candidate keeps
  the cheaper 64/16 validation input and reports the trade instead of hiding it in fog cost.
- In-volume baked lighting is not the dominant inside-view mean error: direct accurate lighting in
  the same scan leaves that mean essentially unchanged. Conversely, forcing the deliberately coarse
  4/2 direct fallback to replace the bake everywhere is catastrophically worse, so the bake is doing
  important work.
- Primary fog quadrature does contribute to worst tails. Full-resolution 32 m scans at 192×108
  reduce worst error from 2.4952e-2 to 1.9063e-2 inside and from 1.0120e-2 to 6.7386e-3 descending,
  but the 1080p performance cost is large (especially descending). Air scans show that the small
  mean improvement comes from relaxing the maximum-air-step cap rather than shortening the nominal
  1000 m step; the gain is only about 4e-5 mean in descending with no p95/worst improvement, so the
  tight cap is retained. The frozen candidate is therefore a measured cost/quality balance, not
  the most accurate setting the harness can represent.
- A probe at the worst 384×216 inside pixel (141,90) shows the same mixed behavior: realtime
  baked-medium inscatter is within about half a percent of the same primary integration using direct
  64- or 1024-sample lighting quadrature, while 16/32 m primary integration moves the medium closer
  to the reference. There is no evidence that a cheap lighting-bake fix would remove these tails.

### Reference convergence and optical-depth bake

Reference convergence at 96×54 on the hardest descending view, holding the fine direct lighting
quadrature fixed, is:

| Comparison | Mean difference | p95 | Worst |
|---|---:|---:|---:|
| 72 m vs 36 m primary | 9.5744e-5 | 2.5868e-4 | 9.7018e-3 |
| 36 m vs 18 m | 1.1591e-4 | 5.9025e-4 | 5.2840e-3 |
| 18 m vs 9 m | 4.7911e-5 | 2.7191e-4 | 1.9989e-3 |
| 9 m vs 4.5 m | 1.6058e-5 | 8.7315e-5 | 6.5446e-4 |

Thus the 9 m smooth-reference truth is not mathematically exact, but its remaining worst primary
uncertainty is about 6.5e-4, much smaller than the candidate tails being diagnosed. A separate
descending-view air ladder with the fog step fixed at 9 m and wide air caps gives worst differences
of 1.7459e-4 for 1400 vs 700 m, 7.0100e-5 for 700 vs 350 m and 2.7840e-5 for 350 vs 175 m. Smooth
air quadrature is therefore converged long before the much sharper fog density. The realtime air cap
is nevertheless a real cost/quality control on long post-fog sky rays; it does not truncate the ray,
but it does coarsen those low-density tails. The air ablation above shows that relaxing it has only
a small mean-quality effect in these views, so the tighter realtime cap is deliberate rather than a
hidden omission. The realtime and reference fog-step caps are non-truncating and sized beyond the
fog-box diagonal, so they do not secretly drop dense medium.

The final 256×48×256 lighting bake audit over dense inside-basin samples reports sun optical-depth
absolute error mean 0.0040, p95 0.0127, worst 0.0223; vertical optical-depth mean 0.0017, p95
0.0064, worst 0.0221. Sun/up transmittance absolute errors are at most 0.0139/0.0134. Relative sun
optical-depth error can be large where tau is small, but the radiometrically relevant transmittance
error stays small. The baked values are stored through the same f16 quantizers sampled by the GPU
and CPU mirror.

At 96×54, the exact-binary visibility audit reports:

| View | Mean | p95 | Worst |
|---|---:|---:|---:|
| outside | 4.7539e-4 | 1.7300e-3 | 1.0029e-2 |
| above | 3.2542e-4 | 1.1321e-3 | 1.2534e-2 |
| inside | 3.7110e-3 | 1.1581e-2 | 3.1336e-2 |
| descending | 1.0635e-3 | 3.4190e-3 | 4.9827e-2 |

These worst pixels cluster at ridge shadow silhouettes. The uniform full-terrain 2048² PCF map has
nominal 27.44×18.67 m texels; it has no wholly false lit/shadow classifications in the dense
`lightscan` samples (0/647 in both directions), but fractional visibility can differ from binary
truth by up to about 0.31 at a silhouette. This is a shadow-representation limitation to solve in
the production terrain shadow system, not evidence that the volume integrator is using the wrong
production interface.

### 1920×1080 performance, scaling and memory

Final interleaved timing on this validation machine (Apple Silicon/Metal debug build) used 11
frames per scenario, with scenario order rotated frame-by-frame to reduce GPU clock/order bias.
This is a shared, thermally varying development machine; later contended reruns were discarded and
these numbers should be treated as implementation-evidence timings, not a hardware benchmark.
The individual pass columns are serialized diagnostics submitted and waited on separately; they are
useful for attribution but are not strictly additive. “Marginal volume” is the more important
measurement: the low-resolution volume pass plus the full-resolution composite in one dependent
command buffer, excluding opaque depth/radiance because production already owns that input.

| View/state | End-to-end validation GPU | Opaque depth+radiance | Volume | Composite | Marginal volume |
|---|---:|---:|---:|---:|---:|
| outside, first basin | 7.753 ms | 3.672 ms | 0.840 ms | 3.170 ms | 3.815 ms |
| inside, first basin | 6.014 ms | 3.908 ms | 0.658 ms | 1.360 ms | 1.844 ms |
| descending, first basin | 8.170 ms | 4.223 ms | 0.989 ms | 2.884 ms | 3.697 ms |
| outside, clear control | 6.850 ms | 3.669 ms | 0.685 ms | 2.404 ms | 2.979 ms |
| inside, clear control | 5.665 ms | 3.898 ms | 0.540 ms | 1.129 ms | 1.491 ms |
| descending, clear control | 7.104 ms | 4.216 ms | 0.799 ms | 2.002 ms | 2.631 ms |

Because this unified pass also owns clear-air scattering, the clear controls are the right baseline
for incremental fog cost rather than zero. Repeated runs put the first-basin increment at roughly
0.84 ms outside, 0.35 ms inside and 1.07 ms descending in volume+composite cost. The remaining
clear-control cost is the price of the unified low-res atmosphere/medium path and reconstruction,
not valley density itself.

The production-shaped full-resolution volume scaling control reads the same opaque depth input but
integrates every full-resolution pixel. These scaling scans are comparative diagnostics rather than
a second hardware benchmark; the machine-noise caveat above applies even more strongly to them.
Low-contention full-resolution volume measurements span 8.1–9.1 ms outside, 5.6–5.8 ms inside and
10.0–10.9 ms descending (the upper values are post-early-out-removal minima in a noisier run).
Against the stable quarter-res candidate measurements above, that is roughly a 52–58% / 67–68% /
63–66% reduction in participating-media integration/composition cost. The end-to-end divisor-1
ablation is slower still at roughly 11.7–12.0/9.4–9.5/14.5–15.0 ms because it also performs a
private validation heightfield traversal and surface shading inside the same pass; use it as a
quality control, not as the production marginal-cost comparison. A half-resolution intermediate
configuration costs more than the selected quarter-res candidate in these views (combined
volume+composite about 4.47/2.92/4.45 ms), because the larger volume pass outweighs the lower
refinement fraction.

Quality-oriented step reduction is expensive. At 1920×1080, 32 m fog steps raise end-to-end GPU cost
to about 10.0/6.1/12.5 ms in the foggy outside/inside/descending views; 350 m air-step scans,
which also relaxed the air-step cap, cost about 9.2/6.7/9.5 ms. The inside view is least affected
by fog-step length because vertical refinement and short rays already dominate. These scans
motivated retaining the 128 m/1000 m candidate as the performance-quality balance rather than
pretending finer quadrature is free.

The sparse once-per-surface-pixel lighting quadrature is not free. Comparing the final 64/16-sample
surface setting with a 1/1 minimum control gives an approximate fog-aware surface-lighting cost of
0.2 ms in the clear outside view and 0.8–1.2 ms in foggy views. That number is less precise than the
candidate timings because the controls were separate runs on a thermally varying integrated GPU, but
it is the right order of magnitude and must be assigned to the terrain/lighting owner during
production integration. Increasing that surface quadrature to 128/32 adds roughly another
0.5–1.2 ms end-to-end in the same comparison style. The validation-only readback is about
3.7–4.9 ms per 1080p frame and is not a production frame cost. Host encode+submit time is about
0.18–0.30 ms in this harness.

Final device-memory accounting at 1920×1080/divisor 4 is 159.81 MiB for the whole validation
renderer. That total includes 94.92 MiB of validation output/opaque-depth/opaque-radiance targets,
4.91 MiB of shared validation terrain/noise/atmosphere data, and 1.98 MiB of packed low-resolution
medium targets. Fog-owned persistent acceleration memory is 42.00 MiB (18.00 MiB density + 24.00
MiB optical depth). The validation sun-shadow input adds 16.00 MiB, for 58.00 MiB of lab persistent
memory; production should normally count shadow memory in the terrain/shadow system rather than in
fog. Repeated CPU bakes in the debug harness take 0.785–0.810 s total; a representative breakdown
is heightfield 0.001 s, noise 0.091 s, density 0.033 s, optical depth 0.420 s and sun shadow
0.253 s. These are offline or asynchronous costs, not per-frame costs.

### Motion and independent-basin evidence

The non-temporal motion sequences are in `target/valley-fog/motion-final/motion/`. Across 17
frames, the continuous descent has mean frame-to-frame relative change 0.0477 and worst 0.1909 as
the camera enters dense fog and approaches terrain; its refined-pixel fraction moves smoothly from
0.442 to 0.529 with a maximum per-frame step of 0.046. The lateral ridge-crossing sequence has mean
change 0.1034 and worst 0.2296 because a large occluding ridge sweeps through the frame; its refined
fraction increases monotonically from 0.458 to 0.725 with maximum step 0.083. Mean image luminance
is smooth in both sequences. Inspecting the first/middle/last frames shows continuous inversion
parallax, no hard horizontal fog-box leak, no terrain/fog order inversion, and no obvious popping at
refinement boundaries.

This is evidence of stability, not a formal proof of flicker freedom. The candidate has no temporal
reprojection or accumulation, so there are no temporal ghosting/trails by construction; conversely,
the small high-frequency quadrature tails in the static validation can still shimmer under motion.
That residual risk is stated openly rather than hidden by temporal filtering.

Independent first/second basin controls are in `target/valley-fog/demo-final-384/`. The two basins
form spatially distinct banks, and the clear control removes both. In display-encoded RMSE the two
single-basin images differ from each other by 4.01%, while first-only vs clear and second-only vs
clear differ by 16.45%/16.96%. The baked unit-density/unit-optical-depth fields therefore provide
independent runtime strength controls without rebaking or double-counting shared aerosol.

Commands:

```sh
cargo run -p valley-fog -- validate --width 384 --height 216 \
  --out target/valley-fog/validate-final-384
cargo run -p valley-fog -- validate --width 384 --height 216 --volume-divisor 1 \
  --out target/valley-fog/validate-final-direct-384
cargo run -p valley-fog -- validate --width 96 --height 54 \
  --exact-visibility-reference --out target/valley-fog/validate-exact-audit-96
cargo run -p valley-fog -- perf --width 1920 --height 1080 --frames 11 \
  --out target/valley-fog/perf-final-candidate
cargo run -p valley-fog -- refconv --width 96 --height 54 --view descending
cargo run -p valley-fog -- qscan --width 192 --height 108 --view inside
cargo run -p valley-fog -- qscan --width 192 --height 108 --view descending
cargo run -p valley-fog -- densityscan
cargo run -p valley-fog -- lightscan
cargo run -p valley-fog -- motion --width 320 --height 180 --frames 17 \
  --out target/valley-fog/motion-final
cargo run -p valley-fog -- demo --width 384 --height 216 \
  --out target/valley-fog/demo-final-384
cargo run -p valley-fog -- bakecost
cargo test -p valley-fog
```

`validate` writes linear/error-map images, worst-pixel data, CPU/GPU mirror statistics, refinement
mask agreement, and surface/open-ray decompositions to `validation.json` and PNG artifacts.
`perf` writes interleaved timing results to `performance.json`; individual pass splits are
serialized diagnostics, while the combined volume+composite field is the preferred marginal-cost
measurement. The 384×216 CPU-reference validations are multi-minute
parallel-CPU runs in this debug workspace; the GPU frames themselves are the millisecond-scale
measurements above.

## Acceptance status

**Validated enough to start a production integration prototype:** the exact candidate is frozen by a
regression test; the low-resolution volumetric pass consumes opaque depth rather than private view-ray
terrain intersection; CPU/GPU mirror mean error is low; the remaining error is decomposed into
primary quadrature, optical-depth bake, reconstruction, and shadow-representation terms; independent
basin controls work; and honest GPU/memory/bake costs are measured. The quarter-resolution plus
selective-refinement architecture is materially cheaper than full-resolution volume integration while
its measured quality is close to the full-resolution control.

**Not production-complete:** no production frame-graph/terrain/lighting integration exists here;
fog-aware opaque radiance ownership is still a contract rather than an implemented production input;
terrain and sun are static; the finite density-bake resolution is a scene-authoring approximation
rather than a validated production asset; bakes are uncompressed and memory-heavy; multiple
scattering is a one-stream approximation; the uniform validation shadow map is not a production cascade/atlas;
volumetric empty-space skipping is partial; and residual high-frequency tails of roughly 1–3% in the
hardest pixels can shimmer because there is no temporal accumulation. A marginal volume+composite
cost of about 1.8–3.7 ms at 1080p on this integrated-GPU validation machine is significant and must
be approved against the real frame budget after atmosphere-pass ownership is decided.

Do not ship this as a finished feature directly from the lab. The correct next step is an
experimental production integration behind a feature flag with these gates:

1. consume production opaque depth and fog-aware lit radiance with no double-counted aerial
   perspective;
2. replace/adapt the validation shadow map with the production terrain shadow representation and
   rerun both truth tiers;
3. implement streaming/update/versioning for density and optical-depth bakes, including sun-motion
   policy;
4. validate quality, motion stability, memory and frame cost on the actual target hardware and
   terrain pages;
5. either implement stronger volumetric empty-space skipping/compression or explicitly accept the
   measured memory/cost budget.

## Asset provenance

See `assets/README.md`. The Rosengarten heightfield is a bilinearly resampled validation input
derived from TINITALY 1.1 data (CC BY 4.0), not the production terrain-page format.
