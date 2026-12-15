# sky

Atmosphere-driven sky, sun discs and aerial perspective. Level 4. `sky` reads atmospheres and light records from `lighting`; it does not own the atmosphere medium or its transmittance/multiscattering LUTs.

This file describes today's code. The wider fog/cloud/media design is not built; see `docs/design/lighting-and-media.md`. Where the composite marches the valley fog, the sun's visibility in the medium is `light_volume_visibility` from `lighting`: one tap of the sun's virtual shadow map, the only shadow method (cascades were removed on 2026-12-13).

## Frame contract

Register `Lighting` before `Sky`. For every view with an atmosphere, the feature declares:

1. **sky-view bake** in the upload/sky-input phase: two `Rgba16Float` table arrays, luminance and transmittance, one layer per view;
2. **aerial-volume bake**: two `Rgba16Float` volume arrays, `aerial_slices` layers per view;
3. optional **atmosphere ambient projection** for each `Radiance::Atmosphere` environment;
4. an opaque-input copy, then the full-screen sky composite in `Phase::Sky`.

The composite contract is:

- reversed infinite depth `0.0` means no opaque surface. A ray missing the atmosphere is exactly black rather than filtered from the limb;
- other empty rays sample the sky-view table, except a narrow orbital/horizon band that is marched directly;
- opaque depth reconstructs the surface distance, samples the aerial volume, and computes `scene * transmittance + inscatter * pre_exposure`;
- a narrow grazing-surface band is also marched directly because the ground intersection makes volume interpolation physically discontinuous;
- finite body suns are drawn as antialiased uniform discs in the composite only. They are absent from both tables and from environment SH, so they are not counted twice;
- opaque motion vectors are preserved. Sky pixels reproject their direction at infinity; no history or a bit-identical view gives exactly zero motion;
- output is clamped to finite `Rgba16Float` (65504). This is format clipping, not physical scaling.

A view without an atmosphere has no scattering or extinction, but its opaque input and body discs still pass through. `Illuminance::Intensity` means light above the atmosphere and drives scattering. `Illuminance::Lux` is already received at the camera: it is not attenuated again and does not drive scattering.

## Tables and reconstruction

Defaults are quality/performance settings, not pipeline constants:

- sky-view table: **384×216** per view;
- aerial volume: **64×128×64** per view;
- sky/background/direct quadrature: **32 midpoint samples**;
- aerial interval quadrature: **2 midpoint samples**;
- direct horizon width: **0.10 rad** (about 5.7°).

The sky-view table is indexed by planet-centred zenith/azimuth. Zenith uses a piecewise square-root map centred on the relevant shell horizon, so rows are concentrated at the ground horizon for a ground camera and at the optical top-of-shell limb for an orbital camera. Luminance is fourth-root encoded before f16 storage; transmittance remains linear.

The aerial volume is screen-space in x/y. Depth slices are smooth `expm1` distances. Slice 0 is exactly the camera. For a ground-hit ray the last slice is that ray's own ground distance; for an orbital ray the empty prefix before shell entry is represented explicitly. Each texel is baked by marching the short interval since the previous slice and composing cumulative luminance/transmittance.

At composite time, depth is reconstructed independently for each volume corner before spatial interpolation. Hardware trilinear interpolation is intentionally not used: it would interpolate x/y before depth and combine unrelated physical path lengths across the horizon. Inside the shell spatial reconstruction is bilinear. Outside it uses a horizontal cubic Lagrange stencil (linearly in y) because long orbital surface paths are smooth but strongly curved across x; coefficients are clamped to physical nonnegative luminance and 0–1 transmittance.

The direct horizon band uses the full `background_steps` count. Lower fixed counts looked accurate near the ground but produced double-digit errors on long sparse paths at 50–100 km; this is deliberately correctness-first.

The slice count was measured rather than copied from a heuristic. At 32 slices the orbital case regressed to about 3.4e-2 worst error. Moving from 64 to 96 slices changed representative high-altitude/orbital errors by only a few thousandths while adding half again as much volume memory, so 64 is the production balance; `aerial_slices` remains configurable for scenes that need more.

## Settings, memory and limits

`SkySettings` can change step counts, table sizes, slice count and direct width every frame without pipeline recompilation. Invalid zero/negative/non-finite settings, undersized reconstruction stencils, device texture dimensions and the multiplicative array-layer limit are feature errors.

`memory_per_view_bytes()` counts only the four sky/aerial table textures:

- default sky tables: 2 × 384×216 × 8 bytes;
- default aerial volumes: 2 × 64×128×64 × 8 bytes;
- total: **9,715,712 bytes per view (9.265625 MiB)**.

Memory scales linearly with view count and slice count. It does not include the full-resolution opaque-input copy, depth, target or history textures.

## Validation evidence

`cargo test -p sky --test sky -- --nocapture` currently passes **21 correctness tests** on an Apple M3 Max (2 performance measurements are ignored by default). Representative final measurements:

| case | worst normalized error |
|---|---:|
| ground, sun 30° | 3.80e-3 |
| ground, sun 5° | 4.19e-3 |
| ground, sun −4° sky terminator | 3.16e-2 (separate 4% bound) |
| close 100 m paths | ≤5.05e-3 |
| high altitude 50/99/101/200 km | ≤1.49e-2 |
| orbit 400 km | 2.30e-2 overall; 9.22e-4 sky, 2.30e-2 surface |
| non-square 192×96 / 96×192 | ≤1.67e-2 |
| two transmitted suns | 4.69e-3 |
| no transmitted sun / received-Lux body | about 1.0e-3 |
| two altitudes in one batched frame | ground 3.80e-3, 100 km 1.48e-2 |
| atmosphere SH projection | irradiance 1.933e-3, radiance 1.376e-2 |

The comparison uses a high-step CPU raymarch and reports relative error, with a small absolute tolerance of 2e-5 exposure-scaled output units. That tolerance only excludes cancellation noise in optically extinct grazing channels; bright surfaces are order one. The remaining orbital error is dominated by horizontal volume reconstruction on long surface paths, not by sky-table noise.

End-to-end material integration is covered in `mesh`: `atmosphere_environment_lights_a_mesh_in_the_same_frame` passes with worst relative error 9.13e-4 and an 18% ambient contribution on the checked pixels.

## Measured cost

Manual measurements (`--ignored`) at 1920×1080 on the M3 Max, isolated pass submissions, medians over 10 profiled frames. Repeated runs vary noticeably on this shared machine; treat these as ranges rather than precise constants:

- ground sky-view bake: 0.16–0.22 ms in the final runs (0.08–0.25 ms across repeats);
- ground aerial bake: the isolated timer is too unstable for this small compute pass (0.007–0.19 ms across repeats), so no precise bake figure is claimed here;
- opaque input copy: about 0.008 ms;
- ground composite: 0.66–0.79 ms across final-configuration repeats;
- ground sky feature total: **about 0.85–1.01 ms** in final-configuration repeats, recognising that the small-pass timing caveat above is included in that sum;
- whole test frame, all features: about 1.7–1.8 ms;
- orbital composite: **about 0.81–1.12 ms** (long direct limb paths dominate);
- orbital whole test frame: about 1.6–2.2 ms.

The direct horizon band is the main composite cost. It is configurable, but reducing `background_steps` or the band width is a quality tradeoff, not a free optimization.

## Environment SH and multiple views

`Radiance::Atmosphere` turns the sky-view table into two things every frame. The sun disc is excluded from both.
- Band-2 SH, from 128 Fibonacci directions. Specular reflections read it; there is no prefiltered sky probe.
- An irradiance table for diffuse light (`lighting::atmosphere::irradiance_tap`): the cosine-weighted mean radiance for 33 zenith angles by 16 azimuths, from 512 directions that each workgroup samples once. The SH can't serve diffuse light: on the Säntis closeup its upward irradiance is 9% above a direct integral of the same sky, and the table is within 0.1% (compared by the path tracer, 2026-12-13). The `sky ambient` pass went from 0.24 to 0.30 ms median on M3 Max with the table (alternating runs, load average about 30).

Atmospheric sky is position-dependent while environment slots are global. If several views share one atmosphere environment, the contract is explicit: the first such view in frame order owns the projection, and every view sharing the slot uses those coefficients. Create separate environments when independent camera positions matter.

## Known limits

- The atmosphere is spherically symmetric and height-only. There is no weather, fog volume, clouds, terrain shadowing in the sky tables, or spectral rendering.
- Orbital long-surface paths still have about 2.3% worst reconstruction error at the default volume resolution. Increasing `aerial_size.0` reduces it at linear memory cost; the default 64 columns is the measured balance, not a claim of exactness.
- The sun −4° terminator sky case has about 3.2% error. Surface paths in the same case are about 0.1%.
- Ambient light describes the sky at the camera, not at the surface. Specular reflections read band-2 SH, which over-represents a bright horizon. There is no sky probe bake spread over frames.
- Very grazing, optically extinct channels are numerically ill-conditioned in f32; the conformance suite treats differences below 2e-5 exposure-scaled units as noise rather than hiding that fact.
- Every view owns independent table layers, so multi-view memory and bake cost scale linearly.
- A full-resolution opaque input copy remains. Removing it requires a graph/target contract change outside this crate.
