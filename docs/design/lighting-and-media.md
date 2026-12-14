# Sketch: lighting and media

**This is a sketch. The larger lighting/media systems below are not built.** The spherically symmetric clear atmosphere, sky tables, aerial perspective and atmosphere ambient SH described in [crates/sky/README.md](../../crates/sky/README.md) are built; this page is about GI, horizon visibility, volumetrics and clouds. It restores the numbers, rejected alternatives and kill criteria from deleted proposals so the slices do not rediscover them. [plan.md §5](../plan.md#5-slices) builds it: G2 in slice 1; G3 in slices 2, 3 and 5; G4 in slices 2 and 3; G1 in slice 6 (bake-off before it); the ozone check has no slice in the plan (register G15). Every number is a starting estimate from research (the old proposals, written 2026-12-11 from papers and talks). None was measured on this machine. Where [plan.md §8](../plan.md#8-starting-frame-budget) gives a different budget it wins, and the old number is in brackets.

## G1 Global illumination

The near field is a camera-following irradiance probe clipmap. Far terrain uses the horizon pages in G2.

| Item | Value (estimate) | Note |
|---|---|---|
| Clipmap rings | cells of about 1, 4, 16 and 64 m | Keys are body-fixed cells. Render-space f32 keys make probes swim at planet scale |
| Probe count | at most 8,000 | |
| Per probe | 6x6 irradiance, 16x16 occlusion moments, about 64 rays | DDGI layout (Majercik et al., JCGT 2019) |
| Memory | at most 128 MB | |
| Cost | 3.0 ms p95 on the M3 Max at 1080p | Same as plan §8. DDGI measured about 2.6 ms for 8,192 probes at 64 rays on an RTX 2080 Ti |
| Update | amortised, about a quarter of the probes per frame | Default candidate. Lumen Lite (UE 5.8) amortises about 100 probes per frame |

**Canopy rays.** The first draft traced probes against a height pyramid plus a canopy signed-distance field. The second review replaced that. A ray against the heightfield and the forest aggregate accumulates fractional coverage and the foliage model's transmitted albedo as it goes. A distance-field hit, or a Chebyshev moment on a solid surface, turns the canopy into a wall and the shade stops being green. Unity's surface-cache GI shipped that failure on alpha-cutout foliage, and the forest photographs are that case. How the ray-query backend represents foliage is open, pending the ray-query lab result.

**Screen-space GI** is an optional high-tier contact term only. It cannot light the mushroom floor from a canopy outside the view.

**Split radiance cascades** (arXiv:2607.20384) are the gated challenger.

| Rejection reason | Detail |
|---|---|
| Cost | 11.5 ms on an RTX 3080 Laptop, excluding G-buffer and shadow rays |
| Memory and speed | A WebGPU port of the 3D method is reported at 16 fps on an M2 Pro with about 539 MB of probes |
| No shipped 3D number | No production figure in 3D |
| Float atomics | Surface-ray deposits use unordered float atomics on Metal, which broke bit-exact output. The reset dropped bit-exact gates, so this alone no longer rejects it |

The sources disagree. `must-integrate.md` #8 says 3D radiance cascades already run on a WebGL2 iGPU. The second review says that describes 2D cascades, not this paper. Treat the 3D claim as unverified.

Bake-off scenes: forest clearing at low sun (canopy and ferns); a 5 km green valley vista; the 0.3 m mushroom macro (it kills fixed-spacing designs); a teleport leg and a flythrough leg. All candidates share the G-buffer, direct light and far horizon term, and only indirect changes. The reference is the GPU path tracer (plan 4.6), indirect only. The old text named a CPU tracer at 512 samples or more per pixel. Metrics: FLIP and RMSE on the indirect channel overall and on the shadowed-pixel subset; temporal variance of a static camera over 60 frames; frames to reach 90 percent after a cut.

Order: far horizon term, then probes, then amortised probes as default, then split cascades only if probes fail the forest scene.

Gate: probes cost 3.0 ms or less p95 and 128 MB or less, and the forest photographs show green shade in the capture. Split cascades die above 3 ms, above 128 MB, or at under 15 percent better RMSE than probes at equal ms. Probes die if their forest shadowed-subset FLIP is more than 25 percent worse than split cascades at equal ms. Plan 4.5 also lists a per-pixel final gather as a third candidate. No old source covers it.

## G2 Distant shadows and sky visibility

Per-tile horizon-angle maps over the heightfield plus the aggregate canopy height. Height alone misses forest and building occlusion. Wedge-integrated against the sky they give valley skylight occlusion. Searched along the sun azimuth they give kilometre-scale mountain shadows. The method is heightfield horizon maps (Snyder and Nowrouzezadrah, EGSR 2008), including the incremental per-texel variants.

| Item | Value (estimate) | Note |
|---|---|---|
| Azimuths | 16 | |
| Angle depth | 8 bits | |
| Texel size | 16 to 128 m | Stored only where it earns the memory |
| Bytes per tile | about 256 KB for a 128x128 tile | 128 x 128 x 16 x 1 byte |
| Global pyramid | always resident, coarse | Size not given in the sources |
| Tap cost | 0.3 ms or less in total (plan §8). Measured 2026-12-12: sky lookup about 0.02 ms, sun refinement 0.62 ms best case ([foundations §13](../foundations.md#13-measurements-this-design-rests-on)) | Bounded by the sliced provider budget |

A search inside one tile loses exactly the cross-tile shadows this exists for. The search walks the global coarse pyramid. Horizon-only is occlusion, not GI. Add one horizon-weighted coarse-albedo bounce tap, or do not call it GI. Plan 4.4 now says the pages are a cached product of the heightfield tracing backend, refined per tile on the GPU. The old text said the provider generates them. Both are drafts. With hardware ray query, high tiers could trace instead of read the cache, pending the ray-query lab result.

Gate: ridge shadows and valley sky occlusion at any distance on the valley and autumn reference views, with taps at 0.3 ms or less. The cached foliage shadow cascades (must-integrate #6) are gated alongside.

## G3 Volumetrics

One volume, extending the aerial-perspective froxels. Never a second one.

| Item | Value (estimate) | Note |
|---|---|---|
| Grid, high tier | 240x135x64 (about 2.07 M froxels) at 1080p | Old text also had 160x90x64 and 96x54x32 as lower fallbacks |
| Depth range | log slices from 0.1 m to 1 km, analytic beyond | |
| Short-range variant | up to 120 m, chosen when emitters dominate the screen | |
| Density | killed below the heightfield; noise in body-fixed coordinates; advected by the wind field | |
| Sun lighting | per froxel from cascade shadow taps; cloud-shadow tap is an optional input | A hard dependency on clouds is forbidden |
| Depth source | downsample, then dilate | Stops leaks at silhouettes |
| Sun march | half resolution (960x540), about 24 steps, blue-noise jitter from the frame seed | Reads the cascades, cloud transmittance and froxel extinction, so mist shadows itself |
| Multiple scattering | two-octave approximation on the optical depth (Wrenninge, as in Frostbite) | Not a path trace |
| Budget | 2.5 ms for the whole pass as this sketch's aim; plan §8 allows 3.5 ms | Mid and low grids were 2.0 and 0.8 ms |

**Valley fog.** Density from simulator humidity and temperature and height above terrain (elevation minus terrain elevation), integrated analytically in the aerial-perspective step. It covers layered-ridge haze. It is not steam or shafts, and it is the fallback row in plan 4.5.

**History.** The old text kept the volume free of history so the golden image matched. That constraint is lifted. Accumulate density, extinction and sun visibility only, apply phase each frame, clamp to a 3x3x3 neighbourhood, and invalidate on cuts. Accumulation is the default candidate. The old lab test compared a 3x3 XY clamp, the full 3D clamp and none, and shipped the cheapest that passed the ghost check.

**Emitters.** Steam and waterfall mist thinner than a froxel are marched curve-segment trails or SDF boxes in the transparent phase, soft-faded against depth. At 160x90 a froxel is about 12 pixels, so injecting mist destroys it. The pattern follows Enshrouded (GPC 2025). Frostbite's 160x90x64 at about 1.1 ms (SIGGRAPH 2015) is the sizing anchor. TLOU2 used 1.3 to 8.3 M froxels plus async bucketing, which we do not have.

| Rejected | Why |
|---|---|
| Radial-blur god rays | Smears from the screen-space sun, so it breaks with an off-screen sun and with canopy depth, the two hero photographs. Not in any Bevy port |
| Bevy's fog pass | A per-pixel march of 32 to 96 steps, bound by resolution (86 fps at 3440x1440 in bevy#16701, 414 fps at half resolution). Port only its scattering and phase maths |
| Mist injected into froxels | See above |
| A second sun-space shadow map (Smolder style) | The sun march already walks the volume, and the full design leans on async compute |

Gate: `dynamic-fog-rising-over-rocky-water` shows moving, self-shadowed wisps; the forest shafts follow the canopy gaps; misty-ridge and valley fog pools by height. Combined cost 2.5 ms or less on the M3 Max.

## G4 Clouds

A 2.5D Nubis-style march (Guerrilla, Advances 2017) of vertical-profile clouds in a radial shell: inner and outer radius around the planet, body-fixed, ray-sphere marched (Skybolt, 2021). A flat layer fails at the limb and from orbit. **Accepted limit:** towering cumulus parallax and flying through clouds are wrong in 2.5D. The valley reference is distant broken cumulus, which 2.5D handles.

| Item | Value (estimate) | Note |
|---|---|---|
| Coverage maps | body-fixed cube-sphere or equirect, 2048x2048 or more, mipped for orbit | Owned by the simulator or provider |
| March | half resolution (960x540), temporal, 2.5 ms at 1080p | Plan §8 agrees. Nubis went from about 20 ms naive to 1.2 ms with adaptive steps on a PS4 |
| Shadows | half-resolution coverage plus mip density projected along the sun into a camera-centred frame near the ground; a coarse global mip from orbit | Consumed by opaque lighting. Nubis³ light grid: 0.1 to 0.2 ms per 8 frames, 40 percent off render cost |
| Under-cloud light | one transmittance sample scales direct sun strongly and ambient weakly and coloured | Uniform scaling greys the skylight |
| Rules | multiple scattering first; cloud ambient from the atmosphere tables; white balance and tonemapping fixed before shape tuning | must-integrate #9 |
| Sun multiplier | one world-space transmittance multiplier shared by cloud shadows and caustics | Two multipliers drift apart |

| Rejected | Why |
|---|---|
| Nubis³ voxel clouds | 2.2 ms from the ground and 4.0 ms inside cloud at 960x540 on PS5 (2023), against a 2.5 ms line that also carries water. References are ground views. Revisit only for fly-through. The old reason that flight cannot use temporal upscaling no longer applies |
| Per-fragment cloud-shadow marches | Leak through thin cloud and alias at tile scale |

Order: coverage provider and transmittance shadows and under-cloud term first (cheap, lit-visible), then the raymarched layer. The temporal march is the default. The old quarter-resolution spatial march existed only to keep output bit-exact, and that gate is gone.

Gate: the green valley shows cloud-shadow dappling and a sunburst, the sunset shows a stratocumulus deck with warm light under it, white balance matches before shapes are tuned, and the layer fits 2.5 ms.

## Ozone and twilight check

Hillaire's `earth()` includes Chappuis ozone absorption (0.650, 1.881, 0.085) x 10^-6 per metre, a 30 km tent centred at 25 km. The port already carries the same coefficients (`crates/shaders/wesl/atmosphere.wesl`, with the Rust copy in `crates/shaders/src/atmosphere.rs`). No bake change. The local port uses physical 8 km and 1.2 km scale heights where Bevy uses normalised falloffs. Document that, do not move toward Bevy.

Gate: one regression image of twilight sky colour at sun elevations from -2 to +2 degrees, compared with the Hillaire reference.

## Changed by the 2026-12-11 reset

| Old text | Now |
|---|---|
| All probes updated in one frame in deterministic mode | Lifted. Amortised probes with history are the default candidate |
| Froxel and cloud history off in the golden image | Lifted. Temporal accumulation is the default candidate. A fixed-seed, history-reset mode (plan 4.4) gives repeatable stills |
| Quarter-resolution spatial cloud march | Dropped as a default. Kept as a cheap fallback |
| No hardware ray tracing, since wgpu ray query was experimental with open Metal bugs | Ray query may serve through the one tracing interface (plan 4.5), pending the ray-query lab result. Probes use whichever backend the interface offers |
| Per-tier numbers (low, mid, high grids and budgets; low-tier horizon only; low-iGPU proxy gates) | High-tier number kept, lower numbers noted as fallbacks. No low tier is chosen |
| Bit-exact repeats, 20 of 20 gates, mutation checks, float-atomic rejection as a stand-alone reason | Gone. Gates are pictures and measured numbers in the explorer |
| Old budgets: horizon 0.3 ms, volumetrics 3.5 ms | Plan §8 holds: 0.3 ms far shadows and sky visibility, 3.5 ms volumetrics. GI 3.0 and clouds 2.5 agree |
| CPU path tracer as the GI reference | The GPU path tracer (plan 4.6) |
