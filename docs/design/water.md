# Sketch: water

**This is a sketch. None of it is built. Slice 5 in [docs/plan.md](../plan.md) builds it.** It restores the sizes, budgets, rejected alternatives and ordering limits from the deleted proposals (`refs/backup/pre-reset-2026-12-11`, `plan-gaps/`). Every number is a starting estimate from research, not measured on this machine, unless it says otherwise. No low-end tier is chosen; the numbers are for the high tier and fallbacks are named where they exist.

Photographs: `clear-mountain-lake-with-rocky-shallows`, `reflective-alpine-pool-beneath-cloudy-peaks`, `alpine-waterfall-and-wildflower-stream`, `forested-coastal-cliffs-and-village`, `dynamic-fog-rising-over-rocky-water`. They need four regimes (glassy lake over pebbles, mirror pool, silky creek with falls, open sea at a cliff coast). An ocean FFT alone matches none of them closely.

## 1. Where water sits in the frame

| Item | Value | Note |
|---|---|---|
| Phase | Transparent, after sky, before post | Reads depth (read-only attachment and sampled texture), composited opaque and sky colour, and the opaque radiance from before air was applied. Refraction uses the air-free copy, since the stretch from the surface to the bed is water ([foundations §2](../foundations.md#2-the-frame)). Writes colour only: no depth, no motion. |
| Refraction | Reads one colour copy per view | wgpu cannot read a texture being written. The graph drops the copy when nothing reads it. Refraction sees the opaque scene, not other transparents. |
| Ordering | Per-instance back to front by view depth, instance id as tiebreak | Instances, never triangles. Overlapping bodies and underwater objects composite in this order. |
| Upgrade | Weighted blended OIT (McGuire and Bavoil 2013) | Accumulate `Rgba16Float` plus reveal `R16Float`, resolved in the same phase. Only if sorting fails in a scene. |
| Shadows | Receives sun shadows; casts none into the opaque cascades | Bed light under water comes from the caustic map (section 4). |
| Temporal | TAA reprojects the opaque surface behind water | Water ghosting at edges is accepted. Old limit "no history" is lifted. |
| Not covered | Camera below the surface | Old text called it a volumetrics job in the sky phase. Nobody has designed it. |

## 2. G5 Water regimes

One surface system, two surface modes (FFT and flow bake) behind one shading model.

| Item | Value | Note |
|---|---|---|
| Ocean | Shell on the geoid, not a flat plane | "Follow the water level" has to be spherical. |
| Lakes | Tangent-frame patch per lake, at its own radius | Water body model must be settled before the transparent phase has users. |
| FFT cascades | Three, spanning about 384, 72 and 13.5 m | Directed Ocean style. Analytic in simulation time. |
| Mesh | Projected grid clipped at the sphere horizon | Blends to the distant BRDF by pixel footprint. |
| Horizon shimmer | Renormalised normal mips | |
| Phase wrap | Guard the 4096 s local-time wrap | Seeks and long sessions would otherwise jump. |
| Budget | FFT 0.3 ms, shading 0.8 ms at 1080p | |

**Shallows.** Beer–Lambert absorption and scattering on the exact floor position reconstructed from the visibility buffer (slice 1 if it passes its benchmark). Screen-depth difference overestimates path length at grazing angles. We already hold the terrain height on the GPU, which is cheaper than Crest's depth probes. Shoreline foam is a max-depth threshold, band width follows slope. Lakebed pebbles are terrain content. Refraction reads the colour copy.

**Foam.** Analytic: sample the crest or foam seed pattern at several ages advected backward along the flow, exp-decay weighted, max or sum. Directed Ocean's ping-pong foam buffer (about 1.9 s decay) depends on frame rate, camera path and hitches. History is now allowed, so that buffer is possible; the analytic form stays the default because the silk gate (section 5) needs the same property.

**Rivers and streams.** The runtime is Vlachos 2010 two-phase flow: a flow texture advects two normal layers half a cycle apart, with per-pixel phase noise. The flow texture is a provider bake per channel: a shallow-water solve run to steady state, fixed timestep, explicit seed, storing velocity, depth and the surface height the creek mesh needs. Input is the planet's river graph (discharge, width, gradient, `docs/approach.md` in the parent repo). The renderer adds no second hydrology model. Potential flow around rocks from the terrain provider is the fallback for a channel with no bake.

**Waterfalls.** A sheet mesh where the baked flow crosses a slope threshold (no value in the sources). UVs by time of flight, so a uniform scroll accelerates. Plunge foam ring at the base. Mist is density in the volumetrics pass; thin filaments stay marched curve or box volumes in the transparent phase, soft-faded against depth, because a 160×90 froxel is about 12 px wide. Splash particles may be lit, but they do not own self-shadowed mist: the volumetrics sun march samples froxel extinction, so mist shadows itself.

| Rejected | Why |
|---|---|
| Port Directed Ocean | Flat y-up browser patch, JS-string shaders, MSAA-era assumptions. Reimplement cascades, Jacobian foam and the choppy height query in our shader and body-frame form. Its 0.19 ms solver claim is at 1280×800 in Chrome on macOS. |
| Live Jeschke–Wojtan shallow water | A 512² solve alone ran at about 100 fps on an RTX 2080 Max-Q, 87% in wave decomposition. No headroom on one queue; no photograph needs wakes. Lab only. |
| Flow from a height gradient | A gradient has direction and no depth. |
| Potential flow as the main source | No hydraulic jump. Kept as fallback. |
| Flat plane for the ocean | Wrong on a sphere. |

Gate: orbit-to-coast sea transition with no pop; lake shallows gradient against the clear-lake photograph and the path tracer; creek flow around a rock against the stream photograph. FFT at or under 0.3 ms and shading at or under 0.8 ms (old numbers).

## 3. G6 Reflections of scenery outside the view

High path, pending the ray-query lab result: traced reflections through the one tracing interface (plan 4.5). Planar mirror below that, probes below the mirror. The mirror stays specified in full because it is the fallback and may win on cost.

| Item | Value | Note |
|---|---|---|
| Selection | One mirror per camera, for the body with the largest screen area | Ties break on body id. Hysteresis keeps it from flipping; the sources give no threshold. |
| Merging | Same-height bodies may merge; different heights never | A coast sea and an alpine lake cannot share a plane. Others fall back to probes. |
| Plane | Point and radial normal in 64-bit, built camera-relative | |
| Resolution | Half, quarter when coverage is small, about 0.35 scale then probe | Half-res HDR with mips for roughness blur. Every frame: alternate-frame updates judder. |
| Orbit cutoff | Off above about 2 to 5 km (a few km) | A plane stops matching the geoid. Fall back cleanly to probe. |
| Drawn into it | Sky, atmosphere, clouds at low step count, terrain at the mirror's own LOD cut, opaque meshes, vegetation aggregates | Excludes water, transparents, particles. Reuses the main view's shadow maps. |
| Composite | By Fresnel; ripples offset the lookup by the surface normal | |
| Budget | 2.0 ms at 1080p | A coast pass went 12 to 7 ms from the whitelist alone. Geometry cost does not shrink with resolution (Unreal docs). |
| Graph | Top-level pass, never sampled while written | |

**Clipping.** Clip below-water geometry with a clip distance on the water plane, and add that plane as an extra cull plane. Culling needs a view description with room for one extra clip plane; the old one had none. Confirm `CLIP_DISTANCES` on the M3 before relying on it. A backend without it uses the probe for that view.

| Rejected | Why |
|---|---|
| Oblique near plane (Lengyel) | It rewrites the projection the whole frame uses, including the degenerate far plane under infinite reversed-Z, and spends depth precision on the distant peaks. The first pass kept it with a re-derivation; the second dropped it. |
| Screen-space reflections over the mirror | The mirror already holds the off-screen peaks. A second trace adds noise. (The old "needs history" reason is lifted.) |
| One plane for all water | Wrong from orbit and across heights. |

Screen-space reflections stay only for non-planar water and puddles.

Gate: reflective pool. Move the camera until the peak leaves the frame; the reflection must remain, matched to the photograph. Record mirror cost against screen-space-only and the detail lost. At or under 2.0 ms (old number).

## 4. G7 Caustics

One sun-transmittance map, sampled in the sun term when the shaded point is under water, because the bed is opaque and lit before water composites. It shares the single world-space transmittance multiplier with cloud shadows (plan 4.5); two multipliers drift.

| Item | Value | Note |
|---|---|---|
| Build | After the water surface and shadow cascades, before the opaque resolve | Draw the surface from the sun into a buffer of position, normal and foam. |
| Grid | About one vertex per map texel, refracted at index 1.333 | Lands on the sun shadow cascade, which already contains the bed. |
| Fragment | Fresnel transmittance, times clamped area ratio (Wallace), times Beer–Lambert of the refracted path, times one minus foam | Light-space mesh after Mayer, Assarsson and Sintorn (JCGT 2026). |
| Accumulation | Additive blending in primitive order | WGSL has no float atomics, so no compute splat. |
| Blur | Sun angular size times water depth | Keeps the focal singularity finite. |
| Cascades | Two camera-centred on high, one on mid, analytic mean beyond | Area ratio averages to 1, so mean bed brightness is unchanged. Earlier texture estimate: 512² over about 40 m, 8 cm texels. |
| Normals | The same as the drawn surface | Otherwise pattern and surface disagree. |
| Budget | 0.4 ms | |

| Rejected | Why |
|---|---|
| Per-pixel area ratio in the bed material | A bed fragment has no derivatives of the water surface; a flat-plane intersection misses ripples and cobbles. |
| Scrolling or noise texture | Unrelated to the surface that drew the reflection; reads worse than none. Fallback is off. |
| Compute splat | Needs float atomics, absent in WGSL. |

Gate: clear-lake pebbles against the photograph. Bake-off is map size and cascade count. At or under 0.4 ms (old number).

## 5. G10 Long-exposure silk

Inside the water shading, not a post pass: a post blur would smear the flowers and rocks. Several taps of normal and foam along the flow direction, over a shutter of about 0.5 to 2 s, with foam analytic as in section 2. Cost under 0.3 ms at typical coverage, inside the 0.8 ms shading line. General motion blur is deferred; no photograph needs it.

Gate: waterfall-stream scene at 1 s shutter and about 1.5 m/s flow. Sharpness unchanged outside the water mask, streaks stretched along the flow inside it. The same simulation time rendered at 30 and 60 fps looks the same (pictures and measured difference, not bit equality).

## 6. Order and dependencies

- Needs the visibility buffer (slice 1 if it passes its benchmark) for the floor position, and depth plus colour copy from section 1.
- The slice-5 order in the old plan: shallows with the Beer–Lambert regime first, then the full regimes, mirror and caustics.
- Water body model (shell, patches, selection rule, mirror plane) is settled before anything consumes the transparent phase.
- Caustics need the surface pass and cascades first; the mirror needs the extra cull plane first.

## Changed by the 2026-12-11 reset

- History is allowed. Analytic foam, history-free SSR rejection and the "no float-atomic accumulation" reasoning were designed for deterministic output. Foam, SSR and mirror amortisation could now use history. Analytic foam is kept for the silk gate; the WGSL float-atomics limit still stands on its own.
- Hardware ray query is the candidate high reflection path, pending the lab result. The planar mirror and probes sit below it and stay specified.
- No low tier is chosen. High-tier numbers are kept; the old low-tier "caustics off" and probe fallbacks are fallbacks, not targets.
- Mutation checks and bit-exact gates are gone. Gates are pictures and measured numbers in the explorer. The old "CPU mirror" comparison for shallows is replaced by the photograph and the path tracer.
- Budget: plan section 8 gives "water and its reflections" 3.0 ms. The old lines sum to 3.5 ms [FFT 0.3, shading 0.8, mirror 2.0, caustics 0.4]. If that line holds, the mirror degrades first (smaller scale, then probe).
