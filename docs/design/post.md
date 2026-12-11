# Sketch: image formation after lighting

**This is a sketch. None of it is built.** It records research and review results for [plan.md §5](../plan.md#5-slices) slice 1 (auto-exposure, bloom, display transform), slice 3 (aperture spikes) and slice 4 (depth of field). It is not a plan of record. Numbers are starting estimates from research; none was measured on this machine unless it says so.

## Order of post passes

1. Temporal resolve, at the resolution where jitter-free depth exists.
2. Depth of field, in HDR, on that depth. It amplifies noise in its input, so it takes the stabilised image.
3. Upscale. If the upscaler does not output depth, steps 1 and 2 stay at render resolution and the upscaler follows them.
4. Bloom, with the aperture-spike kernel inside it. Additive, linear HDR, after depth of field because spikes belong on the defocused disc.
5. Auto-exposure and the display transform. The sources place these only as "before the picture is shown"; the exact position of auto-exposure is not decided.

[foundations §2](../foundations.md#2-the-frame) fixes only "depth of field after temporal resolve, before bloom". The rest of the list is the research order.

## Depth of field (G8)

Thin-lens circle of confusion with Bevy's physical parameters (focal distance, sensor height, default Super-35 18.66 mm, f-stop), and a tiled ring gather in the Abadie / FidelityFX family (Jimenez 2014 is the same family with a weaker occlusion model).

| Part | Decision and reason |
|---|---|
| Signed near and far premultiplied layers | Foreground blur bleeds over the focus plane. Background never bleeds over a sharp foreground. Depth weights alone leave a halo around the mushroom caps. This was the largest correction in review |
| Ring gather | Nearer samples occlude farther ones; near-field hole filling; a hard cap on highlight scatter |
| One dispatch with tile classes | Tile equals workgroup, class from the group id (early-out, cheap, full). Avoids `MULTI_DRAW_INDIRECT_COUNT`, which the M3 lacks, and avoids per-pixel divergence, where the heaviest path's registers get allocated everywhere |
| Half-resolution prepass | Per-tile min and max CoC, ring gather scaled by the tile neighbourhood's maximum, full-resolution detail composite where CoC is under about 1 px |
| Reversed-Z sky | Depth 0 is infinity. Clamp linear depth to a per-view maximum before the CoC, clamp CoC to tile reach, and clamp infinite HDR texels |
| History | Temporal history is damped where the blur circle is large, because a blurred background flickers under temporal resolve |
| Transparents | Water and volumetrics are drawn sharp over a blurred background. This is a stated limit, to be seen in the lab, not hidden in the composite |
| Single-depth halo | One depth buffer cannot recover what a thin foreground object hides (Schedl and Wimmer). The gate measures the halo; nobody promises to remove it |
| Cheaper tiers | The same topology with fewer rings and a smaller maximum CoC (starting estimate for a mid tier: quarter resolution, 2 rings, about 16 px). No tier is chosen; this is the fallback |

Rejected alternatives:

| Alternative | Why rejected |
|---|---|
| Bevy's separable box blurs or three-stage bokeh | Cost grows with CoC diameter |
| Gaussian fallback for lower tiers | Fails the mushroom photograph, which is why the pass exists. The pass turns off only if the gate fails |
| Depth of field before temporal resolve | It amplifies input noise |
| Per-pixel branching on CoC class | Divergence cost, see above |

Budget: [plan.md §8](../plan.md#8-starting-frame-budget) gives depth of field, bloom and display transform 2.0 ms together. The research gave depth of field alone 1.2 ms [old: 1.2 ms target, degrade above 2.0 ms, which would now be the whole line]. Other machines' numbers, not ours: 0.91 to 0.95 ms at 1080p on an M5 (a wgpu port of this design), 0.58 ms on an RTX 4060 Laptop but 6.42 ms on an Intel Arc 140V for a different film-lens chain. No M3 timing exists.

Gate: the mushroom macro (`forest-floor-mushrooms-and-moss`, focus 0.3 m, f/2.8) beside the photograph. FLIP scored separately on the in-focus caps, the foreground filaments and the background; a bleed-behind-caps check; temporal variance with temporal resolve on; p50 and p95 milliseconds on the M3 Max. Fail means depth of field is off for that slice and the halo measurement is written down.

## Aperture diffraction spikes (G9)

No flare feature. A diffraction-spike mode inside bloom, fed by the same bright pass.

| Part | Decision and reason |
|---|---|
| Kernel | Baked once, offline, from the aperture drawing: the Fraunhofer pattern, the squared Fourier magnitude of the iris (Hullin et al. 2011). Applied through the bloom pyramid; anisotropic taps on bloom mips are the simpler variant |
| Blade count | Even N gives N spikes. Odd N gives 2N: 7 blades make a 14-point star, the common photographic case |
| Shape | Streaks fall off about 1/r² at constant width, with chromatic spread (red tip reaches about 1.45 times blue) |
| Soft knee | The bright-pass threshold has a soft knee so bright canopy gaps do not flicker into sparkle |
| Why the bright pass and not lights | Per-light billboards miss the wet-stone glints, which are bright pixels and not registered lights. The bright pass catches both |
| Cheaper tiers | Round bloom only |

| Alternative | Why rejected |
|---|---|
| Run-time FFT convolution of a screen-sized kernel | About 14 ms at 512² |
| Bank of 1D gaussian blurs in several directions | Ends in a hard tip instead of the 1/r² falloff; the classic authored-flare tell |
| Per-light billboards | Miss glints that are not lights |
| Standalone flare pass with ghosts and coatings | The photographs need the spike; ghosts and coatings are a different photograph |

Budget: +0.3 to 0.5 ms over bloom on the M3 Max, sharing the bright pass, inside the 2.0 ms line above.

Gate: the alley lamps (`wet-stone-alley-at-night`) and the sun through the valley gap (`sunbeams-over-green-mountain-valley`). Compare spike count, angle, length and chromatic order with the photograph. If plain bloom passes the alley and the spikes fail the valley, ship plain bloom and revisit.

## Motion blur (G10)

No photograph needs general motion blur; all are stills. If a moving-camera scene ever does, use Bevy's per-pixel velocity gather (2n+1 depth-weighted taps), high tier only. Jimenez tile motion blur is the most correct and the most expensive and is not planned. The long-exposure silk of `alpine-waterfall-and-wildflower-stream` is not post: a post blur smears the flowers and rocks with the water, so it belongs in the water shading (slice 5), with a shutter of about 0.5 to 2 s.

Gate: none until a scene asks for it.

## Auto-exposure, bloom, display transform

The sources list them as post steps and give no design: no histogram or metering choice, no bloom shape beyond the spike mode, no display curve. Slice 1 step 10 ([snow-panorama](../plans/snow-panorama.md)) decides them against the photograph. HDR display output is deferred ([plan.md §7](../plan.md#7-register-every-known-problem-and-where-it-is-handled)).

Gate: exposure and tone close enough to compare side by side with the photograph.

## Changed by the 2026-12-11 reset

- History is allowed. The old rule that nothing may depend on temporal history, and the bit-exact double-render in the depth of field gate, are gone. History damping stays because of flicker, not determinism.
- No low tier is chosen. The numbers are for the M3 Max; the fewer-rings and round-bloom fallbacks exist.
- Gates are pictures and measured numbers in the explorer.
- Budgets follow plan.md §8; old numbers are in brackets.
- Old track names are gone: "decision 0008's phase order" is now the list above.
