# lighting

Owns every light the renderer shades with: directional lights, shadow maps, environment light (sky or studio light from all directions) and atmospheres. Lit surfaces get all of it from one bind group. Level 3, used by `mesh`, `terrain` and `sky`.

Plan: the lighting model and the binding layout will change ([foundations §6 and §9](../../docs/foundations.md#6-light-and-air)). This file describes today's code, not a commitment.

## How it works now

**Bind groups of a lit pass.**
- Group 0: bindless textures and samplers, owned by `gpu`.
- Group 1: views and frame constants, owned by `render-core`.
- Group 2: lighting's data, 11 entries (`GROUP2_ENTRIES`): light ranges, light records, shadow atlas, environments, probe cubes, transmittance tables, atmosphere parameters, multiscattering tables, and the virtual shadow maps' parameters, page tables and page pool. Each drawing feature builds its own layout from those entries (wgpu treats equal layouts as one) and fills it with `LightingFrame::bindings()`. Passes declare their reads with `LightingFrame::declare`.
- Group 3: the drawing feature's own data (instances, material parameters).
- Libraries do not declare bindings in the drawing feature's group.

**Lights.**
- Directional lights only (`DirectionalLight`): a fixed direction in a space's axes, or a body such as a star at a space's origin. Brightness is `Illuminance::Lux` or `Illuminance::Intensity` (candela).
- Lights are created, changed and removed through `LightQueue` from any thread, and applied at the start of the next frame.
- Each frame lighting writes one record per (view, light), 432 bytes: direction toward the light in that view's render space, illuminance times colour in lux, angular radius, up to 4 cascades. It is per view because render space puts each camera at its own origin, so direction, illuminance and cascades differ per view. `ranges[view]` gives a view's first record and count.

**Shadows.**
- Defaults (`CascadeConfig`): 4 cascades, 0.1 m to 1 km, first cascade ends at 5 m, later ends spaced geometrically, 20% overlap, 2048² maps, casters kept up to 2 km toward the light.
- All cascades of all views and lights are packed into one `Depth32Float` atlas, 4096² by default. One light, one view, 4 default cascades fills it exactly. If the maps do not fit, every map is halved until they do, and a message is reported.
- Cascades are orthographic with reversed Z (the atlas clears to 0, far).
- The snap grid that keeps shadows from shimmering is anchored to a space at rest with the receivers (`CascadeConfig::anchor`, by default the camera's space), not to the world origin, and the camera's place within a texel is computed exactly. A grid at the world origin shimmered by about a fifth of a texel 30 AU out.
- Surface shadows use 36 depth gathers within a cascade. A 12×12 footprint integrates two radial percentage-closer filters and the weighted blocker distance in one traversal. The disc angle and distance set the target variance between 2.25 and 4.5 texels². Both weights reach zero with zero derivative at the support boundary. Cascades blend across their overlap.
- Each tap compares against the receiver plane with a grazing limit of 0.12 on the cosine. The normal offset is 0.35 to 0.90 texels, plus 0.10 texel in depth and a quarter-texel depth transition. Terrain uses the interpolated shape normal before material relief.
- Fog samples share cascade selection. Each ray step uses one bilinear depth comparison gather without a surface offset.
- A light's angular radius floors GGX roughness at the square root of that radius, so a highlight is never smaller than the sun's disc. This changes the highlight's size, not its position.
- A lit surface passes a `ShadowReceiver`: where shadow lookups start and the plane they compare against. Terrain gives the point lifted onto its smooth surface (`shaders::surface::terminator_lifted`, Hanika's terminator lift) and the flat facet normal; other callers give the shaded point and the geometric normal.
- Publishing: in the `Upload` phase lighting uploads the records, clears the atlas and puts `LightingFrame` and `ShadowViews` (cascade, view, light record, atlas rectangle; at most 64) on the graph blackboard. More than 64 are dropped and reported. In the `Shadows` phase each drawing feature draws its own casters into those rectangles. Lit passes declare reads of the lighting resources, so the graph orders them after the shadows.

**Virtual shadow maps** (`vsm.rs`, `Lighting::set_virtual_shadows`; off by default, `explorer --vsm`). UE5's method: one shadow method at every distance, replacing the cascades of every shadowed light while on.
- Per (view, shadowed light), at most 4: a clipmap of up to 16 levels whose texels double from 1/256 m (`VirtualShadowConfig`). Each level is a 16,384² virtual map in 128² pages, a 128×128-page window around the camera. Only pages this frame's pixels read get a physical page in one `Depth32Float` pool (4,096² by default: 1,024 pages, 64 MiB), and only new or changed pages are drawn.
- The light's axes and the page grid are fixed to the cascade anchor, so a drawn page stays valid while the camera moves. Every quantity a page depends on is formed in f64 and reaches the GPU as integers and small f32s: the window's first page, the camera's place in it, and the camera's light-space z in whole page widths plus a remainder. Depth is reversed and stored against a per-page base, an integer count of page widths from the anchor set when the page is allocated. An f32 base failed: with the anchor at the planet's centre, the camera sat 4.5 million metres out along a 45° sun, the base moved in half-metre steps, and the whole foreground read as shadowed.
- Each frame, in `Phase::ShadowPages` (after the depth prepass): page rectangles under changed casters are marked dirty; every depth pixel requests the pages its lookup reads (at its level and `filter_levels` coarser, corners deduplicated); one 1,024-thread workgroup frees pages whose window slot moved on or that went unused for `retain_frames`, allocates coarse levels first, and lists dirty pages (at most `max_draws`) in `cull::bin` format; the listed pages are cleared. Then lighting publishes `VsmFrame` and each drawing feature bins its casters into the pages with `cull::Binner` and draws them clipped to each page (four clip distances, `vsm_page_vertex`).
- Casters report what changed through `ShadowCasterChanges` on the blackboard: spheres in a view's render space, both old and new bounds. More than 1,024 spheres (or 8,192 page rectangles) drop every cached page instead. So does a change of configuration or anchor. A light turning by less than `light_drift` of its angular radius (default 0.05; at least 1e-6 rad) since its pages were drawn keeps them: they stay drawn along the old direction while direct light uses the true one, so a sun moving with the time of day redraws nothing. Past that, every cached page goes.
- Lookup (`vsm_visibility` in `lights.wesl`): each tap goes through the page table, so a filter crosses page edges freely, with the last page cached per lookup. 8 blocker taps at the pixel's level, and 8 three levels coarser only where those find nothing; penumbra = blocker distance × tan(angular radius); the level is the pixel's footprint or the one holding the penumbra in three texels, the next level fading in over the top quarter of each band. Then a 12-tap disc of bilinear comparisons against the receiver plane, bias half a texel plus half a texel per unit of slope. A level that isn't resident hands over to the next coarser. Full umbra (all 8 fine taps blocked, penumbra under two texels) stops early. Media take one bilinear tap at the finest resident level.
- A full pool coarsens every pixel evenly instead of leaving holes in the finest levels: allocation raises a level bias by a quarter level each frame that requests overflow, up to 4. It lowers it a quarter level at a time once 1.5 times the requests would fit in 90% of the pool. Marking and lookups add that bias to every pixel's level; there is no CPU readback.
- `Lighting::virtual_shadow_stats` reads the counters back (blocking): requested, resident, drawn, pending, overflow, free, the level bias, and peaks since the last reset.

**Environment light** (`EnvironmentDesc`: a space, a radiance, an intensity; nits, turning with the space).
- Radiance is `Uniform`, `Sh9` (band-2 spherical harmonics), `Cube` (a texture) or `Atmosphere`. Views pick one with `set_view_environment` or use the default.
- Diffuse and fuzz use SH irradiance (band weights 1, 2/3, 1/4), except under `Atmosphere`, which has an irradiance table (below). Band 2 is the same approximation for a `Cube` or `Sh9` source with a concentrated horizon; none has been measured.
- Specular and coat sample a prefiltered probe cube (128² faces, 8 mips, `Rgba16Float`) at lod = roughness x 7. Without a probe they read the SH, blurred toward the cosine lobe as roughness grows (exact only for uniform or linear environments). Directions that dip below the geometric normal fade out.
- A `Cube` source is baked once, in the frame it is set, by compute passes in the graph: resample to a 256² capture, box-downsample, GGX-prefilter each probe mip (256 samples per texel at mip 1, 4x more per rougher mip, up to 16,384), project the 64² capture mip to SH.
- Range: f16 tops out at 65,504, skies run from 1e-5 nits to 1.6e9 (sun disc in an HDRI). Each probe is stored times a power of two chosen so its brightest channel is near 16,384, and lit passes divide it out. SH stays in f32. NaN and infinity read as 0. `Rgba32Float` sources are read with `textureLoad`.
- Hazard: a cube must not contain the sun disc when a directional light already stands for the sun. The sun would be counted twice.
- `Radiance::Atmosphere`: the `sky` crate writes this environment's SH and irradiance table each frame from its sky-view table (no sun disc). It has no probe, and `sky` must be registered after `Lighting`.
- The irradiance table holds 33 zenith angles by 16 azimuths about the view's up (8.5 KB per environment, 136 KB for all 16 slots). Rows blend linearly in cos θ, so an upward surface is exact and a sky-over-ground step nearly so. It exists because band-2 SH gave upward snow 9% too much of the sky (13% in red).
- Limits: 16 environments, 8 probes (8.4 MiB). Going over is reported, not fatal. An environment without a probe uses SH for reflections.

**Atmospheres** (`AtmosphereDesc`: a space and a medium, around the space's origin; at most 4).
- Lighting bakes a transmittance table (256x64) and a multiscattering table (32x32), both `Rgba16Float`, one layer per atmosphere, when one is created or changed.
- One atmosphere per view (`set_view_atmosphere` or the default). Each frame lighting writes the view's up direction, distance from the planet's centre and altitude, with altitude in f64 so it stays exact 6,400 km out. A shaded point's altitude is computed from the camera's without cancellation.
- `Illuminance::Intensity` is the body's own light above the atmosphere. It falls with distance squared, and lit passes multiply it by the transmittance toward the light at each shaded point (one table read per pixel). Past the terminator the planet hides the sun, softened over the sun's angular radius: half the disc at the horizon, none an angular radius below.
- `Illuminance::Lux` is light as received, already through any air. It is never attenuated and does not drive atmospheric scattering, since that needs the light above the atmosphere.
- The `sky` crate owns the sky-view table, the aerial-perspective volume, the sky background and sun discs, and reads the rest from group 2. Empty rays sample the sky-view table; from above the atmosphere a narrow limb band is marched directly because that grazing chord is the filter's hardest case. Grazing opaque depth uses the same direct treatment, while other surface pixels reconstruct the aerial volume. The sun disc is drawn in the composite and is not in the table or the SH.

## Measured

Metal, M3 Max, from `crates/mesh/tests/lit_scene.rs` and `crates/lighting/tests` when the decisions were written. Not re-run for this file. Errors are in f16 steps (one step of the expected value plus 1e-4 relative); the HDR target is `Rgba16Float`.
- White furnace, uniform 20,000 nits: plane worst 0.90 steps against the CPU mirror, sphere 2.8.
- SH sky in a space rotated 90 degrees: plane 0.89, sphere 1.96.
- Cube bake of a smooth sky: GPU SH within 7.7e-4 of band 0 of the CPU projection. Probe mips within 0.10% (mip 0), 0.32% (mip 1) and 0.25% (mips 2 to 7) of a 16,384-sample reference.
- Extreme range: a 5,000-nit sky holding a 1e9-nit disc keeps SH within 2.7e-3 of band 0. Starlight at 1e-5 nits within 1.3e-4.
- Reflections pick the right probe and lod: plane worst 0.34%, sphere 0.73%.
- Sun transmittance against exact optical-depth integration: zenith and 5 degrees within 1e-3 relative.
- A lit sphere on a plane matches the CPU mirrors per pixel (plane 3.2e-4, sphere 4.9e-3).
- Atmosphere environment integration, re-run after the sky-table work in `mesh/tests/atmosphere.rs`: worst relative error 9.13e-4 on the checked pixels, with ambient contributing 17.8% there so the signal is real. Full sky numerical conformance is documented in `crates/sky/README.md`.

## Not built / known limits

- Directional lights only. No point, spot or area lights, and no clustering.
- Cascades: shadows stop at the last cascade (default 1 km); every cascade is redrawn every frame. Virtual shadow maps remove both limits but are opt-in.
- Virtual shadow maps: `terrain` and `mesh` draw pages and request them from their depth prepasses; a surface drawn without a prepass gets none. The explorer draws no `Meshes` (its material sandbox has its own fixture shader without lighting's shadows), so mesh pages are exercised only by `mesh/tests/lit_scene.rs`. A light turning faster than its drift allowance redraws every requested page every frame. Pages need clip distances and first-instance indirect draws.
- No ambient or specular occlusion. Concave geometry is lit as if open to the sky. This is the largest known error in lit shading.
- Ambient light is the environment you give it. Only `Radiance::Atmosphere` follows the sky, as SH. A `Cube` is not captured from the sky.
- No local probes, screen-space reflections or global illumination. Probe prefiltering ignores anisotropic lobes.
- A cube is baked in one frame (about 30M texture samples). Dynamic cubes would need time-sliced re-baking, which is not built.
- One atmosphere per view. A scene with two planets with air needs a view each.
- Penumbrae saturate at three texels of projected disc radius. Small contacts are limited by reconstruction width. There is no separate contact-shadow pass.
