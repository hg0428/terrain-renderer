# lighting

Owns every light the renderer shades with: directional lights, shadow maps, environment light (sky or studio light from all directions) and atmospheres. Lit surfaces get all of it from one bind group. Level 3, used by `mesh`, `terrain` and `sky`.

Plan: the lighting model and the binding layout will change ([foundations §6 and §9](../../docs/foundations.md#6-light-and-air)). This file describes today's code, not a commitment.

## How it works now

**Bind groups of a lit pass.**
- Group 0: bindless textures and samplers, owned by `gpu`.
- Group 1: views and frame constants, owned by `render-core`.
- Group 2: lighting's data, 8 entries (`GROUP2_ENTRIES`): light ranges, light records, shadow atlas, environments, probe cubes, transmittance tables, atmosphere parameters, multiscattering tables. Each drawing feature builds its own layout from those entries (wgpu treats equal layouts as one) and fills it with `LightingFrame::bindings()`. Passes declare their reads with `LightingFrame::declare`.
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
- Lookup is gather-PCF (percentage-closer filtering): a 3x3 tent filter built from four `textureGather` reads over a 4x4 block, compared in shader code, kept inside the cascade's rectangle. Cascades blend across their overlap.
- Biases: a normal offset of 1.5 texels times (1 + sin of the light angle), and a depth bias of half a texel times the slope (tan of the light angle, capped at 8).
- A light's angular radius floors GGX roughness at the square root of that radius, so a highlight is never smaller than the sun's disc. This changes the highlight's size, not its position.
- Publishing: in the `Upload` phase lighting uploads the records, clears the atlas and puts `LightingFrame` and `ShadowViews` (cascade, view, light record, atlas rectangle; at most 64) on the graph blackboard. More than 64 are dropped and reported. In the `Shadows` phase each drawing feature draws its own casters into those rectangles. Lit passes declare reads of the lighting resources, so the graph orders them after the shadows.

**Environment light** (`EnvironmentDesc`: a space, a radiance, an intensity; nits, turning with the space).
- Radiance is `Uniform`, `Sh9` (band-2 spherical harmonics), `Cube` (a texture) or `Atmosphere`. Views pick one with `set_view_environment` or use the default.
- Diffuse and fuzz use SH irradiance (band weights 1, 2/3, 1/4).
- Specular and coat sample a prefiltered probe cube (128² faces, 8 mips, `Rgba16Float`) at lod = roughness x 7. Without a probe they read the SH, blurred toward the cosine lobe as roughness grows (exact only for uniform or linear environments). Directions that dip below the geometric normal fade out.
- A `Cube` source is baked once, in the frame it is set, by compute passes in the graph: resample to a 256² capture, box-downsample, GGX-prefilter each probe mip (256 samples per texel at mip 1, 4x more per rougher mip, up to 16,384), project the 64² capture mip to SH.
- Range: f16 tops out at 65,504, skies run from 1e-5 nits to 1.6e9 (sun disc in an HDRI). Each probe is stored times a power of two chosen so its brightest channel is near 16,384, and lit passes divide it out. SH stays in f32. NaN and infinity read as 0. `Rgba32Float` sources are read with `textureLoad`.
- Hazard: a cube must not contain the sun disc when a directional light already stands for the sun. The sun would be counted twice.
- `Radiance::Atmosphere`: the `sky` crate writes this environment's SH each frame from its sky-view table (no sun disc). It has no probe, and `sky` must be registered after `Lighting`.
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
- Shadows stop at the last cascade (default 1 km). Beyond it surfaces are unshadowed.
- Every cascade is redrawn every frame. Casters are culled per cascade by `cull`, but nothing is cached.
- No ambient or specular occlusion. Concave geometry is lit as if open to the sky. This is the largest known error in lit shading.
- Ambient light is the environment you give it. Only `Radiance::Atmosphere` follows the sky, as SH. A `Cube` is not captured from the sky.
- No local probes, screen-space reflections or global illumination. Probe prefiltering ignores anisotropic lobes.
- A cube is baked in one frame (about 30M texture samples). Dynamic cubes would need time-sliced re-baking, which is not built.
- One atmosphere per view. A scene with two planets with air needs a view each.
- Disc lights have no penumbra search (PCSS), and no contact shadows.
