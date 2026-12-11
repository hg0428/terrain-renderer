# shaders

Level 0 shader library. It holds the WESL modules for surface types, the BSDF, atmosphere math and tonemapping, and the code that links them into one WGSL module. It has no GPU dependency. GPU-against-Rust comparisons live in `tools/conformance`.

## How it works now

**Composition (`compose.rs`).** A `Library` maps module paths (`shaders::pbr::layered`, `precision`) to WESL source. Modules use `import path::item;`. A `Link` names a root module, `@if(flag)` feature flags and constants (importable as `import constants::NAME;`). `link()` returns the WGSL reachable from the root.
- A flag that the link does not set is an error, so a misspelt flag cannot silently pick a variant.
- wesl 0.6 prints declarations in random order. We sort them, so one link always gives the same text.
- `Link::key(&library)` is an FNV-1a hash of the library text, root, flags and constants. It is stable across runs and keys shader caches.
- `Linked::explain` maps GPU compiler line numbers back to the declaration and module. Comments are lost in linking, so it is per declaration.
- Every module imports what it uses. The `gpu` prelude (bindless tables) is added as module `gpu` by `render-core`.
- The header comment in `lib.rs` still says modules have "no imports, no `@if`". That is out of date.

**Three stages.** Geometry (a rasteriser, and later a visibility-buffer resolve or a ray hit) fills a `SurfaceInput`: position, normal, tangent, two UV sets, vertex colour, facing, pixel footprint, view direction and ids. A material function turns that into a `SurfaceSample`, the OpenPBR layer stack (base, specular, thin film, coat, fuzz, emission, optional transmission, subsurface and environment layers) plus a `profile` bit set saying which layers are present. Lighting turns a `SurfaceSample` into a `LitSample` with diffuse, specular, emission and transmission kept apart. Materials know nothing about lights. Lighting knows nothing about how a material was parameterised. Types are in `surface.wesl` with a field-for-field Rust mirror in `surface.rs`.

**Values carry derivatives.** Positions and UVs are `Dual3` and `Dual2`: a value plus its change per pixel in x and y. Implicit derivatives (`dpdx`, `textureSample`) need a 2x2 pixel quad, which a visibility-buffer resolve or a path tracer does not have. With explicit derivatives the same material code runs on every path. Helpers (`scale`, `offset`, `affine`, `transform`, axis projections for triplanar mapping, `footprint`) apply the chain rule, so changing a UV without its derivatives does not typecheck. Textures are read with `material::texture::sample_2d`, which calls `textureSampleGrad`.

**Material code purity.** Material code must not use implicit-derivative operations, implicit-level texture samples, quad operations or subgroup operations. `ShaderLibrary::shader_checked` in `render-core` walks the naga IR from named functions when a shader is built and rejects any of these, naming the function. `mesh` and `terrain` check `openpbr_evaluate` this way. Only the forward fragment entry point (`mesh.wesl`) calls `dpdx`/`dpdy`, to fill `SurfaceInput`.

**BSDF.** `pbr::microfacet` ports MaterialX's library (Apache-2.0): GGX with height-correlated Smith, an analytic directional-albedo fit and energy compensation, dielectric and conductor Fresnel, Hoffman-Schlick, thin film (Airy), energy-preserving Oren-Nayar (EON) diffuse and Zeltner sheen. `pbr::layered` stacks them after MaterialX's `open_pbr_surface.mtlx`, reflection only. Each layer passes `1 - weight * albedo` of the light to the layers below. Output is radiance per lux of a directional light, cosine included.

**Environment layers.** `env0` is the lower layer and `env1` the upper one; both sit over the base/thin-film/coat stack and under fuzz, gated by `PROFILE_ENV`. Snow is the implemented kind. Its `coverage` is horizontal area coverage (exact linear mixing, not opacity; two fractional layers are statistically independent because no correlation is carried), `thickness` is depth in metres, `color` is the optically deep volume albedo, and `roughness`/`ior` describe the air/ice interface. The volume is a finite Kubelka–Munk two-stream scattering slab (canonical scattering coefficient 300 m⁻¹) under a rough dielectric GGX interface. The volume response is diffuse; direct light also gets the interface specular lobe. In the indirect query the volume folds into `diffuse`, while the two interface lobes are returned as `env0` and `env1`. Emission underneath is attenuated through the same coverage-weighted snow transmittance and view-side interface throughput (not a reverse-path random walk). CPU producers must use `validate_environment_layers`; active unsupported kinds or malformed active snow render black in both implementations rather than falling back. The compact contract has no grain-size or density field, lateral BSSRDF transport, forward-scattering volume peak, mesostructure normals, or discrete glints yet. Thickness sets optical depth only; it does not displace geometry or change silhouettes.

**Deviations from MaterialX that change results** (each pinned by a test):
- EON uses the signed l.v. MaterialX clamps it, which added about 12 % energy (1.116 at roughness 1, n.v 0.2).
- The thin-film Schlick branch uses R23 = F. MaterialX uses 0.5 F, which halves the reflectance.
- Non-thin-walled subsurface is energy-compensated Oren-Nayar into `diffuse`, because MaterialX's version needs screen-space curvature.
- GGX uses the anisotropic Smith G2, not the average-alpha one.
- Environment layers (wet, snow, frost, dust, moss) are ours, not OpenPBR's. Active unsupported kinds render black.

**Bevy BRDF.** `pbr::brdf` is the port from Bevy, kept as a comparison. Lit features use the MaterialX lobes.

**Units.** Metres, radians, nits for emission, lux for light illuminance. `render-core` owns the view targets (`Rgba16Float` colour, `Depth32Float` reversed-Z depth, `Rg16Float` motion). Every pass writing colour multiplies by `pre_exposure = 1 / (1.2 * 2^EV100)` (`Camera::pre_exposure`).

## Rust twins

Most modules (surface, microfacet, layered, brdf, tonemap, atmosphere) have a hand-written Rust twin with the same operation order, used by tests, bakes and the CPU reference. docs/plan.md section 4.6 plans a GPU path tracer that imports the same shader modules. That would remove the reason for most twins and the tests that compare against them.

## Measured

- Bevy BRDF: specular albedo reaches 2.21 at f0 = 1, and Burley diffuse albedo reaches 1.56 at grazing view (`tests/brdf.rs`).
- Layered stack: a white dielectric stays within 2e-3 of albedo 1 in the EON test. `tests/layered.rs` bounds albedo for metals, all layers and the thin film. In the snow furnace grid, snow over a white dielectric reaches 1.0059 direct albedo (including coloured snow and coat/fuzz combinations); the six-lobe indirect snow sweep reaches 1.0000. Snow indirect/direct agreement is within 0.0153 for deep full-coverage snow, 0.0113 for thin partial cover, 0.0231 over coated metal and 0.0088 over transmitting subsurface (worst channel, at the grazing view in each case).
- GPU against twin (Metal, M3 Max, 4096 deterministic cases plus targeted snow edge cases, `tools/conformance/tests/layered.rs` and `layered_indirect.rs`): relative error bound 1e-4, or 1e-3 with a thin film. Measured worst margins are 8.1 % of the direct bound without a film and 25.5 % with one; indirect reaches 22.2 % of its bound. GPU coverage interpolation is within 0.3 % of its tighter algebraic test bound.

## Not built / known limits

- With `specular_weight` 0 (interface index 1), a white base still loses about 26 % at n.v 0.2. MaterialX's throughput uses the GGX albedo fit with F90 = 1. A fix needs the dielectric albedo tabulated by index.
- Energy compensation uses the isotropic fit at the average alpha. A white anisotropic metal measures 0.648 to 1.046: it over-compensates by up to 4.6 % at anisotropy 0.5 and loses a third of its energy at roughness 1, anisotropy 0.9.
- Thin film treats RGB as XYZ inside the Airy code. Coloured substrates are off by up to 0.19. Neutral ones are exact.
- Transmission reflects nothing here. Screen-space subsurface scattering is not built.
- Environment-layer evaluation exists in the BSDF, but no production material or terrain-tile producer supplies coverage/depth fields yet. The lighting crate's environment lookup still consumes only the original diffuse/fuzz/specular/coat lobes: snow-volume diffuse is included there, but the new `env0`/`env1` interface lobes are not yet consumed, so indirect snow-interface reflection is missing until lighting is updated; the direct sun-disk roughness floor likewise has not yet been extended to the two environment interfaces.
- No visibility-buffer resolve, no path tracer, no raster classes. Only the forward path exists.
