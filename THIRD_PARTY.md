# Third-party code in the renderer

Everything below is ported into `crates/shaders` (`wesl/color/tonemap.wesl`, mirrored in
`src/color/tonemap.rs`). Licence texts are under `third_party/`. Each ported function carries
its source file, licence and credit in the header of the shader file.

**What must ship with binaries that embed the shader text** (the WGSL is compiled into the
binary through `include_str!`): the licence texts of every row below, with their copyright
lines, in the product's third-party notices (for example one combined licences file or an
about screen). MIT needs the copyright and permission notice; Apache-2.0 needs a copy of the
licence and, for modified files, a notice that they were modified (given in the shader header).
None of the sources has a NOTICE file, so Apache section 4(d) adds nothing.

| Item | Source | Licence | Notice file | Status |
|---|---|---|---|---|
| Luminance, Reinhard on luminance, SomewhatBoringDisplayTransform (Tomasz Stachowiak) | Bevy v0.20.1 (commit a0577b5c), `crates/bevy_core_pipeline/src/tonemapping.wesl` | MIT OR Apache-2.0; **MIT elected** | `third_party/bevy/LICENSE-MIT` (verbatim copy; it has no copyright line, credit "Bevy Contributors") | Verified in the clone |
| ACES fitted (Stephen Hill's RRT+ODT fit), via Bevy | `TheRealMJP/BakingLab` `BakingLab/ACES.hlsl` | MIT, Copyright (c) 2016 MJP; the file states "All code licensed under the MIT license" and credits Stephen Hill (@self_shadow) | `third_party/bakinglab/LICENSE` (fetched from upstream) | Verified upstream. Note: this is a curve fit and matrices, not AMPAS code; the name "ACES" is the Academy's |
| Khronos PBR Neutral, via Bevy | `KhronosGroup/ToneMapping` `PBR_Neutral/pbrNeutral.glsl` | Apache-2.0, Copyright 2024 The Khronos Group Inc. (`.reuse/dep5`) | `third_party/khronos-tonemapping/LICENSE-Apache-2.0.txt` | Verified upstream. Our copy is a modified translation (marked in the shader header, as Apache 4(b) requires) |
| AgX, analytic polynomial form | "Minimal AgX Implementation", Benjamin Wrensch, iolite-engine.com/blog_posts/minimal_agx_implementation | MIT, Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch) | `third_party/iolite/LICENSE` | Code licence verified (header in the post's code block). **Caveat below** |

## AgX caveat

The ported code is MIT. The constants in it (inset/outset matrices, the -12.47393..4.026069 EV
range, the fitted curve) derive from Troy Sobotka's AgX (`sobotka/AgX`, OCIO config), and that
repository has no licence file (GitHub's licence API returns 404 for `sobotka/AgX`,
`MrLixm/AgXc` and `EaryChow/AgX_LUT_Gen`). Numeric constants and a mathematical fit are
unlikely to carry copyright of their own, and the same constants ship in three.js (MIT) and
Filament (Apache-2.0), but this is not a legal opinion. The AgX section of `tonemap.wesl` is
self-contained so it can be dropped. Bevy's AgX LUT, TonyMcMapface and Blender Filmic are
not ported (LUT-based; licences unresolved or unverified).

Only the code inside the MIT-headed block of the iolite post is used (6th-order polynomial).
The 7th-order variant in its appendix, and the Rec.2020 formulations of Filament/three.js, are
not used.

## MaterialX (microfacet BSDF math)

Ported into `crates/shaders` (`wesl/pbr/microfacet.wesl`, mirrored in `src/pbr/microfacet.rs`):
GGX NDF and Smith G, the analytic GGX directional-albedo fit and Turquin energy compensation,
Fresnel (Schlick family, Hoffman-Schlick F82, exact dielectric and conductor, thin-film Airy),
energy-preserving Oren-Nayar (EON) diffuse, and Zeltner LTC sheen.

| Item | Source | Licence | Notice file | Status |
|---|---|---|---|---|
| All functions listed in the header of `microfacet.wesl` | `AcademySoftwareFoundation/MaterialX` v1.39.6 (commit 670d0928feb760bdc7c52f86690aa0837afe35cd), `libraries/pbrlib/genglsl/lib/mx_microfacet{,_specular,_diffuse,_sheen}.glsl`, `libraries/pbrlib/genglsl/mx_roughness_{anisotropy,dual}.glsl` | Apache-2.0 (repository `LICENSE`); the ported files carry no per-file header and no copyright line | `third_party/materialx/LICENSE` (verbatim copy of the tag's `LICENSE`) | Verified in the clone. Our copy is a modified translation (marked in the shader header, Apache 4(b)) |
| Zeltner sheen fits and LTC lobe | adapted by MaterialX from `tizian/ltc-sheen` (Zeltner, Burley, Chiang, SIGGRAPH 2022) | `tizian/ltc-sheen` is Apache-2.0 (GitHub licence API; its `LICENSE` is the unfilled Apache template, no copyright holder named) | covered by the MaterialX licence copy; no separate text | Licence verified; the upstream copyright holder is not stated in its repository |
| Thin-film (Airy) Fresnel | Belcour and Barla 2017, "A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence", as adapted by MaterialX | MaterialX's adaptation is Apache-2.0. The licence of Belcour's own reference code is **not verified**: the paper's project page (checked) names no licence and links no reference code of his own, only third-party ports | none | **Unresolved upstream provenance**; the thin-film section (`mx_eval_sensitivity`, `mx_fresnel_airy`, `mx_fresnel_conductor_phase_polarized`) is self-contained and can be dropped |
| EON Oren-Nayar constants and albedo, Fujii's improved Oren-Nayar | Portsmouth et al., JCGT 2025; Fujii 2020 (mimosa-pudica.net); the OpenPBR specification | Published formulas, implemented via MaterialX | none | Formulas only, no upstream code copied |

**Modifications that change results** (beyond the translation itself): the thin-film Schlick
branch uses R23 = F for both polarizations where MaterialX writes 0.5 · F, which halved the
reflectance (a film of index 1 must leave the substrate unchanged; `tests/microfacet.rs`).
`layered` passes EON the signed l·v where MaterialX's `mx_oren_nayar_diffuse_bsdf` clamps it to
be positive, which added up to 12 % energy (`tests/layered.rs`).
`shaders::pbr::layered` composes the lobes after MaterialX's `open_pbr_surface.mtlx` graph
(same Apache-2.0 licence).
`layered_indirect` (environment light in split-sum form) follows the `CLOSURE_TYPE_INDIRECT` branches
of `libraries/pbrlib/genglsl/mx_{dielectric,conductor,generalized_schlick,sheen,oren_nayar_diffuse,subsurface}_bsdf.glsl`
and `lib/mx_environment_prefilter.glsl` (`mx_environment_radiance`, `mx_environment_irradiance`) at v1.39.6:
the per-lobe factor in front of `Li` becomes the returned weight, with the same throughputs. The
lookup direction uses Lagarde's dominant-direction formula ("Moving Frostbite to PBR", 2014), a
published formula and not copied code. Subsurface uses the energy-compensated Oren-Nayar albedo, not
MaterialX's `Li * color * weight`.

No NOTICE file exists in the MaterialX repository (only `LICENSE` and `THIRD-PARTY.md`, which lists
code MaterialX itself vendors, none of it in the files ported here).

## Atmosphere (Bevy, Hillaire 2020, Bruneton and Neyret 2008)

Ported into `crates/shaders` (`wesl/atmosphere.wesl`, mirrored in `src/atmosphere.rs`): the
medium densities and phase functions, ray/sphere geometry, Bruneton's transmittance-LUT
parameterization, Hillaire's multiple-scattering integrand and the sky-view parameterization,
as pure functions over a parameter struct (no passes or textures).

| Item | Source | Licence | Notice file | Status |
|---|---|---|---|---|
| Atmosphere geometry, LUT parameterizations, multiple-scattering integrand, phase functions, Earth/Mars coefficients | Bevy v0.20.1 (commit a0577b5c6a7b208719dd761c5c6a7a539e472a97), `crates/bevy_pbr/src/atmosphere/{functions,bruneton_functions,types,transmittance_lut,multiscattering_lut,sky_view_lut}.wesl`, `crates/bevy_render/src/maths.wesl` (`ray_sphere_intersect`), `crates/bevy_light/src/atmosphere.rs` (`ScatteringMedium::earth`, `::mars`, `PhaseFunction`, `Falloff`) | MIT OR Apache-2.0; **MIT elected** | `third_party/bevy/LICENSE-MIT` (already present, verbatim copy of the tag's `LICENSE-MIT`; no copyright line, credit "Bevy Contributors") | Verified in the clone. Our copy is a modified translation (marked in the shader header); every deviation from Bevy is listed there |
| Transmittance LUT mapping (`transmittance_lut_uv`, `transmittance_lut_r_mu`, `distance_to_top_atmosphere_boundary`, `distance_to_bottom_atmosphere_boundary`, `ray_intersects_ground`) | Eric Bruneton's code, carried in Bevy's `bruneton_functions.wesl` under his header | BSD-3-Clause, Copyright (c) 2008 INRIA and (c) 2017 Eric Bruneton | **In the header of `crates/shaders/wesl/atmosphere.wesl`, verbatim** (so it ships with the embedded shader text); no separate file under `third_party/` yet | Verified in the clone. BSD-3 needs the notice in redistributions of source and in the documentation of binaries |
| Algorithms: single and multiple scattering, sky-view and aerial-view parameterization | Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique", EGSR 2020 (Computer Graphics Forum 39(4)) | Published method; no code taken from the author's reference implementation (`sebh/UnrealEngineSkyAtmosphere`, MIT) beyond what Bevy carries | none | Formulas only |
| Algorithm: precomputed transmittance and its (r, mu) parameterization | Bruneton and Neyret, "Precomputed Atmospheric Scattering", EGSR 2008 | Published method; the code is Bruneton's as above | see above | Formulas only |
| Earth coefficients (Rayleigh 5.802e-6, 13.558e-6, 33.100e-6 /m, scale heights 8 and 1.2 km, ozone 0.650e-6, 1.881e-6, 0.085e-6 /m, Mie 3.996e-6 scattering and 0.444e-6 absorption /m) | Hillaire's paper and reference implementation; the same numbers are in Bevy's `ScatteringMedium::earth` (which swaps the Mie scattering and absorption, not copied) | Physical constants | none | Mars coefficients are Bevy's `ScatteringMedium::mars` (Schneegans et al. 2024, Table 1; Seidelmann et al. 2007 radius) |

**Changes of substance** (beyond the translation): analytic exponential and tent densities with
physical metre scale heights instead of Bevy's baked density LUT; Hillaire's Mie split; midpoint-rule
integration; the sun direction of the multiple-scattering LUT uses the zenith cosine itself; the
ground term of multiple scattering has the Lambert 1/pi; exact `acos`/`atan2` in the sky-view
mapping; `unit_to_sub_uvs` an exact inverse of `sub_uvs_to_unit`; differences of squares and the
altitude along a ray written to avoid f32 cancellation at planetary radii. The header of
`atmosphere.wesl` numbers each one.
