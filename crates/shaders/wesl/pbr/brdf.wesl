// Pure BRDF terms for the standard (GGX / Smith / Schlick / Burley) direct-light model.
// Level 0 shader library.
//
// Plain WGSL: no bindings, no imports, no conditional compilation, so the file concatenates
// into any module today and can become a WESL module later without edits. Every function takes
// scalars and vectors only (never lights, views or material structs); decision 0008 s1 keeps
// materials and lighting apart, so this file is what lighting calls, not what materials call.
// The Rust mirror is `shaders::pbr::brdf`; expression order and constant digits are identical,
// and the GPU conformance test (tools/conformance) compares the two.
//
// SOURCE AND LICENCE
//   Bevy v0.20.1 (tag), crates/bevy_pbr/src/render/pbr_lighting.wesl
//   Copyright "Bevy Contributors"; MIT OR Apache-2.0 (elected: MIT).
//   Functions ported (Bevy name @ line in that file -> name here):
//     D_GGX @146 -> d_ggx                       D_GGX_anisotropic @170 -> d_ggx_anisotropic
//     V_SmithGGXCorrelated @185 -> v_smith_ggx_correlated
//     V_GGX_anisotropic @194 -> v_ggx_anisotropic
//     F_Schlick_vec @306 -> f_schlick_vec       F_Schlick @314 -> f_schlick
//     fresnel @319 -> fresnel
//     specular_multiscatter @331 -> specular_multiscatter (struct arguments -> plain arguments)
//     Fd_Burley @510 -> fd_burley (struct arguments -> plain arguments)
//     F_AB @527 -> f_ab (the polynomial branch only; the DFG_LUT branch is not ported)
//     EnvBRDFApprox @542 -> env_brdf_approx
//     perceptualRoughnessToRoughness @546 -> perceptual_roughness_to_roughness
//   `specular` @405 (Bevy's standard-light specular) is the model behind `brdf_direct`, which is
//   NEW here (not in Bevy): it composes the terms above for one light, diffuse and specular
//   separate. The constant pi is written as a literal (Bevy: bevy_render/src/maths.wesl).
//
// NAMING: the names are not prefixed, as requested; concatenate this file only into modules that
// do not define `d_ggx`, `fresnel`, `f_schlick`, `BrdfSplit` etc. themselves.
//
// ROUGHNESS CONVENTIONS (Bevy's, kept exactly)
//   perceptual_roughness  the artist/material value in [0, 1] (linear).
//   roughness (alpha)     perceptual_roughness_to_roughness(perceptual_roughness) = clamp(p, 0.089, 1)^2.
//                         `d_ggx`, `v_smith_ggx_correlated` and `fd_burley` take THIS ("roughness"
//                         in Bevy's argument names), not the perceptual value. `f_ab` takes the
//                         perceptual value (as Bevy: F_AB(perceptual_roughness, NdotV)).
//
// NUMERICAL GUARDS (all of Bevy's, and nothing added)
//   - perceptual_roughness_to_roughness clamps perceptual roughness to [0.089, 1.0]: "to prevent
//     precision problems", Filament recommends 0.089 for mobile (0.045 elsewhere). Hence alpha >= 0.007921.
//   - f_ab keeps both outputs >= 0.00005 so `1 / (F_ab.x + F_ab.y)` in specular_multiscatter cannot divide by zero.
//   - fresnel clamps f90 to [0, 1] (saturate of dot(f0, 16.5)); 16.5 is Bevy's `50.0 * 0.33`,
//     written as the decimal so the shader compiler and Rust round it identically.
//   - NOT guarded in Bevy, and not here: `d_ggx` is 0/0 when alpha = 0 and n_dot_h = 1 (callers pass
//     the clamped alpha); `v_smith_ggx_correlated` and `v_ggx_anisotropic` divide by
//     zero when n_dot_v and n_dot_l are both 0 (Bevy clamps n_dot_v to >= 0.0001 at the call site, and so
//     must callers of `brdf_direct`); `f_schlick` takes pow(1 - x, 5), so x must be <= 1.
//
// All angle cosines are expected pre-clamped to [0, 1] by the caller, as Bevy's derive_lighting_input does.

// ---------------------------------------------------------------------------------------------
// Result of the combined reference model. Diffuse and specular stay apart (decision 0008 s1).
// ---------------------------------------------------------------------------------------------
struct BrdfSplit {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
}

// ---------------------------------------------------------------------------------------------
// Roughness remap. Source: Bevy perceptualRoughnessToRoughness (@546).
// ---------------------------------------------------------------------------------------------
fn perceptual_roughness_to_roughness(perceptual_roughness: f32) -> f32 {
    // clamp perceptual roughness to prevent precision problems
    // According to Filament design 0.089 is recommended for mobile
    // Filament uses 0.045 for non-mobile
    let clamped_perceptual_roughness = clamp(perceptual_roughness, 0.089, 1.0);
    return clamped_perceptual_roughness * clamped_perceptual_roughness;
}

// ---------------------------------------------------------------------------------------------
// Normal distribution. Source: Bevy D_GGX (@146), based on Filament (Walter 2007).
// D_GGX(h, a) = a^2 / { pi ((n.h)^2 (a^2 - 1) + 1)^2 }, in the precision-friendly form
// k = a / (1 - (n.h)^2 + (n.h a)^2), D = k^2 / pi.
// `roughness` is alpha (see conventions above), must be > 0. Result in 1/sr.
// ---------------------------------------------------------------------------------------------
fn d_ggx(roughness: f32, n_dot_h: f32) -> f32 {
    let one_minus_n_dot_h_squared = 1.0 - n_dot_h * n_dot_h;
    let a = n_dot_h * roughness;
    let k = roughness / (one_minus_n_dot_h_squared + a * a);
    let d = k * k * (1.0 / 3.141592653589793);
    return d;
}

// Anisotropic GGX (KHR_materials_anisotropy). Source: Bevy D_GGX_anisotropic (@170).
// `at`, `ab`: alpha along the tangent and bitangent. The three dot products are of the
// half vector with the surface normal, tangent and bitangent.
fn d_ggx_anisotropic(at: f32, ab: f32, n_dot_h: f32, t_dot_h: f32, b_dot_h: f32) -> f32 {
    let a2 = at * ab;
    let f = vec3<f32>(ab * t_dot_h, at * b_dot_h, a2 * n_dot_h);
    let w2 = a2 / dot(f, f);
    let d = a2 * w2 * w2 * (1.0 / 3.141592653589793);
    return d;
}

// ---------------------------------------------------------------------------------------------
// Visibility V = G / (4 n.v n.l). Source: Bevy V_SmithGGXCorrelated (@185) (Filament).
// `roughness` is alpha. Divides by zero if n_dot_v = n_dot_l = 0 (see guards above).
// ---------------------------------------------------------------------------------------------
fn v_smith_ggx_correlated(roughness: f32, n_dot_v: f32, n_dot_l: f32) -> f32 {
    let a2 = roughness * roughness;
    let lambda_v = n_dot_l * sqrt((n_dot_v - a2 * n_dot_v) * n_dot_v + a2);
    let lambda_l = n_dot_v * sqrt((n_dot_l - a2 * n_dot_l) * n_dot_l + a2);
    let v = 0.5 / (lambda_v + lambda_l);
    return v;
}

// Anisotropic visibility. Source: Bevy V_GGX_anisotropic (@194). Argument order is Bevy's.
// The result is saturated to [0, 1] as in the source.
fn v_ggx_anisotropic(
    at: f32,
    ab: f32,
    n_dot_l: f32,
    n_dot_v: f32,
    b_dot_v: f32,
    t_dot_v: f32,
    t_dot_l: f32,
    b_dot_l: f32,
) -> f32 {
    let ggx_v = n_dot_l * length(vec3<f32>(at * t_dot_v, ab * b_dot_v, n_dot_v));
    let ggx_l = n_dot_v * length(vec3<f32>(at * t_dot_l, ab * b_dot_l, n_dot_l));
    let v = 0.5 / (ggx_v + ggx_l);
    return saturate(v);
}

// ---------------------------------------------------------------------------------------------
// Fresnel (Schlick 1994): f0 + (f90 - f0) (1 - v.h)^5. Source: Bevy F_Schlick (@314) and
// F_Schlick_vec (@306). `v_dot_h` is the cosine between either light or view and the half vector
// (they are equal); in [0, 1].
// ---------------------------------------------------------------------------------------------
fn f_schlick_vec(f0: vec3<f32>, f90: f32, v_dot_h: f32) -> vec3<f32> {
    // not using mix to keep the vec3 and float versions identical
    return f0 + (f90 - f0) * pow(1.0 - v_dot_h, 5.0);
}

fn f_schlick(f0: f32, f90: f32, v_dot_h: f32) -> f32 {
    // not using mix to keep the vec3 and float versions identical
    return f0 + (f90 - f0) * pow(1.0 - v_dot_h, 5.0);
}

// Source: Bevy fresnel (@319). Takes f0 and l.h; f90 is derived from f0 (suitable for ambient
// occlusion, Filament "occlusion"): saturate(dot(f0, 16.5)), so f90 = 1 for f0 >= ~0.02.
fn fresnel(f0: vec3<f32>, l_dot_h: f32) -> vec3<f32> {
    // f_90 suitable for ambient occlusion
    // see https://google.github.io/filament/Filament.md.html#lighting/occlusion
    let f90 = saturate(dot(f0, vec3<f32>(16.5)));
    return f_schlick_vec(f0, f90, l_dot_h);
}

// ---------------------------------------------------------------------------------------------
// Multiscattering specular. Source: Bevy specular_multiscatter (@331), Filament
// "energy compensation". Bevy's struct arguments are plain arguments here:
//   d, v, f          the distribution, visibility and Fresnel terms for this light/view pair
//   f0               specular colour at normal incidence
//   f_ab             scale/bias from `f_ab` (x + y is Filament's dfg.y)
//   specular_intensity  Bevy's per-light specular multiplier (1.0 = unmodified)
// Returns the specular BRDF value (1/sr), before multiplication by n.l and light colour.
// ---------------------------------------------------------------------------------------------
fn specular_multiscatter(
    d: f32,
    v: f32,
    f: vec3<f32>,
    f0: vec3<f32>,
    f_ab: vec2<f32>,
    specular_intensity: f32,
) -> vec3<f32> {
    var fr = (specular_intensity * d * v) * f;
    // f_ab.x + f_ab.y is dfg.y in Filament
    // See section 9.5 and listing 29 in the Filament spec
    fr *= 1.0 + f0 * (1.0 / (f_ab.x + f_ab.y) - 1.0);
    return fr;
}

// ---------------------------------------------------------------------------------------------
// Diffuse: Burley / Disney (Filament citation-burley12). Source: Bevy Fd_Burley (@510).
// `roughness` is alpha (Bevy passes the base layer's `roughness`, which is alpha). Result in 1/sr,
// excludes the diffuse colour. Bevy's inputs: NdotV, NdotL, LdotH.
// ---------------------------------------------------------------------------------------------
fn fd_burley(roughness: f32, n_dot_v: f32, n_dot_l: f32, l_dot_h: f32) -> f32 {
    let f90 = 0.5 + 2.0 * roughness * l_dot_h * l_dot_h;
    let light_scatter = f_schlick(1.0, f90, n_dot_l);
    let view_scatter = f_schlick(1.0, f90, n_dot_v);
    return light_scatter * view_scatter * (1.0 / 3.141592653589793);
}

// ---------------------------------------------------------------------------------------------
// Split-sum scale/bias approximation. Source: Bevy F_AB (@527), polynomial branch only (the
// source is Unreal's mobile shading blog post; the DFG LUT is not ported). Takes the PERCEPTUAL
// roughness. Returns (scale, bias) for env_brdf_approx; each >= 0.00005.
// ---------------------------------------------------------------------------------------------
fn f_ab(perceptual_roughness: f32, n_dot_v: f32) -> vec2<f32> {
    // Polynomial approximation, see https://www.unrealengine.com/en-US/blog/physically-based-shading-on-mobile
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = perceptual_roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    // Keep f_ab positive to avoid divide-by-zero in downstream BRDF terms.
    let f_ab_epsilon = 0.00005;
    return max(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(f_ab_epsilon));
}

// Source: Bevy EnvBRDFApprox (@542): directional albedo of a surface with specular colour f0.
fn env_brdf_approx(f0: vec3<f32>, f_ab: vec2<f32>) -> vec3<f32> {
    return f0 * f_ab.x + f_ab.y;
}

// ---------------------------------------------------------------------------------------------
// Combined reference model: one light, one view. NEW here, composed from Bevy's standard path
// (`specular` @405 + `Fd_Burley` @510, with specular_intensity = 1).
//   n_dot_v  caller clamps to >= 0.0001 as Bevy does (pbr_functions.wesl:349)
//   n_dot_l, n_dot_h, l_dot_h  in [0, 1]
//   perceptual_roughness  material value; remapped here with perceptual_roughness_to_roughness
//   f0                specular colour at normal incidence (0.04 dielectric, base colour for metal)
//   diffuse_color     diffuse albedo (already zero for metals)
// The result is the BRDF f(v, l) in 1/sr: NOT multiplied by n_dot_l or light colour. The caller
// computes radiance = (split.diffuse + split.specular) * illuminance * n_dot_l, or composites
// the two parts separately (subsurface blurs diffuse only).
// ---------------------------------------------------------------------------------------------
fn brdf_direct(
    n_dot_v: f32,
    n_dot_l: f32,
    n_dot_h: f32,
    l_dot_h: f32,
    perceptual_roughness: f32,
    f0: vec3<f32>,
    diffuse_color: vec3<f32>,
) -> BrdfSplit {
    let roughness = perceptual_roughness_to_roughness(perceptual_roughness);
    let ab = f_ab(perceptual_roughness, n_dot_v);

    let d = d_ggx(roughness, n_dot_h);
    let v = v_smith_ggx_correlated(roughness, n_dot_v, n_dot_l);
    let f = fresnel(f0, l_dot_h);

    var out: BrdfSplit;
    out.specular = specular_multiscatter(d, v, f, f0, ab, 1.0);
    out.diffuse = diffuse_color * fd_burley(roughness, n_dot_v, n_dot_l, l_dot_h);
    return out;
}
