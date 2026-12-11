// The OpenPBR layer stack for one light direction (decision 0009 §5), composed after MaterialX's
// reference graph `libraries/bxdf/open_pbr_surface.mtlx` (v1.39.6, Apache-2.0) and its closures
// (`mx_dielectric_bsdf`, `mx_generalized_schlick_bsdf`, `mx_oren_nayar_diffuse_bsdf`,
// `mx_sheen_bsdf`, `mx_layer_bsdf`, `mx_mix_bsdf`, `mx_multiply_bsdf_color3`), reflection only.
// Mirrored in Rust by `shaders::pbr::layered`.
//
// Layering is albedo scaling: a layer passes `throughput = 1 − weight · E(v)` of the light to what
// is beneath it, E being its directional albedo toward the viewer (MaterialX's convention).
//
// Results are radiance per lux of a directional light: multiply by the light's illuminance
// (perpendicular to the light, lux) and visibility to get nits. The cosine is included.
//
// Kept apart: `diffuse` (light that entered the base: diffuse and subsurface, which the
// subsurface pass may blur) and `specular` (everything reflected at an interface: dielectric and
// metal specular, coat, fuzz).
//
// Deviations from the reference graph, all in the base:
// - subsurface (not thin-walled) is energy-compensated Oren–Nayar with the subsurface colour,
//   into `diffuse`; MaterialX's `mx_subsurface_bsdf` uses screen derivatives (curvature), which
//   this path cannot. The subsurface pass supplies the scattering.
// - thin-walled subsurface reflection uses the energy-compensated Oren–Nayar too (MaterialX uses
//   the uncompensated one there, which is not ported).
// - transmission reflects nothing here (scatter mode T only); the transparent path renders it.
// - the environment layers of `SurfaceSample` (wet, snow, …) are not applied yet.
// And two in closures: `mx_oren_nayar_diffuse_bsdf` clamps l·v to be positive, which breaks
// EON's energy conservation; the signed value is used (see layered_oren_nayar). And GGX's
// shadowing-masking uses the anisotropic Smith G2 instead of the average-alpha one (see
// layered_smith_g2). Energy compensation still uses the isotropic fit at the average alpha
// (a known gap at strong anisotropy, pinned in tests/layered.rs).
import shaders::surface::{SurfaceSample, PROFILE_COAT, PROFILE_FUZZ, PROFILE_THIN_FILM};
import shaders::pbr::microfacet::{
    MX_FLOAT_EPS, MX_PI_INV,
    mx_init_fresnel_dielectric, mx_init_fresnel_schlick, mx_compute_fresnel,
    mx_ggx_ndf, mx_ggx_smith_g2, mx_average_alpha, mx_ggx_dir_albedo, mx_ior_to_f0,
    mx_ggx_energy_compensation, mx_oren_nayar_compensated_diffuse, mx_ggx_dir_albedo_fd,
    mx_oren_nayar_compensated_diffuse_dir_albedo,
    mx_zeltner_sheen_brdf, mx_zeltner_sheen_dir_albedo, mx_fresnel_schlick_exp,
};

// MaterialX's BSDF closure value.
struct LayerBsdf {
    response: vec3f,
    throughput: vec3f,
}

struct LayeredResponse {
    diffuse: vec3f,
    specular: vec3f,
}

// `open_pbr_anisotropy`: roughness and anisotropy to GGX alphas (tangent, bitangent).
fn openpbr_alpha(roughness: f32, anisotropy: f32) -> vec2f {
    let inv = 1.0 - anisotropy;
    let ax = roughness * roughness * sqrt(2.0 / (1.0 + inv * inv));
    return vec2f(ax, inv * ax);
}

fn layered_forward(n: vec3f, v: vec3f) -> vec3f {
    return select(n, -n, dot(n, v) < 0.0);
}

// Height-correlated Smith G2 for anisotropic GGX (Heitz 2014, "Understanding the
// Masking-Shadowing Function", eq. 99 with the anisotropic Λ of §5.2). `lt` and `vt` are l and v
// in the tangent frame (x, y, n); n·l and n·v are clamped as the caller clamps them.
// DEVIATION: MaterialX evaluates G2 with the average alpha while D is anisotropic, which adds
// energy as anisotropy grows (a white metal integrates to 1.10 at roughness 0.5, anisotropy
// 0.5, n·v 0.3; 1.95 at anisotropy 0.9, n·v 0.1). This is the exact G2 for the anisotropic
// D; it equals MaterialX's mx_ggx_smith_g2 when the alphas are equal.
fn layered_smith_g2(lt: vec3f, vt: vec3f, n_dot_l: f32, n_dot_v: f32, alpha: vec2f) -> f32 {
    let a2 = alpha * alpha;
    let lambda_l = sqrt(n_dot_l * n_dot_l + a2.x * lt.x * lt.x + a2.y * lt.y * lt.y);
    let lambda_v = sqrt(n_dot_v * n_dot_v + a2.x * vt.x * vt.x + a2.y * vt.y * vt.y);
    return 2.0 * n_dot_l * n_dot_v / (lambda_l * n_dot_v + lambda_v * n_dot_l);
}

// `mx_dielectric_bsdf`, reflection. `n` faces the viewer; `x` is the tangent.
fn layered_dielectric(n: vec3f, x_in: vec3f, l: vec3f, v: vec3f, weight: f32, tint: vec3f, ior: f32, roughness: vec2f, tf_thickness: f32, tf_ior: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, tf_thickness, tf_ior);
    let f0 = mx_ior_to_f0(ior);
    let alpha = clamp(roughness, vec2f(MX_FLOAT_EPS), vec2f(1.0));
    let avg_alpha = mx_average_alpha(alpha);
    let x = normalize(x_in - dot(x_in, n) * n);
    let y = cross(n, x);
    let h = normalize(l + v);
    let n_dot_l = clamp(dot(n, l), MX_FLOAT_EPS, 1.0);
    let v_dot_h = clamp(dot(v, h), MX_FLOAT_EPS, 1.0);
    let ht = vec3f(dot(h, x), dot(h, y), dot(h, n));
    let f = mx_compute_fresnel(v_dot_h, fd);
    let d = mx_ggx_ndf(ht, alpha);
    let g = layered_smith_g2(vec3f(dot(l, x), dot(l, y), 0.0), vec3f(dot(v, x), dot(v, y), 0.0), n_dot_l, n_dot_v, alpha);
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, vec3f(f0), vec3f(1.0)) * comp;
    return LayerBsdf(d * f * g * comp * max(tint, vec3f(0.0)) * weight / (4.0 * n_dot_v), 1.0 - dir_albedo * weight);
}

// `mx_generalized_schlick_bsdf`, reflection.
fn layered_schlick(n: vec3f, x_in: vec3f, l: vec3f, v: vec3f, weight: f32, color0: vec3f, color82: vec3f, color90: vec3f, exponent: f32, roughness: vec2f, tf_thickness: f32, tf_ior: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let c0 = max(color0, vec3f(0.0));
    let c82 = max(color82, vec3f(0.0));
    let c90 = max(color90, vec3f(0.0));
    let fd = mx_init_fresnel_schlick(c0, c82, c90, exponent, tf_thickness, tf_ior);
    let alpha = clamp(roughness, vec2f(MX_FLOAT_EPS), vec2f(1.0));
    let avg_alpha = mx_average_alpha(alpha);
    let x = normalize(x_in - dot(x_in, n) * n);
    let y = cross(n, x);
    let h = normalize(l + v);
    let n_dot_l = clamp(dot(n, l), MX_FLOAT_EPS, 1.0);
    let v_dot_h = clamp(dot(v, h), MX_FLOAT_EPS, 1.0);
    let ht = vec3f(dot(h, x), dot(h, y), dot(h, n));
    let f = mx_compute_fresnel(v_dot_h, fd);
    let d = mx_ggx_ndf(ht, alpha);
    let g = layered_smith_g2(vec3f(dot(l, x), dot(l, y), 0.0), vec3f(dot(v, x), dot(v, y), 0.0), n_dot_l, n_dot_v, alpha);
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, c0, c90) * comp;
    let avg_dir_albedo = dot(dir_albedo, vec3f(1.0 / 3.0));
    return LayerBsdf(d * f * g * comp * weight / (4.0 * n_dot_v), vec3f(1.0 - avg_dir_albedo * weight));
}

// `mx_oren_nayar_diffuse_bsdf` with energy compensation, reflection.
fn layered_oren_nayar(n: vec3f, l: vec3f, v: vec3f, weight: f32, color: vec3f, roughness: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0 - weight)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let n_dot_l = clamp(dot(n, l), MX_FLOAT_EPS, 1.0);
    // DEVIATION: MaterialX clamps l·v to [1e-8, 1] here; EON needs the signed cosine (the clamp
    // adds up to 12 % energy at roughness 1, tests/layered.rs).
    let l_dot_v = clamp(dot(l, v), -1.0, 1.0);
    let diffuse = mx_oren_nayar_compensated_diffuse(n_dot_v, n_dot_l, l_dot_v, roughness, color);
    return LayerBsdf(diffuse * weight * n_dot_l * MX_PI_INV, vec3f(1.0 - weight));
}

// `mx_sheen_bsdf` in Zeltner mode, reflection.
fn layered_sheen(n: vec3f, l: vec3f, v: vec3f, weight: f32, color: vec3f, roughness_in: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let roughness = clamp(roughness_in, 0.01, 1.0);
    let fr = color * mx_zeltner_sheen_brdf(l, v, n, n_dot_v, roughness);
    let dir_albedo = mx_zeltner_sheen_dir_albedo(n_dot_v, roughness);
    return LayerBsdf(dir_albedo * fr * weight, vec3f(1.0 - dir_albedo * weight));
}

// OpenPBR's modulated specular IOR (`modulated_eta_s` in the graph): the base's IOR relative to
// the medium above it (the coat, by coat weight), with specular_weight scaling F0.
fn layered_modulated_eta(s: SurfaceSample, coat_weight: f32) -> f32 {
    let ratio = s.base.specular_ior / s.coat.ior;
    let ratio_tir_fix = select(s.coat.ior / s.base.specular_ior, ratio, ratio > 1.0);
    let eta_s = mix(s.base.specular_ior, ratio_tir_fix, coat_weight);
    let f0_sqrt = (eta_s - 1.0) / (eta_s + 1.0);
    let scaled_f0 = clamp(s.base.specular_weight * f0_sqrt * f0_sqrt, 0.0, 0.99999);
    let eps = sign(eta_s - 1.0) * sqrt(scaled_f0);
    return (1.0 + eps) / (1.0 - eps);
}

// The base specular roughness after the coat has roughened it (OpenPBR: the coat's roughness
// spreads into the lobes beneath it, by coat weight).
fn layered_effective_roughness(s: SurfaceSample, coat_weight: f32) -> f32 {
    let c4 = pow(s.coat.roughness, 4.0);
    let r4 = pow(s.base.specular_roughness, 4.0);
    let coat_affected = pow(min(1.0, 2.0 * c4 + r4), 0.25);
    return mix(s.base.specular_roughness, coat_affected, coat_weight);
}

// What the coat does to the light that reaches the base and comes back: darkening by internal
// reflection in the coat, times its absorption. Independent of the directions.
fn layered_coat_base_tint(s: SurfaceSample, coat_weight: f32) -> vec3f {
    let coat_f0 = mx_ior_to_f0(s.coat.ior);
    let k_coat = 1.0 - (1.0 - coat_f0) / (s.coat.ior * s.coat.ior);
    let e_dielectric = mix(s.base.color, s.base.subsurface_color, s.base.subsurface_weight);
    let e_base = mix(e_dielectric, s.base.color * s.base.specular_weight, s.base.metalness);
    let darkening = (1.0 - k_coat) / (1.0 - e_base * k_coat);
    let modulated = clamp(mix(vec3f(1.0), darkening, coat_weight * s.coat.darkening), vec3f(0.0), vec3f(1.0));
    let attenuation = clamp(mix(vec3f(1.0), s.coat.color, coat_weight), vec3f(0.0), vec3f(1.0));
    return modulated * attenuation;
}

// The whole stack for light arriving from `l` (unit, toward the light), seen from `v` (unit,
// toward the viewer). Zero when the light is below the shading normal's horizon.
fn layered_reflection(s: SurfaceSample, l: vec3f, v: vec3f) -> LayeredResponse {
    let n = layered_forward(s.geom.normal, v);
    if dot(n, l) <= 0.0 { return LayeredResponse(vec3f(0.0), vec3f(0.0)); }
    let x = s.geom.tangent;
    let has_coat = (s.profile & PROFILE_COAT) != 0u;
    let coat_weight = select(0.0, s.coat.weight, has_coat);
    let thin_film_weight = select(0.0, s.thin_film.weight, (s.profile & PROFILE_THIN_FILM) != 0u);
    let tf_nm = s.thin_film.thickness * 1000.0;

    // Roughening of the base by the coat, then the main lobe's alphas.
    let main_alpha = openpbr_alpha(layered_effective_roughness(s, coat_weight), s.base.specular_anisotropy);
    let eta = layered_modulated_eta(s, coat_weight);

    // Opaque dielectric base: diffuse, or subsurface (see the deviations above).
    let diffuse = layered_oren_nayar(n, l, v, s.base.weight, max(s.base.color, vec3f(0.0)), s.base.diffuse_roughness);
    let ss_color = max(s.base.subsurface_color, vec3f(0.0));
    var subsurface = layered_oren_nayar(n, l, v, 1.0, ss_color, s.base.diffuse_roughness).response;
    if s.geom.thin_walled {
        // mix(translucent (reflects nothing), reflection, 0.5 + 0.5 · anisotropy)
        subsurface *= 1.0 - (0.5 + 0.5 * s.base.subsurface_scatter_anisotropy);
    }
    let opaque = mix(diffuse.response, subsurface, s.base.subsurface_weight);
    let substrate = opaque * (1.0 - s.base.transmission_weight);

    // Dielectric specular over the substrate.
    var spec = layered_dielectric(n, x, l, v, 1.0, s.base.specular_color, eta, main_alpha, 0.0, 1.0);
    if thin_film_weight > 0.0 {
        let tf = layered_dielectric(n, x, l, v, 1.0, s.base.specular_color, eta, main_alpha, tf_nm, s.thin_film.ior);
        spec = LayerBsdf(mix(spec.response, tf.response, thin_film_weight), mix(spec.throughput, tf.throughput, thin_film_weight));
    }
    var out_diffuse = substrate * spec.throughput;
    var out_specular = spec.response;

    // Metal (F82-tint), mixed by metalness.
    if s.base.metalness > 0.0 {
        let c0 = s.base.color * s.base.weight;
        var metal = layered_schlick(n, x, l, v, s.base.specular_weight, c0, s.base.specular_color, vec3f(1.0), 5.0, main_alpha, 0.0, 1.0);
        if thin_film_weight > 0.0 {
            let tf = layered_schlick(n, x, l, v, s.base.specular_weight, c0, s.base.specular_color, vec3f(1.0), 5.0, main_alpha, tf_nm, s.thin_film.ior);
            metal = LayerBsdf(mix(metal.response, tf.response, thin_film_weight), mix(metal.throughput, tf.throughput, thin_film_weight));
        }
        out_diffuse *= 1.0 - s.base.metalness;
        out_specular = mix(out_specular, metal.response, s.base.metalness);
    }

    if has_coat {
        let base_tint = layered_coat_base_tint(s, coat_weight);
        let nc = layered_forward(s.geom.coat_normal, v);
        let coat = layered_dielectric(nc, x, l, v, coat_weight, vec3f(1.0), s.coat.ior, openpbr_alpha(s.coat.roughness, s.coat.anisotropy), 0.0, 1.0);
        out_diffuse = out_diffuse * base_tint * coat.throughput;
        out_specular = coat.response + out_specular * base_tint * coat.throughput;
    }

    if (s.profile & PROFILE_FUZZ) != 0u {
        let fuzz = layered_sheen(n, l, v, s.fuzz.weight, s.fuzz.color, s.fuzz.roughness);
        out_diffuse *= fuzz.throughput;
        out_specular = fuzz.response + out_specular * fuzz.throughput;
    }
    return LayeredResponse(out_diffuse, out_specular);
}

// ---- Indirect light from a distant environment (split sum) ---------------------------------
//
// `layered_indirect` is the layer stack of `layered_reflection` for light that arrives from a
// distant environment. Following MaterialX's indirect closures (`CLOSURE_TYPE_INDIRECT` branches
// of `libraries/pbrlib/genglsl/mx_dielectric_bsdf.glsl`, `mx_generalized_schlick_bsdf.glsl`,
// `mx_sheen_bsdf.glsl`, `mx_oren_nayar_diffuse_bsdf.glsl`, `mx_subsurface_bsdf.glsl`, and
// `lib/mx_environment_prefilter.glsl`, v1.39.6, Apache-2.0), each lobe's response is
// `Li * (tint * comp * directional albedo * weight)` and its throughput is the same as for direct
// light. Here the factor in brackets is returned as a WEIGHT, and the radiance `Li` is left to the
// lighting library, which fetches it from a prefiltered environment along `dir` at `roughness`.
// For a uniform environment of radiance L, the outgoing radiance is L × (sum of the four
// weights), and that sum approximates the hemispherical directional albedo of `layered_reflection`
// (the integral over l of diffuse + specular); tests/layered.rs measures the agreement.
//
// Layering is as in `layered_reflection`: a lobe's weight is multiplied by the throughputs of
// every layer above it, and layers add their own weight on top. The throughputs depend on the
// view direction only (the albedos are functions of n·v), so no light direction is needed; the
// coat's attenuation and darkening are likewise direction-free. (Evaluating the coat at the mirror
// direction of v about the coat normal, as a stand-in for l, would change nothing.)
//
// Choices and deviations:
// - Lookup directions follow Lagarde, "Moving Frostbite to PBR" (2014), `GetSpecularDominantDir`:
//   `normalize(mix(n, r, (1 - a) * (sqrt(1 - a) + a)))`, r the mirror direction of v about n, with
//   `a` the average GGX alpha (sqrt(ax * ay)) of the lobe. MaterialX looks up the plain mirror
//   direction `-reflect(V, N)` with its prefilter level chosen from the average alpha; the
//   dominant-direction bend is ours. Anisotropy is reduced to the average alpha for both the
//   direction and the albedo (MaterialX does the same for the albedo, `mx_average_alpha`), so
//   anisotropic stretching of the highlight is not represented in the lookup.
// - `roughness` of `specular` is OpenPBR's specular roughness after coat roughening, and that of
//   `coat` the coat roughness (both perceptual, not alpha); the diffuse and fuzz lobes report 1.
// - The weights use MaterialX's analytic GGX albedo fit for the Fresnel model (`mx_ggx_dir_albedo`
//   with F0 and F90; the F82 tint of the metal and the thin film's angular colour enter only
//   through F0, F90 and MaterialX's airy blend), so metals with a strong F82 tint, and thin
//   films, are approximations of the direct integral; this is MaterialX's behaviour.
// - Subsurface (not thin-walled) is the energy-compensated Oren-Nayar albedo with the subsurface
//   colour, as in `layered_reflection`; MaterialX's `mx_subsurface_bsdf` indirect branch is
//   `Li * color * weight`. Thin-walled subsurface is scaled by 1 - (0.5 + 0.5 anisotropy), as in
//   the direct path.
// - Transmission reflects nothing, as in the direct path: it scales the base by
//   `1 - transmission_weight` and contributes no weight of its own. The environment layers
//   (`env0`, `env1`) are not applied.
// - Profile bits gate the coat, fuzz and thin film exactly as in `layered_reflection`.
// - `layered_reflection` is non-zero for some light direction whatever the view direction (it
//   flips the normal to face the viewer), so there is no early-out for back-facing views here
//   either: the normal is flipped toward `v` and the weights are those of the back side, like the
//   direct path.
// - The lookup direction can point below the horizon of `dir`'s normal (the mirror direction of a
//   grazing view, for instance); clamping or smoothing it is the lighting library's choice.

// One lobe of the indirect query. `dir` is a unit vector, toward the environment.
struct IndirectLobe {
    weight: vec3f,
    roughness: f32,
    dir: vec3f,
    _pad: f32,
}

struct IndirectQuery {
    diffuse: IndirectLobe,   // base diffuse and subsurface; dir = the base shading normal, roughness 1; use the cosine-weighted average radiance (irradiance / pi) around dir
    fuzz: IndirectLobe,      // fuzz layer; dir = its normal, roughness 1; same irradiance / pi lookup
    specular: IndirectLobe,  // base dielectric specular and metal (one normal, one roughness); dir = dominant reflection direction, roughness = specular roughness after coat roughening
    coat: IndirectLobe,      // coat specular; dir = dominant reflection direction about the coat normal, roughness = coat roughness
}

// Lagarde's dominant direction of a GGX lobe of average alpha `alpha` about `n`, for view `v`
// (both unit, `n` facing `v`): the mirror direction bent toward the normal as the lobe widens.
fn layered_dominant_direction(n: vec3f, v: vec3f, alpha: f32) -> vec3f {
    let r = 2.0 * dot(n, v) * n - v;
    let a = clamp(alpha, 0.0, 1.0);
    let d = mix(n, r, (1.0 - a) * (sqrt(1.0 - a) + a));
    let len = length(d);
    return select(n, d / max(len, 1e-20), len > 1e-6);
}

// `mx_dielectric_bsdf`, indirect: `response` is the weight `tint * comp * weight * E(v)` of the
// environment radiance, E the directional albedo of the Fresnel model in `fd`.
fn layered_dielectric_indirect(n: vec3f, v: vec3f, weight: f32, tint: vec3f, ior: f32, roughness: vec2f, tf_thickness: f32, tf_ior: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, tf_thickness, tf_ior);
    let f0 = mx_ior_to_f0(ior);
    let avg_alpha = mx_average_alpha(clamp(roughness, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, vec3f(f0), vec3f(1.0)) * comp;
    let fg = mx_ggx_dir_albedo_fd(n_dot_v, avg_alpha, fd);
    return LayerBsdf(fg * comp * max(tint, vec3f(0.0)) * weight, 1.0 - dir_albedo * weight);
}

// `mx_generalized_schlick_bsdf`, indirect.
fn layered_schlick_indirect(n: vec3f, v: vec3f, weight: f32, color0: vec3f, color82: vec3f, color90: vec3f, exponent: f32, roughness: vec2f, tf_thickness: f32, tf_ior: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let c0 = max(color0, vec3f(0.0));
    let c82 = max(color82, vec3f(0.0));
    let c90 = max(color90, vec3f(0.0));
    let fd = mx_init_fresnel_schlick(c0, c82, c90, exponent, tf_thickness, tf_ior);
    let avg_alpha = mx_average_alpha(clamp(roughness, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, c0, c90) * comp;
    let avg_dir_albedo = dot(dir_albedo, vec3f(1.0 / 3.0));
    let fg = mx_ggx_dir_albedo_fd(n_dot_v, avg_alpha, fd);
    return LayerBsdf(fg * comp * weight, vec3f(1.0 - avg_dir_albedo * weight));
}

// `mx_oren_nayar_diffuse_bsdf` with energy compensation, indirect: the weight is the albedo
// `mx_oren_nayar_compensated_diffuse_dir_albedo(n·v, roughness, color) * weight`.
fn layered_oren_nayar_indirect(n: vec3f, v: vec3f, weight: f32, color: vec3f, roughness: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0 - weight)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    return LayerBsdf(mx_oren_nayar_compensated_diffuse_dir_albedo(n_dot_v, roughness, color) * weight, vec3f(1.0 - weight));
}

// `mx_sheen_bsdf` in Zeltner mode, indirect: `color * dirAlbedo * weight`.
fn layered_sheen_indirect(n: vec3f, v: vec3f, weight: f32, color: vec3f, roughness_in: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS { return LayerBsdf(vec3f(0.0), vec3f(1.0)); }
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let roughness = clamp(roughness_in, 0.01, 1.0);
    let dir_albedo = mx_zeltner_sheen_dir_albedo(n_dot_v, roughness);
    return LayerBsdf(color * dir_albedo * weight, vec3f(1.0 - dir_albedo * weight));
}

// The whole stack for light from a distant environment, seen from `v` (unit, toward the viewer).
// See the notes above. Every lobe is zero-weight when its layer is absent.
fn layered_indirect(s: SurfaceSample, v: vec3f) -> IndirectQuery {
    let n = layered_forward(s.geom.normal, v);
    let has_coat = (s.profile & PROFILE_COAT) != 0u;
    let coat_weight = select(0.0, s.coat.weight, has_coat);
    let thin_film_weight = select(0.0, s.thin_film.weight, (s.profile & PROFILE_THIN_FILM) != 0u);
    let tf_nm = s.thin_film.thickness * 1000.0;

    let effective_roughness = layered_effective_roughness(s, coat_weight);
    let main_alpha = openpbr_alpha(effective_roughness, s.base.specular_anisotropy);
    let eta = layered_modulated_eta(s, coat_weight);

    // Opaque dielectric base: diffuse, or subsurface.
    let diffuse = layered_oren_nayar_indirect(n, v, s.base.weight, max(s.base.color, vec3f(0.0)), s.base.diffuse_roughness);
    var subsurface = layered_oren_nayar_indirect(n, v, 1.0, max(s.base.subsurface_color, vec3f(0.0)), s.base.diffuse_roughness).response;
    if s.geom.thin_walled {
        subsurface *= 1.0 - (0.5 + 0.5 * s.base.subsurface_scatter_anisotropy);
    }
    let opaque = mix(diffuse.response, subsurface, s.base.subsurface_weight);
    let substrate = opaque * (1.0 - s.base.transmission_weight);

    // Dielectric specular over the substrate.
    var spec = layered_dielectric_indirect(n, v, 1.0, s.base.specular_color, eta, main_alpha, 0.0, 1.0);
    if thin_film_weight > 0.0 {
        let tf = layered_dielectric_indirect(n, v, 1.0, s.base.specular_color, eta, main_alpha, tf_nm, s.thin_film.ior);
        spec = LayerBsdf(mix(spec.response, tf.response, thin_film_weight), mix(spec.throughput, tf.throughput, thin_film_weight));
    }
    var w_diffuse = substrate * spec.throughput;
    var w_specular = spec.response;

    // Metal (F82-tint), mixed by metalness.
    if s.base.metalness > 0.0 {
        let c0 = s.base.color * s.base.weight;
        var metal = layered_schlick_indirect(n, v, s.base.specular_weight, c0, s.base.specular_color, vec3f(1.0), 5.0, main_alpha, 0.0, 1.0);
        if thin_film_weight > 0.0 {
            let tf = layered_schlick_indirect(n, v, s.base.specular_weight, c0, s.base.specular_color, vec3f(1.0), 5.0, main_alpha, tf_nm, s.thin_film.ior);
            metal = LayerBsdf(mix(metal.response, tf.response, thin_film_weight), mix(metal.throughput, tf.throughput, thin_film_weight));
        }
        w_diffuse *= 1.0 - s.base.metalness;
        w_specular = mix(w_specular, metal.response, s.base.metalness);
    }

    // Coat.
    var w_coat = vec3f(0.0);
    var coat_n = n;
    var coat_alpha = 0.0;
    if has_coat {
        let base_tint = layered_coat_base_tint(s, coat_weight);
        coat_n = layered_forward(s.geom.coat_normal, v);
        let coat_alpha2 = openpbr_alpha(s.coat.roughness, s.coat.anisotropy);
        coat_alpha = mx_average_alpha(clamp(coat_alpha2, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
        let coat = layered_dielectric_indirect(coat_n, v, coat_weight, vec3f(1.0), s.coat.ior, coat_alpha2, 0.0, 1.0);
        w_diffuse = w_diffuse * base_tint * coat.throughput;
        w_specular = w_specular * base_tint * coat.throughput;
        w_coat = coat.response;
    }

    // Fuzz over everything.
    var w_fuzz = vec3f(0.0);
    if (s.profile & PROFILE_FUZZ) != 0u {
        let fuzz = layered_sheen_indirect(n, v, s.fuzz.weight, s.fuzz.color, s.fuzz.roughness);
        w_diffuse *= fuzz.throughput;
        w_specular *= fuzz.throughput;
        w_coat *= fuzz.throughput;
        w_fuzz = fuzz.response;
    }

    let main_avg_alpha = mx_average_alpha(clamp(main_alpha, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
    var q: IndirectQuery;
    q.diffuse = IndirectLobe(w_diffuse, 1.0, n, 0.0);
    q.fuzz = IndirectLobe(w_fuzz, 1.0, n, 0.0);
    q.specular = IndirectLobe(w_specular, effective_roughness, layered_dominant_direction(n, v, main_avg_alpha), 0.0);
    q.coat = IndirectLobe(w_coat, s.coat.roughness, layered_dominant_direction(coat_n, v, coat_alpha), 0.0);
    return q;
}

// Emitted radiance toward `v`, nits: OpenPBR's emission under the coat.
fn layered_emission(s: SurfaceSample, v: vec3f) -> vec3f {
    if (s.profile & PROFILE_COAT) == 0u { return s.emission; }
    let nc = layered_forward(s.geom.coat_normal, v);
    let n_dot_v = clamp(dot(nc, v), MX_FLOAT_EPS, 1.0);
    let coat_f0 = mx_ior_to_f0(s.coat.ior);
    let coated = s.emission * s.coat.color * mx_fresnel_schlick_exp(n_dot_v, 1.0 - coat_f0, 0.0, 5.0);
    return mix(s.emission, coated, s.coat.weight);
}
