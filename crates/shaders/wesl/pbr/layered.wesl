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
// Environment layers are ours rather than OpenPBR's: snow is the finite scattering slab described
// below. It is not a white diffuse tint. Unsupported kinds are contract violations and are
// poisoned to black, never silently approximated as another kind.
// And two in closures: `mx_oren_nayar_diffuse_bsdf` clamps l·v to be positive, which breaks
// EON's energy conservation; the signed value is used (see layered_oren_nayar). And GGX's
// shadowing-masking uses the anisotropic Smith G2 instead of the average-alpha one (see
// layered_smith_g2). Energy compensation still uses the isotropic fit at the average alpha
// (a known gap at strong anisotropy, pinned in tests/layered.rs).
import shaders::surface::{SurfaceSample, EnvLayer, ENV_NONE, ENV_SNOW, PROFILE_COAT, PROFILE_ENV, PROFILE_FUZZ, PROFILE_THIN_FILM};
import shaders::pbr::microfacet::{
    MX_FLOAT_EPS, MX_PI, MX_PI_INV,
    mx_init_fresnel_dielectric, mx_init_fresnel_schlick, mx_compute_fresnel,
    mx_ggx_ndf, mx_ggx_smith_g2, mx_average_alpha, mx_ggx_dir_albedo, mx_ior_to_f0, mx_ggx_dir_albedo_dielectric,
    mx_ggx_energy_compensation, mx_oren_nayar_compensated_diffuse, mx_ggx_dir_albedo_fd, mx_orthonormal_basis,
    mx_ggx_vndf_sample, mx_ggx_reflection_pdf,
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

// ---- Snow, the first implemented environment layer -----------------------------------------
//
// Snow is a finite plane-parallel scattering volume under a rough dielectric air/ice interface.
// The volume part is Kubelka–Munk two-stream transport: `color` is the albedo of the optically
// deep volume, not a paint tint. The deep-layer albedo determines K/S exactly in that model, the
// layer's transport scattering coefficient sets how optical depth grows with physical thickness,
// and the finite slab has reflectance R and transmittance T with R + T = 1 − absorption. The
// directional shape of the volume return is Lambertian plus a bounded first-order forward
// redistribution whose cosine-weighted hemispherical mean is exactly zero. Lateral BSSRDF
// transport remains outside this compact contract. `interface_facets` carries up to four
// crystal faces (xyz = normal times footprint fraction, w = roughness). Those fractions are
// removed from the smooth lobe and sum to at most one. Filtered facet variance still belongs
// in the interface roughness rather than in `color`.
//
// The interface is a rough dielectric GGX lobe (`roughness`, `ior`), like OpenPBR's snow example
// (specular IOR 1.31 over a subsurface volume). Within the renderer's albedo-scaling layer model,
// the interface's directional throughput multiplies the volume response and the substrate
// coupling. This is the same level of approximation as the coat over the base, documented at the
// top of this file: it conserves energy to the accuracy of the GGX albedo fit, but it is not a
// stochastic random walk through the slab and interface.
//
// `coverage` is horizontal area coverage of the pixel footprint, never an opacity multiplier:
// the composed response is exactly `(1 − c) · R_under + c · (R_snow + T_snow · R_under)`.
// When both layers cover fractions of one footprint their masks are treated as statistically
// independent; the compact contract carries no spatial correlation between them.
// `env0` is the lower environment layer and `env1` the upper one. Both sit over the coated base
// and under fuzz (materials.md). Active unsupported kinds, and active snow with non-positive
// thickness, violate the contract. They are poisoned to black in WGSL and the mirror; CPU
// validation (`validate_environment_layers`) reports the precise field error before use.

struct SnowRadiativeTransfer {
    reflectance: vec3f,
    transmittance: vec3f,
}

// One Kubelka–Munk channel. Mirrors `snow_rt_channel`; branch structure and operation order are
// part of the conformance contract.
fn layered_snow_rt_channel(albedo_in: f32, thickness: f32, scattering: f32) -> vec2f {
    let rho = clamp(albedo_in, 0.0, 1.0);
    if rho == 0.0 || thickness <= 0.0 {
        return vec2f(0.0);
    }
    if rho >= 1.0 {
        // K/S = 0: R = Sd/(1 + Sd), T = 1/(1 + Sd).
        let x = scattering * thickness;
        return vec2f(x / (1.0 + x), 1.0 / (1.0 + x));
    }

    // rho = a − sqrt(a² − 1), so a = (rho + 1/rho) / 2, with a = 1 + K/S. The delta form is
    // algebraically identical but does not round a to 1 near unit albedo (which makes b, and the
    // thin-slab denominator, collapse to 0 in f32).
    let delta = 1.0 - rho;
    let a_minus_1 = delta * delta / (2.0 * rho);
    let a = 1.0 + a_minus_1;
    // Split the square root: the unsplit product overflows for extremely dark (but valid) snow.
    let b = sqrt(a_minus_1) * sqrt(2.0 + a_minus_1);
    let x = b * scattering * thickness;
    if x > 80.0 {
        // exp(-2x) is far below f32 resolution here: the slab is optically deep.
        return vec2f(rho, 0.0);
    }
    if x < 0.25 {
        // Series forms avoid subtracting nearly equal exponentials for millimetre-scale snow.
        let x2 = x * x;
        let sh = x * (1.0 + x2 * (1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (1.0 / 5040.0 + x2 / 362880.0))));
        let ch = 1.0 + x2 * (0.5 + x2 * (1.0 / 24.0 + x2 * (1.0 / 720.0 + x2 / 40320.0)));
        let den_series = a * sh + b * ch;
        return vec2f(sh / den_series, b / den_series);
    }
    // Stable form of R = sinh(x)/(a sinh(x) + b cosh(x)), T = b/(a sinh(x) + b cosh(x)).
    let em = exp(-x);
    let em2 = em * em;
    let den = (a + b) + (b - a) * em2;
    return vec2f((1.0 - em2) / den, 2.0 * b * em / den);
}

fn layered_snow_rt(color: vec3f, thickness: f32, scattering: f32) -> SnowRadiativeTransfer {
    let r = layered_snow_rt_channel(color.x, thickness, scattering);
    let g = layered_snow_rt_channel(color.y, thickness, scattering);
    let b = layered_snow_rt_channel(color.z, thickness, scattering);
    return SnowRadiativeTransfer(vec3f(r.x, g.x, b.x), vec3f(r.y, g.y, b.y));
}

// The snow surface normal, or the inherited geometry normal when the compact payload is too small to normalize reliably.
fn layered_snow_normal(n: vec3f, v: vec3f, e: EnvLayer) -> vec3f {
    if dot(e.normal, e.normal) > 1e-12 {
        return layered_forward(normalize(e.normal), v);
    }
    return n;
}

fn layered_snow_volume_normal(interface_normal: vec3f, v: vec3f, e: EnvLayer) -> vec3f {
    if dot(e.volume_normal, e.volume_normal) > 1e-12 {
        return layered_forward(normalize(e.volume_normal), v);
    }
    return interface_normal;
}

// The full-coverage snow layer for one light direction, before horizontal coverage mixing.
struct SnowDirect {
    diffuse: vec3f,
    specular: vec3f,
    throughput: vec3f,
}

// Direct crystal faces, already scaled by the footprint fraction removed from the smooth lobe.
struct FacetDirect {
    spec: vec3f,
    thr: vec3f,
    used: f32,
}

fn layered_facet_direct(e: EnvLayer, x: vec3f, l: vec3f, v: vec3f) -> FacetDirect {
    var spec = vec3f(0.0);
    var thr = vec3f(0.0);
    var used = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let slot = e.interface_facets[i];
        let area = length(slot.xyz);
        if !(area > 1e-4) || used >= 1.0 { continue; }
        let a = min(area, 1.0 - used);
        used += a;
        let face_n = layered_forward(slot.xyz / area, v);
        if dot(face_n, l) > 0.0 {
            let face = layered_dielectric(face_n, x, l, v, 1.0, vec3f(1.0), e.ior, openpbr_alpha(slot.w, 0.0), 0.0, 1.0);
            spec += face.response * a;
            thr += face.throughput * a;
        }
    }
    return FacetDirect(spec, thr, used);
}

// xyz is the area-weighted dominant direction, w the area-weighted roughness.
// Zero faces return the smooth lobe unchanged.
fn layered_facet_shape(e: EnvLayer, v: vec3f, roughness_in: f32, dir_in: vec3f) -> vec4f {
    var used = 0.0;
    var extra_dir = vec3f(0.0);
    var extra_rough = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let slot = e.interface_facets[i];
        let area = length(slot.xyz);
        if !(area > 1e-4) || used >= 1.0 { continue; }
        let a = min(area, 1.0 - used);
        used += a;
        let face_n = layered_forward(slot.xyz / area, v);
        let face_alpha2 = openpbr_alpha(slot.w, 0.0);
        let face_alpha = mx_average_alpha(clamp(face_alpha2, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
        extra_dir += layered_dominant_direction(face_n, v, face_alpha) * a;
        extra_rough += slot.w * a;
    }
    if used <= 0.0 {
        return vec4f(dir_in, roughness_in);
    }
    let keep = 1.0 - used;
    let mixed = dir_in * keep + extra_dir;
    let len = length(mixed);
    let dir = select(dir_in, mixed / max(len, 1e-20), len > 1e-6);
    return vec4f(dir, roughness_in * keep + extra_rough);
}

fn layered_snow_direct(n: vec3f, x: vec3f, l: vec3f, v: vec3f, e: EnvLayer) -> SnowDirect {
    let ns = layered_snow_normal(n, v, e);
    let facets = layered_facet_direct(e, x, l, v);
    let macro_lit = dot(ns, l) > 0.0;
    if !macro_lit {
        return SnowDirect(vec3f(0.0), facets.spec, vec3f(0.0));
    }
    let rt = layered_snow_rt(e.color, e.thickness, e.scattering);
    let boundary = layered_dielectric(ns, x, l, v, 1.0, vec3f(1.0), e.ior, openpbr_alpha(e.roughness, 0.0), 0.0, 1.0);
    let nv = layered_snow_volume_normal(ns, v, e);
    let body = layered_oren_nayar(nv, l, v, 1.0, rt.reflectance, 0.0);
    let diffuse = layered_grain_diffuse(e, l, v, body.response, rt.reflectance);
    // Energy-neutral first-order forward redistribution (see the Rust mirror).
    let tangent_dot = clamp(dot(l, v) - dot(nv, l) * dot(nv, v), -1.0, 1.0);
    let forward_shape = 1.0 - (e.forward + e.grain_forward) * tangent_dot;
    var spec = boundary.response;
    var thr = boundary.throughput;
    if facets.used > 0.0 {
        let keep = 1.0 - facets.used;
        spec = spec * keep + facets.spec;
        thr = thr * keep + facets.thr;
    }
    return SnowDirect(diffuse * thr * forward_shape, spec, rt.transmittance * thr);
}

// Footprint fraction of the aggregate diffuse response evaluated on each grain normal.
// Zero coverage returns `base` unchanged. A wide sky uses one aggregate direction; its
// weight is the horizon-clipped average of these lobes (`layered_snow_body_horizon`).
fn layered_grain_diffuse(e: EnvLayer, l: vec3f, v: vec3f, base: vec3f, reflectance: vec3f) -> vec3f {
    var used = 0.0;
    var extra = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let coverage = e.grain_coverage[i];
        let area = length(e.interface_facets[i].xyz);
        if !(coverage > 1e-4) || !(area > 1e-6) || used >= 1.0 { continue; }
        let c = min(coverage, 1.0 - used);
        used += c;
        let face_n = layered_forward(e.interface_facets[i].xyz / area, v);
        if dot(face_n, l) > 0.0 {
            let face = layered_oren_nayar(face_n, l, v, 1.0, reflectance, 0.0);
            extra += face.response * c;
        }
    }
    if used > 0.0 {
        return base * (1.0 - used) + extra;
    }
    return base;
}

fn layered_valid_unit(x: f32) -> bool {
    return x >= 0.0 && x <= 1.0;
}

// Exactly the supported snow payload contract, mirroring `validate_environment_layer` once
// positive coverage makes the layer active.
fn layered_valid_snow_contract(e: EnvLayer) -> bool {
    return e.kind == ENV_SNOW
        && layered_valid_unit(e.coverage)
        && layered_valid_unit(e.color.x)
        && layered_valid_unit(e.color.y)
        && layered_valid_unit(e.color.z)
        && layered_valid_unit(e.roughness)
        && e.ior >= 1.0
        && e.ior <= 2.0
        && e.thickness > 0.0
        && e.thickness <= 3.4028235e38
        && abs(e.normal.x) <= 3.4028235e38
        && abs(e.normal.y) <= 3.4028235e38
        && abs(e.normal.z) <= 3.4028235e38
        && all(abs(e.volume_normal) <= vec3f(3.4028235e38))
        && e.scattering > 0.0
        && e.scattering <= 3.4028235e38
        && layered_valid_unit(e.forward)
        && abs(e.forward + e.grain_forward) <= 1.0
        && layered_crystal_facets_valid(e)
        && layered_grain_coverage_valid(e);
}

fn layered_grain_coverage_valid(e: EnvLayer) -> bool {
    var sum = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let value = e.grain_coverage[i];
        if !layered_valid_unit(value) {
            return false;
        }
        sum += value;
    }
    return sum <= 1.0 + 1e-3;
}

fn layered_crystal_facets_valid(e: EnvLayer) -> bool {
    var sum = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let area = length(e.interface_facets[i].xyz);
        if area > 1.0 || !layered_valid_unit(e.interface_facets[i].w) {
            return false;
        }
        sum += area;
    }
    return sum <= 1.0 + 1e-3;
}

// Applies one environment layer over `under`, with exact horizontal coverage interpolation.
fn layered_env_apply_direct(under: LayeredResponse, n: vec3f, x: vec3f, l: vec3f, v: vec3f, e: EnvLayer) -> LayeredResponse {
    if e.kind == ENV_NONE || e.coverage == 0.0 {
        return under;
    }
    if !layered_valid_snow_contract(e) {
        return LayeredResponse(vec3f(0.0), vec3f(0.0));
    }
    let c = e.coverage;
    let snow = layered_snow_direct(n, x, l, v, e);
    let t = vec3f(1.0 - c) + snow.throughput * c;
    return LayeredResponse(under.diffuse * t + snow.diffuse * c, under.specular * t + snow.specular * c);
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
// Environment interface normals are independent of the substrate frame. Use a stable fallback
// tangent when the inherited tangent is parallel to such a normal.
fn layered_tangent_x(n: vec3f, x_in: vec3f) -> vec3f {
    let projected = x_in - dot(x_in, n) * n;
    if dot(projected, projected) > 1e-12 {
        return normalize(projected);
    }
    return mx_orthonormal_basis(n)[0];
}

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
    let x = layered_tangent_x(n, x_in);
    let y = cross(n, x);
    let h = normalize(l + v);
    let n_dot_l = clamp(dot(n, l), MX_FLOAT_EPS, 1.0);
    let v_dot_h = clamp(dot(v, h), MX_FLOAT_EPS, 1.0);
    let ht = vec3f(dot(h, x), dot(h, y), dot(h, n));
    let f = mx_compute_fresnel(v_dot_h, fd);
    let d = mx_ggx_ndf(ht, alpha);
    let g = layered_smith_g2(vec3f(dot(l, x), dot(l, y), 0.0), vec3f(dot(v, x), dot(v, y), 0.0), n_dot_l, n_dot_v, alpha);
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, fd);
    let dir_albedo = select(vec3f(mx_ggx_dir_albedo_dielectric(n_dot_v, avg_alpha, ior)), mx_ggx_dir_albedo(n_dot_v, avg_alpha, vec3f(f0), vec3f(1.0)), tf_thickness > 0.0) * comp;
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
    let x = layered_tangent_x(n, x_in);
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

fn layered_substrate_reflection(s: SurfaceSample, l: vec3f, v: vec3f) -> LayeredResponse {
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

    return LayeredResponse(out_diffuse, out_specular);
}

// A buried normal cannot veto direct light on a separate snow interface.
// Geometric visibility belongs to the caller, before any shading normals.
fn layered_reflection(s: SurfaceSample, l: vec3f, v: vec3f) -> LayeredResponse {
    let n = layered_forward(s.geom.normal, v);
    let x = s.geom.tangent;
    let base = layered_substrate_reflection(s, l, v);
    var out_diffuse = base.diffuse;
    var out_specular = base.specular;

    // Environment layers sit over the coated base and under fuzz; env0 is the lower layer.
    if (s.profile & PROFILE_ENV) != 0u {
        let after_env0 = layered_env_apply_direct(LayeredResponse(out_diffuse, out_specular), n, x, l, v, s.env0);
        let after_env1 = layered_env_apply_direct(after_env0, n, x, l, v, s.env1);
        out_diffuse = after_env1.diffuse;
        out_specular = after_env1.specular;
    }

    if (s.profile & PROFILE_FUZZ) != 0u && dot(n, l) > 0.0 {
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
//   `1 - transmission_weight` and contributes no weight of its own.
// - Snow uses the same Kubelka–Munk finite volume and rough interface as the direct path. The
//   volume folds into the diffuse irradiance lobe; each environment layer's interface is a
//   separate specular lobe because two layers may have different roughness. Horizontal coverage
//   interpolation is exact, as in the direct path.
// - Profile bits gate the coat, fuzz, thin film and environment layers exactly as in
//   `layered_reflection`.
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
    diffuse: IndirectLobe,   // base diffuse/subsurface plus snow-volume diffuse; dir = the base shading normal, roughness 1; use the cosine-weighted average radiance (irradiance / pi) around dir
    fuzz: IndirectLobe,      // fuzz layer; dir = its normal, roughness 1; same irradiance / pi lookup
    specular: IndirectLobe,  // base dielectric specular and metal (one normal, one roughness); dir = dominant reflection direction, roughness = specular roughness after coat roughening
    coat: IndirectLobe,      // coat specular; dir = dominant reflection direction about the coat normal, roughness = coat roughness
    env0: IndirectLobe,      // lower environment layer's interface specular; zero when absent or diffuse-only
    env1: IndirectLobe,      // upper environment layer's interface specular; zero when absent or diffuse-only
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
    let dir_albedo = select(vec3f(mx_ggx_dir_albedo_dielectric(n_dot_v, avg_alpha, ior)), mx_ggx_dir_albedo(n_dot_v, avg_alpha, vec3f(f0), vec3f(1.0)), tf_thickness > 0.0) * comp;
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

// The full-coverage snow layer's indirect weights, before horizontal coverage mixing.
struct SnowIndirect {
    diffuse: vec3f,
    specular: vec3f,
    throughput: vec3f,
}

// Cosine-weighted fraction of a Lambert lobe about `lobe_n` that sits in the interface
// hemisphere. Aligned normals return 1. A stronger tilt leaves more of the lobe under the
// interface, where `layered_snow_direct` contributes nothing.
fn layered_horizon_fraction(surface_n: vec3f, lobe_n: vec3f) -> f32 {
    return 0.5 * (1.0 + clamp(dot(surface_n, lobe_n), -1.0, 1.0));
}

// Wide-sky average of `layered_grain_diffuse`, as a fraction of the unclipped aggregate
// albedo. No grains and a volume normal aligned with the interface return 1, so the
// indirect weight is unchanged. The same coverage clamp as the direct grain loop.
fn layered_snow_body_horizon(e: EnvLayer, v: vec3f, ns: vec3f, nv: vec3f) -> f32 {
    var used = 0.0;
    var extra = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let coverage = e.grain_coverage[i];
        let area = length(e.interface_facets[i].xyz);
        if !(coverage > 1e-4) || !(area > 1e-6) || used >= 1.0 { continue; }
        let c = min(coverage, 1.0 - used);
        used += c;
        let face_n = layered_forward(e.interface_facets[i].xyz / area, v);
        extra += c * layered_horizon_fraction(ns, face_n);
    }
    let aggregate = layered_horizon_fraction(ns, nv);
    if used > 0.0 {
        return aggregate * (1.0 - used) + extra;
    }
    return aggregate;
}

fn layered_snow_indirect(n: vec3f, v: vec3f, e: EnvLayer) -> SnowIndirect {
    let ns = layered_snow_normal(n, v, e);
    let rt = layered_snow_rt(e.color, e.thickness, e.scattering);
    let alpha = openpbr_alpha(e.roughness, 0.0);
    let boundary = layered_dielectric_indirect(ns, v, 1.0, vec3f(1.0), e.ior, alpha, 0.0, 1.0);
    let nv = layered_snow_volume_normal(ns, v, e);
    let body = layered_oren_nayar_indirect(nv, v, 1.0, rt.reflectance, 0.0);
    let horizon = layered_snow_body_horizon(e, v, ns, nv);
    var spec = boundary.response;
    var thr = boundary.throughput;
    var used = 0.0;
    var face_spec = vec3f(0.0);
    var face_thr = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let slot = e.interface_facets[i];
        let area = length(slot.xyz);
        if !(area > 1e-4) || used >= 1.0 { continue; }
        let a = min(area, 1.0 - used);
        used += a;
        let face = layered_dielectric_indirect(layered_forward(slot.xyz / area, v), v, 1.0, vec3f(1.0), e.ior, openpbr_alpha(slot.w, 0.0), 0.0, 1.0);
        face_spec += face.response * a;
        face_thr += face.throughput * a;
    }
    if used > 0.0 {
        let keep = 1.0 - used;
        spec = spec * keep + face_spec;
        thr = thr * keep + face_thr;
    }
    return SnowIndirect(body.response * horizon * thr, spec, rt.transmittance * thr);
}

// The directional-albedo throughput of a rough dielectric interface at weight one.
fn layered_dielectric_interface_throughput(n: vec3f, v: vec3f, ior: f32, roughness: vec2f) -> vec3f {
    let n_dot_v = clamp(dot(n, v), MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, 0.0, 1.0);
    let alpha = clamp(roughness, vec2f(MX_FLOAT_EPS), vec2f(1.0));
    let avg_alpha = mx_average_alpha(alpha);
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, fd);
    let dir_albedo = vec3f(mx_ggx_dir_albedo_dielectric(n_dot_v, avg_alpha, ior)) * comp;
    return vec3f(1.0) - dir_albedo;
}

fn layered_snow_throughput(n: vec3f, v: vec3f, e: EnvLayer) -> vec3f {
    let ns = layered_snow_normal(n, v, e);
    let rt = layered_snow_rt(e.color, e.thickness, e.scattering);
    let smooth_thr = layered_dielectric_interface_throughput(ns, v, e.ior, openpbr_alpha(e.roughness, 0.0));
    var iface = smooth_thr;
    var used = 0.0;
    var face_thr = vec3f(0.0);
    for (var i = 0u; i < 4u; i++) {
        let slot = e.interface_facets[i];
        let area = length(slot.xyz);
        if !(area > 1e-4) || used >= 1.0 { continue; }
        let a = min(area, 1.0 - used);
        used += a;
        face_thr += layered_dielectric_interface_throughput(layered_forward(slot.xyz / area, v), v, e.ior, openpbr_alpha(slot.w, 0.0)) * a;
    }
    if used > 0.0 {
        iface = smooth_thr * (1.0 - used) + face_thr;
    }
    return rt.transmittance * iface;
}

// The factor by which emission under the environment layers escapes toward `v`. This uses the
// same view-side albedo-scaling throughput as the layer stack, not a reverse-path random walk.
fn layered_environment_transmission(s: SurfaceSample, v: vec3f) -> vec3f {
    var t = vec3f(1.0);
    if (s.profile & PROFILE_ENV) == 0u { return t; }
    let n = layered_forward(s.geom.normal, v);

    if s.env0.kind != ENV_NONE && s.env0.coverage != 0.0 {
        if !layered_valid_snow_contract(s.env0) { return vec3f(0.0); }
        let c0 = s.env0.coverage;
        let full0 = layered_snow_throughput(n, v, s.env0);
        t *= vec3f(1.0 - c0) + full0 * c0;
    }
    if s.env1.kind != ENV_NONE && s.env1.coverage != 0.0 {
        if !layered_valid_snow_contract(s.env1) { return vec3f(0.0); }
        let c1 = s.env1.coverage;
        let full1 = layered_snow_throughput(n, v, s.env1);
        t *= vec3f(1.0 - c1) + full1 * c1;
    }
    return t;
}

struct IndirectWeights {
    diffuse: vec3f,
    specular: vec3f,
    coat: vec3f,
    env0: vec3f,
    env1: vec3f,
}

fn layered_env_apply_indirect(w_in: IndirectWeights, n: vec3f, v: vec3f, e: EnvLayer, slot: u32) -> IndirectWeights {
    if e.kind == ENV_NONE || e.coverage == 0.0 {
        return w_in;
    }
    if !layered_valid_snow_contract(e) {
        return IndirectWeights(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
    }
    var w = w_in;
    let c = e.coverage;
    let snow = layered_snow_indirect(n, v, e);
    let t = vec3f(1.0 - c) + snow.throughput * c;
    w.diffuse = w.diffuse * t + snow.diffuse * c;
    w.specular *= t;
    w.coat *= t;
    w.env0 *= t;
    w.env1 *= t;
    if slot == 0u {
        w.env0 = snow.specular * c;
    } else {
        w.env1 = snow.specular * c;
    }
    return w;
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

    // Environment layers over the coated base, under fuzz. Snow's volume folds into diffuse;
    // each interface gets its own specular lobe.
    var w_env0 = vec3f(0.0);
    var w_env1 = vec3f(0.0);
    if (s.profile & PROFILE_ENV) != 0u {
        var w = IndirectWeights(w_diffuse, w_specular, w_coat, vec3f(0.0), vec3f(0.0));
        w = layered_env_apply_indirect(w, n, v, s.env0, 0u);
        w = layered_env_apply_indirect(w, n, v, s.env1, 1u);
        w_diffuse = w.diffuse;
        w_specular = w.specular;
        w_coat = w.coat;
        w_env0 = w.env0;
        w_env1 = w.env1;
    }

    // Fuzz over everything.
    var w_fuzz = vec3f(0.0);
    if (s.profile & PROFILE_FUZZ) != 0u {
        let fuzz = layered_sheen_indirect(n, v, s.fuzz.weight, s.fuzz.color, s.fuzz.roughness);
        w_diffuse *= fuzz.throughput;
        w_specular *= fuzz.throughput;
        w_coat *= fuzz.throughput;
        w_env0 *= fuzz.throughput;
        w_env1 *= fuzz.throughput;
        w_fuzz = fuzz.response;
    }

    var env0_roughness = 0.0;
    var env0_dir = n;
    if layered_valid_snow_contract(s.env0) {
        let ns = layered_snow_normal(n, v, s.env0);
        let alpha2 = openpbr_alpha(s.env0.roughness, 0.0);
        let alpha = mx_average_alpha(clamp(alpha2, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
        env0_roughness = s.env0.roughness;
        env0_dir = layered_dominant_direction(ns, v, alpha);
        let shaped0 = layered_facet_shape(s.env0, v, env0_roughness, env0_dir);
        env0_roughness = shaped0.w;
        env0_dir = shaped0.xyz;
    }
    var env1_roughness = 0.0;
    var env1_dir = n;
    if layered_valid_snow_contract(s.env1) {
        let ns = layered_snow_normal(n, v, s.env1);
        let alpha2 = openpbr_alpha(s.env1.roughness, 0.0);
        let alpha = mx_average_alpha(clamp(alpha2, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
        env1_roughness = s.env1.roughness;
        env1_dir = layered_dominant_direction(ns, v, alpha);
        let shaped1 = layered_facet_shape(s.env1, v, env1_roughness, env1_dir);
        env1_roughness = shaped1.w;
        env1_dir = shaped1.xyz;
    }

    let main_avg_alpha = mx_average_alpha(clamp(main_alpha, vec2f(MX_FLOAT_EPS), vec2f(1.0)));
    var q: IndirectQuery;
    q.diffuse = IndirectLobe(w_diffuse, 1.0, n, 0.0);
    q.fuzz = IndirectLobe(w_fuzz, 1.0, n, 0.0);
    q.specular = IndirectLobe(w_specular, effective_roughness, layered_dominant_direction(n, v, main_avg_alpha), 0.0);
    q.coat = IndirectLobe(w_coat, s.coat.roughness, layered_dominant_direction(coat_n, v, coat_alpha), 0.0);
    q.env0 = IndirectLobe(w_env0, env0_roughness, env0_dir, 0.0);
    q.env1 = IndirectLobe(w_env1, env1_roughness, env1_dir, 0.0);
    return q;
}

// Emitted radiance toward `v`, nits: OpenPBR's emission under the coat, then attenuated by any
// environment layers above it.
fn layered_emission(s: SurfaceSample, v: vec3f) -> vec3f {
    var emitted = s.emission;
    if (s.profile & PROFILE_COAT) != 0u {
        let nc = layered_forward(s.geom.coat_normal, v);
        let n_dot_v = clamp(dot(nc, v), MX_FLOAT_EPS, 1.0);
        let coat_f0 = mx_ior_to_f0(s.coat.ior);
        let coated = s.emission * s.coat.color * mx_fresnel_schlick_exp(n_dot_v, 1.0 - coat_f0, 0.0, 5.0);
        emitted = mix(s.emission, coated, s.coat.weight);
    }
    return emitted * layered_environment_transmission(s, v);
}

// ---- Mixture sampling -----------------------------------------------------------------------
//
// One bounce, one lobe, mixture pdf. The weight is the full layered response over that pdf.

struct LayeredScatter {
    dir: vec3f,
    weight: vec3f,
    pdf: f32,
    specular: f32,
    transmitted: f32,
}

// kind: 0 absent, 1 cosine hemisphere, 2 visible GGX.
struct LayeredFrame {
    normal: vec3f,
    alpha: vec2f,
    kind: u32,
}

// NaN and inf carry an all-ones exponent. `x != x` is not a safe test under fast-math.
fn layered_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn layered_finite3(c: vec3f) -> bool {
    return layered_finite(c.x) && layered_finite(c.y) && layered_finite(c.z);
}

fn layered_luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Positive luminances of diffuse, fuzz, specular, coat, env0, env1. Non-positive lobes are 0
// and are left out of the mixture.
fn layered_lobe_luminances(q: IndirectQuery) -> array<f32, 6> {
    let weights = array<vec3f, 6>(
        q.diffuse.weight, q.fuzz.weight, q.specular.weight, q.coat.weight, q.env0.weight, q.env1.weight,
    );
    var lums: array<f32, 6>;
    for (var i = 0u; i < 6u; i++) {
        let y = layered_luminance(weights[i]);
        lums[i] = select(0.0, y, y > 0.0);
    }
    return lums;
}

fn layered_luminance_sum(lums: array<f32, 6>) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < 6u; i++) {
        sum += lums[i];
    }
    return sum;
}

// The NDF in this stack clamps GGX alphas to [1e-8, 1]. Sampling uses that same alpha.
fn layered_ggx_alpha(roughness: f32, anisotropy: f32) -> vec2f {
    return clamp(openpbr_alpha(roughness, anisotropy), vec2f(MX_FLOAT_EPS), vec2f(1.0));
}

fn layered_env_frame(n: vec3f, v: vec3f, e: EnvLayer, roughness: f32) -> LayeredFrame {
    if !layered_valid_snow_contract(e) {
        return LayeredFrame(n, vec2f(1.0), 0u);
    }
    return LayeredFrame(layered_snow_normal(n, v, e), layered_ggx_alpha(roughness, 0.0), 2u);
}

fn layered_frame(s: SurfaceSample, v: vec3f, q: IndirectQuery, lobe: u32) -> LayeredFrame {
    if lobe == 0u {
        return LayeredFrame(q.diffuse.dir, vec2f(1.0), 1u);
    }
    if lobe == 1u {
        return LayeredFrame(q.fuzz.dir, vec2f(1.0), 1u);
    }
    let n = layered_forward(s.geom.normal, v);
    if lobe == 2u {
        return LayeredFrame(n, layered_ggx_alpha(q.specular.roughness, s.base.specular_anisotropy), 2u);
    }
    if lobe == 3u {
        if (s.profile & PROFILE_COAT) == 0u {
            return LayeredFrame(n, vec2f(1.0), 0u);
        }
        return LayeredFrame(layered_forward(s.geom.coat_normal, v), layered_ggx_alpha(q.coat.roughness, s.coat.anisotropy), 2u);
    }
    // The snow interface. Crystal faces are a separate mixture inside the lobe sample.
    if lobe == 4u {
        return layered_env_frame(n, v, s.env0, s.env0.roughness);
    }
    if lobe == 5u {
        return layered_env_frame(n, v, s.env1, s.env1.roughness);
    }
    return LayeredFrame(n, vec2f(1.0), 0u);
}

fn layered_cosine_direction(n: vec3f, u: vec2f) -> vec3f {
    let basis = mx_orthonormal_basis(n);
    let phi = 2.0 * MX_PI * u.y;
    let r = sqrt(max(u.x, 0.0));
    let z = sqrt(max(1.0 - u.x, 0.0));
    let dir = basis * vec3f(r * cos(phi), r * sin(phi), z);
    return dir * inverseSqrt(max(dot(dir, dir), MX_FLOAT_EPS));
}

// xyz is the world direction. w is 1 when it lies above the lobe normal.
fn layered_ggx_direction(v: vec3f, n: vec3f, tangent: vec3f, alpha: vec2f, u: vec2f) -> vec4f {
    let x = layered_tangent_x(n, tangent);
    let y = cross(n, x);
    let vt = vec3f(dot(v, x), dot(v, y), dot(v, n));
    let ht = mx_ggx_vndf_sample(vt, alpha, u);
    let lt = 2.0 * dot(vt, ht) * ht - vt;
    let world = lt.x * x + lt.y * y + lt.z * n;
    let len2 = dot(world, world);
    if !(len2 > MX_FLOAT_EPS) {
        return vec4f(n, 0.0);
    }
    let dir = world * inverseSqrt(len2);
    if lt.z <= 0.0 || dot(n, dir) <= 0.0 {
        return vec4f(dir, 0.0);
    }
    return vec4f(dir, 1.0);
}

fn layered_ggx_pdf(v: vec3f, l: vec3f, n: vec3f, tangent: vec3f, alpha: vec2f) -> f32 {
    if dot(n, l) <= 0.0 {
        return 0.0;
    }
    let x = layered_tangent_x(n, tangent);
    let y = cross(n, x);
    let vt = vec3f(dot(v, x), dot(v, y), dot(v, n));
    let lt = vec3f(dot(l, x), dot(l, y), dot(l, n));
    return mx_ggx_reflection_pdf(vt, lt, alpha);
}

fn layered_env_of(s: SurfaceSample, lobe: u32) -> EnvLayer {
    if lobe == 5u {
        return s.env1;
    }
    return s.env0;
}

fn layered_cosine_pdf(n: vec3f, l: vec3f) -> f32 {
    return max(dot(n, l), 0.0) * MX_PI_INV;
}

// xyz is the direction. w is 1 when it lies above the normal it was drawn from.
fn layered_cosine_draw(n: vec3f, u: vec2f) -> vec4f {
    let dir = layered_cosine_direction(n, u);
    return vec4f(dir, select(0.0, 1.0, dot(n, dir) > 0.0));
}

// One diffuse-mixture term. xyz is the normal the cosine is about, w its weight.
// Slot 0 is the shading normal. Slots 1.. are grains from env0 then env1, then each
// layer's volume normal when that normal is not the shading normal.
//
// A grain's pixel weight is horizontal coverage times its footprint fraction, with the same
// per-layer clamp `layered_grain_diffuse` uses. The uncovered fraction of that layer is a
// cosine about the volume normal the aggregate body uses. An aligned volume stays in slot 0,
// so a surface without grains or a tilted volume keeps the single shading-normal cosine.
// Both snow slots contribute. Weights sum to 1.
// Directions below the shading normal stay in the mixture: a tilted cosine hemisphere
// reaches there, and the caller (the path tracer) rejects against the geometric normal.
fn layered_diffuse_slots(s: SurfaceSample, v: vec3f, base_n: vec3f) -> array<vec4f, 11> {
    var raw: array<f32, 10>;
    var normals: array<vec3f, 10>;
    var count = 0u;
    var raw_sum = 0.0;
    layered_push_layer_grains(s.env0, v, base_n, &raw, &normals, &count, &raw_sum);
    layered_push_layer_grains(s.env1, v, base_n, &raw, &normals, &count, &raw_sum);
    var slots: array<vec4f, 11>;
    let overflow = raw_sum > 1.0;
    let scale = select(1.0, 1.0 / raw_sum, overflow);
    slots[0] = vec4f(base_n, select(1.0 - raw_sum, 0.0, overflow));
    for (var i = 0u; i < 10u; i++) {
        if i < count {
            slots[i + 1u] = vec4f(normals[i], raw[i] * scale);
        }
    }
    return slots;
}

fn layered_push_layer_grains(
    e: EnvLayer,
    v: vec3f,
    base_n: vec3f,
    raw: ptr<function, array<f32, 10>>,
    normals: ptr<function, array<vec3f, 10>>,
    count: ptr<function, u32>,
    raw_sum: ptr<function, f32>,
) {
    // An inactive or invalid layer does not shade, so it must not take mixture weight.
    if e.kind != ENV_SNOW || !(e.coverage > 0.0) || !layered_valid_snow_contract(e) {
        return;
    }
    var used = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let area = length(e.interface_facets[i].xyz);
        let coverage = e.grain_coverage[i];
        if !(coverage > 1e-4) || !(area > 1e-6) || used >= 1.0 {
            continue;
        }
        let c = min(coverage, 1.0 - used);
        used += c;
        let w = e.coverage * c;
        if !(w > 0.0) || *count >= 10u {
            continue;
        }
        (*normals)[*count] = layered_forward(e.interface_facets[i].xyz / area, v);
        (*raw)[*count] = w;
        *raw_sum += w;
        *count += 1u;
    }
    // The aggregate body is the volume normal, not the shading normal. Leaving it in
    // slot 0 would give that lobe probability zero below the shading normal while
    // `layered_snow_direct` still reflects it. An aligned volume is already slot 0.
    let rest = e.coverage * (1.0 - used);
    if !(rest > 1e-4) || *count >= 10u {
        return;
    }
    let nv = layered_snow_volume_normal(layered_snow_normal(base_n, v, e), v, e);
    if dot(nv, base_n) >= 1.0 - 1e-5 {
        return;
    }
    (*normals)[*count] = nv;
    (*raw)[*count] = rest;
    *raw_sum += rest;
    *count += 1u;
}

// Direct diffuse is the shading-normal cosine, each active grain, and a tilted volume
// lobe. Zero grain weight and an aligned volume are the shading-normal cosine alone.
fn layered_snow_diffuse_pdf(s: SurfaceSample, v: vec3f, l: vec3f, base_n: vec3f) -> f32 {
    let slots = layered_diffuse_slots(s, v, base_n);
    var pdf = 0.0;
    for (var i = 0u; i < 11u; i++) {
        let w = slots[i].w;
        if w > 0.0 {
            pdf += w * layered_cosine_pdf(slots[i].xyz, l);
        }
    }
    return pdf;
}

fn layered_snow_diffuse_direction(s: SurfaceSample, v: vec3f, base_n: vec3f, u: vec2f) -> vec4f {
    let slots = layered_diffuse_slots(s, v, base_n);
    var cursor = u.x;
    for (var i = 0u; i < 11u; i++) {
        let w = slots[i].w;
        if !(w > 0.0) {
            continue;
        }
        if cursor < w {
            return layered_cosine_draw(slots[i].xyz, vec2f(cursor / max(w, 1e-6), u.y));
        }
        cursor -= w;
    }
    return layered_cosine_draw(base_n, u);
}

fn layered_facet_weight(e: EnvLayer) -> f32 {
    var used = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let area = length(e.interface_facets[i].xyz);
        if area > 1e-4 && used < 1.0 {
            used += min(area, 1.0 - used);
        }
    }
    return used;
}

// The ice reflection is the smooth lobe plus each stored face, weighted by area. The pdf is
// that mixture, which is what `layered_reflection` evaluates. No faces leaves the one lobe.
fn layered_snow_specular_pdf(s: SurfaceSample, v: vec3f, l: vec3f, e: EnvLayer, smooth_n: vec3f, smooth_alpha: vec2f) -> f32 {
    let used = layered_facet_weight(e);
    if !(used > 0.0) {
        return layered_ggx_pdf(v, l, smooth_n, s.geom.tangent, smooth_alpha);
    }
    var pdf = (1.0 - used) * layered_ggx_pdf(v, l, smooth_n, s.geom.tangent, smooth_alpha);
    var acc = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let area = length(e.interface_facets[i].xyz);
        if !(area > 1e-4) || acc >= 1.0 {
            continue;
        }
        let a = min(area, 1.0 - acc);
        acc += a;
        let face_n = layered_forward(e.interface_facets[i].xyz / area, v);
        let alpha = layered_ggx_alpha(e.interface_facets[i].w, 0.0);
        pdf += a * layered_ggx_pdf(v, l, face_n, s.geom.tangent, alpha);
    }
    return pdf;
}

fn layered_snow_specular_direction(s: SurfaceSample, v: vec3f, e: EnvLayer, smooth_n: vec3f, smooth_alpha: vec2f, u: vec2f) -> vec4f {
    let used = layered_facet_weight(e);
    if !(used > 0.0) {
        return layered_ggx_direction(v, smooth_n, s.geom.tangent, smooth_alpha, u);
    }
    var cursor = u.x;
    let keep = 1.0 - used;
    if cursor < keep {
        return layered_ggx_direction(v, smooth_n, s.geom.tangent, smooth_alpha, vec2f(cursor / max(keep, 1e-6), u.y));
    }
    cursor -= keep;
    var acc = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let area = length(e.interface_facets[i].xyz);
        if !(area > 1e-4) || acc >= 1.0 {
            continue;
        }
        let a = min(area, 1.0 - acc);
        acc += a;
        if cursor < a {
            let face_n = layered_forward(e.interface_facets[i].xyz / area, v);
            let alpha = layered_ggx_alpha(e.interface_facets[i].w, 0.0);
            return layered_ggx_direction(v, face_n, s.geom.tangent, alpha, vec2f(cursor / max(a, 1e-6), u.y));
        }
        cursor -= a;
    }
    return layered_ggx_direction(v, smooth_n, s.geom.tangent, smooth_alpha, u);
}

fn layered_lobe_pdf(s: SurfaceSample, v: vec3f, l: vec3f, q: IndirectQuery, lobe: u32) -> f32 {
    let frame = layered_frame(s, v, q, lobe);
    if frame.kind == 1u {
        if lobe == 0u {
            return layered_snow_diffuse_pdf(s, v, l, frame.normal);
        }
        return layered_cosine_pdf(frame.normal, l);
    }
    if frame.kind == 2u {
        if lobe == 4u || lobe == 5u {
            let e = layered_env_of(s, lobe);
            if e.kind == ENV_SNOW {
                return layered_snow_specular_pdf(s, v, l, e, frame.normal, frame.alpha);
            }
        }
        return layered_ggx_pdf(v, l, frame.normal, s.geom.tangent, frame.alpha);
    }
    return 0.0;
}

fn layered_mixture_pdf(s: SurfaceSample, q: IndirectQuery, v: vec3f, l: vec3f) -> f32 {
    let lums = layered_lobe_luminances(q);
    let sum = layered_luminance_sum(lums);
    if !(sum > 0.0) {
        return 0.0;
    }
    var pdf = 0.0;
    for (var i = 0u; i < 6u; i++) {
        if lums[i] <= 0.0 {
            continue;
        }
        pdf += lums[i] / sum * layered_lobe_pdf(s, v, l, q, i);
    }
    return pdf;
}

fn layered_scatter_zero(dir: vec3f, specular: f32) -> LayeredScatter {
    // Bug caught: rejection used to forward a non-finite direction (a NaN normal
    // already fails `layered_finite3`). The returned sample has to stay finite so
    // a caller that only checks the pdf still cannot launch a NaN ray.
    let safe = select(vec3f(0.0, 0.0, 1.0), dir, layered_finite3(dir));
    let spec = select(0.0, specular, layered_finite(specular));
    return LayeredScatter(safe, vec3f(0.0), 0.0, spec, 0.0);
}

fn layered_sample(s: SurfaceSample, v: vec3f, u: vec3f) -> LayeredScatter {
    let q = layered_indirect(s, v);
    let lums = layered_lobe_luminances(q);
    let sum = layered_luminance_sum(lums);
    let n = layered_forward(s.geom.normal, v);
    if !(sum > 0.0) {
        return layered_scatter_zero(n, 0.0);
    }
    // Diffuse, fuzz, specular, coat, env0, env1. u.z walks that cdf.
    let cursor = u.z * sum;
    var acc = 0.0;
    var chosen = 0u;
    for (var i = 0u; i < 6u; i++) {
        if lums[i] <= 0.0 {
            continue;
        }
        chosen = i;
        acc += lums[i];
        if cursor < acc {
            break;
        }
    }
    let specular = select(0.0, 1.0, chosen >= 2u);
    let frame = layered_frame(s, v, q, chosen);
    if frame.kind == 0u {
        return layered_scatter_zero(n, specular);
    }
    var dir = n;
    var above = false;
    if frame.kind == 1u {
        // `hit.w` is the hemisphere of the normal that was sampled. A grain cosine stays
        // valid below the base shading normal; the mixture pdf includes that support.
        // The path tracer rejects separately, against the geometric normal.
        var hit: vec4f;
        if chosen == 0u {
            hit = layered_snow_diffuse_direction(s, v, frame.normal, u.xy);
        } else {
            hit = layered_cosine_draw(frame.normal, u.xy);
        }
        dir = hit.xyz;
        above = hit.w > 0.0;
    } else if chosen == 4u || chosen == 5u {
        let e = layered_env_of(s, chosen);
        var hit: vec4f;
        if e.kind == ENV_SNOW {
            hit = layered_snow_specular_direction(s, v, e, frame.normal, frame.alpha, u.xy);
        } else {
            hit = layered_ggx_direction(v, frame.normal, s.geom.tangent, frame.alpha, u.xy);
        }
        dir = hit.xyz;
        above = hit.w > 0.0;
    } else {
        let hit = layered_ggx_direction(v, frame.normal, s.geom.tangent, frame.alpha, u.xy);
        dir = hit.xyz;
        above = hit.w > 0.0;
    }
    if !layered_finite3(dir) {
        return layered_scatter_zero(frame.normal, specular);
    }
    if !above {
        return layered_scatter_zero(dir, specular);
    }
    let pdf = layered_mixture_pdf(s, q, v, dir);
    var weight = vec3f(0.0);
    if pdf > 1e-8 && layered_finite(pdf) {
        let response = layered_reflection(s, dir, v);
        weight = (response.diffuse + response.specular) / pdf;
    }
    if !(pdf > 1e-8) || !layered_finite(pdf) || !layered_finite3(weight) {
        return layered_scatter_zero(dir, specular);
    }
    return LayeredScatter(dir, weight, pdf, specular, 0.0);
}

fn layered_pdf(s: SurfaceSample, v: vec3f, l: vec3f) -> f32 {
    return layered_mixture_pdf(s, layered_indirect(s, v), v, l);
}
