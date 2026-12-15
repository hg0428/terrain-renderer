//! Rust mirror of `wesl/pbr/layered.wesl` ([`super::LAYERED`]): the OpenPBR layer stack for one
//! light direction, after MaterialX's `open_pbr_surface.mtlx`. The shader header states the
//! conventions and the deviations from the reference graph; they hold here too.

use glam::{Vec2, Vec3};

use super::microfacet::*;
use crate::surface::{EnvLayer, SurfaceSample, env, profile};

/// `LayerBsdf`: MaterialX's BSDF closure value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerBsdf {
    /// Reflected radiance per lux, cosine included.
    pub response: Vec3,
    /// What passes to the layer beneath.
    pub throughput: Vec3,
}

/// `LayeredResponse`: radiance per lux of a directional light, cosine included.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayeredResponse {
    /// Light that entered the base (diffuse, subsurface).
    pub diffuse: Vec3,
    /// Light reflected at an interface (specular, metal, coat, fuzz).
    pub specular: Vec3,
}

impl LayeredResponse {
    /// `diffuse + specular`.
    pub fn total(&self) -> Vec3 {
        self.diffuse + self.specular
    }
}

/// The reference snow volume's Kubelka–Munk transport scattering coefficient, m⁻¹. At 300 m⁻¹
/// the non-absorbing two-stream scattering length is about 3.3 mm, so a few centimetres of snow
/// are optically deep in the visible. Measured snow transport varies widely with grain size,
/// density, impurities, wavelength and measurement geometry. Explicit snow material evaluation
/// supplies its own `EnvLayer::scattering`; this constant is the compatibility/reference value
/// used by `EnvLayer::snow`, not a scene- or photograph-specific tune.
pub const SNOW_SCATTERING_COEFFICIENT: f32 = 300.0;

/// The two-stream reflectance and transmittance of a snow volume before its rough air/ice
/// interface is applied. `reflectance` is the finite-depth analogue of `EnvLayer::color` (which
/// is the optically deep albedo); `transmittance` is the layer contract's energy-coupling factor
/// to the substrate. Their sum is one minus absorption.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SnowRadiativeTransfer {
    /// Hemispherical reflectance of the finite scattering slab over a black backing.
    pub reflectance: Vec3,
    /// Diffuse transmittance through the finite slab, used once as the albedo-scaling layer
    /// throughput (the layered model's round-trip coupling approximation, not a one-way BRT).
    pub transmittance: Vec3,
}

/// `layered_snow_rt_channel`: one Kubelka–Munk channel. The albedo inversion is exact for the
/// two-stream model: for an optically deep layer the reflectance is the input albedo.
fn snow_rt_channel(albedo_in: f32, thickness: f32, scattering: f32) -> Vec2 {
    let rho = albedo_in.clamp(0.0, 1.0);
    if rho == 0.0 || thickness <= 0.0 {
        return Vec2::ZERO;
    }
    if rho >= 1.0 {
        // K/S = 0: R = Sd/(1 + Sd), T = 1/(1 + Sd).
        let x = scattering * thickness;
        return Vec2::new(x / (1.0 + x), 1.0 / (1.0 + x));
    }

    // Kubelka and Munk's a = 1 + K/S is determined by the deep-layer reflectance rho:
    // rho = a - sqrt(a² - 1), hence a = (rho + 1/rho) / 2. Evaluate the inversion in the
    // algebraically equivalent delta form; the direct form rounds a to exactly 1 within roughly
    // 1e-4 of unit albedo in f32, which makes b and then the thin-slab denominator collapse to 0.
    let delta = 1.0 - rho;
    let a_minus_1 = delta * delta / (2.0 * rho);
    let a = 1.0 + a_minus_1;
    // Split the square root: the unsplit product overflows for extremely dark (but valid) snow.
    let b = a_minus_1.sqrt() * (2.0 + a_minus_1).sqrt();
    let x = b * scattering * thickness;
    if x > 80.0 {
        // exp(-2x) is far below f32 resolution here: the slab is optically deep.
        return Vec2::new(rho, 0.0);
    }
    let (sh, ch) = if x < 0.25 {
        // Series forms avoid subtracting nearly equal exponentials for millimetre-scale snow.
        let x2 = x * x;
        let sh =
            x * (1.0 + x2 * (1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (1.0 / 5040.0 + x2 / 362880.0))));
        let ch = 1.0 + x2 * (0.5 + x2 * (1.0 / 24.0 + x2 * (1.0 / 720.0 + x2 / 40320.0)));
        (sh, ch)
    } else {
        // R = sinh(x) / (a sinh(x) + b cosh(x)), T = b / (a sinh(x) + b cosh(x)).
        // Dividing numerator and denominator by exp(x)/2 keeps deep snow finite:
        // R = (1 - e^-2x) / ((a+b) + (b-a)e^-2x), T = 2b e^-x / ((a+b) + (b-a)e^-2x).
        let em = (-x).exp();
        let em2 = em * em;
        let den = (a + b) + (b - a) * em2;
        return Vec2::new((1.0 - em2) / den, 2.0 * b * em / den);
    };
    let den = a * sh + b * ch;
    Vec2::new(sh / den, b / den)
}

/// `layered_snow_rt`: finite-depth snow volume reflectance and substrate coupling at the
/// reference transport scattering coefficient.
pub fn layered_snow_rt(color: Vec3, thickness: f32) -> SnowRadiativeTransfer {
    layered_snow_rt_scattering(color, thickness, SNOW_SCATTERING_COEFFICIENT)
}

/// `layered_snow_rt` with an explicit transport scattering coefficient in inverse metres.
pub fn layered_snow_rt_scattering(
    color: Vec3,
    thickness: f32,
    scattering: f32,
) -> SnowRadiativeTransfer {
    let r = snow_rt_channel(color.x, thickness, scattering);
    let g = snow_rt_channel(color.y, thickness, scattering);
    let b = snow_rt_channel(color.z, thickness, scattering);
    SnowRadiativeTransfer {
        reflectance: Vec3::new(r.x, g.x, b.x),
        transmittance: Vec3::new(r.y, g.y, b.y),
    }
}

/// The full-coverage snow layer for one light direction, before horizontal coverage mixing.
/// The volume is local (no lateral BSSRDF transport) and sits under a rough dielectric air/ice
/// microfacet interface. Its directional distribution is Lambertian plus a bounded first-order
/// forward redistribution whose cosine-weighted hemispherical mean is exactly zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SnowDirect {
    diffuse: Vec3,
    specular: Vec3,
    throughput: Vec3,
}

fn snow_layer_normal(n: Vec3, v: Vec3, e: &EnvLayer) -> Vec3 {
    if e.normal.dot(e.normal) > 1e-12 {
        forward(e.normal.normalize(), v)
    } else {
        n
    }
}

fn snow_volume_normal(interface: Vec3, v: Vec3, e: &EnvLayer) -> Vec3 {
    if e.volume_normal.length_squared() > 1e-12 {
        forward(e.volume_normal.normalize(), v)
    } else {
        interface
    }
}

/// Direct-light crystal faces already scaled by their footprint fractions.
struct FacetDirect {
    specular: Vec3,
    throughput: Vec3,
    used: f32,
}

fn facet_direct(e: &EnvLayer, x: Vec3, l: Vec3, v: Vec3) -> FacetDirect {
    let mut specular = Vec3::ZERO;
    let mut throughput = Vec3::ZERO;
    let mut used = 0.0;
    for slot in e.interface_facets {
        let area = slot.truncate().length();
        // Below a centimetre-scale footprint the face's share of the pixel is invisible, and
        // evaluating it would only move a negligible fraction of the smooth lobe.
        if !(area > 1e-4) || used >= 1.0 {
            continue;
        }
        let a = area.min(1.0 - used);
        used += a;
        let normal = forward(slot.truncate() / area, v);
        if normal.dot(l) > 0.0 {
            let face = layered_dielectric(
                normal,
                x,
                l,
                v,
                1.0,
                Vec3::ONE,
                e.ior,
                openpbr_alpha(slot.w, 0.0),
                0.0,
                1.0,
            );
            specular += face.response * a;
            throughput += face.throughput * a;
        }
    }
    FacetDirect { specular, throughput, used }
}

fn snow_direct(n: Vec3, x: Vec3, l: Vec3, v: Vec3, e: &EnvLayer) -> SnowDirect {
    let ns = snow_layer_normal(n, v, e);
    let facets = facet_direct(e, x, l, v);
    let macro_lit = ns.dot(l) > 0.0;
    if !macro_lit {
        return SnowDirect {
            diffuse: Vec3::ZERO,
            specular: facets.specular,
            throughput: Vec3::ZERO,
        };
    }
    let rt = layered_snow_rt_scattering(e.color, e.thickness, e.scattering);
    let boundary = layered_dielectric(
        ns,
        x,
        l,
        v,
        1.0,
        Vec3::ONE,
        e.ior,
        openpbr_alpha(e.roughness, 0.0),
        0.0,
        1.0,
    );
    let nv = snow_volume_normal(ns, v, e);
    let body = layered_oren_nayar(nv, l, v, 1.0, rt.reflectance, 0.0);
    let diffuse = grain_diffuse(e, l, v, body.response, rt.reflectance);
    // First-order forward redistribution in the tangent plane. The subtracted product makes the
    // correction exactly reciprocal in l and v; its cosine-weighted hemispherical mean is zero,
    // so volume energy is redistributed rather than created. Positive tangent correlation is the
    // back side of the illumination path, hence the minus sign for a forward-scattering medium.
    let tangent_dot = (l.dot(v) - nv.dot(l) * nv.dot(v)).clamp(-1.0, 1.0);
    let forward_shape = 1.0 - (e.forward + e.grain_forward) * tangent_dot;
    let mut spec = boundary.response;
    let mut thr = boundary.throughput;
    if facets.used > 0.0 {
        let keep = 1.0 - facets.used;
        spec = spec * keep + facets.specular;
        thr = thr * keep + facets.throughput;
    }
    SnowDirect {
        diffuse: diffuse * thr * forward_shape,
        specular: spec,
        throughput: rt.transmittance * thr,
    }
}

/// Replaces a footprint fraction of the aggregate diffuse response with the same response on
/// each grain normal. Zero coverage returns `base`. A wide sky uses one aggregate direction;
/// its weight is the horizon-clipped average of these lobes (`snow_body_horizon`).
fn grain_diffuse(e: &EnvLayer, l: Vec3, v: Vec3, base: Vec3, reflectance: Vec3) -> Vec3 {
    let mut used = 0.0;
    let mut extra = Vec3::ZERO;
    for (slot, coverage) in e.interface_facets.into_iter().zip(e.grain_coverage.to_array()) {
        let area = slot.truncate().length();
        if !(coverage > 1e-4) || !(area > 1e-6) || used >= 1.0 {
            continue;
        }
        let c = coverage.min(1.0 - used);
        used += c;
        let normal = forward(slot.truncate() / area, v);
        if normal.dot(l) > 0.0 {
            let face = layered_oren_nayar(normal, l, v, 1.0, reflectance, 0.0);
            extra += face.response * c;
        }
    }
    if used > 0.0 { base * (1.0 - used) + extra } else { base }
}

fn poisoned_direct() -> LayeredResponse {
    LayeredResponse::default()
}

fn valid_unit(x: f32) -> bool {
    (0.0..=1.0).contains(&x)
}

/// Whether a layer payload is exactly the supported snow contract. This mirrors
/// `validate_environment_layer` once positive coverage makes the layer active.
fn valid_snow_contract(e: &EnvLayer) -> bool {
    e.kind == env::SNOW
        && valid_unit(e.coverage)
        && e.color.to_array().into_iter().all(valid_unit)
        && valid_unit(e.roughness)
        && (1.0..=2.0).contains(&e.ior)
        && e.thickness.is_finite()
        && e.thickness > 0.0
        && e.normal.to_array().into_iter().all(f32::is_finite)
        && e.volume_normal.to_array().into_iter().all(f32::is_finite)
        && e.scattering.is_finite()
        && e.scattering > 0.0
        && valid_unit(e.forward)
        && (e.forward + e.grain_forward).abs() <= 1.0
        && crystal_facets_valid(e)
        && grain_coverage_valid(e)
}

fn grain_coverage_valid(e: &EnvLayer) -> bool {
    let mut sum = 0.0;
    for value in e.grain_coverage.to_array() {
        if !value.is_finite() || !valid_unit(value) {
            return false;
        }
        sum += value;
    }
    sum <= 1.0 + 1e-3
}

fn crystal_facets_valid(e: &EnvLayer) -> bool {
    let mut sum = 0.0;
    for slot in e.interface_facets {
        let area = slot.truncate().length();
        if !area.is_finite() || area > 1.0 || !slot.w.is_finite() || !valid_unit(slot.w) {
            return false;
        }
        sum += area;
    }
    sum <= 1.0 + 1e-3
}

/// Applies one environment layer over `under`. Coverage is horizontal area mixing, so the result
/// is exactly `(1 - c) · under + c · (snow + snow_throughput · under)`. An active unsupported or
/// malformed layer is a contract violation; it returns black rather than being silently ignored or
/// approximated as another material. `validate_environment_layers` rejects it on the CPU.
fn apply_env_direct(
    under: LayeredResponse,
    n: Vec3,
    x: Vec3,
    l: Vec3,
    v: Vec3,
    e: &EnvLayer,
) -> LayeredResponse {
    if e.kind == env::NONE || e.coverage == 0.0 {
        return under;
    }
    if !valid_snow_contract(e) {
        return poisoned_direct();
    }
    let c = e.coverage;
    let snow = snow_direct(n, x, l, v, e);
    let t = Vec3::splat(1.0 - c) + snow.throughput * c;
    LayeredResponse {
        diffuse: under.diffuse * t + snow.diffuse * c,
        specular: under.specular * t + snow.specular * c,
    }
}

/// `openpbr_alpha`.
pub fn openpbr_alpha(roughness: f32, anisotropy: f32) -> Vec2 {
    let inv = 1.0 - anisotropy;
    let ax = roughness * roughness * (2.0 / (1.0 + inv * inv)).sqrt();
    Vec2::new(ax, inv * ax)
}

fn forward(n: Vec3, v: Vec3) -> Vec3 {
    if n.dot(v) < 0.0 { -n } else { n }
}

// Environment interface normals are independent of the substrate frame. When the inherited
// tangent is parallel to such a normal, choose any stable perpendicular tangent rather than
// normalizing a zero vector.
fn tangent_x(n: Vec3, x_in: Vec3) -> Vec3 {
    let projected = x_in - x_in.dot(n) * n;
    if projected.length_squared() > 1e-12 {
        projected.normalize()
    } else {
        mx_orthonormal_basis(n).x_axis
    }
}

const NONE: LayerBsdf = LayerBsdf {
    response: Vec3::ZERO,
    throughput: Vec3::ONE,
};

/// Height-correlated Smith G2 for anisotropic GGX (Heitz 2014); mirrors the WGSL, whose
/// comment gives the deviation from MaterialX. `lt`, `vt`: l and v in the tangent frame.
pub fn layered_smith_g2(lt: Vec3, vt: Vec3, n_dot_l: f32, n_dot_v: f32, alpha: Vec2) -> f32 {
    let a2 = alpha * alpha;
    let lambda_l = (n_dot_l * n_dot_l + a2.x * lt.x * lt.x + a2.y * lt.y * lt.y).sqrt();
    let lambda_v = (n_dot_v * n_dot_v + a2.x * vt.x * vt.x + a2.y * vt.y * vt.y).sqrt();
    2.0 * n_dot_l * n_dot_v / (lambda_l * n_dot_v + lambda_v * n_dot_l)
}

/// `layered_dielectric`.
#[allow(clippy::too_many_arguments)]
pub fn layered_dielectric(
    n: Vec3,
    x_in: Vec3,
    l: Vec3,
    v: Vec3,
    weight: f32,
    tint: Vec3,
    ior: f32,
    roughness: Vec2,
    tf_thickness: f32,
    tf_ior: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, tf_thickness, tf_ior);
    let f0 = mx_ior_to_f0(ior);
    let alpha = roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE);
    let avg_alpha = mx_average_alpha(alpha);
    let x = tangent_x(n, x_in);
    let y = n.cross(x);
    let h = (l + v).normalize();
    let n_dot_l = n.dot(l).clamp(MX_FLOAT_EPS, 1.0);
    let v_dot_h = v.dot(h).clamp(MX_FLOAT_EPS, 1.0);
    let ht = Vec3::new(h.dot(x), h.dot(y), h.dot(n));
    let f = mx_compute_fresnel(v_dot_h, &fd);
    let d = mx_ggx_ndf(ht, alpha);
    let g = layered_smith_g2(
        Vec3::new(l.dot(x), l.dot(y), 0.0),
        Vec3::new(v.dot(x), v.dot(y), 0.0),
        n_dot_l,
        n_dot_v,
        alpha,
    );
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = (if tf_thickness > 0.0 { mx_ggx_dir_albedo(n_dot_v, avg_alpha, Vec3::splat(f0), Vec3::ONE) } else { Vec3::splat(mx_ggx_dir_albedo_dielectric(n_dot_v, avg_alpha, ior)) }) * comp;
    LayerBsdf {
        response: d * f * g * comp * tint.max(Vec3::ZERO) * weight / (4.0 * n_dot_v),
        throughput: Vec3::ONE - dir_albedo * weight,
    }
}

/// `layered_schlick`.
#[allow(clippy::too_many_arguments)]
pub fn layered_schlick(
    n: Vec3,
    x_in: Vec3,
    l: Vec3,
    v: Vec3,
    weight: f32,
    color0: Vec3,
    color82: Vec3,
    color90: Vec3,
    exponent: f32,
    roughness: Vec2,
    tf_thickness: f32,
    tf_ior: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let (c0, c82, c90) = (
        color0.max(Vec3::ZERO),
        color82.max(Vec3::ZERO),
        color90.max(Vec3::ZERO),
    );
    let fd = mx_init_fresnel_schlick(c0, c82, c90, exponent, tf_thickness, tf_ior);
    let alpha = roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE);
    let avg_alpha = mx_average_alpha(alpha);
    let x = tangent_x(n, x_in);
    let y = n.cross(x);
    let h = (l + v).normalize();
    let n_dot_l = n.dot(l).clamp(MX_FLOAT_EPS, 1.0);
    let v_dot_h = v.dot(h).clamp(MX_FLOAT_EPS, 1.0);
    let ht = Vec3::new(h.dot(x), h.dot(y), h.dot(n));
    let f = mx_compute_fresnel(v_dot_h, &fd);
    let d = mx_ggx_ndf(ht, alpha);
    let g = layered_smith_g2(
        Vec3::new(l.dot(x), l.dot(y), 0.0),
        Vec3::new(v.dot(x), v.dot(y), 0.0),
        n_dot_l,
        n_dot_v,
        alpha,
    );
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, c0, c90) * comp;
    let avg_dir_albedo = dir_albedo.dot(Vec3::splat(1.0 / 3.0));
    LayerBsdf {
        response: d * f * g * comp * weight / (4.0 * n_dot_v),
        throughput: Vec3::splat(1.0 - avg_dir_albedo * weight),
    }
}

/// `layered_oren_nayar`.
pub fn layered_oren_nayar(
    n: Vec3,
    l: Vec3,
    v: Vec3,
    weight: f32,
    color: Vec3,
    roughness: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return LayerBsdf {
            response: Vec3::ZERO,
            throughput: Vec3::splat(1.0 - weight),
        };
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let n_dot_l = n.dot(l).clamp(MX_FLOAT_EPS, 1.0);
    let l_dot_v = l.dot(v).clamp(-1.0, 1.0); // signed, unlike MaterialX (see the shader)
    let diffuse = mx_oren_nayar_compensated_diffuse(n_dot_v, n_dot_l, l_dot_v, roughness, color);
    LayerBsdf {
        response: diffuse * weight * n_dot_l * MX_PI_INV,
        throughput: Vec3::splat(1.0 - weight),
    }
}

/// `layered_sheen`.
pub fn layered_sheen(
    n: Vec3,
    l: Vec3,
    v: Vec3,
    weight: f32,
    color: Vec3,
    roughness: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let roughness = roughness.clamp(0.01, 1.0);
    let fr = color * mx_zeltner_sheen_brdf(l, v, n, n_dot_v, roughness);
    let dir_albedo = mx_zeltner_sheen_dir_albedo(n_dot_v, roughness);
    LayerBsdf {
        response: dir_albedo * fr * weight,
        throughput: Vec3::splat(1.0 - dir_albedo * weight),
    }
}

/// `layered_modulated_eta`.
pub fn layered_modulated_eta(s: &SurfaceSample, coat_weight: f32) -> f32 {
    let ratio = s.base.specular_ior / s.coat.ior;
    let ratio_tir_fix = if ratio > 1.0 {
        ratio
    } else {
        s.coat.ior / s.base.specular_ior
    };
    let eta_s = s.base.specular_ior + (ratio_tir_fix - s.base.specular_ior) * coat_weight;
    let f0_sqrt = (eta_s - 1.0) / (eta_s + 1.0);
    let scaled_f0 = (s.base.specular_weight * f0_sqrt * f0_sqrt).clamp(0.0, 0.99999);
    // WGSL sign(0) is 0, like f32::signum only away from zero.
    let sign = if eta_s - 1.0 > 0.0 {
        1.0
    } else if eta_s - 1.0 < 0.0 {
        -1.0
    } else {
        0.0
    };
    let eps = sign * scaled_f0.sqrt();
    (1.0 + eps) / (1.0 - eps)
}

fn mix3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * t
}

/// `layered_effective_roughness`: the base specular roughness after the coat has roughened it.
pub fn layered_effective_roughness(s: &SurfaceSample, coat_weight: f32) -> f32 {
    let c4 = s.coat.roughness.powf(4.0);
    let r4 = s.base.specular_roughness.powf(4.0);
    let coat_affected = (2.0 * c4 + r4).min(1.0).powf(0.25);
    s.base.specular_roughness + (coat_affected - s.base.specular_roughness) * coat_weight
}

/// `layered_coat_base_tint`: the coat's darkening of, and absorption on, the light that reaches the
/// base and comes back. Independent of the directions.
pub fn layered_coat_base_tint(s: &SurfaceSample, coat_weight: f32) -> Vec3 {
    let coat_f0 = mx_ior_to_f0(s.coat.ior);
    let k_coat = 1.0 - (1.0 - coat_f0) / (s.coat.ior * s.coat.ior);
    let e_dielectric = mix3(
        s.base.color,
        s.base.subsurface_color,
        s.base.subsurface_weight,
    );
    let e_base = mix3(
        e_dielectric,
        s.base.color * s.base.specular_weight,
        s.base.metalness,
    );
    let darkening = Vec3::splat(1.0 - k_coat) / (Vec3::ONE - e_base * k_coat);
    let modulated =
        mix3(Vec3::ONE, darkening, coat_weight * s.coat.darkening).clamp(Vec3::ZERO, Vec3::ONE);
    let attenuation = mix3(Vec3::ONE, s.coat.color, coat_weight).clamp(Vec3::ZERO, Vec3::ONE);
    modulated * attenuation
}

fn substrate_reflection(s: &SurfaceSample, l: Vec3, v: Vec3) -> LayeredResponse {
    let n = forward(s.geom.normal, v);
    if n.dot(l) <= 0.0 {
        return LayeredResponse::default();
    }
    let x = s.geom.tangent;
    let has_coat = s.profile & profile::COAT != 0;
    let coat_weight = if has_coat { s.coat.weight } else { 0.0 };
    let thin_film_weight = if s.profile & profile::THIN_FILM != 0 {
        s.thin_film.weight
    } else {
        0.0
    };
    let tf_nm = s.thin_film.thickness * 1000.0;

    let main_alpha = openpbr_alpha(
        layered_effective_roughness(s, coat_weight),
        s.base.specular_anisotropy,
    );
    let eta = layered_modulated_eta(s, coat_weight);

    let diffuse = layered_oren_nayar(
        n,
        l,
        v,
        s.base.weight,
        s.base.color.max(Vec3::ZERO),
        s.base.diffuse_roughness,
    );
    let ss_color = s.base.subsurface_color.max(Vec3::ZERO);
    let mut subsurface =
        layered_oren_nayar(n, l, v, 1.0, ss_color, s.base.diffuse_roughness).response;
    if s.geom.thin_walled {
        subsurface *= 1.0 - (0.5 + 0.5 * s.base.subsurface_scatter_anisotropy);
    }
    let opaque = mix3(diffuse.response, subsurface, s.base.subsurface_weight);
    let substrate = opaque * (1.0 - s.base.transmission_weight);

    let mut spec = layered_dielectric(
        n,
        x,
        l,
        v,
        1.0,
        s.base.specular_color,
        eta,
        main_alpha,
        0.0,
        1.0,
    );
    if thin_film_weight > 0.0 {
        let tf = layered_dielectric(
            n,
            x,
            l,
            v,
            1.0,
            s.base.specular_color,
            eta,
            main_alpha,
            tf_nm,
            s.thin_film.ior,
        );
        spec = LayerBsdf {
            response: mix3(spec.response, tf.response, thin_film_weight),
            throughput: mix3(spec.throughput, tf.throughput, thin_film_weight),
        };
    }
    let mut out_diffuse = substrate * spec.throughput;
    let mut out_specular = spec.response;

    if s.base.metalness > 0.0 {
        let c0 = s.base.color * s.base.weight;
        let mut metal = layered_schlick(
            n,
            x,
            l,
            v,
            s.base.specular_weight,
            c0,
            s.base.specular_color,
            Vec3::ONE,
            5.0,
            main_alpha,
            0.0,
            1.0,
        );
        if thin_film_weight > 0.0 {
            let tf = layered_schlick(
                n,
                x,
                l,
                v,
                s.base.specular_weight,
                c0,
                s.base.specular_color,
                Vec3::ONE,
                5.0,
                main_alpha,
                tf_nm,
                s.thin_film.ior,
            );
            metal = LayerBsdf {
                response: mix3(metal.response, tf.response, thin_film_weight),
                throughput: mix3(metal.throughput, tf.throughput, thin_film_weight),
            };
        }
        out_diffuse *= 1.0 - s.base.metalness;
        out_specular = mix3(out_specular, metal.response, s.base.metalness);
    }

    if has_coat {
        let base_tint = layered_coat_base_tint(s, coat_weight);
        let nc = forward(s.geom.coat_normal, v);
        let coat = layered_dielectric(
            nc,
            x,
            l,
            v,
            coat_weight,
            Vec3::ONE,
            s.coat.ior,
            openpbr_alpha(s.coat.roughness, s.coat.anisotropy),
            0.0,
            1.0,
        );
        out_diffuse = out_diffuse * base_tint * coat.throughput;
        out_specular = coat.response + out_specular * base_tint * coat.throughput;
    }

    LayeredResponse {
        diffuse: out_diffuse,
        specular: out_specular,
    }
}

/// Evaluate each interface against its own shading horizon. The caller checks
/// geometric visibility before evaluating the material.
pub fn layered_reflection(s: &SurfaceSample, l: Vec3, v: Vec3) -> LayeredResponse {
    let n = forward(s.geom.normal, v);
    let x = s.geom.tangent;
    let base = substrate_reflection(s, l, v);
    let mut out_diffuse = base.diffuse;
    let mut out_specular = base.specular;

    // Environment layers sit over the coated base and under fuzz (materials.md). `env0` is
    // applied first because it is the lower of the two environment layers; `env1` then covers it.
    if s.profile & profile::ENV != 0 {
        let env0 = apply_env_direct(
            LayeredResponse {
                diffuse: out_diffuse,
                specular: out_specular,
            },
            n,
            x,
            l,
            v,
            &s.env0,
        );
        let env1 = apply_env_direct(env0, n, x, l, v, &s.env1);
        out_diffuse = env1.diffuse;
        out_specular = env1.specular;
    }

    if s.profile & profile::FUZZ != 0 && n.dot(l) > 0.0 {
        let fuzz = layered_sheen(n, l, v, s.fuzz.weight, s.fuzz.color, s.fuzz.roughness);
        out_diffuse *= fuzz.throughput;
        out_specular = fuzz.response + out_specular * fuzz.throughput;
    }
    LayeredResponse {
        diffuse: out_diffuse,
        specular: out_specular,
    }
}

// ---- Indirect light from a distant environment (split sum) ---------------------------------
// The shader header (`wesl/pbr/layered.wesl`, "Indirect light from a distant environment") lists
// the MaterialX functions followed and every deviation; they hold here too.

/// `IndirectLobe`: one lobe of an indirect query. The lighting library multiplies `weight` by the
/// environment radiance fetched along `dir` at `roughness`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndirectLobe {
    pub weight: Vec3,
    pub roughness: f32,
    pub dir: Vec3,
    pub _pad: f32,
}

/// `IndirectQuery`: what `layered_indirect` returns. For a uniform environment of radiance L the
/// outgoing radiance is L times the sum of the six weights.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndirectQuery {
    /// Base diffuse/subsurface plus the snow volume's diffuse weight; `dir` the base shading
    /// normal, `roughness` 1; irradiance / pi.
    pub diffuse: IndirectLobe,
    /// Fuzz layer; `dir` its normal, `roughness` 1; irradiance / pi.
    pub fuzz: IndirectLobe,
    /// Base dielectric specular and metal; `dir` the dominant reflection direction, `roughness` the
    /// specular roughness after coat roughening.
    pub specular: IndirectLobe,
    /// Coat specular; `dir` the dominant reflection direction about the coat normal, `roughness`
    /// the coat roughness.
    pub coat: IndirectLobe,
    /// `env0`'s interface specular; zero when the lower environment layer is absent or diffuse-only.
    pub env0: IndirectLobe,
    /// `env1`'s interface specular; zero when the upper environment layer is absent or diffuse-only.
    pub env1: IndirectLobe,
}

impl IndirectQuery {
    /// The sum of all weights: the directional albedo toward the viewer.
    pub fn albedo(&self) -> Vec3 {
        self.diffuse.weight
            + self.fuzz.weight
            + self.specular.weight
            + self.coat.weight
            + self.env0.weight
            + self.env1.weight
    }
}

/// `layered_dominant_direction`: Lagarde's dominant direction of a GGX lobe of average alpha
/// `alpha` about `n` (facing `v`).
pub fn layered_dominant_direction(n: Vec3, v: Vec3, alpha: f32) -> Vec3 {
    let r = 2.0 * n.dot(v) * n - v;
    let a = alpha.clamp(0.0, 1.0);
    let d = mix3(n, r, (1.0 - a) * ((1.0 - a).sqrt() + a));
    let len = d.length();
    if len > 1e-6 { d / len.max(1e-20) } else { n }
}

/// `layered_dielectric_indirect`: `response` is the weight, `throughput` as for direct light.
#[allow(clippy::too_many_arguments)]
pub fn layered_dielectric_indirect(
    n: Vec3,
    v: Vec3,
    weight: f32,
    tint: Vec3,
    ior: f32,
    roughness: Vec2,
    tf_thickness: f32,
    tf_ior: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, tf_thickness, tf_ior);
    let f0 = mx_ior_to_f0(ior);
    let avg_alpha = mx_average_alpha(roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = (if tf_thickness > 0.0 { mx_ggx_dir_albedo(n_dot_v, avg_alpha, Vec3::splat(f0), Vec3::ONE) } else { Vec3::splat(mx_ggx_dir_albedo_dielectric(n_dot_v, avg_alpha, ior)) }) * comp;
    let fg = mx_ggx_dir_albedo_fd(n_dot_v, avg_alpha, &fd);
    LayerBsdf {
        response: fg * comp * tint.max(Vec3::ZERO) * weight,
        throughput: Vec3::ONE - dir_albedo * weight,
    }
}

/// `layered_schlick_indirect`.
#[allow(clippy::too_many_arguments)]
pub fn layered_schlick_indirect(
    n: Vec3,
    v: Vec3,
    weight: f32,
    color0: Vec3,
    color82: Vec3,
    color90: Vec3,
    exponent: f32,
    roughness: Vec2,
    tf_thickness: f32,
    tf_ior: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let (c0, c82, c90) = (
        color0.max(Vec3::ZERO),
        color82.max(Vec3::ZERO),
        color90.max(Vec3::ZERO),
    );
    let fd = mx_init_fresnel_schlick(c0, c82, c90, exponent, tf_thickness, tf_ior);
    let avg_alpha = mx_average_alpha(roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, c0, c90) * comp;
    let avg_dir_albedo = dir_albedo.dot(Vec3::splat(1.0 / 3.0));
    let fg = mx_ggx_dir_albedo_fd(n_dot_v, avg_alpha, &fd);
    LayerBsdf {
        response: fg * comp * weight,
        throughput: Vec3::splat(1.0 - avg_dir_albedo * weight),
    }
}

/// `layered_oren_nayar_indirect`.
pub fn layered_oren_nayar_indirect(
    n: Vec3,
    v: Vec3,
    weight: f32,
    color: Vec3,
    roughness: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return LayerBsdf {
            response: Vec3::ZERO,
            throughput: Vec3::splat(1.0 - weight),
        };
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    LayerBsdf {
        response: mx_oren_nayar_compensated_diffuse_dir_albedo(n_dot_v, roughness, color) * weight,
        throughput: Vec3::splat(1.0 - weight),
    }
}

/// `layered_sheen_indirect`.
pub fn layered_sheen_indirect(
    n: Vec3,
    v: Vec3,
    weight: f32,
    color: Vec3,
    roughness: f32,
) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let roughness = roughness.clamp(0.01, 1.0);
    let dir_albedo = mx_zeltner_sheen_dir_albedo(n_dot_v, roughness);
    LayerBsdf {
        response: color * dir_albedo * weight,
        throughput: Vec3::splat(1.0 - dir_albedo * weight),
    }
}

/// The full-coverage snow layer's indirect weights, before horizontal coverage mixing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SnowIndirect {
    diffuse: Vec3,
    specular: Vec3,
    throughput: Vec3,
}

/// Cosine-weighted fraction of a Lambert lobe about `lobe` that sits in the interface
/// hemisphere. Aligned normals return 1.
fn horizon_fraction(surface: Vec3, lobe: Vec3) -> f32 {
    0.5 * (1.0 + surface.dot(lobe).clamp(-1.0, 1.0))
}

/// Wide-sky average of [`grain_diffuse`], as a fraction of the unclipped aggregate albedo.
/// No grains and a volume normal aligned with the interface return 1.
fn snow_body_horizon(e: &EnvLayer, v: Vec3, ns: Vec3, nv: Vec3) -> f32 {
    let mut used = 0.0;
    let mut extra = 0.0;
    for (slot, coverage) in e.interface_facets.into_iter().zip(e.grain_coverage.to_array()) {
        let area = slot.truncate().length();
        if !(coverage > 1e-4) || !(area > 1e-6) || used >= 1.0 {
            continue;
        }
        let c = coverage.min(1.0 - used);
        used += c;
        let face_n = forward(slot.truncate() / area, v);
        extra += c * horizon_fraction(ns, face_n);
    }
    let aggregate = horizon_fraction(ns, nv);
    if used > 0.0 { aggregate * (1.0 - used) + extra } else { aggregate }
}

fn snow_indirect(n: Vec3, v: Vec3, e: &EnvLayer) -> SnowIndirect {
    let ns = snow_layer_normal(n, v, e);
    let rt = layered_snow_rt_scattering(e.color, e.thickness, e.scattering);
    let alpha = openpbr_alpha(e.roughness, 0.0);
    let boundary = layered_dielectric_indirect(ns, v, 1.0, Vec3::ONE, e.ior, alpha, 0.0, 1.0);
    let nv = snow_volume_normal(ns, v, e);
    let body = layered_oren_nayar_indirect(nv, v, 1.0, rt.reflectance, 0.0);
    let horizon = snow_body_horizon(e, v, ns, nv);
    let mut spec = boundary.response;
    let mut thr = boundary.throughput;
    let mut used = 0.0;
    let mut face_spec = Vec3::ZERO;
    let mut face_thr = Vec3::ZERO;
    for slot in e.interface_facets {
        let area = slot.truncate().length();
        if !(area > 1e-4) || used >= 1.0 {
            continue;
        }
        let a = area.min(1.0 - used);
        used += a;
        let face = layered_dielectric_indirect(
            forward(slot.truncate() / area, v),
            v,
            1.0,
            Vec3::ONE,
            e.ior,
            openpbr_alpha(slot.w, 0.0),
            0.0,
            1.0,
        );
        face_spec += face.response * a;
        face_thr += face.throughput * a;
    }
    if used > 0.0 {
        let keep = 1.0 - used;
        spec = spec * keep + face_spec;
        thr = thr * keep + face_thr;
    }
    SnowIndirect {
        diffuse: body.response * horizon * thr,
        specular: spec,
        throughput: rt.transmittance * thr,
    }
}

/// The directional-albedo throughput of a rough dielectric interface, exactly the throughput used
/// by `layered_dielectric` and `layered_dielectric_indirect` at weight one.
fn dielectric_interface_throughput(n: Vec3, v: Vec3, ior: f32, roughness: Vec2) -> Vec3 {
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, 0.0, 1.0);
    let alpha = roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE);
    let avg_alpha = mx_average_alpha(alpha);
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = Vec3::splat(mx_ggx_dir_albedo_dielectric(n_dot_v, avg_alpha, ior)) * comp;
    Vec3::ONE - dir_albedo
}

fn snow_throughput(n: Vec3, v: Vec3, e: &EnvLayer) -> Vec3 {
    let ns = snow_layer_normal(n, v, e);
    let rt = layered_snow_rt_scattering(e.color, e.thickness, e.scattering);
    let smooth = dielectric_interface_throughput(ns, v, e.ior, openpbr_alpha(e.roughness, 0.0));
    let mut iface = smooth;
    let mut used = 0.0;
    let mut face_thr = Vec3::ZERO;
    for slot in e.interface_facets {
        let area = slot.truncate().length();
        if !(area > 1e-4) || used >= 1.0 {
            continue;
        }
        let a = area.min(1.0 - used);
        used += a;
        face_thr += dielectric_interface_throughput(
            forward(slot.truncate() / area, v),
            v,
            e.ior,
            openpbr_alpha(slot.w, 0.0),
        ) * a;
    }
    if used > 0.0 {
        iface = smooth * (1.0 - used) + face_thr;
    }
    rt.transmittance * iface
}

/// `layered_environment_transmission`: the factor by which emission under the environment layers
/// escapes toward `v`, after the horizontal coverage mixture. Like the rest of the albedo-scaling
/// stack this uses the view-side directional interface throughput, not a reverse-path refractive
/// random walk. Zero for an active unsupported or malformed layer: the contract violation is
/// visible instead of being silently ignored.
pub fn layered_environment_transmission(s: &SurfaceSample, v: Vec3) -> Vec3 {
    let mut t = Vec3::ONE;
    if s.profile & profile::ENV == 0 {
        return t;
    }
    let n = forward(s.geom.normal, v);
    for e in [&s.env0, &s.env1] {
        if e.kind == env::NONE || e.coverage == 0.0 {
            continue;
        }
        if !valid_snow_contract(e) {
            return Vec3::ZERO;
        }
        let c = e.coverage;
        let full = snow_throughput(n, v, e);
        t *= Vec3::splat(1.0 - c) + full * c;
    }
    t
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct IndirectWeights {
    diffuse: Vec3,
    specular: Vec3,
    coat: Vec3,
    env0: Vec3,
    env1: Vec3,
}

fn apply_env_indirect(
    mut w: IndirectWeights,
    n: Vec3,
    v: Vec3,
    e: &EnvLayer,
    slot: usize,
) -> IndirectWeights {
    if e.kind == env::NONE || e.coverage == 0.0 {
        return w;
    }
    if !valid_snow_contract(e) {
        return IndirectWeights::default();
    }
    let c = e.coverage;
    let snow = snow_indirect(n, v, e);
    let t = Vec3::splat(1.0 - c) + snow.throughput * c;
    w.diffuse = w.diffuse * t + snow.diffuse * c;
    w.specular *= t;
    w.coat *= t;
    w.env0 *= t;
    w.env1 *= t;
    if slot == 0 {
        w.env0 = snow.specular * c;
    } else {
        w.env1 = snow.specular * c;
    }
    w
}

/// `layered_indirect`: the whole stack for light from a distant environment, seen from `v`.
pub fn layered_indirect(s: &SurfaceSample, v: Vec3) -> IndirectQuery {
    let n = forward(s.geom.normal, v);
    let has_coat = s.profile & profile::COAT != 0;
    let coat_weight = if has_coat { s.coat.weight } else { 0.0 };
    let thin_film_weight = if s.profile & profile::THIN_FILM != 0 {
        s.thin_film.weight
    } else {
        0.0
    };
    let tf_nm = s.thin_film.thickness * 1000.0;

    let effective_roughness = layered_effective_roughness(s, coat_weight);
    let main_alpha = openpbr_alpha(effective_roughness, s.base.specular_anisotropy);
    let eta = layered_modulated_eta(s, coat_weight);

    let diffuse = layered_oren_nayar_indirect(
        n,
        v,
        s.base.weight,
        s.base.color.max(Vec3::ZERO),
        s.base.diffuse_roughness,
    );
    let mut subsurface = layered_oren_nayar_indirect(
        n,
        v,
        1.0,
        s.base.subsurface_color.max(Vec3::ZERO),
        s.base.diffuse_roughness,
    )
    .response;
    if s.geom.thin_walled {
        subsurface *= 1.0 - (0.5 + 0.5 * s.base.subsurface_scatter_anisotropy);
    }
    let opaque = mix3(diffuse.response, subsurface, s.base.subsurface_weight);
    let substrate = opaque * (1.0 - s.base.transmission_weight);

    let mut spec =
        layered_dielectric_indirect(n, v, 1.0, s.base.specular_color, eta, main_alpha, 0.0, 1.0);
    if thin_film_weight > 0.0 {
        let tf = layered_dielectric_indirect(
            n,
            v,
            1.0,
            s.base.specular_color,
            eta,
            main_alpha,
            tf_nm,
            s.thin_film.ior,
        );
        spec = LayerBsdf {
            response: mix3(spec.response, tf.response, thin_film_weight),
            throughput: mix3(spec.throughput, tf.throughput, thin_film_weight),
        };
    }
    let mut w_diffuse = substrate * spec.throughput;
    let mut w_specular = spec.response;

    if s.base.metalness > 0.0 {
        let c0 = s.base.color * s.base.weight;
        let mut metal = layered_schlick_indirect(
            n,
            v,
            s.base.specular_weight,
            c0,
            s.base.specular_color,
            Vec3::ONE,
            5.0,
            main_alpha,
            0.0,
            1.0,
        );
        if thin_film_weight > 0.0 {
            let tf = layered_schlick_indirect(
                n,
                v,
                s.base.specular_weight,
                c0,
                s.base.specular_color,
                Vec3::ONE,
                5.0,
                main_alpha,
                tf_nm,
                s.thin_film.ior,
            );
            metal = LayerBsdf {
                response: mix3(metal.response, tf.response, thin_film_weight),
                throughput: mix3(metal.throughput, tf.throughput, thin_film_weight),
            };
        }
        w_diffuse *= 1.0 - s.base.metalness;
        w_specular = mix3(w_specular, metal.response, s.base.metalness);
    }

    let mut w_coat = Vec3::ZERO;
    let mut coat_n = n;
    let mut coat_alpha = 0.0;
    if has_coat {
        let base_tint = layered_coat_base_tint(s, coat_weight);
        coat_n = forward(s.geom.coat_normal, v);
        let coat_alpha2 = openpbr_alpha(s.coat.roughness, s.coat.anisotropy);
        coat_alpha = mx_average_alpha(coat_alpha2.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
        let coat = layered_dielectric_indirect(
            coat_n,
            v,
            coat_weight,
            Vec3::ONE,
            s.coat.ior,
            coat_alpha2,
            0.0,
            1.0,
        );
        w_diffuse = w_diffuse * base_tint * coat.throughput;
        w_specular = w_specular * base_tint * coat.throughput;
        w_coat = coat.response;
    }

    // Environment layers sit over the coated base and under fuzz. The diffuse snow volume folds
    // into the diffuse irradiance lobe (same normal and lookup); each layer's interface needs its
    // own specular lobe because roughness and coverage differ per layer.
    let mut w_env0 = Vec3::ZERO;
    let mut w_env1 = Vec3::ZERO;
    if s.profile & profile::ENV != 0 {
        let mut w = IndirectWeights {
            diffuse: w_diffuse,
            specular: w_specular,
            coat: w_coat,
            env0: Vec3::ZERO,
            env1: Vec3::ZERO,
        };
        w = apply_env_indirect(w, n, v, &s.env0, 0);
        w = apply_env_indirect(w, n, v, &s.env1, 1);
        w_diffuse = w.diffuse;
        w_specular = w.specular;
        w_coat = w.coat;
        w_env0 = w.env0;
        w_env1 = w.env1;
    }

    let mut w_fuzz = Vec3::ZERO;
    if s.profile & profile::FUZZ != 0 {
        let fuzz = layered_sheen_indirect(n, v, s.fuzz.weight, s.fuzz.color, s.fuzz.roughness);
        w_diffuse *= fuzz.throughput;
        w_specular *= fuzz.throughput;
        w_coat *= fuzz.throughput;
        w_env0 *= fuzz.throughput;
        w_env1 *= fuzz.throughput;
        w_fuzz = fuzz.response;
    }

    let env_shape = |e: &EnvLayer| {
        if valid_snow_contract(e) {
            let ns = snow_layer_normal(n, v, e);
            let alpha2 = openpbr_alpha(e.roughness, 0.0);
            let alpha = mx_average_alpha(alpha2.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
            let mut roughness = e.roughness;
            let mut dir = layered_dominant_direction(ns, v, alpha);
            let mut used = 0.0;
            let mut extra_dir = Vec3::ZERO;
            let mut extra_rough = 0.0;
            for slot in e.interface_facets {
                let area = slot.truncate().length();
                if !(area > 1e-4) || used >= 1.0 {
                    continue;
                }
                let a = area.min(1.0 - used);
                used += a;
                let face_alpha2 = openpbr_alpha(slot.w, 0.0);
                let face_alpha =
                    mx_average_alpha(face_alpha2.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
                extra_dir += layered_dominant_direction(forward(slot.truncate() / area, v), v, face_alpha) * a;
                extra_rough += slot.w * a;
            }
            if used > 0.0 {
                let keep = 1.0 - used;
                roughness = roughness * keep + extra_rough;
                let mixed = dir * keep + extra_dir;
                let len = mixed.length();
                if len > 1e-6 {
                    dir = mixed / len.max(1e-20);
                }
            }
            (roughness, dir)
        } else {
            (0.0, n)
        }
    };
    let (env0_roughness, env0_dir) = env_shape(&s.env0);
    let (env1_roughness, env1_dir) = env_shape(&s.env1);

    let main_avg_alpha = mx_average_alpha(main_alpha.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
    IndirectQuery {
        diffuse: IndirectLobe {
            weight: w_diffuse,
            roughness: 1.0,
            dir: n,
            _pad: 0.0,
        },
        fuzz: IndirectLobe {
            weight: w_fuzz,
            roughness: 1.0,
            dir: n,
            _pad: 0.0,
        },
        specular: IndirectLobe {
            weight: w_specular,
            roughness: effective_roughness,
            dir: layered_dominant_direction(n, v, main_avg_alpha),
            _pad: 0.0,
        },
        coat: IndirectLobe {
            weight: w_coat,
            roughness: s.coat.roughness,
            dir: layered_dominant_direction(coat_n, v, coat_alpha),
            _pad: 0.0,
        },
        env0: IndirectLobe {
            weight: w_env0,
            roughness: env0_roughness,
            dir: env0_dir,
            _pad: 0.0,
        },
        env1: IndirectLobe {
            weight: w_env1,
            roughness: env1_roughness,
            dir: env1_dir,
            _pad: 0.0,
        },
    }
}

/// `layered_emission`.
pub fn layered_emission(s: &SurfaceSample, v: Vec3) -> Vec3 {
    let uncoated = s.emission;
    let mut emitted = uncoated;
    if s.profile & profile::COAT != 0 {
        let nc = forward(s.geom.coat_normal, v);
        let n_dot_v = nc.dot(v).clamp(MX_FLOAT_EPS, 1.0);
        let coat_f0 = mx_ior_to_f0(s.coat.ior);
        let coated =
            s.emission * s.coat.color * mx_fresnel_schlick_exp(n_dot_v, 1.0 - coat_f0, 0.0, 5.0);
        emitted = mix3(uncoated, coated, s.coat.weight);
    }
    emitted * layered_environment_transmission(s, v)
}
