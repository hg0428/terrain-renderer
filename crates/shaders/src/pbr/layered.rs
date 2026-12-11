//! Rust mirror of `wesl/pbr/layered.wesl` ([`super::LAYERED`]): the OpenPBR layer stack for one
//! light direction, after MaterialX's `open_pbr_surface.mtlx`. The shader header states the
//! conventions and the deviations from the reference graph; they hold here too.

use glam::{Vec2, Vec3};

use super::microfacet::*;
use crate::surface::{SurfaceSample, profile};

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

/// `openpbr_alpha`.
pub fn openpbr_alpha(roughness: f32, anisotropy: f32) -> Vec2 {
    let inv = 1.0 - anisotropy;
    let ax = roughness * roughness * (2.0 / (1.0 + inv * inv)).sqrt();
    Vec2::new(ax, inv * ax)
}

fn forward(n: Vec3, v: Vec3) -> Vec3 {
    if n.dot(v) < 0.0 { -n } else { n }
}

const NONE: LayerBsdf = LayerBsdf { response: Vec3::ZERO, throughput: Vec3::ONE };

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
pub fn layered_dielectric(n: Vec3, x_in: Vec3, l: Vec3, v: Vec3, weight: f32, tint: Vec3, ior: f32, roughness: Vec2, tf_thickness: f32, tf_ior: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, tf_thickness, tf_ior);
    let f0 = mx_ior_to_f0(ior);
    let alpha = roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE);
    let avg_alpha = mx_average_alpha(alpha);
    let x = (x_in - x_in.dot(n) * n).normalize();
    let y = n.cross(x);
    let h = (l + v).normalize();
    let n_dot_l = n.dot(l).clamp(MX_FLOAT_EPS, 1.0);
    let v_dot_h = v.dot(h).clamp(MX_FLOAT_EPS, 1.0);
    let ht = Vec3::new(h.dot(x), h.dot(y), h.dot(n));
    let f = mx_compute_fresnel(v_dot_h, &fd);
    let d = mx_ggx_ndf(ht, alpha);
    let g = layered_smith_g2(Vec3::new(l.dot(x), l.dot(y), 0.0), Vec3::new(v.dot(x), v.dot(y), 0.0), n_dot_l, n_dot_v, alpha);
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, Vec3::splat(f0), Vec3::ONE) * comp;
    LayerBsdf { response: d * f * g * comp * tint.max(Vec3::ZERO) * weight / (4.0 * n_dot_v), throughput: Vec3::ONE - dir_albedo * weight }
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
    let (c0, c82, c90) = (color0.max(Vec3::ZERO), color82.max(Vec3::ZERO), color90.max(Vec3::ZERO));
    let fd = mx_init_fresnel_schlick(c0, c82, c90, exponent, tf_thickness, tf_ior);
    let alpha = roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE);
    let avg_alpha = mx_average_alpha(alpha);
    let x = (x_in - x_in.dot(n) * n).normalize();
    let y = n.cross(x);
    let h = (l + v).normalize();
    let n_dot_l = n.dot(l).clamp(MX_FLOAT_EPS, 1.0);
    let v_dot_h = v.dot(h).clamp(MX_FLOAT_EPS, 1.0);
    let ht = Vec3::new(h.dot(x), h.dot(y), h.dot(n));
    let f = mx_compute_fresnel(v_dot_h, &fd);
    let d = mx_ggx_ndf(ht, alpha);
    let g = layered_smith_g2(Vec3::new(l.dot(x), l.dot(y), 0.0), Vec3::new(v.dot(x), v.dot(y), 0.0), n_dot_l, n_dot_v, alpha);
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, c0, c90) * comp;
    let avg_dir_albedo = dir_albedo.dot(Vec3::splat(1.0 / 3.0));
    LayerBsdf { response: d * f * g * comp * weight / (4.0 * n_dot_v), throughput: Vec3::splat(1.0 - avg_dir_albedo * weight) }
}

/// `layered_oren_nayar`.
pub fn layered_oren_nayar(n: Vec3, l: Vec3, v: Vec3, weight: f32, color: Vec3, roughness: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return LayerBsdf { response: Vec3::ZERO, throughput: Vec3::splat(1.0 - weight) };
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let n_dot_l = n.dot(l).clamp(MX_FLOAT_EPS, 1.0);
    let l_dot_v = l.dot(v).clamp(-1.0, 1.0); // signed, unlike MaterialX (see the shader)
    let diffuse = mx_oren_nayar_compensated_diffuse(n_dot_v, n_dot_l, l_dot_v, roughness, color);
    LayerBsdf { response: diffuse * weight * n_dot_l * MX_PI_INV, throughput: Vec3::splat(1.0 - weight) }
}

/// `layered_sheen`.
pub fn layered_sheen(n: Vec3, l: Vec3, v: Vec3, weight: f32, color: Vec3, roughness: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let roughness = roughness.clamp(0.01, 1.0);
    let fr = color * mx_zeltner_sheen_brdf(l, v, n, n_dot_v, roughness);
    let dir_albedo = mx_zeltner_sheen_dir_albedo(n_dot_v, roughness);
    LayerBsdf { response: dir_albedo * fr * weight, throughput: Vec3::splat(1.0 - dir_albedo * weight) }
}

/// `layered_modulated_eta`.
pub fn layered_modulated_eta(s: &SurfaceSample, coat_weight: f32) -> f32 {
    let ratio = s.base.specular_ior / s.coat.ior;
    let ratio_tir_fix = if ratio > 1.0 { ratio } else { s.coat.ior / s.base.specular_ior };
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
    let e_dielectric = mix3(s.base.color, s.base.subsurface_color, s.base.subsurface_weight);
    let e_base = mix3(e_dielectric, s.base.color * s.base.specular_weight, s.base.metalness);
    let darkening = Vec3::splat(1.0 - k_coat) / (Vec3::ONE - e_base * k_coat);
    let modulated = mix3(Vec3::ONE, darkening, coat_weight * s.coat.darkening).clamp(Vec3::ZERO, Vec3::ONE);
    let attenuation = mix3(Vec3::ONE, s.coat.color, coat_weight).clamp(Vec3::ZERO, Vec3::ONE);
    modulated * attenuation
}

/// `layered_reflection`.
pub fn layered_reflection(s: &SurfaceSample, l: Vec3, v: Vec3) -> LayeredResponse {
    let n = forward(s.geom.normal, v);
    if n.dot(l) <= 0.0 {
        return LayeredResponse::default();
    }
    let x = s.geom.tangent;
    let has_coat = s.profile & profile::COAT != 0;
    let coat_weight = if has_coat { s.coat.weight } else { 0.0 };
    let thin_film_weight = if s.profile & profile::THIN_FILM != 0 { s.thin_film.weight } else { 0.0 };
    let tf_nm = s.thin_film.thickness * 1000.0;

    let main_alpha = openpbr_alpha(layered_effective_roughness(s, coat_weight), s.base.specular_anisotropy);
    let eta = layered_modulated_eta(s, coat_weight);

    let diffuse = layered_oren_nayar(n, l, v, s.base.weight, s.base.color.max(Vec3::ZERO), s.base.diffuse_roughness);
    let ss_color = s.base.subsurface_color.max(Vec3::ZERO);
    let mut subsurface = layered_oren_nayar(n, l, v, 1.0, ss_color, s.base.diffuse_roughness).response;
    if s.geom.thin_walled {
        subsurface *= 1.0 - (0.5 + 0.5 * s.base.subsurface_scatter_anisotropy);
    }
    let opaque = mix3(diffuse.response, subsurface, s.base.subsurface_weight);
    let substrate = opaque * (1.0 - s.base.transmission_weight);

    let mut spec = layered_dielectric(n, x, l, v, 1.0, s.base.specular_color, eta, main_alpha, 0.0, 1.0);
    if thin_film_weight > 0.0 {
        let tf = layered_dielectric(n, x, l, v, 1.0, s.base.specular_color, eta, main_alpha, tf_nm, s.thin_film.ior);
        spec = LayerBsdf { response: mix3(spec.response, tf.response, thin_film_weight), throughput: mix3(spec.throughput, tf.throughput, thin_film_weight) };
    }
    let mut out_diffuse = substrate * spec.throughput;
    let mut out_specular = spec.response;

    if s.base.metalness > 0.0 {
        let c0 = s.base.color * s.base.weight;
        let mut metal = layered_schlick(n, x, l, v, s.base.specular_weight, c0, s.base.specular_color, Vec3::ONE, 5.0, main_alpha, 0.0, 1.0);
        if thin_film_weight > 0.0 {
            let tf = layered_schlick(n, x, l, v, s.base.specular_weight, c0, s.base.specular_color, Vec3::ONE, 5.0, main_alpha, tf_nm, s.thin_film.ior);
            metal = LayerBsdf { response: mix3(metal.response, tf.response, thin_film_weight), throughput: mix3(metal.throughput, tf.throughput, thin_film_weight) };
        }
        out_diffuse *= 1.0 - s.base.metalness;
        out_specular = mix3(out_specular, metal.response, s.base.metalness);
    }

    if has_coat {
        let base_tint = layered_coat_base_tint(s, coat_weight);
        let nc = forward(s.geom.coat_normal, v);
        let coat = layered_dielectric(nc, x, l, v, coat_weight, Vec3::ONE, s.coat.ior, openpbr_alpha(s.coat.roughness, s.coat.anisotropy), 0.0, 1.0);
        out_diffuse = out_diffuse * base_tint * coat.throughput;
        out_specular = coat.response + out_specular * base_tint * coat.throughput;
    }

    if s.profile & profile::FUZZ != 0 {
        let fuzz = layered_sheen(n, l, v, s.fuzz.weight, s.fuzz.color, s.fuzz.roughness);
        out_diffuse *= fuzz.throughput;
        out_specular = fuzz.response + out_specular * fuzz.throughput;
    }
    LayeredResponse { diffuse: out_diffuse, specular: out_specular }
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
/// outgoing radiance is L times the sum of the four weights.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndirectQuery {
    /// Base diffuse and subsurface; `dir` the base shading normal, `roughness` 1; irradiance / pi.
    pub diffuse: IndirectLobe,
    /// Fuzz layer; `dir` its normal, `roughness` 1; irradiance / pi.
    pub fuzz: IndirectLobe,
    /// Base dielectric specular and metal; `dir` the dominant reflection direction, `roughness` the
    /// specular roughness after coat roughening.
    pub specular: IndirectLobe,
    /// Coat specular; `dir` the dominant reflection direction about the coat normal, `roughness`
    /// the coat roughness.
    pub coat: IndirectLobe,
}

impl IndirectQuery {
    /// The sum of the four weights: the directional albedo toward the viewer.
    pub fn albedo(&self) -> Vec3 {
        self.diffuse.weight + self.fuzz.weight + self.specular.weight + self.coat.weight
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
pub fn layered_dielectric_indirect(n: Vec3, v: Vec3, weight: f32, tint: Vec3, ior: f32, roughness: Vec2, tf_thickness: f32, tf_ior: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let fd = mx_init_fresnel_dielectric(ior, tf_thickness, tf_ior);
    let f0 = mx_ior_to_f0(ior);
    let avg_alpha = mx_average_alpha(roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, Vec3::splat(f0), Vec3::ONE) * comp;
    let fg = mx_ggx_dir_albedo_fd(n_dot_v, avg_alpha, &fd);
    LayerBsdf { response: fg * comp * tint.max(Vec3::ZERO) * weight, throughput: Vec3::ONE - dir_albedo * weight }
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
    let (c0, c82, c90) = (color0.max(Vec3::ZERO), color82.max(Vec3::ZERO), color90.max(Vec3::ZERO));
    let fd = mx_init_fresnel_schlick(c0, c82, c90, exponent, tf_thickness, tf_ior);
    let avg_alpha = mx_average_alpha(roughness.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
    let comp = mx_ggx_energy_compensation(n_dot_v, avg_alpha, &fd);
    let dir_albedo = mx_ggx_dir_albedo(n_dot_v, avg_alpha, c0, c90) * comp;
    let avg_dir_albedo = dir_albedo.dot(Vec3::splat(1.0 / 3.0));
    let fg = mx_ggx_dir_albedo_fd(n_dot_v, avg_alpha, &fd);
    LayerBsdf { response: fg * comp * weight, throughput: Vec3::splat(1.0 - avg_dir_albedo * weight) }
}

/// `layered_oren_nayar_indirect`.
pub fn layered_oren_nayar_indirect(n: Vec3, v: Vec3, weight: f32, color: Vec3, roughness: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return LayerBsdf { response: Vec3::ZERO, throughput: Vec3::splat(1.0 - weight) };
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    LayerBsdf { response: mx_oren_nayar_compensated_diffuse_dir_albedo(n_dot_v, roughness, color) * weight, throughput: Vec3::splat(1.0 - weight) }
}

/// `layered_sheen_indirect`.
pub fn layered_sheen_indirect(n: Vec3, v: Vec3, weight: f32, color: Vec3, roughness: f32) -> LayerBsdf {
    if weight < MX_FLOAT_EPS {
        return NONE;
    }
    let n_dot_v = n.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let roughness = roughness.clamp(0.01, 1.0);
    let dir_albedo = mx_zeltner_sheen_dir_albedo(n_dot_v, roughness);
    LayerBsdf { response: color * dir_albedo * weight, throughput: Vec3::splat(1.0 - dir_albedo * weight) }
}

/// `layered_indirect`: the whole stack for light from a distant environment, seen from `v`.
pub fn layered_indirect(s: &SurfaceSample, v: Vec3) -> IndirectQuery {
    let n = forward(s.geom.normal, v);
    let has_coat = s.profile & profile::COAT != 0;
    let coat_weight = if has_coat { s.coat.weight } else { 0.0 };
    let thin_film_weight = if s.profile & profile::THIN_FILM != 0 { s.thin_film.weight } else { 0.0 };
    let tf_nm = s.thin_film.thickness * 1000.0;

    let effective_roughness = layered_effective_roughness(s, coat_weight);
    let main_alpha = openpbr_alpha(effective_roughness, s.base.specular_anisotropy);
    let eta = layered_modulated_eta(s, coat_weight);

    let diffuse = layered_oren_nayar_indirect(n, v, s.base.weight, s.base.color.max(Vec3::ZERO), s.base.diffuse_roughness);
    let mut subsurface = layered_oren_nayar_indirect(n, v, 1.0, s.base.subsurface_color.max(Vec3::ZERO), s.base.diffuse_roughness).response;
    if s.geom.thin_walled {
        subsurface *= 1.0 - (0.5 + 0.5 * s.base.subsurface_scatter_anisotropy);
    }
    let opaque = mix3(diffuse.response, subsurface, s.base.subsurface_weight);
    let substrate = opaque * (1.0 - s.base.transmission_weight);

    let mut spec = layered_dielectric_indirect(n, v, 1.0, s.base.specular_color, eta, main_alpha, 0.0, 1.0);
    if thin_film_weight > 0.0 {
        let tf = layered_dielectric_indirect(n, v, 1.0, s.base.specular_color, eta, main_alpha, tf_nm, s.thin_film.ior);
        spec = LayerBsdf { response: mix3(spec.response, tf.response, thin_film_weight), throughput: mix3(spec.throughput, tf.throughput, thin_film_weight) };
    }
    let mut w_diffuse = substrate * spec.throughput;
    let mut w_specular = spec.response;

    if s.base.metalness > 0.0 {
        let c0 = s.base.color * s.base.weight;
        let mut metal = layered_schlick_indirect(n, v, s.base.specular_weight, c0, s.base.specular_color, Vec3::ONE, 5.0, main_alpha, 0.0, 1.0);
        if thin_film_weight > 0.0 {
            let tf = layered_schlick_indirect(n, v, s.base.specular_weight, c0, s.base.specular_color, Vec3::ONE, 5.0, main_alpha, tf_nm, s.thin_film.ior);
            metal = LayerBsdf { response: mix3(metal.response, tf.response, thin_film_weight), throughput: mix3(metal.throughput, tf.throughput, thin_film_weight) };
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
        let coat = layered_dielectric_indirect(coat_n, v, coat_weight, Vec3::ONE, s.coat.ior, coat_alpha2, 0.0, 1.0);
        w_diffuse = w_diffuse * base_tint * coat.throughput;
        w_specular = w_specular * base_tint * coat.throughput;
        w_coat = coat.response;
    }

    let mut w_fuzz = Vec3::ZERO;
    if s.profile & profile::FUZZ != 0 {
        let fuzz = layered_sheen_indirect(n, v, s.fuzz.weight, s.fuzz.color, s.fuzz.roughness);
        w_diffuse *= fuzz.throughput;
        w_specular *= fuzz.throughput;
        w_coat *= fuzz.throughput;
        w_fuzz = fuzz.response;
    }

    let main_avg_alpha = mx_average_alpha(main_alpha.clamp(Vec2::splat(MX_FLOAT_EPS), Vec2::ONE));
    IndirectQuery {
        diffuse: IndirectLobe { weight: w_diffuse, roughness: 1.0, dir: n, _pad: 0.0 },
        fuzz: IndirectLobe { weight: w_fuzz, roughness: 1.0, dir: n, _pad: 0.0 },
        specular: IndirectLobe { weight: w_specular, roughness: effective_roughness, dir: layered_dominant_direction(n, v, main_avg_alpha), _pad: 0.0 },
        coat: IndirectLobe { weight: w_coat, roughness: s.coat.roughness, dir: layered_dominant_direction(coat_n, v, coat_alpha), _pad: 0.0 },
    }
}

/// `layered_emission`.
pub fn layered_emission(s: &SurfaceSample, v: Vec3) -> Vec3 {
    if s.profile & profile::COAT == 0 {
        return s.emission;
    }
    let nc = forward(s.geom.coat_normal, v);
    let n_dot_v = nc.dot(v).clamp(MX_FLOAT_EPS, 1.0);
    let coat_f0 = mx_ior_to_f0(s.coat.ior);
    let coated = s.emission * s.coat.color * mx_fresnel_schlick_exp(n_dot_v, 1.0 - coat_f0, 0.0, 5.0);
    mix3(s.emission, coated, s.coat.weight)
}
