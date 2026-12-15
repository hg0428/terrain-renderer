// Physically based microfacet building blocks ported from MaterialX's shader library:
// GGX (NDF, Smith G), the analytic GGX directional-albedo fit and Turquin energy compensation,
// Fresnel (Schlick family, Hoffman-Schlick F82, exact dielectric, exact conductor, Belcour thin
// film), energy-preserving Oren-Nayar (EON) diffuse, and Zeltner LTC sheen. Level 0 shader library.
//
// Plain WGSL: no bindings, no imports, no conditional compilation. Pure math on scalars and
// vectors: no closures, lights or material structs. The one struct, `MxFresnelData`, is plain
// data (MaterialX's `FresnelData`) so the Fresnel functions keep MaterialX's signatures. The Rust
// mirror is `shaders::pbr::microfacet`; expression order and constant digits are identical, and
// the GPU conformance test (tools/conformance/tests/microfacet.rs) compares the two.
//
// SOURCE AND LICENCE
//   MaterialX v1.39.6 (tag), commit 670d0928feb760bdc7c52f86690aa0837afe35cd,
//   https://github.com/AcademySoftwareFoundation/MaterialX, Apache-2.0 (third_party/materialx/LICENSE).
//   The ported files have no per-file licence header; the licence is the repository's LICENSE.
//   THIS FILE IS A MODIFIED TRANSLATION (GLSL to WGSL: renamed overloads, struct returns instead of
//   `out` parameters, constants written as decimals, an iteration-count field). Apache-2.0 s.4(b).
//   Upstream attributions inside the ported code (see THIRD_PARTY.md for the licence status):
//     Zeltner sheen: adapted by MaterialX from github.com/tizian/ltc-sheen (Apache-2.0).
//     Thin film: Belcour and Barla 2017; the licence of the code MaterialX adapted is not stated.
//   Paths are libraries/pbrlib/genglsl/lib/ unless noted; "spec" = mx_microfacet_specular.glsl,
//   "diff" = mx_microfacet_diffuse.glsl, "sheen" = mx_microfacet_sheen.glsl,
//   "base" = mx_microfacet.glsl.
//
//   MaterialX name @ line  ->  name here
//   base  mx_pow5 @4, mx_pow6 @9                      -> mx_pow5, mx_pow6
//   base  mx_fresnel_schlick @16 (f32, F0)             -> mx_fresnel_schlick
//   base  mx_fresnel_schlick @22 (vec3, F0)            -> mx_fresnel_schlick_vec3
//   base  mx_fresnel_schlick @30 / @36 (F0, F90)       -> mx_fresnel_schlick_f90 / _vec3_f90
//   base  mx_fresnel_schlick @44 / @49 (F0, F90, n)    -> mx_fresnel_schlick_exp / _vec3_exp
//   base  mx_cosine_hemisphere_PDF @97                 -> mx_cosine_hemisphere_pdf
//   base  mx_orthonormal_basis @110                    -> mx_orthonormal_basis (local `sign` renamed)
//   spec  mx_ggx_NDF @34                               -> mx_ggx_ndf (anisotropic alpha vec2)
//   spec  mx_ggx_smith_G1 @72, mx_ggx_smith_G2 @83     -> mx_ggx_smith_g1, mx_ggx_smith_g2
//   spec  mx_ggx_dir_albedo_analytic @92               -> mx_ggx_dir_albedo_analytic (the fit is
//         split out as mx_ggx_dir_albedo_ab, NEW, same arithmetic)
//   spec  mx_ggx_dir_albedo @161 (vec3), @172 (f32)    -> mx_ggx_dir_albedo, mx_ggx_dir_albedo_scalar
//         (analytic method only; the table and Monte Carlo methods are not ported)
//   spec  mx_ggx_dir_albedo @474 (FresnelData)         -> mx_ggx_dir_albedo_fd
//   spec  mx_average_alpha @178, mx_ior_to_f0 @184     -> mx_average_alpha, mx_ior_to_f0
//   spec  mx_f0_to_ior @190 (f32), @195 (vec3)         -> mx_f0_to_ior, mx_f0_to_ior_vec3
//   spec  mx_fresnel_hoffman_schlick @202              -> mx_fresnel_hoffman_schlick
//   spec  mx_fresnel_dielectric @213                   -> mx_fresnel_dielectric
//   spec  mx_fresnel_dielectric_polarized @229         -> mx_fresnel_dielectric_polarized
//   spec  mx_fresnel_conductor_polarized @247          -> same name, returns MxPolarized3
//   spec  mx_fresnel_conductor @266                    -> mx_fresnel_conductor
//   spec  mx_fresnel_conductor_phase_polarized @274    -> same name, returns MxPolarized3
//   spec  mx_eval_sensitivity @289, mx_fresnel_airy @303 -> same names
//   spec  mx_init_fresnel_{dielectric,conductor,schlick} @402/@419/@436 -> same names
//   spec  mx_compute_fresnel @453, mx_fresnel_average @504 -> same names
//   spec  mx_ggx_energy_compensation @517              -> same name (takes MxFresnelData)
//   spec  FresnelData @8                               -> MxFresnelData (+ field `airy_iterations`)
//   spec  roughness helper: mx_roughness_anisotropy, libraries/pbrlib/genglsl/mx_roughness_anisotropy.glsl @1
//                                                      -> mx_roughness_anisotropy (returns vec2)
//   spec  roughness helper: mx_roughness_dual, libraries/pbrlib/genglsl/mx_roughness_dual.glsl @1
//                                                      -> mx_roughness_dual
//   diff  FUJII_CONSTANT_1/2 @3/@4                     -> MX_FUJII_CONSTANT_1/2
//   diff  mx_oren_nayar_fujii_diffuse_dir_albedo @87   -> same name
//   diff  mx_oren_nayar_fujii_diffuse_avg_albedo @97   -> same name
//   diff  mx_oren_nayar_compensated_diffuse @105       -> same name (EON)
//   diff  mx_oren_nayar_compensated_diffuse_dir_albedo @129 -> same name
//   sheen mx_zeltner_sheen_dir_albedo @97              -> same name
//   sheen mx_zeltner_sheen_ltc_aInv @106, _bInv @111   -> mx_zeltner_sheen_ltc_a_inv, _b_inv
//   sheen mx_orthonormal_basis_ltc @117                -> same name
//   sheen mx_zeltner_sheen_brdf @135                   -> same name
//   NEW   mx_lambert_diffuse (color / pi; MaterialX has no function, its BSDF wrapper writes it inline)
//   NEW   mx_ggx_vndf_sample, mx_ggx_vndf_pdf, mx_ggx_reflection_pdf: Dupuy and Benyoub 2023
//         spherical-cap visible GGX (Heitz's distribution). Not the MaterialX sampler.
//
// NOT PORTED: the table-lookup and Monte
// Carlo directional-albedo variants (spec @111, @124; diff/sheen likewise); qualitative Oren-Nayar
// and its albedo fit (diff @8, @21); Burley diffuse, its albedo fit and the Burley SSS profile
// (diff @140 and later); Imageworks (Conty-Kulla) sheen (sheen @5 to @91); Zeltner importance
// sampling (sheen @158); `mx_artistic_ior` (Gulbrandsen reflectivity + edge colour to n, k;
// libraries/pbrlib/genglsl/mx_artistic_ior.glsl, pure math, not needed for the F82 form); the sampling helpers (base @54 to @104); the refraction and latlong
// environment helpers (spec @525 and later); `mx_forward_facing_normal`. They are either sampling /
// plumbing, or were not requested.
//
// CONVENTIONS (MaterialX's, kept exactly)
//   alpha is roughness squared (mx_roughness_anisotropy / mx_roughness_dual give alpha; the
//   functions here take alpha, except the EON and Zeltner ones which take roughness).
//   Cosines are expected in (0, 1]; MaterialX's BSDF wrappers clamp them to [1e-8, 1] before
//   calling. The functions here do not clamp (except where the source does).
//   Values are BRDF factors WITHOUT the 1/pi and n.l that MaterialX's wrappers apply: the EON
//   function returns f * pi, the Zeltner brdf returns f * cos(theta_l) / E (a pdf over directions).
//
// NUMERICAL NOTES (not guarded, as in the source)
//   mx_oren_nayar_fujii_diffuse_dir_albedo is 0/0 = NaN at cos = 0 exactly.
//   mx_ggx_smith_g1 divides by cos^2 (inf at cos = 0).
//   Thin film: the cos() arguments in mx_eval_sensitivity can reach tens of radians for thick films.
//
// NAMING: every function, constant and type is prefixed `mx_` / `MX_` / `Mx`.

const MX_PI: f32 = 3.141592653589793;
const MX_PI_INV: f32 = 0.3183098861837907;
const MX_FLOAT_EPS: f32 = 1e-8;
// 0.5 - 2 / (3 pi) and 2 / 3 - 28 / (15 pi), written as decimals.
const MX_FUJII_CONSTANT_1: f32 = 0.2877934092108062;
const MX_FUJII_CONSTANT_2: f32 = 0.07248821245692394;
// MaterialX's default `hwAiryFresnelIterations` (source/MaterialXGenShader/GenOptions.h:91).
const MX_AIRY_FRESNEL_ITERATIONS: u32 = 2u;

const MX_FRESNEL_MODEL_DIELECTRIC: i32 = 0;
const MX_FRESNEL_MODEL_CONDUCTOR: i32 = 1;
const MX_FRESNEL_MODEL_SCHLICK: i32 = 2;

// MaterialX FresnelData without `refraction` (a transmission flag nothing here reads), with
// `airy_iterations` added (MaterialX takes that from a compile-time define).
struct MxFresnelData {
    model: i32,
    airy: bool,
    ior: vec3<f32>,
    extinction: vec3<f32>,
    f0: vec3<f32>,
    f82: vec3<f32>,
    f90: vec3<f32>,
    exponent: f32,
    tf_thickness: f32,
    tf_ior: f32,
    airy_iterations: u32,
}

// Parallel and perpendicular reflectance (or phase) pairs, replacing GLSL `out` parameters.
struct MxPolarized3 {
    p: vec3<f32>,
    s: vec3<f32>,
}

fn mx_square(x: f32) -> f32 {
    return x * x;
}

fn mx_square_vec3(x: vec3<f32>) -> vec3<f32> {
    return x * x;
}

fn mx_pow5(x: f32) -> f32 {
    return mx_square(mx_square(x)) * x;
}

fn mx_pow6(x: f32) -> f32 {
    let x2 = mx_square(x);
    return mx_square(x2) * x2;
}

// ---------------------------------------------------------------------------------------------
// Schlick Fresnel family.
// ---------------------------------------------------------------------------------------------
fn mx_fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x5 = mx_pow5(x);
    return f0 + (1.0 - f0) * x5;
}

fn mx_fresnel_schlick_vec3(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x5 = mx_pow5(x);
    return f0 + (1.0 - f0) * x5;
}

fn mx_fresnel_schlick_f90(cos_theta: f32, f0: f32, f90: f32) -> f32 {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x5 = mx_pow5(x);
    return mix(f0, f90, x5);
}

fn mx_fresnel_schlick_vec3_f90(cos_theta: f32, f0: vec3<f32>, f90: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x5 = mx_pow5(x);
    return mix(f0, f90, x5);
}

fn mx_fresnel_schlick_exp(cos_theta: f32, f0: f32, f90: f32, exponent: f32) -> f32 {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    return mix(f0, f90, pow(x, exponent));
}

fn mx_fresnel_schlick_vec3_exp(cos_theta: f32, f0: vec3<f32>, f90: vec3<f32>, exponent: f32) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    return mix(f0, f90, pow(x, exponent));
}

// ---------------------------------------------------------------------------------------------
// GGX: roughness helpers, NDF, Smith masking-shadowing.
// ---------------------------------------------------------------------------------------------

// Anisotropic alpha (x along the tangent, y along the bitangent) from roughness and anisotropy.
fn mx_roughness_anisotropy(roughness: f32, anisotropy: f32) -> vec2<f32> {
    let roughness_sqr = clamp(roughness * roughness, MX_FLOAT_EPS, 1.0);
    if (anisotropy > 0.0) {
        let aspect = sqrt(1.0 - clamp(anisotropy, 0.0, 0.98));
        return vec2<f32>(min(roughness_sqr / aspect, 1.0), roughness_sqr * aspect);
    }
    return vec2<f32>(roughness_sqr, roughness_sqr);
}

// alpha pair from a roughness pair; a negative y means "same as x".
fn mx_roughness_dual(roughness: vec2<f32>) -> vec2<f32> {
    var r = roughness;
    if (r.y < 0.0) {
        r.y = r.x;
    }
    return vec2<f32>(clamp(r.x * r.x, MX_FLOAT_EPS, 1.0), clamp(r.y * r.y, MX_FLOAT_EPS, 1.0));
}

// GGX NDF in the tangent frame: `h` is the half vector with z along the normal. In 1/sr.
fn mx_ggx_ndf(h: vec3<f32>, alpha: vec2<f32>) -> f32 {
    let he = h.xy / alpha;
    let denom = dot(he, he) + mx_square(h.z);
    return 1.0 / (MX_PI * alpha.x * alpha.y * mx_square(denom));
}

fn mx_ggx_smith_g1(cos_theta: f32, alpha: f32) -> f32 {
    let cos_theta2 = mx_square(cos_theta);
    let tan_theta2 = (1.0 - cos_theta2) / cos_theta2;
    return 2.0 / (1.0 + sqrt(1.0 + mx_square(alpha) * tan_theta2));
}

// Anisotropic Smith G1 for the visible-normal distribution. The isotropic form's
// alpha^2 * tan^2(theta) becomes (alpha.x^2 v.x^2 + alpha.y^2 v.y^2) / v.z^2 (Heitz 2014).
fn mx_ggx_smith_g1_aniso(v: vec3<f32>, alpha: vec2<f32>) -> f32 {
    let vz = max(v.z, MX_FLOAT_EPS);
    let a2 = mx_square(alpha.x) * mx_square(v.x) + mx_square(alpha.y) * mx_square(v.y);
    return 2.0 / (1.0 + sqrt(1.0 + a2 / mx_square(vz)));
}

// Dupuy and Benyoub 2023: sample a visible GGX normal by stretching the view, drawing a
// spherical cap, and unstretching. `v` is the unit view in the tangent frame (z up, v.z > 0).
// `alpha` is the GGX alpha pair, as in `mx_ggx_ndf`. `u` is two uniform numbers in [0, 1).
fn mx_ggx_vndf_sample(v: vec3<f32>, alpha: vec2<f32>, u: vec2<f32>) -> vec3<f32> {
    let stretched = vec3<f32>(alpha.x * v.x, alpha.y * v.y, v.z);
    let len_sq = dot(stretched, stretched);
    if (len_sq <= MX_FLOAT_EPS) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    let vh = stretched * inverseSqrt(len_sq);
    let phi = 2.0 * MX_PI * u.x;
    let z = (1.0 - u.y) * (1.0 + vh.z) - vh.z;
    let sin_theta = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let nh = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), z) + vh;
    let h = vec3<f32>(alpha.x * nh.x, alpha.y * nh.y, max(nh.z, 0.0));
    let h_len = dot(h, h);
    if (h_len <= MX_FLOAT_EPS) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return h * inverseSqrt(h_len);
}

// Solid-angle pdf of the half-vector from `mx_ggx_vndf_sample`: D(h) G1(v) max(v·h, 0) / v.z.
fn mx_ggx_vndf_pdf(v: vec3<f32>, h: vec3<f32>, alpha: vec2<f32>) -> f32 {
    if (h.z <= 0.0) {
        return 0.0;
    }
    let vz = max(v.z, MX_FLOAT_EPS);
    return mx_ggx_ndf(h, alpha) * mx_ggx_smith_g1_aniso(v, alpha) * max(dot(v, h), 0.0) / vz;
}

// Solid-angle pdf of a reflection `l` produced by that half-vector. The v·h terms cancel,
// leaving D(h) G1(v) / (4 v.z). Zero below the horizon.
fn mx_ggx_reflection_pdf(v: vec3<f32>, l: vec3<f32>, alpha: vec2<f32>) -> f32 {
    if (l.z <= 0.0) {
        return 0.0;
    }
    let h = v + l;
    let h_len = dot(h, h);
    if (h_len <= MX_FLOAT_EPS) {
        return 0.0;
    }
    let hn = h * inverseSqrt(h_len);
    if (hn.z <= 0.0 || dot(v, hn) <= 0.0) {
        return 0.0;
    }
    let vz = max(v.z, MX_FLOAT_EPS);
    return mx_ggx_ndf(hn, alpha) * mx_ggx_smith_g1_aniso(v, alpha) / (4.0 * vz);
}

// Height-correlated Smith masking-shadowing (isotropic only; MaterialX has no anisotropic form).
fn mx_ggx_smith_g2(n_dot_l: f32, n_dot_v: f32, alpha: f32) -> f32 {
    let alpha2 = mx_square(alpha);
    let lambda_l = sqrt(alpha2 + (1.0 - alpha2) * mx_square(n_dot_l));
    let lambda_v = sqrt(alpha2 + (1.0 - alpha2) * mx_square(n_dot_v));
    return 2.0 * n_dot_l * n_dot_v / (lambda_l * n_dot_v + lambda_v * n_dot_l);
}

fn mx_average_alpha(alpha: vec2<f32>) -> f32 {
    return sqrt(alpha.x * alpha.y);
}

// ---------------------------------------------------------------------------------------------
// GGX directional albedo: rational quadratic fit to Monte Carlo data (analytic method only).
// ---------------------------------------------------------------------------------------------

// The fit's two outputs: (A, B) with albedo = F0 A + F90 B, for single-scatter GGX.
fn mx_ggx_dir_albedo_ab(n_dot_v: f32, alpha: f32) -> vec2<f32> {
    let x = n_dot_v;
    let y = alpha;
    let x2 = mx_square(x);
    let y2 = mx_square(y);
    let r = vec4<f32>(0.1003, 0.9345, 1.0, 1.0) +
            vec4<f32>(-0.6303, -2.323, -1.765, 0.2281) * x +
            vec4<f32>(9.748, 2.229, 8.263, 15.94) * y +
            vec4<f32>(-2.038, -3.748, 11.53, -55.83) * x * y +
            vec4<f32>(29.34, 1.424, 28.96, 13.08) * x2 +
            vec4<f32>(-8.245, -0.7684, -7.507, 41.26) * y2 +
            vec4<f32>(-26.44, 1.436, -36.11, 54.9) * x2 * y +
            vec4<f32>(19.99, 0.2913, 15.86, 300.2) * x * y2 +
            vec4<f32>(-5.448, 0.6286, 33.37, -285.1) * x2 * y2;
    return clamp(r.xy / r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn mx_ggx_dir_albedo_analytic(n_dot_v: f32, alpha: f32, f0: vec3<f32>, f90: vec3<f32>) -> vec3<f32> {
    let ab = mx_ggx_dir_albedo_ab(n_dot_v, alpha);
    return f0 * ab.x + f90 * ab.y;
}

// MaterialX's `mx_ggx_dir_albedo` with DIRECTIONAL_ALBEDO_METHOD == 0.
fn mx_ggx_dir_albedo(n_dot_v: f32, alpha: f32, f0: vec3<f32>, f90: vec3<f32>) -> vec3<f32> {
    return mx_ggx_dir_albedo_analytic(n_dot_v, alpha, f0, f90);
}

fn mx_ggx_dir_albedo_scalar(n_dot_v: f32, alpha: f32, f0: f32, f90: f32) -> f32 {
    return mx_ggx_dir_albedo(n_dot_v, alpha, vec3<f32>(f0), vec3<f32>(f90)).x;
}

// Directional albedo of single-scatter GGX under the exact dielectric Fresnel. MaterialX uses
// F0 A + F90 B, a Schlick shape the dielectric does not follow: 2 % high at normal incidence and
// up to 20 % low at 60 degrees for a smooth surface (n·v 0.5, alpha 0.04, index 1.5; measured
// by quadrature). The lobe's Fresnel-weighted albedo is its Fresnel-free albedo A + B (the same
// fit) times the exact Fresnel at one effective angle, which depends on n·v and alpha only
// (within 0.01 across indices 1.1 to 2.5) and is fitted below by least squares on the quadrature
// albedo for indices 1.1, 1.33, 1.5, 2 and 2.5 (mean error 1.6 %, worst 10 % at n·v 0.05; the
// MaterialX form: 6.8 % and 24 %). It equals n·v at alpha 0, the mirror.
fn mx_dielectric_fresnel_angle(n_dot_v: f32, alpha: f32) -> f32 {
    let x = n_dot_v;
    let s = sqrt(max(alpha, 0.0));
    let g1 = 0.11022 + x * (-2.1376 + x * (4.6566 + x * -2.7828));
    let g2 = 1.3402 + x * (1.4957 + x * (-9.5977 + x * 6.7354));
    let g3 = -0.98216 + x * (0.17079 + x * (4.765 + x * -3.9067));
    return clamp(x + s * (g1 + s * (g2 + s * g3)), 0.001, 1.0);
}

fn mx_ggx_dir_albedo_dielectric(n_dot_v: f32, alpha: f32, ior: f32) -> f32 {
    let ab = mx_ggx_dir_albedo_ab(n_dot_v, alpha);
    return (ab.x + ab.y) * mx_fresnel_dielectric(mx_dielectric_fresnel_angle(n_dot_v, alpha), max(ior, 1.0));
}

// ---------------------------------------------------------------------------------------------
// IOR conversions and Fresnel.
// ---------------------------------------------------------------------------------------------
fn mx_ior_to_f0(ior: f32) -> f32 {
    return mx_square((ior - 1.0) / (ior + 1.0));
}

// Grazing reflectance of the Schlick-form dielectric whose cosine-weighted average equals the
// dielectric's own. MaterialX takes 1 here for every IOR, which is right near 1.5 and wrong as the
// IOR approaches 1: a surface with no specular still lost up to 15 % of its diffuse light at n·v
// 0.08 to a lobe whose Fresnel is exactly zero. The average of the exact Fresnel is Egan and
// Hilgeman's polynomial for the internal reflectance (accurate to about 0.002 over 1 to 3) mapped
// to external incidence by the radiance scaling 1 - eta^2 (1 - internal); the Schlick average is
// f0 + (f90 - f0) / 21.
fn mx_dielectric_f90(ior: f32) -> f32 {
    let eta = max(ior, 1.0);
    let f0 = mx_ior_to_f0(eta);
    let inner = min(-1.440 / (eta * eta) + 0.710 / eta + 0.668 + 0.0636 * eta, 1.0);
    let outer = 1.0 - eta * eta * (1.0 - inner);
    return clamp(f0 + 21.0 * (outer - f0), f0, 1.0);
}

fn mx_f0_to_ior(f0: f32) -> f32 {
    let sqrt_f0 = sqrt(clamp(f0, 0.01, 0.99));
    return (1.0 + sqrt_f0) / (1.0 - sqrt_f0);
}

fn mx_f0_to_ior_vec3(f0: vec3<f32>) -> vec3<f32> {
    let sqrt_f0 = sqrt(clamp(f0, vec3<f32>(0.01), vec3<f32>(0.99)));
    return (vec3<f32>(1.0) + sqrt_f0) / (vec3<f32>(1.0) - sqrt_f0);
}

// Hoffman's generalised Schlick with the F82 dip (OpenPBR / MaterialX `generalized_schlick`).
fn mx_fresnel_hoffman_schlick(cos_theta: f32, fd: MxFresnelData) -> vec3<f32> {
    // COS_THETA_FACTOR = 1 / (COS_THETA_MAX * (1 - COS_THETA_MAX)^6) with COS_THETA_MAX = 1 / 7, and 1 - COS_THETA_MAX = 6 / 7.
    let COS_THETA_FACTOR = 17.651384602194792;
    let ONE_MINUS_COS_THETA_MAX = 0.8571428571428571;

    let x = clamp(cos_theta, 0.0, 1.0);
    let a = mix(fd.f0, fd.f90, pow(ONE_MINUS_COS_THETA_MAX, fd.exponent)) * (vec3<f32>(1.0) - fd.f82) * COS_THETA_FACTOR;
    return mix(fd.f0, fd.f90, pow(1.0 - x, fd.exponent)) - a * x * mx_pow6(1.0 - x);
}

// Exact unpolarised dielectric Fresnel, ior = n2 / n1 (> 1 for entering). Total internal
// reflection returns 1.
fn mx_fresnel_dielectric(cos_theta: f32, ior: f32) -> f32 {
    let c = cos_theta;
    let g2 = ior * ior + c * c - 1.0;
    if (g2 < 0.0) {
        return 1.0;
    }
    let g = sqrt(g2);
    return 0.5 * mx_square((g - c) / (g + c)) *
           (1.0 + mx_square(((g + c) * c - 1.0) / ((g - c) * c + 1.0)));
}

// (Rp, Rs).
fn mx_fresnel_dielectric_polarized(cos_theta: f32, ior: f32) -> vec2<f32> {
    let cos_theta2 = mx_square(clamp(cos_theta, 0.0, 1.0));
    let sin_theta2 = 1.0 - cos_theta2;

    let t0 = max(ior * ior - sin_theta2, 0.0);
    let t1 = t0 + cos_theta2;
    let t2 = 2.0 * sqrt(t0) * cos_theta;
    let rs = (t1 - t2) / (t1 + t2);

    let t3 = cos_theta2 * t0 + sin_theta2 * sin_theta2;
    let t4 = t2 * sin_theta2;
    let rp = rs * (t3 - t4) / (t3 + t4);

    return vec2<f32>(rp, rs);
}

// Exact conductor Fresnel for complex IOR n + i k (per channel).
fn mx_fresnel_conductor_polarized(cos_theta: f32, n: vec3<f32>, k: vec3<f32>) -> MxPolarized3 {
    let cos_theta2 = mx_square(clamp(cos_theta, 0.0, 1.0));
    let sin_theta2 = 1.0 - cos_theta2;
    let n2 = n * n;
    let k2 = k * k;

    let t0 = n2 - k2 - vec3<f32>(sin_theta2);
    let a2plusb2 = sqrt(t0 * t0 + 4.0 * n2 * k2);
    let t1 = a2plusb2 + vec3<f32>(cos_theta2);
    let a = sqrt(max(0.5 * (a2plusb2 + t0), vec3<f32>(0.0)));
    let t2 = 2.0 * a * cos_theta;
    let rs = (t1 - t2) / (t1 + t2);

    let t3 = cos_theta2 * a2plusb2 + vec3<f32>(sin_theta2 * sin_theta2);
    let t4 = t2 * sin_theta2;
    let rp = rs * (t3 - t4) / (t3 + t4);
    return MxPolarized3(rp, rs);
}

fn mx_fresnel_conductor(cos_theta: f32, n: vec3<f32>, k: vec3<f32>) -> vec3<f32> {
    let r = mx_fresnel_conductor_polarized(cos_theta, n, k);
    return 0.5 * (r.p + r.s);
}

// Phase shifts (phiP, phiS) on reflection at a conductor, Belcour and Barla 2017.
fn mx_fresnel_conductor_phase_polarized(cos_theta: f32, eta1: f32, eta2: vec3<f32>, kappa2: vec3<f32>) -> MxPolarized3 {
    let k2 = kappa2 / eta2;
    let sin_theta_sqr = vec3<f32>(1.0) - cos_theta * cos_theta;
    let a = eta2 * eta2 * (vec3<f32>(1.0) - k2 * k2) - eta1 * eta1 * sin_theta_sqr;
    let b = sqrt(a * a + mx_square_vec3(2.0 * eta2 * eta2 * k2));
    let u = sqrt((a + b) / 2.0);
    let v = max(vec3<f32>(0.0), sqrt((b - a) / 2.0));

    let phi_s = atan2(2.0 * eta1 * v * cos_theta, u * u + v * v - mx_square(eta1 * cos_theta));
    let phi_p = atan2(2.0 * eta1 * eta2 * eta2 * cos_theta * (2.0 * k2 * u - (vec3<f32>(1.0) - k2 * k2) * v),
                      mx_square_vec3(eta2 * eta2 * (vec3<f32>(1.0) + k2 * k2) * cos_theta) - eta1 * eta1 * (u * u + v * v));
    return MxPolarized3(phi_p, phi_s);
}

// CIE XYZ of the interference spectrum at optical path difference `opd` (metres), Gaussian fits.
fn mx_eval_sensitivity(opd: f32, shift: vec3<f32>) -> vec3<f32> {
    let phase = 2.0 * MX_PI * opd;
    let val = vec3<f32>(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = vec3<f32>(1.6810e+06, 1.7953e+06, 2.2084e+06);
    let vr = vec3<f32>(4.3278e+09, 9.3046e+09, 6.6121e+09);
    var xyz = val * sqrt(2.0 * MX_PI * vr) * cos(pos * phase + shift) * exp(-vr * phase * phase);
    xyz.x += 9.7470e-14 * sqrt(2.0 * MX_PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * phase * phase);
    return xyz / 1.0685e-7;
}

// Thin-film (Airy) Fresnel: a film of index `tf_ior` and thickness `tf_thickness` (nm) over a
// substrate described by `fd` (dielectric and conductor use fd.ior / fd.extinction, the Schlick
// model derives its IOR from F0), in vacuum. Belcour and Barla 2017.
fn mx_fresnel_airy(cos_theta: f32, fd: MxFresnelData) -> vec3<f32> {
    // XYZ to CIE 1931 RGB (neutral E illuminant); columns as in the GLSL mat3 constructor.
    let XYZ_TO_RGB = mat3x3<f32>(
        vec3<f32>(2.3706743, -0.5138850, 0.0052982),
        vec3<f32>(-0.9000405, 1.4253036, -0.0146949),
        vec3<f32>(-0.4706338, 0.0885814, 1.0093968));

    let is_schlick = fd.model == MX_FRESNEL_MODEL_SCHLICK;

    // Assume vacuum on the outside.
    let eta1 = 1.0;
    let eta2 = max(fd.tf_ior, eta1);
    let eta3 = select(fd.ior, mx_f0_to_ior_vec3(fd.f0), is_schlick);
    let kappa3 = select(fd.extinction, vec3<f32>(0.0), is_schlick);
    let cos_theta_t = sqrt(1.0 - (1.0 - mx_square(cos_theta)) * mx_square(eta1 / eta2));

    // First interface.
    var r12 = mx_fresnel_dielectric_polarized(cos_theta, eta2 / eta1);
    if (cos_theta_t <= 0.0) {
        r12 = vec2<f32>(1.0);
    }
    let t121 = vec2<f32>(1.0) - r12;

    // Second interface.
    var r23p: vec3<f32>;
    var r23s: vec3<f32>;
    if (is_schlick) {
        let f = mx_fresnel_hoffman_schlick(cos_theta_t, fd);
        // DEVIATION from MaterialX (which writes 0.5 * f here): F applies equally to both
        // polarizations, as the spec says, so a film of index 1 leaves the substrate's Fresnel
        // unchanged (tests/microfacet.rs checks that limit; MaterialX gives half).
        r23p = f;
        r23s = f;
    } else {
        let r = mx_fresnel_conductor_polarized(cos_theta_t, eta3 / eta2, kappa3 / eta2);
        r23p = r.p;
        r23s = r.s;
    }

    // Phase shift.
    let cos_b = cos(atan(eta2 / eta1));
    let phi21 = vec2<f32>(select(MX_PI, 0.0, cos_theta < cos_b), MX_PI);
    var phi23p: vec3<f32>;
    var phi23s: vec3<f32>;
    if (is_schlick) {
        phi23p = vec3<f32>(select(0.0, MX_PI, eta3.x < eta2), select(0.0, MX_PI, eta3.y < eta2), select(0.0, MX_PI, eta3.z < eta2));
        phi23s = phi23p;
    } else {
        let ph = mx_fresnel_conductor_phase_polarized(cos_theta_t, eta2, eta3, kappa3);
        phi23p = ph.p;
        phi23s = ph.s;
    }
    let r123p = sqrt(max(r12.x * r23p, vec3<f32>(0.0)));
    let r123s = sqrt(max(r12.y * r23s, vec3<f32>(0.0)));

    // Iridescence term.
    var irid = vec3<f32>(0.0);
    var cm: vec3<f32>;
    var sm: vec3<f32>;

    // Optical path difference.
    let dist_meters = fd.tf_thickness * 1.0e-9;
    let opd = 2.0 * eta2 * cos_theta_t * dist_meters;

    // Parallel polarisation, m = 0 (DC term amplitude).
    let rs = (mx_square(t121.x) * r23p) / (vec3<f32>(1.0) - r12.x * r23p);
    irid += r12.x + rs;

    // m > 0 (pairs of diracs).
    cm = rs - t121.x;
    for (var m = 1u; m <= fd.airy_iterations; m++) {
        cm *= r123p;
        sm = 2.0 * mx_eval_sensitivity(f32(m) * opd, f32(m) * (phi23p + vec3<f32>(phi21.x)));
        irid += cm * sm;
    }

    // Perpendicular polarisation, m = 0.
    let rp = (mx_square(t121.y) * r23s) / (vec3<f32>(1.0) - r12.y * r23s);
    irid += r12.y + rp;

    // m > 0.
    cm = rp - t121.y;
    for (var m = 1u; m <= fd.airy_iterations; m++) {
        cm *= r123s;
        sm = 2.0 * mx_eval_sensitivity(f32(m) * opd, f32(m) * (phi23s + vec3<f32>(phi21.y)));
        irid += cm * sm;
    }

    // Average parallel and perpendicular polarisation.
    irid *= 0.5;

    // Back to RGB reflectance.
    return clamp(XYZ_TO_RGB * irid, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn mx_init_fresnel_dielectric(ior: f32, tf_thickness: f32, tf_ior: f32) -> MxFresnelData {
    return MxFresnelData(MX_FRESNEL_MODEL_DIELECTRIC, tf_thickness > 0.0, vec3<f32>(ior), vec3<f32>(0.0),
                         vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, tf_thickness, tf_ior,
                         MX_AIRY_FRESNEL_ITERATIONS);
}

fn mx_init_fresnel_conductor(ior: vec3<f32>, extinction: vec3<f32>, tf_thickness: f32, tf_ior: f32) -> MxFresnelData {
    return MxFresnelData(MX_FRESNEL_MODEL_CONDUCTOR, tf_thickness > 0.0, ior, extinction,
                         vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, tf_thickness, tf_ior,
                         MX_AIRY_FRESNEL_ITERATIONS);
}

fn mx_init_fresnel_schlick(f0: vec3<f32>, f82: vec3<f32>, f90: vec3<f32>, exponent: f32, tf_thickness: f32, tf_ior: f32) -> MxFresnelData {
    return MxFresnelData(MX_FRESNEL_MODEL_SCHLICK, tf_thickness > 0.0, vec3<f32>(0.0), vec3<f32>(0.0),
                         f0, f82, f90, exponent, tf_thickness, tf_ior,
                         MX_AIRY_FRESNEL_ITERATIONS);
}

fn mx_compute_fresnel(cos_theta: f32, fd: MxFresnelData) -> vec3<f32> {
    if (fd.airy) {
        return mx_fresnel_airy(cos_theta, fd);
    } else if (fd.model == MX_FRESNEL_MODEL_DIELECTRIC) {
        return vec3<f32>(mx_fresnel_dielectric(cos_theta, fd.ior.x));
    } else if (fd.model == MX_FRESNEL_MODEL_CONDUCTOR) {
        return mx_fresnel_conductor(cos_theta, fd.ior, fd.extinction);
    }
    return mx_fresnel_hoffman_schlick(cos_theta, fd);
}

// Directional albedo of single-scatter GGX for the Fresnel model in `fd`.
fn mx_ggx_dir_albedo_fd(n_dot_v: f32, alpha: f32, fd: MxFresnelData) -> vec3<f32> {
    if (fd.airy) {
        // Blend between the mirror (alpha = 0) and the rough case, keeping angular colour variation.
        let mirror_dir_albedo = mx_compute_fresnel(n_dot_v, fd);
        let f0 = mx_fresnel_airy(1.0, fd);
        let rough_dir_albedo = mx_ggx_dir_albedo(n_dot_v, alpha, f0, vec3<f32>(1.0));
        return mix(mirror_dir_albedo, rough_dir_albedo, sqrt(alpha));
    } else if (fd.model == MX_FRESNEL_MODEL_DIELECTRIC) {
        return vec3<f32>(mx_ggx_dir_albedo_dielectric(n_dot_v, alpha, fd.ior.x));
    } else if (fd.model == MX_FRESNEL_MODEL_CONDUCTOR) {
        let f0 = mx_fresnel_conductor(1.0, fd.ior, fd.extinction);
        return mx_ggx_dir_albedo(n_dot_v, alpha, f0, vec3<f32>(1.0));
    }
    return mx_ggx_dir_albedo(n_dot_v, alpha, fd.f0, fd.f90);
}

// Cosine-weighted hemispherical average of the Fresnel reflectance. The constant 1/21 is exact
// for a Schlick term with exponent 5 (2 / ((n + 1) (n + 2)) for exponent n), so it is an
// approximation for the dielectric, conductor and airy models.
fn mx_fresnel_average(fd: MxFresnelData) -> vec3<f32> {
    let f0 = mx_compute_fresnel(1.0, fd);
    var f90 = vec3<f32>(1.0);
    if (fd.model == MX_FRESNEL_MODEL_SCHLICK && !fd.airy) {
        f90 = fd.f90;
    }
    if (fd.model == MX_FRESNEL_MODEL_DIELECTRIC && !fd.airy) {
        f90 = vec3<f32>(mx_dielectric_f90(fd.ior.x));
    }
    return f0 + (f90 - f0) * 0.047619047619047616;
}

// Multiple-scattering energy compensation factor (Turquin 2019, eqs. 14 and 16): multiply the
// single-scatter GGX BRDF by this.
fn mx_ggx_energy_compensation(n_dot_v: f32, alpha: f32, fd: MxFresnelData) -> vec3<f32> {
    let fss = mx_fresnel_average(fd);
    let ess = mx_ggx_dir_albedo_scalar(n_dot_v, alpha, 1.0, 1.0);
    return 1.0 + fss * (1.0 - ess) / ess;
}

// ---------------------------------------------------------------------------------------------
// Diffuse.
// ---------------------------------------------------------------------------------------------

// NEW: Lambert BRDF, color / pi.
fn mx_lambert_diffuse(color: vec3<f32>) -> vec3<f32> {
    return color * MX_PI_INV;
}

// Hemispherical albedo of the Fujii Oren-Nayar single-scatter lobe at view cosine `cos_theta`,
// roughness sigma in [0, 1]. NaN at cos_theta = 0.
fn mx_oren_nayar_fujii_diffuse_dir_albedo(cos_theta: f32, roughness: f32) -> f32 {
    let a = 1.0 / (1.0 + MX_FUJII_CONSTANT_1 * roughness);
    let b = roughness * a;
    let si = sqrt(max(0.0, 1.0 - mx_square(cos_theta)));
    let g = si * (acos(clamp(cos_theta, -1.0, 1.0)) - si * cos_theta) +
            2.0 * ((si / cos_theta) * (1.0 - si * si * si) - si) / 3.0;
    return a + (b * g * MX_PI_INV);
}

fn mx_oren_nayar_fujii_diffuse_avg_albedo(roughness: f32) -> f32 {
    let a = 1.0 / (1.0 + MX_FUJII_CONSTANT_1 * roughness);
    return a * (1.0 + MX_FUJII_CONSTANT_2 * roughness);
}

// EON energy-compensated Oren-Nayar (OpenPBR Surface). Returns f * pi: MaterialX multiplies by
// n.l / pi afterwards. `l_dot_v` is the raw l.v (MaterialX's wrapper clamps it to [1e-8, 1],
// which changes s when l.v < 0; this function does not).
fn mx_oren_nayar_compensated_diffuse(n_dot_v: f32, n_dot_l: f32, l_dot_v: f32, roughness: f32, color: vec3<f32>) -> vec3<f32> {
    let s = l_dot_v - n_dot_l * n_dot_v;
    var stinv = s;
    if (s > 0.0) {
        stinv = s / max(n_dot_l, n_dot_v);
    }

    // Single-scatter lobe.
    let a = 1.0 / (1.0 + MX_FUJII_CONSTANT_1 * roughness);
    let lobe_single_scatter = color * a * (1.0 + roughness * stinv);

    // Multi-scatter lobe.
    let dir_albedo_v = mx_oren_nayar_fujii_diffuse_dir_albedo(n_dot_v, roughness);
    let dir_albedo_l = mx_oren_nayar_fujii_diffuse_dir_albedo(n_dot_l, roughness);
    let avg_albedo = mx_oren_nayar_fujii_diffuse_avg_albedo(roughness);
    let color_multi_scatter = mx_square_vec3(color) * avg_albedo /
                              (vec3<f32>(1.0) - color * max(0.0, 1.0 - avg_albedo));
    let lobe_multi_scatter = color_multi_scatter *
                             max(MX_FLOAT_EPS, 1.0 - dir_albedo_v) *
                             max(MX_FLOAT_EPS, 1.0 - dir_albedo_l) /
                             max(MX_FLOAT_EPS, 1.0 - avg_albedo);

    return lobe_single_scatter + lobe_multi_scatter;
}

// Directional albedo of the EON BRDF (analytic, same model).
fn mx_oren_nayar_compensated_diffuse_dir_albedo(cos_theta: f32, roughness: f32, color: vec3<f32>) -> vec3<f32> {
    let dir_albedo = mx_oren_nayar_fujii_diffuse_dir_albedo(cos_theta, roughness);
    let avg_albedo = mx_oren_nayar_fujii_diffuse_avg_albedo(roughness);
    let color_multi_scatter = mx_square_vec3(color) * avg_albedo /
                              (vec3<f32>(1.0) - color * max(0.0, 1.0 - avg_albedo));
    return mix(color_multi_scatter, color, dir_albedo);
}

// ---------------------------------------------------------------------------------------------
// Sheen: Zeltner, Burley and Chiang 2022 (LTC), fits by MaterialX from tizian/ltc-sheen.
// ---------------------------------------------------------------------------------------------
fn mx_cosine_hemisphere_pdf(cos_theta: f32) -> f32 {
    return max(cos_theta, 0.0) * MX_PI_INV;
}

// Orthonormal basis with z = n (Duff et al. 2017); columns are (x, y, n).
fn mx_orthonormal_basis(n: vec3<f32>) -> mat3x3<f32> {
    var sgn = 1.0;
    if (n.z < 0.0) {
        sgn = -1.0;
    }
    let a = -1.0 / (sgn + n.z);
    let b = n.x * n.y * a;
    let x = vec3<f32>(1.0 + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
    let y = vec3<f32>(b, sgn + n.y * n.y * a, -n.y);
    return mat3x3<f32>(x, y, n);
}

// Gaussian fit to the directional albedo of the sheen lobe; x = n.v, y = roughness in [0.01, 1].
fn mx_zeltner_sheen_dir_albedo(x: f32, y: f32) -> f32 {
    let s = y * (0.0206607 + 1.58491 * y) / (0.0379424 + y * (1.32227 + y));
    let m = y * (-0.193854 + y * (-1.14885 + y * (1.7932 - 0.95943 * y * y))) / (0.046391 + y);
    let o = y * (0.000654023 + (-0.0207818 + 0.119681 * y) * y) / (1.26264 + y * (-1.92021 + y));
    return exp(-0.5 * mx_square((x - m) / s)) / (s * 2.5066282746310002) + o;
}

fn mx_zeltner_sheen_ltc_a_inv(x: f32, y: f32) -> f32 {
    return (2.58126 * x + 0.813703 * y) * y / (1.0 + 0.310327 * x * x + 2.60994 * x * y);
}

fn mx_zeltner_sheen_ltc_b_inv(x: f32, y: f32) -> f32 {
    return sqrt(1.0 - x) * (y - 1.0) * y * y * y / (0.0000254053 + 1.71228 * x - 1.71506 * x * y + 1.34174 * y * y);
}

// Basis (x, y, n) with x the unit projection of v onto the tangent plane. v and n are unit.
fn mx_orthonormal_basis_ltc(v: vec3<f32>, n: vec3<f32>, n_dot_v: f32) -> mat3x3<f32> {
    var x = v - n * n_dot_v;
    let len_sqr = dot(x, x);
    if (len_sqr > 0.0) {
        x *= inverseSqrt(len_sqr);
        let y = cross(n, x);
        return mat3x3<f32>(x, y, n);
    }
    // v == n: any orthonormal basis will do.
    return mx_orthonormal_basis(n);
}

// Cosine-weighted LTC lobe, a pdf over l (integrates to 1 over the hemisphere). Multiply by the
// directional albedo (mx_zeltner_sheen_dir_albedo) and the colour yourself. `roughness` must be
// clamped to [0.01, 1] by the caller (as MaterialX's sheen_bsdf does). Not reciprocal.
fn mx_zeltner_sheen_brdf(l: vec3<f32>, v: vec3<f32>, n: vec3<f32>, n_dot_v: f32, roughness: f32) -> f32 {
    let to_ltc = transpose(mx_orthonormal_basis_ltc(v, n, n_dot_v));
    let w = to_ltc * l;

    let a_inv = mx_zeltner_sheen_ltc_a_inv(n_dot_v, roughness);
    let b_inv = mx_zeltner_sheen_ltc_b_inv(n_dot_v, roughness);

    // Transform w to the original configuration (clamped cosine).
    let wo = vec3<f32>(a_inv * w.x + b_inv * w.z, a_inv * w.y, w.z);
    let len_sqr = dot(wo, wo);

    return mx_cosine_hemisphere_pdf(wo.z) * mx_square(a_inv / len_sqr);
}
