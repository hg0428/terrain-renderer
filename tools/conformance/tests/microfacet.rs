//! `shaders::pbr::MICROFACET` on the GPU: every ported function against the Rust mirror in
//! `shaders::pbr::microfacet`, over deterministic pseudo-random inputs that include grazing
//! angles, the roughness clamp boundary, total internal reflection, dielectric / conductor /
//! Schlick Fresnel with and without a thin film, and anisotropic alpha.
//!
//! One table drives both sides: each row gives the WGSL expression and the mirror closure of one
//! function, so the output slots cannot drift apart.

use conformance::*;
use glam::{Vec2, Vec3};
use shaders::compose::{Library, Link, link};
use shaders::pbr::MICROFACET;
use shaders::pbr::microfacet::*;

const CASES: usize = 8192;

#[derive(Clone, Copy)]
struct Case {
    cv: f32,
    cl: f32,
    ldotv: f32,
    alpha: f32,
    rough: f32,
    aniso: f32,
    ior: f32,
    expo: f32,
    f0: Vec3,
    thick: f32,
    f90: Vec3,
    tfior: f32,
    f82: Vec3,
    cf: f32,
    n: Vec3,
    opd: f32,
    k: Vec3,
    rough2: f32,
    h: Vec3,
    alpha_y: f32,
    l: Vec3,
    v: Vec3,
}

impl Case {
    fn fd_d(&self) -> MxFresnelData {
        mx_init_fresnel_dielectric(self.ior.max(1.0), self.thick, self.tfior)
    }
    fn fd_c(&self) -> MxFresnelData {
        mx_init_fresnel_conductor(self.n, self.k, self.thick, self.tfior)
    }
    fn fd_s(&self) -> MxFresnelData {
        mx_init_fresnel_schlick(self.f0, self.f82, self.f90, self.expo, self.thick, self.tfior)
    }
    fn alpha2(&self) -> Vec2 {
        Vec2::new(self.alpha, self.alpha_y)
    }
    /// Zeltner roughness: clamped to [0.01, 1] by the caller, as MaterialX's sheen_bsdf does.
    fn rz(&self) -> f32 {
        self.rough.clamp(0.01, 1.0)
    }
}

fn unit_vec(r: &mut Rng) -> Vec3 {
    loop {
        let v = r.vec(1.0);
        let l = v.length();
        if l > 0.1 && l <= 1.0 {
            return (v / l).as_vec3();
        }
    }
}

fn cases() -> Vec<Case> {
    let mut r = Rng(0x9E3779B97F4A7C15);
    let u = |lo: f64, hi: f64, r: &mut Rng| (lo + (hi - lo) * r.unit()) as f32;
    let mut v = Vec::new();
    for i in 0..CASES {
        // Cosines in [0.01, 1]; every 8th case is grazing or normal.
        let (cv, cl) = match i % 8 {
            0 => (0.01, u(0.01, 1.0, &mut r)),
            1 => (1.0, u(0.01, 1.0, &mut r)),
            2 => (u(0.01, 1.0, &mut r), 0.01),
            _ => (u(0.01, 1.0, &mut r), u(0.01, 1.0, &mut r)),
        };
        let phi = u(0.0, 2.0 * std::f64::consts::PI, &mut r);
        let (sv, sl) = ((1.0 - cv * cv).max(0.0).sqrt(), (1.0 - cl * cl).max(0.0).sqrt());
        let vv = Vec3::new(sv, 0.0, cv);
        let ll = Vec3::new(sl * phi.cos(), sl * phi.sin(), cl);
        // alpha: the clamp boundary 1e-8 is exercised by the helpers via `rough`; alpha itself in [0.005, 1].
        let rough = if i % 16 == 0 { 0.0 } else { u(0.0, 1.0, &mut r) };
        let alpha = (u(0.0, 1.0, &mut r).powi(2)).clamp(0.005, 1.0);
        let h = {
            let mut h = unit_vec(&mut r);
            h.z = h.z.abs().max(0.05);
            h.normalize()
        };
        v.push(Case {
            cv,
            cl,
            ldotv: vv.dot(ll),
            alpha,
            rough,
            aniso: if i % 4 == 0 { u(-0.5, 0.0, &mut r) } else { u(0.0, 1.2, &mut r) },
            ior: u(0.7, 3.0, &mut r),
            expo: u(1.0, 8.0, &mut r),
            f0: Vec3::new(u(0.0, 1.0, &mut r), u(0.0, 1.0, &mut r), u(0.0, 1.0, &mut r)),
            thick: if i % 3 == 0 { 0.0 } else { u(20.0, 800.0, &mut r) },
            f90: Vec3::new(u(0.5, 1.0, &mut r), u(0.5, 1.0, &mut r), u(0.5, 1.0, &mut r)),
            tfior: u(1.1, 2.5, &mut r),
            f82: Vec3::new(u(0.5, 1.0, &mut r), u(0.5, 1.0, &mut r), u(0.5, 1.0, &mut r)),
            cf: if i % 10 == 0 { 1.0 } else { u(0.005, 1.0, &mut r) },
            n: Vec3::new(u(0.1, 3.0, &mut r), u(0.1, 3.0, &mut r), u(0.1, 3.0, &mut r)),
            opd: u(1e-8, 1.5e-6, &mut r),
            k: Vec3::new(u(0.0, 4.0, &mut r), u(0.0, 4.0, &mut r), u(0.0, 4.0, &mut r)),
            rough2: if i % 5 == 0 { -1.0 } else { u(0.0, 1.0, &mut r) },
            h,
            alpha_y: (u(0.0, 1.0, &mut r).powi(2)).clamp(0.005, 1.0),
            l: ll,
            v: vv,
        });
    }
    v
}

fn pack(c: &Case) -> [[f32; 4]; 10] {
    let w = |a: Vec3, b: f32| [a.x, a.y, a.z, b];
    [
        [c.cv, c.cl, c.ldotv, c.alpha],
        [c.rough, c.aniso, c.ior, c.expo],
        w(c.f0, c.thick),
        w(c.f90, c.tfior),
        w(c.f82, c.cf),
        w(c.n, c.opd),
        w(c.k, c.rough2),
        w(c.h, c.alpha_y),
        w(c.l, 0.0),
        w(c.v, 0.0),
    ]
}

/// How a result is compared: relative `|g - e| / max(|e|, 1e-6)`, or absolute.
#[derive(Clone, Copy)]
enum Metric {
    Rel,
    Abs,
}

type Cpu = Box<dyn Fn(&Case) -> [f32; 4]>;

struct Item {
    name: &'static str,
    /// WGSL expression (f32, vec2f, vec3f or vec4f) given by `comps`.
    wgsl: &'static str,
    comps: usize,
    cpu: Cpu,
    metric: Metric,
}

fn a4(v: Vec3, w: f32) -> [f32; 4] {
    [v.x, v.y, v.z, w]
}

fn items() -> Vec<Item> {
    use Metric::*;
    let it = |name, wgsl, comps, metric, cpu: Cpu| Item { name, wgsl, comps, cpu, metric };
    vec![
        // Schlick family and powers.
        it("mx_pow5", "mx_pow5(cv)", 1, Rel, Box::new(|c| [mx_pow5(c.cv), 0.0, 0.0, 0.0])),
        it("mx_pow6", "mx_pow6(cv)", 1, Rel, Box::new(|c| [mx_pow6(c.cv), 0.0, 0.0, 0.0])),
        it("mx_fresnel_schlick", "mx_fresnel_schlick(cf, f0.x)", 1, Rel, Box::new(|c| [mx_fresnel_schlick(c.cf, c.f0.x), 0.0, 0.0, 0.0])),
        it("mx_fresnel_schlick_vec3", "mx_fresnel_schlick_vec3(cf, f0)", 3, Rel, Box::new(|c| a4(mx_fresnel_schlick_vec3(c.cf, c.f0), 0.0))),
        it("mx_fresnel_schlick_f90", "mx_fresnel_schlick_f90(cf, f0.x, f90.x)", 1, Rel, Box::new(|c| [mx_fresnel_schlick_f90(c.cf, c.f0.x, c.f90.x), 0.0, 0.0, 0.0])),
        it("mx_fresnel_schlick_vec3_f90", "mx_fresnel_schlick_vec3_f90(cf, f0, f90)", 3, Rel, Box::new(|c| a4(mx_fresnel_schlick_vec3_f90(c.cf, c.f0, c.f90), 0.0))),
        it("mx_fresnel_schlick_exp", "mx_fresnel_schlick_exp(cf, f0.x, f90.x, expo)", 1, Rel, Box::new(|c| [mx_fresnel_schlick_exp(c.cf, c.f0.x, c.f90.x, c.expo), 0.0, 0.0, 0.0])),
        it("mx_fresnel_schlick_vec3_exp", "mx_fresnel_schlick_vec3_exp(cf, f0, f90, expo)", 3, Rel, Box::new(|c| a4(mx_fresnel_schlick_vec3_exp(c.cf, c.f0, c.f90, c.expo), 0.0))),
        // GGX.
        it("mx_roughness_anisotropy", "mx_roughness_anisotropy(rough, aniso)", 2, Rel, Box::new(|c| {
            let r = mx_roughness_anisotropy(c.rough, c.aniso);
            [r.x, r.y, 0.0, 0.0]
        })),
        it("mx_roughness_dual", "mx_roughness_dual(vec2f(rough, rough2))", 2, Rel, Box::new(|c| {
            let r = mx_roughness_dual(Vec2::new(c.rough, c.rough2));
            [r.x, r.y, 0.0, 0.0]
        })),
        it("mx_average_alpha", "mx_average_alpha(vec2f(alpha, alpha_y))", 1, Rel, Box::new(|c| [mx_average_alpha(c.alpha2()), 0.0, 0.0, 0.0])),
        it("mx_ggx_ndf", "mx_ggx_ndf(hh, vec2f(alpha, alpha_y))", 1, Rel, Box::new(|c| [mx_ggx_ndf(c.h, c.alpha2()), 0.0, 0.0, 0.0])),
        it("mx_ggx_smith_g1", "mx_ggx_smith_g1(cv, alpha)", 1, Rel, Box::new(|c| [mx_ggx_smith_g1(c.cv, c.alpha), 0.0, 0.0, 0.0])),
        it("mx_ggx_smith_g2", "mx_ggx_smith_g2(cl, cv, alpha)", 1, Rel, Box::new(|c| [mx_ggx_smith_g2(c.cl, c.cv, c.alpha), 0.0, 0.0, 0.0])),
        // Directional albedo and compensation.
        it("mx_ggx_dir_albedo_ab", "mx_ggx_dir_albedo_ab(cv, alpha)", 2, Abs, Box::new(|c| {
            let r = mx_ggx_dir_albedo_ab(c.cv, c.alpha);
            [r.x, r.y, 0.0, 0.0]
        })),
        it("mx_ggx_dir_albedo_analytic", "mx_ggx_dir_albedo_analytic(cv, alpha, f0, f90)", 3, Abs, Box::new(|c| a4(mx_ggx_dir_albedo_analytic(c.cv, c.alpha, c.f0, c.f90), 0.0))),
        it("mx_ggx_dir_albedo", "mx_ggx_dir_albedo(cv, alpha, f0, f90)", 3, Abs, Box::new(|c| a4(mx_ggx_dir_albedo(c.cv, c.alpha, c.f0, c.f90), 0.0))),
        it("mx_ggx_dir_albedo_scalar", "mx_ggx_dir_albedo_scalar(cv, alpha, f0.x, f90.x)", 1, Abs, Box::new(|c| [mx_ggx_dir_albedo_scalar(c.cv, c.alpha, c.f0.x, c.f90.x), 0.0, 0.0, 0.0])),
        // IOR conversions.
        it("mx_ior_to_f0", "mx_ior_to_f0(ior)", 1, Rel, Box::new(|c| [mx_ior_to_f0(c.ior), 0.0, 0.0, 0.0])),
        it("mx_f0_to_ior", "mx_f0_to_ior(f0.x)", 1, Rel, Box::new(|c| [mx_f0_to_ior(c.f0.x), 0.0, 0.0, 0.0])),
        it("mx_f0_to_ior_vec3", "mx_f0_to_ior_vec3(f0)", 3, Rel, Box::new(|c| a4(mx_f0_to_ior_vec3(c.f0), 0.0))),
        // Physical Fresnel.
        it("mx_fresnel_hoffman_schlick", "mx_fresnel_hoffman_schlick(cf, fd_s)", 3, Abs, Box::new(|c| a4(mx_fresnel_hoffman_schlick(c.cf, &c.fd_s()), 0.0))),
        it("mx_fresnel_dielectric", "mx_fresnel_dielectric(cf, ior)", 1, Abs, Box::new(|c| [mx_fresnel_dielectric(c.cf, c.ior), 0.0, 0.0, 0.0])),
        it("mx_fresnel_dielectric_polarized", "mx_fresnel_dielectric_polarized(cf, ior)", 2, Abs, Box::new(|c| {
            let r = mx_fresnel_dielectric_polarized(c.cf, c.ior);
            [r.x, r.y, 0.0, 0.0]
        })),
        it("mx_fresnel_conductor_polarized.p", "mx_fresnel_conductor_polarized(cf, nn, kk).p", 3, Abs, Box::new(|c| a4(mx_fresnel_conductor_polarized(c.cf, c.n, c.k).p, 0.0))),
        it("mx_fresnel_conductor_polarized.s", "mx_fresnel_conductor_polarized(cf, nn, kk).s", 3, Abs, Box::new(|c| a4(mx_fresnel_conductor_polarized(c.cf, c.n, c.k).s, 0.0))),
        it("mx_fresnel_conductor", "mx_fresnel_conductor(cf, nn, kk)", 3, Abs, Box::new(|c| a4(mx_fresnel_conductor(c.cf, c.n, c.k), 0.0))),
        it("mx_fresnel_conductor_phase_polarized.p", "mx_fresnel_conductor_phase_polarized(cf, 1.3, nn, kk).p", 3, Abs, Box::new(|c| a4(mx_fresnel_conductor_phase_polarized(c.cf, 1.3, c.n, c.k).p, 0.0))),
        it("mx_fresnel_conductor_phase_polarized.s", "mx_fresnel_conductor_phase_polarized(cf, 1.3, nn, kk).s", 3, Abs, Box::new(|c| a4(mx_fresnel_conductor_phase_polarized(c.cf, 1.3, c.n, c.k).s, 0.0))),
        it("mx_eval_sensitivity", "mx_eval_sensitivity(opd, f0 * 6.0)", 3, Abs, Box::new(|c| a4(mx_eval_sensitivity(c.opd, c.f0 * 6.0), 0.0))),
        // Fresnel dispatch, airy, albedo and compensation over the three models (thick > 0 means airy).
        it("mx_compute_fresnel(dielectric)", "mx_compute_fresnel(cf, fd_d)", 3, Abs, Box::new(|c| a4(mx_compute_fresnel(c.cf, &c.fd_d()), 0.0))),
        it("mx_compute_fresnel(conductor)", "mx_compute_fresnel(cf, fd_c)", 3, Abs, Box::new(|c| a4(mx_compute_fresnel(c.cf, &c.fd_c()), 0.0))),
        it("mx_compute_fresnel(schlick)", "mx_compute_fresnel(cf, fd_s)", 3, Abs, Box::new(|c| a4(mx_compute_fresnel(c.cf, &c.fd_s()), 0.0))),
        it("mx_fresnel_airy(dielectric)", "mx_fresnel_airy(cf, fd_d)", 3, Abs, Box::new(|c| a4(mx_fresnel_airy(c.cf, &c.fd_d()), 0.0))),
        it("mx_fresnel_airy(conductor)", "mx_fresnel_airy(cf, fd_c)", 3, Abs, Box::new(|c| a4(mx_fresnel_airy(c.cf, &c.fd_c()), 0.0))),
        it("mx_fresnel_airy(schlick)", "mx_fresnel_airy(cf, fd_s)", 3, Abs, Box::new(|c| a4(mx_fresnel_airy(c.cf, &c.fd_s()), 0.0))),
        it("mx_ggx_dir_albedo_fd(dielectric)", "mx_ggx_dir_albedo_fd(cv, alpha, fd_d)", 3, Abs, Box::new(|c| a4(mx_ggx_dir_albedo_fd(c.cv, c.alpha, &c.fd_d()), 0.0))),
        it("mx_ggx_dir_albedo_fd(conductor)", "mx_ggx_dir_albedo_fd(cv, alpha, fd_c)", 3, Abs, Box::new(|c| a4(mx_ggx_dir_albedo_fd(c.cv, c.alpha, &c.fd_c()), 0.0))),
        it("mx_ggx_dir_albedo_fd(schlick)", "mx_ggx_dir_albedo_fd(cv, alpha, fd_s)", 3, Abs, Box::new(|c| a4(mx_ggx_dir_albedo_fd(c.cv, c.alpha, &c.fd_s()), 0.0))),
        it("mx_fresnel_average(dielectric)", "mx_fresnel_average(fd_d)", 3, Abs, Box::new(|c| a4(mx_fresnel_average(&c.fd_d()), 0.0))),
        it("mx_fresnel_average(conductor)", "mx_fresnel_average(fd_c)", 3, Abs, Box::new(|c| a4(mx_fresnel_average(&c.fd_c()), 0.0))),
        it("mx_fresnel_average(schlick)", "mx_fresnel_average(fd_s)", 3, Abs, Box::new(|c| a4(mx_fresnel_average(&c.fd_s()), 0.0))),
        it("mx_ggx_energy_compensation(dielectric)", "mx_ggx_energy_compensation(cv, alpha, fd_d)", 3, Rel, Box::new(|c| a4(mx_ggx_energy_compensation(c.cv, c.alpha, &c.fd_d()), 0.0))),
        it("mx_ggx_energy_compensation(conductor)", "mx_ggx_energy_compensation(cv, alpha, fd_c)", 3, Rel, Box::new(|c| a4(mx_ggx_energy_compensation(c.cv, c.alpha, &c.fd_c()), 0.0))),
        it("mx_ggx_energy_compensation(schlick)", "mx_ggx_energy_compensation(cv, alpha, fd_s)", 3, Rel, Box::new(|c| a4(mx_ggx_energy_compensation(c.cv, c.alpha, &c.fd_s()), 0.0))),
        // Diffuse.
        it("mx_lambert_diffuse", "mx_lambert_diffuse(f0)", 3, Rel, Box::new(|c| a4(mx_lambert_diffuse(c.f0), 0.0))),
        it("mx_oren_nayar_fujii_diffuse_dir_albedo", "mx_oren_nayar_fujii_diffuse_dir_albedo(cv, rough)", 1, Abs, Box::new(|c| [mx_oren_nayar_fujii_diffuse_dir_albedo(c.cv, c.rough), 0.0, 0.0, 0.0])),
        it("mx_oren_nayar_fujii_diffuse_avg_albedo", "mx_oren_nayar_fujii_diffuse_avg_albedo(rough)", 1, Rel, Box::new(|c| [mx_oren_nayar_fujii_diffuse_avg_albedo(c.rough), 0.0, 0.0, 0.0])),
        it("mx_oren_nayar_compensated_diffuse", "mx_oren_nayar_compensated_diffuse(cv, cl, ldotv, rough, f0)", 3, Rel, Box::new(|c| a4(mx_oren_nayar_compensated_diffuse(c.cv, c.cl, c.ldotv, c.rough, c.f0), 0.0))),
        it("mx_oren_nayar_compensated_diffuse_dir_albedo", "mx_oren_nayar_compensated_diffuse_dir_albedo(cv, rough, f0)", 3, Rel, Box::new(|c| a4(mx_oren_nayar_compensated_diffuse_dir_albedo(c.cv, c.rough, c.f0), 0.0))),
        // Sheen.
        it("mx_cosine_hemisphere_pdf", "mx_cosine_hemisphere_pdf(cf - 0.3)", 1, Rel, Box::new(|c| [mx_cosine_hemisphere_pdf(c.cf - 0.3), 0.0, 0.0, 0.0])),
        it("mx_orthonormal_basis.x", "mx_orthonormal_basis(hh)[0]", 3, Abs, Box::new(|c| a4(mx_orthonormal_basis(c.h).x_axis, 0.0))),
        it("mx_orthonormal_basis.y", "mx_orthonormal_basis(hh)[1]", 3, Abs, Box::new(|c| a4(mx_orthonormal_basis(c.h).y_axis, 0.0))),
        it("mx_zeltner_sheen_dir_albedo", "mx_zeltner_sheen_dir_albedo(cv, rz)", 1, Abs, Box::new(|c| [mx_zeltner_sheen_dir_albedo(c.cv, c.rz()), 0.0, 0.0, 0.0])),
        it("mx_zeltner_sheen_ltc_a_inv", "mx_zeltner_sheen_ltc_a_inv(cv, rz)", 1, Rel, Box::new(|c| [mx_zeltner_sheen_ltc_a_inv(c.cv, c.rz()), 0.0, 0.0, 0.0])),
        it("mx_zeltner_sheen_ltc_b_inv", "mx_zeltner_sheen_ltc_b_inv(cv, rz)", 1, Rel, Box::new(|c| [mx_zeltner_sheen_ltc_b_inv(c.cv, c.rz()), 0.0, 0.0, 0.0])),
        it("mx_orthonormal_basis_ltc.x", "mx_orthonormal_basis_ltc(vv, vec3f(0.0, 0.0, 1.0), cv)[0]", 3, Abs, Box::new(|c| a4(mx_orthonormal_basis_ltc(c.v, Vec3::Z, c.cv).x_axis, 0.0))),
        it("mx_orthonormal_basis_ltc.y", "mx_orthonormal_basis_ltc(vv, vec3f(0.0, 0.0, 1.0), cv)[1]", 3, Abs, Box::new(|c| a4(mx_orthonormal_basis_ltc(c.v, Vec3::Z, c.cv).y_axis, 0.0))),
        it("mx_zeltner_sheen_brdf", "mx_zeltner_sheen_brdf(ll, vv, vec3f(0.0, 0.0, 1.0), cv, rz)", 1, Rel, Box::new(|c| [mx_zeltner_sheen_brdf(c.l, c.v, Vec3::Z, c.cv, c.rz()), 0.0, 0.0, 0.0])),
    ]
}

/// The compute entry point only (no library text); `concatenated` appends `MICROFACET` to it,
/// `linked` imports what it uses through the WESL linker.
fn body(items: &[Item]) -> String {
    let mut s = String::from(
        "@group(1) @binding(0) var<storage, read> inputs: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> out: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let a = inputs[i * 10u + 0u];
    let b = inputs[i * 10u + 1u];
    let c = inputs[i * 10u + 2u];
    let d = inputs[i * 10u + 3u];
    let e = inputs[i * 10u + 4u];
    let f = inputs[i * 10u + 5u];
    let kg = inputs[i * 10u + 6u];
    let hg = inputs[i * 10u + 7u];
    let lg = inputs[i * 10u + 8u];
    let vg = inputs[i * 10u + 9u];
    let cv = a.x; let cl = a.y; let ldotv = a.z; let alpha = a.w;
    let rough = b.x; let aniso = b.y; let ior = b.z; let expo = b.w;
    let f0 = c.xyz; let thick = c.w;
    let f90 = d.xyz; let tfior = d.w;
    let f82 = e.xyz; let cf = e.w;
    let nn = f.xyz; let opd = f.w;
    let kk = kg.xyz; let rough2 = kg.w;
    let hh = hg.xyz; let alpha_y = hg.w;
    let ll = lg.xyz;
    let vv = vg.xyz;
    let rz = clamp(rough, 0.01, 1.0);
    let fd_d = mx_init_fresnel_dielectric(max(ior, 1.0), thick, tfior);
    let fd_c = mx_init_fresnel_conductor(nn, kk, thick, tfior);
    let fd_s = mx_init_fresnel_schlick(f0, f82, f90, expo, thick, tfior);
    let o = i * ",
    );
    s.push_str(&format!("{}u;\n", items.len()));
    for (k, item) in items.iter().enumerate() {
        let v = match item.comps {
            1 => format!("vec4f({}, 0.0, 0.0, 0.0)", item.wgsl),
            2 => format!("vec4f({}, 0.0, 0.0)", item.wgsl),
            3 => format!("vec4f({}, 0.0)", item.wgsl),
            _ => item.wgsl.to_string(),
        };
        s.push_str(&format!("    out[o + {k}u] = {v};\n"));
    }
    s.push_str("}\n");
    s
}

fn concatenated(items: &[Item]) -> String {
    format!("{}{MICROFACET}", body(items))
}

/// The same entry point linked by `shaders::compose` with `import shaders::pbr::microfacet::{..}`
/// for every `mx_` function it calls: the path the renderer uses, with WESL's renaming.
fn linked(items: &[Item]) -> String {
    let b = body(items);
    let mut names: Vec<&str> = b.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|t| t.starts_with("mx_") && MICROFACET.contains(&format!("fn {t}("))).collect();
    names.sort();
    names.dedup();
    let imports: String = names.iter().map(|n| format!("import shaders::pbr::microfacet::{n};\n")).collect();
    let mut library = Library::standard();
    library.add("app::conformance", format!("{imports}{b}"));
    let out = link(&library, &Link::new("app::conformance")).unwrap_or_else(|e| panic!("{e:?}"));
    out.wgsl
}

/// Error bound per function, in the function's own metric (`Rel`: `|gpu - cpu| / max(|cpu|, 1e-6)`;
/// `Abs`: `|gpu - cpu|`, used for results in [0, 1] that cancel to zero, where a relative error
/// is meaningless). Measured on Metal (Apple M3 Max, checked with `system_profiler`), 8192 cases; each bound is 2 to 3 times the
/// measured maximum, rounded up. Groups and their causes:
///
/// - Exact class (bound 3e-7 to 1e-6, measured <= 2.6e-7 or bit-exact): `+ - * /`, `sqrt`, small
///   polynomials. The GPU may fuse multiply-adds, which the CPU does not (<= 2 ulp).
/// - `pow` / `exp` / `cos` (2e-6 to 1e-5): the Schlick exponent form (9 ulp), the GGX NDF (13 ulp:
///   `1 - cos^2` cancellation plus squares), `mx_eval_sensitivity` (absolute 2e-6, the `cos` arguments reach
///   tens of radians, where WGSL only guarantees accuracy on [-pi, pi]).
/// - Cancellation (3e-5 to 1e-4): the exact Fresnel (conductor `t1 - t2` near grazing, 2.8e-5 to 3.6e-5),
///   `mx_f0_to_ior` (`1 - sqrt(f0)` with f0 up to 0.99, condition about 200; relative 1.4e-5).
/// - Thin film (abs 3e-5 to 3e-4 on a [0, 1] colour): `atan2` and `cos` of phases built from
///   cancelling terms. The raw phase functions are the worst (4.3e-3 rad parallel, 4.7e-4 rad
///   perpendicular, absolute): for a nearly lossless conductor the parallel phase jumps by pi
///   across the film-substrate Brewster angle (MaterialX spec, "Second Interface Phase"), so
///   the phase is ill-conditioned next to it. That is the likely cause (the worst case has
///   k = 7e-4 in one channel); it was not isolated further. The error at the colour is
///   what is bounded, and it is below one 8-bit step (3.9e-3) by a factor of 10 or more.
///
/// Only the raw phase (an intermediate) exceeds one 8-bit display step (3.9e-3).
fn tolerances() -> Vec<(&'static str, f64)> {
    vec![
        ("mx_pow5", 3e-7),
        ("mx_pow6", 3e-7),
        ("mx_fresnel_schlick", 3e-7),
        ("mx_fresnel_schlick_vec3", 3e-7),
        ("mx_fresnel_schlick_f90", 5e-7),
        ("mx_fresnel_schlick_vec3_f90", 6e-7),
        ("mx_fresnel_schlick_exp", 2e-6),
        ("mx_fresnel_schlick_vec3_exp", 2e-6),
        ("mx_roughness_anisotropy", 5e-7),
        ("mx_roughness_dual", 3e-7),
        ("mx_average_alpha", 3e-7),
        ("mx_ggx_ndf", 2e-6),
        ("mx_ggx_smith_g1", 6e-7),
        ("mx_ggx_smith_g2", 6e-7),
        ("mx_ggx_dir_albedo_ab", 3e-6),
        ("mx_ggx_dir_albedo_analytic", 2e-6),
        ("mx_ggx_dir_albedo", 2e-6),
        ("mx_ggx_dir_albedo_scalar", 2e-6),
        ("mx_ior_to_f0", 8e-7),
        ("mx_f0_to_ior", 4e-5),
        ("mx_f0_to_ior_vec3", 4e-5),
        ("mx_fresnel_hoffman_schlick", 5e-7),
        ("mx_fresnel_dielectric", 1e-5),
        ("mx_fresnel_dielectric_polarized", 1e-5),
        ("mx_fresnel_conductor_polarized.p", 1e-4),
        ("mx_fresnel_conductor_polarized.s", 6e-5),
        ("mx_fresnel_conductor", 8e-5),
        ("mx_fresnel_conductor_phase_polarized.p", 1.2e-2),
        ("mx_fresnel_conductor_phase_polarized.s", 1.5e-3),
        ("mx_eval_sensitivity", 6e-6),
        ("mx_compute_fresnel(dielectric)", 3e-4),
        ("mx_compute_fresnel(conductor)", 1.2e-4),
        ("mx_compute_fresnel(schlick)", 3e-5),
        ("mx_fresnel_airy(dielectric)", 3e-4),
        ("mx_fresnel_airy(conductor)", 1.2e-4),
        ("mx_fresnel_airy(schlick)", 7e-5),
        ("mx_ggx_dir_albedo_fd(dielectric)", 3.3e-4),
        ("mx_ggx_dir_albedo_fd(conductor)", 6e-5),
        ("mx_ggx_dir_albedo_fd(schlick)", 2.2e-5),
        ("mx_fresnel_average(dielectric)", 2.5e-5),
        ("mx_fresnel_average(conductor)", 5e-6),
        ("mx_fresnel_average(schlick)", 3e-6),
        ("mx_ggx_energy_compensation(dielectric)", 2e-5),
        ("mx_ggx_energy_compensation(conductor)", 4e-6),
        ("mx_ggx_energy_compensation(schlick)", 2.5e-6),
        ("mx_lambert_diffuse", 3e-7),
        ("mx_oren_nayar_fujii_diffuse_dir_albedo", 4e-6),
        ("mx_oren_nayar_fujii_diffuse_avg_albedo", 6e-7),
        ("mx_oren_nayar_compensated_diffuse", 2e-5),
        ("mx_oren_nayar_compensated_diffuse_dir_albedo", 4e-6),
        ("mx_cosine_hemisphere_pdf", 3e-7),
        ("mx_orthonormal_basis.x", 3e-7),
        ("mx_orthonormal_basis.y", 3e-7),
        ("mx_zeltner_sheen_dir_albedo", 1.5e-6),
        ("mx_zeltner_sheen_ltc_a_inv", 6e-7),
        ("mx_zeltner_sheen_ltc_b_inv", 1e-6),
        ("mx_orthonormal_basis_ltc.x", 4e-7),
        ("mx_orthonormal_basis_ltc.y", 4e-7),
        ("mx_zeltner_sheen_brdf", 4e-6),
    ]
}

#[test]
fn microfacet_matches_the_cpu_mirror() {
    check("concatenated", concatenated);
}

/// The same comparison through the WESL linker (imports, renaming, dead-code stripping), so the
/// linked WGSL is known to validate and to compute the same values.
#[test]
fn linked_microfacet_matches_the_cpu_mirror() {
    check("linked", linked);
}

fn check(label: &str, source: fn(&[Item]) -> String) {
    let device = device();
    let cases = cases();
    let items = items();
    let n = cases.len();
    let data: Vec<[f32; 4]> = cases.iter().flat_map(pack).collect();
    let groups = n.div_ceil(64);
    let mut padded = data.clone();
    while padded.len() < groups * 64 * 10 {
        padded.extend_from_slice(&data[data.len() - 10..]);
    }
    let slots = items.len();
    let out_words = groups * 64 * slots * 4;
    let words = compute(&device, &source(&items), &[Input::Storage(bytemuck::cast_slice(&padded))], out_words, groups as u32).unwrap();
    assert!(device.take_errors().is_empty());
    let gpu: &[f32] = bytemuck::cast_slice(&words);

    let overrides = tolerances();
    let mut failures = Vec::new();
    println!("{label}: backend {:?} ({}), {n} cases", device.caps().adapter.backend, device.caps().adapter.name);
    println!("{:<46} {:>11} {:>10} {:>9} {:>12}", "function", "max error", "max ulp", "bound", "bit-exact");
    for (k, item) in items.iter().enumerate() {
        let (mut worst, mut worst_ulp, mut exact, mut total, mut at) = (0.0f64, 0.0f64, 0usize, 0usize, 0usize);
        let mut nonfinite = 0usize;
        for (i, c) in cases.iter().enumerate() {
            let expect = (item.cpu)(c);
            for j in 0..item.comps {
                let g = gpu[(i * slots + k) * 4 + j];
                let e = expect[j];
                if !(g.is_finite() && e.is_finite()) {
                    nonfinite += 1;
                    continue;
                }
                let abs = (g as f64 - e as f64).abs();
                let err = match item.metric {
                    Metric::Rel => abs / (e.abs() as f64).max(1e-6),
                    Metric::Abs => abs,
                };
                if err > worst {
                    worst = err;
                    at = i;
                }
                if e.abs() >= 1e-6 {
                    worst_ulp = worst_ulp.max(abs / ulp(e));
                }
                total += 1;
                exact += (g.to_bits() == e.to_bits()) as usize;
            }
        }
        let bound = overrides.iter().find(|(name, _)| *name == item.name).map(|&(_, t)| t).unwrap_or_else(|| panic!("no tolerance for {}", item.name));
        println!("{:<46} {:>11.3e} {:>10.1} {:>9.1e} {:>7}/{}", item.name, worst, worst_ulp, bound, exact, total);
        if nonfinite > 0 {
            failures.push(format!("{}: {nonfinite} non-finite results (gpu or cpu)", item.name));
        }
        if worst > bound {
            failures.push(format!("{}: max error {worst:e} > {bound:e}, worst case {at}: {:?}", item.name, pack(&cases[at])));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
