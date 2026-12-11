//! `shaders::pbr::BRDF` on the GPU: every function against the Rust mirror in
//! `shaders::pbr::brdf`, over a deterministic grid that includes grazing angles, the roughness
//! clamp boundary, dielectric and metal `f0`, and anisotropic inputs.

use conformance::*;
use glam::Vec3;
use shaders::pbr::{BRDF, brdf};

/// Output slots per case, each a vec4f; the layout is in `shader()` and `CHECKS`.
const SLOTS: usize = 8;

const DIFFUSE: Vec3 = Vec3::new(0.8, 0.5, 0.2);
const INTENSITY: f32 = 1.3;
const ANISOTROPY: f32 = 0.6;

#[derive(Clone, Copy)]
struct Case {
    n_dot_v: f32,
    n_dot_l: f32,
    n_dot_h: f32,
    l_dot_h: f32,
    perceptual: f32,
    f0: Vec3,
    t_dot_h: f32,
    b_dot_h: f32,
    t_dot_v: f32,
    b_dot_v: f32,
    t_dot_l: f32,
    b_dot_l: f32,
    at: f32,
    ab: f32,
}

fn cases() -> Vec<Case> {
    // Cosines: grazing (1e-4 is the caller clamp for n.v; n.l goes to exactly 0 too), mid, normal.
    let cos_v = [0.0001f64, 0.01, 0.1, 0.3, 0.6, 0.9, 1.0];
    let cos_l = [0.0f64, 0.0001, 0.01, 0.1, 0.3, 0.6, 0.9, 1.0];
    let phis = [0.0f64, 0.6, 1.5, 2.4, std::f64::consts::PI];
    // Perceptual roughness: 0 and 0.088 (below the clamp), the clamp 0.089, just above, mid, 1.
    let perceptuals = [0.0f32, 0.088, 0.089, 0.09, 0.3, 0.6, 1.0];
    let f0s = [
        Vec3::splat(0.04),
        Vec3::new(1.0, 0.71, 0.29),    // gold-like metal
        Vec3::new(0.56, 0.57, 0.58),   // iron-like metal
        Vec3::new(0.0, 0.02, 0.9),     // out of the typical range, exercises f90 saturate
    ];
    let mut v = Vec::new();
    for &cv in &cos_v {
        let sv = (1.0 - cv * cv).sqrt();
        let vv = [sv, 0.0, cv];
        for &cl in &cos_l {
            let sl = (1.0 - cl * cl).max(0.0).sqrt();
            for &phi in &phis {
                let l = [sl * phi.cos(), sl * phi.sin(), cl];
                let h = [vv[0] + l[0], vv[1] + l[1], vv[2] + l[2]];
                let len = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
                let h = [h[0] / len, h[1] / len, h[2] / len];
                let l_dot_h = (l[0] * h[0] + l[1] * h[1] + l[2] * h[2]).clamp(0.0, 1.0);
                for &p in &perceptuals {
                    for &f0 in &f0s {
                        let alpha = brdf::perceptual_roughness_to_roughness(p);
                        let ab = alpha * alpha;
                        // mix(ab, 1, anisotropy^2), as in Bevy's specular_anisotropy.
                        let at = ab * (1.0 - ANISOTROPY * ANISOTROPY) + ANISOTROPY * ANISOTROPY;
                        v.push(Case {
                            n_dot_v: cv as f32,
                            n_dot_l: cl as f32,
                            n_dot_h: h[2].clamp(0.0, 1.0) as f32,
                            l_dot_h: l_dot_h as f32,
                            perceptual: p,
                            f0,
                            t_dot_h: h[0] as f32,
                            b_dot_h: h[1] as f32,
                            t_dot_v: vv[0] as f32,
                            b_dot_v: vv[1] as f32,
                            t_dot_l: l[0] as f32,
                            b_dot_l: l[1] as f32,
                            at,
                            ab,
                        });
                    }
                }
            }
        }
    }
    v
}

fn pack(c: &Case) -> [[f32; 4]; 4] {
    [
        [c.n_dot_v, c.n_dot_l, c.n_dot_h, c.l_dot_h],
        [c.perceptual, c.t_dot_h, c.b_dot_h, c.t_dot_v],
        [c.f0.x, c.f0.y, c.f0.z, c.b_dot_v],
        [c.t_dot_l, c.b_dot_l, c.at, c.ab],
    ]
}

fn shader() -> String {
    let mut s = String::from(
        "@group(1) @binding(0) var<storage, read> inputs: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> out: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let a = inputs[i * 4u + 0u];
    let b = inputs[i * 4u + 1u];
    let c = inputs[i * 4u + 2u];
    let d = inputs[i * 4u + 3u];
    let n_dot_v = a.x; let n_dot_l = a.y; let n_dot_h = a.z; let l_dot_h = a.w;
    let perceptual = b.x; let t_dot_h = b.y; let b_dot_h = b.z; let t_dot_v = b.w;
    let f0 = c.xyz; let b_dot_v = c.w;
    let t_dot_l = d.x; let b_dot_l = d.y; let at = d.z; let ab = d.w;
    let diffuse_color = vec3<f32>(0.8, 0.5, 0.2);

    let alpha = perceptual_roughness_to_roughness(perceptual);
    let dd = d_ggx(alpha, n_dot_h);
    let vv = v_smith_ggx_correlated(alpha, n_dot_v, n_dot_l);
    let fr = fresnel(f0, l_dot_h);
    let ab2 = f_ab(perceptual, n_dot_v);
    let o = i * 8u;
    out[o + 0u] = vec4f(dd, vv, f_schlick(f0.x, 1.0, l_dot_h), fd_burley(alpha, n_dot_v, n_dot_l, l_dot_h));
    out[o + 1u] = vec4f(fr, alpha);
    out[o + 2u] = vec4f(f_schlick_vec(f0, 0.9, l_dot_h), d_ggx_anisotropic(at, ab, n_dot_h, t_dot_h, b_dot_h));
    out[o + 3u] = vec4f(ab2, v_ggx_anisotropic(at, ab, n_dot_l, n_dot_v, b_dot_v, t_dot_v, t_dot_l, b_dot_l), 0.0);
    out[o + 4u] = vec4f(env_brdf_approx(f0, ab2), 0.0);
    out[o + 5u] = vec4f(specular_multiscatter(dd, vv, fr, f0, ab2, 1.3), 0.0);
    let split = brdf_direct(n_dot_v, n_dot_l, n_dot_h, l_dot_h, perceptual, f0, diffuse_color);
    out[o + 6u] = vec4f(split.diffuse, 0.0);
    out[o + 7u] = vec4f(split.specular, 0.0);
}
",
    );
    s.push_str(BRDF);
    s
}

/// The mirror's results in the same slot layout: 8 slots x 4 floats.
fn cpu(c: &Case) -> [[f32; 4]; SLOTS] {
    let alpha = brdf::perceptual_roughness_to_roughness(c.perceptual);
    let d = brdf::d_ggx(alpha, c.n_dot_h);
    let v = brdf::v_smith_ggx_correlated(alpha, c.n_dot_v, c.n_dot_l);
    let fr = brdf::fresnel(c.f0, c.l_dot_h);
    let ab2 = brdf::f_ab(c.perceptual, c.n_dot_v);
    let fsv = brdf::f_schlick_vec(c.f0, 0.9, c.l_dot_h);
    let env = brdf::env_brdf_approx(c.f0, ab2);
    let ms = brdf::specular_multiscatter(d, v, fr, c.f0, ab2, INTENSITY);
    let split = brdf::brdf_direct(c.n_dot_v, c.n_dot_l, c.n_dot_h, c.l_dot_h, c.perceptual, c.f0, DIFFUSE);
    let da = brdf::d_ggx_anisotropic(c.at, c.ab, c.n_dot_h, c.t_dot_h, c.b_dot_h);
    let va = brdf::v_ggx_anisotropic(c.at, c.ab, c.n_dot_l, c.n_dot_v, c.b_dot_v, c.t_dot_v, c.t_dot_l, c.b_dot_l);
    let a4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
    [
        [d, v, brdf::f_schlick(c.f0.x, 1.0, c.l_dot_h), brdf::fd_burley(alpha, c.n_dot_v, c.n_dot_l, c.l_dot_h)],
        a4(fr, alpha),
        a4(fsv, da),
        [ab2.x, ab2.y, va, 0.0],
        a4(env, 0.0),
        a4(ms, 0.0),
        a4(split.diffuse, 0.0),
        a4(split.specular, 0.0),
    ]
}

/// (slot, first component, component count, name) of each compared result.
const CHECKS: [(usize, usize, usize, &str); 14] = [
    (0, 0, 1, "d_ggx"),
    (0, 1, 1, "v_smith_ggx_correlated"),
    (0, 2, 1, "f_schlick"),
    (0, 3, 1, "fd_burley"),
    (1, 0, 3, "fresnel"),
    (1, 3, 1, "perceptual_roughness_to_roughness"),
    (2, 0, 3, "f_schlick_vec"),
    (2, 3, 1, "d_ggx_anisotropic"),
    (3, 0, 2, "f_ab"),
    (3, 2, 1, "v_ggx_anisotropic"),
    (4, 0, 3, "env_brdf_approx"),
    (5, 0, 3, "specular_multiscatter"),
    (6, 0, 3, "brdf_direct.diffuse"),
    (7, 0, 3, "brdf_direct.specular"),
];

/// Relative error bound per function, in the order of `CHECKS`, for the metric
/// `|gpu - cpu| / max(|cpu|, 1e-6)`. Measured on Metal (M3 Max), 7840 cases: arithmetic and
/// `pow`/`sqrt` functions 1.5e-7 to 4.8e-7 (2 to 7 ulp); `f_ab` 2.3e-6 (`exp2` of a large
/// argument, then a cancelling `-1.04 a + 1.04 a + ..` sum); `d_ggx` 1.8e-5 and the specular
/// results built on it 1.8e-5. The last group is not transcendental noise: `1 - n.h^2` cancels
/// near n.h = 1 (condition about 1/(1 - n.h^2) = 500 at the worst case, alpha = 0.0079), the
/// GPU fuses the multiply-add and the CPU does not, and `k * k` doubles the relative error.
/// Bounds are 2 to 3x the measurement: 1e-6 for the well-conditioned terms (about 8 ulp, a
/// shading error 4 orders below one 8-bit step), 1e-5 for `f_ab`, 5e-5 for the D-based terms.
const TOLERANCE: [f64; 14] = [
    5e-5, // d_ggx
    5e-7, // v_smith_ggx_correlated
    5e-7, // f_schlick
    1e-6, // fd_burley
    5e-7, // fresnel
    0.0,  // perceptual_roughness_to_roughness: exact (clamp and multiply)
    5e-7, // f_schlick_vec
    1e-6, // d_ggx_anisotropic
    1e-5, // f_ab
    5e-7, // v_ggx_anisotropic
    1e-6, // env_brdf_approx
    5e-5, // specular_multiscatter
    1e-6, // brdf_direct.diffuse
    5e-5, // brdf_direct.specular
];

#[test]
fn brdf_matches_the_cpu_mirror() {
    let device = device();
    let cases = cases();
    let n = cases.len();
    let data: Vec<[f32; 4]> = cases.iter().flat_map(pack).collect();
    let groups = n.div_ceil(64);
    // The grid size is not a multiple of 64; pad inputs with the last case so every thread reads
    // valid memory, and ignore the padded outputs.
    let mut padded = data.clone();
    while padded.len() < groups * 64 * 4 {
        padded.extend_from_slice(&data[data.len() - 4..]);
    }
    let out_words = groups * 64 * SLOTS * 4;
    let words = compute(&device, &shader(), &[Input::Storage(bytemuck::cast_slice(&padded))], out_words, groups as u32).unwrap();
    assert!(device.take_errors().is_empty());
    let gpu: &[f32] = bytemuck::cast_slice(&words);

    // Metric: |g - e| / max(|e|, 1e-6). Also tracked: max ulp error where |e| >= 1e-6, and
    // bit-exact counts.
    let mut worst_rel = [0.0f64; CHECKS.len()];
    let mut worst_ulp = [0.0f64; CHECKS.len()];
    let mut exact = [0usize; CHECKS.len()];
    let mut total = [0usize; CHECKS.len()];
    let mut at = [0usize; CHECKS.len()];
    for (i, c) in cases.iter().enumerate() {
        let expect = cpu(c);
        for (k, &(slot, first, count, name)) in CHECKS.iter().enumerate() {
            for j in first..first + count {
                let g = gpu[(i * SLOTS + slot) * 4 + j];
                let e = expect[slot][j];
                // n.v = n.l = 0 (division by zero) is not in the grid, so everything is finite.
                assert!(e.is_finite() && g.is_finite(), "{name} case {i}: gpu {g} cpu {e}");
                let abs = (g as f64 - e as f64).abs();
                let rel = abs / (e.abs() as f64).max(1e-6);
                if rel > worst_rel[k] {
                    worst_rel[k] = rel;
                    at[k] = i;
                }
                if e.abs() >= 1e-6 {
                    worst_ulp[k] = worst_ulp[k].max(abs / ulp(e));
                }
                total[k] += 1;
                exact[k] += (g.to_bits() == e.to_bits()) as usize;
            }
        }
    }
    println!("backend {:?}, {n} cases", device.caps().adapter.backend);
    println!("{:<36} {:>10} {:>10} {:>12}", "function", "max rel", "max ulp", "bit-exact");
    for (k, &(_, _, _, name)) in CHECKS.iter().enumerate() {
        println!("{name:<36} {:>10.3e} {:>10.1} {:>7}/{}", worst_rel[k], worst_ulp[k], exact[k], total[k]);
        println!("    worst at {:?}", pack(&cases[at[k]]));
    }
    for (k, &(_, _, _, name)) in CHECKS.iter().enumerate() {
        assert!(worst_rel[k] <= TOLERANCE[k], "{name}: max relative error {:e} > {:e}", worst_rel[k], TOLERANCE[k]);
    }
}
