//! `shaders::atmosphere` on the GPU against its Rust mirror, over deterministic pseudo-random
//! inputs: Earth, and atmospheres with random radii, scale heights, coefficients and phase
//! asymmetry (planets from 0.1 to 3 Earth radii, shells from 0.2 % to 5 % of the radius, some terms
//! switched off, some planets airless). Viewers are on the ground, in the atmosphere and in orbit;
//! rays go up, along the horizon and into the ground.
//!
//! One table drives both sides: the WGSL that writes each output and the order the CPU lists them
//! in are checked against each other by count and name, and the packed inputs are the struct's own
//! `as_f32s`.

use conformance::*;
use glam::{Vec2, Vec3};
use shaders::atmosphere::*;
use shaders::compose::{Library, Link, link};

const CASES_PER_ATMOSPHERE: usize = 3000;
/// `|gpu - cpu| <= REL * |cpu| + ABS`.
const REL: f64 = 1e-4;
const ABS: f64 = 1e-6;
/// The bound's REL for outputs that integrate exponential densities along a ray (optical depth,
/// transmittance, multiple scattering). Measured worst: Earth 0.55e-4, random atmospheres
/// 1.24e-4. The reason is conditioning, not a difference in the maths: f32 gives an altitude along
/// a ray to about 1e-7 of the ray's starting altitude (the numerator of `local_altitude` cancels
/// as the ray descends), and an exponential profile turns that into a relative error of
/// 1e-7 * h0 / H in its density, which is 1e-5 to 1e-4 where the random atmospheres' scale
/// height H is a percent of the shell. 3e-4 is 2.4 times the worst measured value.
const REL_INTEGRAL: f64 = 3e-4;
const OD_STEPS: u32 = 24;
const SUN_STEPS: u32 = 12;
const MS_DIRS: u32 = 4;
const MS_STEPS: u32 = 6;
const MS_SUN_STEPS: u32 = 8;
const MS_RES: Vec2 = Vec2::new(32.0, 32.0);
const SKY_RES: Vec2 = Vec2::new(400.0, 200.0);

struct Case {
    atm: Atmosphere,
    r: f32,
    mu: f32,
    t: f32,
    cos_theta: f32,
    uv: Vec2,
    view_zenith: f32,
    azimuth: f32,
    mu_sun: f32,
    /// Direction for `multiscattering_dir`, from (zenith, azimuth).
    ray_dir: Vec3,
    /// r clamped into the atmosphere, for the functions that require it.
    r_in: f32,
}

/// Floats per case after the 24 of the atmosphere.
const EXTRA: usize = 12;

fn pack(c: &Case) -> Vec<f32> {
    let mut v = c.atm.to_gpu().as_f32s().to_vec();
    v.extend_from_slice(&[c.r, c.mu, c.t, c.cos_theta, c.uv.x, c.uv.y, c.view_zenith, c.azimuth, c.mu_sun, c.ray_dir.x, c.ray_dir.y, c.ray_dir.z]);
    assert_eq!(v.len(), 24 + EXTRA);
    v
}

fn random_atmosphere(rng: &mut Rng) -> Atmosphere {
    let u = |rng: &mut Rng, lo: f64, hi: f64| (lo + (hi - lo) * rng.unit()) as f32;
    let log = |rng: &mut Rng, lo: f64, hi: f64| (lo.ln() + (hi.ln() - lo.ln()) * rng.unit()).exp() as f32;
    let bottom = log(rng, 6.4e5, 1.9e7);
    if rng.below(12) == 0 {
        return Atmosphere::none(bottom);
    }
    let thickness = bottom * log(rng, 0.002, 0.05);
    let mut a = Atmosphere::none(bottom);
    a.top_radius = bottom + thickness;
    a.ground_albedo = Vec3::new(u(rng, 0.0, 1.0), u(rng, 0.0, 1.0), u(rng, 0.0, 1.0));
    // A term: scale height a fraction of the shell, zenith optical depth 0.01 .. 3 per channel;
    // coefficient = od / scale height. One in five terms is off (scale height or width 0).
    let coef = |rng: &mut Rng, h: f32| Vec3::new(log(rng, 0.01, 3.0), log(rng, 0.01, 3.0), log(rng, 0.01, 3.0)) / h;
    a.rayleigh_scale_height = if rng.below(5) == 0 { 0.0 } else { thickness * log(rng, 0.03, 0.5) };
    a.rayleigh_scattering = coef(rng, a.rayleigh_scale_height.max(1.0));
    a.mie_scale_height = if rng.below(5) == 0 { 0.0 } else { thickness * log(rng, 0.01, 0.3) };
    let mie_ext = coef(rng, a.mie_scale_height.max(1.0));
    let ssa = u(rng, 0.3, 1.0);
    a.mie_scattering = mie_ext * ssa;
    a.mie_absorption = mie_ext * (1.0 - ssa);
    a.mie_asymmetry = u(rng, -0.9, 0.95);
    a.absorber_width = if rng.below(5) == 0 { 0.0 } else { thickness * u(rng, 0.05, 0.6) };
    a.absorber_center = thickness * u(rng, 0.0, 0.8);
    a.absorber_absorption = coef(rng, a.absorber_width.max(1.0)) * 2.0;
    a
}

fn cases_for(atm: &Atmosphere, rng: &mut Rng, n: usize) -> Vec<Case> {
    let u = |rng: &mut Rng, lo: f64, hi: f64| (lo + (hi - lo) * rng.unit()) as f32;
    let thickness = atm.top_radius - atm.bottom_radius;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        // Where the viewer is: ground, within the shell (denser near the ground), orbit.
        let r = match rng.below(10) {
            0 => atm.bottom_radius,
            1..=6 => atm.bottom_radius + thickness * (rng.unit().powi(2) as f32),
            7 => atm.top_radius,
            _ => atm.top_radius + thickness * u(rng, 0.0, 30.0),
        };
        // Direction: uniform in mu, with 15 % near the horizon of the viewer (+- 1e-2 around the
        // horizon cosine, never exactly on it: the ground-hit predicate flips there).
        let horizon_cos = -(1.0 - (atm.bottom_radius / r).powi(2)).max(0.0).sqrt();
        let mu = if rng.below(100) < 15 { (horizon_cos + u(rng, -0.01, 0.01)).clamp(-1.0, 1.0) } else { u(rng, -1.0, 1.0) };
        let r_in = r.clamp(atm.bottom_radius, atm.top_radius);
        let zenith = u(rng, 0.0, std::f64::consts::PI);
        let azimuth = u(rng, -std::f64::consts::PI, std::f64::consts::PI);
        out.push(Case {
            atm: *atm,
            r,
            mu,
            t: u(rng, 0.0, 2.0 * thickness as f64 + 1.0),
            cos_theta: u(rng, -1.0, 1.0),
            uv: Vec2::new(rng.unit() as f32, rng.unit() as f32),
            view_zenith: zenith,
            azimuth,
            mu_sun: u(rng, -1.0, 1.0),
            ray_dir: zenith_azimuth_to_dir(zenith, azimuth),
            r_in,
        });
    }
    out
}

/// (name, number of floats, WGSL expression of that type). The locals `atm`, `r`, `mu`, `t`,
/// `cos_theta`, `uv`, `view_zenith`, `azimuth`, `mu_sun`, `ray_dir`, `r_in`, `h` (r - bottom),
/// `seg`, `ms` and `psi` are defined by the prelude.
const OUTPUTS: &[(&str, usize, &str)] = &[
    ("rayleigh_density", 1, "rayleigh_density(atm, h)"),
    ("mie_density", 1, "mie_density(atm, h)"),
    ("absorber_density", 1, "absorber_density(atm, h)"),
    ("scattering_at", 3, "scattering_at(atm, h)"),
    ("absorption_at", 3, "absorption_at(atm, h)"),
    ("extinction_at", 3, "extinction_at(atm, h)"),
    ("scattering_phase_at", 3, "scattering_phase_at(atm, h, cos_theta)"),
    ("rayleigh_phase", 1, "rayleigh_phase(cos_theta)"),
    ("mie_phase", 1, "mie_phase(atm.mie_asymmetry, cos_theta)"),
    ("ray_sphere_intersect_top", 2, "ray_sphere_intersect(r, mu, atm.top_radius)"),
    ("distance_to_top", 1, "distance_to_top_atmosphere_boundary(atm, r_in, mu)"),
    ("distance_to_bottom", 1, "distance_to_bottom_atmosphere_boundary(atm, r_in, mu)"),
    ("ray_intersects_ground", 1, "select(0.0, 1.0, ray_intersects_ground(atm, r, mu))"),
    ("max_atmosphere_distance", 1, "max_atmosphere_distance(atm, r_in, mu)"),
    ("ray_segment", 2, "vec2f(seg.start, seg.end)"),
    ("local_radius", 1, "local_radius(r, mu, t)"),
    ("local_altitude", 1, "local_altitude(atm, r_in, mu, t)"),
    ("ray_optical_depth", 3, "ray_optical_depth(atm, r, mu, OD_STEPS)"),
    ("transmittance_to_top", 3, "transmittance_to_top(atm, r, mu, OD_STEPS)"),
    ("sun_transmittance", 3, "sun_transmittance(atm, r_in, mu, SUN_STEPS)"),
    ("transmittance_lut_uv", 2, "transmittance_lut_uv(atm, r, mu)"),
    ("transmittance_lut_r_mu", 2, "transmittance_lut_r_mu(atm, uv)"),
    ("multiscattering_lut_uv", 2, "multiscattering_lut_uv(atm, r_in, mu_sun, MS_RES)"),
    ("multiscattering_lut_r_mu", 2, "multiscattering_lut_r_mu(atm, uv, MS_RES)"),
    ("horizon_zenith", 1, "horizon_zenith(atm, r)"),
    ("sky_view_lut_uv", 2, "sky_view_lut_uv(atm, r, view_zenith, azimuth, SKY_RES)"),
    ("sky_view_lut_zenith_azimuth", 2, "sky_view_lut_zenith_azimuth(atm, r, uv, SKY_RES)"),
    ("zenith_azimuth_to_dir", 3, "zenith_azimuth_to_dir(view_zenith, azimuth)"),
    ("dir_to_zenith_azimuth", 2, "dir_to_zenith_azimuth(ray_dir)"),
    ("multiscattering_dir.l_2", 3, "ms.l_2"),
    ("multiscattering_dir.f_ms", 3, "ms.f_ms"),
    ("multiscattering_psi", 3, "psi"),
    ("s2_sequence_uv_to_sphere", 3, "uv_to_sphere(s2_sequence(u32(abs(mu_sun) * 100.0)))"),
];

fn out_floats() -> usize {
    OUTPUTS.iter().map(|o| o.1).sum()
}

fn root() -> String {
    let mut s = format!(
        "import shaders::atmosphere::{{Atmosphere, rayleigh_density, mie_density, absorber_density, scattering_at, absorption_at, extinction_at,
    scattering_phase_at, rayleigh_phase, mie_phase, ray_sphere_intersect, distance_to_top_atmosphere_boundary,
    distance_to_bottom_atmosphere_boundary, ray_intersects_ground, max_atmosphere_distance, ray_segment, local_radius, local_altitude,
    ray_optical_depth, transmittance_to_top, sun_transmittance, transmittance_lut_uv, transmittance_lut_r_mu,
    multiscattering_lut_uv, multiscattering_lut_r_mu, horizon_zenith, sky_view_lut_uv, sky_view_lut_zenith_azimuth,
    zenith_azimuth_to_dir, dir_to_zenith_azimuth, multiscattering_dir, multiscattering_psi, s2_sequence, uv_to_sphere}};

const OD_STEPS = {OD_STEPS}u;
const SUN_STEPS = {SUN_STEPS}u;
const MS_DIRS = {MS_DIRS}u;
const MS_STEPS = {MS_STEPS}u;
const MS_SUN_STEPS = {MS_SUN_STEPS}u;
const MS_RES = vec2f({:.1}, {:.1});
const SKY_RES = vec2f({:.1}, {:.1});

@group(1) @binding(0) var<storage, read> inputs: array<f32>;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let i = g.x;
    let b = i * {}u;
    let atm = Atmosphere(
        vec3f(inputs[b + 0u], inputs[b + 1u], inputs[b + 2u]), inputs[b + 3u],
        vec3f(inputs[b + 4u], inputs[b + 5u], inputs[b + 6u]), inputs[b + 7u],
        vec3f(inputs[b + 8u], inputs[b + 9u], inputs[b + 10u]), inputs[b + 11u],
        vec3f(inputs[b + 12u], inputs[b + 13u], inputs[b + 14u]), inputs[b + 15u],
        vec3f(inputs[b + 16u], inputs[b + 17u], inputs[b + 18u]), inputs[b + 19u],
        inputs[b + 20u], inputs[b + 21u], 0.0, 0.0);
    let r = inputs[b + 24u];
    let mu = inputs[b + 25u];
    let t = inputs[b + 26u];
    let cos_theta = inputs[b + 27u];
    let uv = vec2f(inputs[b + 28u], inputs[b + 29u]);
    let view_zenith = inputs[b + 30u];
    let azimuth = inputs[b + 31u];
    let mu_sun = inputs[b + 32u];
    let ray_dir = vec3f(inputs[b + 33u], inputs[b + 34u], inputs[b + 35u]);
    let r_in = clamp(r, atm.bottom_radius, atm.top_radius);
    let h = r - atm.bottom_radius;
    let seg = ray_segment(atm, r, mu);
    let light_dir = vec3f(0.0, mu_sun, -sqrt(max(1.0 - mu_sun * mu_sun, 0.0)));
    let ms = multiscattering_dir(atm, r_in, light_dir, ray_dir, MS_STEPS, MS_SUN_STEPS);
    let psi = multiscattering_psi(atm, r_in, mu_sun, MS_DIRS, MS_STEPS, MS_SUN_STEPS);
    let o = i * {}u;
",
        MS_RES.x,
        MS_RES.y,
        SKY_RES.x,
        SKY_RES.y,
        24 + EXTRA,
        out_floats()
    );
    let mut k = 0;
    for (name, n, expr) in OUTPUTS {
        s.push_str(&format!("    // {name}\n"));
        if *n == 1 {
            s.push_str(&format!("    out[o + {k}u] = {expr};\n"));
        } else {
            s.push_str(&format!("    {{ let v = {expr};"));
            for (j, c) in ["x", "y", "z"].iter().take(*n).enumerate() {
                s.push_str(&format!(" out[o + {}u] = v.{c};", k + j));
            }
            s.push_str(" }\n");
        }
        k += n;
    }
    s.push_str("}\n");
    s
}

/// The CPU values in `OUTPUTS` order.
fn cpu(c: &Case) -> Vec<f32> {
    let a = &c.atm;
    let h = c.r - a.bottom_radius;
    let seg = ray_segment(a, c.r, c.mu);
    let light_dir = Vec3::new(0.0, c.mu_sun, -(1.0 - c.mu_sun * c.mu_sun).max(0.0).sqrt());
    let ms = multiscattering_dir(a, c.r_in, light_dir, c.ray_dir, MS_STEPS, MS_SUN_STEPS);
    let psi = multiscattering_psi(a, c.r_in, c.mu_sun, MS_DIRS, MS_STEPS, MS_SUN_STEPS);
    let mut v: Vec<f32> = Vec::new();
    let mut push = |x: &[f32]| v.extend_from_slice(x);
    push(&[rayleigh_density(a, h), mie_density(a, h), absorber_density(a, h)]);
    push(&scattering_at(a, h).to_array());
    push(&absorption_at(a, h).to_array());
    push(&extinction_at(a, h).to_array());
    push(&scattering_phase_at(a, h, c.cos_theta).to_array());
    push(&[rayleigh_phase(c.cos_theta), mie_phase(a.mie_asymmetry, c.cos_theta)]);
    push(&ray_sphere_intersect(c.r, c.mu, a.top_radius).to_array());
    push(&[distance_to_top_atmosphere_boundary(a, c.r_in, c.mu), distance_to_bottom_atmosphere_boundary(a, c.r_in, c.mu)]);
    push(&[ray_intersects_ground(a, c.r, c.mu) as u32 as f32, max_atmosphere_distance(a, c.r_in, c.mu)]);
    push(&[seg.start, seg.end, local_radius(c.r, c.mu, c.t), local_altitude(a, c.r_in, c.mu, c.t)]);
    push(&ray_optical_depth(a, c.r, c.mu, OD_STEPS).to_array());
    push(&transmittance_to_top(a, c.r, c.mu, OD_STEPS).to_array());
    push(&sun_transmittance(a, c.r_in, c.mu, SUN_STEPS).to_array());
    push(&transmittance_lut_uv(a, c.r, c.mu).to_array());
    push(&transmittance_lut_r_mu(a, c.uv).to_array());
    push(&multiscattering_lut_uv(a, c.r_in, c.mu_sun, MS_RES).to_array());
    push(&multiscattering_lut_r_mu(a, c.uv, MS_RES).to_array());
    push(&[horizon_zenith(a, c.r)]);
    push(&sky_view_lut_uv(a, c.r, c.view_zenith, c.azimuth, SKY_RES).to_array());
    push(&sky_view_lut_zenith_azimuth(a, c.r, c.uv, SKY_RES).to_array());
    push(&zenith_azimuth_to_dir(c.view_zenith, c.azimuth).to_array());
    push(&dir_to_zenith_azimuth(c.ray_dir).to_array());
    push(&ms.l_2.to_array());
    push(&ms.f_ms.to_array());
    push(&psi.to_array());
    push(&uv_to_sphere(s2_sequence((c.mu_sun.abs() * 100.0) as u32)).to_array());
    assert_eq!(v.len(), out_floats());
    v
}

/// The bound for output `name` at CPU value `e`. Transmittance-like outputs (exp of a sum) have an
/// error of the optical depth times the relative error of the depth, so they get `1 - ln(e)` times
/// the relative bound (compared in log space, in effect).
fn bound(name: &str, e: f64) -> f64 {
    let integral = name.contains("transmittance") || name.contains("optical_depth") || name.contains("multiscattering_dir") || name.contains("multiscattering_psi");
    let rel = if integral { REL_INTEGRAL } else { REL };
    let amp = if name.contains("transmittance") && e > 0.0 && e < 1.0 { 1.0 - e.ln() } else { 1.0 };
    rel * amp * e.abs() + ABS
}

fn run(label: &str, cases: &[Case], device: &gpu::Device, summary: &mut Vec<(String, f64, usize)>) {
    let n = cases.len();
    let stride = 24 + EXTRA;
    let mut data: Vec<f32> = cases.iter().flat_map(pack).collect();
    let groups = n.div_ceil(64);
    let last = data[data.len() - stride..].to_vec();
    while data.len() < groups * 64 * stride {
        data.extend_from_slice(&last);
    }
    let words = compute(device, &root_linked(), &[Input::Storage(bytemuck::cast_slice(&data))], groups * 64 * out_floats(), groups as u32).unwrap();
    assert!(device.take_errors().is_empty());
    let gpu: &[f32] = bytemuck::cast_slice(&words);
    let mut worst = vec![(0.0f64, usize::MAX); OUTPUTS.len()];
    let mut failures = Vec::new();
    let mut nonfinite = 0;
    for (i, c) in cases.iter().enumerate() {
        let e = cpu(c);
        let mut k = 0;
        for (oi, (name, count, _)) in OUTPUTS.iter().enumerate() {
            for j in 0..*count {
                let (gv, ev) = (gpu[i * out_floats() + k + j], e[k + j]);
                if !gv.is_finite() || !ev.is_finite() {
                    nonfinite += 1;
                    failures.push(format!("{label} case {i} {name}[{j}]: non-finite (gpu {gv}, cpu {ev})"));
                    continue;
                }
                let ratio = (gv as f64 - ev as f64).abs() / bound(name, ev as f64);
                if ratio > worst[oi].0 {
                    worst[oi] = (ratio, i);
                }
            }
            k += count;
        }
    }
    println!("{label}: {n} cases; worst |gpu - cpu| / bound per output (bound = {REL:e} |cpu| + {ABS:e}; {REL_INTEGRAL:e} for the integrals):");
    for (oi, (name, _, _)) in OUTPUTS.iter().enumerate() {
        let (ratio, at) = worst[oi];
        println!("  {name:<30} {ratio:>8.3}");
        summary.push((format!("{label}/{name}"), ratio, at));
        if ratio > 1.0 {
            let c = &cases[at];
            let k: usize = OUTPUTS[..oi].iter().map(|o| o.1).sum();
            failures.push(format!(
                "{label} {name}: worst case {at} is {ratio:.2}x the bound\n  r {} mu {} t {} cos {} uv {:?} zenith {} az {} mu_sun {}\n  atmosphere {:?}\n  cpu {:?}\n  gpu {:?}",
                c.r,
                c.mu,
                c.t,
                c.cos_theta,
                c.uv,
                c.view_zenith,
                c.azimuth,
                c.mu_sun,
                c.atm,
                &cpu(c)[k..k + OUTPUTS[oi].1],
                &gpu[at * out_floats() + k..at * out_floats() + k + OUTPUTS[oi].1]
            ));
        }
    }
    assert_eq!(nonfinite, 0, "{}", failures.join("\n"));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn root_linked() -> String {
    let mut library = Library::standard();
    library.add("app::conformance", root());
    link(&library, &Link::new("app::conformance")).unwrap_or_else(|e| panic!("{e:?}")).wgsl
}

#[test]
fn linked_atmosphere_matches_the_cpu_mirror() {
    let device = device();
    println!("backend {:?} ({})", device.caps().adapter.backend, device.caps().adapter.name);
    let mut summary = Vec::new();
    let mut rng = Rng(0x9E3779B97F4A7C15);
    run("earth", &cases_for(&Atmosphere::earth(), &mut rng, CASES_PER_ATMOSPHERE), &device, &mut summary);
    // 60 random atmospheres, 50 cases each, in one dispatch.
    let mut random = Vec::new();
    for _ in 0..60 {
        let a = random_atmosphere(&mut rng);
        random.extend(cases_for(&a, &mut rng, 50));
    }
    run("random", &random, &device, &mut summary);
    run("mars", &cases_for(&Atmosphere::mars(), &mut rng, 1000), &device, &mut summary);
    let worst = summary.iter().cloned().fold(("".to_string(), 0.0, 0), |a, b| if b.1 > a.1 { b } else { a });
    println!("worst of all: {} at {:.3}x the bound", worst.0, worst.1);
}
