//! Catches a tilted-grain mixture whose samples were rejected below the geometric
//! normal (energy `layered_pdf` still claims) and a non-finite `layered_sample`
//! leak, by a white-furnace Monte Carlo of `layered_reflection / layered_pdf`
//! against an independent spherical quadrature of `layered_reflection`.
//!
//! The estimator does not read `LayeredScatter::weight`. Rejected samples stay in
//! the mean as zeros. The bound is six standard errors of that iid estimator plus
//! the fine/coarse quadrature gap, and it has to be tight enough to see a few
//! percent of energy.

use conformance::*;
use glam::{Vec3, Vec4};
use shaders::compose::{Library, Link, link};
use shaders::surface::{EnvLayer, SurfaceSample, profile};

const FINE: u32 = 480;
const COARSE: u32 = 240;
const N_MC: usize = 65536;
/// Six standard errors. The estimator is an average of iid samples; this is the
/// interval the mean has to land in, not a tolerance scaled by the shader weight.
const SIGMA: f64 = 6.0;
const PDF_REL: f32 = 1e-3;

struct Case {
    name: &'static str,
    s: SurfaceSample,
    v: Vec3,
    /// White-furnace proof. The NaN probe only checks that rejection stays finite.
    furnace: bool,
    /// Unit Lambert: the quadrature itself must come back near 1.
    white_lambert: bool,
    grazing: bool,
}

fn view_at(n_dot_v: f32) -> Vec3 {
    let z = n_dot_v.clamp(0.0, 1.0);
    Vec3::new((1.0 - z * z).sqrt(), 0.0, z)
}

fn tilt(from_z_deg: f32, azimuth_deg: f32) -> Vec3 {
    let a = from_z_deg.to_radians();
    let p = azimuth_deg.to_radians();
    Vec3::new(a.sin() * p.cos(), a.sin() * p.sin(), a.cos())
}

fn surface() -> SurfaceSample {
    let n = Vec3::Z;
    let mut s = SurfaceSample::openpbr_default(Vec3::ZERO, n, Vec3::X);
    s.geom.coat_normal = n;
    s.base.color = Vec3::ONE;
    s.base.specular_color = Vec3::ONE;
    s.coat.color = Vec3::ONE;
    s
}

fn diffuse(n_dot_v: f32) -> SurfaceSample {
    let mut s = surface();
    // F0 scales with specular_weight, so zero leaves a pure diffuse base.
    s.base.specular_weight = 0.0;
    s.base.diffuse_roughness = 0.0;
    s.base.specular_roughness = 0.5;
    let _ = n_dot_v;
    s
}

fn coat(n_dot_v: f32) -> SurfaceSample {
    let mut s = diffuse(n_dot_v);
    s.coat.weight = 1.0;
    s.coat.roughness = 0.45;
    s.coat.anisotropy = 0.0;
    s.coat.ior = 1.5;
    s.coat.darkening = 1.0;
    s.profile = profile::COAT;
    s
}

fn metal(roughness: f32, anisotropy: f32) -> SurfaceSample {
    let mut s = surface();
    s.base.metalness = 1.0;
    s.base.color = Vec3::ONE;
    s.base.specular_weight = 1.0;
    s.base.specular_roughness = roughness;
    s.base.specular_anisotropy = anisotropy;
    s.base.specular_ior = 1.5;
    s
}

fn snow_layer(normal: Vec3, grains: &[(Vec3, f32, f32)]) -> SurfaceSample {
    let mut s = surface();
    s.base.color = Vec3::new(0.18, 0.16, 0.13);
    s.base.specular_weight = 0.0;
    let mut env = EnvLayer::snow(1.0, Vec3::ONE, 0.42, 0.22);
    env.normal = normal;
    for (i, (n, coverage, area)) in grains.iter().enumerate() {
        env.interface_facets[i] = Vec4::new(n.x * area, n.y * area, n.z * area, 0.38);
        env.grain_coverage[i] = *coverage;
    }
    s.env0 = env;
    s.env1.kind = shaders::surface::env::NONE;
    s.profile = profile::ENV;
    s
}

fn cases() -> Vec<Case> {
    let snow_n = tilt(62.0, 0.0);
    let grains = [(tilt(50.0, 0.0), 0.46, 0.2), (tilt(74.0, 18.0), 0.44, 0.16)];
    vec![
        Case { name: "diffuse", s: diffuse(0.65), v: view_at(0.65), furnace: true, white_lambert: true, grazing: false },
        Case { name: "coat", s: coat(0.5), v: view_at(0.5), furnace: true, white_lambert: false, grazing: false },
        Case { name: "anisotropic metal", s: metal(0.55, 0.6), v: view_at(0.45), furnace: true, white_lambert: false, grazing: false },
        Case { name: "rough metal", s: metal(0.8, 0.0), v: view_at(0.55), furnace: true, white_lambert: false, grazing: false },
        Case { name: "snow", s: snow_layer(Vec3::ZERO, &[]), v: view_at(0.6), furnace: true, white_lambert: false, grazing: false },
        Case { name: "grazing diffuse", s: diffuse(0.08), v: view_at(0.08), furnace: true, white_lambert: true, grazing: true },
        Case { name: "grazing rough metal", s: metal(0.55, 0.0), v: view_at(0.08), furnace: true, white_lambert: false, grazing: true },
        Case { name: "grazing snow", s: snow_layer(Vec3::ZERO, &[]), v: view_at(0.08), furnace: true, white_lambert: false, grazing: true },
        Case {
            name: "tilted grains",
            s: snow_layer(snow_n, &grains),
            v: view_at(0.55),
            furnace: true,
            white_lambert: false,
            grazing: false,
        },
        Case {
            name: "grazing tilted grains",
            s: snow_layer(snow_n, &grains),
            v: view_at(0.12),
            furnace: true,
            white_lambert: false,
            grazing: true,
        },
        Case {
            name: "tilted interface",
            s: snow_layer(tilt(58.0, 0.0), &[]),
            v: view_at(0.6),
            furnace: true,
            white_lambert: false,
            grazing: false,
        },
        Case {
            name: "full coverage grain",
            s: snow_layer(tilt(50.0, 0.0), &[(tilt(68.0, 12.0), 1.0, 0.48)]),
            v: view_at(0.55),
            furnace: true,
            white_lambert: false,
            grazing: false,
        },
        Case {
            name: "non-finite normal",
            s: {
                let mut s = diffuse(0.5);
                s.geom.normal = Vec3::new(f32::NAN, 0.0, 1.0);
                s
            },
            v: view_at(0.5),
            furnace: false,
            white_lambert: false,
            grazing: false,
        },
    ]
}

fn fields(c: &Case) -> Vec<(&'static str, char, Vec<f32>)> {
    let s = &c.s;
    let f = |x: f32| vec![x];
    let v3 = |v: Vec3| vec![v.x, v.y, v.z];
    let v4 = |v: Vec4| vec![v.x, v.y, v.z, v.w];
    vec![
        ("v", 'f', v3(c.v)),
        ("s.geom.normal", 'f', v3(s.geom.normal)),
        ("s.geom.tangent", 'f', v3(s.geom.tangent)),
        ("s.geom.coat_normal", 'f', v3(s.geom.coat_normal)),
        ("s.geom.thin_walled", 'b', f(s.geom.thin_walled as u32 as f32)),
        ("s.base.weight", 'f', f(s.base.weight)),
        ("s.base.color", 'f', v3(s.base.color)),
        ("s.base.metalness", 'f', f(s.base.metalness)),
        ("s.base.diffuse_roughness", 'f', f(s.base.diffuse_roughness)),
        ("s.base.specular_weight", 'f', f(s.base.specular_weight)),
        ("s.base.specular_color", 'f', v3(s.base.specular_color)),
        ("s.base.specular_roughness", 'f', f(s.base.specular_roughness)),
        ("s.base.specular_anisotropy", 'f', f(s.base.specular_anisotropy)),
        ("s.base.specular_ior", 'f', f(s.base.specular_ior)),
        ("s.base.transmission_weight", 'f', f(s.base.transmission_weight)),
        ("s.base.subsurface_weight", 'f', f(s.base.subsurface_weight)),
        ("s.base.subsurface_color", 'f', v3(s.base.subsurface_color)),
        ("s.base.subsurface_scatter_anisotropy", 'f', f(s.base.subsurface_scatter_anisotropy)),
        ("s.coat.weight", 'f', f(s.coat.weight)),
        ("s.coat.color", 'f', v3(s.coat.color)),
        ("s.coat.roughness", 'f', f(s.coat.roughness)),
        ("s.coat.anisotropy", 'f', f(s.coat.anisotropy)),
        ("s.coat.ior", 'f', f(s.coat.ior)),
        ("s.coat.darkening", 'f', f(s.coat.darkening)),
        ("s.fuzz.weight", 'f', f(s.fuzz.weight)),
        ("s.fuzz.color", 'f', v3(s.fuzz.color)),
        ("s.fuzz.roughness", 'f', f(s.fuzz.roughness)),
        ("s.thin_film.weight", 'f', f(s.thin_film.weight)),
        ("s.thin_film.thickness", 'f', f(s.thin_film.thickness)),
        ("s.thin_film.ior", 'f', f(s.thin_film.ior)),
        ("s.env0.kind", 'u', f(s.env0.kind as f32)),
        ("s.env0.coverage", 'f', f(s.env0.coverage)),
        ("s.env0.color", 'f', v3(s.env0.color)),
        ("s.env0.roughness", 'f', f(s.env0.roughness)),
        ("s.env0.ior", 'f', f(s.env0.ior)),
        ("s.env0.thickness", 'f', f(s.env0.thickness)),
        ("s.env0.normal", 'f', v3(s.env0.normal)),
        ("s.env0.volume_normal", 'f', v3(s.env0.volume_normal)),
        ("s.env0.scattering", 'f', f(s.env0.scattering)),
        ("s.env0.forward", 'f', f(s.env0.forward)),
        ("s.env0.grain_forward", 'f', f(s.env0.grain_forward)),
        ("s.env0.interface_facets[0]", 'f', v4(s.env0.interface_facets[0])),
        ("s.env0.interface_facets[1]", 'f', v4(s.env0.interface_facets[1])),
        ("s.env0.interface_facets[2]", 'f', v4(s.env0.interface_facets[2])),
        ("s.env0.interface_facets[3]", 'f', v4(s.env0.interface_facets[3])),
        ("s.env0.grain_coverage", 'f', v4(s.env0.grain_coverage)),
        ("s.env1.kind", 'u', f(s.env1.kind as f32)),
        ("s.env1.coverage", 'f', f(s.env1.coverage)),
        ("s.env1.color", 'f', v3(s.env1.color)),
        ("s.env1.roughness", 'f', f(s.env1.roughness)),
        ("s.env1.ior", 'f', f(s.env1.ior)),
        ("s.env1.thickness", 'f', f(s.env1.thickness)),
        ("s.env1.normal", 'f', v3(s.env1.normal)),
        ("s.env1.volume_normal", 'f', v3(s.env1.volume_normal)),
        ("s.env1.scattering", 'f', f(s.env1.scattering)),
        ("s.env1.forward", 'f', f(s.env1.forward)),
        ("s.env1.grain_forward", 'f', f(s.env1.grain_forward)),
        ("s.env1.interface_facets[0]", 'f', v4(s.env1.interface_facets[0])),
        ("s.env1.interface_facets[1]", 'f', v4(s.env1.interface_facets[1])),
        ("s.env1.interface_facets[2]", 'f', v4(s.env1.interface_facets[2])),
        ("s.env1.interface_facets[3]", 'f', v4(s.env1.interface_facets[3])),
        ("s.env1.grain_coverage", 'f', v4(s.env1.grain_coverage)),
        ("s.emission", 'f', v3(s.emission)),
        ("s.profile", 'u', f(s.profile as f32)),
    ]
}

fn pack(c: &Case) -> Vec<f32> {
    fields(c).into_iter().flat_map(|(_, _, v)| v).collect()
}

fn unpack_lines(layout: &[(&'static str, char, Vec<f32>)]) -> (String, usize) {
    let mut s = String::new();
    let mut k = 0;
    for (name, conv, vals) in layout {
        let reads: Vec<String> = (0..vals.len()).map(|j| format!("inputs[b + {}u]", k + j)).collect();
        let rhs = match (conv, vals.len()) {
            ('f', 1) => reads[0].clone(),
            ('f', 3) => format!("vec3f({})", reads.join(", ")),
            ('f', 4) => format!("vec4f({})", reads.join(", ")),
            ('u', 1) => format!("u32({})", reads[0]),
            ('b', 1) => format!("({} > 0.5)", reads[0]),
            _ => unreachable!(),
        };
        s.push_str(&format!("    {name} = {rhs};\n"));
        k += vals.len();
    }
    (s, k)
}

fn finite_helpers() -> &'static str {
    "
fn finite_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn finite3(c: vec3f) -> bool { return finite_f(c.x) && finite_f(c.y) && finite_f(c.z); }
"
}

fn quad_root(stride: usize, n_cases: usize, nu: u32, nv: u32, unpack: &str) -> String {
    let per = nu * nv;
    let total = n_cases * per as usize;
    format!(
        "import shaders::surface::{{SurfaceSample, surface_default}};
import shaders::pbr::layered::layered_reflection;
const PI: f32 = 3.141592653589793;
{helpers}
@group(1) @binding(0) var<storage, read> inputs: array<f32>;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;

fn sphere_dir(sample: u32) -> vec3f {{
    let iu = sample % {nu}u;
    let iv = sample / {nu}u;
    let phi = 2.0 * PI * ((f32(iu) + 0.5) / f32({nu}u));
    let mu = -1.0 + 2.0 * ((f32(iv) + 0.5) / f32({nv}u));
    let st = sqrt(max(1.0 - mu * mu, 0.0));
    return vec3f(st * cos(phi), st * sin(phi), mu);
}}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let i = g.x;
    let o = i * 3u;
    if i >= {total}u {{
        out[o] = 0.0; out[o + 1u] = 0.0; out[o + 2u] = 0.0;
        return;
    }}
    let case_i = i / {per}u;
    let sample = i % {per}u;
    let b = case_i * {stride}u;
    var v = vec3f(0.0, 0.0, 1.0);
    var s = surface_default(vec3f(0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));
{unpack}
    s.geom.geometric_normal = s.geom.normal;
    let r = layered_reflection(s, sphere_dir(sample), v);
    let f = r.diffuse + r.specular;
    out[o] = f.x; out[o + 1u] = f.y; out[o + 2u] = f.z;
}}
",
        helpers = finite_helpers(),
        nu = nu,
        nv = nv,
        total = total,
        per = per,
        stride = stride,
        unpack = unpack,
    )
}

fn mc_root(stride: usize, n_cases: usize, unpack: &str) -> String {
    let total = n_cases * N_MC;
    format!(
        "import shaders::surface::{{SurfaceSample, surface_default}};
import shaders::pbr::layered::{{layered_reflection, layered_sample, layered_pdf}};
{helpers}
@group(1) @binding(0) var<storage, read> inputs: array<f32>;
@group(1) @binding(1) var<storage, read> randoms: array<f32>;
@group(1) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let i = g.x;
    let o = i * 6u;
    if i >= {total}u {{
        out[o] = 0.0; out[o + 1u] = 0.0; out[o + 2u] = 0.0;
        out[o + 3u] = 0.0; out[o + 4u] = 0.0; out[o + 5u] = 0.0;
        return;
    }}
    let case_i = i / {nmc}u;
    let sample = i % {nmc}u;
    let b = case_i * {stride}u;
    var v = vec3f(0.0, 0.0, 1.0);
    var s = surface_default(vec3f(0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));
{unpack}
    s.geom.geometric_normal = s.geom.normal;
    let u = vec3f(randoms[sample * 3u], randoms[sample * 3u + 1u], randoms[sample * 3u + 2u]);
    let scatter = layered_sample(s, v, u);
    var contrib = vec3f(0.0);
    var pdf_rel = 0.0;
    var weight_lum = 0.0;
    var flags = 0u;
    let samp_ok = finite3(scatter.dir) && finite3(scatter.weight) && finite_f(scatter.pdf)
        && finite_f(scatter.specular) && finite_f(scatter.transmitted);
    if !samp_ok {{
        flags |= 1u;
    }} else {{
        weight_lum = dot(scatter.weight, vec3f(0.2126, 0.7152, 0.0722));
        if scatter.pdf > 0.0 {{
            // Independent of scatter.weight: the same direction, the public pdf.
            let p = layered_pdf(s, v, scatter.dir);
            let response = layered_reflection(s, scatter.dir, v);
            let f = response.diffuse + response.specular;
            if !finite_f(p) || !finite3(f) {{
                flags |= 2u;
            }} else if !(p > 1e-12) {{
                flags |= 16u;
            }} else {{
                contrib = f / p;
                if !finite3(contrib) {{
                    flags |= 2u;
                    contrib = vec3f(0.0);
                }}
                pdf_rel = abs(scatter.pdf - p) / max(p, 1e-12);
                if pdf_rel > {pdf_rel} {{
                    flags |= 4u;
                }}
                let pred = f / p;
                let werr = max(abs(scatter.weight.x - pred.x), max(abs(scatter.weight.y - pred.y), abs(scatter.weight.z - pred.z)));
                let scale = max(1.0, max(abs(pred.x), max(abs(pred.y), abs(pred.z))));
                if werr > 1e-3 * scale + 1e-4 {{
                    flags |= 8u;
                }}
            }}
        }} else {{
            let n_fwd = select(s.geom.normal, -s.geom.normal, dot(s.geom.normal, v) < 0.0);
            if finite3(n_fwd) && finite3(scatter.dir) && dot(n_fwd, scatter.dir) <= 0.0 {{
                let p = layered_pdf(s, v, scatter.dir);
                let response = layered_reflection(s, scatter.dir, v);
                let f = response.diffuse + response.specular;
                if finite_f(p) && finite3(f) && p > 1e-4 && (f.x + f.y + f.z) > 0.02 {{
                    flags |= 32u;
                }}
            }}
        }}
    }}
    out[o] = contrib.x; out[o + 1u] = contrib.y; out[o + 2u] = contrib.z;
    out[o + 3u] = pdf_rel; out[o + 4u] = weight_lum; out[o + 5u] = bitcast<f32>(flags);
}}
",
        helpers = finite_helpers(),
        total = total,
        nmc = N_MC,
        stride = stride,
        unpack = unpack,
        pdf_rel = PDF_REL,
    )
}

fn linked(source: String) -> String {
    let mut library = Library::standard();
    library.add("app::conformance", source);
    link(&library, &Link::new("app::conformance")).unwrap_or_else(|e| panic!("{e:?}")).wgsl
}

fn pad_cases(cases: &[Case], stride: usize, groups_threads: usize) -> Vec<f32> {
    let mut data: Vec<f32> = cases.iter().flat_map(pack).collect();
    let last = data[data.len() - stride..].to_vec();
    while data.len() < groups_threads * stride {
        data.extend_from_slice(&last);
    }
    data
}

fn dispatch_for(n: usize) -> (usize, u32) {
    let groups = n.div_ceil(64);
    (groups * 64, groups as u32)
}

struct Channel {
    mean: f64,
    stderr: f64,
}

fn moments(sum: f64, sumsq: f64, n: f64) -> Channel {
    let mean = sum / n;
    let var = ((sumsq - sum * sum / n) / (n - 1.0)).max(0.0);
    Channel { mean, stderr: (var / n).sqrt() }
}

#[test]
fn layered_sample_matches_reflection_quadrature() {
    let device = device();
    let cases = cases();
    let furnace: Vec<&Case> = cases.iter().filter(|c| c.furnace).collect();
    let layout = fields(&cases[0]);
    let stride = pack(&cases[0]).len();
    let (unpack, unpacked) = unpack_lines(&layout);
    assert_eq!(unpacked, stride);

    let fine_n = furnace.len() * (FINE * FINE) as usize;
    let (fine_threads, fine_groups) = dispatch_for(fine_n);
    let fine_src = linked(quad_root(stride, furnace.len(), FINE, FINE, &unpack));
    let fine_data = pad_cases_ref(&furnace, stride, fine_threads);
    let fine_words = compute(
        &device,
        &fine_src,
        &[Input::Storage(bytemuck::cast_slice(&fine_data))],
        fine_threads * 3,
        fine_groups,
    )
    .expect("fine quadrature");
    assert!(device.take_errors().is_empty(), "gpu errors after fine quadrature");
    let fine: &[f32] = bytemuck::cast_slice(&fine_words);

    let coarse_n = furnace.len() * (COARSE * COARSE) as usize;
    let (coarse_threads, coarse_groups) = dispatch_for(coarse_n);
    let coarse_src = linked(quad_root(stride, furnace.len(), COARSE, COARSE, &unpack));
    let coarse_data = pad_cases_ref(&furnace, stride, coarse_threads);
    let coarse_words = compute(
        &device,
        &coarse_src,
        &[Input::Storage(bytemuck::cast_slice(&coarse_data))],
        coarse_threads * 3,
        coarse_groups,
    )
    .expect("coarse quadrature");
    assert!(device.take_errors().is_empty(), "gpu errors after coarse quadrature");
    let coarse: &[f32] = bytemuck::cast_slice(&coarse_words);

    let mut rng = Rng(0xA11C_EDF0_0D64);
    let mut randoms = Vec::with_capacity(N_MC * 3);
    for _ in 0..N_MC * 3 {
        randoms.push(rng.unit() as f32);
    }
    let mc_n = cases.len() * N_MC;
    let (mc_threads, mc_groups) = dispatch_for(mc_n);
    let mc_src = linked(mc_root(stride, cases.len(), &unpack));
    let mc_data = pad_cases(&cases, stride, mc_threads);
    let mc_words = compute(
        &device,
        &mc_src,
        &[Input::Storage(bytemuck::cast_slice(&mc_data)), Input::Storage(bytemuck::cast_slice(&randoms))],
        mc_threads * 6,
        mc_groups,
    )
    .expect("monte carlo");
    assert!(device.take_errors().is_empty(), "gpu errors after monte carlo");
    let mc: &[f32] = bytemuck::cast_slice(&mc_words);

    let fine_domega = 4.0 * std::f64::consts::PI / f64::from(FINE * FINE);
    let coarse_domega = 4.0 * std::f64::consts::PI / f64::from(COARSE * COARSE);
    let mut failures = Vec::new();

    for (ci, case) in furnace.iter().enumerate() {
        let mut qf = [0.0f64; 3];
        let per_f = (FINE * FINE) as usize;
        for s in 0..per_f {
            let o = (ci * per_f + s) * 3;
            for k in 0..3 {
                qf[k] += fine[o + k] as f64;
            }
        }
        let quad: Vec<f64> = qf.iter().map(|x| x * fine_domega).collect();

        let mut qc = [0.0f64; 3];
        let per_c = (COARSE * COARSE) as usize;
        for s in 0..per_c {
            let o = (ci * per_c + s) * 3;
            for k in 0..3 {
                qc[k] += coarse[o + k] as f64;
            }
        }
        let quad_c: Vec<f64> = qc.iter().map(|x| x * coarse_domega).collect();
        let quad_gap = (0..3).map(|k| (quad[k] - quad_c[k]).abs()).fold(0.0f64, f64::max);

        let mut sum = [0.0f64; 3];
        let mut sumsq = [0.0f64; 3];
        let mut weight_lum = 0.0f64;
        let mut max_pdf_rel = 0.0f64;
        let mut flag_counts = [0u32; 6];
        for s in 0..N_MC {
            let o = (ci * N_MC + s) * 6;
            for k in 0..3 {
                let x = mc[o + k] as f64;
                sum[k] += x;
                sumsq[k] += x * x;
            }
            max_pdf_rel = max_pdf_rel.max(mc[o + 3] as f64);
            weight_lum += mc[o + 4] as f64;
            let bits = mc[o + 5].to_bits();
            for b in 0..6 {
                if bits & (1 << b) != 0 {
                    flag_counts[b] += 1;
                }
            }
        }
        let n = N_MC as f64;
        let channels: Vec<Channel> = (0..3).map(|k| moments(sum[k], sumsq[k], n)).collect();
        weight_lum /= n;
        let cap = if case.grazing { 0.035 } else { 0.02 };

        eprintln!(
            "{:<22} quad [{:.5} {:.5} {:.5}] mc [{:.5} {:.5} {:.5}] gap {:.5} weight_lum {:.5} pdf_rel {:.3e} flags [nonfinite {} est {} pdf {} weight {} pdf0 {} reject {}]",
            case.name,
            quad[0], quad[1], quad[2],
            channels[0].mean, channels[1].mean, channels[2].mean,
            quad_gap,
            weight_lum,
            max_pdf_rel,
            flag_counts[0], flag_counts[1], flag_counts[2], flag_counts[3], flag_counts[4], flag_counts[5],
        );

        if quad_gap > 0.012 {
            failures.push(format!("{} quadrature gap {:.5} (fine vs coarse)", case.name, quad_gap));
        }
        if case.white_lambert {
            for k in 0..3 {
                if (quad[k] - 1.0).abs() > 0.008 {
                    failures.push(format!("{} channel {k} quadrature {:.5} is not unit Lambert", case.name, quad[k]));
                }
            }
        }
        for (k, ch) in channels.iter().enumerate() {
            let quad_err = quad_gap / 3.0;
            let tol = SIGMA * ch.stderr + quad_err + 1e-4;
            let delta = (ch.mean - quad[k]).abs();
            eprintln!(
                "    ch{k}: delta {:.5} stderr {:.5} tol {:.5} (cap {cap:.3})",
                delta, ch.stderr, tol
            );
            if delta > tol {
                failures.push(format!(
                    "{} ch{k}: |mc-quad| {:.5} > tol {:.5} (mc {:.5} quad {:.5} stderr {:.5})",
                    case.name, delta, tol, ch.mean, quad[k], ch.stderr
                ));
            }
            if tol > cap {
                failures.push(format!(
                    "{} ch{k}: confidence {:.5} is wider than {:.3}; the proof is too loose",
                    case.name, tol, cap
                ));
            }
        }
        if flag_counts[0] != 0 {
            failures.push(format!("{} returned {} non-finite samples", case.name, flag_counts[0]));
        }
        if flag_counts[1] != 0 {
            failures.push(format!("{} dropped {} non-finite estimator terms", case.name, flag_counts[1]));
        }
        if flag_counts[2] != 0 || max_pdf_rel > f64::from(PDF_REL) {
            failures.push(format!(
                "{} pdf disagreement: {} samples, max rel {:.3e}",
                case.name, flag_counts[2], max_pdf_rel
            ));
        }
        if flag_counts[3] != 0 {
            failures.push(format!("{} weight disagreed with reflection/pdf on {} samples", case.name, flag_counts[3]));
        }
        if flag_counts[4] != 0 {
            failures.push(format!("{} emitted {} samples whose public pdf was ~0", case.name, flag_counts[4]));
        }
        // A draw from one component can land outside that component and inside another
        // lobe. Rejecting it is the mixture: its density is not the public pdf. A
        // shading-normal reject of a tilted lobe is hundreds of samples here, not a few.
        if flag_counts[5] > 4 {
            failures.push(format!(
                "{} rejected {} below-horizon directions that still had response and pdf",
                case.name, flag_counts[5]
            ));
        }
    }

    let poison = cases.len() - 1;
    let mut poison_bad = 0u32;
    let mut poison_energy = 0.0f64;
    for s in 0..N_MC {
        let o = (poison * N_MC + s) * 6;
        let bits = mc[o + 5].to_bits();
        if bits & 1 != 0 {
            poison_bad += 1;
        }
        poison_energy += (mc[o] as f64).abs() + (mc[o + 1] as f64).abs() + (mc[o + 2] as f64).abs();
    }
    eprintln!("non-finite normal: nonfinite samples {poison_bad}, |contrib| sum {poison_energy:.3e}");
    if poison_bad != 0 {
        failures.push(format!("non-finite normal returned {poison_bad} non-finite samples"));
    }
    if poison_energy != 0.0 {
        failures.push(format!("non-finite normal contributed {poison_energy} after rejection"));
    }

    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

fn pad_cases_ref(cases: &[&Case], stride: usize, groups_threads: usize) -> Vec<f32> {
    let mut data: Vec<f32> = cases.iter().flat_map(|c| pack(c)).collect();
    let last = data[data.len() - stride..].to_vec();
    while data.len() < groups_threads * stride {
        data.extend_from_slice(&last);
    }
    data
}
