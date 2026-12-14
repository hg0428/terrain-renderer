//! `shaders::pbr::layered` on the GPU: `layered_reflection` and `layered_emission` against their
//! Rust mirrors, over deterministic pseudo-random surfaces that exercise every branch of the layer
//! stack (metalness 0 / between / 1, subsurface, thin-walled, transmission, coat, fuzz and thin
//! film with the profile bit set or clear and the weight zero or not, below-horizon lights).
//!
//! One table drives both sides: the packed inputs are read off the Rust `SurfaceSample`, and the
//! WGSL that unpacks them is generated from the same list, so the two cannot drift apart.

use conformance::*;
use glam::Vec3;
use shaders::compose::{Library, Link, link};
use shaders::pbr::layered::{layered_emission, layered_reflection};
use shaders::surface::{EnvLayer, SurfaceSample, env, profile};

const CASES: usize = 4096;
/// Relative and absolute parts of the bound: `|gpu - cpu| <= rel * |cpu| + ABS`, with `rel` the
/// `REL_FILM` for cases whose thin film is active and `REL` otherwise. Measured on Metal (M3 Max,
/// 4096 cases): without a film the worst error is 1.6% of the bound (the building blocks are
/// `pow`, `exp`, `sqrt` and small polynomials). With a film the worst is about 2.7e-4 relative
/// (66.8% of a 4e-4 bound): the `atan2` / `cos` phases of the interference terms cancel (see the
/// thin-film notes in `microfacet.rs`, up to 3e-4 absolute on a [0, 1] colour). `REL_FILM` is
/// about 4 times that.
const REL_FILM: f64 = 1e-3;
const REL: f64 = 1e-4;
const ABS: f64 = 1e-6;

struct Case {
    s: SurfaceSample,
    l: Vec3,
    v: Vec3,
}

fn unit_vec(r: &mut Rng) -> Vec3 {
    loop {
        let v = r.vec(1.0);
        let len = v.length();
        if len > 0.1 && len <= 1.0 {
            return (v / len).as_vec3();
        }
    }
}

/// Deterministic edge cases at the start of the random sweep: exact coverage endpoints and
/// interpolation positions, then very grazing views over thin and deep snow.
fn targeted_case(coverage: f32, n_dot_v: f32, thickness: f32) -> Case {
    let n = Vec3::Z;
    let t = Vec3::X;
    let v = Vec3::new((1.0 - n_dot_v * n_dot_v).sqrt(), 0.0, n_dot_v);
    let l = Vec3::new(0.25, 0.1, 1.0).normalize();
    let mut s = SurfaceSample::openpbr_default(Vec3::ZERO, n, t);
    s.base.color = Vec3::new(0.32, 0.24, 0.16);
    s.base.specular_roughness = 0.45;
    s.coat.weight = 0.5;
    s.coat.roughness = 0.3;
    s.emission = Vec3::new(2.0, 3.0, 4.0);
    s.env0 = EnvLayer::snow(coverage, Vec3::new(0.86, 0.88, 0.9), 0.45, thickness);
    s.env1.kind = env::NONE;
    s.profile = profile::COAT | profile::ENV;
    Case { s, l, v }
}

fn install_targeted_cases(cases: &mut [Case]) -> std::ops::Range<usize> {
    let mut k = 0;
    for coverage in [0.0, 0.2, 0.5, 0.8, 1.0] {
        cases[k] = targeted_case(coverage, 0.35, 0.025);
        k += 1;
    }
    for (n_dot_v, thickness, coverage) in [
        (0.03, 0.001, 0.5),
        (0.03, 0.25, 1.0),
        (0.08, 0.005, 0.37),
        (0.08, 0.08, 0.83),
        (0.2, 0.002, 1.0),
        (0.2, 0.4, 0.5),
        (0.9, 0.001, 1.0),
        (0.9, 0.3, 0.5),
    ] {
        cases[k] = targeted_case(coverage, n_dot_v, thickness);
        k += 1;
    }

    // An independent snow interface normal may be exactly parallel to the inherited substrate
    // tangent. Both implementations must use the same stable fallback tangent, not normalize zero.
    let mut parallel_tangent = targeted_case(1.0, 0.55, 0.02);
    parallel_tangent.s.env0.normal = Vec3::X;
    cases[k] = parallel_tangent;
    k += 1;

    // Guards CPU/GPU agreement when the transport and interface normals differ.
    let mut filtered_volume = targeted_case(1.0, 0.55, 0.02);
    filtered_volume.s.env0.normal = Vec3::new(0.3, 0.0, 1.0).normalize();
    filtered_volume.s.env0.volume_normal = Vec3::Z;
    filtered_volume.s.env0.grain_forward = -0.24;
    cases[k] = filtered_volume;
    k += 1;

    // Contract violations are poisoned identically on both implementations, not silently ignored.
    let violation_start = k;
    for (kind, thickness) in [
        (env::WET, 0.1f32),
        (env::FROST, 0.1f32),
        (env::SNOW, 0.0f32),
    ] {
        let mut c = targeted_case(1.0, 0.55, thickness.max(0.01));
        c.s.env0.kind = kind;
        c.s.env0.thickness = thickness;
        cases[k] = c;
        k += 1;
    }
    let mut invalid = targeted_case(1.0, 0.55, 0.02);
    invalid.s.env0.coverage = 1.2;
    cases[k] = invalid;
    k += 1;
    let mut infinite_depth = targeted_case(1.0, 0.55, 0.02);
    infinite_depth.s.env0.thickness = f32::INFINITY;
    cases[k] = infinite_depth;
    k += 1;
    let mut nan_roughness = targeted_case(1.0, 0.55, 0.02);
    nan_roughness.s.env0.roughness = f32::NAN;
    cases[k] = nan_roughness;
    k += 1;
    violation_start..k
}

fn cases() -> (Vec<Case>, std::ops::Range<usize>) {
    let mut r = Rng(0xD1B54A32D192ED03);
    let u = |lo: f64, hi: f64, r: &mut Rng| (lo + (hi - lo) * r.unit()) as f32;
    // 0, 1 or in between, a third of the time each.
    let w = |r: &mut Rng| match r.below(3) {
        0 => 0.0,
        1 => 1.0,
        _ => r.unit() as f32,
    };
    let col = |r: &mut Rng| Vec3::new(r.unit() as f32, r.unit() as f32, r.unit() as f32);
    let mut out = Vec::with_capacity(CASES);
    for _ in 0..CASES {
        let n = unit_vec(&mut r);
        let mut t = unit_vec(&mut r).cross(n);
        while t.length() < 0.1 {
            t = unit_vec(&mut r).cross(n);
        }
        let t = t.normalize();
        let coat_normal = if r.below(2) == 0 {
            n
        } else {
            (n + unit_vec(&mut r) * 0.1).normalize()
        };
        let v = loop {
            let v = unit_vec(&mut r);
            if v.dot(n) > 0.05 {
                break v;
            }
        };
        let l = loop {
            let l = unit_vec(&mut r);
            let above = r.below(100) < 85;
            if above && l.dot(n) > 0.01 || !above && l.dot(n) < 0.0 {
                break l;
            }
        };

        let mut s = SurfaceSample::openpbr_default(Vec3::ZERO, n, t);
        s.geom.coat_normal = coat_normal;
        s.geom.thin_walled = r.below(2) == 0;
        s.base.weight = w(&mut r);
        s.base.color = col(&mut r);
        s.base.metalness = w(&mut r);
        s.base.diffuse_roughness = w(&mut r);
        s.base.specular_weight = w(&mut r);
        s.base.specular_color = col(&mut r);
        s.base.specular_roughness = u(0.05, 1.0, &mut r);
        s.base.specular_anisotropy = if r.below(2) == 0 {
            0.0
        } else {
            u(0.0, 1.0, &mut r)
        };
        s.base.specular_ior = u(1.1, 3.0, &mut r);
        s.base.transmission_weight = w(&mut r);
        s.base.subsurface_weight = w(&mut r);
        s.base.subsurface_color = col(&mut r);
        s.base.subsurface_scatter_anisotropy = u(-1.0, 1.0, &mut r);
        s.coat.weight = w(&mut r);
        s.coat.color = col(&mut r);
        s.coat.roughness = u(0.05, 1.0, &mut r);
        s.coat.anisotropy = if r.below(2) == 0 {
            0.0
        } else {
            u(0.0, 1.0, &mut r)
        };
        s.coat.ior = u(1.1, 3.0, &mut r);
        s.coat.darkening = w(&mut r);
        s.fuzz.weight = w(&mut r);
        s.fuzz.color = col(&mut r);
        s.fuzz.roughness = r.unit() as f32;
        s.thin_film.weight = w(&mut r);
        s.thin_film.thickness = u(0.1, 1.0, &mut r);
        s.thin_film.ior = u(1.1, 3.0, &mut r);
        // Snow in thin, medium and optically deep regimes, with exact 0/1 and fractional
        // coverage. None is common enough to keep the absence regression covered. Unsupported
        // kinds are deliberately not generated here: they are validation failures, not inputs a
        // conforming producer may make.
        for env_layer in [&mut s.env0, &mut s.env1] {
            if r.below(4) != 0 {
                let coverage = w(&mut r);
                let thickness = 0.0005 * (1000f32.powf(r.unit() as f32));
                *env_layer = EnvLayer::snow(coverage, col(&mut r), u(0.05, 1.0, &mut r), thickness);
                env_layer.ior = u(1.1, 1.8, &mut r);
                env_layer.scattering = 30.0 * 1000f32.powf(r.unit() as f32);
                env_layer.forward = match r.below(4) {
                    0 => 0.0,
                    1 => r.unit() as f32 * 0.3,
                    _ => r.unit() as f32,
                };
                env_layer.normal = if r.below(3) == 0 {
                    Vec3::ZERO
                } else {
                    let perturbed = n + unit_vec(&mut r) * u(0.05, 0.65, &mut r);
                    if perturbed.length_squared() > 1e-8 {
                        perturbed.normalize()
                    } else {
                        n
                    }
                };
            } else {
                env_layer.kind = env::NONE;
                env_layer.coverage = w(&mut r);
            }
        }
        s.emission = if r.below(2) == 0 {
            Vec3::ZERO
        } else {
            col(&mut r) * u(0.0, 50.0, &mut r)
        };
        for (bit, _) in [
            (profile::COAT, ()),
            (profile::FUZZ, ()),
            (profile::THIN_FILM, ()),
            (profile::ENV, ()),
        ] {
            if r.below(2) == 0 {
                s.profile |= bit;
            }
        }
        out.push(Case { s, l, v });
    }
    let contract_violations = install_targeted_cases(&mut out);
    (out, contract_violations)
}

/// What is packed per case, in order: the WGSL assignment target, the values, and how WGSL
/// converts them back (`f` float, `u` u32, `b` bool).
fn fields(c: &Case) -> Vec<(&'static str, char, Vec<f32>)> {
    let s = &c.s;
    let f = |x: f32| vec![x];
    let v3 = |v: Vec3| vec![v.x, v.y, v.z];
    vec![
        ("l", 'f', v3(c.l)),
        ("v", 'f', v3(c.v)),
        ("s.geom.normal", 'f', v3(s.geom.normal)),
        ("s.geom.tangent", 'f', v3(s.geom.tangent)),
        ("s.geom.coat_normal", 'f', v3(s.geom.coat_normal)),
        (
            "s.geom.thin_walled",
            'b',
            f(s.geom.thin_walled as u32 as f32),
        ),
        ("s.base.weight", 'f', f(s.base.weight)),
        ("s.base.color", 'f', v3(s.base.color)),
        ("s.base.metalness", 'f', f(s.base.metalness)),
        ("s.base.diffuse_roughness", 'f', f(s.base.diffuse_roughness)),
        ("s.base.specular_weight", 'f', f(s.base.specular_weight)),
        ("s.base.specular_color", 'f', v3(s.base.specular_color)),
        (
            "s.base.specular_roughness",
            'f',
            f(s.base.specular_roughness),
        ),
        (
            "s.base.specular_anisotropy",
            'f',
            f(s.base.specular_anisotropy),
        ),
        ("s.base.specular_ior", 'f', f(s.base.specular_ior)),
        (
            "s.base.transmission_weight",
            'f',
            f(s.base.transmission_weight),
        ),
        ("s.base.subsurface_weight", 'f', f(s.base.subsurface_weight)),
        ("s.base.subsurface_color", 'f', v3(s.base.subsurface_color)),
        (
            "s.base.subsurface_scatter_anisotropy",
            'f',
            f(s.base.subsurface_scatter_anisotropy),
        ),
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
        ("s.emission", 'f', v3(s.emission)),
        ("s.profile", 'u', f(s.profile as f32)),
    ]
}

fn pack(c: &Case) -> Vec<f32> {
    fields(c).into_iter().flat_map(|(_, _, v)| v).collect()
}

/// The root module: unpacks a case, calls both functions, writes 9 floats.
fn root(stride: usize, layout: &[(&'static str, char, Vec<f32>)]) -> String {
    let mut s = String::from(
        "import shaders::surface::{SurfaceSample, surface_default};
import shaders::pbr::layered::{layered_reflection, layered_emission};

@group(1) @binding(0) var<storage, read> inputs: array<f32>;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let b = i * ",
    );
    s.push_str(&format!("{stride}u;\n"));
    s.push_str("    var l = vec3f(0.0, 0.0, 1.0);\n    var v = vec3f(0.0, 0.0, 1.0);\n");
    s.push_str(
        "    var s = surface_default(vec3f(0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));\n",
    );
    let mut k = 0;
    for (name, conv, vals) in layout {
        let reads: Vec<String> = (0..vals.len())
            .map(|j| format!("inputs[b + {}u]", k + j))
            .collect();
        let rhs = match (conv, vals.len()) {
            ('f', 1) => reads[0].clone(),
            ('f', 3) => format!("vec3f({})", reads.join(", ")),
            ('u', 1) => format!("u32({})", reads[0]),
            ('b', 1) => format!("({} > 0.5)", reads[0]),
            _ => unreachable!(),
        };
        s.push_str(&format!("    {name} = {rhs};\n"));
        k += vals.len();
    }
    assert_eq!(k, stride);
    // `geometric_normal` is not read by the layer stack; keep it consistent anyway.
    s.push_str(
        "    s.geom.geometric_normal = s.geom.normal;
    let r = layered_reflection(s, l, v);
    let e = layered_emission(s, v);
    let o = i * 9u;
    out[o + 0u] = r.diffuse.x; out[o + 1u] = r.diffuse.y; out[o + 2u] = r.diffuse.z;
    out[o + 3u] = r.specular.x; out[o + 4u] = r.specular.y; out[o + 5u] = r.specular.z;
    out[o + 6u] = e.x; out[o + 7u] = e.y; out[o + 8u] = e.z;
}
",
    );
    s
}

fn linked(stride: usize, layout: &[(&'static str, char, Vec<f32>)]) -> String {
    let mut library = Library::standard();
    library.add("app::conformance", root(stride, layout));
    link(&library, &Link::new("app::conformance"))
        .unwrap_or_else(|e| panic!("{e:?}"))
        .wgsl
}

#[test]
fn linked_layered_matches_the_cpu_mirror() {
    let device = device();
    let (cases, contract_violations) = cases();
    let n = cases.len();
    let layout = fields(&cases[0]);
    let stride = pack(&cases[0]).len();
    let mut data: Vec<f32> = cases.iter().flat_map(pack).collect();
    assert_eq!(data.len(), n * stride);
    let groups = n.div_ceil(64);
    let last = data[data.len() - stride..].to_vec();
    while data.len() < groups * 64 * stride {
        data.extend_from_slice(&last);
    }
    let words = compute(
        &device,
        &linked(stride, &layout),
        &[Input::Storage(bytemuck::cast_slice(&data))],
        groups * 64 * 9,
        groups as u32,
    )
    .unwrap();
    assert!(device.take_errors().is_empty());
    let gpu: &[f32] = bytemuck::cast_slice(&words);

    // The first five cases differ only in coverage (0, 0.2, 0.5, 0.8, 1). Horizontal coverage
    // interpolation is part of the contract, so verify it directly on GPU values as well as
    // through the per-case mirror comparison below.
    let mut worst_coverage_ratio = 0.0f64;
    for i in 1..4 {
        let coverage = cases[i].s.env0.coverage;
        for word in 0..9 {
            let end0 = gpu[word];
            let end1 = gpu[4 * 9 + word];
            let got = gpu[i * 9 + word];
            let want = end0 * (1.0 - coverage) + end1 * coverage;
            let scale = end0.abs().max(end1.abs()).max(1.0) as f64;
            let err = (got - want).abs() as f64;
            worst_coverage_ratio = worst_coverage_ratio.max(err / (2e-5 * scale + 2e-6));
            assert!(
                err <= 2e-5 * scale + 2e-6,
                "GPU coverage interpolation case {i} word {word}: {got}, endpoints interpolate to {want}"
            );
        }
    }

    // Targeted deliberate contract violations: active wet and frost, active snow of zero depth,
    // and out-of-range coverage, infinite depth or NaN roughness. The loud-failure contract is
    // black in every output, on GPU as on CPU.
    for i in contract_violations {
        assert!(
            gpu[i * 9..(i + 1) * 9].iter().all(|&x| x == 0.0),
            "contract-violation case {i} was not poisoned to black: {:?}",
            &gpu[i * 9..(i + 1) * 9]
        );
    }

    let names = ["diffuse", "specular", "emission"];
    let mut worst_ratio = [0.0f64; 3];
    let mut worst_abs = [0.0f64; 3];
    let mut worst_rel = [0.0f64; 3]; // |g - e| / max(|e|, 1e-3)
    let mut worst_at = [0usize; 3];
    let (mut film_ratio, mut plain_ratio) = ([0.0f64; 3], [0.0f64; 3]);
    let mut mag = [0.0f64; 3];
    let (mut nonzero, mut nonfinite, mut below) = ([0usize; 3], 0usize, 0usize);
    let mut failures = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let r = layered_reflection(&c.s, c.l, c.v);
        let em = layered_emission(&c.s, c.v);
        if c.l.dot(c.s.geom.normal) <= 0.0 {
            below += 1;
        }
        let expect = [r.diffuse, r.specular, em];
        for (k, e3) in expect.iter().enumerate() {
            for (j, e) in e3.to_array().into_iter().enumerate() {
                let g = gpu[i * 9 + k * 3 + j];
                if !g.is_finite() || !e.is_finite() {
                    nonfinite += 1;
                    failures.push(format!("case {i} {}[{j}]: non-finite (gpu {g}, cpu {e}); env0 {:?} env1 {:?} profile {}", names[k], c.s.env0, c.s.env1, c.s.profile));
                    continue;
                }
                let abs = (g as f64 - e as f64).abs();
                let film = c.s.profile & profile::THIN_FILM != 0 && c.s.thin_film.weight > 0.0;
                let ratio = abs / ((if film { REL_FILM } else { REL }) * (e.abs() as f64) + ABS);
                if film {
                    film_ratio[k] = film_ratio[k].max(ratio);
                } else {
                    plain_ratio[k] = plain_ratio[k].max(ratio);
                }
                if e.abs() > 1e-6 {
                    nonzero[k] += 1;
                }
                mag[k] = mag[k].max(e.abs() as f64);
                worst_abs[k] = worst_abs[k].max(abs);
                worst_rel[k] = worst_rel[k].max(abs / (e.abs() as f64).max(1e-3));
                if ratio > worst_ratio[k] {
                    worst_ratio[k] = ratio;
                    worst_at[k] = i;
                }
            }
        }
    }
    println!(
        "layered: backend {:?} ({}), {n} cases, {below} lights below the horizon",
        device.caps().adapter.backend,
        device.caps().adapter.name
    );
    println!("GPU coverage interpolation: worst {worst_coverage_ratio:.3}x bound");
    println!(
        "bound: |gpu - cpu| <= rel * |cpu| + {ABS:e}, rel {REL:e} (thin film active: {REL_FILM:e})"
    );
    println!(
        "{:<10} {:>11} {:>14} {:>14} {:>10} {:>9}",
        "output", "max abs", "max rel(>=1e-3)", "max/bound", "max value", "nonzero"
    );
    for k in 0..3 {
        println!(
            "{:<10} {:>11.3e} {:>14.3e} {:>14.3} {:>10.3e} {:>9}",
            names[k], worst_abs[k], worst_rel[k], worst_ratio[k], mag[k], nonzero[k]
        );
        println!(
            "           thin film active: {:.3}x bound, otherwise {:.3}x bound",
            film_ratio[k], plain_ratio[k]
        );
        if worst_ratio[k] > 1.0 {
            let c = &cases[worst_at[k]];
            let r = layered_reflection(&c.s, c.l, c.v);
            failures.push(format!(
                "{}: worst case {} exceeds the bound ({:.2}x)\n  inputs: {:?}\n  cpu: diffuse {:?} specular {:?} emission {:?}\n  gpu: {:?}",
                names[k],
                worst_at[k],
                worst_ratio[k],
                fields(c),
                r.diffuse,
                r.specular,
                layered_emission(&c.s, c.v),
                &gpu[worst_at[k] * 9..worst_at[k] * 9 + 9]
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(nonfinite, 0);
}
