//! `shaders::pbr::layered::layered_indirect` on the GPU against its Rust mirror, over the same
//! deterministic pseudo-random surfaces as `layered.rs` (every branch of the layer stack: metalness
//! 0 / between / 1, subsurface, thin-walled, transmission, coat, fuzz and thin film with the profile
//! bit set or clear and the weight zero or not), seen from random directions, a seventh of them from
//! behind the shading normal.
//!
//! One table drives both sides: the packed inputs are read off the Rust `SurfaceSample`, and the
//! WGSL that unpacks them is generated from the same list, so the two cannot drift apart.

use conformance::*;
use glam::{Vec3, Vec4};
use shaders::compose::{Library, Link, link};
use shaders::pbr::layered::{IndirectLobe, IndirectQuery, layered_indirect};
use shaders::surface::{EnvLayer, SurfaceSample, env, profile};

const CASES: usize = 4096;
/// Relative and absolute parts of the bound: `|gpu - cpu| <= rel * |cpu| + ABS`, with `rel` the
/// `REL_FILM` for cases whose thin film is active and `REL` otherwise (the same bounds as
/// `layered.rs`; the measured margin is printed by the test).
const REL_FILM: f64 = 1e-3;
const REL: f64 = 1e-4;
const ABS: f64 = 1e-6;

struct Case {
    s: SurfaceSample,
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
    let mut s = SurfaceSample::openpbr_default(Vec3::ZERO, n, t);
    s.base.color = Vec3::new(0.32, 0.24, 0.16);
    s.base.specular_roughness = 0.45;
    s.coat.weight = 0.5;
    s.coat.roughness = 0.3;
    s.env0 = EnvLayer::snow(coverage, Vec3::new(0.86, 0.88, 0.9), 0.45, thickness);
    s.env1.kind = env::NONE;
    s.profile = profile::COAT | profile::ENV;
    Case { s, v }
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

    // A resolved crystal face must agree on both sides, including the indirect lobe it shifts.
    let mut crystal = targeted_case(1.0, 0.55, 0.08);
    let face = Vec3::new(0.2, 0.05, 1.0).normalize();
    crystal.s.env0.normal = face;
    crystal.s.env0.interface_facets[0] = (face * 0.22).extend(0.09);
    cases[k] = crystal;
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
        // A seventh of the views are from behind the shading normal (it flips toward the viewer).
        let behind = r.below(7) == 0;
        let v = loop {
            let v = unit_vec(&mut r);
            if behind && v.dot(n) < -0.05 || !behind && v.dot(n) > 0.05 {
                break v;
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
        // kinds are validation failures and deliberately never generated as conforming input.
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
        out.push(Case { s, v });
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
    let v4 = |v: Vec4| vec![v.x, v.y, v.z, v.w];
    vec![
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
        ("s.profile", 'u', f(s.profile as f32)),
    ]
}

fn pack(c: &Case) -> Vec<f32> {
    fields(c).into_iter().flat_map(|(_, _, v)| v).collect()
}

/// Floats per output lobe: weight (3), roughness (1), dir (3).
const LOBE: usize = 7;
/// Lobes, in the order of `IndirectQuery`.
const LOBES: [&str; 6] = ["diffuse", "fuzz", "specular", "coat", "env0", "env1"];
const OUT: usize = LOBE * 6;

/// The root module: unpacks a case, calls `layered_indirect`, writes `OUT` floats.
fn root(stride: usize, layout: &[(&'static str, char, Vec<f32>)]) -> String {
    let mut s = String::from(
        "import shaders::surface::{SurfaceSample, surface_default};
import shaders::pbr::layered::{layered_indirect};

@group(1) @binding(0) var<storage, read> inputs: array<f32>;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let b = i * ",
    );
    s.push_str(&format!("{stride}u;\n"));
    s.push_str("    var v = vec3f(0.0, 0.0, 1.0);\n");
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
            ('f', 4) => format!("vec4f({})", reads.join(", ")),
            ('u', 1) => format!("u32({})", reads[0]),
            ('b', 1) => format!("({} > 0.5)", reads[0]),
            _ => unreachable!(),
        };
        s.push_str(&format!("    {name} = {rhs};\n"));
        k += vals.len();
    }
    assert_eq!(k, stride);
    s.push_str("    s.geom.geometric_normal = s.geom.normal;\n    let q = layered_indirect(s, v);\n    let o = i * ");
    s.push_str(&format!("{OUT}u;\n"));
    for (li, lobe) in LOBES.iter().enumerate() {
        let o = li * LOBE;
        s.push_str(&format!(
            "    out[o + {}u] = q.{lobe}.weight.x; out[o + {}u] = q.{lobe}.weight.y; out[o + {}u] = q.{lobe}.weight.z; out[o + {}u] = q.{lobe}.roughness; out[o + {}u] = q.{lobe}.dir.x; out[o + {}u] = q.{lobe}.dir.y; out[o + {}u] = q.{lobe}.dir.z;\n",
            o,
            o + 1,
            o + 2,
            o + 3,
            o + 4,
            o + 5,
            o + 6
        ));
    }
    s.push_str("}\n");
    s
}

fn linked(stride: usize, layout: &[(&'static str, char, Vec<f32>)]) -> String {
    let mut library = Library::standard();
    library.add("app::conformance", root(stride, layout));
    link(&library, &Link::new("app::conformance"))
        .unwrap_or_else(|e| panic!("{e:?}"))
        .wgsl
}

fn lobe_floats(l: &IndirectLobe) -> [f32; LOBE] {
    [
        l.weight.x,
        l.weight.y,
        l.weight.z,
        l.roughness,
        l.dir.x,
        l.dir.y,
        l.dir.z,
    ]
}

fn query_floats(q: &IndirectQuery) -> Vec<f32> {
    [q.diffuse, q.fuzz, q.specular, q.coat, q.env0, q.env1]
        .iter()
        .flat_map(lobe_floats)
        .collect()
}

#[test]
fn linked_layered_indirect_matches_the_cpu_mirror() {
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
        groups * 64 * OUT,
        groups as u32,
    )
    .unwrap();
    assert!(device.take_errors().is_empty());
    let gpu: &[f32] = bytemuck::cast_slice(&words);

    // The first five cases differ only in coverage. Verify horizontal interpolation directly on
    // the GPU lobes as well as through the mirror comparison below. Directions and roughness are
    // constant across these five cases, so every output word is linear in coverage here.
    let mut worst_coverage_ratio = 0.0f64;
    for i in 1..4 {
        let coverage = cases[i].s.env0.coverage;
        for word in 0..OUT {
            let end0 = gpu[word];
            let end1 = gpu[4 * OUT + word];
            let got = gpu[i * OUT + word];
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
    // and out-of-range coverage, infinite depth or NaN roughness. Every lobe weight must be
    // exactly zero on GPU as on CPU.
    for i in contract_violations {
        for lobe in 0..6 {
            assert!(
                gpu[i * OUT + lobe * LOBE..i * OUT + lobe * LOBE + 3]
                    .iter()
                    .all(|&x| x == 0.0),
                "contract-violation case {i} lobe {lobe} was not poisoned: {:?}",
                &gpu[i * OUT + lobe * LOBE..i * OUT + lobe * LOBE + 3]
            );
        }
    }

    // Per lobe and per kind of value (weight, roughness, dir).
    let kinds = ["weight", "roughness", "dir"];
    let kind_of = |j: usize| match j {
        0..=2 => 0,
        3 => 1,
        _ => 2,
    };
    let mut worst_ratio = [[0.0f64; 3]; 6];
    let mut worst_abs = [[0.0f64; 3]; 6];
    let mut worst_at = [[0usize; 3]; 6];
    let (mut film_ratio, mut plain_ratio) = (0.0f64, 0.0f64);
    let mut nonzero = [0usize; 6];
    let (mut nonfinite, mut behind, mut film_cases) = (0usize, 0usize, 0usize);
    let mut failures = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let q = layered_indirect(&c.s, c.v);
        let expect = query_floats(&q);
        let film = c.s.profile & profile::THIN_FILM != 0 && c.s.thin_film.weight > 0.0;
        if c.v.dot(c.s.geom.normal) < 0.0 {
            behind += 1;
        }
        if film {
            film_cases += 1;
        }
        for (k, &e) in expect.iter().enumerate() {
            let g = gpu[i * OUT + k];
            let (lobe, j) = (k / LOBE, k % LOBE);
            if !g.is_finite() || !e.is_finite() {
                nonfinite += 1;
                failures.push(format!(
                    "case {i} {}[{j}]: non-finite (gpu {g}, cpu {e})",
                    LOBES[lobe]
                ));
                continue;
            }
            let abs = (g as f64 - e as f64).abs();
            let ratio = abs / ((if film { REL_FILM } else { REL }) * (e.abs() as f64) + ABS);
            if film {
                film_ratio = film_ratio.max(ratio);
            } else {
                plain_ratio = plain_ratio.max(ratio);
            }
            if kind_of(j) == 0 && e.abs() > 1e-6 {
                nonzero[lobe] += 1;
            }
            let kd = kind_of(j);
            worst_abs[lobe][kd] = worst_abs[lobe][kd].max(abs);
            if ratio > worst_ratio[lobe][kd] {
                worst_ratio[lobe][kd] = ratio;
                worst_at[lobe][kd] = i;
            }
        }
    }
    println!(
        "layered_indirect: backend {:?} ({}), {n} cases, {behind} viewed from behind the normal, {film_cases} with a thin film active",
        device.caps().adapter.backend,
        device.caps().adapter.name
    );
    println!("GPU coverage interpolation: worst {worst_coverage_ratio:.3}x bound");
    println!(
        "bound: |gpu - cpu| <= rel * |cpu| + {ABS:e}, rel {REL:e} (thin film active: {REL_FILM:e})"
    );
    println!(
        "{:<10} {:<10} {:>11} {:>11}",
        "lobe", "value", "max abs", "max/bound"
    );
    for lobe in 0..6 {
        for kd in 0..3 {
            println!(
                "{:<10} {:<10} {:>11.3e} {:>11.3}",
                LOBES[lobe], kinds[kd], worst_abs[lobe][kd], worst_ratio[lobe][kd]
            );
            if worst_ratio[lobe][kd] > 1.0 {
                let i = worst_at[lobe][kd];
                let c = &cases[i];
                failures.push(format!(
                    "{} {}: worst case {i} exceeds the bound ({:.2}x)\n  inputs: {:?}\n  cpu: {:?}\n  gpu: {:?}",
                    LOBES[lobe],
                    kinds[kd],
                    worst_ratio[lobe][kd],
                    fields(c),
                    query_floats(&layered_indirect(&c.s, c.v)),
                    &gpu[i * OUT..(i + 1) * OUT]
                ));
            }
        }
    }
    println!(
        "worst/bound: thin film active {film_ratio:.3}, otherwise {plain_ratio:.3}; cases with a non-zero weight: diffuse {}, fuzz {}, specular {}, coat {}, env0 {}, env1 {}",
        nonzero[0], nonzero[1], nonzero[2], nonzero[3], nonzero[4], nonzero[5]
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(nonfinite, 0);
}
