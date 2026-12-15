//! `shaders::pbr::layered` on the GPU: `layered_reflection` and `layered_emission` against their
//! Rust mirrors, over deterministic pseudo-random surfaces that exercise every branch of the layer
//! stack (metalness 0 / between / 1, subsurface, thin-walled, transmission, coat, fuzz and thin
//! film with the profile bit set or clear and the weight zero or not, below-horizon lights).
//!
//! One table drives both sides: the packed inputs are read off the Rust `SurfaceSample`, and the
//! WGSL that unpacks them is generated from the same list, so the two cannot drift apart.
//!
//! `layered_sample_matches_reflection_quadrature` is the white-furnace gate for the shared
//! sampler: the mean `layered_sample` weight against a full-sphere quadrature of
//! `layered_reflection`.

use conformance::*;
use glam::{Vec3, Vec4};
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

    // A resolved crystal face must agree on both sides, including the share taken from the smooth lobe.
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
    let v4 = |v: Vec4| vec![v.x, v.y, v.z, v.w];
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
            ('f', 4) => format!("vec4f({})", reads.join(", ")),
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

// Catches a `layered_sample` / `layered_pdf` mismatch: the Monte Carlo mean weight must equal the
// integral of `layered_reflection` (the response already includes n·l).
const FURNACE_CASES: usize = 6;
const FURNACE_ROLE: usize = 256;
const FURNACE_Q_PER: usize = 1024;
const FURNACE_M_PER: usize = 512;
const FURNACE_QN: usize = FURNACE_ROLE * FURNACE_Q_PER;
const FURNACE_MN: usize = FURNACE_ROLE * FURNACE_M_PER;
const FURNACE_THREADS: usize = FURNACE_CASES * FURNACE_ROLE * 2;
/// Threads of Monte Carlo partial sums gathered into one batch, for the printed standard error.
const FURNACE_BATCH: usize = 16;

struct FurnaceCase {
    name: &'static str,
    /// Absolute bound on the mean of the three channel |Monte Carlo − quadrature| errors.
    tol: f64,
    /// Lambert's directional albedo is the base colour at every view. `None` for the other cases.
    known: Option<[f64; 3]>,
}

// Tolerances: measured worst mean |error| 0.0009 (snow tilted grain) against batch standard errors of
// 0.0001 to 0.0006 with the PCG hash; 0.004 is about six of the largest standard error. Before the hash
// was fixed the same cases read 0.027 and 0.043, which the old 0.02 bound rightly rejected.
const FURNACE: [FurnaceCase; FURNACE_CASES] = [
    FurnaceCase { name: "lambertian", tol: 0.010, known: Some([0.7, 0.7, 0.7]) },
    FurnaceCase { name: "anisotropic metal", tol: 0.004, known: None },
    FurnaceCase { name: "coated dielectric", tol: 0.004, known: None },
    FurnaceCase { name: "snow tilted grain", tol: 0.004, known: None },
    FurnaceCase { name: "grazing lambertian", tol: 0.020, known: None },
    FurnaceCase { name: "grazing anisotropic metal", tol: 0.004, known: None },
];

const FURNACE_WGSL: &str = r#"
import shaders::surface::{SurfaceSample, surface_default};
import shaders::pbr::layered::{layered_reflection, layered_sample};

const FURNACE_CASES: u32 = __CASES__u;
const FURNACE_ROLE: u32 = __ROLE__u;

@group(1) @binding(0) var<storage, read_write> furnace_out: array<f32>;

fn furnace_pcg(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn furnace_u01(case_id: u32, sample_i: u32, dim: u32) -> f32 {
    // PCG output hash (O'Neill 2014) of the three indices, chained so each depends nonlinearly on
    // the last. The earlier two affine LCG steps made u(dim) = u(0) + a constant (mod 1): the three
    // numbers of one sample lay on a line, and every case whose weight varies read 3 to 5 % high.
    var z = case_id * 0x9E3779B9u + 0xA511E9B3u;
    z = furnace_pcg(z ^ sample_i);
    z = furnace_pcg(z ^ (dim * 0xC2B2AE35u + 0x68E31DA4u));
    return f32(z >> 8u) * (1.0 / 16777216.0);
}

// Full sphere. w is the solid angle of one point. The response is zero where no lobe faces the
// light, including below a shading normal, and non-zero below that normal when a snow grain does.
fn furnace_fib(i: u32, n: u32) -> vec4f {
    let t = (f32(i) + 0.5) / f32(n);
    let z = 1.0 - 2.0 * t;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = 2.39996322972865332 * (f32(i) + 0.5);
    return vec4f(r * cos(phi), r * sin(phi), z, 12.566370614359172 / f32(n));
}

fn furnace_view(case_id: u32) -> vec3f {
    if case_id >= 4u {
        let mu = 0.05;
        return vec3f(sqrt(1.0 - mu * mu), 0.0, mu);
    }
    if case_id == 1u {
        return normalize(vec3f(0.68, 0.22, 0.55));
    }
    if case_id == 2u {
        return normalize(vec3f(0.42, -0.08, 0.72));
    }
    if case_id == 3u {
        return normalize(vec3f(0.30, 0.10, 0.80));
    }
    return normalize(vec3f(0.34, 0.0, 0.80));
}

fn furnace_surface(case_id: u32) -> SurfaceSample {
    var s = surface_default(vec3f(0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));
    if case_id == 2u {
        s.base.color = vec3f(0.55, 0.42, 0.30);
        s.base.weight = 1.0;
        s.base.metalness = 0.0;
        s.base.diffuse_roughness = 0.35;
        s.base.specular_weight = 1.0;
        s.base.specular_color = vec3f(1.0);
        s.base.specular_roughness = 0.40;
        s.base.specular_anisotropy = 0.0;
        s.base.specular_ior = 1.5;
        s.coat.weight = 1.0;
        s.coat.color = vec3f(0.94, 0.97, 0.95);
        s.coat.roughness = 0.32;
        s.coat.anisotropy = 0.0;
        s.coat.ior = 1.5;
        s.coat.darkening = 0.5;
        s.geom.coat_normal = normalize(vec3f(0.16, -0.07, 0.985));
        s.profile = 1u;
        return s;
    }
    if case_id == 3u {
        // Interface tilted ~25° and one grain ~52°, both toward the view, so diffuse and the
        // grain specular extend below the shading normal. Coverage 1, optically deep.
        let ns = normalize(vec3f(0.42, 0.05, 0.91));
        let gn = normalize(vec3f(0.78, 0.14, 0.61));
        s.base.color = vec3f(0.25, 0.18, 0.12);
        s.base.specular_roughness = 0.55;
        s.profile = 32u;
        s.env0.kind = 2u;
        s.env0.coverage = 1.0;
        s.env0.color = vec3f(0.90, 0.92, 0.94);
        s.env0.roughness = 0.40;
        s.env0.ior = 1.31;
        s.env0.thickness = 0.08;
        s.env0.normal = ns;
        s.env0.volume_normal = vec3f(0.0);
        s.env0.scattering = 300.0;
        s.env0.interface_facets[0] = vec4f(gn * 0.58, 0.28);
        s.env0.grain_coverage = vec4f(0.58, 0.0, 0.0, 0.0);
        s.env0.grain_forward = 0.0;
        s.env0.forward = 0.0;
        return s;
    }
    if case_id == 1u || case_id == 5u {
        s.base.weight = 1.0;
        s.base.color = vec3f(0.92, 0.74, 0.46);
        s.base.metalness = 1.0;
        s.base.specular_weight = 1.0;
        s.base.specular_color = vec3f(1.0, 0.88, 0.62);
        s.base.specular_roughness = 0.48;
        s.base.specular_anisotropy = 0.62;
        s.base.diffuse_roughness = 0.0;
        return s;
    }
    s.base.color = vec3f(0.7);
    s.base.weight = 1.0;
    s.base.metalness = 0.0;
    s.base.specular_weight = 0.0;
    s.base.diffuse_roughness = 0.0;
    return s;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
    let id = g.x;
    let per = FURNACE_ROLE * 2u;
    let case_id = id / per;
    var quad = vec3f(0.0);
    var mc = vec3f(0.0);
    if case_id < FURNACE_CASES {
        let local = id - case_id * per;
        let s = furnace_surface(case_id);
        let v = furnace_view(case_id);
        if local < FURNACE_ROLE {
            for (var k = 0u; k < __Q_PER__u; k++) {
                let sample_i = local * __Q_PER__u + k;
                let d = furnace_fib(sample_i, __QN__u);
                let r = layered_reflection(s, d.xyz, v);
                quad += (r.diffuse + r.specular) * d.w;
            }
        } else {
            let thread = local - FURNACE_ROLE;
            for (var k = 0u; k < __M_PER__u; k++) {
                let sample_i = thread * __M_PER__u + k;
                let u = vec3f(
                    furnace_u01(case_id, sample_i, 0u),
                    furnace_u01(case_id, sample_i, 1u),
                    furnace_u01(case_id, sample_i, 2u),
                );
                mc += layered_sample(s, v, u).weight;
            }
        }
    }
    let o = id * 6u;
    furnace_out[o + 0u] = quad.x;
    furnace_out[o + 1u] = quad.y;
    furnace_out[o + 2u] = quad.z;
    furnace_out[o + 3u] = mc.x;
    furnace_out[o + 4u] = mc.y;
    furnace_out[o + 5u] = mc.z;
}
"#;

fn furnace_shader() -> String {
    let src = FURNACE_WGSL
        .replace("__CASES__", &FURNACE_CASES.to_string())
        .replace("__ROLE__", &FURNACE_ROLE.to_string())
        .replace("__Q_PER__", &FURNACE_Q_PER.to_string())
        .replace("__M_PER__", &FURNACE_M_PER.to_string())
        .replace("__QN__", &FURNACE_QN.to_string());
    let mut library = Library::standard();
    library.add("app::furnace", src);
    link(&library, &Link::new("app::furnace"))
        .unwrap_or_else(|e| panic!("{e:?}"))
        .wgsl
}

#[test]
fn layered_sample_matches_reflection_quadrature() {
    assert_eq!(FURNACE_QN, 262_144);
    assert_eq!(FURNACE_MN, 131_072);
    assert_eq!(FURNACE_ROLE % FURNACE_BATCH, 0);
    let device = device();
    let groups = FURNACE_THREADS.div_ceil(64);
    let words = compute(
        &device,
        &furnace_shader(),
        &[],
        FURNACE_THREADS * 6,
        groups as u32,
    )
    .unwrap_or_else(|e| panic!("{e:?}"));
    assert!(device.take_errors().is_empty());
    let gpu: &[f32] = bytemuck::cast_slice(&words);
    assert_eq!(gpu.len(), FURNACE_THREADS * 6);

    println!(
        "layered furnace: backend {:?} ({}), {FURNACE_QN} quadrature points, {FURNACE_MN} samples",
        device.caps().adapter.backend,
        device.caps().adapter.name
    );

    let mut failures = Vec::new();
    for (c, spec) in FURNACE.iter().enumerate() {
        let mut quad = [0.0f64; 3];
        let mut mc_sum = [0.0f64; 3];
        let mut batches = vec![[0.0f64; 3]; FURNACE_ROLE / FURNACE_BATCH];
        for t in 0..FURNACE_ROLE * 2 {
            let o = (c * FURNACE_ROLE * 2 + t) * 6;
            if t < FURNACE_ROLE {
                for k in 0..3 {
                    quad[k] += f64::from(gpu[o + k]);
                }
            } else {
                let mt = t - FURNACE_ROLE;
                for k in 0..3 {
                    let v = f64::from(gpu[o + 3 + k]);
                    mc_sum[k] += v;
                    batches[mt / FURNACE_BATCH][k] += v;
                }
            }
        }
        let mc = [
            mc_sum[0] / FURNACE_MN as f64,
            mc_sum[1] / FURNACE_MN as f64,
            mc_sum[2] / FURNACE_MN as f64,
        ];
        let batch_n = (FURNACE_MN / batches.len()) as f64;
        let mut var = 0.0f64;
        for b in &batches {
            let mut d2 = 0.0;
            for k in 0..3 {
                let mean_b = b[k] / batch_n;
                d2 += (mean_b - mc[k]).powi(2);
            }
            var += d2 / 3.0;
        }
        let se = (var / (batches.len() as f64 - 1.0) / batches.len() as f64).sqrt();
        let err = [
            (mc[0] - quad[0]).abs(),
            (mc[1] - quad[1]).abs(),
            (mc[2] - quad[2]).abs(),
        ];
        let mean_abs = (err[0] + err[1] + err[2]) / 3.0;
        let max_abs = err[0].max(err[1]).max(err[2]);
        let ratio = mean_abs / spec.tol;
        println!(
            "{:<26} quad ({:7.4}, {:7.4}, {:7.4})  mc ({:7.4}, {:7.4}, {:7.4})  delta ({:+.4}, {:+.4}, {:+.4})  mean |error| {:.5} / tolerance {:.5} = {:.3}  max |error| {:.5}  batch se {:.5}",
            spec.name,
            quad[0], quad[1], quad[2],
            mc[0], mc[1], mc[2],
            mc[0] - quad[0], mc[1] - quad[1], mc[2] - quad[2],
            mean_abs, spec.tol, ratio,
            max_abs, se
        );
        if !quad.iter().chain(mc.iter()).all(|v| v.is_finite()) {
            failures.push(format!("{}: non-finite quadrature or Monte Carlo mean", spec.name));
            continue;
        }
        if ratio > 1.0 || max_abs > spec.tol * 2.0 {
            failures.push(format!(
                "{}: mean |error| {:.5} / tolerance {:.5} = {:.3}; max |error| {:.5} (bound {:.5})",
                spec.name,
                mean_abs,
                spec.tol,
                ratio,
                max_abs,
                spec.tol * 2.0
            ));
        }
        if let Some(known) = spec.known {
            let mut known_err = 0.0f64;
            for k in 0..3 {
                known_err = known_err.max((quad[k] - known[k]).abs());
            }
            // Head-on Lambert with specular weight 0 integrates to the base colour.
            const KNOWN_TOL: f64 = 0.012;
            if known_err > KNOWN_TOL {
                failures.push(format!(
                    "{}: quadrature {:?} misses the Lambert integral {known:?} by {known_err:.5} (bound {KNOWN_TOL})",
                    spec.name, quad
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
