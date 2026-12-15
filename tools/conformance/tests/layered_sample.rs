//! Catches grain-cosine samples below the base normal being dropped inside `layered_sample`
//! while `layered_pdf` still lists them. The path tracer rejects those directions itself, against
//! the geometric normal; doing it again in the BSDF zeroes a wedge the BRDF still reflects and
//! makes the sample pdf disagree with the mixture. The GPU integrates `layered_reflection` by
//! uniform sphere samples and by `layered_sample`, with the same geometric indicator. No CPU BRDF.

use conformance::{compute, device};
use shaders::compose::{link, Library, Link};

const N: usize = 8192;
const CASES: usize = 8;
const STRIDE: usize = 7;

fn shader() -> String {
    let src = format!(
        r#"
import shaders::surface::{{SurfaceSample, surface_default, EnvLayer, ENV_SNOW, PROFILE_ENV}};
import shaders::pbr::layered::{{layered_reflection, layered_sample, layered_pdf}};

const PI: f32 = 3.141592653589793;
const N: u32 = {n}u;

@group(1) @binding(0) var<storage, read_write> out: array<f32>;

fn pcg(v: u32) -> u32 {{
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}}

fn rnd(state: ptr<function, u32>) -> f32 {{
    *state = pcg(*state);
    return f32(*state >> 8u) * (1.0 / 16777216.0);
}}

fn finite(x: f32) -> bool {{
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}}

fn lum(c: vec3f) -> f32 {{
    return c.x + c.y + c.z;
}}

fn sphere_dir(u: vec2f) -> vec3f {{
    let z = 1.0 - 2.0 * u.x;
    let r = sqrt(max(0.0, 1.0 - z * z));
    let phi = 2.0 * PI * u.y;
    return vec3f(r * cos(phi), r * sin(phi), z);
}}

fn snow_layer(coverage: f32, normal: vec3f, face: vec3f, grain: f32, area: f32, rough: f32) -> EnvLayer {{
    var e: EnvLayer;
    e.kind = ENV_SNOW;
    e.coverage = coverage;
    e.color = vec3f(0.82, 0.86, 0.90);
    e.roughness = 0.4;
    e.ior = 1.31;
    e.thickness = 0.2;
    e.normal = normal;
    e.volume_normal = vec3f(0.0);
    e.scattering = 2500.0;
    e.interface_facets[0] = vec4f(face * area, rough);
    e.grain_coverage = vec4f(grain, 0.0, 0.0, 0.0);
    e.grain_forward = 0.0;
    e.forward = 0.0;
    return e;
}}

struct Case {{
    ng: vec3f,
    face_a: vec3f,
    face_b: vec3f,
    s: SurfaceSample,
}}

fn make_case(id: u32) -> Case {{
    var s = surface_default(vec3f(0.0), vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));
    s.base.color = vec3f(0.22, 0.08, 0.05);
    s.base.specular_roughness = 0.55;
    s.profile = PROFILE_ENV;
    var ng = vec3f(0.0, 0.0, 1.0);
    var face_a = vec3f(0.0, 0.0, 1.0);
    var face_b = vec3f(0.0, 0.0, 1.0);
    if id == 1u {{
        face_a = normalize(vec3f(0.90, 0.04, 0.35));
        ng = normalize(vec3f(0.50, 0.0, 0.866));
        s.env0 = snow_layer(1.0, vec3f(0.0), face_a, 0.70, 0.40, 0.50);
    }} else if id == 2u {{
        face_a = normalize(vec3f(0.88, 0.05, 0.40));
        face_b = normalize(vec3f(-0.86, 0.08, 0.42));
        ng = face_b;
        s.env0 = snow_layer(1.0, face_a, face_a, 0.45, 0.40, 0.50);
        s.env1 = snow_layer(1.0, face_b, face_b, 0.45, 0.40, 0.50);
    }} else if id == 3u {{
        face_a = normalize(vec3f(0.92, 0.0, 0.32));
        s.env0 = snow_layer(0.35, vec3f(0.0), face_a, 1.0, 0.45, 0.50);
    }} else if id == 4u {{
        // Grain coverage 1: the shading-normal cosine has no weight left. Rejecting
        // against that normal would drop the whole tilted lobe.
        face_a = normalize(vec3f(0.94, 0.02, 0.34));
        ng = normalize(vec3f(0.50, 0.0, 0.866));
        s.env0 = snow_layer(1.0, face_a, face_a, 1.0, 0.55, 0.48);
    }} else if id == 5u {{
        // No facets. The diffuse lobe is the tilted interface (the volume inherits it).
        face_a = normalize(vec3f(0.88, 0.0, 0.475));
        ng = normalize(vec3f(0.42, 0.0, 0.908));
        s.env0 = snow_layer(1.0, face_a, vec3f(0.0), 0.0, 0.0, 0.5);
    }} else if id == 6u {{
        // Specular facet only. Diffuse stays on the shading normal; the facet GGX
        // still has to return directions below that normal.
        face_a = normalize(vec3f(0.93, 0.0, 0.37));
        ng = normalize(vec3f(0.45, 0.0, 0.893));
        s.env0 = snow_layer(1.0, vec3f(0.0), face_a, 0.0, 0.72, 0.62);
    }} else if id == 7u {{
        face_a = normalize(vec3f(0.91, 0.04, 0.41));
        face_b = normalize(vec3f(-0.90, 0.06, 0.43));
        ng = normalize(vec3f(0.15, 0.0, 0.989));
        s.env0 = snow_layer(1.0, face_a, face_a, 0.95, 0.42, 0.50);
        s.env1 = snow_layer(1.0, face_b, face_b, 0.95, 0.42, 0.50);
    }}
    s.geom.geometric_normal = ng;
    return Case(ng, face_a, face_b, s);
}}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {{
    let id = g.x;
    if id >= {cases}u * N {{ return; }}
    let case_id = id / N;
    let i = id - case_id * N;
    let c = make_case(case_id);
    let v = normalize(vec3f(0.15, 0.04, 1.0));
    let base_n = vec3f(0.0, 0.0, 1.0);

    var state = 1u + i * 2u + case_id * 100003u;
    let l = sphere_dir(vec2f(rnd(&state), rnd(&state)));
    var sphere = 0.0;
    if dot(c.ng, l) > 0.0 {{
        let r = layered_reflection(c.s, l, v);
        sphere = lum(r.diffuse + r.specular) * (4.0 * PI);
    }}

    let scatter = layered_sample(c.s, v, vec3f(rnd(&state), rnd(&state), rnd(&state)));
    var est = 0.0;
    var pdf_err = 0.0;
    var below = 0.0;
    var below_a = 0.0;
    var below_b = 0.0;
    var accepted = 0.0;
    if scatter.pdf > 0.0 && finite(scatter.pdf) && finite(scatter.weight.x) && finite(scatter.weight.y) && finite(scatter.weight.z) {{
        accepted = 1.0;
        let listed = layered_pdf(c.s, v, scatter.dir);
        pdf_err = abs(scatter.pdf - listed);
        if dot(c.ng, scatter.dir) > 0.0 {{
            est = lum(scatter.weight);
        }}
        if dot(base_n, scatter.dir) <= 0.0 {{
            below = 1.0;
            if dot(c.face_a, scatter.dir) > dot(c.face_b, scatter.dir) {{
                below_a = 1.0;
            }} else {{
                below_b = 1.0;
            }}
        }}
    }}
    if !finite(sphere) || !finite(est) {{
        sphere = -1.0;
        est = -1.0;
    }}
    let o = id * {stride}u;
    out[o + 0u] = sphere;
    out[o + 1u] = est;
    out[o + 2u] = pdf_err;
    out[o + 3u] = below;
    out[o + 4u] = below_a;
    out[o + 5u] = below_b;
    out[o + 6u] = accepted;
}}
"#,
        n = N,
        cases = CASES,
        stride = STRIDE,
    );
    let mut library = Library::standard();
    library.add("app::snow_sample", src);
    link(&library, &Link::new("app::snow_sample"))
        .unwrap_or_else(|e| panic!("{e:?}"))
        .wgsl
}

struct Stats {
    reference: f64,
    sampled: f64,
    pdf_err: f64,
    below: f64,
    below_a: f64,
    below_b: f64,
    accepted: f64,
    non_finite: u32,
}

fn stats(gpu: &[f32], case_id: usize) -> Stats {
    let mut s = Stats {
        reference: 0.0,
        sampled: 0.0,
        pdf_err: 0.0,
        below: 0.0,
        below_a: 0.0,
        below_b: 0.0,
        accepted: 0.0,
        non_finite: 0,
    };
    for i in 0..N {
        let o = (case_id * N + i) * STRIDE;
        let reference = gpu[o] as f64;
        let sampled = gpu[o + 1] as f64;
        if reference < 0.0 || sampled < 0.0 {
            s.non_finite += 1;
            continue;
        }
        s.reference += reference;
        s.sampled += sampled;
        s.pdf_err = s.pdf_err.max(gpu[o + 2] as f64);
        s.below += gpu[o + 3] as f64;
        s.below_a += gpu[o + 4] as f64;
        s.below_b += gpu[o + 5] as f64;
        s.accepted += gpu[o + 6] as f64;
    }
    let n = (N as u32 - s.non_finite) as f64;
    s.reference /= n;
    s.sampled /= n;
    s
}

fn agree(name: &str, s: &Stats) {
    let scale = s.reference.abs().max(s.sampled.abs()).max(1.0);
    let err = (s.reference - s.sampled).abs();
    assert!(
        s.non_finite == 0,
        "{name}: {} non-finite estimates",
        s.non_finite
    );
    assert!(
        s.pdf_err < 1e-4,
        "{name}: sample pdf disagrees with layered_pdf by {}",
        s.pdf_err
    );
    assert!(
        s.accepted > (N as f64) * 0.5,
        "{name}: only {} of {N} samples were accepted",
        s.accepted
    );
    // Uniform-sphere integration of a rough snow lobe. A dropped grain hemisphere misses far
    // more than this. Measured on Metal after the support fix; the bound is several times that gap.
    assert!(
        err < 0.08 * scale,
        "{name}: geometric-hemisphere integral {:.4} vs BSDF samples {:.4} (abs {err:.4})",
        s.reference,
        s.sampled
    );
}

#[test]
fn snow_mixture_pdf_matches_samples_including_geometric_rejection() {
    let device = device();
    let threads = CASES * N;
    let groups = threads.div_ceil(64);
    let words = compute(&device, &shader(), &[], groups * 64 * STRIDE, groups as u32).unwrap();
    let errors = device.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    let gpu: &[f32] = bytemuck::cast_slice(&words);

    let plain = stats(gpu, 0);
    let grain = stats(gpu, 1);
    let both = stats(gpu, 2);
    let partial = stats(gpu, 3);
    let full_grain = stats(gpu, 4);
    let volume = stats(gpu, 5);
    let facet = stats(gpu, 6);
    let both_high = stats(gpu, 7);
    agree("zero details", &plain);
    agree("tilted grain", &grain);
    agree("both snow slots", &both);
    agree("partial coverage", &partial);
    agree("full grain coverage", &full_grain);
    agree("tilted volume", &volume);
    agree("tilted facet", &facet);
    agree("both slots high coverage", &both_high);

    assert_eq!(
        plain.below, 0.0,
        "zero-detail cosine and GGX must stay above the base normal, got {}",
        plain.below
    );
    assert!(
        grain.below > (N as f64) * 0.02,
        "tilted grain cosine must return directions below the base normal, got {} of {N}",
        grain.below
    );
    assert!(
        both.below_a > (N as f64) * 0.01 && both.below_b > (N as f64) * 0.01,
        "both slots must sample below the base normal (env0 {}, env1 {})",
        both.below_a,
        both.below_b
    );
    let ratio = both.below_a / both.below_b.max(1.0);
    assert!(
        ratio > 0.25 && ratio < 4.0,
        "the two grain hemispheres should be sampled together, env0 {} env1 {}",
        both.below_a,
        both.below_b
    );
    assert!(
        full_grain.below > (N as f64) * 0.08,
        "full grain coverage must still return the tilted lobe, got {} of {N}",
        full_grain.below
    );
    assert!(
        volume.below > (N as f64) * 0.08,
        "a tilted volume lobe must return directions below the shading normal, got {} of {N}",
        volume.below
    );
    assert!(
        facet.below > (N as f64) * 0.01,
        "a tilted facet must return directions below the shading normal, got {} of {N}",
        facet.below
    );
    assert!(
        both_high.below_a > (N as f64) * 0.02 && both_high.below_b > (N as f64) * 0.02,
        "high coverage on both slots must sample below the shading normal (env0 {}, env1 {})",
        both_high.below_a,
        both_high.below_b
    );
    let high_ratio = both_high.below_a / both_high.below_b.max(1.0);
    assert!(
        high_ratio > 0.25 && high_ratio < 4.0,
        "high-coverage slots should be sampled together, env0 {} env1 {}",
        both_high.below_a,
        both_high.below_b
    );
}
