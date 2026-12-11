//! `shaders::color::tonemap` on the GPU: every operator, the sRGB transfer functions and the
//! luminance function against the Rust mirror, over a deterministic sweep.

use conformance::*;
use glam::Vec3;
use shaders::color::{
    TONEMAP,
    tonemap::{self, Operator},
};

const N: usize = 4096;
/// Results per input: six operators, `srgb_encode`, `srgb_decode`, luminance.
const FUNCS: usize = 9;
const NAMES: [&str; FUNCS] = ["reinhard_luminance", "aces_fitted", "khronos_pbr_neutral", "somewhat_boring_display_transform", "agx", "exponential", "srgb_encode", "srgb_decode", "luminance"];

/// 4096 inputs: exact zero and greys, a log sweep per channel (1e-4..1e4, independent exponents
/// per channel), uniform colours in [0, 1] (the display-referred region, where the toes and
/// knees are), and uniform colours in [0, 8].
fn inputs() -> Vec<[f32; 4]> {
    let mut rng = Rng(0x5eed_c0102);
    let mut v: Vec<[f32; 4]> = vec![[0.0; 4]];
    for i in 0..1023 {
        let g = 10f64.powf(-4.0 + 8.0 * i as f64 / 1022.0) as f32;
        v.push([g, g, g, 0.0]);
    }
    let log = |rng: &mut Rng| 10f64.powf(-4.0 + 8.0 * rng.unit()) as f32;
    for _ in 0..1024 {
        v.push([log(&mut rng), log(&mut rng), log(&mut rng), 0.0]);
    }
    for _ in 0..1024 {
        v.push([rng.unit() as f32, rng.unit() as f32, rng.unit() as f32, 0.0]);
    }
    while v.len() < N {
        v.push([(rng.unit() * 8.0) as f32, (rng.unit() * 8.0) as f32, (rng.unit() * 8.0) as f32, 0.0]);
    }
    v
}

fn shader() -> String {
    let mut s = String::from(
        "@group(1) @binding(0) var<storage, read> inputs: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> out: array<vec4f>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let c = inputs[i].xyz;
    let o = i * 9u;
    out[o + 0u] = vec4f(tonemap_reinhard_luminance(c), 0.0);
    out[o + 1u] = vec4f(tonemap_aces_fitted(c), 0.0);
    out[o + 2u] = vec4f(tonemap_khronos_pbr_neutral(c), 0.0);
    out[o + 3u] = vec4f(tonemap_somewhat_boring_display_transform(c), 0.0);
    out[o + 4u] = vec4f(tonemap_agx(c), 0.0);
    out[o + 5u] = vec4f(tonemap_exponential(c), 0.0);
    out[o + 6u] = vec4f(srgb_encode(c), 0.0);
    out[o + 7u] = vec4f(srgb_decode(c), 0.0);
    out[o + 8u] = vec4f(luminance_rec709(c), 0.0, 0.0, 0.0);
}
",
    );
    s.push_str(TONEMAP);
    s
}

fn cpu(input: Vec3) -> [Vec3; FUNCS] {
    let mut out = [Vec3::ZERO; FUNCS];
    for (i, op) in Operator::ALL.iter().enumerate() {
        out[i] = op.apply(input);
    }
    out[6] = tonemap::srgb_encode(input);
    out[7] = tonemap::srgb_decode(input);
    out[8] = Vec3::new(tonemap::luminance_rec709(input), 0.0, 0.0);
    out
}

/// Per-function worst case: (max abs error, max ulp error).
#[derive(Clone, Copy, Default)]
struct Worst {
    abs: f64,
    ulps: f64,
    /// Worst absolute error among results that are not tiny (>= 1e-3), where ulps mean something.
    ulps_nontrivial: f64,
    exact: usize,
    total: usize,
}

#[test]
fn tonemap_matches_the_cpu_mirror() {
    let device = device();
    let data = inputs();
    assert_eq!(data.len(), N);
    // The shader gets the library appended by us; `compute` appends the precision library too.
    let out_words = N * FUNCS * 4;
    let words = compute(&device, &shader(), &[Input::Storage(bytemuck::cast_slice(&data))], out_words, (N / 64) as u32).unwrap();
    assert!(device.take_errors().is_empty());
    let gpu: &[f32] = bytemuck::cast_slice(&words);

    let mut worst = [Worst::default(); FUNCS];
    let mut where_worst = [(0usize, 0.0f64); FUNCS];
    for (i, inp) in data.iter().enumerate() {
        let expect = cpu(Vec3::new(inp[0], inp[1], inp[2]));
        for f in 0..FUNCS {
            let channels = if f == FUNCS - 1 { 1 } else { 3 };
            for c in 0..channels {
                let g = gpu[(i * FUNCS + f) * 4 + c];
                let e = expect[f][c];
                assert!(g.is_finite(), "{} input {inp:?}: GPU gave {g}", NAMES[f]);
                let abs = (g as f64 - e as f64).abs();
                let ulps = abs / ulp(e).max(f64::MIN_POSITIVE);
                let w = &mut worst[f];
                w.total += 1;
                w.exact += (g.to_bits() == e.to_bits()) as usize;
                if abs > w.abs {
                    w.abs = abs;
                    where_worst[f] = (i, abs);
                }
                w.ulps = w.ulps.max(ulps);
                if e.abs() >= 1e-3 {
                    w.ulps_nontrivial = w.ulps_nontrivial.max(ulps);
                }
            }
        }
    }

    println!("backend {:?}", device.caps().adapter.backend);
    println!("{:<36} {:>10} {:>12} {:>10} {:>10}", "function", "max abs", "max ulp(>=1e-3)", "max ulp", "bit-exact");
    for f in 0..FUNCS {
        let w = worst[f];
        println!("{:<36} {:>10.3e} {:>12.1} {:>10.1} {:>5}/{}", NAMES[f], w.abs, w.ulps_nontrivial, w.ulps, w.exact, w.total);
        let (i, _) = where_worst[f];
        println!("    worst at input {:?}", data[i]);
    }

    for f in 0..FUNCS {
        let w = worst[f];
        let (abs_tol, ulp_tol) = TOLERANCE[f];
        // Unbounded results (luminance) are judged in ulps, display-range results in absolute error.
        if abs_tol.is_finite() {
            assert!(w.abs <= abs_tol, "{}: max abs error {:e} > {abs_tol:e}", NAMES[f], w.abs);
        }
        if ulp_tol.is_finite() {
            assert!(w.ulps_nontrivial <= ulp_tol, "{}: max ulp error {} > {ulp_tol}", NAMES[f], w.ulps_nontrivial);
        }
    }
}

/// (max absolute error, max ulp error on results >= 1e-3); infinity = not checked. Measured on
/// Metal (M3 Max), 4096 inputs, max abs / max ulp: reinhard 2.4e-7 / 4, aces 4.8e-7, neutral
/// 1.8e-7, somewhat-boring 7.6e-7, agx 1.6e-5, srgb_encode 1.2e-7 / 9, srgb_decode 2.4e-7 / 9,
/// luminance 2 ulp.
///
/// The results are not bit-identical to the CPU (the GPU's exp/pow/log2 and fused multiply-adds
/// differ), so ulps are only meaningful where there is no cancellation: the operators with
/// subtractions near zero (ACES toe, Neutral offset, SomewhatBoring mixes) show hundreds of
/// ulps at tiny outputs with sub-1e-6 absolute error, and are bounded in absolute terms. The
/// absolute bounds are about 2.5x the measurement, and far below display quantisation (one
/// 16-bit step is 1.5e-5, one 10-bit step 9.8e-4, one 8-bit step 3.9e-3). AgX is the loosest:
/// log2, a degree-6 polynomial and `pow(., 2.2)` chain, which amplifies a few-ulp log2 difference
/// to 1.6e-5 (about one 16-bit step) in the worst case; bound 5e-5 (3 steps of 16 bits, 0.05 of an
/// 10-bit step).
const TOLERANCE: [(f64, f64); FUNCS] = [
    (1e-6, 16.0),                // reinhard_luminance: arithmetic only
    (2e-6, f64::INFINITY),       // aces_fitted
    (1e-6, f64::INFINITY),       // khronos_pbr_neutral
    (2e-6, f64::INFINITY),       // somewhat_boring_display_transform
    (5e-5, f64::INFINITY),       // agx
    (1e-6, f64::INFINITY),       // exponential: subtraction near black
    (5e-7, 32.0),                // srgb_encode
    (1e-6, 32.0),                // srgb_decode
    (f64::INFINITY, 8.0),        // luminance: unbounded, so ulps only
];
