//! `determinism` on the GPU (decision 0007): the WGSL twin must give the CPU's bits exactly,
//! on every backend (integer arithmetic only, so no exceptions as in 0004).

use conformance::*;
use determinism::*;

const N: usize = 65_536;

fn inputs() -> Vec<[u32; 4]> {
    let mut rng = Rng(0xd37e);
    let mut v: Vec<[u32; 4]> = (0..N - 8).map(|_| [0; 4].map(|_| (rng.unit() * 4_294_967_296.0) as u32)).collect();
    // Edge words: zero, all ones, single bits, and neighbouring small keys.
    v.extend([[0; 4], [u32::MAX; 4], [1, 0, 0, 0], [0, 0, 0, 1 << 31], [0, 1, 2, 3], [0, 1, 2, 4], [u32::MAX, 0, u32::MAX, 0], [7; 4]]);
    v
}

#[test]
fn pcg4d_seeds_and_unit_floats_match_the_cpu_bit_for_bit() {
    let device = device();
    let input = inputs();
    let source = format!(
        "
@group(1) @binding(0) var<storage, read> input: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let i = g.x;
    if (i >= arrayLength(&input)) {{ return; }}
    let v = input[i];
    let h = pcg4d(v);
    let m = seed_mix(v.xy, v.z, v.w, v.x ^ v.y);
    let d = seed_derive(v.xy, v.z, v.w, v.x ^ v.y);
    let u = seed_random_unit(v.xy, v.z, v.w, v.x ^ v.y);
    let o = i * 14u;
    out[o] = h.x; out[o + 1u] = h.y; out[o + 2u] = h.z; out[o + 3u] = h.w;
    out[o + 4u] = m.x; out[o + 5u] = m.y; out[o + 6u] = m.z; out[o + 7u] = m.w;
    out[o + 8u] = d.x; out[o + 9u] = d.y;
    out[o + 10u] = bitcast<u32>(u.x); out[o + 11u] = bitcast<u32>(u.y);
    out[o + 12u] = bitcast<u32>(u.z); out[o + 13u] = bitcast<u32>(u.w);
}}
{}",
        WGSL
    );
    let out = compute(&device, &source, &[Input::Storage(bytemuck::cast_slice(&input))], N * 14, (N as u32).div_ceil(64)).expect("compute");
    let mut differ = 0;
    for (i, v) in input.iter().enumerate() {
        let seed = Seed::from_words([v[0], v[1]]);
        let (tag, a, b) = (v[2], v[3], v[0] ^ v[1]);
        let mut expected = Vec::with_capacity(14);
        expected.extend(pcg4d(*v));
        expected.extend(seed.mix(tag, a, b));
        expected.extend(seed.derive(tag, a, b).words());
        expected.extend(seed.random_unit(tag, a, b).map(f32::to_bits));
        if out[i * 14..i * 14 + 14] != expected[..] {
            differ += 1;
            if differ <= 3 {
                eprintln!("input {v:x?}: GPU {:x?}, CPU {expected:x?}", &out[i * 14..i * 14 + 14]);
            }
        }
    }
    eprintln!("{} inputs on {:?}: {differ} differ", input.len(), device.caps().adapter.backend);
    assert_eq!(differ, 0);
}
