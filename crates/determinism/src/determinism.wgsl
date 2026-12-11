// ---- determinism (decision 0007): the frozen pcg4d hash, seeds and unit floats ----
// Bit-identical to the Rust functions of the same names (checked in tools/conformance).

fn pcg4d(v_in: vec4<u32>) -> vec4<u32> {
    var v = v_in * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> vec4<u32>(16u);
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

// A seed is vec2<u32>(lo, hi).
fn seed_mix(seed: vec2<u32>, tag: u32, a: u32, b: u32) -> vec4<u32> {
    let r = pcg4d(vec4<u32>(seed.x, seed.y, tag, a));
    return pcg4d(vec4<u32>(r.x, r.y, r.z ^ b, r.w));
}

fn seed_derive(seed: vec2<u32>, tag: u32, a: u32, b: u32) -> vec2<u32> {
    return seed_mix(seed, tag, a, b).xy;
}

fn unit_f32(x: u32) -> f32 {
    return f32(x >> 8u) * (1.0 / 16777216.0);
}

fn seed_random_unit(seed: vec2<u32>, tag: u32, a: u32, b: u32) -> vec4<f32> {
    let r = seed_mix(seed, tag, a, b);
    return vec4<f32>(unit_f32(r.x), unit_f32(r.y), unit_f32(r.z), unit_f32(r.w));
}
// ---- end of determinism ----
