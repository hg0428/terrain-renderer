// Deterministic lattice noise and footprint filtering for procedural materials. Mirrored in
// Rust by `material::noise`; integer hashing is bit-exact and interpolation keeps the same
// operation order.

struct Noise3 {
    value: f32,
    gradient: vec3f,
}

struct FilteredFbm3 {
    value: f32,
    gradient: vec3f,
    folded_slope_variance: f32,
}

const FBM_FOLDED_SLOPE_COEFFICIENT: f32 = 0.35;
// Largest resolved heightfield slope; keeps procedural normals inside the front hemisphere.
const MAX_HEIGHTFIELD_SLOPE: f32 = 4.0;

// Reciprocal refined with fused multiply-add in the same sequence as the Rust mirror. Shader
// division lowering is implementation-specific and noise phase amplifies the difference.
fn material_refined_reciprocal(x: f32) -> f32 {
    let y0 = 1.0 / x;
    let e0 = fma(-x, y0, 1.0);
    let y1 = fma(y0, e0, y0);
    let e1 = fma(-x, y1, 1.0);
    return fma(y1, e1, y1);
}

fn material_mix1(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0 - t) + b * t;
}

// Integer lattice hash, mirrored bit-for-bit in Rust.
fn material_hash3i(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    var h = seed ^ (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u) ^ (bitcast<u32>(z) * 0xcb1ab31fu);
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return h;
}

fn material_hash_unit(h: u32) -> f32 {
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn material_lattice(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    return material_hash_unit(material_hash3i(x, y, z, seed));
}

// Trilinear value noise in [0, 1], with exact analytic derivatives per input unit.
fn material_noise3(p: vec3f, seed: u32) -> Noise3 {
    let pf = floor(p);
    let i = vec3i(pf);
    let f = p - pf;
    let u = f * f * (vec3f(3.0) - f * 2.0);
    let du = f * (vec3f(1.0) - f) * 6.0;

    let x = i.x;
    let y = i.y;
    let z = i.z;
    let c000 = material_lattice(x, y, z, seed);
    let c100 = material_lattice(x + 1, y, z, seed);
    let c010 = material_lattice(x, y + 1, z, seed);
    let c110 = material_lattice(x + 1, y + 1, z, seed);
    let c001 = material_lattice(x, y, z + 1, seed);
    let c101 = material_lattice(x + 1, y, z + 1, seed);
    let c011 = material_lattice(x, y + 1, z + 1, seed);
    let c111 = material_lattice(x + 1, y + 1, z + 1, seed);

    let x00 = material_mix1(c000, c100, u.x);
    let x10 = material_mix1(c010, c110, u.x);
    let x01 = material_mix1(c001, c101, u.x);
    let x11 = material_mix1(c011, c111, u.x);
    let y0 = material_mix1(x00, x10, u.y);
    let y1 = material_mix1(x01, x11, u.y);
    let value = material_mix1(y0, y1, u.z);

    let dx00 = (c100 - c000) * du.x;
    let dx10 = (c110 - c010) * du.x;
    let dx01 = (c101 - c001) * du.x;
    let dx11 = (c111 - c011) * du.x;
    let dx0 = material_mix1(dx00, dx10, u.y);
    let dx1 = material_mix1(dx01, dx11, u.y);
    let gx = material_mix1(dx0, dx1, u.z);

    let dy00 = (c010 - c000) * du.y;
    let dy10 = (c110 - c100) * du.y;
    let dy01 = (c011 - c001) * du.y;
    let dy11 = (c111 - c101) * du.y;
    let dy0 = material_mix1(dy00, dy10, u.x);
    let dy1 = material_mix1(dy01, dy11, u.x);
    let gy = material_mix1(dy0, dy1, u.z);

    let dz00 = (c001 - c000) * du.z;
    let dz10 = (c101 - c100) * du.z;
    let dz01 = (c011 - c010) * du.z;
    let dz11 = (c111 - c110) * du.z;
    let dz0 = material_mix1(dz00, dz10, u.x);
    let dz1 = material_mix1(dz01, dz11, u.x);
    let gz = material_mix1(dz0, dz1, u.y);

    return Noise3(value, vec3f(gx, gy, gz));
}

// Sine/cosine of a phase measured in turns, with integer turns removed before the
// transcendental. Callers keep periodic phases in turns and still multiply derivatives by TAU.
fn material_periodic_sin_turns(phase: f32) -> f32 {
    return sin(6.283185307179586 * (phase - floor(phase)));
}

fn material_periodic_cos_turns(phase: f32) -> f32 {
    return cos(6.283185307179586 * (phase - floor(phase)));
}

fn material_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// One when a feature is at least two pixels wide, zero at one pixel or below.
fn material_filter_weight(feature_m: f32, footprint_m: f32) -> f32 {
    if footprint_m <= 0.0 {
        return 1.0;
    }
    // Reconstruction limit: procedural detail must span several pixels before it can shade
    // without undersampling moiré. Interpolated lattice noise carries energy above its nominal
    // wavelength/2, so admitting detail at 1–2 px per wavelength (the previous ramp) froze
    // swirling nyquist interference patterns into the frame at every distance.
    return material_smoothstep(2.25, 4.0, feature_m / max(footprint_m, 1e-6));
}

// Fixed-persistence fractal noise. Removed octaves return their estimated slope variance for
// folding into roughness rather than being sampled as aliasing noise.
fn material_filtered_fbm3(p: vec3f, footprint_m: f32, base_scale_m: f32, base_amplitude_m: f32, octaves: u32, seed: u32) -> FilteredFbm3 {
    var out: FilteredFbm3;
    var scale = base_scale_m;
    var amplitude = base_amplitude_m;
    for (var i = 0u; i < octaves; i++) {
        let w = material_filter_weight(scale, footprint_m);
        if w > 0.0 {
            // Match the Rust mirror's reciprocal multiplication instead of depending on division lowering.
            let inv_scale = material_refined_reciprocal(scale);
            let n = material_noise3(p * inv_scale, seed + i * 0x9e3779b9u);
            let centred = n.value * 2.0 - 1.0;
            out.value += w * amplitude * centred;
            out.gradient += w * amplitude * 2.0 * n.gradient * inv_scale;
        }
        // Subpixel octaves still contribute analytic slope energy even when not evaluated.
        let slope = amplitude / scale;
        out.folded_slope_variance += (1.0 - w * w) * slope * slope * FBM_FOLDED_SLOPE_COEFFICIENT;
        scale *= 0.5;
        amplitude *= 0.5;
    }
    return out;
}

// Fold slope variance into OpenPBR-style roughness: alpha is roughness², so variances add in
// alpha² and the fourth root returns to roughness units.
fn material_folded_roughness(base_roughness: f32, folded_slope_variance: f32) -> f32 {
    let a2 = max(base_roughness * base_roughness * base_roughness * base_roughness + max(folded_slope_variance, 0.0), 0.0);
    return sqrt(sqrt(a2));
}
