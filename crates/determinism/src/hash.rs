//! The frozen hash (decision 0007 §3): Jarzynski & Olano's pcg4d (JCGT 9(3), 2020, p. 32).

/// Version of every function in this module. Anything persisted that depends on them stores it.
/// A change is a new version beside this one, never an edit.
pub const HASH_VERSION: u32 = 1;

/// pcg4d: a bijection on four 32-bit words, with integer operations only, so every CPU and GPU
/// computes the same bits.
#[inline]
pub const fn pcg4d(v: [u32; 4]) -> [u32; 4] {
    let mut x = v[0].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let mut y = v[1].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let mut z = v[2].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let mut w = v[3].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    x = x.wrapping_add(y.wrapping_mul(w));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    w = w.wrapping_add(y.wrapping_mul(z));
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    w ^= w >> 16;
    x = x.wrapping_add(y.wrapping_mul(w));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    w = w.wrapping_add(y.wrapping_mul(z));
    [x, y, z, w]
}

/// A 32-bit domain tag from a fixed name: FNV-1a over its UTF-8 bytes (version 1).
///
/// `const`, so tags are computed at compile time: `const HEIGHT: u32 = tag("terrain.height");`
pub const fn tag(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

/// The top 24 bits of `x` as an f32 in [0, 1). Exact: every value is representable.
#[inline]
pub fn unit_f32(x: u32) -> f32 {
    (x >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// The top 53 bits of two words as an f64 in [0, 1). Exact. CPU only.
#[inline]
pub fn unit_f64(hi: u32, lo: u32) -> f64 {
    let bits = ((hi as u64) << 21) | ((lo as u64) >> 11);
    bits as f64 * (1.0 / 9_007_199_254_740_992.0)
}
