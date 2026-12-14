//! Deterministic integer-lattice noise and random-number generation.
//!
//! These helpers deliberately do not use `HashMap` iteration, system randomness or floating-point
//! trig tables. Every lattice contribution is an integer function of the seed and cell coordinates,
//! then interpolation happens in one fixed algebraic order.

/// SplitMix64 finalizer. Stable across platforms because every operation is defined on integers.
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Hashes a two-dimensional integer lattice point to 64 bits.
pub fn hash2(seed: u64, x: i64, y: i64) -> u64 {
    let a = splitmix64(seed ^ (x as u64).wrapping_mul(0x632b_e59b_d9b4_e019));
    let b = splitmix64(a ^ (y as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    splitmix64(b ^ ((x as u64) << 32) ^ (y as u64))
}

/// Hashes to a deterministic value in `[0, 1)`.
pub fn hash01(seed: u64, x: i64, y: i64) -> f64 {
    const SCALE: f64 = 1.0 / (1u64 << 53) as f64;
    (hash2(seed, x, y) >> 11) as f64 * SCALE
}

fn smooth(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// Two-dimensional value noise in `[0, 1]`. `x` and `y` are already in lattice units.
pub fn value_noise2(seed: u64, x: f64, y: f64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let sx = smooth(fx);
    let sy = smooth(fy);
    let v00 = hash01(seed, ix, iy);
    let v10 = hash01(seed, ix + 1, iy);
    let v01 = hash01(seed, ix, iy + 1);
    let v11 = hash01(seed, ix + 1, iy + 1);
    let x0 = v00 + (v10 - v00) * sx;
    let x1 = v01 + (v11 - v01) * sx;
    x0 + (x1 - x0) * sy
}

/// Fractal value noise in `[0, 1]`, with a fixed octave order and normalised weights.
pub fn fbm2(seed: u64, x: f64, y: f64, octaves: u32, lacunarity: f64, gain: f64) -> f64 {
    let mut amplitude = 1.0;
    let mut frequency = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for octave in 0..octaves.max(1) {
        sum += amplitude
            * value_noise2(
                seed.wrapping_add(octave as u64),
                x * frequency,
                y * frequency,
            );
        norm += amplitude;
        amplitude *= gain;
        frequency *= lacunarity;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Ridged noise in `[0, 1]` for ridge-like masks. High values form narrow crests.
pub fn ridged2(seed: u64, x: f64, y: f64, octaves: u32, lacunarity: f64, gain: f64) -> f64 {
    let mut amplitude = 1.0;
    let mut frequency = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for octave in 0..octaves.max(1) {
        let n = value_noise2(
            seed.wrapping_add(100 + octave as u64),
            x * frequency,
            y * frequency,
        );
        sum += amplitude * (1.0 - (2.0 * n - 1.0).abs());
        norm += amplitude;
        amplitude *= gain;
        frequency *= lacunarity;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Small deterministic generator for procedural placement. This is SplitMix64 advanced by use,
/// not a cryptographic generator; its role is stable procedural layout.
#[derive(Debug, Clone, Copy)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Creates a generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit word.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        splitmix64(self.state)
    }

    /// Next value in `[0, 1)`.
    pub fn next01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / (1u64 << 53) as f64;
        (self.next_u64() >> 11) as f64 * SCALE
    }

    /// Next value in `[min, max)`.
    pub fn range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next01()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_repeatable_and_spatially_varying() {
        let a = fbm2(42, 12.25, -99.5, 4, 2.0, 0.5);
        let b = fbm2(42, 12.25, -99.5, 4, 2.0, 0.5);
        let c = fbm2(42, 12.5, -99.5, 4, 2.0, 0.5);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!((0.0..=1.0).contains(&a));
    }
}
