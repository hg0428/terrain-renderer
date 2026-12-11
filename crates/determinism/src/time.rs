//! Simulation time (decision 0007 §1).

/// Seconds on a world's timeline. The renderer never reads a clock; this is the only time.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct SimTime(pub f64);

/// `time_local`'s period: t₀ is t rounded down to a multiple of this (68 minutes). f32 spacing
/// just below it is 0.24 ms.
pub const LOCAL_PERIOD: f64 = 4096.0;

impl SimTime {
    /// Seconds.
    pub const fn seconds(self) -> f64 {
        self.0
    }

    /// `fract(t / period)` computed in f64, as an f32 in [0, 1). Exact at any t to f32's
    /// resolution, and continuous: it wraps from just below 1 to 0 with no step in the motion it
    /// drives. `period` must be positive and finite.
    pub fn phase(self, period: f64) -> f32 {
        let p = (self.0 / period).rem_euclid(1.0);
        // rem_euclid can round up to exactly 1.0 for tiny negative inputs, and the f32 rounding
        // can too; keep the result in [0, 1).
        let f = p as f32;
        if f >= 1.0 { 0.0 } else { f }
    }

    /// `offset = velocity × t`, wrapped to `[0, period)`, computed in f64. For motion with no
    /// natural period (drifting clouds): wrap to the tiling period of what it drives.
    pub fn wrapped_offset(self, velocity: f64, period: f64) -> f32 {
        let f = (velocity * self.0).rem_euclid(period) as f32;
        if f >= period as f32 { 0.0 } else { f }
    }

    /// `t − t₀` with `t₀ = ⌊t / 4096 s⌋ · 4096 s`: f32 seconds in [0, 4096). Jumps back to 0 every
    /// 68 minutes; only for effects that last seconds (decision 0007 §1).
    pub fn local(self) -> f32 {
        let f = self.0.rem_euclid(LOCAL_PERIOD) as f32;
        if f >= LOCAL_PERIOD as f32 { 0.0 } else { f }
    }

    /// Seconds from `earlier` to `self`, as f32, for `dt`.
    pub fn since(self, earlier: SimTime) -> f32 {
        (self.0 - earlier.0) as f32
    }
}
