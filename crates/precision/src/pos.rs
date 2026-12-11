//! `GpuPos`: a 64-bit fixed-point position per axis, split into 32-bit words for the GPU.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, I64Vec3, IVec3, Vec3};

use crate::PrecisionError;

/// log2 of [`UNIT`], the size of one step of the high word.
pub const UNIT_LOG2: i32 = 13;
/// log2 of [`RESOLUTION`]: the low word holds 32 fraction bits of a unit.
pub const RESOLUTION_LOG2: i32 = UNIT_LOG2 - 32;
/// Metres per step of the high word (8192 m).
pub const UNIT: f64 = (1u64 << UNIT_LOG2) as f64;
/// Metres per step of the whole 64-bit value (2⁻¹⁹ m ≈ 1.9 µm).
pub const RESOLUTION: f64 = UNIT / 4_294_967_296.0;
/// Largest accepted |coordinate|, metres: 2³⁰ units ≈ 8.8·10¹² m ≈ 58.8 AU.
///
/// Within this envelope any two positions are less than 2³¹ units apart on every axis, which
/// is what the GPU's i32 high word can subtract. Beyond it the GPU would wrap silently.
pub const LIMIT: f64 = (1u64 << 30) as f64 * UNIT;
/// [`LIMIT`] in fixed-point steps (2⁶²).
pub const LIMIT_FIXED: i64 = 1 << 62;
/// Per-axis distance under which a conversion to f32 rounds only once (2³¹ steps = 4096 m).
pub const NEAR: f64 = 2_147_483_648.0 * RESOLUTION;

/// An exact position, as the GPU stores it: per axis, the two's-complement 64-bit fixed-point
/// value `hi·2³² + lo` in steps of [`RESOLUTION`].
///
/// 24 bytes, align 4. The WGSL struct `GpuPos` in [`crate::WGSL`] has the same layout (six
/// scalar fields), so arrays of it can be shared through storage buffers. Uniform arrays need a
/// 16-byte stride: pad, or flatten as [`crate::FrameView`] does.
///
/// A GPU format, not a file format: persist f64, or i64 with an explicit resolution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct GpuPos {
    /// ⌊x / UNIT⌋ per axis.
    pub hi: [i32; 3],
    /// The fraction of a unit per axis, in steps of 2⁻³² units.
    pub lo: [u32; 3],
}

fn round_fixed(x: f64, axis: usize) -> Result<i64, PrecisionError> {
    if !x.is_finite() {
        return Err(PrecisionError::NotFinite { axis, value: x });
    }
    if x.abs() > LIMIT {
        return Err(PrecisionError::OutOfRange { axis, value: x });
    }
    // Scaling by a power of two is exact; rounding picks the nearest step.
    Ok((x / RESOLUTION).round() as i64)
}

impl GpuPos {
    /// The world origin.
    pub const ORIGIN: GpuPos = GpuPos { hi: [0; 3], lo: [0; 3] };

    /// The nearest representable position to `p` (metres). Fails for non-finite values and
    /// for any axis beyond ±[`LIMIT`].
    pub fn from_f64(p: DVec3) -> Result<Self, PrecisionError> {
        Ok(Self::from_fixed_unchecked(I64Vec3::new(round_fixed(p.x, 0)?, round_fixed(p.y, 1)?, round_fixed(p.z, 2)?)))
    }

    /// A position from fixed-point steps of [`RESOLUTION`], for hosts that keep positions more
    /// precisely than f64 can far from the origin. Fails beyond ±[`LIMIT_FIXED`].
    pub fn from_fixed(f: I64Vec3) -> Result<Self, PrecisionError> {
        for axis in 0..3 {
            if f[axis].unsigned_abs() > LIMIT_FIXED as u64 {
                return Err(PrecisionError::OutOfRange { axis, value: f[axis] as f64 * RESOLUTION });
            }
        }
        Ok(Self::from_fixed_unchecked(f))
    }

    fn from_fixed_unchecked(f: I64Vec3) -> Self {
        let split = |v: i64| ((v >> 32) as i32, v as u32);
        let (x, y, z) = (split(f.x), split(f.y), split(f.z));
        GpuPos { hi: [x.0, y.0, z.0], lo: [x.1, y.1, z.1] }
    }

    /// The value in fixed-point steps of [`RESOLUTION`].
    pub fn to_fixed(self) -> I64Vec3 {
        let join = |a: usize| ((self.hi[a] as i64) << 32) | self.lo[a] as i64;
        I64Vec3::new(join(0), join(1), join(2))
    }

    /// The nearest f64 position (metres). Exact within 2³⁴ m (0.11 AU) of the origin.
    pub fn to_f64(self) -> DVec3 {
        self.to_fixed().as_dvec3() * RESOLUTION
    }

    /// This position moved by `d` metres, with `d` rounded to the nearest step on its own, so
    /// a far-away anchor keeps its full precision. Fails if the result leaves the envelope.
    pub fn offset(self, d: DVec3) -> Result<Self, PrecisionError> {
        let base = self.to_fixed();
        let mut out = I64Vec3::ZERO;
        for axis in 0..3 {
            if !d[axis].is_finite() {
                return Err(PrecisionError::NotFinite { axis, value: d[axis] });
            }
            let step = (d[axis] / RESOLUTION).round();
            let sum = base[axis] as f64 + step; // only used for the range check
            if step.abs() > 2.0 * LIMIT_FIXED as f64 || sum.abs() > LIMIT_FIXED as f64 {
                return Err(PrecisionError::OutOfRange { axis, value: sum * RESOLUTION });
            }
            out[axis] = base[axis] + step as i64;
        }
        Self::from_fixed(out)
    }

    /// `self − origin` in metres, as the GPU computes it (`fixed3_sub` in [`crate::WGSL`]):
    /// an exact 64-bit difference converted to f32 once. Bit-identical to the GPU on Metal
    /// (tested in `tools/conformance`); within the same error bound elsewhere.
    ///
    /// Error: under [`NEAR`] on an axis, at most half an f32 spacing of the result; beyond
    /// it, within about two spacings. Both positions must be inside the envelope.
    pub fn relative_to(self, origin: GpuPos) -> Vec3 {
        let mut out = [0.0f32; 3];
        for (a, r) in out.iter_mut().enumerate() {
            let lo = self.lo[a].wrapping_sub(origin.lo[a]);
            let borrow = (self.lo[a] < origin.lo[a]) as u32;
            let hi = (self.hi[a] as u32).wrapping_sub(origin.hi[a] as u32).wrapping_sub(borrow) as i32;
            let near = lo as i32;
            *r = if hi == near >> 31 {
                near as f32 * RESOLUTION as f32
            } else {
                hi as f32 * UNIT as f32 + lo as f32 * RESOLUTION as f32
            };
        }
        Vec3::from_array(out)
    }

    /// `self − origin` in metres as f64: exact while the difference is under 2⁵³ steps
    /// (1.7·10¹⁰ m), correctly rounded beyond.
    pub fn relative_to_f64(self, origin: GpuPos) -> DVec3 {
        let (a, b) = (self.to_fixed(), origin.to_fixed());
        // i128: two positions at opposite ends of the envelope differ by up to 2⁶³ steps.
        let d = |i: usize| (a[i] as i128 - b[i] as i128) as f64 * RESOLUTION;
        DVec3::new(d(0), d(1), d(2))
    }

    /// The nearest position on the grid of local unit `2^shift` steps (see
    /// [`GpuPos::local_offset`]). Chunk origins must lie on this grid.
    pub fn align(self, shift: u32) -> GpuPos {
        assert!(shift < 32, "local shift must be below 32");
        let f = self.to_fixed();
        let half = if shift == 0 { 0 } else { 1i64 << (shift - 1) };
        // Inside the envelope (|f| ≤ 2⁶²) adding half cannot overflow.
        Self::from_fixed_unchecked(I64Vec3::new(
            ((f.x + half) >> shift) << shift,
            ((f.y + half) >> shift) << shift,
            ((f.z + half) >> shift) << shift,
        ))
    }

    /// Encodes `p` as an integer offset from this chunk origin, in local units of
    /// `2^shift` steps ([`local_unit`]): `p` rounded to the local grid, minus the origin.
    ///
    /// The origin must be aligned to the grid ([`GpuPos::align`]), so every chunk rounds a
    /// shared point to the same absolute position and neighbours meet exactly. Each axis of
    /// the offset must fit in an i32 (±2³¹ local units: ±4096 m at shift 0).
    pub fn local_offset(self, p: GpuPos, shift: u32) -> Result<IVec3, PrecisionError> {
        assert!(shift < 32, "local shift must be below 32");
        if self.align(shift) != self {
            return Err(PrecisionError::Misaligned { shift });
        }
        let (o, q) = (self.to_fixed(), p.to_fixed());
        let half = if shift == 0 { 0 } else { 1i64 << (shift - 1) };
        let mut out = [0i32; 3];
        for (axis, r) in out.iter_mut().enumerate() {
            // Both inside the envelope, so the difference fits in i64.
            let grid = ((q[axis] + half) >> shift) - (o[axis] >> shift);
            *r = i32::try_from(grid).map_err(|_| PrecisionError::LocalOutOfRange { axis, shift })?;
        }
        Ok(IVec3::from_array(out))
    }

    /// `self + local·2^shift` steps, as the GPU computes it (`fixed3_add_local`): exact, with
    /// the same wrapping as the GPU outside the envelope.
    pub fn add_local(self, local: IVec3, shift: u32) -> GpuPos {
        assert!(shift < 32, "local shift must be below 32");
        let mut out = self;
        for a in 0..3 {
            let l = local[a];
            let lo_add = (l as u32) << shift;
            let hi_add = if shift == 0 { l >> 31 } else { l >> (32 - shift) };
            let lo = self.lo[a].wrapping_add(lo_add);
            let carry = (lo < lo_add) as u32;
            out.lo[a] = lo;
            out.hi[a] = (self.hi[a] as u32).wrapping_add(hi_add as u32).wrapping_add(carry) as i32;
        }
        out
    }

    /// The cell of size `2^log2_size` metres containing this position: ⌊x / size⌋ per axis,
    /// modulo 2³² (wrapping), as the GPU computes it (`fixed3_cell`). It depends on the
    /// position alone, never on a camera. `log2_size` must be in
    /// [`RESOLUTION_LOG2`]`..=`[`RESOLUTION_LOG2`]` + 63`.
    pub fn cell(self, log2_size: i32) -> IVec3 {
        let k = log2_size - RESOLUTION_LOG2;
        assert!((0..64).contains(&k), "cell size out of range");
        let f = self.to_fixed();
        IVec3::new((f.x >> k) as i32, (f.y >> k) as i32, (f.z >> k) as i32)
    }

    /// This position modulo `2^log2_period` metres, in `[0, period]` (the top end only by f32
    /// rounding), as the GPU computes it (`fixed3_periodic`). Stable as the camera moves, so
    /// it can drive noise, texture coordinates, placement and wind phase. f32 spacing grows
    /// with the period: keep periods no larger than the detail needs. `log2_period` must be in
    /// [`RESOLUTION_LOG2`]`..=`[`UNIT_LOG2`]` + 31`.
    pub fn periodic(self, log2_period: i32) -> Vec3 {
        let k = log2_period - RESOLUTION_LOG2;
        assert!((0..=63).contains(&k), "period out of range");
        let mut out = [0.0f32; 3];
        for (a, r) in out.iter_mut().enumerate() {
            *r = if k <= 32 {
                let mask = if k == 32 { u32::MAX } else { (1u32 << k) - 1 };
                (self.lo[a] & mask) as f32 * RESOLUTION as f32
            } else {
                let hmask = (1u32 << (k - 32)) - 1;
                ((self.hi[a] as u32) & hmask) as f32 * UNIT as f32 + self.lo[a] as f32 * RESOLUTION as f32
            };
        }
        Vec3::from_array(out)
    }
}

/// Metres per local unit at `shift` (see [`GpuPos::local_offset`]).
pub fn local_unit(shift: u32) -> f64 {
    RESOLUTION * (1u64 << shift) as f64
}

/// The smallest shift whose local offsets (±2³¹ units) cover `extent` metres from a chunk
/// origin on every axis, or `None` if no shift below 32 does.
pub fn shift_for_extent(extent: f64) -> Option<u32> {
    (0..32).find(|&s| extent < 2_147_483_648.0 * local_unit(s))
}
