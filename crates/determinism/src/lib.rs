//! Time and seeds for reproducible rendering ([decision 0007](../../docs/decisions/0007-time-and-seeds.md)).
//!
//! - [`SimTime`]: f64 seconds on a world's timeline, and the only forms of it a shader may get:
//!   phases, wrapped offsets and a short local time. No shader sees absolute time, so animation
//!   is as smooth at hour 200 as at minute 1.
//! - [`Seed`]: 64-bit seeds and their derivation. Stable seeds (tiles, instances) survive
//!   eviction, regeneration, saves and other GPUs; per-frame seeds vary every frame.
//! - [`pcg4d`]: the frozen hash under both (Jarzynski & Olano 2020), [`HASH_VERSION`] 1.
//! - [`WGSL`]: the GPU twin, bit-identical (checked in `tools/conformance`).
//!
//! Level 0: no GPU dependency.
//!
//! ```
//! use determinism::{tag, Seed, SimTime};
//!
//! const HEIGHT: u32 = tag("terrain.height");
//! let world = Seed(0x5eed);
//! // A tile's seed: the same today, after eviction, after a reload, on any GPU.
//! let tile = world.derive(HEIGHT, /* face and level */ (2 << 8) | 14, /* x */ 9_123).derive(HEIGHT, /* y */ 4_567, 0);
//! assert_eq!(tile, world.derive(HEIGHT, (2 << 8) | 14, 9_123).derive(HEIGHT, 4_567, 0));
//!
//! // Ocean swell with an 11 s period, about 30 days into a session (235,637 periods and a
//! // half): an exact phase, where f32 seconds would have a 0.25 s spacing.
//! let t = SimTime(11.0 * 235_637.0 + 5.5);
//! assert!((t.phase(11.0) - 0.5).abs() < 1e-6);
//! ```

#![warn(missing_docs)]

mod hash;
mod seed;
mod time;

pub use hash::{HASH_VERSION, pcg4d, tag, unit_f32, unit_f64};
pub use seed::Seed;
pub use time::{LOCAL_PERIOD, SimTime};

/// The WGSL twin: `pcg4d`, `seed_mix`, `seed_derive`, `unit_f32`, `seed_random_unit`. Append it
/// to a shader's source.
pub const WGSL: &str = include_str!("determinism.wgsl");

#[cfg(test)]
mod tests;
