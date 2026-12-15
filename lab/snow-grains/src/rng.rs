//! Deterministic random numbers and the work splitter. Every work item seeds its own generator
//! from its index, so results do not depend on the thread count.
use glam::DVec3;

#[derive(Clone)]
pub struct Rng([u64; 4]);

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut s = seed ^ stream.wrapping_mul(0xd1342543de82ef95);
        let _ = splitmix(&mut s);
        Rng([splitmix(&mut s), splitmix(&mut s), splitmix(&mut s), splitmix(&mut s)])
    }

    // xoshiro256++
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }

    /// Uniform in the open interval (0, 1).
    pub fn unit(&mut self) -> f64 {
        (((self.next_u64() >> 11) as f64) + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    pub fn sphere(&mut self) -> DVec3 {
        let z = 2.0 * self.unit() - 1.0;
        let (s, c) = (std::f64::consts::TAU * self.unit()).sin_cos();
        let r = (1.0 - z * z).sqrt();
        DVec3::new(r * c, r * s, z)
    }

    /// Henyey–Greenstein scattering about `incoming`; positive g continues forward.
    pub fn hg(&mut self, incoming: DVec3, g: f64) -> DVec3 {
        let u = 2.0 * self.unit() - 1.0;
        let mu = if g.abs() < 1e-8 {
            u
        } else {
            let r = (1.0 - g * g) / (1.0 + g * u);
            ((1.0 + g * g - r * r) / (2.0 * g)).clamp(-1.0, 1.0)
        };
        let (s, c) = (std::f64::consts::TAU * self.unit()).sin_cos();
        let (x, y) = incoming.any_orthonormal_pair();
        (incoming * mu + (x * c + y * s) * (1.0 - mu * mu).sqrt()).normalize()
    }
}

static THREAD_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Caps every `par_chunks` fan-out. `SNOW_GRAINS_THREADS` does the same from the environment.
/// The machine is shared with other renders, so a study sets this instead of taking every core.
pub fn set_threads(n: usize) {
    THREAD_CAP.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

pub fn threads() -> usize {
    let capped = THREAD_CAP.load(std::sync::atomic::Ordering::Relaxed);
    let from_env = std::env::var("SNOW_GRAINS_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0);
    let auto = std::thread::available_parallelism().map_or(4, |n| n.get());
    from_env.unwrap_or(auto).min(capped)
}

/// Runs `f(start, end)` over `n` items in chunks and returns the results in chunk order, so any
/// reduction over the result is independent of the thread count.
pub fn par_chunks<R: Send>(n: usize, chunk: usize, f: impl Fn(usize, usize) -> R + Sync) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let chunks = n.div_ceil(chunk);
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = Vec::with_capacity(chunks);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads().min(chunks.max(1)))
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= chunks {
                            break;
                        }
                        mine.push((c, f(c * chunk, ((c + 1) * chunk).min(n))));
                    }
                    mine
                })
            })
            .collect();
        for h in handles {
            out.extend(h.join().expect("worker panicked"));
        }
    });
    out.sort_by_key(|(c, _)| *c);
    out.into_iter().map(|(_, r)| r).collect()
}
