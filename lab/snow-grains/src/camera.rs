//! Camera paths: an orthographic ray enters the grains, both Fresnel children of the first
//! interface are followed (so the first-surface reflection is noise free), and the rest of the
//! path is stochastic. Light is a sun disc plus a uniform sky.
//!
//! The sun is 6.8e-5 sr, so a deep, diffuse path hits it with probability near 1e-5 and the
//! sun-lit multiple-scattering part would be pure noise. Paths are therefore cut after
//! `nx` interface events. Up to `nx` the sun disc is exact. A path that is still inside after
//! `nx` events contributes through a closure: its remaining weight times the mean sky return and
//! the mean sun return of paths that were continued to the end (a pilot run, see `calibrate`).
//! This assumes the exit direction of a deep path no longer depends on where it started.
use crate::geom::{fresnel, reflect, refract};
use crate::rng::{Rng, par_chunks};
use crate::scene::Air;
use crate::walk::{End, Medium, N_ICE, State, WalkStats};
use glam::DVec3 as V3;

pub const BROAD_DEG: f64 = 10.0;

#[derive(Clone, Copy, Debug)]
pub struct Light {
    /// Unit vector toward the sun.
    pub s: V3,
    pub cos_r: f64,
    pub l_sun: f64,
    pub l_sky: f64,
    /// Irradiance of the sun on a surface facing it, pi by convention, so a white Lambertian
    /// surface lit by the sun at normal incidence has radiance 1.
    pub e_perp: f64,
}

impl Light {
    pub fn new(zen_deg: f64, az_deg: f64, radius_deg: f64, sky: f64) -> Light {
        let (z, a) = (zen_deg.to_radians(), az_deg.to_radians());
        let e = std::f64::consts::PI;
        let (cos_r, l_sun) = Self::disc(e, radius_deg);
        Light { s: V3::new(z.sin() * a.cos(), z.sin() * a.sin(), z.cos()), cos_r, l_sun, l_sky: sky, e_perp: e }
    }

    /// Cosine cutoff and radiance for the lab's constant solid-angle integral.
    pub fn disc(energy: f64, radius_deg: f64) -> (f64, f64) {
        let cos_r = radius_deg.to_radians().cos();
        (cos_r, energy / (std::f64::consts::TAU * (1.0 - cos_r)))
    }
}

/// What the sun term of a path is replaced by when it is not sampled exactly. A path that leaves
/// after `e` events (more than `nx_sun`) contributes its weight times the fraction of such
/// weight that leaves within BROAD_DEG of the sun, spread over that disc. A path still inside
/// after `nx` events contributes its remaining weight times the mean sky and broad-disc return
/// of pilot paths that were continued to the end.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Closure {
    /// Per number of events at exit (index 0..=nx), per channel: fraction of exit weight within the broad disc.
    pub exit_broad_fraction: Vec<[f64; 3]>,
    /// Mean weight at exit over weight at the cut, per channel (sky return of a cut path).
    pub cut_sky: [f64; 3],
    pub cut_broad: [f64; 3],
    pub pilot_paths: usize,
}

fn broad_k(l: &Light) -> f64 {
    Light::disc(l.e_perp, BROAD_DEG).1
}

impl Closure {
    fn cut_value(&self, l: &Light, w: V3) -> V3 {
        let k = broad_k(l);
        V3::new(
            w.x * (l.l_sky * self.cut_sky[0] + k * self.cut_broad[0]),
            w.y * (l.l_sky * self.cut_sky[1] + k * self.cut_broad[1]),
            w.z * (l.l_sky * self.cut_sky[2] + k * self.cut_broad[2]),
        )
    }
    fn exit_sun(&self, l: &Light, events: u32, w: V3) -> V3 {
        let f = self.exit_broad_fraction[(events as usize).min(self.exit_broad_fraction.len() - 1)];
        w * V3::from(f) * broad_k(l)
    }
}

pub struct Branches {
    pub grain: u32,
    pub children: [(f64, State); 2],
}

/// The two Fresnel children of the first interface: reflected (weight R) and refracted (1 - R).
pub fn first_event(m: &Medium, o: V3, d: V3) -> Option<Branches> {
    let Air::Hit { n, p, grain, shift, .. } = m.scene.trace_air(o, d) else { return None };
    let cos_i = -d.dot(n);
    let (r, ct) = fresnel(cos_i, 1.0 / N_ICE);
    let mut refl = m.start_state(p, reflect(d, n));
    refl.events = 1;
    let mut refr = m.start_state(p, refract(d, n, 1.0 / N_ICE, cos_i, ct.unwrap()));
    refr.events = 1;
    refr.inside = Some((grain, shift));
    Some(Branches { grain, children: [(r, refl), (1.0 - r, refr)] })
}

#[derive(Default, Clone, Copy)]
pub struct Counts {
    /// Paths ending after exactly 1, 2, 3, 4, 5-8, 9+ events, cut, or absorbed.
    pub by_depth: [u64; 8],
    pub sun_hits: u64,
}

pub struct Sample {
    pub spec: V3,
    pub ns: V3,
    /// Exact solar-disc hits with at most `nx_sun` interface events. The closure's smoothed sun
    /// stays in `ns`: that term is a mean field, not a located glint.
    pub glint: V3,
    /// The event-1 part of `glint` (first-surface sun). `spec` still includes it.
    pub first_glint: V3,
    pub grain: u32,
}

pub fn sample(m: &Medium, l: &Light, cl: &Closure, nx: u32, nx_sun: u32, o: V3, d: V3, rng: &mut Rng, counts: &mut Counts) -> Option<Sample> {
    let b = first_event(m, o, d)?;
    let (mut spec, mut ns, mut glint, mut first_glint) = (V3::ZERO, V3::ZERO, V3::ZERO, V3::ZERO);
    for (scale, mut st) in b.children {
        let mut stats = WalkStats::default();
        match m.walk(&mut st, rng, nx, &mut stats) {
            End::Exit { dir, .. } => {
                let exact = st.events <= nx_sun;
                let sun = if exact {
                    if dir.dot(l.s) > l.cos_r { V3::splat(l.l_sun) * st.w } else { V3::ZERO }
                } else {
                    cl.exit_sun(l, st.events, st.w)
                };
                let v = (st.w * l.l_sky + sun) * scale;
                let slot = match st.events {
                    1..=4 => st.events as usize - 1,
                    5..=8 => 4,
                    _ => 5,
                };
                counts.by_depth[slot] += 1;
                if exact && dir.dot(l.s) > l.cos_r {
                    counts.sun_hits += 1;
                    let hit = sun * scale;
                    glint += hit;
                    if st.events == 1 {
                        first_glint += hit;
                    }
                }
                if st.events == 1 {
                    spec += v;
                } else {
                    ns += v;
                }
            }
            End::Truncated => {
                counts.by_depth[6] += 1;
                ns += cl.cut_value(l, st.w) * scale;
            }
            End::Dead => counts.by_depth[7] += 1,
        }
    }
    Some(Sample { spec, ns, glint, first_glint, grain: b.grain })
}

/// Pilot: measure the closure by continuing cut paths to the end.
pub fn calibrate(m: &Medium, l: &Light, view: V3, nx: u32, lxy: f64, n: usize, seed: u64) -> Closure {
    let cos_b = BROAD_DEG.to_radians().cos();
    let zt = m.scene.ztop + 1e-6;
    let nc = nx as usize + 1;
    let parts = par_chunks(n, 64, |lo, hi| {
        let mut ex = vec![V3::ZERO; nc];
        let mut eb = vec![V3::ZERO; nc];
        let (mut cut, mut exit, mut broad) = (V3::ZERO, V3::ZERO, V3::ZERO);
        for i in lo..hi {
            let mut rng = Rng::new(seed, i as u64);
            let g = V3::new(rng.unit() * lxy, rng.unit() * lxy, 0.0);
            let o = g + view * (zt / view.z);
            let Some(b) = first_event(m, o, -view) else { continue };
            for (scale, mut st) in b.children {
                let mut stats = WalkStats::default();
                match m.walk(&mut st, &mut rng, nx, &mut stats) {
                    End::Exit { dir, .. } => {
                        ex[st.events as usize] += st.w * scale;
                        if dir.dot(l.s) > cos_b {
                            eb[st.events as usize] += st.w * scale;
                        }
                    }
                    End::Truncated => {
                        cut += st.w * scale;
                        if let End::Exit { dir, .. } = m.walk(&mut st, &mut rng, u32::MAX, &mut stats) {
                            exit += st.w * scale;
                            if dir.dot(l.s) > cos_b {
                                broad += st.w * scale;
                            }
                        }
                    }
                    End::Dead => {}
                }
            }
        }
        (ex, eb, cut, exit, broad)
    });
    let mut ex = vec![V3::ZERO; nc];
    let mut eb = vec![V3::ZERO; nc];
    let (mut cut, mut exit, mut broad) = (V3::ZERO, V3::ZERO, V3::ZERO);
    for p in parts {
        for k in 0..nc {
            ex[k] += p.0[k];
            eb[k] += p.1[k];
        }
        cut += p.2;
        exit += p.3;
        broad += p.4;
    }
    Closure {
        exit_broad_fraction: (0..nc).map(|k| if ex[k].y > 0.0 { (eb[k] / ex[k]).to_array() } else { [0.0; 3] }).collect(),
        cut_sky: (exit / cut).to_array(),
        cut_broad: (broad / cut).to_array(),
        pilot_paths: n,
    }
}
