//! Forward photon batches (explicit grains and the continuum reference) that record exits.
use crate::common::Built;
use crate::rng::{Rng, par_chunks};
use crate::walk::{End, WalkStats};
use glam::DVec3 as V3;

#[derive(Clone, Copy)]
pub struct Rec {
    /// Where the outgoing ray crosses z = 0, relative to where the incident ray crossed z = 0.
    pub rel: V3,
    pub dir: V3,
    pub w: V3,
    /// Left the surface after exactly one interface event (first-surface reflection).
    pub spec: bool,
    /// The path used the continuum below the explicit region at least once.
    pub tail: bool,
}

pub struct Batch {
    pub recs: Vec<Rec>,
    pub launched: usize,
    pub seconds: f64,
    pub events: u64,
}

#[derive(Clone, Copy)]
pub enum Incidence {
    /// A fixed direction of travel.
    Beam(V3),
    /// Cosine-weighted over the hemisphere (uniform sky).
    Sky,
}

fn incident(inc: Incidence, rng: &mut Rng) -> V3 {
    match inc {
        Incidence::Beam(d) => d,
        Incidence::Sky => {
            let (u, v) = (rng.unit(), rng.unit());
            let (s, c) = (std::f64::consts::TAU * v).sin_cos();
            let r = u.sqrt();
            V3::new(r * c, r * s, -(1.0 - u).sqrt())
        }
    }
}

pub fn explicit(b: &Built, inc: Incidence, n: usize, seed: u64) -> Batch {
    let t0 = std::time::Instant::now();
    let m = &b.medium;
    let zt = m.scene.ztop + 1e-9;
    let parts = par_chunks(n, 256, |lo, hi| {
        let mut recs = Vec::new();
        let mut events = 0u64;
        for i in lo..hi {
            let mut rng = Rng::new(seed, i as u64);
            let d = incident(inc, &mut rng);
            let o = V3::new(rng.unit() * b.lxy, rng.unit() * b.lxy, zt);
            let entry = o + d * (-zt / d.z);
            let mut st = m.start_state(o, d);
            let mut stats = WalkStats::default();
            if let End::Exit { pos, dir } = m.walk(&mut st, &mut rng, u32::MAX, &mut stats) {
                recs.push(Rec { rel: pos - entry, dir, w: st.w, spec: st.events == 1, tail: stats.tail_visits > 0 });
            }
            events += st.events as u64;
        }
        (recs, events)
    });
    let mut recs = Vec::new();
    let mut events = 0;
    for (r, e) in parts {
        recs.extend(r);
        events += e;
    }
    Batch { recs, launched: n, seconds: t0.elapsed().as_secs_f64(), events }
}

/// The continuum reference: the production walk (free boundary at z = 0, no interface).
pub fn continuum(c: &crate::walk::Continuum, inc: Incidence, n: usize, seed: u64) -> Batch {
    let t0 = std::time::Instant::now();
    let parts = par_chunks(n, 256, |lo, hi| {
        let mut recs = Vec::new();
        let mut scatters = 0u64;
        for i in lo..hi {
            let mut rng = Rng::new(seed ^ 0x5eed, i as u64);
            let d = incident(inc, &mut rng);
            let mut w = V3::ONE;
            if let Some((p, dir)) = c.walk_from_plane(V3::ZERO, d, &mut w, 0.0, &mut rng, &mut scatters) {
                recs.push(Rec { rel: p, dir, w, spec: false, tail: true });
            }
        }
        (recs, scatters)
    });
    let mut recs = Vec::new();
    let mut events = 0;
    for (r, e) in parts {
        recs.extend(r);
        events += e;
    }
    Batch { recs, launched: n, seconds: t0.elapsed().as_secs_f64(), events }
}
