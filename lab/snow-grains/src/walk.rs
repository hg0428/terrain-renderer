//! One light path through the explicit grains, with a continuum remainder below the explicit
//! region. Fresnel branches are chosen stochastically (both polarisations averaged), so one
//! geometric path serves all three colour channels; only the weight differs, through bulk
//! absorption along the path length inside ice.
use crate::geom::{Geo, fresnel, reflect, refract};
use crate::rng::Rng;
use crate::scene::{Air, Scene};
use glam::DVec3 as V3;
use std::sync::atomic::{AtomicU64, Ordering};

pub const N_ICE: f64 = 1.31;
/// Paths that exceed this many interface events are dropped and counted in `CAPPED`.
pub const EVENT_CAP: u32 = 5_000_000;
pub static CAPPED: AtomicU64 = AtomicU64::new(0);

/// Optical numbers shared with the continuum model, read from the `material` crate.
#[derive(Clone, Copy, Debug)]
pub struct Optics {
    /// Raw ice absorption per metre of path inside ice, per RGB channel.
    pub k_ice: V3,
    pub absorption_enhancement: f64,
    pub g: f64,
}

impl Optics {
    pub fn from_material() -> Optics {
        let p = material::snow::snow_default_optics_params();
        Optics {
            k_ice: p.ice_absorption_rgb_m.as_dvec3() + p.impurity_absorption_rgb_m.as_dvec3(),
            absorption_enhancement: f64::from(p.absorption_enhancement),
            g: f64::from(p.geometric_asymmetry),
        }
    }
}

/// The continuum medium of `snow_optics` and the photon walk in `snow_slab.rs`: extinction
/// 1.5 c / r, Henyey-Greenstein with mean cosine g, absorption k_ice * B * c.
#[derive(Clone, Copy, Debug)]
pub struct Continuum {
    pub extinction: f64,
    pub g: f64,
    pub absorption: V3,
}

impl Continuum {
    pub fn matched(o: &Optics, c: f64, r_opt: f64) -> Continuum {
        Continuum { extinction: 1.5 * c / r_opt, g: o.g, absorption: o.k_ice * (o.absorption_enhancement * c) }
    }

    /// Walks from a point on the plane z = `plane_z` with a downward direction until it comes
    /// back up through the plane. Returns the crossing point, direction and weight; `None` when
    /// the path is absorbed (Russian roulette on the largest channel).
    pub fn walk_from_plane(&self, mut pos: V3, mut dir: V3, w: &mut V3, plane_z: f64, rng: &mut Rng, scatters: &mut u64) -> Option<(V3, V3)> {
        loop {
            let step = -rng.unit().ln() / self.extinction;
            let next = pos + dir * step;
            if next.z > plane_z {
                let len = (plane_z - pos.z) / dir.z;
                *w *= (-self.absorption * len).exp();
                return Some((pos + dir * len, dir));
            }
            *w *= (-self.absorption * step).exp();
            pos = next;
            dir = rng.hg(dir, self.g);
            *scatters += 1;
            if !roulette(w, rng) {
                return None;
            }
        }
    }
}

/// Unbiased termination of paths that carry almost no energy in any channel.
pub fn roulette(w: &mut V3, rng: &mut Rng) -> bool {
    let m = w.max_element();
    if m < 0.02 {
        if rng.unit() * 0.02 > m {
            return false;
        }
        *w *= 0.02 / m;
    }
    true
}

pub struct Medium {
    pub scene: Scene,
    pub optics: Optics,
    pub tail: Option<Continuum>,
}

#[derive(Clone, Copy)]
pub struct State {
    pub pos: V3,
    pub dir: V3,
    pub w: V3,
    /// Grain the path is inside, with its image shift.
    pub inside: Option<(u32, V3)>,
    pub events: u32,
}

pub enum End {
    /// Left through the top; `pos` is where the outgoing ray crosses z = 0.
    Exit { pos: V3, dir: V3 },
    /// Reached the event limit; the state is resumable.
    Truncated,
    /// Absorbed (roulette), lost below the floor with no continuum, or over the event cap.
    Dead,
}

#[derive(Default, Clone, Copy)]
pub struct WalkStats {
    pub tail_visits: u32,
    pub tail_scatters: u64,
    /// A two-interface ray through one spherical component. The final exit may
    /// still be blocked, so callers also require an escaped ray with two events.
    pub single_sphere_transmission: bool,
}

impl Medium {
    pub fn start_state(&self, pos: V3, dir: V3) -> State {
        State { pos, dir, w: V3::ONE, inside: None, events: 0 }
    }

    pub fn walk(&self, st: &mut State, rng: &mut Rng, max_events: u32, stats: &mut WalkStats) -> End {
        let k = self.optics.k_ice;
        loop {
            if st.events >= max_events {
                return End::Truncated;
            }
            if st.events >= EVENT_CAP {
                CAPPED.fetch_add(1, Ordering::Relaxed);
                return End::Dead;
            }
            match st.inside {
                None => match self.scene.trace_air(st.pos, st.dir) {
                    Air::Escaped => {
                        let at0 = st.pos + st.dir * (-st.pos.z / st.dir.z);
                        return End::Exit { pos: at0, dir: st.dir };
                    }
                    Air::Floor { t } => {
                        let Some(tail) = &self.tail else { return End::Dead };
                        let at = st.pos + st.dir * t;
                        stats.tail_visits += 1;
                        let Some((p, d)) = tail.walk_from_plane(at, st.dir, &mut st.w, self.scene.floor_z, rng, &mut stats.tail_scatters) else {
                            return End::Dead;
                        };
                        // Re-enter the explicit region from below. If the point lies inside a grain,
                        // back the photon out along its own path to the grain surface and let it
                        // enter through the surface like any photon arriving from the air. (Keeping
                        // an arbitrary direction inside a sphere can trap it on a whispering-gallery
                        // orbit that no refracted ray can reach.)
                        let p = p + V3::Z * 1e-12;
                        st.dir = d;
                        st.pos = p;
                        if let Some((g, sh)) = self.scene.locate(p)
                            && let Some((tb, _, _)) = self.scene.grains[g as usize].cross(p - sh, -d, true)
                        {
                            st.pos = p - d * (tb + 1e-9);
                        }
                        st.inside = None;
                    }
                    Air::Hit { n, p, grain, shift, .. } => {
                        st.pos = p;
                        st.events += 1;
                        let cos_i = -st.dir.dot(n);
                        let (r, cos_t) = fresnel(cos_i, 1.0 / N_ICE);
                        if rng.unit() < r {
                            st.dir = reflect(st.dir, n);
                        } else {
                            st.dir = refract(st.dir, n, 1.0 / N_ICE, cos_i, cos_t.unwrap());
                            st.inside = Some((grain, shift));
                        }
                    }
                },
                Some((g, shift)) => {
                    let grain = &self.scene.grains[g as usize];
                    let entry = st.pos - shift;
                    let Some((t, n, pl)) = grain.cross(entry, st.dir, true) else {
                        // A point numerically outside the grain: treat as lost rather than loop.
                        CAPPED.fetch_add(1, Ordering::Relaxed);
                        return End::Dead;
                    };
                    st.w *= (-k * t).exp();
                    st.pos = pl + shift;
                    st.events += 1;
                    let cos_i = st.dir.dot(n);
                    let (r, cos_t) = fresnel(cos_i, N_ICE);
                    if rng.unit() < r {
                        st.dir = reflect(st.dir, n);
                    } else {
                        st.dir = refract(st.dir, -n, N_ICE, cos_i, cos_t.unwrap());
                        st.inside = None;
                        if st.events == 2 && stats.tail_visits == 0
                            && let Geo::Spheres { n, s } = grain.geo
                        {
                            stats.single_sphere_transmission = s[..n as usize].iter().any(|(c, r)| {
                                let tolerance = 1e-8 * r;
                                ((entry - *c).length() - r).abs() < tolerance
                                    && ((pl - *c).length() - r).abs() < tolerance
                            });
                        }
                    }
                    if !roulette(&mut st.w, rng) {
                        return End::Dead;
                    }
                }
            }
        }
    }
}
