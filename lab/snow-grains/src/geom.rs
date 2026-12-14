//! Grain geometry: unions of spheres, and convex hexagonal prisms (a prism is the intersection
//! of eight half-spaces). Every grain answers one question exactly: where does a ray first
//! cross the grain surface, and what is the outward normal there.
use glam::{DMat3, DVec3 as V3};

pub const EPS_T: f64 = 1e-11;
pub const MAX_SPH: usize = 4;

#[derive(Clone, Copy)]
pub struct Prism {
    pub c: V3,
    pub ax: V3,
    /// Three unit face normals in the hexagon plane, 60 degrees apart; their negatives are the
    /// other three faces.
    pub sd: [V3; 3],
    pub apo: f64,
    pub hh: f64,
}

#[derive(Clone, Copy)]
pub enum Geo {
    /// Union of overlapping spheres (centre, radius).
    Spheres { n: u8, s: [(V3, f64); MAX_SPH] },
    Prism(Prism),
}

#[derive(Clone, Copy)]
pub struct Grain {
    /// Bounding sphere.
    pub c: V3,
    pub br: f64,
    pub geo: Geo,
}

impl Prism {
    pub fn new(c: V3, rot: DMat3, apo: f64, hh: f64) -> Prism {
        let (e1, e2, ax) = (rot.x_axis, rot.y_axis, rot.z_axis);
        let sd = [0.0f64, 60.0, 120.0].map(|a| {
            let (s, co) = a.to_radians().sin_cos();
            e1 * co + e2 * s
        });
        Prism { c, ax, sd, apo, hh }
    }

    pub fn circumradius(&self) -> f64 {
        self.apo / 30f64.to_radians().cos()
    }

    pub fn vertices(&self) -> [V3; 12] {
        let a = self.circumradius();
        let e1 = self.sd[0];
        let e2 = self.ax.cross(e1);
        let mut v = [V3::ZERO; 12];
        for m in 0..6 {
            let (s, c) = (30.0 + 60.0 * m as f64).to_radians().sin_cos();
            let ring = self.c + (e1 * c + e2 * s) * a;
            v[m] = ring + self.ax * self.hh;
            v[m + 6] = ring - self.ax * self.hh;
        }
        v
    }

    fn cross(&self, o: V3, d: V3, inside: bool) -> Option<(f64, V3, V3)> {
        let rel = o - self.c;
        let (mut t_in, mut n_in) = (f64::NEG_INFINITY, V3::ZERO);
        let (mut t_out, mut n_out) = (f64::INFINITY, V3::ZERO);
        let mut plane = |n: V3, off: f64| -> bool {
            let dn = d.dot(n);
            let on = rel.dot(n) - off;
            if dn.abs() < 1e-15 {
                return on <= 0.0;
            }
            let t = -on / dn;
            if dn < 0.0 {
                if t > t_in {
                    t_in = t;
                    n_in = n;
                }
            } else if t < t_out {
                t_out = t;
                n_out = n;
            }
            true
        };
        if !plane(self.ax, self.hh) || !plane(-self.ax, self.hh) {
            return None;
        }
        for k in 0..3 {
            if !plane(self.sd[k], self.apo) || !plane(-self.sd[k], self.apo) {
                return None;
            }
        }
        if t_in >= t_out {
            return None;
        }
        if inside {
            (t_out > EPS_T).then(|| (t_out, n_out, o + d * t_out))
        } else {
            (t_in > EPS_T).then(|| (t_in, n_in, o + d * t_in))
        }
    }

    fn contains(&self, p: V3) -> bool {
        let r = p - self.c;
        r.dot(self.ax).abs() < self.hh && self.sd.iter().all(|n| r.dot(*n).abs() < self.apo)
    }
}

impl Grain {
    pub fn spheres(list: &[(V3, f64)], bound_c: V3, br: f64) -> Grain {
        let mut s = [(V3::ZERO, 0.0); MAX_SPH];
        s[..list.len()].copy_from_slice(list);
        Grain { c: bound_c, br, geo: Geo::Spheres { n: list.len() as u8, s } }
    }

    pub fn prism(p: Prism) -> Grain {
        let br = (p.hh * p.hh + p.circumradius() * p.circumradius()).sqrt();
        Grain { c: p.c, br, geo: Geo::Prism(p) }
    }

    pub fn translated(&self, by: V3) -> Grain {
        let mut g = *self;
        g.c += by;
        match &mut g.geo {
            Geo::Spheres { n, s } => s[..*n as usize].iter_mut().for_each(|x| x.0 += by),
            Geo::Prism(p) => p.c += by,
        }
        g
    }

    /// First surface crossing of the ray after `EPS_T`: distance, outward normal and the point. From outside
    /// that is the entry point. From inside (`inside = true`) it is the exit point. For a union
    /// of spheres a crossing only counts where the point is not inside another sphere of the
    /// same grain, so overlaps never create a fake interface.
    pub fn cross(&self, o: V3, d: V3, inside: bool) -> Option<(f64, V3, V3)> {
        match &self.geo {
            Geo::Prism(p) => p.cross(o, d, inside),
            Geo::Spheres { n, s } => {
                let s = &s[..*n as usize];
                let mut best: Option<(f64, V3, V3)> = None;
                for (i, &(c, r)) in s.iter().enumerate() {
                    let oc = o - c;
                    let b = oc.dot(d);
                    let disc = b * b - (oc.dot(oc) - r * r);
                    if disc <= 0.0 {
                        continue;
                    }
                    let sq = disc.sqrt();
                    for t in [-b - sq, -b + sq] {
                        if t <= EPS_T || best.is_some_and(|(bt, _, _)| bt <= t) {
                            continue;
                        }
                        let p = o + d * t;
                        let buried = s.iter().enumerate().any(|(j, &(cj, rj))| {
                            j != i && (p - cj).length_squared() < (rj * (1.0 - 1e-9)).powi(2)
                        });
                        if !buried {
                            // Snap onto the sphere: near-grazing roots lose about 1e-11 m to
                            // cancellation, and a point off the surface by that much breaks the
                            // next crossing test.
                            let n = (p - c).normalize();
                            best = Some((t, n, c + n * r));
                        }
                    }
                }
                best
            }
        }
    }

    pub fn contains(&self, p: V3) -> bool {
        match &self.geo {
            Geo::Prism(q) => q.contains(p),
            Geo::Spheres { n, s } => s[..*n as usize].iter().any(|&(c, r)| (p - c).length_squared() < r * r),
        }
    }

    /// Exact overlap test between two grains (with `other` already translated into the same
    /// periodic image). Touching does not count.
    pub fn overlaps(&self, other: &Grain) -> bool {
        if (self.c - other.c).length_squared() >= (self.br + other.br).powi(2) {
            return false;
        }
        match (&self.geo, &other.geo) {
            (Geo::Spheres { n: na, s: sa }, Geo::Spheres { n: nb, s: sb }) => {
                sa[..*na as usize].iter().any(|&(ca, ra)| {
                    sb[..*nb as usize].iter().any(|&(cb, rb)| (ca - cb).length_squared() < (ra + rb).powi(2))
                })
            }
            (Geo::Prism(a), Geo::Prism(b)) => !separated(a, b),
            _ => unreachable!("a packing holds one grain family"),
        }
    }
}

/// Separating axis test for two hexagonal prisms: the face normals of both and the cross
/// products of their edge directions (24 axes).
fn separated(a: &Prism, b: &Prism) -> bool {
    let va = a.vertices();
    let vb = b.vertices();
    let edges = |p: &Prism| [p.ax, p.ax.cross(p.sd[0]), p.ax.cross(p.sd[1]), p.ax.cross(p.sd[2])];
    let faces = |p: &Prism| [p.ax, p.sd[0], p.sd[1], p.sd[2]];
    let mut axes: Vec<V3> = Vec::with_capacity(24);
    axes.extend(faces(a));
    axes.extend(faces(b));
    for ea in edges(a) {
        for eb in edges(b) {
            let c = ea.cross(eb);
            let l = c.length();
            if l > 1e-9 {
                axes.push(c / l);
            }
        }
    }
    axes.iter().any(|&ax| {
        let (mut amin, mut amax, mut bmin, mut bmax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for v in &va {
            let x = v.dot(ax);
            amin = amin.min(x);
            amax = amax.max(x);
        }
        for v in &vb {
            let x = v.dot(ax);
            bmin = bmin.min(x);
            bmax = bmax.max(x);
        }
        amax <= bmin || bmax <= amin
    })
}

/// Unpolarised Fresnel reflectance for light going from index ratio `eta = n_i / n_t`.
/// Returns the reflectance and the transmitted cosine (None on total internal reflection).
pub fn fresnel(cos_i: f64, eta: f64) -> (f64, Option<f64>) {
    let sin_t2 = eta * eta * (1.0 - cos_i * cos_i);
    if sin_t2 >= 1.0 {
        return (1.0, None);
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    let rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    (0.5 * (rs * rs + rp * rp), Some(cos_t))
}

pub fn reflect(d: V3, n: V3) -> V3 {
    d - n * (2.0 * d.dot(n))
}

/// Refracted direction; `nf` faces the incident side (`d . nf < 0`).
pub fn refract(d: V3, nf: V3, eta: f64, cos_i: f64, cos_t: f64) -> V3 {
    (d * eta + nf * (eta * cos_i - cos_t)).normalize()
}
