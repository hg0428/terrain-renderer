//! Grain families and their periodic packing. Grains are generated at their final size, then
//! compressed by Monte Carlo moves: random shakes that never create an overlap, and uniform
//! growth steps that are kept only if no pair overlaps. Positions wrap on every axis.
use crate::geom::{Grain, MAX_SPH, Prism};
use crate::rng::Rng;
use glam::{DMat3, DQuat, DVec3 as V3};

const PACK_MARGIN: f64 = 1.001;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    Sphere,
    Cluster,
    Prism,
    Plate,
}

impl Shape {
    pub fn parse(s: &str) -> Result<Shape, String> {
        Ok(match s {
            "sphere" | "rounded" => Shape::Sphere,
            "cluster" | "sintered" => Shape::Cluster,
            "prism" | "faceted" => Shape::Prism,
            "plate" => Shape::Plate,
            _ => return Err(format!("unknown shape {s}; use sphere, cluster, prism or plate")),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Shape::Sphere => "sphere",
            Shape::Cluster => "cluster",
            Shape::Prism => "prism",
            Shape::Plate => "plate",
        }
    }
}

#[derive(Clone, Debug)]
pub struct PackSpec {
    pub shape: Shape,
    /// Mean equivalent optical radius 3V/S of a grain, metres.
    pub r_opt: f64,
    pub phi: f64,
    /// Log-normal spread of the size factor.
    pub sigma: f64,
    pub cell_xy: f64,
    /// Minimum cell height; the default of 16 optical radii suits dense snow only.
    pub cell_z_min: f64,
    pub tilt_sigma_deg: f64,
    pub seed: u64,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct PackInfo {
    pub shape: &'static str,
    pub grains: usize,
    pub cell_xy_mm: f64,
    pub cell_z_mm: f64,
    pub phi_target: f64,
    /// Sum of grain volumes over the cell volume, after the final scale.
    pub phi_achieved: f64,
    /// Volume fraction by point sampling the traced geometry (set after the scene is built).
    pub phi_point_sampled: f64,
    pub density_kg_m3: f64,
    /// Mean of 3V/S over grains, mm.
    pub r_opt_mean_mm: f64,
    /// 3 sum(V) / sum(S) over all grains, mm. This is what the continuum model is given.
    pub r_sauter_mm: f64,
    pub surface_per_volume_per_m: f64,
    pub final_scale: f64,
    pub stalled: bool,
    pub iterations: usize,
    pub seconds: f64,
}

pub struct Packing {
    pub grains: Vec<Grain>,
    pub lxy: f64,
    pub lz: f64,
    pub info: PackInfo,
}

#[derive(Clone, Copy)]
struct Base {
    sph: [(V3, f64); MAX_SPH],
    ns: usize,
    apo: f64,
    hh: f64,
    rot: DMat3,
    br: f64,
    v: f64,
    s: f64,
    iso: bool,
    prism: bool,
}

impl Base {
    fn world(&self, c: V3, k: f64) -> Grain {
        if self.prism {
            Grain::prism(Prism::new(c, self.rot, self.apo * k, self.hh * k))
        } else {
            let mut list = [(V3::ZERO, 0.0); MAX_SPH];
            for i in 0..self.ns {
                list[i] = (c + self.rot * self.sph[i].0 * k, self.sph[i].1 * k);
            }
            Grain::spheres(&list[..self.ns], c, self.br * k)
        }
    }
}

fn random_rotation(rng: &mut Rng) -> DMat3 {
    let q = DQuat::from_xyzw(rng.normal(), rng.normal(), rng.normal(), rng.normal()).normalize();
    DMat3::from_quat(q)
}

fn frame_with_axis(axis: V3, spin: f64) -> DMat3 {
    let (a, b) = axis.any_orthonormal_pair();
    let (s, c) = spin.sin_cos();
    DMat3::from_cols(a * c + b * s, b * c - a * s, axis)
}

/// Volume and surface area of a union of spheres by Monte Carlo (deterministic sample set).
fn union_vs(list: &[(V3, f64)], rng: &mut Rng) -> (f64, f64) {
    let inside = |p: V3, skip: Option<usize>| {
        list.iter().enumerate().any(|(j, &(c, r))| Some(j) != skip && (p - c).length_squared() < r * r)
    };
    let b = list.iter().map(|&(c, r)| c.abs().max_element() + r).fold(0.0, f64::max);
    let n = 24_000;
    let hits = (0..n)
        .filter(|_| inside(V3::new(2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0) * b, None))
        .count();
    let v = hits as f64 / n as f64 * (2.0 * b).powi(3);
    let mut s = 0.0;
    for (i, &(c, r)) in list.iter().enumerate() {
        let m = 6_000;
        let free = (0..m).filter(|_| !inside(c + rng.sphere() * r * (1.0 - 1e-9) * (1.0 + 2e-9), Some(i))).count();
        s += 4.0 * std::f64::consts::PI * r * r * free as f64 / m as f64;
    }
    (v, s)
}

fn make_base(spec: &PackSpec, rng: &mut Rng) -> Base {
    let f = (spec.sigma * rng.normal().clamp(-3.0, 3.0) - 0.5 * spec.sigma * spec.sigma).exp();
    let rho = spec.r_opt * f;
    let pi = std::f64::consts::PI;
    match spec.shape {
        Shape::Sphere => Base {
            sph: [(V3::ZERO, rho); MAX_SPH],
            ns: 1,
            apo: 0.0,
            hh: 0.0,
            rot: DMat3::IDENTITY,
            br: rho,
            v: 4.0 / 3.0 * pi * rho.powi(3),
            s: 4.0 * pi * rho * rho,
            iso: false,
            prism: false,
        },
        Shape::Cluster => {
            let n = 2 + (rng.unit() * 3.0) as usize % 3;
            let mut list: Vec<(V3, f64)> = Vec::new();
            for k in 0..n {
                let r = (spec.sigma * rng.normal().clamp(-2.0, 2.0)).exp();
                if k == 0 {
                    list.push((V3::ZERO, r));
                } else {
                    let (ca, ra) = list[(rng.unit() * k as f64) as usize % k];
                    let u = 0.55 + 0.30 * rng.unit();
                    list.push((ca + rng.sphere() * (ra + r) * u, r));
                }
            }
            let centroid = list.iter().map(|x| x.0).sum::<V3>() / n as f64;
            list.iter_mut().for_each(|x| x.0 -= centroid);
            let (v, s) = union_vs(&list, rng);
            let k = rho / (3.0 * v / s);
            let mut sph = [(V3::ZERO, 0.0); MAX_SPH];
            for (i, &(c, r)) in list.iter().enumerate() {
                sph[i] = (c * k, r * k);
            }
            let br = list.iter().map(|&(c, r)| c.length() + r).fold(0.0, f64::max) * k;
            Base { sph, ns: n, apo: 0.0, hh: 0.0, rot: random_rotation(rng), br, v: v * k.powi(3), s: s * k * k, iso: true, prism: false }
        }
        Shape::Prism | Shape::Plate => {
            let q = if spec.shape == Shape::Prism { 1.0 } else { 0.2 };
            // rho = 3V/S for V = 3 sqrt(3) a^2 h, S = 3 sqrt(3) a^2 + 12 a h, h = q a.
            let r3 = 3f64.sqrt();
            let a = rho * (3.0 * r3 + 12.0 * q) / (9.0 * r3 * q);
            let hh = q * a;
            let apo = a * 30f64.to_radians().cos();
            let (rot, iso) = if spec.shape == Shape::Prism {
                (random_rotation(rng), true)
            } else {
                let tilt = (spec.tilt_sigma_deg.to_radians() * rng.normal()).abs().min(std::f64::consts::FRAC_PI_2);
                let az = std::f64::consts::TAU * rng.unit();
                let axis = V3::new(tilt.sin() * az.cos(), tilt.sin() * az.sin(), tilt.cos());
                (frame_with_axis(axis, std::f64::consts::TAU * rng.unit()), false)
            };
            Base {
                sph: [(V3::ZERO, 0.0); MAX_SPH],
                ns: 0,
                apo,
                hh,
                rot,
                br: (a * a + hh * hh).sqrt(),
                v: 3.0 * r3 * a * a * hh,
                s: 3.0 * r3 * a * a + 12.0 * a * hh,
                iso,
                prism: true,
            }
        }
    }
}

/// One isolated grain drawn from the same size and orientation laws as the packing, for
/// statistics that need many distinct orientations (glints).
pub fn sample_grain(spec: &PackSpec, rng: &mut Rng) -> Grain {
    make_base(spec, rng).world(V3::ZERO, 1.0)
}

struct Packer {
    base: Vec<Base>,
    pos: Vec<V3>,
    gr: Vec<Grain>,
    cells: Vec<Vec<u32>>,
    n: [usize; 3],
    cs: [f64; 3],
    l: V3,
}

impl Packer {
    fn cell_index(&self, p: V3) -> usize {
        let ix = ((p.x / self.cs[0]) as usize).min(self.n[0] - 1);
        let iy = ((p.y / self.cs[1]) as usize).min(self.n[1] - 1);
        let iz = ((p.z / self.cs[2]) as usize).min(self.n[2] - 1);
        (iz * self.n[1] + iy) * self.n[0] + ix
    }

    fn wrap(&self, p: V3) -> V3 {
        V3::new(p.x.rem_euclid(self.l.x), p.y.rem_euclid(self.l.y), p.z.rem_euclid(self.l.z))
    }

    fn for_neighbors(&self, p: V3, mut f: impl FnMut(u32) -> bool) -> bool {
        let ix = ((p.x / self.cs[0]) as i64).min(self.n[0] as i64 - 1);
        let iy = ((p.y / self.cs[1]) as i64).min(self.n[1] as i64 - 1);
        let iz = ((p.z / self.cs[2]) as i64).min(self.n[2] as i64 - 1);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let x = (ix + dx).rem_euclid(self.n[0] as i64) as usize;
                    let y = (iy + dy).rem_euclid(self.n[1] as i64) as usize;
                    let z = (iz + dz).rem_euclid(self.n[2] as i64) as usize;
                    for &j in &self.cells[(z * self.n[1] + y) * self.n[0] + x] {
                        if f(j) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn image(&self, from: V3, other: &Grain) -> Grain {
        let d = other.c - from;
        let shift = V3::new(-(d.x / self.l.x).round() * self.l.x, -(d.y / self.l.y).round() * self.l.y, -(d.z / self.l.z).round() * self.l.z);
        other.translated(shift)
    }

    fn collides(&self, skip: usize, cand: &Grain) -> bool {
        self.for_neighbors(cand.c, |j| {
            j as usize != skip && cand.overlaps(&self.image(cand.c, &self.gr[j as usize]))
        })
    }

    /// Exactly overlapping pairs (i < j) with the unit vector from j toward i and a bounding
    /// penetration depth that sizes the push.
    fn overlapping_pairs(&self) -> Vec<(usize, usize, V3, f64)> {
        let mut out = Vec::new();
        for i in 0..self.gr.len() {
            let gi = self.gr[i];
            self.for_neighbors(gi.c, |j| {
                let j = j as usize;
                if j > i {
                    let gj = self.image(gi.c, &self.gr[j]);
                    if gi.overlaps(&gj) {
                        let d = gi.c - gj.c;
                        let len = d.length().max(1e-15);
                        out.push((i, j, d / len, (gi.br + gj.br - len).max(0.0)));
                    }
                }
                false
            });
        }
        out
    }

    fn rebuild_cells(&mut self) {
        self.cells.iter_mut().for_each(Vec::clear);
        for i in 0..self.pos.len() {
            let c = self.cell_index(self.pos[i]);
            self.cells[c].push(i as u32);
        }
    }
}

pub fn pack(spec: &PackSpec) -> Packing {
    let t0 = std::time::Instant::now();
    let mut rng = Rng::new(spec.seed, 0x9ac4);
    let lxy = spec.cell_xy;
    // Generate until the volume matches, growing the cell height once the largest grain is known.
    let mut base: Vec<Base> = Vec::new();
    let mut lz = (16.0 * spec.r_opt).max(spec.cell_z_min);
    let mut vsum = 0.0;
    loop {
        while vsum < spec.phi * lxy * lxy * lz {
            let b = make_base(spec, &mut rng);
            vsum += b.v;
            base.push(b);
        }
        let brmax = base.iter().map(|b| b.br).fold(0.0, f64::max);
        let need = 2.0 * PACK_MARGIN * brmax * 3.05;
        if need <= lz {
            break;
        }
        lz = need;
    }
    // Keep the volume as close to the target as the grain count allows.
    let vcell = lxy * lxy * lz;
    while base.len() > 1 && (vsum - base.last().unwrap().v - spec.phi * vcell).abs() < (vsum - spec.phi * vcell).abs() {
        vsum -= base.pop().unwrap().v;
    }
    let n = base.len();
    let brmax = base.iter().map(|b| b.br).fold(0.0, f64::max) * PACK_MARGIN;
    let l = V3::new(lxy, lxy, lz);
    let g = 2.0 * brmax;
    let nn = [(lxy / g) as usize, (lxy / g) as usize, (lz / g) as usize];
    assert!(nn.iter().all(|&k| k >= 3), "cell too small for the largest grain");
    let mut pk = Packer {
        pos: vec![V3::ZERO; n],
        gr: Vec::with_capacity(n),
        cells: vec![Vec::new(); nn[0] * nn[1] * nn[2]],
        n: nn,
        cs: [lxy / nn[0] as f64, lxy / nn[1] as f64, lz / nn[2] as f64],
        l,
        base,
    };
    let phi_full = vsum / vcell;
    let lam0 = (0.03 / phi_full).cbrt().min(1.0);
    // Dilute random placement.
    pk.gr = vec![pk.base[0].world(V3::ZERO, 0.0); n];
    for i in 0..n {
        loop {
            let c = V3::new(rng.unit() * lxy, rng.unit() * lxy, rng.unit() * lz);
            let cand = pk.base[i].world(c, lam0 * PACK_MARGIN);
            // Grains not yet placed hold a zero-size grain at the origin; they are not in cells.
            if !pk.collides(i, &cand) {
                pk.pos[i] = c;
                pk.gr[i] = cand;
                let ci = pk.cell_index(c);
                pk.cells[ci].push(i as u32);
                break;
            }
        }
    }
    let r_mean = spec.r_opt;
    let (mut lam, mut grow, mut step) = (lam0, 0.05, 0.2 * r_mean);
    let (mut iterations, mut stalled) = (0usize, false);
    while lam < 1.0 {
        iterations += 1;
        if iterations > 60_000 {
            stalled = true;
            break;
        }
        // Shake: translate (and for isotropic grains rotate) one grain at a time, never into overlap.
        let mut accepted = 0usize;
        for i in 0..n {
            let mut c = pk.pos[i] + (rng.sphere() * rng.unit().cbrt()) * step;
            c = pk.wrap(c);
            let mut b = pk.base[i];
            if b.iso {
                let axis = rng.sphere();
                b.rot = DMat3::from_quat(DQuat::from_axis_angle(axis, rng.normal() * step / r_mean * 0.5)) * b.rot;
            }
            let cand = b.world(c, lam * PACK_MARGIN);
            if !pk.collides(i, &cand) {
                let old = pk.cell_index(pk.pos[i]);
                let new = pk.cell_index(c);
                if old != new {
                    let k = pk.cells[old].iter().position(|&x| x as usize == i).unwrap();
                    pk.cells[old].swap_remove(k);
                    pk.cells[new].push(i as u32);
                }
                pk.pos[i] = c;
                pk.base[i] = b;
                pk.gr[i] = cand;
                accepted += 1;
            }
        }
        let rate = accepted as f64 / n as f64;
        if rate > 0.45 {
            step = (step * 1.1).min(0.5 * r_mean);
        } else if rate < 0.25 {
            step = (step * 0.9).max(1e-5 * r_mean);
        }
        if iterations % 100 == 0 && std::env::var_os("SNOW_GRAINS_VERBOSE").is_some() {
            eprintln!("    iter {iterations}: scale {lam:.4} grow {grow:.2e} step {:.2e} accept {rate:.2}", step / r_mean);
        }
        // Grow past touching, then relax: push overlapping pairs apart until none overlap.
        let try_lam = (lam * (1.0 + grow)).min(1.0);
        let saved = (pk.pos.clone(), pk.base.clone());
        let mut ok = false;
        for _pass in 0..80 {
            pk.gr = (0..n).map(|i| pk.base[i].world(pk.pos[i], try_lam * PACK_MARGIN)).collect();
            let pairs = pk.overlapping_pairs();
            if pairs.is_empty() {
                ok = true;
                break;
            }
            let mut disp = vec![V3::ZERO; n];
            for (i, j, dir, pen) in pairs {
                let amt = (0.3 * pen).clamp(2e-3 * r_mean, 0.1 * r_mean);
                disp[i] += dir * amt;
                disp[j] -= dir * amt;
            }
            for i in 0..n {
                let len = disp[i].length();
                if len > 0.0 {
                    let d = disp[i] * (len.min(0.2 * r_mean) / len);
                    pk.pos[i] = pk.wrap(pk.pos[i] + d);
                    if pk.base[i].iso {
                        let axis = rng.sphere();
                        pk.base[i].rot = DMat3::from_quat(DQuat::from_axis_angle(axis, rng.normal() * 0.05)) * pk.base[i].rot;
                    }
                }
            }
            pk.rebuild_cells();
        }
        if ok {
            lam = try_lam;
            grow = (grow * 1.3).min(0.05);
        } else {
            pk.pos = saved.0;
            pk.base = saved.1;
            pk.rebuild_cells();
            pk.gr = (0..n).map(|i| pk.base[i].world(pk.pos[i], lam * PACK_MARGIN)).collect();
            grow *= 0.5;
            if grow < 1e-6 {
                stalled = true;
                break;
            }
        }
    }
    let lam_final = lam;
    // The packed geometry carried PACK_MARGIN; the traced geometry does not, leaving a gap.
    let grains: Vec<Grain> = (0..n).map(|i| pk.base[i].world(pk.pos[i], lam_final)).collect();
    let (vs, ss): (f64, f64) = pk.base.iter().fold((0.0, 0.0), |a, b| (a.0 + b.v, a.1 + b.s));
    let (v, s) = (vs * lam_final.powi(3), ss * lam_final.powi(2));
    let rho_mean = pk.base.iter().map(|b| 3.0 * b.v / b.s).sum::<f64>() / n as f64 * lam_final;
    let info = PackInfo {
        shape: spec.shape.name(),
        grains: n,
        cell_xy_mm: lxy * 1e3,
        cell_z_mm: lz * 1e3,
        phi_target: spec.phi,
        phi_achieved: v / vcell,
        phi_point_sampled: 0.0,
        density_kg_m3: 917.0 * v / vcell,
        r_opt_mean_mm: rho_mean * 1e3,
        r_sauter_mm: 3.0 * v / s * 1e3,
        surface_per_volume_per_m: s / v,
        final_scale: lam_final,
        stalled,
        iterations,
        seconds: t0.elapsed().as_secs_f64(),
    };
    Packing { grains, lxy, lz, info }
}
