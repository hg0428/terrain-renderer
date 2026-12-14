//! The periodic grain cell as a ray-traceable medium, laterally infinite and with the cell
//! repeated downward. Rays carry true (unwrapped) positions; geometry is looked up modulo the
//! cell. Only grains whose centre lies below z = 0 exist, so the top grains protrude.
//!
//! True z coordinate: a cell-local grain at height z in [0, lz) appears at z + t*lz for any
//! integer tile t, and exists when t <= -1. The surface plane is z = 0.
use crate::geom::Grain;
use glam::DVec3 as V3;

#[derive(Clone, Copy)]
struct Entry {
    grain: u32,
    s: [i8; 3],
}

pub struct Scene {
    pub grains: Vec<Grain>,
    lx: f64,
    lz: f64,
    nv: [i64; 3],
    vs: [f64; 3],
    start: Vec<u32>,
    entries: Vec<Entry>,
    /// Highest point of any grain; nothing exists above it.
    pub ztop: f64,
    /// Bottom of the explicit region (negative).
    pub floor_z: f64,
}

pub enum Air {
    Escaped,
    Floor { t: f64 },
    Hit { n: V3, p: V3, grain: u32, shift: V3 },
}

fn voxel_box_dist2(lo: V3, hi: V3, c: V3) -> f64 {
    let d = (lo - c).max(V3::ZERO).max(c - hi);
    d.length_squared()
}

impl Scene {
    pub fn new(grains: Vec<Grain>, lx: f64, lz: f64, depth_tiles: usize) -> Scene {
        // Voxels about 1.6 mean bounding radii wide keep the candidate lists short.
        let brmean = grains.iter().map(|g| g.br).sum::<f64>() / grains.len() as f64;
        let nxy = ((lx / (1.6 * brmean)) as i64).max(1);
        let nz = ((lz / (1.6 * brmean)) as i64).max(1);
        let vs = [lx / nxy as f64, lx / nxy as f64, lz / nz as f64];
        let nv = [nxy, nxy, nz];
        let total = (nv[0] * nv[1] * nv[2]) as usize;
        let ztop = grains.iter().map(|g| g.c.z + g.br).fold(f64::MIN, f64::max) - lz + 1e-9;
        let mut scene = Scene {
            grains,
            lx,
            lz,
            nv,
            vs,
            start: vec![0; total + 1],
            entries: Vec::new(),
            ztop,
            floor_z: -(depth_tiles as f64) * lz,
        };
        let mut lists: Vec<Vec<Entry>> = vec![Vec::new(); total];
        let lvec = V3::new(lx, lx, lz);
        for (gi, g) in scene.grains.iter().enumerate() {
            for sx in -1i8..=1 {
                for sy in -1i8..=1 {
                    for sz in -1i8..=1 {
                        let c = g.c + V3::new(sx as f64, sy as f64, sz as f64) * lvec;
                        let lo = ((c - V3::splat(g.br)) / V3::new(vs[0], vs[1], vs[2])).floor();
                        let hi = ((c + V3::splat(g.br)) / V3::new(vs[0], vs[1], vs[2])).floor();
                        for k in (lo.z as i64).max(0)..=(hi.z as i64).min(nv[2] - 1) {
                            for j in (lo.y as i64).max(0)..=(hi.y as i64).min(nv[1] - 1) {
                                for i in (lo.x as i64).max(0)..=(hi.x as i64).min(nv[0] - 1) {
                                    let vlo = V3::new(i as f64 * vs[0], j as f64 * vs[1], k as f64 * vs[2]);
                                    let vhi = vlo + V3::new(vs[0], vs[1], vs[2]);
                                    if voxel_box_dist2(vlo, vhi, c) <= g.br * g.br {
                                        lists[((k * nv[1] + j) * nv[0] + i) as usize].push(Entry { grain: gi as u32, s: [sx, sy, sz] });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (v, l) in lists.iter().enumerate() {
            scene.start[v + 1] = scene.start[v] + l.len() as u32;
        }
        scene.entries = lists.into_iter().flatten().collect();
        scene
    }

    fn voxel_entries(&self, i: i64, j: i64, k: i64) -> (&[Entry], V3) {
        let (li, lj, lk) = (i.rem_euclid(self.nv[0]), j.rem_euclid(self.nv[1]), k.rem_euclid(self.nv[2]));
        let (ti, tj, tk) = (i.div_euclid(self.nv[0]), j.div_euclid(self.nv[1]), k.div_euclid(self.nv[2]));
        let v = ((lk * self.nv[1] + lj) * self.nv[0] + li) as usize;
        (&self.entries[self.start[v] as usize..self.start[v + 1] as usize], V3::new(ti as f64, tj as f64, tk as f64))
    }

    fn shift_of(&self, tile: V3, s: [i8; 3]) -> V3 {
        V3::new((tile.x + s[0] as f64) * self.lx, (tile.y + s[1] as f64) * self.lx, (tile.z + s[2] as f64) * self.lz)
    }

    /// The grain containing `p`, with its image shift, if any.
    pub fn locate(&self, p: V3) -> Option<(u32, V3)> {
        let (i, j, k) = ((p.x / self.vs[0]).floor() as i64, (p.y / self.vs[1]).floor() as i64, (p.z / self.vs[2]).floor() as i64);
        let (entries, tile) = self.voxel_entries(i, j, k);
        for e in entries {
            if tile.z + e.s[2] as f64 > -1.0 {
                continue;
            }
            let sh = self.shift_of(tile, e.s);
            if self.grains[e.grain as usize].contains(p - sh) {
                return Some((e.grain, sh));
            }
        }
        None
    }

    /// First grain hit by a ray travelling through air, or the plane where it leaves the
    /// explicit region (above the top, or down through the floor).
    pub fn trace_air(&self, o: V3, d: V3) -> Air {
        let mut t0 = 0.0;
        if o.z > self.ztop {
            if d.z >= 0.0 {
                return Air::Escaped;
            }
            t0 = (self.ztop - o.z) / d.z;
        } else if o.z < self.floor_z {
            if d.z <= 0.0 {
                return Air::Floor { t: 0.0 };
            }
            t0 = (self.floor_z - o.z) / d.z;
        }
        let up = d.z > 0.0;
        let t_end = if d.z < 0.0 {
            (self.floor_z - o.z) / d.z
        } else if up {
            (self.ztop - o.z) / d.z
        } else {
            f64::INFINITY
        };
        let end = |t: f64| if up { Air::Escaped } else { Air::Floor { t } };
        // Amanatides-Woo traversal starting at the clipped entry point.
        let p = o + d * (t0 + 1e-13);
        let mut ijk = [(p.x / self.vs[0]).floor() as i64, (p.y / self.vs[1]).floor() as i64, (p.z / self.vs[2]).floor() as i64];
        let dv = [d.x, d.y, d.z];
        let ov = [o.x, o.y, o.z];
        let mut tmax = [f64::INFINITY; 3];
        let mut tdelta = [f64::INFINITY; 3];
        let mut step = [0i64; 3];
        for a in 0..3 {
            if dv[a] != 0.0 {
                step[a] = if dv[a] > 0.0 { 1 } else { -1 };
                let edge = (ijk[a] + (dv[a] > 0.0) as i64) as f64 * self.vs[a];
                tmax[a] = (edge - ov[a]) / dv[a];
                tdelta[a] = self.vs[a] / dv[a].abs();
            }
        }
        loop {
            let t_exit = tmax[0].min(tmax[1]).min(tmax[2]);
            let (entries, tile) = self.voxel_entries(ijk[0], ijk[1], ijk[2]);
            let mut best: Option<(f64, V3, V3, u32, V3)> = None;
            for e in entries {
                if tile.z + e.s[2] as f64 > -1.0 {
                    continue;
                }
                let sh = self.shift_of(tile, e.s);
                if let Some((t, n, pl)) = self.grains[e.grain as usize].cross(o - sh, d, false)
                    && t <= t_exit + 1e-12
                    && best.is_none_or(|b| t < b.0)
                {
                    best = Some((t, n, pl + sh, e.grain, sh));
                }
            }
            if let Some((t, n, p, grain, shift)) = best {
                if t < t_end {
                    return Air::Hit { n, p, grain, shift };
                }
                return end(t_end);
            }
            if t_exit >= t_end {
                return end(t_end);
            }
            let a = if tmax[0] <= tmax[1] && tmax[0] <= tmax[2] {
                0
            } else if tmax[1] <= tmax[2] {
                1
            } else {
                2
            };
            ijk[a] += step[a];
            tmax[a] += tdelta[a];
        }
    }

    pub fn voxel_stats(&self) -> (usize, f64) {
        let n = self.start.len() - 1;
        (n, self.entries.len() as f64 / n as f64)
    }
}
