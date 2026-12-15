//! The periodic grain cell as a ray-traceable medium, laterally infinite and with the cell
//! repeated downward. Rays carry true (unwrapped) positions; geometry is looked up modulo the
//! cell. Only grains whose centre lies below z = 0 exist, so the top grains protrude.
//!
//! In the flat case, a cell-local grain at height z in [0, lz) appears at z + t*lz
//! for integer tiles t <= -1. The crest experiment can also admit grains above z = 0.
use crate::geom::{Geo, Grain};
use glam::{DVec2 as V2, DVec3 as V3};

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
    crest_top_tiles: Vec<i64>,
    crest_cells: [usize; 2],
}

/// A ridge defined by the grain-centre envelope. Grains keep their original geometry and
/// packing. The reference trace itself determines the visible profile and cast shadows.
pub struct Crest {
    pub height: f64,
    pub cells_per_wavelength: usize,
}

/// Available relief scales for the bank experiment. Ripple height is measured
/// in metres. The count is the number of ripple wavelengths per bank period.
pub struct Bank {
    pub across_cells: usize,
    pub layer: Option<Layer>,
    /// Optional compact, rotationally symmetric mound instead of a ridge.
    pub mound_radius: Option<f64>,
    pub bend: f64,
    pub ripple_height: f64,
    pub ripple_count: usize,
    /// RMS phase perturbation in radians. Zero keeps the single carrier.
    pub phase_rms: f64,
    pub phase_seed: u64,
}

/// Bulk-equivalent depth, packet footprint radius and central thickness in metres.
/// A statistical model of clumped accumulation, without individual collision dynamics.
#[derive(Clone, Copy)]
pub struct Layer {
    pub depth: f64,
    pub radius: f64,
    pub peak: f64,
    pub seed: u64,
}

struct Packet {
    centre: V2,
    inv_radius_sq: f64,
    peak: f64,
}

/// Bin translated images of each footprint once. Grain queries then only
/// examine a short local list, including both sides of a periodic seam.
struct Deposits {
    cells: [usize; 2],
    scale: V2,
    bins: Vec<Vec<Packet>>,
}

impl Deposits {
    fn new(period: V2, layer: Layer) -> Self {
        assert!(layer.depth.is_finite() && layer.depth > 0.0);
        assert!(layer.peak.is_finite() && layer.peak > 0.0);
        assert!(layer.radius > 0.0 && 3.0 * layer.radius <= period.min_element());
        let grid = (period / layer.radius).floor();
        assert!(grid.is_finite() && grid.x * grid.y <= usize::MAX as f64);
        let scale = grid / period;
        let cells = [grid.x as usize, grid.y as usize];
        let mut bins: Vec<Vec<Packet>> = (0..cells[0]*cells[1]).map(|_| Vec::new()).collect();
        let mut rng = crate::rng::Rng::new(layer.seed, 0xacc0);
        let mut remaining = layer.depth * period.x * period.y;
        while remaining > 0.0 {
            let centre = V2::new(rng.unit(), rng.unit()) * period;
            let radius = layer.radius * (0.5 + rng.unit());
            // The integral of (1 - r²/R²)² over the footprint is pi R² / 3.
            // Only the last arrival may be a partial load.
            let area = std::f64::consts::PI * radius.powi(2) / 3.0;
            let volume = remaining.min(area * layer.peak);
            assert!(volume > 0.0 && remaining - volume < remaining, "unrepresentable packet load");
            remaining -= volume;
            let lo = ((centre - V2::splat(radius)) * scale).floor().as_i64vec2();
            let hi = ((centre + V2::splat(radius)) * scale).floor().as_i64vec2();
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let i = x.rem_euclid(cells[0] as i64) as usize;
                    let j = y.rem_euclid(cells[1] as i64) as usize;
                    let offset = V2::new(x.div_euclid(cells[0] as i64) as f64,
                                         y.div_euclid(cells[1] as i64) as f64);
                    bins[j*cells[0]+i].push(Packet {
                        centre: centre - offset * period,
                        inv_radius_sq: radius.powi(2).recip(),
                        peak: volume / area,
                    });
                }
            }
        }
        Self { cells, scale, bins }
    }

    fn depth(&self, point: V2) -> f64 {
        let cell = point * self.scale;
        let i = (cell.x as usize).min(self.cells[0]-1);
        let j = (cell.y as usize).min(self.cells[1]-1);
        self.bins[j*self.cells[0]+i].iter().map(|p| {
            let weight = (1.0 - point.distance_squared(p.centre) * p.inv_radius_sq).max(0.0);
            p.peak * weight * weight
        }).sum()
    }
}

impl Bank {
    // Periodic sidebands perturb the spacing and orientation of the ridges
    // without changing their height bound or adding noise to the radiance.
    fn phase_modes(&self, aspect: f64) -> Vec<V3> {
        if self.phase_rms == 0.0 {
            return Vec::new();
        }
        let mut rng = crate::rng::Rng::new(self.phase_seed, 0x51de);
        let limit = (self.ripple_count / 3).clamp(1, 12);
        (1..=limit).map(|i| {
            let ky = (rng.normal() * limit as f64 * aspect * 0.5).round();
            V3::new(i as f64, ky, rng.unit()) * std::f64::consts::TAU
        }).collect()
    }

    fn perturbation(&self, modes: &[V3], x: f64, y: f64) -> f64 {
        // Distinct integer x harmonics are orthogonal over the bank period.
        let sum: f64 = modes.iter().map(|m| (m.x * x + m.y * y + m.z).sin()).sum();
        sum * self.phase_rms * (2.0 / modes.len().max(1) as f64).sqrt()
    }
}

impl Crest {
    // Minimum image in each dimension. The support fits inside one period,
    // and the height and first two derivatives vanish at the support edge.
    fn mound_height(&self, xy: V2, period: V2, radius: f64) -> f64 {
        let offset = xy - (xy / period).round() * period;
        self.height * (1.0 - offset.length_squared() / radius.powi(2)).max(0.0).powi(3)
    }

    fn height_at(&self, cycles: f64) -> f64 {
        self.height * (0.5 + 0.5 * (std::f64::consts::TAU * cycles).cos())
    }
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
            crest_top_tiles: Vec::new(),
            crest_cells: [0; 2],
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

    pub fn with_crest(mut self, crest: Crest) -> Self {
        self.set_crest(crest, Bank {
            across_cells: 1, layer: None, mound_radius: None, bend: 0.0, ripple_height: 0.0, ripple_count: 1,
            phase_rms: 0.0, phase_seed: 0,
        });
        self
    }

    /// A repeatable bank control with a crest that varies across the slope.
    pub fn with_bank(mut self, crest: Crest, bank: Bank) -> Self {
        self.set_crest(crest, bank);
        self
    }

    fn set_crest(&mut self, crest: Crest, bank: Bank) {
        // Keep a conservative bound for every enabled grain, including its protruding cap.
        let radius = self.grains.iter().map(|grain| grain.br).fold(0.0, f64::max);
        self.ztop = crest.height + bank.ripple_height + radius + 1e-9;
        let wavelength = self.lx * crest.cells_per_wavelength as f64;
        let cross_wavelength = self.lx * bank.across_cells as f64;
        let period = V2::new(wavelength, cross_wavelength);
        let deposits = bank.layer.map(|layer| Deposits::new(period, layer));
        let mut highest = 0.0_f64;
        if let Some(radius) = bank.mound_radius {
            assert!(radius > 0.0 && 2.0 * radius <= period.min_element());
            assert!(bank.bend == 0.0 && bank.ripple_height == 0.0 && bank.phase_rms == 0.0);
        }
        let modes = bank.phase_modes(cross_wavelength / wavelength);
        self.crest_cells = [crest.cells_per_wavelength, bank.across_cells];
        self.crest_top_tiles.clear();
        for row in 0..bank.across_cells {
            for column in 0..crest.cells_per_wavelength {
                self.crest_top_tiles.extend(self.grains.iter().map(|grain| {
                    let x = column as f64 * self.lx + grain.c.x;
                    let y = row as f64 * self.lx + grain.c.y;
                    let height = if let Some(radius) = bank.mound_radius {
                        crest.mound_height(V2::new(x, y), period, radius)
                    } else {
                        let phase = std::f64::consts::TAU * y / cross_wavelength;
                        let cycles = x / wavelength;
                        let base = crest.height_at(cycles + bank.bend * phase.sin())
                            * (1.0 - bank.bend * (1.0 - phase.cos()));
                        let r = std::f64::consts::TAU * bank.ripple_count as f64 * cycles
                            + 0.95 * phase.sin() + 0.32 * (2.0 * phase).sin()
                            + bank.perturbation(&modes, cycles, y / cross_wavelength);
                        let envelope = 0.55 + 0.45 * (phase + std::f64::consts::TAU * cycles).sin();
                        base + bank.ripple_height * envelope * (0.5 + 0.5 * r.cos())
                    };
                    let height = height + deposits.as_ref().map_or(0.0, |d| d.depth(V2::new(x, y)));
                    highest = highest.max(height);
                    // Strictly below the envelope, even at an exact integer tile boundary.
                    ((height - grain.c.z) / self.lz).ceil() as i64 - 1
                }));
            }
        }
        self.ztop = self.ztop.max(highest + radius + 1e-9);
    }

    fn present(&self, entry: &Entry, tile: V3) -> bool {
        let grain_tile_z = tile.z as i64 + i64::from(entry.s[2]);
        if grain_tile_z < 0 || self.crest_top_tiles.is_empty() {
            return grain_tile_z < 0;
        }
        let count = self.grains.len();
        let grain_tile_x = tile.x as i64 + i64::from(entry.s[0]);
        let grain_tile_y = tile.y as i64 + i64::from(entry.s[1]);
        let column = grain_tile_x.rem_euclid(self.crest_cells[0] as i64) as usize;
        let row = grain_tile_y.rem_euclid(self.crest_cells[1] as i64) as usize;
        grain_tile_z <= self.crest_top_tiles[(row * self.crest_cells[0] + column) * count + entry.grain as usize]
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
            if !self.present(e, tile) {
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
                if !self.present(e, tile) {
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

    /// Visits sphere surfaces whose parent grain meets the bounds. The visitor still needs
    /// to discard buried parts of unions and account for camera and emitter visibility.
    pub fn visit_spheres(&self, lo: V3, hi: V3, mut visit: impl FnMut(V3, f64)) {
        let radius = self.grains.iter().map(|grain| grain.br).fold(0.0, f64::max);
        let tile_size = V3::new(self.lx, self.lx, self.lz);
        let first = ((lo - V3::splat(radius)) / tile_size).floor();
        let last = ((hi + V3::splat(radius)) / tile_size).floor();
        for z in first.z as i64..=last.z as i64 {
            for y in first.y as i64..=last.y as i64 {
                for x in first.x as i64..=last.x as i64 {
                    let tile = V3::new(x as f64, y as f64, z as f64);
                    let shift = tile * tile_size;
                    for (index, grain) in self.grains.iter().enumerate() {
                        let entry = Entry { grain: index as u32, s: [0; 3] };
                        let centre = grain.c + shift;
                        if voxel_box_dist2(lo, hi, centre) > grain.br * grain.br || !self.present(&entry, tile) {
                            continue;
                        }
                        if let Geo::Spheres { n, s } = grain.geo {
                            for (centre, radius) in &s[..n as usize] {
                                visit(*centre + shift, *radius);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Clipping arrivals at tile edges loses volume and draws a seam across 09.
    #[test]
    fn deposited_volume_wraps_without_an_edge_step() {
        let layer = Layer { depth: 0.00018, radius: 0.00072, peak: 0.00013, seed: 47 };
        let period = V2::new(0.005, 0.004);
        let deposits = Deposits::new(period, layer);
        let n = 256;
        let mut sum = 0.0;
        for i in 0..n {
            let u = (f64::from(i) + 0.5) / f64::from(n);
            let edge = |x, y| deposits.depth(period * V2::new(x, y));
            assert!((edge(0.0, u) - edge(1.0, u)).abs() < 1e-14);
            assert!((edge(u, 0.0) - edge(u, 1.0)).abs() < 1e-14);
            for j in 0..n {
                sum += edge(u, (f64::from(j) + 0.5) / f64::from(n));
            }
        }
        let mean = sum / f64::from(n*n);
        assert!((mean / layer.depth - 1.0).abs() < 1e-5, "{mean}");
    }

    #[test]
    fn mound_has_no_preferred_direction_or_edge_step() {
        let crest = Crest { height: 0.007, cells_per_wavelength: 22 };
        let period = V2::new(0.11, 0.105);
        let height = |p| crest.mound_height(p, period, 0.05);
        assert_eq!(height(V2::ZERO), crest.height);
        assert_eq!(height(V2::X * 0.051), 0.0);
        for i in 0..64 {
            let angle = f64::from(i) * std::f64::consts::TAU / 64.0;
            let p = V2::from_angle(angle) * 0.02;
            assert!((height(p) - height(V2::X * 0.02)).abs() < 1e-14);
            assert!((height(p) - height(p + period)).abs() < 1e-14);
        }
    }

    // Vary spacing without a seam, a phase bias or a different RMS on each bank.
    #[test]
    fn ripple_warp_is_periodic_and_normalized() {
        let bank = Bank {
            across_cells: 17, layer: None, mound_radius: None, bend: 0.14, ripple_height: 0.00052, ripple_count: 20,
            phase_seed: 1, phase_rms: 2.2,
        };
        let modes = bank.phase_modes(17.0 / 22.0);
        let (mut sum, mut power) = (0.0, 0.0);
        for i in 0..128 {
            let x = f64::from(i) / 128.0;
            let p = bank.perturbation(&modes, x, 0.25);
            assert!((p - bank.perturbation(&modes, x - 1.0, 1.25)).abs() < 1e-12);
            sum += p;
            power += p * p;
        }
        assert!(sum.abs() < 1e-10);
        assert!(((power / 128.0).sqrt() - bank.phase_rms).abs() < 1e-12);
    }

    // A displaced crest must add the same grain to point queries and light rays,
    // with the same result on either side of the periodic lookup seam.
    #[test]
    fn crest_grain_occupancy_is_consistent_across_the_period() {
        let centre = V3::splat(0.5);
        let radius = 0.1;
        let grain = Grain::spheres(&[(centre, radius)], centre, radius);
        let flat = Scene::new(vec![grain], 1.0, 1.0, 1);
        assert!(flat.locate(centre).is_none());
        assert!(matches!(flat.trace_air(centre + 2.0 * V3::Z, -V3::Z),
            Air::Hit { p, .. } if p.z < 0.0));
        let crest = flat.with_crest(Crest { height: 1.0, cells_per_wavelength: 4 });
        for x in [-4.5, -0.5, 0.5, 3.5, 4.5] {
            let point = V3::new(x, centre.y, centre.z);
            assert!(crest.locate(point).is_some(), "{x}");
            assert!(matches!(crest.trace_air(point + 2.0 * V3::Z, -V3::Z),
                Air::Hit { p, .. } if (p.z - 0.6).abs() < 1e-12), "{x}");
        }
        for x in [-2.5, 1.5, 2.5] {
            let point = V3::new(x, centre.y, centre.z);
            assert!(crest.locate(point).is_none(), "{x}");
            assert!(matches!(crest.trace_air(point + 2.0 * V3::Z, -V3::Z),
                Air::Hit { p, .. } if p.z < 0.0), "{x}");
        }
    }
}
