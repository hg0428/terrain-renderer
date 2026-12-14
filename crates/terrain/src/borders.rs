//! A shared shading normal at every boundary sample used by the current cut.
//! Keep the perimeter even after the CPU source page is evicted. Interior
//! normals use the resident position grid directly in the vertex shader.
use foldhash::HashMap;
use glam::{DVec3, Vec3};
use render_core::precision::GpuPos;

#[derive(Clone, Copy, Default)]
struct Point {
    position: GpuPos,
    contribution: Vec3,
    next: u32,
}

pub(crate) struct Borders {
    side: usize,
    points: Vec<Point>,
    // Intrusive lists join all active copies of one exact surface point.
    heads: HashMap<GpuPos, u32>,
    active: Vec<bool>,
    wanted: Vec<bool>,
    words: Vec<u32>,
    dirty: Vec<bool>,
    ranges: Vec<std::ops::Range<usize>>,
}

// Clockwise perimeter, starting at (0,0), each corner exactly once.
fn perimeter(q: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..q)
        .map(|x| (x, 0))
        .chain((0..q).map(move |y| (q, y)))
        .chain((1..=q).rev().map(move |x| (x, q)))
        .chain((1..=q).rev().map(|y| (0, y)))
}

fn pack(n: Vec3) -> u32 {
    let p = n / n.abs().element_sum().max(1e-20);
    let fold = |x: f32, y: f32| {
        let v = if p.z < 0.0 {
            (1.0 - y.abs()).copysign(x)
        } else {
            x
        };
        (v * 32767.0).round() as i16 as u16 as u32
    };
    fold(p.x, p.y) | (fold(p.y, p.x) << 16)
}

const END: u32 = u32::MAX;

impl Borders {
    pub fn new(side: usize, slots: usize) -> Self {
        Self {
            side,
            points: vec![Point::default(); slots * 4 * (side - 1)],
            heads: HashMap::default(),
            active: vec![false; slots],
            wanted: vec![false; slots],
            words: vec![0; slots * 4 * (side - 1)],
            dirty: vec![false; slots],
            ranges: Vec::new(),
        }
    }

    pub fn cache(&mut self, slot: u32, grid: &[GpuPos]) {
        debug_assert!(!self.active[slot as usize], "a drawn slot was reclaimed");
        let side = self.side;
        let q = side - 1;
        let offset = slot as usize * 4 * q;
        let at = |x, y| grid[y * side + x];
        for ((x, y), out) in perimeter(q).zip(&mut self.points[offset..]) {
            let position = at(x, y);
            let diff = |a: GpuPos, b: GpuPos| (a.to_fixed() - b.to_fixed()).as_vec3();
            let u = diff(at((x + 1).min(q), y), at(x.saturating_sub(1), y));
            let v = diff(at(x, (y + 1).min(q)), at(x, y.saturating_sub(1)));
            let up = position.to_f64().as_vec3().normalize_or_zero();
            let mut n = u
                .normalize_or_zero()
                .cross(v.normalize_or_zero())
                .normalize_or_zero();
            if n.dot(up) < 0.0 {
                n = -n;
            }
            if n == Vec3::ZERO {
                n = up;
            }
            // A corner contributes half as much solid angle as a straight edge.
            if (x == 0 || x == q) && (y == 0 || y == q) {
                n *= 0.5;
            }
            *out = Point {
                position,
                contribution: n,
                next: END,
            };
        }
    }

    // Add/remove one contribution and update just the copies at this exact
    // point. Recompute from the short list to avoid drift over long replays.
    fn change(&mut self, index: u32, entering: bool) {
        let p = self.points[index as usize];
        let head = if entering {
            self.points[index as usize].next = self.heads.insert(p.position, index).unwrap_or(END);
            index
        } else {
            let first = self
                .heads
                .get_mut(&p.position)
                .expect("active boundary sample");
            if *first == index {
                *first = p.next;
            } else {
                let mut prev = *first;
                while self.points[prev as usize].next != index {
                    prev = self.points[prev as usize].next;
                }
                self.points[prev as usize].next = p.next;
            }
            if *first == END {
                self.heads.remove(&p.position);
                return;
            }
            *first
        };
        let mut sum = DVec3::ZERO;
        let mut i = head;
        while i != END {
            let point = self.points[i as usize];
            sum += point.contribution.as_dvec3();
            i = point.next;
        }
        let normal = pack(sum.as_vec3());
        i = head;
        while i != END {
            if self.words[i as usize] != normal {
                self.words[i as usize] = normal;
                self.dirty[i as usize / (4 * (self.side - 1))] = true;
            }
            i = self.points[i as usize].next;
        }
    }

    pub fn prepare(&mut self, slots: impl Iterator<Item = u32>) {
        self.wanted.fill(false);
        for slot in slots {
            self.wanted[slot as usize] = true;
        }
        let len = 4 * (self.side - 1);
        if self.active != self.wanted {
            // Remove all outgoing patches before inserting the new cut.
            for entering in [false, true] {
                for slot in 0..self.active.len() {
                    if self.wanted[slot] == entering && self.active[slot] != entering {
                        for i in slot * len..(slot + 1) * len {
                            self.change(i as u32, entering);
                        }
                        self.active[slot] = entering;
                        self.dirty[slot] = entering;
                    }
                }
            }
        }
        // Preserve dirty flags until submission. Coalesce adjacent slots so
        // updates do not need one staging allocation per affected patch.
        self.ranges.clear();
        for (slot, &dirty) in self.dirty.iter().enumerate() {
            if !dirty {
                continue;
            }
            let start = slot * len;
            if let Some(last) = self.ranges.last_mut()
                && last.end == start
            {
                last.end += len;
            } else {
                self.ranges.push(start..start + len);
            }
        }
    }

    pub fn pending(&self) -> impl Iterator<Item = (u64, &[u8])> {
        self.ranges.iter().map(|r| {
            (
                (r.start * 4) as u64,
                bytemuck::cast_slice(&self.words[r.clone()]),
            )
        })
    }

    pub fn commit(&mut self) {
        self.dirty.fill(false);
        self.ranges.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lod::{CubeFace, TileKey};

    // Shared vertices must shade identically even where two fine corners meet a coarse edge.
    #[test]
    fn mixed_edges_share_normals_and_aborted_draw_tables_are_retried() {
        let mut b = Borders::new(5, 3);
        let coarse = TileKey::new(CubeFace::PosZ, 1, 0, 0).unwrap();
        let fine = TileKey::new(CubeFace::PosZ, 2, 2, 0).unwrap();
        let lower = TileKey::new(CubeFace::PosZ, 2, 2, 1).unwrap();
        let cut = [(coarse, 2), (fine, 0), (lower, 1)];
        for (key, slot) in cut {
            let grid: Vec<_> = (0..25)
                .map(|i| {
                    let d = key.sample(i % 5, i / 5, 4).unwrap();
                    GpuPos::from_f64(d * (1000.0 + 100.0 * (d.y * 13.0).sin())).unwrap()
                })
                .collect();
            b.cache(slot, &grid);
        }
        b.prepare(cut.into_iter().map(|(_, slot)| slot));
        let first = b.words.clone();
        assert_eq!(first.len(), 3 * 16);
        b.prepare(cut.into_iter().map(|(_, slot)| slot));
        assert_eq!(
            b.pending().next().unwrap().1,
            bytemuck::cast_slice::<_, u8>(&first)
        );
        b.commit();
        b.prepare(cut.into_iter().map(|(_, slot)| slot));
        assert!(b.pending().next().is_none());
        let edge = |patch: usize, i: usize| first[cut[patch].1 as usize * 16 + i];
        for i in 0..=2 {
            assert_eq!(edge(0, 4 + i), edge(1, (16 - 2 * i) % 16));
            assert_eq!(edge(0, 6 + i), edge(2, (16 - 2 * i) % 16));
        }
        b.prepare([2].into_iter());
        assert_ne!(b.words[38], first[38]);
        assert_eq!(b.pending().next().unwrap().0, 128);
    }
}
