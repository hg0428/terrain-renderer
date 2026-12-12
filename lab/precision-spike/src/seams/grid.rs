//! A shared quadratic approximation to the reference sphere.
//! Cell ownership is a function of the dyadic sample address alone. It cannot
//! depend on which patch, level, face, camera or page requested the vertex.
use std::collections::HashMap;

use super::{Edge, GpuPos, Pod, Q, RADIUS, TileKey, Zeroable, fixed};

const LEVEL: u8 = 13;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Cell {
    center: GpuPos,
    pad: [u32; 2],
    coefficients: [[f32; 4]; 6],
    band_steps: [i32; 4],
}

impl Cell {
    fn new(key: TileKey) -> Self {
        let p = |i, j| key.sample(i, j, 2).unwrap() * RADIUS;
        let c = p(1, 1);
        let u = (p(2, 1) - p(0, 1)) * 0.5;
        let v = (p(1, 2) - p(1, 0)) * 0.5;
        let uu = (p(2, 1) + p(0, 1)) * 0.5 - c;
        let vv = (p(1, 2) + p(1, 0)) * 0.5 - c;
        let uv = (p(2, 2) - p(0, 2) - p(2, 0) + p(0, 0)) * 0.25;
        // One 1024 m band in units of four fixed steps. Round once in f64.
        let scale = 1024.0 / (4.0 * precision::RESOLUTION);
        let band_steps = (c / RADIUS * scale).round().as_ivec3().extend(0).to_array();
        Self {
            center: fixed(c),
            band_steps,
            pad: [0; 2],
            coefficients: [c / RADIUS, u, v, uu, uv, vv].map(|a| a.as_vec3().extend(0.0).to_array()),
        }
    }
}

#[derive(Default)]
pub(super) struct Grid {
    pub cells: Vec<Cell>,
    ids: HashMap<TileKey, u32>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Address {
    cell: u32,
    u: f32,
    v: f32,
    height: f32,
}

impl Grid {
    pub fn address(&mut self, patch: TileKey, x: u32, y: u32, height: f32) -> Address {
        let (tx, ty) = patch.xy();
        let count = u64::from(Q) << patch.level();
        let i = u64::from(tx) * u64::from(Q) + u64::from(x);
        let j = u64::from(ty) * u64::from(Q) + u64::from(y);
        let mut owner = (patch.face(), i, j);
        // On a cube corner both neighbours are contenders. Use the same face
        // order from all three sides. TileKey guarantees identical edge order.
        for (edge, on_edge, along) in [
            (Edge::MinU, i == 0, j), (Edge::MaxU, i == count, j),
            (Edge::MinV, j == 0, i), (Edge::MaxV, j == count, i),
        ] {
            if !on_edge { continue; }
            let (other, shared) = patch.neighbor(edge);
            let (a, b) = match shared {
                Edge::MinU => (0, along), Edge::MaxU => (count, along),
                Edge::MinV => (along, 0), Edge::MaxV => (along, count),
            };
            owner = owner.min((other.face(), a, b));
        }
        let axis = |k: u64| {
            let scaled = k << LEVEL;
            let cell = (scaled / count).min((1 << LEVEL) - 1);
            let fraction = (scaled - cell * count) as f64 / count as f64;
            (cell as u32, (2.0 * fraction - 1.0) as f32)
        };
        let (cx, u) = axis(owner.1);
        let (cy, v) = axis(owner.2);
        let key = TileKey::new(owner.0, LEVEL, cx, cy).unwrap();
        let cell = *self.ids.entry(key).or_insert_with(|| {
            self.cells.push(Cell::new(key));
            (self.cells.len() - 1) as u32
        });
        Address { cell, u, v, height }
    }
}
