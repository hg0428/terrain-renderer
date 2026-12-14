//! Diagnostic partition maps, including cooked cube-sphere page/tile boundaries.
//!
//! Transport is never simulated per tile. These partitions are measuring partitions laid over the
//! connected domain afterwards, so the reported inflow/outflow is genuine transport across the
//! boundaries the cooked terrain asset will later use.

use std::collections::BTreeMap;
use std::io;

use glam::DVec3;
use lod::{CubeFace, TileKey};

use crate::grid::TerrainGrid;

/// Partition assignment for every simulation cell plus stable human-readable names.
#[derive(Debug, Clone)]
pub struct PartitionMap {
    /// Row-major partition index per terrain cell.
    pub indices: Vec<u32>,
    /// Names in numeric partition order.
    pub names: Vec<String>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Assigns cells to cooked cube-sphere tiles at `level`. This is the boundary set relevant to
/// `terrain::cook::bake_surface`: snow crossing from one tile's catchment to another is counted as
/// boundary transport even though the transport solver itself sees one connected grid.
pub fn cube_tile_partitions(grid: &TerrainGrid, level: u8) -> io::Result<PartitionMap> {
    if grid.geo().is_none() {
        return Err(invalid(
            "cube tile partitions require a georeferenced terrain grid",
        ));
    }
    if level > TileKey::MAX_LEVEL {
        return Err(invalid("cube tile diagnostic level is out of range"));
    }
    let side = 1_u64 << level;
    let mut keys = BTreeMap::<TileKey, u32>::new();
    let mut indices = Vec::with_capacity(grid.len());
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let (px, py) = grid.cell_position(x, y);
            let direction = grid
                .direction_at(px, py)
                .ok_or_else(|| invalid("terrain grid lost its geographic frame"))?;
            let (face, u, v) = inverse_cube(direction);
            let tx = (((u + 1.0) * 0.5 * side as f64).floor() as u64).min(side - 1) as u32;
            let ty = (((v + 1.0) * 0.5 * side as f64).floor() as u64).min(side - 1) as u32;
            let key = TileKey::new(face, level, tx, ty)
                .ok_or_else(|| invalid("diagnostic tile key overflow"))?;
            let next = keys.len() as u32;
            let index = *keys.entry(key).or_insert(next);
            indices.push(index);
        }
    }
    let mut names = vec![String::new(); keys.len()];
    for (key, index) in keys {
        names[index as usize] = format!(
            "face{}-l{}-{}:{}",
            key.face() as u8,
            key.level(),
            key.xy().0,
            key.xy().1
        );
    }
    Ok(PartitionMap { indices, names })
}

/// Assigns cells to a regular rectangular diagnostic grid in simulation coordinates. This is useful
/// for small synthetic tests and as a control when interpreting the cube-tile budget.
pub fn regular_partitions(
    grid: &TerrainGrid,
    cells_per_partition: usize,
) -> io::Result<PartitionMap> {
    if cells_per_partition == 0 {
        return Err(invalid(
            "regular diagnostic partitions need a non-zero cell count",
        ));
    }
    let nx = grid.width().div_ceil(cells_per_partition);
    let ny = grid.height().div_ceil(cells_per_partition);
    let mut indices = Vec::with_capacity(grid.len());
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let px = (x / cells_per_partition).min(nx - 1);
            let py = (y / cells_per_partition).min(ny - 1);
            indices.push((py * nx + px) as u32);
        }
    }
    let names = (0..ny)
        .flat_map(|y| (0..nx).map(move |x| format!("grid-{x}:{y}")))
        .collect();
    Ok(PartitionMap { indices, names })
}

/// Inverse of the tangent-warped cube-sphere mapping in `lod::CubeFace::direction`.
pub fn inverse_cube(direction: DVec3) -> (CubeFace, f64, f64) {
    let mut best = (CubeFace::PosX, f64::NEG_INFINITY, DVec3::ZERO, DVec3::ZERO);
    for face in CubeFace::ALL {
        let (_, u_axis, v_axis) = cube_basis(face);
        let normal = cube_basis(face).0;
        let score = direction.dot(normal);
        if score > best.1 {
            best = (face, score, u_axis, v_axis);
        }
    }
    let (face, score, u_axis, v_axis) = best;
    let uw = direction.dot(u_axis) / score;
    let vw = direction.dot(v_axis) / score;
    (
        face,
        uw.atan() / std::f64::consts::FRAC_PI_4,
        vw.atan() / std::f64::consts::FRAC_PI_4,
    )
}

fn cube_basis(face: CubeFace) -> (DVec3, DVec3, DVec3) {
    use DVec3 as V;
    match face {
        CubeFace::PosX => (V::X, V::Y, V::Z),
        CubeFace::NegX => (V::NEG_X, V::Z, V::Y),
        CubeFace::PosY => (V::Y, V::Z, V::X),
        CubeFace::NegY => (V::NEG_Y, V::X, V::Z),
        CubeFace::PosZ => (V::Z, V::X, V::Y),
        CubeFace::NegZ => (V::NEG_Z, V::Y, V::X),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_cube_round_trips() {
        for face in CubeFace::ALL {
            for (u, v) in [(-0.91, -0.22), (0.0, 0.0), (0.33, 0.87)] {
                let direction = face.direction(u, v);
                let (got_face, got_u, got_v) = inverse_cube(direction);
                assert_eq!(face, got_face);
                assert!((got_u - u).abs() < 1e-12);
                assert!((got_v - v).abs() < 1e-12);
            }
        }
    }
}
