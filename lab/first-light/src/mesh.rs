//! A cube-sphere planet mesh, split into chunks with f64 origins.
//!
//! Every vertex is stored relative to its chunk's origin (small f32 values). Each frame the
//! renderer computes `chunk origin - camera` in f64 and uploads it as f32, so the GPU never
//! sees absolute planet coordinates. This is the lab version of the split-position rule in
//! docs/design/core-model.md §2.
//!
//! Shared edge vertices are bit-identical in f64, but each chunk adds its own f32 camera offset,
//! so neighbours can round them differently and leave pixel-sized cracks at close range.
//! Lab answer: skirts (see `Vertex::skirt`). The real crack policy is a foundation decision
//! (F2 precision, F7 LOD), which must also handle neighbours at different resolutions.
//!
//! Heights are sampled by direction, so there are no 2D map seams. Vertex positions sit at
//! sea-level radius; the shader adds `dir * height * exaggeration`, so exaggeration can
//! change without rebuilding the mesh.

use bytemuck::{Pod, Zeroable};
use glam::DVec3;

use crate::heightmap::Heightmap;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct Vertex {
    /// Sea-level position relative to the chunk origin, metres.
    pub local: [f32; 3],
    /// Elevation relative to sea level, metres (negative below sea level).
    pub height: f32,
    /// Unit radial direction (body-fixed).
    pub dir: [f32; 3],
    /// Index of the chunk this vertex belongs to.
    pub chunk: u32,
    /// Tangential gradient of land height (m/m), for normals: n = normalize(dir - grad * exag).
    pub grad: [f32; 3],
    /// Skirt depth in metres: 0 for surface vertices; > 0 for the copies that hang below a chunk
    /// edge to cover the sub-metre gaps left where neighbouring chunks round a shared edge
    /// vertex differently (each adds its own f32 offset).
    pub skirt: f32,
}

pub struct PlanetMesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Chunk origins in body-fixed f64 metres (sea-level radius).
    pub chunk_origins: Vec<DVec3>,
    pub radius: f64,
}

/// Cube faces as (normal, u axis, v axis), with u × v = normal so triangles wind
/// counter-clockwise seen from outside.
const FACES: [([f64; 3], [f64; 3], [f64; 3]); 6] = [
    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
];

/// Tangent warp so cells are closer to equal size. Endpoints are exact, so the shared edges
/// of neighbouring faces produce bit-identical directions.
fn warp(t: f64) -> f64 {
    if t <= -1.0 {
        -1.0
    } else if t >= 1.0 {
        1.0
    } else {
        (t * std::f64::consts::FRAC_PI_4).tan()
    }
}

fn face_dir(face: usize, i: u32, j: u32, res: u32) -> DVec3 {
    let (n, a, b) = FACES[face];
    let u = warp(-1.0 + 2.0 * i as f64 / res as f64);
    let v = warp(-1.0 + 2.0 * j as f64 / res as f64);
    (DVec3::from(n) + DVec3::from(a) * u + DVec3::from(b) * v).normalize()
}

/// Builds the mesh: 6 faces × `chunks`² chunks × `quads`² quads.
pub fn build(hm: &Heightmap, radius: f64, chunks: u32, quads: u32) -> PlanetMesh {
    let res = chunks * quads; // grid cells per face edge
    let n = (res + 1) as usize;
    let chunk_count = 6 * chunks * chunks;
    let verts_per_chunk = ((quads + 1) * (quads + 1)) as usize;
    let mut vertices = Vec::with_capacity(chunk_count as usize * verts_per_chunk);
    let mut indices = Vec::with_capacity(chunk_count as usize * (quads * quads * 6) as usize);
    let mut chunk_origins = Vec::with_capacity(chunk_count as usize);

    for face in 0..6 {
        // Directions and heights for the whole face grid, so gradients can look across chunk edges.
        let mut dirs = Vec::with_capacity(n * n);
        let mut heights = Vec::with_capacity(n * n);
        for j in 0..=res {
            for i in 0..=res {
                let d = face_dir(face, i, j, res);
                heights.push(hm.sample(d));
                dirs.push(d);
            }
        }
        let at = |i: u32, j: u32| (j as usize) * n + i as usize;
        let land = |k: usize| heights[k].max(0.0);

        for cj in 0..chunks {
            for ci in 0..chunks {
                let chunk_index = chunk_origins.len() as u32;
                let centre = face_dir(face, ci * quads + quads / 2, cj * quads + quads / 2, res);
                let origin = centre * radius;
                chunk_origins.push(origin);
                let base = vertices.len() as u32;

                for vj in 0..=quads {
                    for vi in 0..=quads {
                        let (i, j) = (ci * quads + vi, cj * quads + vj);
                        let k = at(i, j);
                        let d = dirs[k];
                        // Central differences (one-sided at face edges) in the tangent plane.
                        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(res));
                        let (j0, j1) = (j.saturating_sub(1), (j + 1).min(res));
                        let e1 = (dirs[at(i1, j)] - dirs[at(i0, j)]) * radius;
                        let e2 = (dirs[at(i, j1)] - dirs[at(i, j0)]) * radius;
                        let dh1 = land(at(i1, j)) - land(at(i0, j));
                        let dh2 = land(at(i, j1)) - land(at(i, j0));
                        let grad = solve_gradient(e1 - d * e1.dot(d), e2 - d * e2.dot(d), dh1, dh2);
                        let local = d * radius - origin;
                        vertices.push(Vertex {
                            local: local.as_vec3().to_array(),
                            height: heights[k] as f32,
                            dir: d.as_vec3().to_array(),
                            chunk: chunk_index,
                            grad: grad.as_vec3().to_array(),
                            skirt: 0.0,
                        });
                    }
                }
                let row = quads + 1;
                for qj in 0..quads {
                    for qi in 0..quads {
                        let p00 = base + qj * row + qi;
                        let p10 = p00 + 1;
                        let p01 = p00 + row;
                        let p11 = p01 + 1;
                        indices.extend_from_slice(&[p00, p10, p11, p00, p11, p01]);
                    }
                }
                // Skirts: copy each edge's vertices, drop them by `skirt_depth`, and join them
                // with double-sided quads (both windings, so culling never removes them).
                let chunk_edge_m = (face_dir(face, ci * quads, cj * quads, res)
                    - face_dir(face, (ci + 1) * quads, cj * quads, res))
                    .length()
                    * radius;
                let skirt_depth = (chunk_edge_m * 0.002) as f32;
                let edges: [Vec<u32>; 4] = [
                    (0..=quads).map(|t| base + t).collect(),
                    (0..=quads).map(|t| base + quads * row + t).collect(),
                    (0..=quads).map(|t| base + t * row).collect(),
                    (0..=quads).map(|t| base + t * row + quads).collect(),
                ];
                for edge in edges {
                    let first_skirt = vertices.len() as u32;
                    for &k in &edge {
                        let mut v = vertices[k as usize];
                        v.skirt = skirt_depth;
                        vertices.push(v);
                    }
                    for t in 0..quads as usize {
                        let (a, b) = (edge[t], edge[t + 1]);
                        let (a2, b2) = (first_skirt + t as u32, first_skirt + t as u32 + 1);
                        indices.extend_from_slice(&[a, b, b2, a, b2, a2, a, b2, b, a, a2, b2]);
                    }
                }
            }
        }
    }
    PlanetMesh { vertices, indices, chunk_origins, radius }
}

/// Finds g in span(e1, e2) with g·e1 = dh1 and g·e2 = dh2.
fn solve_gradient(e1: DVec3, e2: DVec3, dh1: f64, dh2: f64) -> DVec3 {
    let (a, b, c) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
    let det = a * c - b * b;
    if det.abs() < 1e-12 {
        return DVec3::ZERO;
    }
    let alpha = (dh1 * c - dh2 * b) / det;
    let beta = (dh2 * a - dh1 * b) / det;
    e1 * alpha + e2 * beta
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbouring_faces_share_edge_directions_exactly() {
        // Every direction on a face edge must appear bit-identically on the neighbouring face.
        let res = 8;
        let mut edge_dirs = std::collections::HashMap::new();
        for face in 0..6 {
            for t in 0..=res {
                for (i, j) in [(0, t), (res, t), (t, 0), (t, res)] {
                    let d = face_dir(face, i, j, res);
                    *edge_dirs.entry([d.x.to_bits(), d.y.to_bits(), d.z.to_bits()]).or_insert(0u32) += 1;
                }
            }
        }
        // Non-corner edge points are shared by exactly two faces (counted once per face edge).
        let unmatched = edge_dirs.values().filter(|&&c| c < 2).count();
        assert_eq!(unmatched, 0, "{unmatched} edge directions are not shared bit-identically");
    }

    #[test]
    fn triangles_face_outward() {
        let hm = Heightmap::synthetic(64);
        let mesh = build(&hm, 1000.0, 2, 4);
        for tri in mesh.indices.chunks(3) {
            if tri.iter().any(|&k| mesh.vertices[k as usize].skirt > 0.0) {
                continue; // skirts are vertical and double-sided
            }
            let p = |k: u32| {
                let v = mesh.vertices[k as usize];
                mesh.chunk_origins[v.chunk as usize] + DVec3::from(v.local.map(|x| x as f64))
            };
            let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
            let normal = (b - a).cross(c - a);
            assert!(normal.dot(a + b + c) > 0.0, "a triangle winds inward");
        }
    }

    #[test]
    fn every_chunk_edge_has_a_skirt() {
        let hm = Heightmap::synthetic(64);
        let (chunks, quads) = (2, 4);
        let mesh = build(&hm, 1000.0, chunks, quads);
        let per_chunk_surface = ((quads + 1) * (quads + 1)) as usize;
        let per_chunk_skirt = 4 * (quads + 1) as usize;
        assert_eq!(mesh.vertices.len(), mesh.chunk_origins.len() * (per_chunk_surface + per_chunk_skirt));
        let skirts = mesh.vertices.iter().filter(|v| v.skirt > 0.0).count();
        assert_eq!(skirts, mesh.chunk_origins.len() * per_chunk_skirt);
    }

    #[test]
    fn gradient_matches_a_known_slope() {
        // h = 0.1 * x on a locally flat patch: gradient (0.1, 0, 0) in the plane.
        let g = solve_gradient(DVec3::new(2.0, 0.0, 0.0), DVec3::new(0.0, 2.0, 0.0), 0.2, 0.0);
        assert!((g - DVec3::new(0.1, 0.0, 0.0)).length() < 1e-12);
    }
}
