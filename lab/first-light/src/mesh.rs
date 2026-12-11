//! A cube-sphere planet mesh, split into chunks with exact origins.
//!
//! Since F2 (decision 0004) every chunk origin is a `precision::GpuPos` aligned to its local
//! unit, and every vertex stores its sea-level position as an i32 offset from it
//! (`GpuPos::local_offset`, one shift for the whole mesh). The GPU adds the offset exactly and
//! converts to render space once, so a shared edge vertex, encoded from the same f64 position by
//! two neighbouring chunks, lands on the same bits in render space from every camera.
//!
//! Before F2, vertices were f32 offsets from an f64 origin, and each chunk added its own f32
//! camera offset, so neighbours rounded shared edges differently and left pixel-sized cracks.
//! That form is kept (`PlanetMesh::legacy_locals`, a separate vertex stream bound only by the
//! comparison pipeline) only so `first-light cracks` can compare the two. Skirts
//! (`Vertex::skirt`) stay on by default: they also hide cracks between different resolutions,
//! which F7 must solve properly.
//!
//! Heights are sampled by direction, so there are no 2D map seams. Vertex positions sit at
//! sea-level radius; the shader adds `dir * height * exaggeration`, so exaggeration can
//! change without rebuilding the mesh.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, IVec3};
use precision::GpuPos;

use crate::heightmap::Heightmap;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct Vertex {
    /// Sea-level position as an exact offset from the chunk origin, in local units of
    /// `precision::local_unit(chunk.shift)`.
    pub local: [i32; 3],
    /// Elevation relative to sea level, metres (negative below sea level).
    pub height: f32,
    /// Unit radial direction (body-fixed).
    pub dir: [f32; 3],
    /// Index of the chunk this vertex belongs to.
    pub chunk: u32,
    /// Tangential gradient of land height (m/m), for normals: n = normalize(dir - grad * exag).
    pub grad: [f32; 3],
    /// Skirt depth in metres: 0 for surface vertices; > 0 for the copies that hang below a chunk
    /// edge.
    pub skirt: f32,
}

/// One chunk's origin on the GPU (storage array, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, PartialEq)]
pub struct Chunk {
    pub origin: GpuPos,
    /// Local unit of this chunk's vertex offsets: `precision::local_unit(shift)` metres.
    pub shift: u32,
    pub _pad: u32,
}

pub struct PlanetMesh {
    pub vertices: Vec<Vertex>,
    /// Surface triangles first (`surface_index_count` indices), then skirts.
    pub indices: Vec<u32>,
    pub surface_index_count: u32,
    /// The pre-F2 form of each vertex's position, parallel to `vertices`: an f32 offset from
    /// the chunk origin. Only the legacy comparison pipeline reads it (its own vertex buffer,
    /// so the exact path's vertices stay 48 bytes).
    pub legacy_locals: Vec<[f32; 3]>,
    /// Chunk origins (body-fixed, sea-level radius), aligned to the local unit.
    pub chunks: Vec<Chunk>,
    pub radius: f64,
}

/// Unit direction of grid point (i, j) on `face`, with `res` cells per face edge (chunks ×
/// quads). Chunk corners are at multiples of the quads per chunk.
pub fn face_dir(face: usize, i: u32, j: u32, res: u32) -> DVec3 {
    let u = -1.0 + 2.0 * i as f64 / res as f64;
    let v = -1.0 + 2.0 * j as f64 / res as f64;
    lod::CubeFace::ALL[face].direction(u, v)
}

/// Builds the mesh: 6 faces × `chunks`² chunks × `quads`² quads.
pub fn build(hm: &Heightmap, radius: f64, chunks: u32, quads: u32) -> PlanetMesh {
    let res = chunks * quads; // grid cells per face edge
    let n = (res + 1) as usize;
    let chunk_count = 6 * chunks * chunks;
    let verts_per_chunk = ((quads + 1) * (quads + 1)) as usize;
    let mut vertices = Vec::with_capacity(chunk_count as usize * verts_per_chunk);
    let mut indices = Vec::with_capacity(chunk_count as usize * (quads * quads * 6) as usize);
    let mut skirt_indices = Vec::new();
    let mut legacy_locals = Vec::with_capacity(vertices.capacity());
    let mut chunk_list = Vec::with_capacity(chunk_count as usize);

    // One shift for every chunk, so all of them round shared points to the same grid. It must
    // cover the farthest vertex from its chunk's centre (a corner), with margin.
    let mut extent: f64 = 0.0;
    for face in 0..6 {
        for cj in 0..chunks {
            for ci in 0..chunks {
                let centre = face_dir(face, ci * quads + quads / 2, cj * quads + quads / 2, res) * radius;
                for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let corner = face_dir(face, (ci + i) * quads, (cj + j) * quads, res) * radius;
                    extent = extent.max((corner - centre).abs().max_element());
                }
            }
        }
    }
    let shift = precision::shift_for_extent(extent * 1.01 + 1.0).expect("chunks too large for i32 offsets");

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
                let chunk_index = chunk_list.len() as u32;
                let centre = face_dir(face, ci * quads + quads / 2, cj * quads + quads / 2, res);
                let origin = GpuPos::from_f64(centre * radius).expect("planet within the precision envelope").align(shift);
                let origin_f64 = origin.to_f64();
                chunk_list.push(Chunk { origin, shift, _pad: 0 });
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
                        let sea = d * radius;
                        let exact = GpuPos::from_f64(sea).expect("planet within the precision envelope");
                        vertices.push(Vertex {
                            local: origin.local_offset(exact, shift).expect("shift covers the chunk").to_array(),
                            height: heights[k] as f32,
                            dir: d.as_vec3().to_array(),
                            chunk: chunk_index,
                            grad: grad.as_vec3().to_array(),
                            skirt: 0.0,
                        });
                        legacy_locals.push((sea - origin_f64).as_vec3().to_array());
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
                        legacy_locals.push(legacy_locals[k as usize]);
                    }
                    for t in 0..quads as usize {
                        let (a, b) = (edge[t], edge[t + 1]);
                        let (a2, b2) = (first_skirt + t as u32, first_skirt + t as u32 + 1);
                        skirt_indices.extend_from_slice(&[a, b, b2, a, b2, a2, a, b2, b, a, a2, b2]);
                    }
                }
            }
        }
    }
    let surface_index_count = indices.len() as u32;
    indices.extend(skirt_indices);
    debug_assert_eq!(legacy_locals.len(), vertices.len());
    PlanetMesh { vertices, indices, surface_index_count, legacy_locals, chunks: chunk_list, radius }
}

impl PlanetMesh {
    /// Exact sea-level position of a vertex (body-fixed), as the GPU reconstructs it.
    pub fn position(&self, v: &Vertex) -> GpuPos {
        let c = self.chunks[v.chunk as usize];
        c.origin.add_local(IVec3::from_array(v.local), c.shift)
    }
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
            let p = |k: u32| mesh.position(&mesh.vertices[k as usize]).to_f64();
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
        assert_eq!(mesh.vertices.len(), mesh.chunks.len() * (per_chunk_surface + per_chunk_skirt));
        let skirts = mesh.vertices.iter().filter(|v| v.skirt > 0.0).count();
        assert_eq!(skirts, mesh.chunks.len() * per_chunk_skirt);
        // Skirt triangles come after every surface triangle, so they can be left out.
        let surface = &mesh.indices[..mesh.surface_index_count as usize];
        assert!(surface.iter().all(|&k| mesh.vertices[k as usize].skirt == 0.0));
    }

    #[test]
    fn shared_vertices_are_bit_identical_across_chunks_and_faces() {
        // Every vertex with the same direction must reconstruct to the same exact position,
        // whichever chunk (or face) stores it. That is what makes the GPU's result identical.
        let hm = Heightmap::synthetic(64);
        let mesh = build(&hm, 6.371e6, 4, 8);
        let mut by_dir: std::collections::HashMap<[u32; 3], GpuPos> = std::collections::HashMap::new();
        let mut shared = 0;
        for v in mesh.vertices.iter().filter(|v| v.skirt == 0.0) {
            let p = mesh.position(v);
            if let Some(q) = by_dir.insert(v.dir.map(f32::to_bits), p) {
                assert_eq!(p, q, "a shared vertex differs between chunks");
                shared += 1;
            }
        }
        assert!(shared > 0);
        // The exact form agrees with the legacy f32 form to within f32 rounding of the offset
        // plus half a local unit.
        assert_eq!(mesh.legacy_locals.len(), mesh.vertices.len());
        for (v, legacy) in mesh.vertices.iter().zip(&mesh.legacy_locals) {
            let c = mesh.chunks[v.chunk as usize];
            let local = DVec3::from_array(legacy.map(|x| x as f64));
            let tol = local.length() * f32::EPSILON as f64 * 2.0 + precision::local_unit(c.shift);
            assert!((mesh.position(v).to_f64() - (c.origin.to_f64() + local)).length() <= tol);
        }
    }

    #[test]
    fn gradient_matches_a_known_slope() {
        // h = 0.1 * x on a locally flat patch: gradient (0.1, 0, 0) in the plane.
        let g = solve_gradient(DVec3::new(2.0, 0.0, 0.0), DVec3::new(0.0, 2.0, 0.0), 0.2, 0.0);
        assert!((g - DVec3::new(0.1, 0.0, 0.0)).length() < 1e-12);
    }
}
