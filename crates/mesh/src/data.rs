//! Triangle meshes on the CPU, and generators for test shapes.

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};

/// One vertex as the GPU reads it (`Vertex` in `mesh.wesl`, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct VertexGpu {
    /// Object-space position, metres.
    pub position: [f32; 3],
    /// Texture coordinate u.
    pub u: f32,
    /// Object-space unit normal.
    pub normal: [f32; 3],
    /// Texture coordinate v.
    pub v: f32,
    /// Object-space unit tangent (along +u) and bitangent sign.
    pub tangent: [f32; 4],
}

/// An indexed triangle mesh: counter-clockwise front faces, metres.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshData {
    /// The vertices.
    pub vertices: Vec<VertexGpu>,
    /// Three indices per triangle.
    pub indices: Vec<u32>,
}

impl MeshData {
    /// Checks the mesh: whole triangles, indices in range, finite unit normals.
    pub fn validate(&self) -> Result<(), String> {
        if !self.indices.len().is_multiple_of(3) {
            return Err(format!("{} indices is not whole triangles", self.indices.len()));
        }
        if let Some(i) = self.indices.iter().find(|&&i| i as usize >= self.vertices.len()) {
            return Err(format!("index {i} past {} vertices", self.vertices.len()));
        }
        for (i, v) in self.vertices.iter().enumerate() {
            let n = Vec3::from(v.normal);
            if !Vec3::from(v.position).is_finite() || !n.is_finite() || (n.length() - 1.0).abs() > 1e-3 {
                return Err(format!("vertex {i}: position or normal not finite, or normal not unit"));
            }
        }
        Ok(())
    }

    /// A sphere around every vertex: the box centre and the farthest vertex from it (object
    /// space, metres). A mesh without vertices gets a point at the origin.
    pub fn bounding_sphere(&self) -> (Vec3, f32) {
        let Some(first) = self.vertices.first() else { return (Vec3::ZERO, 0.0) };
        let p = |v: &VertexGpu| glam::DVec3::from(v.position.map(f64::from));
        let (lo, hi) = self.vertices.iter().fold((p(first), p(first)), |(lo, hi), v| (lo.min(p(v)), hi.max(p(v))));
        // Distances from the centre as stored (f32), rounded outward: the radius must not cut
        // off the farthest vertex.
        let centre = ((lo + hi) * 0.5).as_vec3();
        let r2 = self.vertices.iter().map(|v| p(v).distance_squared(centre.as_dvec3())).fold(0.0, f64::max);
        (centre, r2.sqrt() as f32 * (1.0 + 4.0 * f32::EPSILON) + f32::MIN_POSITIVE)
    }

    /// A UV sphere of `radius` around the origin: `segments` around the equator, half as many
    /// rings. u runs east with longitude, v from the north pole (+z) to the south pole.
    pub fn sphere(radius: f32, segments: u32) -> MeshData {
        let segments = segments.max(3);
        let rings = (segments / 2).max(2);
        let mut m = MeshData::default();
        for r in 0..=rings {
            let theta = r as f32 / rings as f32 * std::f32::consts::PI;
            let (st, ct) = theta.sin_cos();
            for s in 0..=segments {
                let phi = s as f32 / segments as f32 * std::f32::consts::TAU;
                let (sp, cp) = phi.sin_cos();
                let n = Vec3::new(st * cp, st * sp, ct);
                let t = Vec3::new(-sp, cp, 0.0); // east
                m.vertices.push(VertexGpu {
                    position: (n * radius).into(),
                    u: s as f32 / segments as f32,
                    normal: n.into(),
                    v: r as f32 / rings as f32,
                    tangent: t.extend(1.0).into(),
                });
            }
        }
        let row = segments + 1;
        for r in 0..rings {
            for s in 0..segments {
                let (a, b, c, d) = (r * row + s, r * row + s + 1, (r + 1) * row + s, (r + 1) * row + s + 1);
                // Counter-clockwise seen from outside: north-west, south-west, south-east…
                if r != 0 {
                    m.indices.extend([a, c, b]);
                }
                if r != rings - 1 {
                    m.indices.extend([b, c, d]);
                }
            }
        }
        m
    }

    /// A square of side `size` in the xy plane, centred, facing +z, `cells`² quads (more cells
    /// give the shadow and lighting tests per-vertex detail). u along +x, v along −y.
    pub fn plane(size: f32, cells: u32) -> MeshData {
        let cells = cells.max(1);
        let mut m = MeshData::default();
        for j in 0..=cells {
            for i in 0..=cells {
                let uv = Vec2::new(i as f32, j as f32) / cells as f32;
                let p = Vec3::new((uv.x - 0.5) * size, (0.5 - uv.y) * size, 0.0);
                m.vertices.push(VertexGpu { position: p.into(), u: uv.x, normal: Vec3::Z.into(), v: uv.y, tangent: Vec4::new(1.0, 0.0, 0.0, 1.0).into() });
            }
        }
        let row = cells + 1;
        for j in 0..cells {
            for i in 0..cells {
                let (a, b, c, d) = (j * row + i, j * row + i + 1, (j + 1) * row + i, (j + 1) * row + i + 1);
                m.indices.extend([a, c, b, b, c, d]);
            }
        }
        m
    }

    /// An axis-aligned box with half-extents `half`, flat-shaded faces.
    pub fn cuboid(half: Vec3) -> MeshData {
        let mut m = MeshData::default();
        for (n, t) in [(Vec3::X, Vec3::Y), (-Vec3::X, -Vec3::Y), (Vec3::Y, -Vec3::X), (-Vec3::Y, Vec3::X), (Vec3::Z, Vec3::X), (-Vec3::Z, -Vec3::X)] {
            let b = n.cross(t);
            let base = m.vertices.len() as u32;
            for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let p = (n + t * su + b * sv) * half;
                m.vertices.push(VertexGpu { position: p.into(), u: (su + 1.0) * 0.5, normal: n.into(), v: (1.0 - sv) * 0.5, tangent: t.extend(1.0).into() });
            }
            m.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every triangle's winding agrees with its vertices' normals (counter-clockwise front).
    fn check_winding(m: &MeshData) {
        m.validate().unwrap();
        for t in m.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(m.vertices[i as usize].position));
            let face = (b - a).cross(c - a);
            let n = Vec3::from(m.vertices[t[0] as usize].normal) + Vec3::from(m.vertices[t[1] as usize].normal) + Vec3::from(m.vertices[t[2] as usize].normal);
            assert!(face.dot(n) > 0.0, "triangle {t:?} winds against its normals");
        }
    }

    #[test]
    fn generated_shapes_are_valid_and_face_outward() {
        check_winding(&MeshData::sphere(2.0, 24));
        check_winding(&MeshData::plane(10.0, 4));
        check_winding(&MeshData::cuboid(Vec3::new(1.0, 2.0, 3.0)));
        assert_eq!(MeshData::plane(1.0, 2).indices.len(), 24);
    }
}
