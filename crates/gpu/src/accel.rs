//! Hardware ray query: bottom- and top-level acceleration structures, built on the GPU.
//!
//! Needs `Features::RAY_QUERY` (`Caps::features`); every creation call fails with
//! `Error::Invalid` without it. Shaders trace with `enable wgpu_ray_query;` and an
//! `acceleration_structure` binding (`BindingKind::AccelerationStructure`).

use crate::device::{Device, Features};
use crate::encoder::Encoder;
use crate::error::{Error, Result};
use crate::resource::Buffer;
use crate::resource::BufferUsage;

/// Largest custom index an instance may carry (24 bits).
pub const MAX_INSTANCE_CUSTOM_INDEX: u32 = (1 << 24) - 1;

/// One triangle geometry of a bottom-level structure: positions as `f32x3` and `u32` indices.
///
/// The same description goes to `Device::create_blas` (which uses the counts and `opaque`) and
/// to `Encoder::build_blas` (which also uses the buffers and offsets); the counts and the flag
/// must be the same in both. Both buffers need `BufferUsage::BLAS_INPUT`.
#[derive(Clone, Debug)]
pub struct TriangleGeometry<'a> {
    /// Vertex positions, three `f32` at the start of each vertex.
    pub vertices: &'a Buffer,
    /// Index of the first vertex used (counted in strides from the start of `vertices`).
    pub first_vertex: u32,
    /// Bytes between vertices: at least 12 and a multiple of 4.
    pub vertex_stride: u64,
    /// Number of vertices, from `first_vertex`.
    pub vertex_count: u32,
    /// Triangle list indices.
    pub indices: &'a Buffer,
    /// Index of the first index used (counted in `u32`s from the start of `indices`).
    pub first_index: u32,
    /// Number of indices, a multiple of 3.
    pub index_count: u32,
    /// An opaque geometry never runs the shader's candidate-intersection path: every hit is
    /// committed. Faster; use unless the shader needs to reject hits (alpha tests).
    pub opaque: bool,
}

/// Describes a bottom-level structure for `Device::create_blas`.
#[derive(Clone, Debug)]
pub struct BlasDesc<'a> {
    /// Debug label; also names it in error messages.
    pub label: &'a str,
    /// One or more geometries. Their counts and flags are fixed at creation.
    pub geometries: &'a [TriangleGeometry<'a>],
    /// `true` builds for trace speed (static geometry); `false` for build speed.
    pub prefer_fast_trace: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GeometryShape {
    vertex_count: u32,
    index_count: u32,
    opaque: bool,
}

/// A bottom-level acceleration structure: the triangles of one object, in its own space.
/// Created empty; `Encoder::build_blas` fills it, and a TLAS instance refers to it.
pub struct Blas {
    raw: wgpu::Blas,
    sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor>,
    shapes: Vec<GeometryShape>,
    label: String,
}

impl std::fmt::Debug for Blas {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blas").field("label", &self.label).field("geometries", &self.shapes.len()).finish_non_exhaustive()
    }
}

impl Blas {
    /// The label it was created with.
    pub fn label(&self) -> &str {
        &self.label
    }
    /// Number of geometries.
    pub fn geometry_count(&self) -> usize {
        self.shapes.len()
    }
}

/// Describes a top-level structure for `Device::create_tlas`.
#[derive(Clone, Debug)]
pub struct TlasDesc<'a> {
    /// Debug label; also names it in error messages.
    pub label: &'a str,
    /// Most instances it will ever hold. Fixed at creation.
    pub max_instances: u32,
    /// `true` builds for build speed (instances change every frame); `false` for trace speed.
    pub prefer_fast_build: bool,
}

/// One placement of a [`Blas`] in a [`Tlas`].
#[derive(Clone, Copy, Debug)]
pub struct Instance<'a> {
    /// The object placed. It must be built before the TLAS is submitted, and not dropped
    /// while the TLAS is in use.
    pub blas: &'a Blas,
    /// Object to world, 3 rows by 4 columns, row-major (`[r0c0, r0c1, r0c2, r0c3, r1c0, ...]`;
    /// the last column is the translation). The identity is
    /// `[1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0]`.
    pub transform: [f32; 12],
    /// A number the shader reads back from a hit (`RayIntersection.instance_custom_data`).
    /// At most [`MAX_INSTANCE_CUSTOM_INDEX`].
    pub custom_index: u32,
    /// A ray hits the instance only if `(ray cull_mask & mask) != 0`. `0xFF` for always.
    pub mask: u8,
}

/// A top-level acceleration structure: instances of bottom-level structures. This is what a
/// shader's `acceleration_structure` binding refers to. Refill it with `set_instances` and
/// rebuild it with `Encoder::build_tlas`; bindings that reference it stay valid.
pub struct Tlas {
    pub(crate) raw: wgpu::Tlas,
    capacity: u32,
    count: u32,
    label: String,
}

impl std::fmt::Debug for Tlas {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tlas").field("label", &self.label).field("capacity", &self.capacity).field("instances", &self.count).finish_non_exhaustive()
    }
}

impl Tlas {
    /// The label it was created with.
    pub fn label(&self) -> &str {
        &self.label
    }
    /// Most instances it can hold.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    /// Instances set by the last `set_instances`.
    pub fn instance_count(&self) -> u32 {
        self.count
    }

    /// Replaces the instances: slots `0..instances.len()` are set and every slot after is
    /// emptied. Takes effect at the next `Encoder::build_tlas`. Fails with `Error::Invalid` if
    /// there are more than `capacity()` or a custom index is over [`MAX_INSTANCE_CUSTOM_INDEX`];
    /// the TLAS is unchanged in that case.
    pub fn set_instances(&mut self, instances: &[Instance]) -> Result<()> {
        if instances.len() as u64 > self.capacity as u64 {
            return Err(Error::Invalid(format!("tlas '{}': {} instances, capacity {}", self.label, instances.len(), self.capacity)));
        }
        if let Some(bad) = instances.iter().position(|i| i.custom_index > MAX_INSTANCE_CUSTOM_INDEX) {
            return Err(Error::Invalid(format!("tlas '{}': instance {bad} has custom index {} over 24 bits", self.label, instances[bad].custom_index)));
        }
        for (slot, i) in instances.iter().enumerate() {
            self.raw[slot] =
                Some(wgpu::TlasInstance::new(&i.blas.raw, i.transform, i.custom_index, i.mask, 0, wgpu::AccelerationStructureInstanceFlags::empty()));
        }
        for slot in instances.len()..self.count as usize {
            self.raw[slot] = None;
        }
        self.count = instances.len() as u32;
        Ok(())
    }
}

impl Device {
    fn require_ray_query(&self, what: &str, label: &str) -> Result<()> {
        if self.shared.caps.features.contains(Features::RAY_QUERY) {
            Ok(())
        } else {
            Err(Error::Invalid(format!("{what} '{label}': this device has no Features::RAY_QUERY")))
        }
    }

    /// Creates a bottom-level structure with room for `desc.geometries`; it is empty until
    /// `Encoder::build_blas` runs. Fails with `Error::Invalid` (no ray query on this device, no
    /// geometry, a count of zero, indices not a multiple of 3, a stride under 12 or not a multiple
    /// of 4, buffers without `BLAS_INPUT`, or a range outside a buffer), `Error::Creation`
    /// (wgpu rejected it, e.g. over the device's primitive limit) or `Error::DeviceLost`.
    /// Its memory is not counted in the `MemoryPool` report.
    pub fn create_blas(&self, desc: &BlasDesc) -> Result<Blas> {
        self.require_ray_query("blas", desc.label)?;
        if desc.geometries.is_empty() {
            return Err(Error::Invalid(format!("blas '{}': no geometries", desc.label)));
        }
        for (n, g) in desc.geometries.iter().enumerate() {
            check_geometry(desc.label, n, g)?;
        }
        let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = desc.geometries.iter().map(size_descriptor).collect();
        let shapes = desc.geometries.iter().map(shape).collect();
        let raw = self.scoped("blas", desc.label, || {
            self.raw().create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some(desc.label),
                    flags: if desc.prefer_fast_trace {
                        wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                    } else {
                        wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
                    },
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
            )
        })?;
        Ok(Blas { raw, sizes, shapes, label: desc.label.to_string() })
    }

    /// Creates an empty top-level structure. Fails with `Error::Invalid` (no ray query on this
    /// device, or `max_instances` is 0), `Error::Creation` (e.g. over the device's instance
    /// limit) or `Error::DeviceLost`. Its memory is not counted in the `MemoryPool` report.
    pub fn create_tlas(&self, desc: &TlasDesc) -> Result<Tlas> {
        self.require_ray_query("tlas", desc.label)?;
        if desc.max_instances == 0 {
            return Err(Error::Invalid(format!("tlas '{}': max_instances is 0", desc.label)));
        }
        let raw = self.scoped("tlas", desc.label, || {
            self.raw().create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some(desc.label),
                max_instances: desc.max_instances,
                flags: if desc.prefer_fast_build {
                    wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
                } else {
                    wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                },
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            })
        })?;
        Ok(Tlas { raw, capacity: desc.max_instances, count: 0, label: desc.label.to_string() })
    }
}

fn shape(g: &TriangleGeometry) -> GeometryShape {
    GeometryShape { vertex_count: g.vertex_count, index_count: g.index_count, opaque: g.opaque }
}

fn size_descriptor(g: &TriangleGeometry) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: g.vertex_count,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(g.index_count),
        flags: if g.opaque { wgpu::AccelerationStructureGeometryFlags::OPAQUE } else { wgpu::AccelerationStructureGeometryFlags::empty() },
    }
}

fn check_geometry(label: &str, n: usize, g: &TriangleGeometry) -> Result<()> {
    let bad = |why: String| Err(Error::Invalid(format!("blas '{label}' geometry {n}: {why}")));
    if g.vertex_count == 0 || g.index_count == 0 {
        return bad("zero vertices or indices".into());
    }
    if !g.index_count.is_multiple_of(3) {
        return bad(format!("{} indices is not a multiple of 3", g.index_count));
    }
    if g.vertex_stride < 12 || !g.vertex_stride.is_multiple_of(4) {
        return bad(format!("vertex stride {} must be at least 12 and a multiple of 4", g.vertex_stride));
    }
    for (what, b) in [("vertices", g.vertices), ("indices", g.indices)] {
        if !b.usage().contains(BufferUsage::BLAS_INPUT) {
            return bad(format!("the {what} buffer lacks BufferUsage::BLAS_INPUT"));
        }
    }
    let vertex_end = (g.first_vertex as u64 + g.vertex_count as u64 - 1) * g.vertex_stride + 12;
    if vertex_end > g.vertices.size() {
        return bad(format!("vertices reach byte {vertex_end}, the buffer has {}", g.vertices.size()));
    }
    let index_end = (g.first_index as u64 + g.index_count as u64) * 4;
    if index_end > g.indices.size() {
        return bad(format!("indices reach byte {index_end}, the buffer has {}", g.indices.size()));
    }
    Ok(())
}

impl Encoder {
    /// Records a build of `blas` from `geometries`, which must match what it was created with
    /// (same count, vertex and index counts and opaque flags; buffers and offsets may differ).
    /// Building again replaces the contents. Fails with `Error::Invalid` on a mismatch or an
    /// input `create_blas` would refuse; wgpu validation errors surface at submit
    /// (`Device::take_errors`). The inputs must hold their final data by the time this
    /// encoder's commands run. Complete this submission before building a dependent TLAS.
    pub fn build_blas(&mut self, blas: &Blas, geometries: &[TriangleGeometry]) -> Result<()> {
        if geometries.len() != blas.shapes.len() {
            return Err(Error::Invalid(format!("blas '{}': {} geometries given, created with {}", blas.label, geometries.len(), blas.shapes.len())));
        }
        for (n, g) in geometries.iter().enumerate() {
            check_geometry(&blas.label, n, g)?;
            if shape(g) != blas.shapes[n] {
                return Err(Error::Invalid(format!("blas '{}' geometry {n}: counts or opaque flag differ from creation ({:?} now, {:?} then)", blas.label, shape(g), blas.shapes[n])));
            }
        }
        let triangle_geometries = geometries
            .iter()
            .zip(&blas.sizes)
            .map(|(g, size)| wgpu::BlasTriangleGeometry {
                size,
                vertex_buffer: g.vertices.raw(),
                first_vertex: g.first_vertex,
                vertex_stride: g.vertex_stride,
                index_buffer: Some(g.indices.raw()),
                first_index: Some(g.first_index),
                transform_buffer: None,
                transform_buffer_offset: None,
            })
            .collect();
        let entry = wgpu::BlasBuildEntry { blas: &blas.raw, geometry: wgpu::BlasGeometries::TriangleGeometries(triangle_geometries) };
        self.raw.build_acceleration_structures(std::iter::once(&entry), std::iter::empty::<&wgpu::Tlas>());
        self.recorded_blas = true;
        Ok(())
    }

    /// Records a build of `tlas` from its current instances. Every BLAS it refers to must have
    /// completed building in a prior submission. Always a full rebuild. The encoder does not
    /// track the indirect dependencies, so keep TLAS builds separate from BLAS builds.
    pub fn build_tlas(&mut self, tlas: &Tlas) -> Result<()> {
        if self.recorded_blas {
            return Err(Error::Invalid("finish the BLAS submission before building a TLAS; same-encoder builds can silently miss on Metal".into()));
        }
        self.raw.build_acceleration_structures(std::iter::empty::<&wgpu::BlasBuildEntry>(), std::iter::once(&tlas.raw));
        Ok(())
    }
}
