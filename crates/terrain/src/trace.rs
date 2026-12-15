//! Export of terrain patches as triangles for the hardware path tracer.
//!
//! One compute pass decodes every vertex with the same WESL function the raster vertex stage
//! uses (`terrain_vertex`) and rebases the raster's own index patterns (stitching included)
//! into one flat triangle list. Match mode exports the draw set. World mode exports that set
//! plus the skirt and far tiles chosen in `trace_world`, still without drawing them.

use bytemuck::{Pod, Zeroable, bytes_of};
use render_core::FeatureError;
use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, Buffer, BufferDesc, BufferUsage, ComputePipeline,
    ComputePipelineDesc, Device, Features, MemoryPool,
};
use render_core::graph::{
    BufferAccess, BufferRes, FrameGraph, Import, PassBinding, PassContext,
};
use render_core::precision::{FrameView, GpuPos};
use render_core::shaders::compose::Link;
use render_core::{BuildContext, ShaderLibrary};

/// Bytes between exported positions: three tightly packed `f32`, the BLAS vertex format.
pub const TRACE_POSITION_STRIDE: u64 = 12;
/// Bytes per exported attribute record (`TraceVertex` in `trace_export.wesl`).
pub const TRACE_ATTRIBUTE_STRIDE: u64 = 64;

/// Rows of one export dispatch. The same value is linked into `trace_export.wesl` as `PATCH_ROWS`.
const PATCH_ROWS: u32 = 4096;

/// One patch in the export table: where its mesh lives, and which raster index pattern it uses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExportPatch {
    /// First vertex of this patch in the resident page buffer.
    pub base_vertex: u32,
    /// First index of this patch's pattern in the raster index buffer.
    pub first_index: u32,
    /// Indices in the pattern, a multiple of 3.
    pub index_count: u32,
}

/// What one export pass writes, and how the path tracer should instance it.
pub(crate) struct ExportJob<'a> {
    pub patches: &'a [ExportPatch],
    /// Index buffer stores patch-local vertices. World mode, one BLAS per patch.
    pub local_indices: bool,
    pub anchor: trace::TraceAnchor,
    pub mode: trace::TraceMode,
    pub absent_skirt: u32,
    pub absent_far: u32,
}

/// Constants a hit shader needs to call `evaluate_terrain` the way the fragment shader does,
/// for the view at export time. 64 bytes: `axes` are three `vec4` (`draw.frame.axis_x/y/z`,
/// body axes in render axes, w unused), then `vec3` anchor and `f32` radius.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TraceShading {
    /// `mat3x3f(axis_x.xyz, axis_y.xyz, axis_z.xyz)` of the fragment shader.
    pub axes: [[f32; 4]; 3],
    /// The alpine region origin relative to the body centre, in body-fixed metres. Zero
    /// when no region is set.
    pub anchor: [f32; 3],
    /// The alpine region radius in metres. Zero selects the plain (non-regional) material.
    pub radius_m: f32,
}

/// What `trace_hit.wesl` reads from the geometry's constants buffer: the shading constants,
/// whether vertices carry authored snow state, the 48-byte `SnowFormGpu` (word 20) and the
/// `RockDescriptorGpu` (word 32), last so that its size alone sets the buffer's.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HitConstants {
    shading: TraceShading,
    authored: u32,
    no_snow: u32,
    pad: [u32; 2],
    snow_form: material::snow::SnowFormGpu,
    rock: material::rock_model::RockDescriptorGpu,
}

const _: () = assert!(
    size_of::<HitConstants>() == 128 + size_of::<material::rock_model::RockDescriptorGpu>()
);

// Same fields and order as `ExportParams` in trace_export.wesl, padded to 128 bytes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ExportParams {
    frame: FrameView,
    origin: GpuPos,
    radius_m: f32,
    pocket_depth_m: f32,
    patch_count: u32,
    /// Nonzero: indices are local to the patch. Zero: indices already include the patch vertex base.
    local_indices: u32,
    pad: [u32; 2],
}

const _: () = assert!(size_of::<ExportParams>() == 128);

struct Pipelines {
    vertices: ComputePipeline,
    indices: ComputePipeline,
    outputs: BindingLayout,
    none: BindingLayout,
    pages: BindingLayout,
}

struct Buffers {
    patches: Buffer,
    constants: Buffer,
    positions: Buffer,
    attributes: Buffer,
    indices: Buffer,
}

/// Handles of the export pass of this frame, for `execute`.
#[derive(Clone, Copy)]
struct Handles {
    pages: BufferRes,
    boundary: BufferRes,
    raster_indices: BufferRes,
    patches: BufferRes,
    positions: BufferRes,
    attributes: BufferRes,
    indices: BufferRes,
}

/// Facts about the latest export that do not depend on this frame's graph.
struct Exported {
    params: ExportParams,
    vertex_count: u32,
    triangle_count: u32,
    view: u32,
    frame: u64,
    ranges: Vec<trace::TraceRange>,
    anchor: trace::TraceAnchor,
    mode: trace::TraceMode,
    absent_skirt: u32,
    absent_far: u32,
}

pub(crate) const PASS_UPLOAD: u32 = 0;
pub(crate) const PASS_EXPORT: u32 = 1;

/// Request, buffers and pipelines of the export.
pub(crate) struct TraceExport {
    requested: Option<u32>,
    /// Set by `begin_world` until `arm_world` turns it into `requested`.
    pending_world: Option<u32>,
    mode: trace::TraceMode,
    pipelines: Option<Pipelines>,
    buffers: Option<Buffers>,
    exported: Option<Exported>,
    /// An export is recorded this frame.
    running: bool,
    table: Vec<[u32; 4]>,
    handles: Option<Handles>,
    quads: u32,
    has_snow_state: bool,
    ray_query: bool,
}

const GROUP: u64 = 64;

impl TraceExport {
    pub(crate) fn new() -> Self {
        Self {
            requested: None,
            pending_world: None,
            mode: trace::TraceMode::Match,
            pipelines: None,
            buffers: None,
            exported: None,
            running: false,
            table: Vec::new(),
            handles: None,
            quads: 0,
            has_snow_state: false,
            ray_query: false,
        }
    }

    pub(crate) fn request(&mut self, view: u32, mode: trace::TraceMode) {
        self.requested = Some(view);
        self.mode = mode;
    }

    /// World export stays pending until [`Self::arm_world`]. The feature uses the wait to
    /// stream skirt and far pages into mesh slots. Arming consumes the pending view into
    /// the one-shot export.
    pub(crate) fn begin_world(&mut self, view: u32) {
        self.pending_world = Some(view);
        self.mode = trace::TraceMode::World;
    }

    pub(crate) fn world_pending(&self) -> bool {
        self.pending_world.is_some()
    }

    pub(crate) fn arm_world(&mut self) {
        if let Some(view) = self.pending_world.take() {
            self.requested = Some(view);
            self.mode = trace::TraceMode::World;
        }
    }

    pub(crate) fn requested_view(&self) -> Option<u32> {
        self.requested
    }

    pub(crate) fn mode(&self) -> trace::TraceMode {
        self.mode
    }

    /// Compiles the export pipelines for `device` and drops the buffers of an earlier one.
    pub(crate) fn register(
        &mut self,
        device: &Device,
        shaders: &mut ShaderLibrary,
        quads: u32,
        words: crate::placement::PlacementWords,
        has_snow_state: bool,
        wide_indices: bool,
    ) -> Result<(), FeatureError> {
        shaders.add("terrain::trace_export", include_str!("trace_export.wesl"));
        // Linked by the path tracer, which adds `trace::geometry` itself.
        shaders.add("trace::hit", include_str!("trace_hit.wesl"));
        let shader = shaders.shader(
            device,
            "planet terrain trace export",
            // The constants of the raster link, which `terrain_vertex` is compiled with.
            &crate::placement::with_words(
                Link::new("terrain::trace_export")
                    .constant("GRID_QUADS", format!("{quads}u"))
                    .constant("HAS_STATE", has_snow_state)
                    .constant("WIDE_INDICES", wide_indices)
                    .constant("PATCH_ROWS", format!("{PATCH_ROWS}u")),
                words,
            ),
        )?;
        let storage = |read_only| BindingKind::Storage { read_only };
        let outputs = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain trace export",
            entries: &[
                storage(true),
                storage(true),
                storage(false),
                storage(false),
                storage(false),
            ],
        })?;
        // Group 2 belongs to lighting in the raster shader and is unused here.
        let none = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain trace export unused",
            entries: &[],
        })?;
        let pages = device.create_binding_layout(&BindingLayoutDesc {
            label: "terrain trace export pages",
            entries: &[storage(true), storage(true)],
        })?;
        let make = |label, entry| {
            device.create_compute_pipeline(&ComputePipelineDesc {
                label,
                shader: &shader,
                entry,
                sets: &[&outputs, &none, &pages],
                immediate_size: size_of::<ExportParams>() as u32,
            })
        };
        self.pipelines = Some(Pipelines {
            vertices: make("planet terrain trace vertices", "export_vertices")?,
            indices: make("planet terrain trace indices", "export_indices")?,
            outputs,
            none,
            pages,
        });
        self.buffers = None;
        self.exported = None;
        self.quads = quads;
        self.has_snow_state = has_snow_state;
        self.ray_query = device.caps().features.contains(Features::RAY_QUERY);
        Ok(())
    }

    /// Takes a pending request: tabulates `job.patches` and sizes the buffers. Call after the
    /// cut is final for the frame. Match jobs are the draw set. World jobs add skirt and far
    /// tiles. Patches are never dropped to stay under a dispatch limit.
    pub(crate) fn prepare(
        &mut self,
        device: &Device,
        frame: u64,
        view_frames: &[Option<FrameView>],
        alpine: (GpuPos, f32, f32),
        no_snow: bool,
        rock: material::rock_model::RockDescriptorGpu,
        snow_form: material::snow::SnowFormGpu,
        job: ExportJob<'_>,
    ) -> Result<(), FeatureError> {
        self.running = false;
        let Some(view) = self.requested.take() else {
            return Ok(());
        };
        let frame_view = view_frames
            .get(view as usize)
            .copied()
            .flatten()
            .ok_or("terrain trace export: the view does not see the terrain")?;
        if job.patches.is_empty() {
            return Err("terrain trace export: no patches are selected yet".into());
        }
        let points = u64::from(self.quads + 1).pow(2);
        let points_u32 = u32::try_from(points).map_err(|_| "terrain trace export: patch is larger than u32")?;
        let mut next = 0u32;
        self.table.clear();
        let mut ranges = Vec::with_capacity(if job.local_indices { job.patches.len() } else { 1 });
        let mut vertex_cursor = 0u32;
        for patch in job.patches {
            if patch.index_count == 0 || patch.index_count % 3 != 0 {
                return Err("terrain trace export: a patch has a partial triangle".into());
            }
            self.table
                .push([patch.base_vertex, patch.first_index, patch.index_count, next]);
            if job.local_indices {
                ranges.push(trace::TraceRange {
                    first_vertex: vertex_cursor,
                    vertex_count: points_u32,
                    first_index: next,
                    index_count: patch.index_count,
                });
                vertex_cursor = vertex_cursor
                    .checked_add(points_u32)
                    .ok_or("terrain trace export: vertex count exceeds u32")?;
            }
            next = next.checked_add(patch.index_count).ok_or("terrain trace export: index count exceeds u32")?;
        }
        if !job.local_indices {
            let vertex_count = u32::try_from(job.patches.len() as u64 * points)
                .map_err(|_| "terrain trace export: vertex count exceeds u32")?;
            ranges.push(trace::TraceRange {
                first_vertex: 0,
                vertex_count,
                first_index: 0,
                index_count: next,
            });
        }
        let patch_count = job.patches.len() as u64;
        let vertex_count = u32::try_from(patch_count * points)
            .map_err(|_| "terrain trace export: vertex count exceeds u32")?;
        self.reserve(device, patch_count, u64::from(vertex_count), u64::from(next))?;
        let (origin, radius_m, pocket_depth_m) = alpine;
        let shading = TraceShading {
            axes: frame_view.axes,
            anchor: origin.relative_to(GpuPos::ORIGIN).to_array(),
            radius_m,
        };
        let constants = HitConstants {
            shading,
            authored: u32::from(self.has_snow_state),
            no_snow: u32::from(no_snow),
            pad: [0; 2],
            snow_form,
            rock,
        };
        let buffers = self.buffers.as_ref().ok_or("terrain trace buffers missing")?;
        device.write_buffer(&buffers.constants, 0, bytes_of(&constants));
        self.exported = Some(Exported {
            params: ExportParams {
                frame: frame_view,
                origin,
                radius_m,
                pocket_depth_m,
                patch_count: job.patches.len() as u32,
                local_indices: u32::from(job.local_indices),
                pad: [0; 2],
            },
            vertex_count,
            triangle_count: next / 3,
            view,
            frame,
            ranges,
            anchor: job.anchor,
            mode: job.mode,
            absent_skirt: job.absent_skirt,
            absent_far: job.absent_far,
        });
        self.running = true;
        Ok(())
    }

    /// Grows each buffer that is too small to the next power of two.
    fn reserve(
        &mut self,
        device: &Device,
        patches: u64,
        vertices: u64,
        indices: u64,
    ) -> Result<(), FeatureError> {
        let blas = if self.ray_query {
            BufferUsage::BLAS_INPUT
        } else {
            BufferUsage::empty()
        };
        let make = |label, size: u64, usage| {
            device.create_buffer(&BufferDesc {
                label,
                size: size.next_power_of_two().max(256),
                usage,
                pool: MemoryPool::BUFFERS,
            })
        };
        let need = [
            patches * 16,
            vertices * TRACE_POSITION_STRIDE,
            vertices * TRACE_ATTRIBUTE_STRIDE,
            indices * 4,
        ];
        let fits = |have: &Buffer, size| have.size() >= size;
        let current = self.buffers.take();
        let storage = BufferUsage::STORAGE | BufferUsage::COPY_SRC;
        self.buffers = Some(match current {
            Some(b)
                if fits(&b.patches, need[0])
                    && fits(&b.positions, need[1])
                    && fits(&b.attributes, need[2])
                    && fits(&b.indices, need[3]) =>
            {
                b
            }
            _ => Buffers {
                patches: make(
                    "terrain trace patches",
                    need[0],
                    BufferUsage::STORAGE | BufferUsage::COPY_DST,
                )?,
                constants: make(
                    "terrain trace constants",
                    size_of::<HitConstants>() as u64,
                    BufferUsage::STORAGE | BufferUsage::COPY_DST,
                )?,
                positions: make("terrain trace positions", need[1], storage | blas)?,
                attributes: make("terrain trace attributes", need[2], storage)?,
                indices: make("terrain trace indices", need[3], storage | blas)?,
            },
        });
        Ok(())
    }

    /// Imports the export buffers, declares the pass when an export is due this frame and
    /// publishes the latest export. Call in the upload phase, after the terrain's own
    /// upload pass.
    pub(crate) fn build(
        &mut self,
        graph: &mut FrameGraph,
        ctx: &BuildContext,
        pages: BufferRes,
        boundary: BufferRes,
        raster_indices: BufferRes,
    ) -> Result<(), FeatureError> {
        let Some(buffers) = &self.buffers else {
            return Ok(());
        };
        if self.running {
            let import = Import::READ_WRITE;
            let patches = graph.import_buffer(&buffers.patches, import);
            let positions = graph.import_buffer(&buffers.positions, import);
            let attributes = graph.import_buffer(&buffers.attributes, import);
            let indices = graph.import_buffer(&buffers.indices, import);
            self.handles = Some(Handles {
                pages,
                boundary,
                raster_indices,
                patches,
                positions,
                attributes,
                indices,
            });
            graph
                .transfer_pass("terrain trace upload", ctx.owner(crate::feature::PASS_TRACE + PASS_UPLOAD))
                .buffer(patches, BufferAccess::CopyDst)
                .side_effects()
                .finish()?;
            graph
                .compute_pass("terrain trace export", ctx.owner(crate::feature::PASS_TRACE + PASS_EXPORT))
                .buffer(pages, BufferAccess::StorageRead)
                .buffer(boundary, BufferAccess::StorageRead)
                .buffer(raster_indices, BufferAccess::StorageRead)
                .buffer(patches, BufferAccess::StorageRead)
                .buffer(positions, BufferAccess::StorageWrite)
                .buffer(attributes, BufferAccess::StorageWrite)
                .buffer(indices, BufferAccess::StorageWrite)
                .side_effects()
                .finish()?;
        }
        Ok(())
    }

    /// The latest export as the path tracer takes it: the persistent buffers, valid once the
    /// frame that recorded the export is submitted, and the export's frame as its generation.
    pub(crate) fn geometry(&self) -> Option<trace::TraceGeometry> {
        let (buffers, exported) = (self.buffers.as_ref()?, self.exported.as_ref()?);
        Some(trace::TraceGeometry {
            vertices: buffers.positions.clone(),
            indices: buffers.indices.clone(),
            attributes: buffers.attributes.clone(),
            constants: buffers.constants.clone(),
            vertex_count: exported.vertex_count,
            triangle_count: exported.triangle_count,
            view: exported.view,
            generation: exported.frame,
            ranges: exported.ranges.clone(),
            anchor: exported.anchor,
            mode: exported.mode,
            absent_skirt: exported.absent_skirt,
            absent_far: exported.absent_far,
            buffer_bytes: buffers.positions.size()
                + buffers.indices.size()
                + buffers.attributes.size()
                + buffers.constants.size(),
        })
    }

    pub(crate) fn execute(&self, id: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let buffers = self.buffers.as_ref().ok_or("terrain trace buffers missing")?;
        let exported = self.exported.as_ref().ok_or("terrain trace export missing")?;
        if id == PASS_UPLOAD {
            return Ok(ctx.encoder()?.upload(
                &buffers.patches,
                0,
                bytemuck::cast_slice(&self.table),
            )?);
        }
        let gpu = self.pipelines.as_ref().ok_or("terrain trace pipelines missing")?;
        let h = self.handles.ok_or("terrain trace handles missing")?;
        let outputs = ctx.binding_set(
            &gpu.outputs,
            [
                PassBinding::Buffer(h.patches),
                PassBinding::Buffer(h.raster_indices),
                PassBinding::Buffer(h.positions),
                PassBinding::Buffer(h.attributes),
                PassBinding::Buffer(h.indices),
            ],
        )?;
        let none = ctx.binding_set(&gpu.none, [])?;
        let pages = ctx.binding_set(
            &gpu.pages,
            [PassBinding::Buffer(h.pages), PassBinding::Buffer(h.boundary)],
        )?;
        let patch_count = exported.params.patch_count;
        let points = u64::from(self.quads + 1).pow(2);
        let indices = u64::from(self.quads).pow(2) * 6;
        let cp = ctx.compute()?;
        for (pipeline, width) in [(&gpu.vertices, points), (&gpu.indices, indices)] {
            cp.set_pipeline(pipeline);
            cp.set_binding_set(1, &outputs);
            cp.set_binding_set(2, &none);
            cp.set_binding_set(3, &pages);
            cp.set_immediates(0, bytes_of(&exported.params));
            let rows = patch_count.min(PATCH_ROWS).max(1);
            let slabs = patch_count.div_ceil(PATCH_ROWS).max(1);
            cp.dispatch(width.div_ceil(GROUP) as u32, rows, slabs);
        }
        Ok(())
    }
}
