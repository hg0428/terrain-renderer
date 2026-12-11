//! Render and compute pipelines. Layouts are derived (decision 0003 §3): group 0 is always the
//! bindless tables, then the pipeline's pass sets, then its immediate size.

use crate::binding::{BindingLayout, MAX_PASS_SETS};
use crate::device::{Device, Features};
use crate::error::{Error, Result};
use crate::format::Format;
use crate::shader::Shader;

/// Per-draw immediate data limit (decision 0003 §3; Vulkan guarantees 128 bytes).
pub const MAX_IMMEDIATE_SIZE: u32 = 128;

/// Type of one vertex attribute in the buffer. The shader sees the WGSL type noted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VertexFormat {
    /// `f32`, 4 bytes.
    Float32,
    /// `vec2<f32>`, 8 bytes.
    Float32x2,
    /// `vec3<f32>`, 12 bytes.
    Float32x3,
    /// `vec4<f32>`, 16 bytes.
    Float32x4,
    /// `u32`, 4 bytes.
    Uint32,
    /// `vec2<u32>`, 8 bytes.
    Uint32x2,
    /// `vec3<u32>`, 12 bytes.
    Uint32x3,
    /// `vec4<u32>`, 16 bytes.
    Uint32x4,
    /// `i32`, 4 bytes.
    Sint32,
    /// `vec2<i32>`, 8 bytes.
    Sint32x2,
    /// `vec3<i32>`, 12 bytes.
    Sint32x3,
    /// `vec4<i32>`, 16 bytes.
    Sint32x4,
    /// Four bytes normalized to 0..=1, read as `vec4<f32>` (e.g. vertex colours).
    Unorm8x4,
    /// Two halves, read as `vec2<f32>`; 4 bytes. No shader `f16` support needed.
    Float16x2,
    /// Four halves, read as `vec4<f32>`; 8 bytes. No shader `f16` support needed.
    Float16x4,
}

impl VertexFormat {
    fn to_wgpu(self) -> wgpu::VertexFormat {
        use wgpu::VertexFormat as W;
        match self {
            VertexFormat::Float32 => W::Float32,
            VertexFormat::Float32x2 => W::Float32x2,
            VertexFormat::Float32x3 => W::Float32x3,
            VertexFormat::Float32x4 => W::Float32x4,
            VertexFormat::Uint32 => W::Uint32,
            VertexFormat::Uint32x2 => W::Uint32x2,
            VertexFormat::Uint32x3 => W::Uint32x3,
            VertexFormat::Uint32x4 => W::Uint32x4,
            VertexFormat::Sint32 => W::Sint32,
            VertexFormat::Sint32x2 => W::Sint32x2,
            VertexFormat::Sint32x3 => W::Sint32x3,
            VertexFormat::Sint32x4 => W::Sint32x4,
            VertexFormat::Unorm8x4 => W::Unorm8x4,
            VertexFormat::Float16x2 => W::Float16x2,
            VertexFormat::Float16x4 => W::Float16x4,
        }
    }
}

/// One attribute of a vertex buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    /// `@location(n)` of the vertex shader input. Unique across all of a pipeline's buffers.
    pub location: u32,
    /// Type in the buffer.
    pub format: VertexFormat,
    /// Byte offset within one element; a multiple of 4 (or of the format's size, if smaller).
    pub offset: u64,
}

/// How a vertex buffer advances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepMode {
    /// One element per vertex.
    Vertex,
    /// One element per instance.
    Instance,
}

/// One vertex buffer of a render pipeline; slot `i` is `RenderPipelineDesc::vertex_buffers[i]`.
#[derive(Clone, Debug)]
pub struct VertexLayout<'a> {
    /// Bytes from one element to the next; a multiple of 4.
    pub stride: u64,
    /// Per vertex or per instance.
    pub step: StepMode,
    /// The attributes read from each element.
    pub attributes: &'a [VertexAttribute],
}

/// How fragment output combines with the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// No blending.
    Replace,
    /// Straight alpha.
    Alpha,
    /// Premultiplied alpha: `src + dst × (1 − src.a)`.
    PremultipliedAlpha,
    /// `src + dst`, colour and alpha.
    Additive,
}

/// One colour target of a render pipeline, matched by position to the pass's attachments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    /// Must equal the attachment's format.
    pub format: Format,
    /// How output combines with the target. Writes all channels.
    pub blend: Blend,
}

/// Depth test comparison: the fragment passes if `fragment <op> stored` holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    /// Never passes.
    Never,
    /// `<`.
    Less,
    /// `<=`.
    LessEqual,
    /// `==`.
    Equal,
    /// `>` (reverse-Z with a cleared depth of 0).
    Greater,
    /// `>=`.
    GreaterEqual,
    /// `!=`.
    NotEqual,
    /// Always passes.
    Always,
}

/// Depth testing of a render pipeline. No stencil, no depth bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthState {
    /// Must equal the depth attachment's format.
    pub format: Format,
    /// Write passing fragments' depth.
    pub write: bool,
    /// The depth test.
    pub compare: Compare,
}

/// How vertices form primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    /// Every three vertices form a triangle.
    TriangleList,
    /// Each vertex after the first two forms a triangle with the previous two.
    TriangleStrip,
    /// Every two vertices form a line.
    LineList,
    /// Each vertex is a point (one pixel; WGSL has no point size).
    PointList,
}

/// Which triangle faces are discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cull {
    /// None.
    None,
    /// Back faces.
    Back,
    /// Front faces.
    Front,
}

/// Primitive assembly and culling. The default is triangle lists, back faces culled,
/// counter-clockwise front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Primitive {
    /// How vertices form primitives.
    pub topology: Topology,
    /// Which faces are discarded (triangles only).
    pub cull: Cull,
    /// Counter-clockwise triangles are front-facing (default).
    pub front_ccw: bool,
}

impl Default for Primitive {
    fn default() -> Self {
        Self { topology: Topology::TriangleList, cull: Cull::Back, front_ccw: true }
    }
}

/// Describes a render pipeline for `Device::create_render_pipeline`.
#[derive(Clone, Debug)]
pub struct RenderPipelineDesc<'a> {
    /// Debug label; also names the pipeline in error messages.
    pub label: &'a str,
    /// Module holding both entry points.
    pub shader: &'a Shader,
    /// Name of the `@vertex` function.
    pub vertex_entry: &'a str,
    /// `None` for depth-only pipelines.
    pub fragment_entry: Option<&'a str>,
    /// Vertex buffers by slot. Empty when the shader builds vertices itself (e.g. from
    /// `@builtin(vertex_index)` or a storage buffer).
    pub vertex_buffers: &'a [VertexLayout<'a>],
    /// Colour targets, `@location(i)` of the fragment output.
    pub targets: &'a [ColorTarget],
    /// Depth testing, or `None` for no depth attachment.
    pub depth: Option<DepthState>,
    /// Primitive assembly and culling.
    pub primitive: Primitive,
    /// Pass sets, bound as groups 1, 2 in order.
    pub sets: &'a [&'a BindingLayout],
    /// Bytes of immediate data per draw (0..=128), a multiple of 4; above 0 needs
    /// `Features::IMMEDIATES`.
    pub immediate_size: u32,
}

/// Describes a compute pipeline for `Device::create_compute_pipeline`.
#[derive(Clone, Debug)]
pub struct ComputePipelineDesc<'a> {
    /// Debug label; also names the pipeline in error messages.
    pub label: &'a str,
    /// Module holding the entry point.
    pub shader: &'a Shader,
    /// Name of the `@compute` function.
    pub entry: &'a str,
    /// Pass sets, bound as groups 1, 2 in order.
    pub sets: &'a [&'a BindingLayout],
    /// Bytes of immediate data per dispatch: a multiple of 4, at most `MAX_IMMEDIATE_SIZE`;
    /// above 0 needs `Features::IMMEDIATES`.
    pub immediate_size: u32,
}

/// A compiled render pipeline. Cheap to clone.
#[derive(Clone)]
pub struct RenderPipeline {
    pub(crate) raw: wgpu::RenderPipeline,
    pub(crate) label: String,
}

impl std::fmt::Debug for RenderPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderPipeline").field("label", &self.label).finish_non_exhaustive()
    }
}

/// A compiled compute pipeline. Cheap to clone.
#[derive(Clone)]
pub struct ComputePipeline {
    pub(crate) raw: wgpu::ComputePipeline,
    pub(crate) label: String,
}

impl std::fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComputePipeline").field("label", &self.label).finish_non_exhaustive()
    }
}

impl RenderPipeline {
    /// The label it was created with.
    pub fn label(&self) -> &str {
        &self.label
    }
}

impl ComputePipeline {
    /// The label it was created with.
    pub fn label(&self) -> &str {
        &self.label
    }
}

impl Device {
    fn pipeline_layout(&self, label: &str, sets: &[&BindingLayout], immediate_size: u32) -> Result<wgpu::PipelineLayout> {
        if sets.len() > MAX_PASS_SETS {
            return Err(Error::Invalid(format!("pipeline '{label}': {} pass sets, at most {MAX_PASS_SETS} (groups 1..={MAX_PASS_SETS})", sets.len())));
        }
        if immediate_size > MAX_IMMEDIATE_SIZE || !immediate_size.is_multiple_of(4) {
            return Err(Error::Invalid(format!("pipeline '{label}': immediate size {immediate_size} must be a multiple of 4, at most {MAX_IMMEDIATE_SIZE}")));
        }
        if immediate_size > 0 && !self.caps().features.contains(Features::IMMEDIATES) {
            return Err(Error::Invalid(format!("pipeline '{label}': immediates requested, but the device has no IMMEDIATES")));
        }
        let tables = self.tables_layout();
        let mut groups: Vec<Option<&wgpu::BindGroupLayout>> = vec![Some(&tables)];
        groups.extend(sets.iter().map(|s| Some(&s.raw)));
        self.scoped("pipeline layout", label, || {
            self.raw().create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &groups, immediate_size })
        })
    }

    /// Creates a render pipeline. Pipelines are meant to be created at load time (prewarm);
    /// creation compiles the shader for this backend and can take milliseconds.
    ///
    /// Fails with `Error::Invalid` (more than `MAX_PASS_SETS` sets, a bad `immediate_size`, or
    /// immediates without `Features::IMMEDIATES`), `Error::Creation` (wgpu rejected the layout
    /// or pipeline: entry point missing, shader and layout disagree, …) or `Error::DeviceLost`.
    pub fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> Result<RenderPipeline> {
        let layout = self.pipeline_layout(desc.label, desc.sets, desc.immediate_size)?;
        let attributes: Vec<Vec<wgpu::VertexAttribute>> = desc
            .vertex_buffers
            .iter()
            .map(|b| {
                b.attributes
                    .iter()
                    .map(|a| wgpu::VertexAttribute { format: a.format.to_wgpu(), offset: a.offset, shader_location: a.location })
                    .collect()
            })
            .collect();
        let buffers: Vec<Option<wgpu::VertexBufferLayout>> = desc
            .vertex_buffers
            .iter()
            .zip(&attributes)
            .map(|(b, attrs)| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: b.stride,
                    step_mode: match b.step {
                        StepMode::Vertex => wgpu::VertexStepMode::Vertex,
                        StepMode::Instance => wgpu::VertexStepMode::Instance,
                    },
                    attributes: attrs,
                })
            })
            .collect();
        let targets: Vec<Option<wgpu::ColorTargetState>> = desc
            .targets
            .iter()
            .map(|t| {
                Some(wgpu::ColorTargetState {
                    format: t.format.to_wgpu(),
                    blend: match t.blend {
                        Blend::Replace => None,
                        Blend::Alpha => Some(wgpu::BlendState::ALPHA_BLENDING),
                        Blend::PremultipliedAlpha => Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                        Blend::Additive => Some(wgpu::BlendState {
                            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                        }),
                    },
                    write_mask: wgpu::ColorWrites::ALL,
                })
            })
            .collect();
        let depth_stencil = desc.depth.map(|d| wgpu::DepthStencilState {
            format: d.format.to_wgpu(),
            depth_write_enabled: Some(d.write),
            depth_compare: Some(compare(d.compare)),
            stencil: Default::default(),
            bias: Default::default(),
        });
        let primitive = wgpu::PrimitiveState {
            topology: match desc.primitive.topology {
                Topology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
                Topology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
                Topology::LineList => wgpu::PrimitiveTopology::LineList,
                Topology::PointList => wgpu::PrimitiveTopology::PointList,
            },
            front_face: if desc.primitive.front_ccw { wgpu::FrontFace::Ccw } else { wgpu::FrontFace::Cw },
            cull_mode: match desc.primitive.cull {
                Cull::None => None,
                Cull::Back => Some(wgpu::Face::Back),
                Cull::Front => Some(wgpu::Face::Front),
            },
            ..Default::default()
        };
        let raw = self.scoped("render pipeline", desc.label, || {
            self.raw().create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(desc.label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &desc.shader.raw,
                    entry_point: Some(desc.vertex_entry),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                primitive,
                depth_stencil,
                multisample: Default::default(),
                fragment: desc.fragment_entry.map(|entry| wgpu::FragmentState {
                    module: &desc.shader.raw,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        })?;
        Ok(RenderPipeline { raw, label: desc.label.to_string() })
    }

    /// Creates a compute pipeline. Same costs and errors as `create_render_pipeline`.
    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> Result<ComputePipeline> {
        let layout = self.pipeline_layout(desc.label, desc.sets, desc.immediate_size)?;
        let raw = self.scoped("compute pipeline", desc.label, || {
            self.raw().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(desc.label),
                layout: Some(&layout),
                module: &desc.shader.raw,
                entry_point: Some(desc.entry),
                compilation_options: Default::default(),
                cache: None,
            })
        })?;
        Ok(ComputePipeline { raw, label: desc.label.to_string() })
    }
}

pub(crate) fn compare(c: Compare) -> wgpu::CompareFunction {
    match c {
        Compare::Never => wgpu::CompareFunction::Never,
        Compare::Less => wgpu::CompareFunction::Less,
        Compare::LessEqual => wgpu::CompareFunction::LessEqual,
        Compare::Equal => wgpu::CompareFunction::Equal,
        Compare::Greater => wgpu::CompareFunction::Greater,
        Compare::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        Compare::NotEqual => wgpu::CompareFunction::NotEqual,
        Compare::Always => wgpu::CompareFunction::Always,
    }
}
