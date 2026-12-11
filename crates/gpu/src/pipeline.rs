//! Render and compute pipelines. Layouts are derived (decision 0003 §3): group 0 is always the
//! bindless tables, then the pipeline's pass sets, then its immediate size.

use crate::binding::{BindingLayout, MAX_PASS_SETS};
use crate::device::{Device, Features};
use crate::error::{Error, Result};
use crate::format::Format;
use crate::shader::Shader;

/// Per-draw immediate data limit (decision 0003 §3; Vulkan guarantees 128 bytes).
pub const MAX_IMMEDIATE_SIZE: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    Sint32,
    Unorm8x4,
    Float16x2,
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
            VertexFormat::Unorm8x4 => W::Unorm8x4,
            VertexFormat::Float16x2 => W::Float16x2,
            VertexFormat::Float16x4 => W::Float16x4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    pub location: u32,
    pub format: VertexFormat,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepMode {
    Vertex,
    Instance,
}

#[derive(Clone, Debug)]
pub struct VertexLayout<'a> {
    pub stride: u64,
    pub step: StepMode,
    pub attributes: &'a [VertexAttribute],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// No blending.
    Replace,
    /// Straight alpha.
    Alpha,
    PremultipliedAlpha,
    Additive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTarget {
    pub format: Format,
    pub blend: Blend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    Never,
    Less,
    LessEqual,
    Equal,
    Greater,
    GreaterEqual,
    NotEqual,
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthState {
    pub format: Format,
    pub write: bool,
    pub compare: Compare,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    TriangleList,
    TriangleStrip,
    LineList,
    PointList,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cull {
    None,
    Back,
    Front,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Primitive {
    pub topology: Topology,
    pub cull: Cull,
    /// Counter-clockwise triangles are front-facing (default).
    pub front_ccw: bool,
}

impl Default for Primitive {
    fn default() -> Self {
        Self { topology: Topology::TriangleList, cull: Cull::Back, front_ccw: true }
    }
}

#[derive(Clone, Debug)]
pub struct RenderPipelineDesc<'a> {
    pub label: &'a str,
    pub shader: &'a Shader,
    pub vertex_entry: &'a str,
    /// `None` for depth-only pipelines.
    pub fragment_entry: Option<&'a str>,
    pub vertex_buffers: &'a [VertexLayout<'a>],
    pub targets: &'a [ColorTarget],
    pub depth: Option<DepthState>,
    pub primitive: Primitive,
    /// Pass sets, bound as groups 1, 2 in order.
    pub sets: &'a [&'a BindingLayout],
    /// Bytes of immediate data per draw (0..=128).
    pub immediate_size: u32,
}

#[derive(Clone, Debug)]
pub struct ComputePipelineDesc<'a> {
    pub label: &'a str,
    pub shader: &'a Shader,
    pub entry: &'a str,
    pub sets: &'a [&'a BindingLayout],
    pub immediate_size: u32,
}

#[derive(Clone)]
pub struct RenderPipeline {
    pub(crate) raw: wgpu::RenderPipeline,
    pub(crate) label: String,
}

#[derive(Clone)]
pub struct ComputePipeline {
    pub(crate) raw: wgpu::ComputePipeline,
    pub(crate) label: String,
}

impl RenderPipeline {
    pub fn label(&self) -> &str {
        &self.label
    }
}

impl ComputePipeline {
    pub fn label(&self) -> &str {
        &self.label
    }
}

impl Device {
    fn pipeline_layout(&self, label: &str, sets: &[&BindingLayout], immediate_size: u32) -> Result<wgpu::PipelineLayout> {
        if sets.len() > MAX_PASS_SETS {
            return Err(Error::Invalid(format!("pipeline '{label}': {} pass sets, at most {MAX_PASS_SETS} (group 3 is reserved)", sets.len())));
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

fn compare(c: Compare) -> wgpu::CompareFunction {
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
