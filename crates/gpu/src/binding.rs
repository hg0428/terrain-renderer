//! Small fixed per-pass binding sets: groups 1 and 2 (decision 0003 §3). Group 0 is always the
//! bindless tables and is set by `gpu` itself.

use crate::device::Device;
use crate::error::{Error, Result};
use crate::format::{Format, SampleKind};
use crate::resource::{Buffer, BufferUsage, Sampler, TextureDimension, TextureView};

/// Highest pass-set group index callers may use (group 3 is reserved).
pub const MAX_PASS_SETS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageAccess {
    ReadOnly,
    WriteOnly,
    ReadWrite,
}

/// One binding in a pass set. Bindings are numbered by position. Writable storage is visible
/// to fragment and compute shaders only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    Uniform,
    Storage { read_only: bool },
    Texture { sample: SampleKind, dimension: TextureDimension },
    StorageTexture { format: Format, access: StorageAccess, dimension: TextureDimension },
    Sampler { filtering: bool },
}

#[derive(Clone, Debug)]
pub struct BindingLayoutDesc<'a> {
    pub label: &'a str,
    pub entries: &'a [BindingKind],
}

/// The shape of a pass set. Pipelines list the layouts they use; sets are built against them.
#[derive(Clone)]
pub struct BindingLayout {
    pub(crate) raw: wgpu::BindGroupLayout,
    pub(crate) kinds: Vec<BindingKind>,
    pub(crate) label: String,
}

impl std::fmt::Debug for BindingLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BindingLayout").field("label", &self.label).field("kinds", &self.kinds).finish()
    }
}

impl BindingLayout {
    pub fn label(&self) -> &str {
        &self.label
    }
    pub fn kinds(&self) -> &[BindingKind] {
        &self.kinds
    }
}

/// A resource for one binding of a set.
#[derive(Clone, Copy)]
pub enum Binding<'a> {
    Buffer(&'a Buffer),
    BufferRange { buffer: &'a Buffer, offset: u64, size: u64 },
    Texture(&'a TextureView),
    Sampler(&'a Sampler),
}

/// A filled pass set.
#[derive(Clone)]
pub struct BindingSet {
    pub(crate) raw: wgpu::BindGroup,
}

fn view_dimension(d: TextureDimension) -> wgpu::TextureViewDimension {
    match d {
        TextureDimension::D2 => wgpu::TextureViewDimension::D2,
        TextureDimension::D2Array => wgpu::TextureViewDimension::D2Array,
        TextureDimension::Cube => wgpu::TextureViewDimension::Cube,
        TextureDimension::D3 => wgpu::TextureViewDimension::D3,
    }
}

/// Every stage, except that writable storage is not visible to vertex shaders (that needs
/// `VERTEX_WRITABLE_STORAGE`, which `gpu` does not request).
fn visibility(kind: BindingKind) -> wgpu::ShaderStages {
    let writable = matches!(
        kind,
        BindingKind::Storage { read_only: false }
            | BindingKind::StorageTexture { access: StorageAccess::WriteOnly | StorageAccess::ReadWrite, .. }
    );
    if writable {
        wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE
    } else {
        wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE
    }
}

impl Device {
    pub fn create_binding_layout(&self, desc: &BindingLayoutDesc) -> Result<BindingLayout> {
        let entries: Vec<wgpu::BindGroupLayoutEntry> = desc
            .entries
            .iter()
            .enumerate()
            .map(|(i, kind)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: visibility(*kind),
                count: None,
                ty: match *kind {
                    BindingKind::Uniform => wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    BindingKind::Storage { read_only } => wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    BindingKind::Texture { sample, dimension } => wgpu::BindingType::Texture {
                        sample_type: match sample {
                            SampleKind::Float { filterable } => wgpu::TextureSampleType::Float { filterable },
                            SampleKind::Uint => wgpu::TextureSampleType::Uint,
                            SampleKind::Sint => wgpu::TextureSampleType::Sint,
                            SampleKind::Depth => wgpu::TextureSampleType::Depth,
                        },
                        view_dimension: view_dimension(dimension),
                        multisampled: false,
                    },
                    BindingKind::StorageTexture { format, access, dimension } => wgpu::BindingType::StorageTexture {
                        access: match access {
                            StorageAccess::ReadOnly => wgpu::StorageTextureAccess::ReadOnly,
                            StorageAccess::WriteOnly => wgpu::StorageTextureAccess::WriteOnly,
                            StorageAccess::ReadWrite => wgpu::StorageTextureAccess::ReadWrite,
                        },
                        format: format.to_wgpu(),
                        view_dimension: view_dimension(dimension),
                    },
                    BindingKind::Sampler { filtering } => wgpu::BindingType::Sampler(if filtering {
                        wgpu::SamplerBindingType::Filtering
                    } else {
                        wgpu::SamplerBindingType::NonFiltering
                    }),
                },
            })
            .collect();
        let raw = self.scoped("binding layout", desc.label, || {
            self.raw().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(desc.label), entries: &entries })
        })?;
        Ok(BindingLayout { raw, kinds: desc.entries.to_vec(), label: desc.label.to_string() })
    }

    /// Fills a set. Checks the bindings against the layout before wgpu sees them.
    pub fn create_binding_set(&self, layout: &BindingLayout, bindings: &[Binding]) -> Result<BindingSet> {
        if bindings.len() != layout.kinds.len() {
            return Err(Error::Invalid(format!(
                "binding set for '{}': {} bindings given, layout has {}",
                layout.label,
                bindings.len(),
                layout.kinds.len()
            )));
        }
        for (i, (kind, binding)) in layout.kinds.iter().zip(bindings).enumerate() {
            let ok = match (kind, binding) {
                (BindingKind::Uniform, Binding::Buffer(b) | Binding::BufferRange { buffer: b, .. }) => b.usage().contains(BufferUsage::UNIFORM),
                (BindingKind::Storage { .. }, Binding::Buffer(b) | Binding::BufferRange { buffer: b, .. }) => b.usage().contains(BufferUsage::STORAGE),
                (BindingKind::Texture { .. } | BindingKind::StorageTexture { .. }, Binding::Texture(_)) => true,
                (BindingKind::Sampler { .. }, Binding::Sampler(_)) => true,
                _ => false,
            };
            if !ok {
                return Err(Error::Invalid(format!(
                    "binding set for '{}': binding {i} is {kind:?}, the resource given does not fit it (wrong kind or missing usage)",
                    layout.label
                )));
            }
        }
        let entries: Vec<wgpu::BindGroupEntry> = bindings
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: match *b {
                    Binding::Buffer(buffer) => buffer.raw().as_entire_binding(),
                    Binding::BufferRange { buffer, offset, size } => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: buffer.raw(),
                        offset,
                        size: wgpu::BufferSize::new(size),
                    }),
                    Binding::Texture(view) => wgpu::BindingResource::TextureView(&view.raw),
                    Binding::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler.raw()),
                },
            })
            .collect();
        let raw = self.scoped("binding set", &layout.label, || {
            self.raw().create_bind_group(&wgpu::BindGroupDescriptor { label: Some(&layout.label), layout: &layout.raw, entries: &entries })
        })?;
        Ok(BindingSet { raw })
    }
}
