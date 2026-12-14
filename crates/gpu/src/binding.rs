//! Small fixed per-pass binding sets: groups 1 and 2 (decision 0003 §3). Group 0 is always the
//! bindless tables and is set by `gpu` itself.

use crate::device::Device;
use crate::error::{Error, Result};
use crate::format::{Format, SampleKind};
use crate::accel::Tlas;
use crate::resource::{Buffer, BufferUsage, Sampler, TextureDimension, TextureView};

/// Highest pass-set group index callers may use: groups 1 to 3, after the bindless group 0.
/// Four groups is WebGPU's minimum `max_bind_groups` (decision 0003 §3, amended by 0009 §1).
pub const MAX_PASS_SETS: usize = 3;

/// How shaders may access a storage texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageAccess {
    /// `read` in WGSL. Visible to every stage.
    ReadOnly,
    /// `write` in WGSL. Fragment and compute only.
    WriteOnly,
    /// `read_write` in WGSL. Fragment and compute only; not every format allows it.
    ReadWrite,
}

/// One binding in a pass set. Bindings are numbered by position. Writable storage is visible
/// to fragment and compute shaders only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    /// A `var<uniform>` buffer. The buffer needs `BufferUsage::UNIFORM`.
    Uniform,
    /// A `var<storage>` buffer. The buffer needs `BufferUsage::STORAGE`.
    Storage {
        /// `var<storage, read>` if true, `var<storage, read_write>` if false.
        read_only: bool,
    },
    /// A sampled (non-multisampled) texture.
    Texture {
        /// The sample type the shader declares; must be compatible with the view's format
        /// (`Format::sample_kind`).
        sample: SampleKind,
        /// The view dimension the shader declares.
        dimension: TextureDimension,
    },
    /// A `texture_storage_*` binding.
    StorageTexture {
        /// The texel format the shader declares; the view must have it.
        format: Format,
        /// How the shader accesses it.
        access: StorageAccess,
        /// The view dimension the shader declares.
        dimension: TextureDimension,
    },
    /// A `sampler`.
    Sampler {
        /// `true` allows linear-filtering samplers. `false` requires every filter to be
        /// `Filter::Nearest`, and is what unfilterable textures (e.g. `R32Float`) need.
        filtering: bool,
    },
    /// A `sampler_comparison` (shadow maps), filled with a [`crate::ComparisonSampler`].
    ComparisonSampler,
    /// An `acceleration_structure` (ray query), filled with a [`crate::Tlas`]. Compute and
    /// fragment shaders only. Needs `Features::RAY_QUERY`; the layout is refused without it.
    AccelerationStructure,
}

/// Describes a pass-set layout for `Device::create_binding_layout`.
#[derive(Clone, Debug)]
pub struct BindingLayoutDesc<'a> {
    /// Debug label; also names the layout in error messages.
    pub label: &'a str,
    /// One entry per binding: entry `i` is `@binding(i)` in WGSL.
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
        f.debug_struct("BindingLayout").field("label", &self.label).field("kinds", &self.kinds).finish_non_exhaustive()
    }
}

impl BindingLayout {
    /// Whether these handles refer to the same layout.
    pub fn same(&self, other: &Self) -> bool {
        self.raw == other.raw
    }

    /// The label it was created with.
    pub fn label(&self) -> &str {
        &self.label
    }
    /// Its entries, in binding order.
    pub fn kinds(&self) -> &[BindingKind] {
        &self.kinds
    }
}

/// A resource for one binding of a set.
#[derive(Clone, Copy, Debug)]
pub enum Binding<'a> {
    /// The whole buffer, for a `Uniform` or `Storage` binding.
    Buffer(&'a Buffer),
    /// Part of a buffer, for a `Uniform` or `Storage` binding. wgpu requires `offset` to be a
    /// multiple of the device's uniform/storage offset alignment (256 bytes is always enough);
    /// a misaligned range fails creation with `Error::Creation`.
    BufferRange {
        /// The buffer.
        buffer: &'a Buffer,
        /// Start of the range, in bytes.
        offset: u64,
        /// Length in bytes. 0 means the rest of the buffer.
        size: u64,
    },
    /// A texture view, for a `Texture` or `StorageTexture` binding.
    Texture(&'a TextureView),
    /// A sampler, for a `Sampler` binding. (Shaders normally use the sampler table instead.)
    Sampler(&'a Sampler),
    /// A comparison sampler, for a `ComparisonSampler` binding.
    ComparisonSampler(&'a crate::ComparisonSampler),
    /// A top-level acceleration structure, for an `AccelerationStructure` binding. The set keeps
    /// it alive; rebuilding or refilling the TLAS later needs no new set.
    AccelerationStructure(&'a Tlas),
}

/// A filled pass set. Cheap to clone; keeps its resources alive while any clone exists.
#[derive(Clone)]
pub struct BindingSet {
    pub(crate) raw: wgpu::BindGroup,
}

impl std::fmt::Debug for BindingSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BindingSet").finish_non_exhaustive()
    }
}

fn view_dimension(d: TextureDimension) -> wgpu::TextureViewDimension {
    d.to_wgpu_view()
}

/// Every stage, except that writable storage is not visible to vertex shaders (that needs
/// `VERTEX_WRITABLE_STORAGE`, which `gpu` does not request).
fn visibility(kind: BindingKind) -> wgpu::ShaderStages {
    if kind == BindingKind::AccelerationStructure {
        return wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
    }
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
    /// Creates a pass-set layout. Visibility is derived per entry (see `BindingKind`). Fails
    /// with `Error::Creation` if wgpu rejects it (e.g. a storage format or access the device
    /// does not support), or `Error::DeviceLost`.
    pub fn create_binding_layout(&self, desc: &BindingLayoutDesc) -> Result<BindingLayout> {
        if desc.entries.contains(&BindingKind::AccelerationStructure) && !self.shared.caps.features.contains(crate::Features::RAY_QUERY) {
            return Err(Error::Invalid(format!("binding layout '{}': AccelerationStructure needs Features::RAY_QUERY, which this device lacks", desc.label)));
        }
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
                    BindingKind::ComparisonSampler => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    BindingKind::AccelerationStructure => wgpu::BindingType::AccelerationStructure { vertex_return: false },
                },
            })
            .collect();
        let raw = self.scoped("binding layout", desc.label, || {
            self.raw().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(desc.label), entries: &entries })
        })?;
        Ok(BindingLayout { raw, kinds: desc.entries.to_vec(), label: desc.label.to_string() })
    }

    /// Fills a set. Checks the bindings against the layout before wgpu sees them: a wrong count,
    /// a resource of the wrong kind or a buffer without the needed usage is `Error::Invalid`.
    /// Mismatches only wgpu can see (texture sample type or dimension, range alignment) are
    /// `Error::Creation`. A lost device gives `Error::DeviceLost`.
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
                (BindingKind::Texture { dimension, .. }, Binding::Texture(v)) => v.dimension == *dimension,
                (BindingKind::StorageTexture { dimension, format, .. }, Binding::Texture(v)) => v.dimension == *dimension && v.format == *format && v.mips == 1,
                (BindingKind::Sampler { .. }, Binding::Sampler(_)) => true,
                (BindingKind::ComparisonSampler, Binding::ComparisonSampler(_)) => true,
                (BindingKind::AccelerationStructure, Binding::AccelerationStructure(_)) => true,
                _ => false,
            };
            if !ok {
                return Err(Error::Invalid(format!(
                    "binding set for '{}': binding {i} is {kind:?}, the resource given does not fit it (wrong kind, missing usage, or a view of another dimension, format or more than one mip for storage)",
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
                    Binding::ComparisonSampler(sampler) => wgpu::BindingResource::Sampler(&sampler.raw),
                    Binding::AccelerationStructure(tlas) => tlas.raw.as_binding(),
                },
            })
            .collect();
        let raw = self.scoped("binding set", &layout.label, || {
            self.raw().create_bind_group(&wgpu::BindGroupDescriptor { label: Some(&layout.label), layout: &layout.raw, entries: &entries })
        })?;
        Ok(BindingSet { raw })
    }
}
