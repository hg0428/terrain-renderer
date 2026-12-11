use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};

use wgpu::util::DeviceExt;

use crate::device::{Device, Shared};
use crate::error::{Error, Result};
use crate::format::{Format, SampleKind};
use crate::memory::{self, MemoryLease, MemoryPool};
use crate::tables::{SamplerId, TextureId};

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct BufferUsage: u32 {
        const VERTEX = 1 << 0;
        const INDEX = 1 << 1;
        const UNIFORM = 1 << 2;
        const STORAGE = 1 << 3;
        const INDIRECT = 1 << 4;
        const COPY_SRC = 1 << 5;
        const COPY_DST = 1 << 6;
        /// CPU-readable after a copy (readback). Only combinable with `COPY_DST`.
        const MAP_READ = 1 << 7;
    }
}

impl BufferUsage {
    fn to_wgpu(self) -> wgpu::BufferUsages {
        let mut u = wgpu::BufferUsages::empty();
        for (ours, w) in [
            (BufferUsage::VERTEX, wgpu::BufferUsages::VERTEX),
            (BufferUsage::INDEX, wgpu::BufferUsages::INDEX),
            (BufferUsage::UNIFORM, wgpu::BufferUsages::UNIFORM),
            (BufferUsage::STORAGE, wgpu::BufferUsages::STORAGE),
            (BufferUsage::INDIRECT, wgpu::BufferUsages::INDIRECT),
            (BufferUsage::COPY_SRC, wgpu::BufferUsages::COPY_SRC),
            (BufferUsage::COPY_DST, wgpu::BufferUsages::COPY_DST),
            (BufferUsage::MAP_READ, wgpu::BufferUsages::MAP_READ),
        ] {
            if self.contains(ours) {
                u |= w;
            }
        }
        u
    }
}

#[derive(Clone, Debug)]
pub struct BufferDesc<'a> {
    pub label: &'a str,
    pub size: u64,
    pub usage: BufferUsage,
    pub pool: MemoryPool,
}

/// A GPU buffer. Cheap to clone; freed when the last clone drops (and the GPU is done with it).
#[derive(Clone)]
pub struct Buffer {
    pub(crate) inner: Arc<BufferInner>,
}

pub(crate) struct BufferInner {
    pub(crate) raw: wgpu::Buffer,
    pub(crate) size: u64,
    pub(crate) usage: BufferUsage,
    _lease: MemoryLease,
}

impl Buffer {
    pub fn size(&self) -> u64 {
        self.inner.size
    }
    pub fn usage(&self) -> BufferUsage {
        self.inner.usage
    }
    pub(crate) fn raw(&self) -> &wgpu::Buffer {
        &self.inner.raw
    }
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct TextureUsage: u32 {
        /// Readable from shaders. 2D textures of filterable float formats also get a slot in
        /// the bindless table (`Texture::id`).
        const SAMPLED = 1 << 0;
        const STORAGE = 1 << 1;
        const RENDER_TARGET = 1 << 2;
        const COPY_SRC = 1 << 3;
        const COPY_DST = 1 << 4;
    }
}

impl TextureUsage {
    pub(crate) fn to_wgpu(self) -> wgpu::TextureUsages {
        let mut u = wgpu::TextureUsages::empty();
        for (ours, w) in [
            (TextureUsage::SAMPLED, wgpu::TextureUsages::TEXTURE_BINDING),
            (TextureUsage::STORAGE, wgpu::TextureUsages::STORAGE_BINDING),
            (TextureUsage::RENDER_TARGET, wgpu::TextureUsages::RENDER_ATTACHMENT),
            (TextureUsage::COPY_SRC, wgpu::TextureUsages::COPY_SRC),
            (TextureUsage::COPY_DST, wgpu::TextureUsages::COPY_DST),
        ] {
            if self.contains(ours) {
                u |= w;
            }
        }
        u
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    D2,
    D2Array,
    Cube,
    D3,
}

#[derive(Clone, Debug)]
pub struct TextureDesc<'a> {
    pub label: &'a str,
    pub width: u32,
    pub height: u32,
    /// Array layers (D2Array, Cube: 6) or depth (D3). 1 for D2.
    pub depth_or_layers: u32,
    pub mip_levels: u32,
    pub dimension: TextureDimension,
    pub format: Format,
    pub usage: TextureUsage,
    pub pool: MemoryPool,
}

impl<'a> TextureDesc<'a> {
    /// A single-mip 2D texture.
    pub fn d2(label: &'a str, width: u32, height: u32, format: Format, usage: TextureUsage, pool: MemoryPool) -> Self {
        Self { label, width, height, depth_or_layers: 1, mip_levels: 1, dimension: TextureDimension::D2, format, usage, pool }
    }

    fn byte_size(&self) -> u64 {
        let texel = self.format.bytes_per_texel() as u64;
        let mut total = 0;
        for mip in 0..self.mip_levels {
            let w = (self.width >> mip).max(1) as u64;
            let h = (self.height >> mip).max(1) as u64;
            let d = match self.dimension {
                TextureDimension::D3 => (self.depth_or_layers >> mip).max(1) as u64,
                _ => self.depth_or_layers as u64,
            };
            total += w * h * d * texel;
        }
        total
    }
}

/// A view of a texture: what render passes and binding sets take.
#[derive(Clone)]
pub struct TextureView {
    pub(crate) raw: wgpu::TextureView,
    pub(crate) format: Format,
    pub(crate) size: (u32, u32),
}

impl TextureView {
    pub fn format(&self) -> Format {
        self.format
    }
    pub fn size(&self) -> (u32, u32) {
        self.size
    }
}

/// A GPU texture with a default view of all of it. Cheap to clone.
#[derive(Clone)]
pub struct Texture {
    pub(crate) inner: Arc<TextureInner>,
}

pub(crate) struct TextureInner {
    pub(crate) raw: wgpu::Texture,
    pub(crate) view: TextureView,
    pub(crate) format: Format,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) mip_levels: u32,
    pub(crate) id: Option<TableSlot>,
    _lease: Option<MemoryLease>,
}

impl Texture {
    /// The texture's slot in the bindless 2D table, if it has one.
    pub fn id(&self) -> Option<TextureId> {
        self.inner.id.as_ref().map(|s| TextureId(s.slot))
    }
    pub fn view(&self) -> &TextureView {
        &self.inner.view
    }
    pub fn format(&self) -> Format {
        self.inner.format
    }
    pub fn size(&self) -> (u32, u32) {
        (self.inner.width, self.inner.height)
    }
    pub fn mip_levels(&self) -> u32 {
        self.inner.mip_levels
    }
    pub(crate) fn raw(&self) -> &wgpu::Texture {
        &self.inner.raw
    }

    /// Wraps a texture `gpu` didn't create (surface frames, interop): untracked, no table slot.
    pub(crate) fn wrap(raw: wgpu::Texture, format: Format) -> Texture {
        let view = TextureView { raw: raw.create_view(&Default::default()), format, size: (raw.width(), raw.height()) };
        Texture {
            inner: Arc::new(TextureInner {
                width: raw.width(),
                height: raw.height(),
                mip_levels: raw.mip_level_count(),
                raw,
                view,
                format,
                id: None,
                _lease: None,
            }),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressMode {
    Clamp,
    Repeat,
    Mirror,
}

#[derive(Clone, Debug)]
pub struct SamplerDesc<'a> {
    pub label: &'a str,
    pub mag: Filter,
    pub min: Filter,
    pub mip: Filter,
    pub address: AddressMode,
    /// 1 = off; up to 16.
    pub anisotropy: u16,
}

impl Default for SamplerDesc<'_> {
    fn default() -> Self {
        Self { label: "sampler", mag: Filter::Linear, min: Filter::Linear, mip: Filter::Linear, address: AddressMode::Clamp, anisotropy: 1 }
    }
}

/// A sampler. Always has a slot in the sampler table.
#[derive(Clone)]
pub struct Sampler {
    pub(crate) inner: Arc<SamplerInner>,
}

pub(crate) struct SamplerInner {
    pub(crate) raw: wgpu::Sampler,
    slot: TableSlot,
}

impl Sampler {
    pub fn id(&self) -> SamplerId {
        SamplerId(self.inner.slot.slot)
    }
    pub(crate) fn raw(&self) -> &wgpu::Sampler {
        &self.inner.raw
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableKind {
    Textures2d,
    Samplers,
}

/// A slot held in a bindless table; freed (deferred) on drop.
pub(crate) struct TableSlot {
    shared: Weak<Shared>,
    kind: TableKind,
    pub(crate) slot: u32,
}

impl Drop for TableSlot {
    fn drop(&mut self) {
        let Some(shared) = self.shared.upgrade() else { return };
        let submitted = shared.submitted.load(Ordering::Acquire);
        if let Ok(mut t) = shared.tables.lock() {
            match self.kind {
                TableKind::Textures2d => t.textures.remove(self.slot, submitted),
                TableKind::Samplers => t.samplers.remove(self.slot, submitted),
            }
            t.mark_dirty();
        }
    }
}

impl Device {
    pub fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        self.create_buffer_inner(desc, None)
    }

    /// Creates a buffer filled with `contents` (its size is `contents.len()` rounded up to 4).
    pub fn create_buffer_init(&self, desc: &BufferDesc, contents: &[u8]) -> Result<Buffer> {
        self.create_buffer_inner(desc, Some(contents))
    }

    fn create_buffer_inner(&self, desc: &BufferDesc, contents: Option<&[u8]>) -> Result<Buffer> {
        if desc.usage.contains(BufferUsage::MAP_READ) && !(BufferUsage::MAP_READ | BufferUsage::COPY_DST).contains(desc.usage) {
            return Err(Error::Invalid(format!("buffer '{}': MAP_READ combines only with COPY_DST", desc.label)));
        }
        let size = match contents {
            Some(c) => (c.len() as u64).div_ceil(4) * 4,
            None => desc.size,
        };
        let lease = memory::reserve(&self.shared.memory, desc.pool, size)?;
        let raw = self.scoped("buffer", desc.label, || match contents {
            Some(c) => {
                let mut padded;
                let data = if c.len() as u64 == size {
                    c
                } else {
                    padded = c.to_vec();
                    padded.resize(size as usize, 0);
                    &padded[..]
                };
                self.raw().create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(desc.label),
                    contents: data,
                    usage: desc.usage.to_wgpu(),
                })
            }
            None => self.raw().create_buffer(&wgpu::BufferDescriptor {
                label: Some(desc.label),
                size,
                usage: desc.usage.to_wgpu(),
                mapped_at_creation: false,
            }),
        })?;
        Ok(Buffer { inner: Arc::new(BufferInner { raw, size, usage: desc.usage, _lease: lease }) })
    }

    /// Writes `data` into `buffer` at `offset`, before the next submission's commands.
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        self.queue().write_buffer(buffer.raw(), offset, data);
    }

    pub fn create_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        if desc.width == 0 || desc.height == 0 || desc.depth_or_layers == 0 || desc.mip_levels == 0 {
            return Err(Error::Invalid(format!("texture '{}': zero size or mip count", desc.label)));
        }
        let lease = memory::reserve(&self.shared.memory, desc.pool, desc.byte_size())?;
        let (dimension, view_dimension) = match desc.dimension {
            TextureDimension::D2 => (wgpu::TextureDimension::D2, wgpu::TextureViewDimension::D2),
            TextureDimension::D2Array => (wgpu::TextureDimension::D2, wgpu::TextureViewDimension::D2Array),
            TextureDimension::Cube => (wgpu::TextureDimension::D2, wgpu::TextureViewDimension::Cube),
            TextureDimension::D3 => (wgpu::TextureDimension::D3, wgpu::TextureViewDimension::D3),
        };
        let raw = self.scoped("texture", desc.label, || {
            self.raw().create_texture(&wgpu::TextureDescriptor {
                label: Some(desc.label),
                size: wgpu::Extent3d { width: desc.width, height: desc.height, depth_or_array_layers: desc.depth_or_layers },
                mip_level_count: desc.mip_levels,
                sample_count: 1,
                dimension,
                format: desc.format.to_wgpu(),
                usage: desc.usage.to_wgpu(),
                view_formats: &[],
                texture_binding_view_dimension: Some(view_dimension),
            })
        })?;
        let view = TextureView {
            raw: raw.create_view(&wgpu::TextureViewDescriptor { dimension: Some(view_dimension), ..Default::default() }),
            format: desc.format,
            size: (desc.width, desc.height),
        };
        let in_table = desc.dimension == TextureDimension::D2
            && desc.usage.contains(TextureUsage::SAMPLED)
            && desc.format.sample_kind() == SampleKind::Float { filterable: true };
        let id = if in_table {
            let completed = self.shared.completed.load(Ordering::Acquire);
            let mut t = self.shared.tables.lock().expect("tables poisoned");
            let slot = t.textures.insert(view.raw.clone(), completed)?;
            t.mark_dirty();
            Some(TableSlot { shared: Arc::downgrade(&self.shared), kind: TableKind::Textures2d, slot })
        } else {
            None
        };
        Ok(Texture {
            inner: Arc::new(TextureInner {
                raw,
                view,
                format: desc.format,
                width: desc.width,
                height: desc.height,
                mip_levels: desc.mip_levels,
                id,
                _lease: Some(lease),
            }),
        })
    }

    /// Uploads one mip level of a 2D texture (layer 0). `data` is tightly packed rows.
    pub fn write_texture(&self, texture: &Texture, mip: u32, data: &[u8]) -> Result<()> {
        let w = (texture.inner.width >> mip).max(1);
        let h = (texture.inner.height >> mip).max(1);
        let row = w * texture.format().bytes_per_texel();
        if data.len() as u64 != row as u64 * h as u64 {
            return Err(Error::Invalid(format!("write_texture: {} bytes given, mip {mip} needs {}", data.len(), row * h)));
        }
        self.queue().write_texture(
            wgpu::TexelCopyTextureInfo { texture: texture.raw(), mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        Ok(())
    }

    pub fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        let filter = |f: Filter| match f {
            Filter::Nearest => wgpu::FilterMode::Nearest,
            Filter::Linear => wgpu::FilterMode::Linear,
        };
        let address = match desc.address {
            AddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
            AddressMode::Repeat => wgpu::AddressMode::Repeat,
            AddressMode::Mirror => wgpu::AddressMode::MirrorRepeat,
        };
        if !(1..=16).contains(&desc.anisotropy) {
            return Err(Error::Invalid(format!("sampler '{}': anisotropy must be 1..=16", desc.label)));
        }
        let raw = self.scoped("sampler", desc.label, || {
            self.raw().create_sampler(&wgpu::SamplerDescriptor {
                label: Some(desc.label),
                address_mode_u: address,
                address_mode_v: address,
                address_mode_w: address,
                mag_filter: filter(desc.mag),
                min_filter: filter(desc.min),
                mipmap_filter: match desc.mip {
                    Filter::Nearest => wgpu::MipmapFilterMode::Nearest,
                    Filter::Linear => wgpu::MipmapFilterMode::Linear,
                },
                anisotropy_clamp: desc.anisotropy,
                ..Default::default()
            })
        })?;
        let completed = self.shared.completed.load(Ordering::Acquire);
        let mut t = self.shared.tables.lock().expect("tables poisoned");
        let slot = t.samplers.insert(raw.clone(), completed)?;
        t.mark_dirty();
        drop(t);
        Ok(Sampler { inner: Arc::new(SamplerInner { raw, slot: TableSlot { shared: Arc::downgrade(&self.shared), kind: TableKind::Samplers, slot } }) })
    }
}
