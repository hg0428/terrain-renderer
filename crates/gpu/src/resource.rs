use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};


use crate::device::{Device, Shared};
use crate::error::{Error, Result};
use crate::format::{Format, SampleKind};
use crate::memory::{self, MemoryLease, MemoryPool};
use crate::tables::{SamplerId, TextureId};

bitflags::bitflags! {
    /// What a buffer may be used for. Using a buffer in a way its usage does not allow is a wgpu
    /// validation error (or `Error::Invalid` where `gpu` checks first, as in binding sets).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct BufferUsage: u32 {
        /// Vertex buffer (`RenderPass::set_vertex_buffer`).
        const VERTEX = 1 << 0;
        /// Index buffer (`RenderPass::set_index_buffer`).
        const INDEX = 1 << 1;
        /// `BindingKind::Uniform`.
        const UNIFORM = 1 << 2;
        /// `BindingKind::Storage`.
        const STORAGE = 1 << 3;
        /// Indirect draw and dispatch arguments.
        const INDIRECT = 1 << 4;
        /// Source of copies (`Encoder::copy_buffer`, `Device::read_buffer`).
        const COPY_SRC = 1 << 5;
        /// Destination of copies and writes (`Device::write_buffer`, `Encoder::upload`).
        const COPY_DST = 1 << 6;
        /// CPU-readable after a copy (readback). Only combinable with `COPY_DST`.
        const MAP_READ = 1 << 7;
        /// Vertex or index data a bottom-level acceleration structure is built from
        /// (`Encoder::build_blas`). Needs `Features::RAY_QUERY`.
        const BLAS_INPUT = 1 << 8;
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
            (BufferUsage::BLAS_INPUT, wgpu::BufferUsages::BLAS_INPUT),
        ] {
            if self.contains(ours) {
                u |= w;
            }
        }
        u
    }
}

/// Describes a buffer for `Device::create_buffer`.
#[derive(Clone, Debug)]
pub struct BufferDesc<'a> {
    /// Debug label; also names the buffer in error messages.
    pub label: &'a str,
    /// Size in bytes. Ignored by `Device::create_buffer_init`, which sizes from its contents.
    pub size: u64,
    /// What the buffer may be used for.
    pub usage: BufferUsage,
    /// The memory pool its bytes are counted (and budgeted) in.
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
    pub(crate) uid: u64,
    _lease: MemoryLease,
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer").field("size", &self.inner.size).field("usage", &self.inner.usage).finish_non_exhaustive()
    }
}

impl Buffer {
    /// Whether these handles refer to the same buffer.
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.inner.size
    }
    /// A number no other buffer of this process has, never reused: tells two handles to the
    /// same buffer from handles to different ones (clones share it).
    pub fn uid(&self) -> u64 {
        self.inner.uid
    }
    /// The usage it was created with.
    pub fn usage(&self) -> BufferUsage {
        self.inner.usage
    }
    pub(crate) fn raw(&self) -> &wgpu::Buffer {
        &self.inner.raw
    }
}

bitflags::bitflags! {
    /// What a texture may be used for.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct TextureUsage: u32 {
        /// Readable from shaders. 2D textures of filterable float formats also get a slot in
        /// the bindless table (`Texture::id`).
        const SAMPLED = 1 << 0;
        /// `BindingKind::StorageTexture`.
        const STORAGE = 1 << 1;
        /// Colour or depth attachment of a render pass.
        const RENDER_TARGET = 1 << 2;
        /// Source of copies (`Encoder::copy_texture_to_buffer`, `Device::read_texture_rgba8`).
        const COPY_SRC = 1 << 3;
        /// Destination of copies and writes (`Device::write_texture`).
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

    pub(crate) fn from_wgpu(w: wgpu::TextureUsages) -> TextureUsage {
        let mut u = TextureUsage::empty();
        for (ours, theirs) in [
            (TextureUsage::SAMPLED, wgpu::TextureUsages::TEXTURE_BINDING),
            (TextureUsage::STORAGE, wgpu::TextureUsages::STORAGE_BINDING),
            (TextureUsage::RENDER_TARGET, wgpu::TextureUsages::RENDER_ATTACHMENT),
            (TextureUsage::COPY_SRC, wgpu::TextureUsages::COPY_SRC),
            (TextureUsage::COPY_DST, wgpu::TextureUsages::COPY_DST),
        ] {
            if w.contains(theirs) {
                u |= ours;
            }
        }
        u
    }
}

/// Shape of a texture and of its default view. Maps to the WGSL texture type's suffix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    /// `texture_2d`. The only dimension the bindless table holds.
    D2,
    /// `texture_2d_array`, with `depth_or_layers` layers.
    D2Array,
    /// `texture_cube`: a 2D array of 6 square layers.
    Cube,
    /// `texture_cube_array`: a 2D array of square layers, 6 per cube (`depth_or_layers` is
    /// 6 × the cube count). Every backend `gpu` runs on has them: the bindless features it
    /// requires exist only on full-featured backends, where cube arrays are core.
    CubeArray,
    /// `texture_3d`, `depth_or_layers` deep.
    D3,
}

impl TextureDimension {
    pub(crate) fn to_wgpu_view(self) -> wgpu::TextureViewDimension {
        match self {
            TextureDimension::D2 => wgpu::TextureViewDimension::D2,
            TextureDimension::D2Array => wgpu::TextureViewDimension::D2Array,
            TextureDimension::Cube => wgpu::TextureViewDimension::Cube,
            TextureDimension::CubeArray => wgpu::TextureViewDimension::CubeArray,
            TextureDimension::D3 => wgpu::TextureViewDimension::D3,
        }
    }
}

/// Which part of a texture a view shows, and as what: for writing one mip of a chain, one
/// face of a cube, or reading a cube array's faces as a 2D array. `Texture::create_view`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureViewDesc {
    /// The view's dimension: the WGSL type it binds as.
    pub dimension: TextureDimension,
    /// First mip level.
    pub base_mip: u32,
    /// Mip levels, or `None` for the rest of the chain.
    pub mip_count: Option<u32>,
    /// First array layer (or cube face: layer = 6 × cube + face, faces +x −x +y −y +z −z).
    pub base_layer: u32,
    /// Array layers, or `None` for the rest.
    pub layer_count: Option<u32>,
}

impl TextureViewDesc {
    /// Every mip and layer, as `dimension`.
    pub fn whole(dimension: TextureDimension) -> Self {
        TextureViewDesc { dimension, base_mip: 0, mip_count: None, base_layer: 0, layer_count: None }
    }
    /// One mip of a 2D texture (a storage target or render target in a mip chain).
    pub fn mip(mip: u32) -> Self {
        TextureViewDesc { dimension: TextureDimension::D2, base_mip: mip, mip_count: Some(1), base_layer: 0, layer_count: Some(1) }
    }
    /// One mip of one layer (a cube face), as 2D: a render target.
    pub fn layer_mip(layer: u32, mip: u32) -> Self {
        TextureViewDesc { dimension: TextureDimension::D2, base_mip: mip, mip_count: Some(1), base_layer: layer, layer_count: Some(1) }
    }
    /// One mip of a range of layers, as a 2D array: a storage target covering every face of
    /// a cube (or cube array) at one mip.
    pub fn layers_mip(base_layer: u32, layers: u32, mip: u32) -> Self {
        TextureViewDesc { dimension: TextureDimension::D2Array, base_mip: mip, mip_count: Some(1), base_layer, layer_count: Some(layers) }
    }
    /// The same view, starting at array layer `layer` (one layer for D2).
    pub fn with_layer(mut self, layer: u32) -> Self {
        self.base_layer = layer;
        self
    }
    /// A range of mips of the whole texture, as `dimension` (sampling one level of a chain
    /// while another is written).
    pub fn mips(dimension: TextureDimension, base_mip: u32, count: u32) -> Self {
        TextureViewDesc { dimension, base_mip, mip_count: Some(count), base_layer: 0, layer_count: None }
    }
}

static TEXTURE_UIDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static BUFFER_UIDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Describes a texture for `Device::create_texture`. Zero sizes or mip counts are `Error::Invalid`.
#[derive(Clone, Debug)]
pub struct TextureDesc<'a> {
    /// Debug label; also names the texture in error messages.
    pub label: &'a str,
    /// Width of mip 0, in texels.
    pub width: u32,
    /// Height of mip 0, in texels.
    pub height: u32,
    /// Array layers (D2Array, Cube: 6) or depth (D3). 1 for D2.
    pub depth_or_layers: u32,
    /// Mip levels, at least 1. Each level halves the size (rounding down, at least 1 texel).
    pub mip_levels: u32,
    /// Shape of the texture and its default view.
    pub dimension: TextureDimension,
    /// Texel format.
    pub format: Format,
    /// What the texture may be used for.
    pub usage: TextureUsage,
    /// The memory pool its bytes are counted (and budgeted) in.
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

/// A view of a texture: what render passes and binding sets take. Cheap to clone.
#[derive(Clone)]
pub struct TextureView {
    pub(crate) raw: wgpu::TextureView,
    pub(crate) format: Format,
    pub(crate) size: (u32, u32),
    pub(crate) dimension: TextureDimension,
    pub(crate) mips: u32,
    /// The texture's table slot and memory lease. Views share them with the texture, so they are
    /// released when the last handle (texture or view) drops, which is when the GPU memory goes.
    pub(crate) _owner: Option<Arc<TextureOwner>>,
}

/// What a `gpu`-created texture owns besides its wgpu objects.
pub(crate) struct TextureOwner {
    pub(crate) id: Option<TableSlot>,
    _lease: Option<MemoryLease>,
}

impl std::fmt::Debug for TextureView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextureView").field("format", &self.format).field("size", &self.size).finish_non_exhaustive()
    }
}

impl TextureView {
    /// The texture's format.
    pub fn format(&self) -> Format {
        self.format
    }
    /// Width and height of the view's first mip, in texels.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }
    /// The dimension the view binds as.
    pub fn dimension(&self) -> TextureDimension {
        self.dimension
    }
    /// Mip levels the view covers.
    pub fn mip_count(&self) -> u32 {
        self.mips
    }
    /// Whether `self` and `other` are the same view object (clones of one view are).
    pub fn same(&self, other: &TextureView) -> bool {
        self.raw == other.raw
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
    pub(crate) depth_or_layers: u32,
    pub(crate) dimension: TextureDimension,
    pub(crate) uid: u64,
    pub(crate) usage: TextureUsage,
    pub(crate) owner: Option<Arc<TextureOwner>>,
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("format", &self.inner.format)
            .field("size", &(self.inner.width, self.inner.height))
            .field("mip_levels", &self.inner.mip_levels)
            .field("id", &self.id())
            .finish_non_exhaustive()
    }
}

impl Texture {
    /// Whether `self` and `other` are the same texture (handles are shared references).
    pub fn same(&self, other: &Texture) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// The texture's slot in the bindless 2D table, if it has one: 2D, `SAMPLED`, filterable
    /// float, and neither `RENDER_TARGET` nor `STORAGE` (decision 0003 §5).
    pub fn id(&self) -> Option<TextureId> {
        self.inner.owner.as_ref().and_then(|o| o.id.as_ref()).map(|s| TextureId(s.slot))
    }
    /// The default view: every mip and layer, with the texture's dimension.
    pub fn view(&self) -> &TextureView {
        &self.inner.view
    }
    /// The texture's format.
    pub fn format(&self) -> Format {
        self.inner.format
    }
    /// Width and height of mip 0, in texels.
    pub fn size(&self) -> (u32, u32) {
        (self.inner.width, self.inner.height)
    }
    /// Number of mip levels.
    pub fn mip_levels(&self) -> u32 {
        self.inner.mip_levels
    }
    /// What the texture was created to be used for.
    pub fn usage(&self) -> TextureUsage {
        self.inner.usage
    }
    /// Array layers (6 per cube) or, for D3, depth.
    pub fn depth_or_layers(&self) -> u32 {
        self.inner.depth_or_layers
    }
    /// The texture's dimension (that of its default view).
    pub fn dimension(&self) -> TextureDimension {
        self.inner.dimension
    }
    /// A number no other texture made in this process has, for caches keyed by texture: unlike
    /// an address, it is never reused after the texture is freed.
    pub fn uid(&self) -> u64 {
        self.inner.uid
    }
    pub(crate) fn raw(&self) -> &wgpu::Texture {
        &self.inner.raw
    }

    /// A view of part of the texture (`TextureViewDesc`). It keeps the texture alive. A range
    /// past the texture's mips or layers, or a dimension the range can't have (D2 of several
    /// layers, a cube of other than 6, a cube array of other than a multiple of 6, D3 of a
    /// non-3D texture or the reverse), is `Error::Invalid`. Views allocate: cache them (the
    /// render graph does).
    pub fn create_view(&self, desc: &TextureViewDesc) -> Result<TextureView> {
        let i = &self.inner;
        let layers_total = if i.dimension == TextureDimension::D3 { 1 } else { i.depth_or_layers };
        let mips = desc.mip_count.unwrap_or(i.mip_levels.saturating_sub(desc.base_mip));
        let layers = desc.layer_count.unwrap_or(layers_total.saturating_sub(desc.base_layer));
        let bad = |why: String| Err(Error::Invalid(format!("texture view of {:?} ({}×{}, {} mips, {} layers): {why}", i.dimension, i.width, i.height, i.mip_levels, layers_total)));
        if mips == 0 || desc.base_mip + mips > i.mip_levels {
            return bad(format!("mips {}..{} out of range", desc.base_mip, desc.base_mip + mips));
        }
        if layers == 0 || desc.base_layer + layers > layers_total {
            return bad(format!("layers {}..{} out of range", desc.base_layer, desc.base_layer + layers));
        }
        let fits = match desc.dimension {
            TextureDimension::D2 => i.dimension != TextureDimension::D3 && layers == 1,
            TextureDimension::D2Array => i.dimension != TextureDimension::D3,
            TextureDimension::Cube => i.dimension != TextureDimension::D3 && layers == 6 && i.width == i.height,
            TextureDimension::CubeArray => i.dimension != TextureDimension::D3 && layers.is_multiple_of(6) && i.width == i.height,
            TextureDimension::D3 => i.dimension == TextureDimension::D3,
        };
        if !fits {
            return bad(format!("{:?} can't show {layers} layer(s) of it", desc.dimension));
        }
        let raw = i.raw.create_view(&wgpu::TextureViewDescriptor {
            label: None,
            dimension: Some(desc.dimension.to_wgpu_view()),
            base_mip_level: desc.base_mip,
            mip_level_count: Some(mips),
            base_array_layer: desc.base_layer,
            array_layer_count: Some(layers),
            ..Default::default()
        });
        let size = ((i.width >> desc.base_mip).max(1), (i.height >> desc.base_mip).max(1));
        Ok(TextureView { raw, format: i.format, size, dimension: desc.dimension, mips, _owner: i.owner.clone() })
    }

    /// Wraps a texture `gpu` didn't create (surface frames, interop): untracked, no table slot.
    pub(crate) fn wrap(raw: wgpu::Texture, format: Format) -> Texture {
        let dimension = match (raw.dimension(), raw.depth_or_array_layers()) {
            (wgpu::TextureDimension::D3, _) => TextureDimension::D3,
            (_, 1) => TextureDimension::D2,
            _ => TextureDimension::D2Array,
        };
        let raw_view = raw.create_view(&wgpu::TextureViewDescriptor { dimension: Some(dimension.to_wgpu_view()), ..Default::default() });
        let view = TextureView { raw: raw_view, format, size: (raw.width(), raw.height()), dimension, mips: raw.mip_level_count(), _owner: None };
        Texture {
            inner: Arc::new(TextureInner {
                width: raw.width(),
                height: raw.height(),
                mip_levels: raw.mip_level_count(),
                depth_or_layers: raw.depth_or_array_layers(),
                dimension,
                uid: TEXTURE_UIDS.fetch_add(1, Ordering::Relaxed),
                usage: TextureUsage::from_wgpu(raw.usage()),
                raw,
                view,
                format,
                owner: None,
            }),
        }
    }
}

/// Texel filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// The nearest texel (or mip level).
    Nearest,
    /// Linear blend of neighbouring texels (or mip levels).
    Linear,
}

/// What a sampler does with coordinates outside 0..=1. One mode for all three axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressMode {
    /// Clamp to the edge texel.
    Clamp,
    /// Tile.
    Repeat,
    /// Tile, mirroring every other repeat.
    Mirror,
}

/// Describes a sampler for `Device::create_sampler`. The default is trilinear, clamped, no
/// anisotropy.
#[derive(Clone, Debug)]
pub struct SamplerDesc<'a> {
    /// Debug label; also names the sampler in error messages.
    pub label: &'a str,
    /// Filter when magnifying.
    pub mag: Filter,
    /// Filter when minifying.
    pub min: Filter,
    /// Filter between mip levels.
    pub mip: Filter,
    /// Address mode for u, v and w.
    pub address: AddressMode,
    /// 1 = off; up to 16. Above 1, all three filters must be `Linear` (else `Error::Creation`).
    pub anisotropy: u16,
}

impl Default for SamplerDesc<'_> {
    fn default() -> Self {
        Self { label: "sampler", mag: Filter::Linear, min: Filter::Linear, mip: Filter::Linear, address: AddressMode::Clamp, anisotropy: 1 }
    }
}

/// A sampler. Always has a slot in the sampler table. Cheap to clone; the slot is freed when
/// the last clone drops (and reused only after in-flight submissions complete).
#[derive(Clone)]
pub struct Sampler {
    pub(crate) inner: Arc<SamplerInner>,
}

impl std::fmt::Debug for Sampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sampler").field("id", &self.id()).finish_non_exhaustive()
    }
}

pub(crate) struct SamplerInner {
    pub(crate) raw: wgpu::Sampler,
    slot: TableSlot,
}

impl Sampler {
    /// The sampler's slot in the sampler table, for the prelude's `smp` arguments.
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
        let mut t = crate::sync::lock(&shared.tables);
        match self.kind {
            TableKind::Textures2d => t.textures.remove(self.slot, submitted),
            TableKind::Samplers => t.samplers.remove(self.slot, submitted),
        }
        t.mark_dirty();
    }
}

impl Device {
    /// Creates a buffer of `desc.size` bytes. Its contents start zeroed. Fails with
    /// `Error::Invalid` if `MAP_READ` is combined with anything but `COPY_DST`,
    /// `Error::OverBudget` if the pool's budget would be exceeded, `Error::Creation` if wgpu
    /// rejects it (e.g. over `Limits::max_buffer_size`), or `Error::DeviceLost`.
    pub fn create_buffer(&self, desc: &BufferDesc) -> Result<Buffer> {
        self.create_buffer_inner(desc, None)
    }

    /// Creates a buffer filled with `contents` (its size is `contents.len()` rounded up to 4, and
    /// at least 4).
    /// `desc.size` is ignored. Fails as `create_buffer` does.
    pub fn create_buffer_init(&self, desc: &BufferDesc, contents: &[u8]) -> Result<Buffer> {
        self.create_buffer_inner(desc, Some(contents))
    }

    fn create_buffer_inner(&self, desc: &BufferDesc, contents: Option<&[u8]>) -> Result<Buffer> {
        if desc.usage.contains(BufferUsage::MAP_READ) && !(BufferUsage::MAP_READ | BufferUsage::COPY_DST).contains(desc.usage) {
            return Err(Error::Invalid(format!("buffer '{}': MAP_READ combines only with COPY_DST", desc.label)));
        }
        let size = match contents {
            Some(c) => (c.len() as u64).div_ceil(4).max(1) * 4,
            None => desc.size,
        };
        let lease = memory::reserve(&self.shared.memory, desc.pool, size)?;
        let raw = self.scoped("buffer", desc.label, || match contents {
            Some(c) => init_buffer(self.raw(), desc.label, desc.usage.to_wgpu(), c),
            None => Some(self.raw().create_buffer(&wgpu::BufferDescriptor {
                label: Some(desc.label),
                size,
                usage: desc.usage.to_wgpu(),
                mapped_at_creation: false,
            })),
        })?
        .ok_or_else(|| Error::DeviceLost(format!("buffer '{}' couldn't be mapped for its initial contents", desc.label)))?;
        Ok(Buffer { inner: Arc::new(BufferInner { raw, size, usage: desc.usage, uid: BUFFER_UIDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed), _lease: lease }) })
    }

    /// Writes `data` into `buffer` at `offset`, before the next submission's commands.
    /// `buffer` needs `COPY_DST`, and `offset` and `data.len()` must be multiples of 4; a
    /// violation is not returned here but reported by `take_errors` (wgpu validation).
    pub fn write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) {
        self.queue().write_buffer(buffer.raw(), offset, data);
    }

    /// Creates a texture and its default view. A `D2`, `SAMPLED` texture with a filterable float
    /// format also gets a bindless table slot (`Texture::id`). Fails with `Error::Invalid` (zero
    /// size or mip count), `Error::OverBudget`, `Error::TableFull`, `Error::Creation` (wgpu
    /// rejected it, e.g. too large or a usage the format lacks), or `Error::DeviceLost`.
    pub fn create_texture(&self, desc: &TextureDesc) -> Result<Texture> {
        if desc.width == 0 || desc.height == 0 || desc.depth_or_layers == 0 || desc.mip_levels == 0 {
            return Err(Error::Invalid(format!("texture '{}': zero size or mip count", desc.label)));
        }
        let lease = memory::reserve(&self.shared.memory, desc.pool, desc.byte_size())?;
        let cube = matches!(desc.dimension, TextureDimension::Cube | TextureDimension::CubeArray);
        if cube && (desc.width != desc.height || !desc.depth_or_layers.is_multiple_of(6) || (desc.dimension == TextureDimension::Cube && desc.depth_or_layers != 6)) {
            return Err(Error::Invalid(format!("texture '{}': a cube needs square faces and 6 layers per cube", desc.label)));
        }
        if desc.dimension == TextureDimension::D2 && desc.depth_or_layers != 1 {
            return Err(Error::Invalid(format!("texture '{}': D2 has one layer (use D2Array)", desc.label)));
        }
        let dimension = if desc.dimension == TextureDimension::D3 { wgpu::TextureDimension::D3 } else { wgpu::TextureDimension::D2 };
        let view_dimension = desc.dimension.to_wgpu_view();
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
        let raw_view = raw.create_view(&wgpu::TextureViewDescriptor { dimension: Some(view_dimension), ..Default::default() });
        // Textures the GPU writes are never in the table: the table is bound to every pass, and
        // a texture can't be read through a bound group and written as an attachment or storage
        // texture in the same pass (wgpu's usage scopes). They are bound through pass sets
        // (decision 0003 §5).
        let in_table = desc.dimension == TextureDimension::D2
            && desc.usage.contains(TextureUsage::SAMPLED)
            && !desc.usage.intersects(TextureUsage::RENDER_TARGET | TextureUsage::STORAGE)
            && desc.format.sample_kind() == SampleKind::Float { filterable: true };
        let id = if in_table {
            let completed = self.shared.completed.load(Ordering::Acquire);
            let mut t = crate::sync::lock(&self.shared.tables);
            let slot = t.textures.insert(raw_view.clone(), completed)?;
            t.mark_dirty();
            Some(TableSlot { shared: Arc::downgrade(&self.shared), kind: TableKind::Textures2d, slot })
        } else {
            None
        };
        let owner = Arc::new(TextureOwner { id, _lease: Some(lease) });
        let view = TextureView { raw: raw_view, format: desc.format, size: (desc.width, desc.height), dimension: desc.dimension, mips: desc.mip_levels, _owner: Some(owner.clone()) };
        Ok(Texture {
            inner: Arc::new(TextureInner {
                raw,
                view,
                format: desc.format,
                width: desc.width,
                height: desc.height,
                mip_levels: desc.mip_levels,
                depth_or_layers: desc.depth_or_layers,
                dimension: desc.dimension,
                uid: TEXTURE_UIDS.fetch_add(1, Ordering::Relaxed),
                usage: desc.usage,
                owner: Some(owner),
            }),
        })
    }

    /// Uploads one mip level of a 2D texture (layer 0). `data` is tightly packed rows.
    /// The texture needs `COPY_DST`. A wrong data length or a `mip` past the texture's levels is
    /// `Error::Invalid`; a missing usage is reported by `take_errors` (wgpu validation).
    pub fn write_texture(&self, texture: &Texture, mip: u32, data: &[u8]) -> Result<()> {
        self.write_texture_layers(texture, mip, 0, data)
    }

    /// Uploads one mip level of consecutive layers (cube faces, array layers or, for D3, depth
    /// slices) starting at `base_layer`: `data` is tightly packed rows, layer after layer, and
    /// its length says how many layers. Errors as `write_texture`, plus layers out of range.
    pub fn write_texture_layers(&self, texture: &Texture, mip: u32, base_layer: u32, data: &[u8]) -> Result<()> {
        let i = &texture.inner;
        if mip >= i.mip_levels {
            return Err(Error::Invalid(format!("write_texture: mip {mip} of a texture with {} levels", i.mip_levels)));
        }
        let w = (i.width >> mip).max(1);
        let h = (i.height >> mip).max(1);
        let layers_total = if i.dimension == TextureDimension::D3 { (i.depth_or_layers >> mip).max(1) } else { i.depth_or_layers };
        let row = w * texture.format().bytes_per_texel();
        let image = row as u64 * h as u64;
        if data.is_empty() || !(data.len() as u64).is_multiple_of(image) {
            return Err(Error::Invalid(format!("write_texture: {} bytes given, mip {mip} needs a multiple of {image}", data.len())));
        }
        let layers = (data.len() as u64 / image) as u32;
        if base_layer + layers > layers_total {
            return Err(Error::Invalid(format!("write_texture: layers {base_layer}..{} of {layers_total}", base_layer + layers)));
        }
        self.queue().write_texture(
            wgpu::TexelCopyTextureInfo { texture: texture.raw(), mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: base_layer }, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
        );
        Ok(())
    }

    /// Creates a sampler and puts it in the sampler table. Fails with `Error::Invalid`
    /// (anisotropy outside 1..=16), `Error::Creation`, `Error::TableFull` or `Error::DeviceLost`.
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
        let mut t = crate::sync::lock(&self.shared.tables);
        let slot = t.samplers.insert(raw.clone(), completed)?;
        t.mark_dirty();
        drop(t);
        Ok(Sampler { inner: Arc::new(SamplerInner { raw, slot: TableSlot { shared: Arc::downgrade(&self.shared), kind: TableKind::Samplers, slot } }) })
    }
}

/// A depth-comparison sampler (`sampler_comparison` in WGSL), for shadow maps. Bound through a
/// pass set ([`crate::BindingKind::ComparisonSampler`]), not the sampler table, which holds
/// only ordinary samplers. Cheap to clone.
#[derive(Clone)]
pub struct ComparisonSampler {
    pub(crate) raw: wgpu::Sampler,
}

impl std::fmt::Debug for ComparisonSampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComparisonSampler").finish_non_exhaustive()
    }
}

impl Device {
    /// A comparison sampler: a sample passes where `reference <compare> stored` holds (with
    /// reversed-Z shadow maps, `Compare::GreaterEqual`). `Filter::Linear` gives hardware 2×2
    /// percentage-closer filtering. Anisotropy is ignored.
    pub fn create_comparison_sampler(&self, desc: &SamplerDesc, compare: crate::Compare) -> Result<ComparisonSampler> {
        let filter = |f: Filter| match f {
            Filter::Nearest => wgpu::FilterMode::Nearest,
            Filter::Linear => wgpu::FilterMode::Linear,
        };
        let address = match desc.address {
            AddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
            AddressMode::Repeat => wgpu::AddressMode::Repeat,
            AddressMode::Mirror => wgpu::AddressMode::MirrorRepeat,
        };
        let raw = self.scoped("comparison sampler", desc.label, || {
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
                compare: Some(crate::pipeline::compare(compare)),
                ..Default::default()
            })
        })?;
        Ok(ComparisonSampler { raw })
    }
}

/// Creates a buffer holding `contents` (zero-padded to a multiple of 4 bytes). Like wgpu's
/// `create_buffer_init`, but returns `None` instead of panicking when the mapping fails, which
/// happens when the device is lost.
pub(crate) fn init_buffer(device: &wgpu::Device, label: &str, usage: wgpu::BufferUsages, contents: &[u8]) -> Option<wgpu::Buffer> {
    let size = (contents.len() as u64).div_ceil(4).max(1) * 4;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: true });
    {
        // Buffers mapped at creation start zeroed (WebGPU), so only the contents are copied.
        buffer.get_mapped_range_mut(..).ok()?.slice(..contents.len()).copy_from_slice(contents);
    }
    buffer.unmap();
    Some(buffer)
}
