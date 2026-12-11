//! Resource handles, descriptors and access kinds (decision 0006 §2–§3).

use gpu::{BufferUsage, Format, TextureDimension, TextureUsage, TextureViewDesc};

/// A texture in this frame's graph. Valid only for the frame that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureRes(pub(crate) u32);

/// A view of part of a texture in this frame's graph ([`crate::FrameGraph::view`]): one mip of
/// a chain, one face of a cube. Valid only for the frame that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureViewRes(pub(crate) u32);

/// A frame's declared view: which texture, and which part of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ViewEntry {
    pub(crate) tex: u32,
    pub(crate) desc: TextureViewDesc,
}

/// A buffer in this frame's graph. Valid only for the frame that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferRes(pub(crate) u32);

/// A pass in this frame's graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PassId(pub(crate) u32);

/// Who executes a pass: opaque to the graph. `render-core` uses (feature index, the feature's
/// own pass number).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PassOwner(pub u32, pub u32);

/// Names a persistent or history resource across frames. Combined with a [`Scope`], so
/// per-view resources need no string formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PersistentKey(pub &'static str);

/// Whose a persistent or history resource is.
///
/// Per-view state (TAA history, exposure, depth pyramids) is `View(slot)`, so whoever owns the
/// views can invalidate or release all of one view's state at once ([`crate::Graph::invalidate_view`])
/// on a camera cut, when the view is removed or its slot reused, or every frame when nothing may
/// carry over (deterministic rendering). Anything else is `Shared(n)`, which those calls don't touch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    /// Not tied to a view; `n` distinguishes instances of one key.
    Shared(u32),
    /// Belongs to the view in this slot.
    View(u32),
}

/// A texture the graph creates (transient, persistent or history). `d2` and the builders
/// below make the common shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureInfo {
    /// Debug label.
    pub label: &'static str,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Texel format.
    pub format: Format,
    /// Mip levels, at least 1.
    pub mip_levels: u32,
    /// Shape: D2, an array, a cube, a cube array or 3D.
    pub dimension: TextureDimension,
    /// Array layers (6 per cube) or, for 3D, depth. 1 for D2.
    pub depth_or_layers: u32,
    /// Usages beyond those the declared accesses imply. Transients get the union of their
    /// accesses automatically; persistent and history textures are created before their
    /// accesses are known, so they must list every usage here.
    pub usage: TextureUsage,
}

impl TextureInfo {
    /// A single-mip 2D texture with no extra usages.
    pub fn d2(label: &'static str, width: u32, height: u32, format: Format) -> Self {
        TextureInfo { label, width, height, format, mip_levels: 1, dimension: TextureDimension::D2, depth_or_layers: 1, usage: TextureUsage::empty() }
    }

    /// The same with `mips` mip levels.
    pub fn with_mips(mut self, mips: u32) -> Self {
        self.mip_levels = mips;
        self
    }

    /// A full mip chain: down to 1×1.
    pub fn with_full_mips(mut self) -> Self {
        self.mip_levels = 32 - self.width.max(self.height).max(1).leading_zeros();
        self
    }

    /// The same as a 2D array of `layers` layers.
    pub fn array(mut self, layers: u32) -> Self {
        self.dimension = TextureDimension::D2Array;
        self.depth_or_layers = layers;
        self
    }

    /// The same as a cube (faces are `width` square; `height` is set to `width`).
    pub fn cube(mut self) -> Self {
        self.dimension = TextureDimension::Cube;
        self.height = self.width;
        self.depth_or_layers = 6;
        self
    }

    /// The same as an array of `cubes` cubes.
    pub fn cube_array(mut self, cubes: u32) -> Self {
        self.dimension = TextureDimension::CubeArray;
        self.height = self.width;
        self.depth_or_layers = 6 * cubes;
        self
    }

    /// The same as a 3D texture `depth` deep.
    pub fn volume(mut self, depth: u32) -> Self {
        self.dimension = TextureDimension::D3;
        self.depth_or_layers = depth;
        self
    }

    /// The same, with `usage` added.
    pub fn with_usage(mut self, usage: TextureUsage) -> Self {
        self.usage |= usage;
        self
    }
}

/// A buffer the graph creates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferInfo {
    /// Debug label.
    pub label: &'static str,
    /// Size in bytes (a multiple of 4).
    pub size: u64,
    /// Usages beyond those the declared accesses imply (required in full for persistent
    /// buffers, as for textures).
    pub usage: BufferUsage,
}

/// How an imported resource may be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Import {
    /// Passes may write it.
    pub writable: bool,
    /// Its contents at the start of the frame matter (so a first attachment use loads them).
    /// False for surface frames, whose contents are undefined when acquired.
    pub contents_defined: bool,
}

impl Import {
    /// Read only (a texture or buffer the host provides as input).
    pub const READ: Import = Import { writable: false, contents_defined: true };
    /// A target whose old contents don't matter: a surface frame, a host output.
    pub const TARGET: Import = Import { writable: true, contents_defined: false };
    /// Read and written, contents kept (GPU scene buffers).
    pub const READ_WRITE: Import = Import { writable: true, contents_defined: true };
}

/// How a pass uses a texture, besides as an attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureAccess {
    /// Sampled or loaded in a shader.
    Sampled,
    /// Read as a storage texture.
    StorageRead,
    /// Written (or read and written) as a storage texture.
    StorageWrite,
    /// Source of a copy.
    CopySrc,
    /// Destination of a copy.
    CopyDst,
}

/// How a pass uses a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BufferAccess {
    /// Read as a uniform buffer.
    Uniform,
    /// Read as a storage buffer.
    StorageRead,
    /// Written (or read and written) as a storage buffer.
    StorageWrite,
    /// Read as vertex data.
    Vertex,
    /// Read as index data.
    Index,
    /// Read as indirect draw or dispatch arguments.
    Indirect,
    /// Source of a copy.
    CopySrc,
    /// Destination of a copy or upload.
    CopyDst,
}

impl TextureAccess {
    pub(crate) fn writes(self) -> bool {
        matches!(self, TextureAccess::StorageWrite | TextureAccess::CopyDst)
    }
    pub(crate) fn usage(self) -> TextureUsage {
        match self {
            TextureAccess::Sampled => TextureUsage::SAMPLED,
            TextureAccess::StorageRead | TextureAccess::StorageWrite => TextureUsage::STORAGE,
            TextureAccess::CopySrc => TextureUsage::COPY_SRC,
            TextureAccess::CopyDst => TextureUsage::COPY_DST,
        }
    }
}

impl BufferAccess {
    pub(crate) fn writes(self) -> bool {
        matches!(self, BufferAccess::StorageWrite | BufferAccess::CopyDst)
    }
    pub(crate) fn usage(self) -> BufferUsage {
        match self {
            BufferAccess::Uniform => BufferUsage::UNIFORM,
            BufferAccess::StorageRead | BufferAccess::StorageWrite => BufferUsage::STORAGE,
            BufferAccess::Vertex => BufferUsage::VERTEX,
            BufferAccess::Index => BufferUsage::INDEX,
            BufferAccess::Indirect => BufferUsage::INDIRECT,
            BufferAccess::CopySrc => BufferUsage::COPY_SRC,
            BufferAccess::CopyDst => BufferUsage::COPY_DST,
        }
    }
}

/// What an attachment should start with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Attach<T> {
    /// Clear to this value.
    Clear(T),
    /// Keep what is there if anything meaningful is (written earlier this frame, imported with
    /// defined contents, persistent); otherwise clear to zero. The graph decides (0006 §4).
    Keep,
}

/// Where a resource comes from (decision 0006 §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    Transient,
    Imported(Import),
    Persistent(u32),
    HistoryPrev(u32),
    HistoryNext(u32),
}

impl Origin {
    /// Contents at the start of the frame matter.
    pub(crate) fn defined_at_start(self) -> bool {
        match self {
            Origin::Transient | Origin::HistoryNext(_) => false,
            Origin::Imported(i) => i.contents_defined,
            Origin::Persistent(_) | Origin::HistoryPrev(_) => true,
        }
    }
    /// Contents at the end of the frame matter (someone outside this frame reads them).
    pub(crate) fn outlives_frame(self) -> bool {
        match self {
            Origin::Transient | Origin::HistoryPrev(_) => false,
            Origin::Imported(i) => i.writable,
            Origin::Persistent(_) | Origin::HistoryNext(_) => true,
        }
    }
    pub(crate) fn writable(self) -> bool {
        match self {
            Origin::Imported(i) => i.writable,
            Origin::HistoryPrev(_) => false,
            _ => true,
        }
    }
}
