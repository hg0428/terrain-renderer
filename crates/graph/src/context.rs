//! What a pass sees while it records (decision 0006 §1).

use gpu::{
    Binding, BindingKind, BindingLayout, BindingSet, Buffer, ComputePass, Device, Encoder,
    RenderPass, StorageAccess, Texture, TextureView,
};

use crate::blackboard::Blackboard;
use crate::error::PassError;
use crate::graph::{Access, How, Res, WHOLE};
use crate::resource::{BufferAccess, BufferRes, PassOwner, TextureAccess, TextureRes, TextureViewRes, ViewEntry};

/// A graph resource used to fill one entry of a pass binding layout.
#[derive(Clone, Copy, Debug)]
pub enum PassBinding {
    /// The whole buffer as a uniform or storage binding.
    Buffer(BufferRes),
    /// The default view of a sampled texture.
    SampledTexture(TextureRes),
    /// The default view of a storage texture (one mip). Declared `StorageRead` for a read-only
    /// binding, `StorageWrite` otherwise.
    StorageTexture(TextureRes),
    /// A view of part of a texture, sampled ([`crate::PassBuilder::sample_view`]).
    SampledView(TextureViewRes),
    /// A view of one mip of a texture as a storage texture (declared as for `StorageTexture`).
    StorageView(TextureViewRes),
}

pub(crate) struct PassBindings {
    pub(crate) frame: u64,
    pub(crate) entries: Vec<CachedSet>,
}

pub(crate) struct CachedSet {
    pub(crate) last_frame: u64,
    layout: BindingLayout,
    resources: Vec<BoundResource>,
    set: BindingSet,
}

enum BoundResource {
    Buffer(Buffer),
    Texture(Texture),
    View(TextureView),
}

#[derive(Clone, Copy)]
enum Resolved<'a> {
    Buffer(&'a Buffer),
    Texture(&'a Texture),
    View(&'a TextureView),
}

impl<'a> Resolved<'a> {
    fn matches(self, other: &BoundResource) -> bool {
        match (self, other) {
            (Self::Buffer(a), BoundResource::Buffer(b)) => a.same(b),
            (Self::Texture(a), BoundResource::Texture(b)) => a.same(b),
            // Views come from the graph's cache, so the same part of the same texture is the
            // same view object from frame to frame.
            (Self::View(a), BoundResource::View(b)) => a.same(b),
            _ => false,
        }
    }

    fn binding(self) -> Binding<'a> {
        match self {
            Self::Buffer(buffer) => Binding::Buffer(buffer),
            Self::Texture(texture) => Binding::Texture(texture.view()),
            Self::View(view) => Binding::Texture(view),
        }
    }

    fn owned(self) -> BoundResource {
        match self {
            Self::Buffer(buffer) => BoundResource::Buffer(buffer.clone()),
            Self::Texture(texture) => BoundResource::Texture(texture.clone()),
            Self::View(view) => BoundResource::View(view.clone()),
        }
    }
}

/// Records passes for the graph. Implemented once by whoever owns the passes (in `render-core`,
/// the renderer, which forwards to its features); the graph calls it for every live pass, in
/// declaration order. `&self` and `Sync`, so recording can later be split across threads.
pub trait PassRunner: Sync {
    /// Records the pass `owner` declared, through `ctx`.
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> Result<(), PassError>;
}

pub(crate) enum PassTarget<'a, 'e> {
    Render(&'a mut RenderPass<'e>),
    Compute(&'a mut ComputePass<'e>),
    Transfer(&'a mut Encoder),
}

/// One pass's recording context: the open render or compute pass (or the encoder, for transfer
/// passes) and the physical resources behind the pass's declared accesses.
pub struct PassContext<'a, 'e> {
    name: &'static str,
    owner: PassOwner,
    target: PassTarget<'a, 'e>,
    accesses: &'a [Access],
    textures: &'a [Option<Texture>],
    buffers: &'a [Option<Buffer>],
    views: &'a [Option<TextureView>],
    view_entries: &'a [ViewEntry],
    board: &'a Blackboard,
    device: &'a Device,
    bindings: &'a mut PassBindings,
}

impl std::fmt::Debug for PassContext<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PassContext")
            .field("name", &self.name)
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}

/// A pass asked for something it can't have: an undeclared resource, or the wrong kind of pass.
#[derive(Debug)]
pub struct AccessError(pub String);

impl std::fmt::Display for AccessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AccessError {}

impl<'a, 'e> PassContext<'a, 'e> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        name: &'static str,
        owner: PassOwner,
        target: PassTarget<'a, 'e>,
        accesses: &'a [Access],
        textures: &'a [Option<Texture>],
        buffers: &'a [Option<Buffer>],
        views: &'a [Option<TextureView>],
        view_entries: &'a [ViewEntry],
        board: &'a Blackboard,
        device: &'a Device,
        bindings: &'a mut PassBindings,
    ) -> Self {
        PassContext {
            name,
            owner,
            target,
            accesses,
            textures,
            buffers,
            views,
            view_entries,
            board,
            device,
            bindings,
        }
    }

    /// This frame's blackboard, as the frame's features left it: how a pass finds the
    /// resources its feature declared while building the frame.
    pub fn board(&self) -> &'a Blackboard {
        self.board
    }

    /// The pass's name.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The pass's owner, as declared.
    pub fn owner(&self) -> PassOwner {
        self.owner
    }

    /// The texture behind `res`. An error if this pass didn't declare an access to it.
    pub fn texture(&self, res: TextureRes) -> Result<&'a Texture, AccessError> {
        if !self.accesses.iter().any(|a| a.res == Res::Texture(res.0)) {
            return Err(AccessError(format!(
                "pass '{}' uses a texture it didn't declare",
                self.name
            )));
        }
        self.textures
            .get(res.0 as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| AccessError(format!("pass '{}': texture not resolved", self.name)))
    }

    /// The view behind `res`. An error if this pass didn't declare an access through it.
    pub fn view(&self, res: TextureViewRes) -> Result<&'a TextureView, AccessError> {
        if !self.accesses.iter().any(|a| a.view == res.0) {
            return Err(AccessError(format!("pass '{}' uses a texture view it didn't declare", self.name)));
        }
        self.views
            .get(res.0 as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| AccessError(format!("pass '{}': texture view not resolved", self.name)))
    }

    /// Fill a binding layout from the resources declared by this pass, in binding order.
    /// The graph caches the set by physical resources and layout and drops unused sets after
    /// recording. This avoids recreating sets every frame and rebinds automatically on resize.
    pub fn binding_set<const N: usize>(
        &mut self,
        layout: &BindingLayout,
        resources: [PassBinding; N],
    ) -> Result<BindingSet, PassError> {
        if layout.kinds().len() != N {
            return Err(AccessError(format!(
                "pass '{}': expected {} bindings for '{}', got {N}",
                self.name,
                layout.kinds().len(),
                layout.label()
            ))
            .into());
        }
        let mut resolved = [None; N];
        for (i, (resource, kind)) in resources.into_iter().zip(layout.kinds()).enumerate() {
            resolved[i] = Some(self.resolve_binding(resource, *kind)?);
        }
        let bindings = &mut self.bindings;
        if let Some(entry) = bindings.entries.iter_mut().find(|entry| {
            entry.layout.same(layout)
                && resolved
                    .iter()
                    .flatten()
                    .zip(&entry.resources)
                    .all(|(a, b)| a.matches(b))
        }) {
            entry.last_frame = bindings.frame;
            return Ok(entry.set.clone());
        }
        let inputs: Vec<_> = resolved.iter().flatten().map(|r| r.binding()).collect();
        let set = self.device.create_binding_set(layout, &inputs)?;
        let resources = resolved.iter().flatten().map(|r| r.owned()).collect();
        bindings.entries.push(CachedSet {
            last_frame: bindings.frame,
            layout: layout.clone(),
            resources,
            set: set.clone(),
        });
        Ok(set)
    }

    fn resolve_binding(
        &self,
        input: PassBinding,
        kind: BindingKind,
    ) -> Result<Resolved<'a>, AccessError> {
        let storage = |access: StorageAccess| match access {
            StorageAccess::ReadOnly => TextureAccess::StorageRead,
            _ => TextureAccess::StorageWrite,
        };
        let view_tex = |v: TextureViewRes| self.view_entries.get(v.0 as usize).map_or(u32::MAX, |e| e.tex);
        let (resource, usage, view) = match (input, kind) {
            (PassBinding::Buffer(r), BindingKind::Uniform) => {
                (Res::Buffer(r.0), How::Buffer(BufferAccess::Uniform), WHOLE)
            }
            (PassBinding::Buffer(r), BindingKind::Storage { read_only: true }) => {
                (Res::Buffer(r.0), How::Buffer(BufferAccess::StorageRead), WHOLE)
            }
            (PassBinding::Buffer(r), BindingKind::Storage { read_only: false }) => {
                (Res::Buffer(r.0), How::Buffer(BufferAccess::StorageWrite), WHOLE)
            }
            (PassBinding::SampledTexture(r), BindingKind::Texture { .. }) => {
                (Res::Texture(r.0), How::Texture(TextureAccess::Sampled), WHOLE)
            }
            (PassBinding::StorageTexture(r), BindingKind::StorageTexture { access, .. }) => {
                (Res::Texture(r.0), How::Texture(storage(access)), WHOLE)
            }
            (PassBinding::SampledView(v), BindingKind::Texture { .. }) => {
                (Res::Texture(view_tex(v)), How::Texture(TextureAccess::Sampled), v.0)
            }
            (PassBinding::StorageView(v), BindingKind::StorageTexture { access, .. }) => {
                (Res::Texture(view_tex(v)), How::Texture(storage(access)), v.0)
            }
            _ => {
                return Err(AccessError(format!(
                    "pass '{}': {input:?} cannot fill a {kind:?} binding",
                    self.name
                )));
            }
        };
        if !self
            .accesses
            .iter()
            .any(|a| a.res == resource && a.how == usage && a.view == view)
        {
            return Err(AccessError(format!(
                "pass '{}': {input:?} was not declared for {usage:?} access",
                self.name
            )));
        }
        match input {
            PassBinding::Buffer(r) => self.buffer(r).map(Resolved::Buffer),
            PassBinding::SampledTexture(r) | PassBinding::StorageTexture(r) => self.texture(r).map(Resolved::Texture),
            PassBinding::SampledView(v) | PassBinding::StorageView(v) => self.view(v).map(Resolved::View),
        }
    }

    /// The buffer behind `res`. An error if this pass didn't declare an access to it.
    pub fn buffer(&self, res: BufferRes) -> Result<&'a Buffer, AccessError> {
        if !self.accesses.iter().any(|a| a.res == Res::Buffer(res.0)) {
            return Err(AccessError(format!(
                "pass '{}' uses a buffer it didn't declare",
                self.name
            )));
        }
        self.buffers
            .get(res.0 as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| AccessError(format!("pass '{}': buffer not resolved", self.name)))
    }

    /// Whether the pass declared `res` as an attachment.
    pub fn is_attachment(&self, res: TextureRes) -> bool {
        self.accesses
            .iter()
            .any(|a| a.res == Res::Texture(res.0) && matches!(a.how, How::Color | How::Depth))
    }

    /// The open render pass (render passes only).
    pub fn render(&mut self) -> Result<&mut RenderPass<'e>, AccessError> {
        match &mut self.target {
            PassTarget::Render(p) => Ok(p),
            _ => Err(AccessError(format!(
                "pass '{}' is not a render pass",
                self.name
            ))),
        }
    }

    /// The open compute pass (compute passes only).
    pub fn compute(&mut self) -> Result<&mut ComputePass<'e>, AccessError> {
        match &mut self.target {
            PassTarget::Compute(p) => Ok(p),
            _ => Err(AccessError(format!(
                "pass '{}' is not a compute pass",
                self.name
            ))),
        }
    }

    /// The encoder, for copies and uploads (transfer passes only).
    pub fn encoder(&mut self) -> Result<&mut Encoder, AccessError> {
        match &mut self.target {
            PassTarget::Transfer(e) => Ok(e),
            _ => Err(AccessError(format!(
                "pass '{}' is not a transfer pass",
                self.name
            ))),
        }
    }
}
