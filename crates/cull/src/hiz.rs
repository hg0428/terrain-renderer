//! The reusable Hi-Z depth pyramid builder: mip-0 fill from a depth texture, then a
//! conservative reversed-Z MIN reduction down to 1×1.

use render_core::gpu::{
    BindingKind, BindingLayout, BindingLayoutDesc, ComputePipeline, ComputePipelineDesc, Device,
    Format, SampleKind, StorageAccess, TextureDimension, TextureUsage, TextureViewDesc,
};
use render_core::graph::{
    FrameGraph, PassBinding, PassContext, PassOwner, PersistentKey, Scope, TextureAccess,
    TextureInfo, TextureRes, TextureViewRes,
};
use render_core::shaders::compose::Link;
use render_core::{FeatureError, ShaderLibrary};

/// The persistent key of every camera view's Hi-Z pyramid. Paired with `Scope::View(view_slot)`,
/// so view invalidation, resizing and deterministic mode are handled by the graph.
pub const HIZ_KEY: PersistentKey = PersistentKey("cull hi-z pyramid");

/// The number of levels in a full mip chain down to 1×1 (`floor(log2(max(w, h))) + 1`).
pub fn mip_chain_len(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

/// A camera view's pyramid in this frame's graph, as returned by [`HiZ::pyramid`].
#[derive(Clone, Copy, Debug)]
pub struct HiZPyramid {
    /// The persistent `R32Float` pyramid texture.
    pub texture: TextureRes,
    /// Whether its contents are a pyramid written by an earlier frame. False means occlusion
    /// must fall back to single-phase culling; the texture is still written this frame.
    pub valid: bool,
    /// Width of mip 0, equal to the view's render width.
    pub width: u32,
    /// Height of mip 0, equal to the view's render height.
    pub height: u32,
    /// Mip levels in the chain, down to 1×1.
    pub mip_levels: u32,
}

/// Where one declared build was numbered. The numbers are contiguous: mip-0 fill first, then
/// one reduction pass per subsequent mip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HiZBuild {
    /// The first pass number given to the `owner` function of [`HiZ::declare_build`].
    pub first_pass: u32,
    /// How many passes the build declared (`pyramid.mip_levels`).
    pub pass_count: u32,
}

/// The depth input of one pyramid build: a whole depth texture, or one view of it (for a
/// layered/sliced depth target).
#[derive(Clone, Copy, Debug)]
pub enum HiZDepth {
    /// The default view of a depth texture.
    Texture(TextureRes),
    /// One graph texture view, for example one layer of a depth array.
    View(TextureViewRes),
}

impl From<TextureRes> for HiZDepth {
    fn from(texture: TextureRes) -> Self {
        HiZDepth::Texture(texture)
    }
}

impl From<TextureViewRes> for HiZDepth {
    fn from(view: TextureViewRes) -> Self {
        HiZDepth::View(view)
    }
}

#[derive(Clone, Copy, Debug)]
enum BuildPass {
    Fill {
        depth: HiZDepth,
        dst: TextureViewRes,
    },
    Reduce {
        src: TextureViewRes,
        dst: TextureViewRes,
    },
}

#[derive(Debug)]
struct Pipelines {
    fill: (BindingLayout, ComputePipeline),
    reduce: (BindingLayout, ComputePipeline),
}

/// Owns the Hi-Z pipelines and the per-frame records behind the pass numbers declared by
/// [`HiZ::declare_build`]. Create one per drawing orchestrator; the pyramid textures themselves
/// are graph persistent resources and can be shared by every feature that needs them.
#[derive(Debug)]
pub struct HiZ {
    pipelines: Pipelines,
    frame: u64,
    passes: Vec<BuildPass>,
    next_pass: u32,
}

impl HiZ {
    /// Adds the `cull::hiz` module to `shaders` and creates the two pipelines.
    pub fn new(device: &Device, shaders: &mut ShaderLibrary) -> Result<HiZ, FeatureError> {
        shaders.add("cull::hiz", crate::HIZ_WGSL);
        let shader = shaders.shader(device, "cull hi-z", &Link::new("cull::hiz"))?;
        let storage = BindingKind::StorageTexture {
            format: Format::R32Float,
            access: StorageAccess::WriteOnly,
            dimension: TextureDimension::D2,
        };
        let fill_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "hiz mip 0",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Depth,
                    dimension: TextureDimension::D2,
                },
                storage,
            ],
        })?;
        let reduce_layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "hiz reduce",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: false },
                    dimension: TextureDimension::D2,
                },
                storage,
            ],
        })?;
        let make = |label: &'static str, entry: &'static str, layout: &BindingLayout| {
            device.create_compute_pipeline(&ComputePipelineDesc {
                label,
                shader: &shader,
                entry,
                sets: &[layout],
                immediate_size: 0,
            })
        };
        Ok(HiZ {
            pipelines: Pipelines {
                fill: (
                    fill_layout.clone(),
                    make("hiz mip 0", "fill", &fill_layout)?,
                ),
                reduce: (
                    reduce_layout.clone(),
                    make("hiz reduce", "reduce", &reduce_layout)?,
                ),
            },
            frame: 0,
            passes: Vec::new(),
            next_pass: 0,
        })
    }

    /// Returns the persistent pyramid of camera view `view_slot` at the view's render size.
    ///
    /// The texture is `R32Float` with a full mip chain. Its usages are sampled and storage for
    /// the build and culling passes, plus copy-source so tests and diagnostics can read it back.
    /// A change in size or mip count recreates it through the graph and reports `valid == false`.
    pub fn pyramid(
        graph: &mut FrameGraph,
        view_slot: u32,
        width: u32,
        height: u32,
    ) -> Result<HiZPyramid, FeatureError> {
        if width == 0 || height == 0 {
            return Err(
                format!("hiz: a pyramid needs a non-zero size, got {width}×{height}").into(),
            );
        }
        let info = TextureInfo::d2("cull hi-z pyramid", width, height, Format::R32Float)
            .with_full_mips()
            .with_usage(TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC);
        let persistent = graph.persistent_texture(HIZ_KEY, Scope::View(view_slot), info);
        Ok(HiZPyramid {
            texture: persistent.res,
            valid: persistent.valid,
            width,
            height,
            mip_levels: info.mip_levels,
        })
    }

    /// Declares one build of `pyramid` from `depth`: mip-0 fill followed by one reduction pass
    /// per mip. The depth input's first mip must have exactly the pyramid's mip-0 size; recording
    /// rejects a mismatch rather than sampling out of bounds or copying the wrong footprint.
    /// Pass numbers are contiguous and are supplied to `owner` as `owner(first_pass + n)`;
    /// record them with [`HiZ::execute`].
    ///
    /// The orchestrator chooses where in the frame this belongs. Production two-phase culling
    /// declares it once after the phase-1 opaque draws (the pyramid phase 2 tests), and again
    /// after the phase-2 opaque draws (the complete pyramid carried into the next frame).
    ///
    /// Optimization point, deliberately not taken yet: several adjacent reductions could be
    /// fused into one pass with workgroup memory. Keep the pass-per-mip form until profiling
    /// shows the synchronization cost matters; it is simple and exactly ordered by the graph.
    pub fn declare_build(
        &mut self,
        graph: &mut FrameGraph,
        owner: impl Fn(u32) -> PassOwner,
        depth: impl Into<HiZDepth>,
        pyramid: &HiZPyramid,
    ) -> Result<HiZBuild, FeatureError> {
        if self.frame != graph.frame() {
            self.frame = graph.frame();
            self.passes.clear();
            self.next_pass = 0;
        }
        let base = self.next_pass;
        if pyramid.mip_levels == 0
            || pyramid.mip_levels != mip_chain_len(pyramid.width, pyramid.height)
        {
            return Err(format!(
                "hiz: {} mip levels for a {}×{} pyramid",
                pyramid.mip_levels, pyramid.width, pyramid.height
            )
            .into());
        }
        let depth = depth.into();
        let mip0 = graph.view(pyramid.texture, TextureViewDesc::mip(0));
        let mut fill = graph.compute_pass("hiz mip 0", owner(base));
        fill = match depth {
            HiZDepth::Texture(texture) => fill.sample(texture),
            HiZDepth::View(view) => fill.sample_view(view),
        };
        fill.texture_view(mip0, TextureAccess::StorageWrite)
            .finish()?;
        self.passes.push(BuildPass::Fill { depth, dst: mip0 });
        for mip in 1..pyramid.mip_levels {
            let src = graph.view(
                pyramid.texture,
                TextureViewDesc::mips(TextureDimension::D2, mip - 1, 1),
            );
            let dst = graph.view(pyramid.texture, TextureViewDesc::mip(mip));
            graph
                .compute_pass("hiz reduce", owner(base + mip))
                .sample_view(src)
                .texture_view(dst, TextureAccess::StorageWrite)
                .finish()?;
            self.passes.push(BuildPass::Reduce { src, dst });
        }
        self.next_pass += pyramid.mip_levels;
        Ok(HiZBuild {
            first_pass: base,
            pass_count: pyramid.mip_levels,
        })
    }

    /// Records pass `pass` of a build declared this frame.
    pub fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let Some(build) = self.passes.get(pass as usize) else {
            return Err(format!("hiz: no pass {pass} declared this frame").into());
        };
        match *build {
            BuildPass::Fill { depth, dst } => {
                let size = ctx.view(dst)?.size();
                let depth_size = match depth {
                    HiZDepth::Texture(texture) => ctx.texture(texture)?.size(),
                    HiZDepth::View(view) => ctx.view(view)?.size(),
                };
                if depth_size != size {
                    return Err(format!(
                        "hiz: depth input is {}×{} but pyramid mip 0 is {}×{}",
                        depth_size.0, depth_size.1, size.0, size.1
                    )
                    .into());
                }
                let depth = match depth {
                    HiZDepth::Texture(texture) => PassBinding::SampledTexture(texture),
                    HiZDepth::View(view) => PassBinding::SampledView(view),
                };
                let set = ctx.binding_set(
                    &self.pipelines.fill.0,
                    [depth, PassBinding::StorageView(dst)],
                )?;
                let cp = ctx.compute()?;
                cp.set_pipeline(&self.pipelines.fill.1);
                cp.set_binding_set(1, &set);
                cp.dispatch(size.0.div_ceil(8), size.1.div_ceil(8), 1);
            }
            BuildPass::Reduce { src, dst } => {
                let size = ctx.view(dst)?.size();
                let set = ctx.binding_set(
                    &self.pipelines.reduce.0,
                    [PassBinding::SampledView(src), PassBinding::StorageView(dst)],
                )?;
                let cp = ctx.compute()?;
                cp.set_pipeline(&self.pipelines.reduce.1);
                cp.set_binding_set(1, &set);
                cp.dispatch(size.0.div_ceil(8), size.1.div_ceil(8), 1);
            }
        }
        Ok(())
    }
}
