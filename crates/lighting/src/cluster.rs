//! Local-light froxel lists (foundations §6, "Lists"): per view, a grid of screen tiles ×
//! exponential depth slices, each froxel holding the indices of the view's local lights that can
//! reach it. A compute pass (`cluster.wesl`) fills the grid after the records are uploaded; the
//! lit shader reads its froxel's list (`local_list` in `lights.wesl`). The grid lives in the tail
//! of the light ranges buffer (group 2 binding 0), so lit passes bind nothing extra. Layout:
//! `cluster_grid.wesl`.

use bytemuck::{Pod, Zeroable};
use render_core::gpu::{BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, ComputePipeline, ComputePipelineDesc};
use render_core::graph::{BufferAccess, BufferRes, FrameGraph, PassBinding, PassContext};
use render_core::shaders::compose::Link;
use render_core::{BuildContext, FeatureError, Projection, RegisterContext, ViewInfo};

use crate::feature::ResolvedLocal;

/// The WGSL module `lighting::cluster_grid` (the grid's layout and depth slicing).
pub const CLUSTER_GRID_WGSL: &str = include_str!("cluster_grid.wesl");

/// The WGSL module `lighting::cluster` (the compute pass).
pub const CLUSTER_WGSL: &str = include_str!("cluster.wesl");

/// Threads per workgroup of both entry points (`@workgroup_size` in `cluster.wesl`).
const GROUP: u32 = 64;

/// The most workgroups one dispatch may have in one dimension.
const MAX_GROUPS: u32 = 65_535;

/// Size and shape of the froxel grid (applies from the next frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterSettings {
    /// Pixels of a tile's side.
    pub tile: u32,
    /// Exponential depth slices between the nearest and the furthest depth any local light of
    /// the view reaches.
    pub slices: u32,
    /// Light-list words reserved per froxel, at most (fewer when the view has fewer local
    /// lights). A froxel whose list does not fit is evaluated against every local light of its
    /// view: correct, slower.
    pub list_per_froxel: u32,
}

impl Default for ClusterSettings {
    fn default() -> Self {
        ClusterSettings { tile: 32, slices: 24, list_per_froxel: 32 }
    }
}

impl ClusterSettings {
    /// Whether the settings can be used.
    pub fn validate(&self) -> Result<(), String> {
        if !(8..=256).contains(&self.tile) {
            return Err(format!("cluster tile {} px is outside 8 to 256", self.tile));
        }
        if !(1..=128).contains(&self.slices) {
            return Err(format!("cluster slice count {} is outside 1 to 128", self.slices));
        }
        if self.list_per_froxel == 0 {
            return Err("cluster list budget per froxel is 0".into());
        }
        Ok(())
    }
}

/// One view's grid header, three `vec4u` after the view ranges (`cluster_grid.wesl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ClusterGridGpu {
    /// Tiles across and down, slices, tile size in pixels. Zero tiles: no grid for this view.
    pub grid: [u32; 4],
    /// First word of the cells, of the bounding spheres and of the lists, and the list capacity in words.
    pub words: [u32; 4],
    /// Slice scale and bias (f32 bits), list words used (the allocation counter, 0 on upload), 0.
    pub slicing: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<ClusterGridGpu>() == 48);

/// A view's grid as planned on the CPU.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ViewGrid {
    pub view: u32,
    pub locals: u32,
    pub cells: u32,
    pub gpu: ClusterGridGpu,
    /// One past the grid's last word, counted from the start of `ranges`.
    pub end: u32,
}

/// Plans `view`'s grid for its `locals`, with its regions starting at word `start` of `ranges`.
/// The nearest depth is the camera's near plane or the nearest depth any light reaches, whichever
/// is further; the furthest is the furthest depth any light reaches (a point deeper than that is
/// out of every light's range, since depth changes no faster than distance).
pub(crate) fn plan(settings: &ClusterSettings, index: u32, view: &ViewInfo, locals: &[ResolvedLocal], start: u32) -> Result<ViewGrid, String> {
    let Projection::Perspective { near: camera_near, .. } = view.camera.projection else { return Err(format!("view {index}: only perspective projections have froxel grids")) };
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for l in locals {
        let depth = -view.view.transform_point3(l.position).z;
        lo = lo.min(depth - l.range);
        hi = hi.max(depth + l.range);
    }
    let near = lo.max(camera_near).max(f32::MIN_POSITIVE);
    // Lights wholly behind the near plane reach nothing: any positive span keeps the slicing finite.
    let far = if hi > near * 1.001 { hi } else { near * 2.0 };
    let scale = settings.slices as f32 / (far / near).log2();
    let bias = -near.log2() * scale;
    let tile = settings.tile;
    let tiles = [view.render_size.0.div_ceil(tile), view.render_size.1.div_ceil(tile)];
    let cells = tiles[0] * tiles[1] * settings.slices;
    if cells.div_ceil(GROUP) > MAX_GROUPS {
        return Err(format!("view {index}: a {}x{} grid of {} slices has {cells} froxels, more than one dispatch covers", tiles[0], tiles[1], settings.slices));
    }
    let count = locals.len() as u32;
    let capacity = (cells as u64 * settings.list_per_froxel.min(count) as u64).min(u32::MAX as u64 / 8) as u32;
    let spheres = (start + 2 * cells).next_multiple_of(4);
    let lists = spheres + 4 * count;
    Ok(ViewGrid {
        view: index,
        locals: count,
        cells,
        gpu: ClusterGridGpu {
            grid: [tiles[0], tiles[1], settings.slices, tile],
            words: [start, spheres, lists, capacity],
            slicing: [scale.to_bits(), bias.to_bits(), 0, 0],
        },
        end: lists + capacity,
    })
}

/// How full one view's froxel lists were in the last frame (`Lighting::cluster_stats`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterStats {
    /// The view.
    pub view: u32,
    /// Tiles across and down, and slices.
    pub grid: [u32; 3],
    /// Local lights binned.
    pub lights: u32,
    /// Froxels with at least one light.
    pub occupied: u32,
    /// Light indices listed over all froxels.
    pub entries: u64,
    /// The longest list.
    pub longest: u32,
    /// Froxels whose list did not fit: their pixels evaluate every local light.
    pub overflowed: u32,
    /// List words reserved, and the list capacity.
    pub words_used: u32,
    /// List capacity in words.
    pub capacity: u32,
}

impl ClusterState {
    /// Reads the grids' counts from `words`, the whole ranges buffer (its 8-word header, then
    /// `cluster_grid.wesl`'s words).
    pub(crate) fn stats(&self, words: &[u32]) -> Vec<ClusterStats> {
        const HEADER: usize = 8;
        let view_count = words[1] as usize;
        self.grids
            .iter()
            .map(|g| {
                let (mut occupied, mut entries, mut longest, mut overflowed) = (0u32, 0u64, 0u32, 0u32);
                for cell in 0..g.cells as usize {
                    let count = words[HEADER + g.gpu.words[0] as usize + 2 * cell + 1];
                    if count == u32::MAX {
                        overflowed += 1;
                        continue;
                    }
                    occupied += (count > 0) as u32;
                    entries += count as u64;
                    longest = longest.max(count);
                }
                // The counter is the third word of the grid header's last vec4.
                let words_used = words[HEADER + 4 * (view_count + 3 * g.view as usize) + 10];
                ClusterStats { view: g.view, grid: [g.gpu.grid[0], g.gpu.grid[1], g.gpu.grid[2]], lights: g.locals, occupied, entries, longest, overflowed, words_used, capacity: g.gpu.words[3] }
            })
            .collect()
    }
}

#[derive(Debug)]
struct ClusterGpu {
    layout: BindingLayout,
    spheres: ComputePipeline,
    cells: ComputePipeline,
}

/// The froxel lists' settings, this frame's grids and the compute pass.
#[derive(Debug, Default)]
pub(crate) struct ClusterState {
    pub settings: ClusterSettings,
    /// This frame's grids: views with local lights.
    pub grids: Vec<ViewGrid>,
    gpu: Option<ClusterGpu>,
    /// The ranges and records buffers this frame, and the views' binding set.
    frame: Option<(BufferRes, BufferRes, BindingSet)>,
}

impl ClusterState {
    pub fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.shaders.add("lighting::cluster", CLUSTER_WGSL);
        let shader = ctx.shaders.shader(ctx.device, "lighting clusters", &Link::new("lighting::cluster"))?;
        let layout = ctx.device.create_binding_layout(&BindingLayoutDesc {
            label: "lighting clusters",
            entries: &[BindingKind::Storage { read_only: false }, BindingKind::Storage { read_only: true }],
        })?;
        let pipeline = |label, entry| ctx.device.create_compute_pipeline(&ComputePipelineDesc { label, shader: &shader, entry, sets: &[ctx.view_layout, &layout], immediate_size: 16 });
        let (spheres, cells) = (pipeline("lighting cluster spheres", "cluster_spheres")?, pipeline("lighting cluster cells", "cluster_cells")?);
        self.gpu = Some(ClusterGpu { layout, spheres, cells });
        Ok(())
    }

    /// Declares the pass after the upload of `ranges` and `records`, unless there is nothing to
    /// bin or the frame leaves the lists out (`LIGHT_TERM_CLUSTERS` hidden).
    pub fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext, owner: u32, ranges: BufferRes, records: BufferRes, hidden_terms: u32) -> Result<(), FeatureError> {
        if self.grids.is_empty() || hidden_terms & crate::light_terms::CLUSTERS != 0 {
            self.frame = None;
            return Ok(());
        }
        self.frame = Some((ranges, records, ctx.view_set.clone()));
        graph.compute_pass("lighting clusters", ctx.owner(owner)).buffer(ranges, BufferAccess::StorageWrite).buffer(records, BufferAccess::StorageRead).finish()?;
        Ok(())
    }

    pub fn execute(&self, ctx: &mut PassContext) -> Result<(), FeatureError> {
        let gpu = self.gpu.as_ref().ok_or("lighting: not registered")?;
        let (ranges, records, view_set) = self.frame.as_ref().ok_or("lighting: no cluster pass this frame")?;
        let set = ctx.binding_set(&gpu.layout, [PassBinding::Buffer(*ranges), PassBinding::Buffer(*records)])?;
        let cp = ctx.compute()?;
        cp.set_binding_set(1, view_set);
        cp.set_binding_set(2, &set);
        // All views' spheres first, then all views' froxels: the second reads what the first wrote.
        cp.set_pipeline(&gpu.spheres);
        for g in &self.grids {
            cp.set_immediates(0, bytemuck::bytes_of(&[g.view, 0u32, 0, 0]));
            cp.dispatch(g.locals.div_ceil(GROUP), 1, 1);
        }
        cp.set_pipeline(&gpu.cells);
        for g in &self.grids {
            cp.set_immediates(0, bytemuck::bytes_of(&[g.view, 0u32, 0, 0]));
            cp.dispatch(g.cells.div_ceil(GROUP), 1, 1);
        }
        Ok(())
    }
}
