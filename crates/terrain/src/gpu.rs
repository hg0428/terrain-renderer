use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use foldhash::{HashMap, HashMapExt};
use lod::{Budget, TileKey};
use render_core::FeatureError;
use render_core::gpu::{Buffer, BufferDesc, BufferUsage, Device, Encoder, IndexFormat, MemoryPool};
use render_core::precision::{FrameView, GpuPos};

use crate::borders::Borders;
use crate::placement::{self, Placement, PlacementStats, PlacementWords, TableFull};
use crate::{EdgeMask, ElevationAsset, Layout, Patch, SnowState, stitch::emit_triangles};

pub(crate) const POOL: MemoryPool = MemoryPool("terrain_mesh");

fn pack_snow_state(s: SnowState) -> [u32; 2] {
    if s.depth_m <= 0.0 {
        return [0.0f32.to_bits(), 0];
    }
    let density = ((s.density_kg_m3 / 917.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let grain = ((s.grain_radius_m / 0.01).clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u32;
    let crust = (s.crust.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    let packed = (density & 0xff) | ((grain & 0xff) << 8) | ((crust & 0xff) << 16);
    [s.depth_m.to_bits(), packed]
}

fn stride(layout: Layout) -> usize {
    placement::page_stride(layout)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DrawParams {
    pub(crate) frame: FrameView,
    pub(crate) view: u32,
    /// Padding (keeps `origin` where `terrain.wesl` reads it).
    pub(crate) pad: [u32; 2],
    pub(crate) diagnostic_level: u32,
    pub(crate) origin: GpuPos,
    pub(crate) radius_m: f32,
    pub(crate) pocket_depth_m: f32,
}

const _: () = assert!(size_of::<DrawParams>() == 128);

#[derive(Clone, Copy, Debug)]
struct Slot {
    index: u32,
    last_use: u64,
}

#[derive(Clone, Debug)]
struct IndexPattern {
    slot: u32,
    range: Range<u32>,
    last_use: u64,
}

// Each indirect draw supplies its own base vertex. Only a patch-local index
// needs to fit, even if the complete arena spans millions of vertices.
enum IndexScratch {
    Short(Vec<u16>),
    Wide(Vec<u32>),
}

impl IndexScratch {
    fn new(layout: Layout) -> Self {
        if u16::try_from(layout.patch_len() - 1).is_ok() {
            Self::Short(Vec::new())
        } else {
            Self::Wide(Vec::new())
        }
    }

    fn stride(&self) -> u64 {
        match self {
            Self::Short(_) => 2,
            Self::Wide(_) => 4,
        }
    }

    fn encode(&mut self, layout: Layout, mask: EdgeMask) -> (u32, &[u8]) {
        match self {
            Self::Short(data) => {
                data.clear();
                emit_triangles(layout, mask, |triangle| {
                    data.extend_from_slice(
                        &triangle.map(|i| u16::try_from(i).expect("patch-local index")),
                    );
                });
                // A stitch can remove an odd number of triangles. Align the queue
                // write to four bytes without extending the indexed draw range.
                let count = data.len() as u32;
                if count % 2 != 0 {
                    data.push(0);
                }
                (count, bytemuck::cast_slice(data))
            }
            Self::Wide(data) => {
                data.clear();
                emit_triangles(layout, mask, |triangle| data.extend_from_slice(&triangle));
                (data.len() as u32, bytemuck::cast_slice(data))
            }
        }
    }
}

pub(crate) struct Meshes {
    pub(crate) pages: Buffer,
    pub(crate) boundary: Buffer,
    pub(crate) borders: Borders,
    positions: Vec<GpuPos>,
    placement: Placement,
    /// Patches declined because the placement table had no free cell.
    table_declines: u32,
    /// Set by `upload` so `commit` publishes only a tail the GPU has received.
    tail_uploaded: AtomicBool,
    pub(crate) indices: Buffer,
    index_scratch: IndexScratch,
    patterns: HashMap<EdgeMask, IndexPattern>,
    free_patterns: Vec<u32>,
    indices_per_pattern: u32,
    layout: Layout,
    /// Updated in submitted(), so an abandoned encode cannot publish an unwritten slot.
    resident: HashMap<TileKey, Slot>,
    free: Vec<u32>,
    victims: Vec<(u64, TileKey)>,
    levels: [usize; TileKey::MAX_LEVEL as usize + 1],
    pending: Vec<(TileKey, Slot)>,
    staging: Vec<u8>,
    vertices_per_tile: usize,
}

impl Meshes {
    pub(crate) fn new(
        device: &Device,
        asset: &ElevationAsset,
        budget: u64,
        selection: Budget,
    ) -> Result<Self, FeatureError> {
        let layout = asset.layout();
        let vertices_per_tile = layout.patch_len();
        let tile_bytes = stride(layout) as u64;

        // Edge topology is shared through fixed-size pattern slots. The largest possible
        // working set is bounded both by the combinations representable in this dyadic grid
        // and by the number of patches the caller's draw/triangle budget can select.
        let quads = u64::from(layout.quads());
        let indices_per_pattern = quads * quads * 6;
        let index_scratch = IndexScratch::new(layout);
        let pattern_bytes = indices_per_pattern * index_scratch.stride();
        let difference_count = u64::from(layout.quads().trailing_zeros()) + 1;
        let combinations = difference_count.pow(4);
        let triangles_per_tile = 2 * quads * quads;
        let tiles_by_triangles = (selection.draw.triangles / triangles_per_tile).max(1);
        let tiles_by_draws = selection.draw.draws.max(1);
        let pattern_count = combinations
            .min(tiles_by_draws)
            .min(tiles_by_triangles)
            .max(1);
        let index_bytes = pattern_count * pattern_bytes;
        let limits = &device.caps().limits;
        let max_buffer = limits.max_buffer_size.min(limits.max_storage_binding_size);
        let edge_bytes = quads * 4 * 4;
        let (capacity, cell_cap) = slot_capacity(
            budget,
            index_bytes,
            edge_bytes,
            max_buffer,
            vertices_per_tile,
            &asset.level_counts(),
            asset.roots().len() as u32,
            // The selector holds at most this many patches in a cut and replaces them in
            // groups of four siblings.
            tiles_by_draws.min(tiles_by_triangles),
            layout,
        )?;
        let mut placement = Placement::new(layout, capacity, cell_cap)?;
        let pages = device.create_buffer(&BufferDesc {
            label: "terrain surface pages",
            size: u64::from(placement.words().total_words) * 4,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: POOL,
        })?;
        let boundary = device.create_buffer(&BufferDesc {
            label: "terrain shared boundary normals",
            size: edge_bytes * u64::from(capacity),
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: POOL,
        })?;
        let indices = device.create_buffer(&BufferDesc {
            label: "terrain transition indices",
            size: index_bytes,
            // STORAGE: the trace export reads the same index patterns the raster draws.
            usage: BufferUsage::INDEX | BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: POOL,
        })?;
        let mut resident = HashMap::with_capacity(capacity as usize);
        let mut staging = Vec::with_capacity(tile_bytes as usize);
        let mut positions = Vec::with_capacity(vertices_per_tile);
        let mut borders = Borders::new(quads as usize + 1, capacity as usize);
        for (i, &key) in asset.roots().iter().enumerate() {
            staging.clear();
            encode_patch(
                asset.root(key.face()),
                &mut placement,
                i as u32,
                &mut staging,
                &mut positions,
            )?;
            borders.cache(i as u32, &positions);
            device.write_buffer(&pages, i as u64 * tile_bytes, &staging);
            resident.insert(
                key,
                Slot {
                    index: i as u32,
                    last_use: 0,
                },
            );
        }
        staging.clear();
        let words = placement.words();
        device.write_buffer(&pages, words.table_offset(), placement.table_bytes());
        device.write_buffer(&pages, words.lookup_offset(), placement.lookup_bytes());
        if placement.cell_count() > 0 {
            device.write_buffer(
                &pages,
                words.cell_offset(0),
                placement.cell_bytes(0, placement.cell_count()),
            );
        }
        device.write_buffer(
            &pages,
            words.slot_offset(0),
            bytemuck::cast_slice(placement.slot_keys()),
        );
        placement.note_uploaded();
        let mut levels = [0; TileKey::MAX_LEVEL as usize + 1];
        levels[0] = resident.len();
        Ok(Self {
            pages,
            boundary,
            borders,
            positions,
            placement,
            table_declines: 0,
            tail_uploaded: AtomicBool::new(false),
            indices,
            index_scratch,
            patterns: HashMap::new(),
            free_patterns: (0..pattern_count as u32).rev().collect(),
            indices_per_pattern: indices_per_pattern as u32,
            layout,
            resident,
            free: ((asset.roots().len() as u32)..capacity).rev().collect(),
            victims: Vec::with_capacity(capacity as usize),
            levels,
            pending: Vec::new(),
            staging,
            vertices_per_tile,
        })
    }

    pub(crate) fn contains(&self, key: TileKey) -> bool {
        self.resident.contains_key(&key)
    }

    /// Keeps a resident tile out of this frame's eviction scan.
    pub(crate) fn touch(&mut self, key: TileKey, frame: u64) {
        if let Some(slot) = self.resident.get_mut(&key) {
            slot.last_use = frame;
        }
    }

    /// Resident mesh keys, in address order.
    pub(crate) fn resident_keys(&self) -> Vec<TileKey> {
        let mut keys: Vec<_> = self.resident.keys().copied().collect();
        keys.sort_unstable();
        keys
    }

    pub(crate) fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub(crate) fn resident_deepest(&self) -> u8 {
        self.levels.iter().rposition(|&n| n != 0).unwrap_or(0) as u8
    }

    pub(crate) fn buffers_bytes(&self) -> u64 {
        self.pages.size() + self.indices.size() + self.boundary.size()
    }

    pub(crate) fn tile_bytes(&self) -> u64 {
        stride(self.layout) as u64
    }

    pub(crate) fn words(&self) -> PlacementWords {
        self.placement.words()
    }

    pub(crate) fn placement_stats(&self) -> PlacementStats {
        PlacementStats { declines: self.table_declines, ..self.placement.stats() }
    }

    /// Generates or reuses every edge topology needed by the current cut. Queue writes are
    /// ordered after earlier submissions and before this frame's commands, so a least-recently
    /// used slot can be rewritten without waiting for renderer frames in flight to drain.
    pub(crate) fn prepare_indices(
        &mut self,
        device: &Device,
        masks: impl IntoIterator<Item = EdgeMask>,
        frame: u64,
    ) -> Result<(), FeatureError> {
        for mask in masks {
            if let Some(pattern) = self.patterns.get_mut(&mask) {
                pattern.last_use = frame;
                continue;
            }
            let slot = self
                .free_patterns
                .pop()
                .or_else(|| self.evict_pattern(frame))
                .ok_or(
                    "terrain transition index cache cannot hold this frame's edge topologies; increase terrain_mesh or reduce the selection budget",
                )?;
            let first = slot * self.indices_per_pattern;
            let offset = u64::from(first) * self.index_scratch.stride();
            let (count, bytes) = self.index_scratch.encode(self.layout, mask);
            debug_assert!(count <= self.indices_per_pattern);
            device.write_buffer(&self.indices, offset, bytes);
            self.patterns.insert(
                mask,
                IndexPattern {
                    slot,
                    range: first..first + count,
                    last_use: frame,
                },
            );
        }
        Ok(())
    }

    fn evict_pattern(&mut self, frame: u64) -> Option<u32> {
        let candidate = self
            .patterns
            .iter()
            .filter(|(_, pattern)| pattern.last_use < frame)
            .min_by_key(|(_, pattern)| (pattern.last_use, pattern.slot))
            .map(|(&mask, _)| mask)?;
        let pattern = self
            .patterns
            .remove(&candidate)
            .expect("selected an existing terrain index pattern");
        Some(pattern.slot)
    }

    pub(crate) fn index_format(&self) -> IndexFormat {
        match self.index_scratch {
            IndexScratch::Short(_) => IndexFormat::U16,
            IndexScratch::Wide(_) => IndexFormat::U32,
        }
    }

    pub(crate) fn index_range(&self, mask: EdgeMask) -> Range<u32> {
        self.patterns
            .get(&mask)
            .expect("terrain draw uses a transition index pattern prepared this frame")
            .range
            .clone()
    }

    pub(crate) fn prepare_cut(
        &mut self,
        tiles: &[crate::StitchedTile],
    ) -> Result<(), FeatureError> {
        if tiles.iter().any(|t| !self.contains(t.key)) {
            return Err("terrain fallback ancestor was not resident".into());
        }
        self.borders
            .prepare(tiles.iter().map(|t| self.resident[&t.key].index));
        Ok(())
    }

    pub(crate) fn base_vertex(&self, key: TileKey) -> i32 {
        (self.resident[&key].index as usize * self.vertices_per_tile) as i32
    }

    pub(crate) fn replacement_capacity(&self, roots: usize) -> usize {
        (self.placement.words().slot_capacity as usize).saturating_sub(roots) / 4
    }

    // The selector descends only through complete groups, even at a frustum edge.
    // Pin all groups before the first eviction, once per parent, including ancestors.
    pub(crate) fn protect(&mut self, parents: &[TileKey], frame: u64) {
        for parent in parents {
            if let Some(children) = parent.children() {
                for key in children {
                    if let Some(slot) = self.resident.get_mut(&key) {
                        slot.last_use = frame;
                    }
                }
            }
        }
    }

    pub(crate) fn abandon_unsubmitted(&mut self) {
        for (_, slot) in self.pending.drain(..) {
            self.free.push(slot.index);
        }
        self.staging.clear();
    }

    /// Pick at most one upload batch of unpinned victims in a single scan.
    /// Keep the same (age, key) eviction order regardless of hash iteration order.
    /// No slot actually leaves the cache until a patch needs it.
    pub(crate) fn plan_evictions(&mut self, frame: u64, uploads: usize) {
        self.victims.clear();
        let needed = uploads.saturating_sub(self.free.len());
        if needed == 0 {
            return;
        }
        self.victims
            .extend(self.resident.iter().filter_map(|(&key, slot)| {
                (key.level() != 0 && slot.last_use < frame).then_some((slot.last_use, key))
            }));
        if needed < self.victims.len() {
            self.victims.select_nth_unstable(needed);
            self.victims.truncate(needed);
        }
        self.victims.sort_unstable_by(|a, b| b.cmp(a));
    }

    pub(crate) fn stage(&mut self, patch: Patch<'_>, frame: u64) -> Result<bool, FeatureError> {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                let Some((_, candidate)) = self.victims.pop() else {
                    return Ok(false);
                };
                self.levels[candidate.level() as usize] -= 1;
                self.resident
                    .remove(&candidate)
                    .expect("selected an existing terrain slot")
                    .index
            }
        };
        let mark = self.staging.len();
        if let Err(err) = encode_patch(
            patch,
            &mut self.placement,
            slot,
            &mut self.staging,
            &mut self.positions,
        ) {
            self.staging.truncate(mark);
            self.placement.release_slot(slot);
            self.free.push(slot);
            // A full cell table declines this patch like an unaffordable upload; the cut
            // keeps drawing the ancestor it has, and the count says it happened.
            if err.is::<TableFull>() {
                self.table_declines += 1;
                return Ok(false);
            }
            return Err(err);
        }
        self.borders.cache(slot, &self.positions);
        self.pending.push((
            patch.key(),
            Slot {
                index: slot,
                last_use: frame,
            },
        ));
        Ok(true)
    }

    pub(crate) fn upload(&self, encoder: &mut Encoder) -> Result<(), FeatureError> {
        let tile = self.tile_bytes();
        let words = self.placement.words();
        for ((_, slot), vertices) in self
            .pending
            .iter()
            .zip(self.staging.chunks_exact(tile as usize))
        {
            encoder.upload(&self.pages, u64::from(slot.index) * tile, vertices)?;
            let key = self.placement.slot_key(slot.index);
            encoder.upload(
                &self.pages,
                words.slot_offset(slot.index),
                bytemuck::bytes_of(&key),
            )?;
        }
        for &cell in self.placement.dirty_cells() {
            encoder.upload(
                &self.pages,
                words.cell_offset(cell),
                self.placement.cell_bytes(cell, cell + 1),
            )?;
        }
        let lookup = self.placement.lookup_bytes();
        for &pair in self.placement.dirty_pairs() {
            let at = pair as usize * 8;
            encoder.upload(
                &self.pages,
                words.lookup_offset() + u64::from(pair) * 8,
                &lookup[at..at + 8],
            )?;
        }
        self.tail_uploaded.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn commit(&mut self) {
        self.borders.commit();
        for (key, slot) in self.pending.drain(..) {
            self.levels[key.level() as usize] += 1;
            let previous = self.resident.insert(key, slot);
            debug_assert!(previous.is_none());
        }
        self.staging.clear();
        if self.tail_uploaded.swap(false, Ordering::Relaxed) {
            self.placement.note_uploaded();
        }
    }
}

/// Most distinct cells `slots` resident patches can address, taking the coarsest tiles of
/// the catalog first because they address the most (one cell per sample, nothing shared).
fn cell_demand(layout: Layout, levels: &[usize], slots: u64) -> u64 {
    let mut left = slots;
    let mut total = 0;
    for (level, &count) in levels.iter().enumerate() {
        let take = left.min(count as u64);
        total += take * u64::from(placement::cells_per_patch(layout, level as u8));
        left -= take;
    }
    total
}

/// Largest `n` in `[low, high]` for which `fits` holds, given that it holds at `low` and
/// never returns to true once it is false.
fn largest_fitting(low: u64, high: u64, fits: impl Fn(u64) -> bool) -> u64 {
    let (mut good, mut bad) = (low, high + 1);
    while bad - good > 1 {
        let mid = good + (bad - good) / 2;
        if fits(mid) {
            good = mid;
        } else {
            bad = mid;
        }
    }
    good
}

/// Splits the mesh budget between resident slots and placement cells.
///
/// A cell is created when a resident slot first addresses it and freed with its last
/// holder, so the cells in use are bounded by the slots resident, not by how long the camera
/// has flown. `cell_demand` is the hard bound for a given slot count, and it is far above
/// what a cut needs: the catalog's coarse tiles address a cell per sample and share almost
/// none. The pools therefore share the budget in the proportion the selector's working set
/// would need at its hard bound: `cut` patches plus a replacement group of four for each.
/// Slots beyond that working set add the hard bound's own, smaller, per-slot demand, so a
/// budget that covers the working set makes the table exact and no patch is declined. Below
/// that, a patch that finds no free cell is declined and counted.
fn slot_capacity(
    budget: u64,
    index_bytes: u64,
    edge_bytes: u64,
    max_buffer: u64,
    vertices_per_tile: usize,
    levels: &[usize],
    roots: u32,
    cut: u64,
    layout: Layout,
) -> Result<(u32, u32), FeatureError> {
    let words_per = placement::words_per_slot(layout);
    let tiles: u64 = levels.iter().map(|&n| n as u64).sum();
    let high = tiles
        .min((i32::MAX as u64) / (vertices_per_tile as u64).max(1))
        .min(u64::from(u32::MAX));
    let roots_cells = cell_demand(layout, levels, u64::from(roots));
    let working = (u64::from(roots) + 4 * cut).clamp(u64::from(roots), high.max(u64::from(roots)));
    let working_cells = cell_demand(layout, levels, working);
    let cells_for = |slots: u64| {
        let share = (working_cells * slots).div_ceil(working);
        cell_demand(layout, levels, slots).min(share.max(roots_cells))
    };
    // Bytes of the whole mesh allocation, or `None` if one buffer cannot hold the pages.
    let bytes_for = |slots: u64| {
        let cells = u32::try_from(cells_for(slots)).ok()?;
        let words = PlacementWords::plan(u32::try_from(slots).ok()?, words_per, cells)?;
        let pages = u64::from(words.total_words) * 4;
        (pages <= max_buffer).then_some(pages + edge_bytes * slots + index_bytes)
    };
    let fits = |slots: u64| bytes_for(slots).is_some_and(|bytes| bytes <= budget);
    if !fits(u64::from(roots)) {
        return Err(format!(
            "terrain_mesh budget must hold the six coarse patches, their {roots_cells} placement cells and {index_bytes} bytes of transition indices"
        )
        .into());
    }
    let slots = largest_fitting(u64::from(roots), high.max(u64::from(roots)), fits);
    Ok((slots as u32, cells_for(slots) as u32))
}

fn encode_patch(
    patch: Patch<'_>,
    placement: &mut Placement,
    slot: u32,
    target: &mut Vec<u8>,
    positions: &mut Vec<GpuPos>,
) -> Result<(), FeatureError> {
    let layout = patch.layout();
    let key = patch.key();
    placement.set_slot(slot, key);
    positions.clear();
    let quads = layout.quads();
    for y in 0..=quads {
        for x in 0..=quads {
            let surface = patch.surface(x, y).ok_or("invalid terrain grid sample")?;
            let height = surface.ground_m + surface.snow.depth_m;
            let address = placement.ensure(key, x, y)?;
            positions.push(placement.place(address, height)?);
        }
    }
    target.reserve(stride(layout));
    target.extend_from_slice(bytemuck::cast_slice(patch.heights()));
    if let Some(columns) = patch.snow_columns() {
        for &col in columns {
            let packed = pack_snow_state(col);
            target.extend_from_slice(bytemuck::cast_slice(&packed));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::{Arc, mpsc};
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::patch_indices;
    use host::StdIo;
    use lod::{DrawCost, Edge};
    use render_core::gpu::DeviceDesc;

    use super::*;

    struct Temp(PathBuf);

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // A page is heights (and snow). The position the borders join on is the shared cell grid.
    #[test]
    fn encoded_pages_store_heights_and_one_position_per_shared_sample() {
        let (asset, _temporary) = root_only_asset(Layout::new(6_371_000.0, 2).unwrap());
        let mut placement = Placement::new(asset.layout(), 8, 256).unwrap();
        let mut bytes = Vec::new();
        let mut positions = Vec::new();
        let patch = asset.root(asset.roots()[0].face());
        encode_patch(patch, &mut placement, 0, &mut bytes, &mut positions).unwrap();
        assert_eq!(bytes, bytemuck::cast_slice::<f32, u8>(patch.heights()));
        assert_eq!(positions.len(), patch.heights().len());
        let address = placement.ensure(patch.key(), 0, 0).unwrap();
        let again = placement.place(address, patch.heights()[0]).unwrap();
        assert_eq!(positions[0], again);
    }

    fn root_only_asset(layout: Layout) -> (ElevationAsset, Temp) {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temporary = Temp(std::env::temp_dir().join(format!(
            "terrain-index-patterns-{}-{stamp}",
            std::process::id()
        )));
        std::fs::create_dir(&temporary.0).unwrap();
        let directory = temporary.0.join("elevation");
        crate::cook::bake(&directory, layout, 0, |_| 0.0, |_| false).unwrap();
        let (tx, rx) = mpsc::sync_channel(1);
        ElevationAsset::load(Arc::new(StdIo), directory, move |asset| {
            tx.send(asset).unwrap();
        });
        (rx.recv().unwrap().unwrap(), temporary)
    }

    // The old sizing halved a fixed table until the slots fit, so the table was unrelated to
    // the slots that fill it. Every budget must fit, keep the roots' cells, and once the
    // budget covers the selector's working set make the table exactly the hard bound.
    #[test]
    fn budget_split_fits_and_is_exact_when_the_working_set_fits() {
        let layout = Layout::new(6_371_000.0, 16).unwrap();
        // Tiles per level of the 2026-12-14 sandbox terrain cook.
        let levels = [
            6, 24, 96, 384, 28, 36, 40, 48, 68, 92, 180, 424, 1244, 4072, 14644, 55532, 20756, 79228, 10896,
        ];
        let (index, edge, cut) = (1 << 20, 256, 1792);
        let roots_cells = cell_demand(layout, &levels, 6);
        for mib in [6u64, 12, 48, 4096] {
            let budget = mib << 20;
            let (slots, cells) =
                slot_capacity(budget, index, edge, u64::MAX, 289, &levels, 6, cut, layout).unwrap();
            let words = PlacementWords::plan(slots, placement::words_per_slot(layout), cells).unwrap();
            let bytes = u64::from(words.total_words) * 4 + edge * u64::from(slots) + index;
            eprintln!("budget {mib} MiB: {slots} slots, {cells} cells, {bytes} bytes");
            assert!(bytes <= budget && slots >= 6 && u64::from(cells) >= roots_cells);
            if mib == 4096 {
                assert_eq!(u64::from(cells), cell_demand(layout, &levels, u64::from(slots)));
            }
        }
    }

    // Odd stitch counts need upload padding, and the largest grid exceeds u16.
    #[test]
    fn packed_patterns_preserve_indices_and_draw_length() {
        for quads in [2, 16, 128, 256] {
            let layout = Layout::new(1_000.0, quads).unwrap();
            let mut scratch = IndexScratch::new(layout);
            let stride = scratch.stride();
            assert_eq!(stride, if quads == 256 { 4 } else { 2 });
            for mask in [EdgeMask::default(), EdgeMask::default().with(Edge::MinU)] {
                let expected = patch_indices(layout, mask);
                let (count, bytes) = scratch.encode(layout, mask);
                assert_eq!(count as usize, expected.len());
                assert_eq!(bytes.len() % 4, 0);
                if stride == 2 {
                    let packed: &[u16] = bytemuck::cast_slice(bytes);
                    assert!(
                        packed[..count as usize]
                            .iter()
                            .copied()
                            .map(u32::from)
                            .eq(expected)
                    );
                } else {
                    assert_eq!(bytes, bytemuck::cast_slice::<_, u8>(&expected));
                }
            }
        }
    }

    #[test]
    fn transition_index_patterns_are_bounded_reused_and_evict_only_old_frames() {
        let device = Device::new(&DeviceDesc::default()).unwrap();
        let layout = Layout::new(1_000.0, 2).unwrap();
        let (asset, _temporary) = root_only_asset(layout);
        let selection = Budget {
            draw: DrawCost {
                draws: 2,
                triangles: 16,
            },
            checks: 8,
            requests: 0,
        };
        let mut meshes = Meshes::new(&device, &asset, 1 << 20, selection).unwrap();
        assert_eq!(meshes.free_patterns.len(), 2);

        let unstitched = EdgeMask::default();
        let min_u = unstitched.with(Edge::MinU);
        let max_u = unstitched.with(Edge::MaxU);
        meshes.prepare_indices(&device, [unstitched], 1).unwrap();
        meshes.prepare_indices(&device, [min_u], 2).unwrap();
        assert_eq!(meshes.patterns.len(), 2);

        // A frame may not evict a topology it has already prepared or reused. In production
        // the selection-budget sizing makes this unreachable; the error is the safety net.
        let error = meshes
            .prepare_indices(&device, [unstitched, min_u, max_u], 3)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot hold this frame's edge topologies")
        );

        // On a later frame the least-recently used old topology can be replaced. Every mask
        // needed by that frame remains prepared and keeps the exact length of its topology.
        meshes.prepare_indices(&device, [min_u, max_u], 4).unwrap();
        assert!(!meshes.patterns.contains_key(&unstitched));
        for mask in [min_u, max_u] {
            let range = meshes.index_range(mask);
            assert_eq!(
                range.end - range.start,
                patch_indices(layout, mask).len() as u32
            );
            assert!(range.start % meshes.indices_per_pattern == 0);
        }
        assert_ne!(
            meshes.index_range(min_u).start,
            meshes.index_range(max_u).start
        );
    }
}
