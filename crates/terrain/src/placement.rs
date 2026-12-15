//! Positions of the shared cube-sphere grid, evaluated from a height.
//!
//! A sample's address is a function of its dyadic index alone. The patch that draws it
//! does not get a vote, including across a face edge, so two patches cannot open a crack
//! by rounding different origins. The level-13 cell stores a quadratic of the tangent
//! warp; the vertex shader adds the displaced height in fixed point. This is the split
//! elevation grid from the precision lab (2026-12-12), with addresses derived from the
//! grid index rather than supplied beside each vertex.

use glam::{IVec3, Vec3};
use lod::{CubeFace, Edge, TileKey};
use render_core::precision::{GpuPos, RESOLUTION};
use render_core::shaders::compose::Link;
use render_core::FeatureError;

use crate::Layout;

const CELL_LEVEL: u8 = 13;
const CELL_COUNT: u32 = 1 << CELL_LEVEL;
const CELL_WORDS: u32 = 36;
const TABLE_PAIRS: u32 = 24;
const EMPTY: u32 = u32::MAX;

const _: () = assert!(std::mem::size_of::<Cell>() == 144);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Cell {
    center: GpuPos,
    pad: [u32; 2],
    /// `radial.w` is `1 / radius`. The other five rows are the quadratic in metres, `w` unused.
    coefficients: [[f32; 4]; 6],
    band_steps: [i32; 4],
}

/// Word offsets of the placement tail that follows the height pages in the surface buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlacementWords {
    pub table_base: u32,
    pub lookup_base: u32,
    pub lookup_mask: u32,
    pub lookup_len: u32,
    pub cell_base: u32,
    pub cell_cap: u32,
    pub slot_base: u32,
    pub slot_capacity: u32,
    pub total_words: u32,
}

impl PlacementWords {
    /// Word offsets for a buffer of `slots` pages and `cell_cap` cells, or `None` when a
    /// 32-bit word offset cannot address its end.
    pub(crate) fn plan(slots: u32, words_per_slot: u32, cell_cap: u32) -> Option<Self> {
        let lookup_len = cell_cap.max(1).checked_mul(2)?.checked_next_power_of_two()?.max(16);
        let table_base = u64::from(slots) * u64::from(words_per_slot);
        let lookup_base = table_base + u64::from(TABLE_PAIRS) * 2;
        let cell_base = lookup_base + u64::from(lookup_len) * 2;
        let slot_base = cell_base + u64::from(cell_cap) * u64::from(CELL_WORDS);
        let total_words = slot_base + u64::from(slots) * 4;
        Some(Self {
            table_base: table_base.try_into().ok()?,
            lookup_base: lookup_base.try_into().ok()?,
            lookup_mask: lookup_len - 1,
            lookup_len,
            cell_base: cell_base.try_into().ok()?,
            cell_cap,
            slot_base: slot_base.try_into().ok()?,
            slot_capacity: slots,
            total_words: total_words.try_into().ok()?,
        })
    }

    pub(crate) fn table_offset(self) -> u64 {
        u64::from(self.table_base) * 4
    }

    pub(crate) fn lookup_offset(self) -> u64 {
        u64::from(self.lookup_base) * 4
    }

    pub(crate) fn cell_offset(self, index: u32) -> u64 {
        u64::from(self.cell_base + index * CELL_WORDS) * 4
    }

    pub(crate) fn slot_offset(self, slot: u32) -> u64 {
        u64::from(self.slot_base + slot * 4) * 4
    }
}

/// Names the placement tail for every shader that evaluates `grid_position`.
pub(crate) fn with_words(link: Link, words: PlacementWords) -> Link {
    link.constant("TABLE_BASE", format!("{}u", words.table_base))
        .constant("LOOKUP_BASE", format!("{}u", words.lookup_base))
        .constant("LOOKUP_MASK", format!("{}u", words.lookup_mask))
        .constant("LOOKUP_LEN", format!("{}u", words.lookup_len))
        .constant("CELL_BASE", format!("{}u", words.cell_base))
        .constant("SLOT_BASE", format!("{}u", words.slot_base))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Address {
    // The draw path evaluates `u`, `v` and `cell`. Tests compare the owner identity.
    #[allow(dead_code)]
    face: u8,
    #[allow(dead_code)]
    cell_x: u32,
    #[allow(dead_code)]
    cell_y: u32,
    u: f32,
    v: f32,
    cell: u32,
}

pub(crate) struct Placement {
    radius: f64,
    quads: u32,
    words: PlacementWords,
    /// `(other face, shared edge)` for each of the six faces and four edges.
    table: [u32; 48],
    cells: Vec<Cell>,
    /// Slots holding each cell. A cell with no holder is on `free_cells`.
    holders: Vec<u32>,
    /// The lookup key of each cell, so a released cell can leave the table.
    cell_keys: Vec<u32>,
    free_cells: Vec<u32>,
    /// Open-addressed `(key, cell)` pairs with linear probing and backward-shift deletion,
    /// so a probe never crosses a tombstone. An empty key is `EMPTY`.
    lookup: Vec<u32>,
    slots: Vec<[u32; 4]>,
    /// The distinct cells each slot's tile addresses, released when the slot is replaced.
    slot_cells: Vec<Vec<u32>>,
    /// Slot being filled by `ensure`, and the fill that last claimed each cell, so a cell
    /// is counted once per slot however many of its samples land in it.
    active: Option<u32>,
    fill: u64,
    claimed: Vec<u64>,
    peak_live: u32,
    peak_probe: u32,
    /// Cell ids and lookup pair indices changed since the last committed upload, once each.
    dirty_cells: Vec<u32>,
    cell_dirty: Vec<bool>,
    dirty_pairs: Vec<u32>,
    pair_dirty: Vec<bool>,
}

/// The table has no free cell for a new address. The caller may decline the patch.
#[derive(Debug)]
pub(crate) struct TableFull {
    pub(crate) cells: u32,
}

impl std::fmt::Display for TableFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "terrain placement table is full ({} cells in use)", self.cells)
    }
}

impl std::error::Error for TableFull {}

/// Occupancy and probe lengths of the GPU's shared-grid cell lookup. A probe length of 1
/// means the first pair the shader reads is the key.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlacementStats {
    /// Cells held by at least one resident slot.
    pub live: u32,
    /// Most cells live at once since startup.
    pub peak: u32,
    /// Cells the table can hold.
    pub cap: u32,
    /// Resident-slot capacity of the mesh pool that shares the buffer.
    pub slots: u32,
    /// Patches declined because no cell was free.
    pub declines: u32,
    /// Mean probe length over the live entries.
    pub probe_mean: f32,
    /// Longest probe of a live entry.
    pub probe_max: u32,
    /// Longest probe any insertion has needed since startup.
    pub probe_peak: u32,
}

impl Placement {
    pub(crate) fn new(layout: Layout, slots: u32, cell_cap: u32) -> Result<Self, FeatureError> {
        let words = PlacementWords::plan(slots, words_per_slot(layout), cell_cap)
            .ok_or("terrain placement buffer exceeds 32-bit word offsets")?;
        let mut table = [0; 48];
        for face in CubeFace::ALL {
            for edge in Edge::ALL {
                let tile = boundary_tile(face, edge);
                let (other, shared) = tile.neighbor(edge);
                let i = (face as usize * 4 + edge_index(edge)) * 2;
                table[i] = other.face() as u32;
                table[i + 1] = edge_index(shared) as u32;
            }
        }
        Ok(Self {
            radius: layout.radius(),
            quads: layout.quads(),
            words,
            table,
            cells: Vec::new(),
            holders: Vec::new(),
            cell_keys: Vec::new(),
            free_cells: Vec::new(),
            lookup: vec![EMPTY; words.lookup_len as usize * 2],
            slots: vec![[0; 4]; slots as usize],
            slot_cells: vec![Vec::new(); slots as usize],
            active: None,
            fill: 0,
            claimed: Vec::new(),
            peak_live: 0,
            peak_probe: 0,
            dirty_cells: Vec::new(),
            cell_dirty: Vec::new(),
            dirty_pairs: Vec::new(),
            pair_dirty: vec![false; words.lookup_len as usize],
        })
    }

    pub(crate) fn words(&self) -> PlacementWords {
        self.words
    }

    /// Cell ids whose contents changed since the last committed upload.
    pub(crate) fn dirty_cells(&self) -> &[u32] {
        &self.dirty_cells
    }

    /// Lookup pair indices whose contents changed since the last committed upload.
    pub(crate) fn dirty_pairs(&self) -> &[u32] {
        &self.dirty_pairs
    }

    pub(crate) fn cell_count(&self) -> u32 {
        self.cells.len() as u32
    }

    pub(crate) fn note_uploaded(&mut self) {
        for id in self.dirty_cells.drain(..) {
            self.cell_dirty[id as usize] = false;
        }
        for pair in self.dirty_pairs.drain(..) {
            self.pair_dirty[pair as usize] = false;
        }
    }

    pub(crate) fn live_cells(&self) -> u32 {
        (self.cells.len() - self.free_cells.len()) as u32
    }

    /// Live and peak cells, and the probe length a GPU lookup of each live key takes
    /// (1 when the first pair read is the key).
    pub(crate) fn stats(&self) -> PlacementStats {
        let mask = self.words.lookup_mask;
        let (mut sum, mut max, mut count) = (0u64, 0u32, 0u32);
        for (i, pair) in self.lookup.chunks_exact(2).enumerate() {
            if pair[0] == EMPTY {
                continue;
            }
            let probes = (i as u32).wrapping_sub(hash(pair[0], mask)) & mask;
            sum += u64::from(probes) + 1;
            max = max.max(probes + 1);
            count += 1;
        }
        PlacementStats {
            live: self.live_cells(),
            peak: self.peak_live,
            cap: self.words.cell_cap,
            slots: self.words.slot_capacity,
            declines: 0,
            probe_mean: if count == 0 { 0.0 } else { sum as f32 / count as f32 },
            probe_max: max,
            probe_peak: self.peak_probe,
        }
    }

    /// Starts filling `slot` with `key`: the cells its previous tile addressed are released.
    pub(crate) fn set_slot(&mut self, slot: u32, key: TileKey) {
        self.release_slot(slot);
        self.fill += 1;
        self.active = Some(slot);
        let (x, y) = key.xy();
        self.slots[slot as usize] = [key.face() as u32, u32::from(key.level()), x, y];
    }

    /// Gives back every cell `slot` holds. Cells nothing else holds leave the lookup.
    pub(crate) fn release_slot(&mut self, slot: u32) {
        if self.active == Some(slot) {
            self.active = None;
        }
        let mut held = std::mem::take(&mut self.slot_cells[slot as usize]);
        for id in held.drain(..) {
            let count = &mut self.holders[id as usize];
            *count -= 1;
            if *count == 0 {
                self.unlink(self.cell_keys[id as usize]);
                self.free_cells.push(id);
            }
        }
        self.slot_cells[slot as usize] = held;
    }

    pub(crate) fn slot_key(&self, slot: u32) -> [u32; 4] {
        self.slots[slot as usize]
    }

    pub(crate) fn slot_keys(&self) -> &[[u32; 4]] {
        &self.slots
    }

    pub(crate) fn ensure(&mut self, key: TileKey, x: u32, y: u32) -> Result<Address, FeatureError> {
        let owned = owner(key, x, y, self.quads, &self.table);
        let id = self.cell_id(owned.face, owned.x.cell, owned.y.cell)?;
        Ok(Address {
            face: owned.face,
            cell_x: owned.x.cell,
            cell_y: owned.y.cell,
            u: owned.x.t,
            v: owned.y.t,
            cell: id,
        })
    }

    /// Fixed position of a sample whose displaced height is `height` metres above the sphere.
    pub(crate) fn place(&self, address: Address, height: f32) -> Result<GpuPos, FeatureError> {
        eval(&self.cells[address.cell as usize], address.u, address.v, height)
    }

    /// Bytes of cells `[start, end)` in buffer order.
    pub(crate) fn cell_bytes(&self, start: u32, end: u32) -> &[u8] {
        let cells: &[Cell] = &self.cells;
        let bytes: &[u8] = bytemuck::cast_slice(cells);
        let from = start as usize * std::mem::size_of::<Cell>();
        let to = end as usize * std::mem::size_of::<Cell>();
        &bytes[from..to]
    }

    pub(crate) fn lookup_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.lookup)
    }

    pub(crate) fn table_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.table)
    }

    /// The cell for `key`, probing exactly as the vertex shader does.
    fn find(&self, key: u32) -> Option<u32> {
        let mask = self.words.lookup_mask;
        let mut i = hash(key, mask);
        for _ in 0..self.words.lookup_len {
            let found = self.lookup[i as usize * 2];
            if found == key {
                return Some(self.lookup[i as usize * 2 + 1]);
            }
            if found == EMPTY {
                return None;
            }
            i = (i + 1) & mask;
        }
        None
    }

    /// The cell for an address, held by the slot being filled. A cell is created on its
    /// first holder and released with its last.
    fn cell_id(&mut self, face: u8, cx: u32, cy: u32) -> Result<u32, FeatureError> {
        let slot = self.active.ok_or("terrain placement: no slot is being filled")?;
        let key = (u32::from(face) << 26) | (cx << 13) | cy;
        let id = match self.find(key) {
            Some(id) => id,
            None => self.create(key, face, cx, cy)?,
        };
        if self.claimed[id as usize] != self.fill {
            self.claimed[id as usize] = self.fill;
            self.holders[id as usize] += 1;
            self.slot_cells[slot as usize].push(id);
        }
        Ok(id)
    }

    fn create(&mut self, key: u32, face: u8, cx: u32, cy: u32) -> Result<u32, FeatureError> {
        let tile = TileKey::new(CubeFace::ALL[usize::from(face)], CELL_LEVEL, cx, cy)
            .ok_or("terrain placement cell is off the face")?;
        let cell = Cell::new(tile, self.radius)?;
        let id = match self.free_cells.pop() {
            Some(id) => {
                self.cells[id as usize] = cell;
                self.cell_keys[id as usize] = key;
                self.claimed[id as usize] = 0;
                id
            }
            None if (self.cells.len() as u32) < self.words.cell_cap => {
                self.cells.push(cell);
                self.holders.push(0);
                self.cell_keys.push(key);
                self.claimed.push(0);
                self.cell_dirty.push(false);
                self.cells.len() as u32 - 1
            }
            None => return Err(TableFull { cells: self.live_cells() }.into()),
        };
        self.mark_cell(id);
        let mask = self.words.lookup_mask;
        let home = hash(key, mask);
        let mut i = home;
        while self.lookup[i as usize * 2] != EMPTY {
            i = (i + 1) & mask;
        }
        self.peak_probe = self.peak_probe.max((i.wrapping_sub(home) & mask) + 1);
        self.lookup[i as usize * 2] = key;
        self.lookup[i as usize * 2 + 1] = id;
        self.mark_pair(i);
        self.peak_live = self.peak_live.max(self.live_cells());
        Ok(id)
    }

    /// Removes `key` and shifts back each later entry of its probe run that would otherwise
    /// be unreachable, so the table never holds a tombstone and a probe still ends at the
    /// first empty pair.
    fn unlink(&mut self, key: u32) {
        let mask = self.words.lookup_mask;
        let mut hole = hash(key, mask);
        while self.lookup[hole as usize * 2] != key {
            debug_assert_ne!(self.lookup[hole as usize * 2], EMPTY, "unlinking a missing cell");
            hole = (hole + 1) & mask;
        }
        let mut next = hole;
        loop {
            next = (next + 1) & mask;
            let moved = self.lookup[next as usize * 2];
            if moved == EMPTY {
                break;
            }
            let home = hash(moved, mask);
            // The entry stays if its home lies cyclically within (hole, next].
            let stays = if hole <= next { hole < home && home <= next } else { hole < home || home <= next };
            if !stays {
                self.lookup[hole as usize * 2] = moved;
                self.lookup[hole as usize * 2 + 1] = self.lookup[next as usize * 2 + 1];
                self.mark_pair(hole);
                hole = next;
            }
        }
        self.lookup[hole as usize * 2] = EMPTY;
        self.lookup[hole as usize * 2 + 1] = EMPTY;
        self.mark_pair(hole);
    }

    fn mark_cell(&mut self, id: u32) {
        if !std::mem::replace(&mut self.cell_dirty[id as usize], true) {
            self.dirty_cells.push(id);
        }
    }

    fn mark_pair(&mut self, pair: u32) {
        if !std::mem::replace(&mut self.pair_dirty[pair as usize], true) {
            self.dirty_pairs.push(pair);
        }
    }
}

/// Most distinct level-13 cells one patch of `level` can address: its own cells along each
/// axis (every sample of a coarse patch, two of a fine one) squared, plus the same count
/// along each of four edges whose owner is the neighbouring face, never more than its samples.
pub(crate) fn cells_per_patch(layout: Layout, level: u8) -> u32 {
    let quads = layout.quads();
    let along = if level >= CELL_LEVEL { 2 } else { quads.min(1 << (CELL_LEVEL - level)) + 1 };
    (along * along + 4 * along).min(layout.patch_len() as u32)
}

pub(crate) fn words_per_slot(layout: Layout) -> u32 {
    let channels = if layout.has_snow_state() { 3 } else { 1 };
    layout.patch_len() as u32 * channels
}

/// Bytes of one height page: bare ground, then optional packed snow. No positions.
pub(crate) fn page_stride(layout: Layout) -> usize {
    words_per_slot(layout) as usize * 4
}

fn edge_index(edge: Edge) -> usize {
    match edge {
        Edge::MinU => 0,
        Edge::MaxU => 1,
        Edge::MinV => 2,
        Edge::MaxV => 3,
    }
}

fn boundary_tile(face: CubeFace, edge: Edge) -> TileKey {
    let (x, y) = match edge {
        Edge::MinU => (0, 0),
        Edge::MaxU => (1, 0),
        Edge::MinV => (0, 0),
        Edge::MaxV => (0, 1),
    };
    TileKey::new(face, 1, x, y).expect("level-1 face edge")
}

#[derive(Clone, Copy)]
struct Axis {
    cell: u32,
    t: f32,
}

struct Owned {
    face: u8,
    x: Axis,
    y: Axis,
}

/// Same integer address the vertex shader computes. `s == 0` keeps a zero mask because
/// `1 << 0` is 1.
fn axis_of(level: u32, tile: u32, local: u32, quads: u32) -> Axis {
    if level >= u32::from(CELL_LEVEL) {
        let s = level - u32::from(CELL_LEVEL);
        let denom = quads << s;
        let mask = (1u32 << s) - 1;
        let mut cell = tile >> s;
        let mut offset = (tile & mask) * quads + local;
        if offset >= denom {
            cell += 1;
            offset -= denom;
        }
        if cell >= CELL_COUNT {
            return Axis { cell: CELL_COUNT - 1, t: 1.0 };
        }
        let fraction = offset as f32 / denom as f32;
        return Axis { cell, t: 2.0 * fraction - 1.0 };
    }
    let s = u32::from(CELL_LEVEL) - level;
    let scaled = local << s;
    let cell_in = scaled / quads;
    let rem = scaled - cell_in * quads;
    let cell = tile * (1u32 << s) + cell_in;
    if cell >= CELL_COUNT {
        return Axis { cell: CELL_COUNT - 1, t: 1.0 };
    }
    let fraction = rem as f32 / quads as f32;
    Axis { cell, t: 2.0 * fraction - 1.0 }
}

fn owner(key: TileKey, x: u32, y: u32, quads: u32, table: &[u32; 48]) -> Owned {
    let level = u32::from(key.level());
    let (tx, ty) = key.xy();
    let ax = axis_of(level, tx, x, quads);
    let ay = axis_of(level, ty, y, quads);
    let mut owned = Owned { face: key.face() as u8, x: ax, y: ay };
    let last = (1u32 << level) - 1;
    if tx == 0 && x == 0 {
        owned = consider(owned, key.face() as u8, 0, ay, table);
    }
    if tx == last && x == quads {
        owned = consider(owned, key.face() as u8, 1, ay, table);
    }
    if ty == 0 && y == 0 {
        owned = consider(owned, key.face() as u8, 2, ax, table);
    }
    if ty == last && y == quads {
        owned = consider(owned, key.face() as u8, 3, ax, table);
    }
    owned
}

fn consider(best: Owned, face: u8, edge: usize, along: Axis, table: &[u32; 48]) -> Owned {
    let row = (usize::from(face) * 4 + edge) * 2;
    let other = table[row] as u8;
    let shared = table[row + 1] as usize;
    if other >= best.face {
        return best;
    }
    let neg = Axis { cell: 0, t: -1.0 };
    let pos = Axis { cell: CELL_COUNT - 1, t: 1.0 };
    let (x, y) = match shared {
        0 => (neg, along),
        1 => (pos, along),
        2 => (along, neg),
        _ => (along, pos),
    };
    Owned { face: other, x, y }
}

fn hash(key: u32, mask: u32) -> u32 {
    let mut h = key.wrapping_mul(0x9E3779B1);
    h ^= h >> 16;
    h.wrapping_mul(0x85EBCA77) & mask
}

fn i32_rounded(value: f32) -> Result<i32, FeatureError> {
    if !value.is_finite() || value.abs() >= 2147483648.0 {
        return Err("terrain placement offset exceeds the local integer range".into());
    }
    Ok(value as i32)
}

fn eval(cell: &Cell, u: f32, v: f32, height: f32) -> Result<GpuPos, FeatureError> {
    let row = |i: usize| Vec3::new(cell.coefficients[i][0], cell.coefficients[i][1], cell.coefficients[i][2]);
    let radial = row(0);
    let du = row(1);
    let dv = row(2);
    let duu = row(3);
    let duv = row(4);
    let dvv = row(5);
    let delta = u * (du + u * duu + v * duv) + v * (dv + v * dvv);
    let bands = (height / 1024.0).round();
    let remainder = height - 1024.0 * bands;
    let inv_r = cell.coefficients[0][3];
    let small = delta + (remainder * radial + (height * inv_r) * delta);
    let unit = (4.0 * RESOLUTION) as f32;
    let band_i = i32_rounded(bands)?;
    let mut local = [0i32; 3];
    for axis in 0..3 {
        let steps = i32_rounded((small[axis] / unit).round())?;
        local[axis] = band_i
            .checked_mul(cell.band_steps[axis])
            .and_then(|scaled| scaled.checked_add(steps))
            .ok_or("terrain placement offset exceeds the local integer range")?;
    }
    Ok(cell.center.add_local(IVec3::from(local), 2))
}

impl Cell {
    fn new(key: TileKey, radius: f64) -> Result<Self, FeatureError> {
        let p = |i, j| {
            key.sample(i, j, 2)
                .map(|direction| direction * radius)
                .ok_or("terrain placement cell sample is not addressable")
        };
        let c = p(1, 1)?;
        let u = (p(2, 1)? - p(0, 1)?) * 0.5;
        let v = (p(1, 2)? - p(1, 0)?) * 0.5;
        let uu = (p(2, 1)? + p(0, 1)?) * 0.5 - c;
        let vv = (p(1, 2)? + p(1, 0)?) * 0.5 - c;
        let uv = (p(2, 2)? - p(0, 2)? - p(2, 0)? + p(0, 0)?) * 0.25;
        let scale = 1024.0 / (4.0 * RESOLUTION);
        let band = (c / radius * scale).round();
        let mut coefficients = [c / radius, u, v, uu, uv, vv].map(|axis| {
            let v = axis.as_vec3();
            [v.x, v.y, v.z, 0.0]
        });
        coefficients[0][3] = (1.0 / radius) as f32;
        Ok(Self {
            center: GpuPos::from_f64(c).map_err(|err| format!("terrain placement: {err}"))?,
            pad: [0; 2],
            coefficients,
            band_steps: [band.x as i32, band.y as i32, band.z as i32, 0],
        })
    }
}

#[cfg(test)]
mod tests {
    use bytemuck::Zeroable;

    use super::*;

    fn layout() -> Layout {
        Layout::new(6_371_000.0, 16).unwrap()
    }

    /// The lab's u64 address, used only to check the u32 formula's cell index.
    fn reference_cell(key: TileKey, x: u32, y: u32, quads: u32) -> (u8, u32, u32) {
        let count = u64::from(quads) << key.level();
        let (tx, ty) = key.xy();
        let i = u64::from(tx) * u64::from(quads) + u64::from(x);
        let j = u64::from(ty) * u64::from(quads) + u64::from(y);
        let mut owner = (key.face() as u8, i, j);
        for (edge, on_edge, along) in [
            (Edge::MinU, i == 0, j),
            (Edge::MaxU, i == count, j),
            (Edge::MinV, j == 0, i),
            (Edge::MaxV, j == count, i),
        ] {
            if !on_edge {
                continue;
            }
            let (other, shared) = key.neighbor(edge);
            let (a, b) = match shared {
                Edge::MinU => (0, along),
                Edge::MaxU => (count, along),
                Edge::MinV => (along, 0),
                Edge::MaxV => (along, count),
            };
            let candidate = (other.face() as u8, a, b);
            if candidate < owner {
                owner = candidate;
            }
        }
        let axis = |k: u64| ((k << 13) / count).min(8191) as u32;
        (owner.0, axis(owner.1), axis(owner.2))
    }

    // Two patches that share a dyadic sample must produce the same fixed position.
    // Independent origins are what opened the full-height cracks in the precision lab.
    #[test]
    fn shared_samples_decode_to_the_same_position() {
        let layout = layout();
        let quads = layout.quads();
        let mut placement = Placement::new(layout, 8, 4096).unwrap();
        placement.set_slot(0, TileKey::root(CubeFace::PosX));
        let agree = |placement: &mut Placement, a: TileKey, ax, ay, b: TileKey, bx, by, height: f32| {
            let left = placement.ensure(a, ax, ay).unwrap();
            let right = placement.ensure(b, bx, by).unwrap();
            assert_eq!(
                (left.face, left.cell_x, left.cell_y, left.u.to_bits(), left.v.to_bits()),
                (right.face, right.cell_x, right.cell_y, right.u.to_bits(), right.v.to_bits()),
                "address split between {a:?} ({ax},{ay}) and {b:?} ({bx},{by})"
            );
            let p = placement.place(left, height).unwrap();
            let q = placement.place(right, height).unwrap();
            assert_eq!(p, q, "position split at height {height}");
        };

        // A level-L vertex is the level-L+1 vertex at twice the face index.
        let refine = |tile: u32, local: u32, level: u8| -> (u32, u32) {
            let g = (u64::from(tile) * u64::from(quads) + u64::from(local)) * 2;
            let count = u64::from(quads) << (level + 1);
            if g == count {
                return ((1u32 << (level + 1)) - 1, quads);
            }
            ((g / u64::from(quads)) as u32, (g % u64::from(quads)) as u32)
        };
        let parent = TileKey::new(CubeFace::PosX, 2, 1, 1).unwrap();
        let (tx, ty) = parent.xy();
        for (x, y) in [(0, 0), (quads, 0), (0, quads), (quads, quads), (quads / 2, quads / 3)] {
            let (cx, lx) = refine(tx, x, parent.level());
            let (cy, ly) = refine(ty, y, parent.level());
            let child = TileKey::new(parent.face(), parent.level() + 1, cx, cy).unwrap();
            agree(&mut placement, parent, x, y, child, lx, ly, 1250.0);
        }

        // Adjacent patches of one level share the edge, including a face crossing below.
        for face in CubeFace::ALL {
            let left = TileKey::new(face, 3, 1, 2).unwrap();
            let right = TileKey::new(face, 3, 2, 2).unwrap();
            let below = TileKey::new(face, 3, 1, 1).unwrap();
            for step in 0..=quads {
                agree(&mut placement, left, quads, step, right, 0, step, 0.0);
                agree(&mut placement, left, step, 0, below, step, quads, -40.0);
            }
        }

        for face in CubeFace::ALL {
            let tile = TileKey::root(face);
            for edge in Edge::ALL {
                let (other, shared) = tile.neighbor(edge);
                for step in 0..=quads {
                    let (ax, ay) = match edge {
                        Edge::MinU => (0, step),
                        Edge::MaxU => (quads, step),
                        Edge::MinV => (step, 0),
                        Edge::MaxV => (step, quads),
                    };
                    let (bx, by) = match shared {
                        Edge::MinU => (0, step),
                        Edge::MaxU => (quads, step),
                        Edge::MinV => (step, 0),
                        Edge::MaxV => (step, quads),
                    };
                    agree(&mut placement, tile, ax, ay, other, bx, by, 80.0);
                }
            }
        }
    }

    #[test]
    fn cell_index_matches_the_wide_address_and_stays_near_the_sphere() {
        let layout = layout();
        let quads = layout.quads();
        let radius = layout.radius();
        let mut placement = Placement::new(layout, 4, 8192).unwrap();
        placement.set_slot(0, TileKey::root(CubeFace::PosX));
        let levels = [0u8, 1, 12, 13, 14, 20];
        for face in CubeFace::ALL {
            for level in levels {
                let last = (1u32 << level) - 1;
                let key = TileKey::new(face, level, 3.min(last), 5.min(last)).unwrap();
                for (x, y) in [(0, 0), (0, quads), (quads, 0), (quads / 2, quads / 3), (quads, quads)] {
                    let address = placement.ensure(key, x, y).unwrap();
                    let (owner, cx, cy) = reference_cell(key, x, y, quads);
                    assert_eq!((address.face, address.cell_x, address.cell_y), (owner, cx, cy));
                    let direction = key.sample(x, y, quads).unwrap();
                    for height in [-500.0f32, 0.0, 4_000.0] {
                        let got = placement.place(address, height).unwrap().to_f64();
                        let exact = direction * (radius + f64::from(height));
                        let miss = (got - exact).length();
                        assert!(
                            miss < 0.001,
                            "placement missed the sphere by {miss} m at {key:?} ({x},{y}) height {height}"
                        );
                    }
                }
            }
        }
    }

    /// What `Meshes::upload` does: copy only the changed cells and lookup pairs to a mirror.
    fn upload(placement: &mut Placement, lookup: &mut [u32], cells: &mut Vec<Cell>) {
        for &id in placement.dirty_cells() {
            if cells.len() <= id as usize {
                cells.resize(id as usize + 1, Zeroable::zeroed());
            }
            cells[id as usize] = placement.cells[id as usize];
        }
        for &pair in placement.dirty_pairs() {
            let at = pair as usize * 2;
            lookup[at..at + 2].copy_from_slice(&placement.lookup[at..at + 2]);
        }
        placement.note_uploaded();
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self, bound: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % u64::from(bound)) as u32
        }
    }

    fn sample_height(x: u32, y: u32) -> f32 {
        ((x * 7 + y * 13) % 50) as f32 * 31.0 - 200.0
    }

    // Before 2026-12-14 cells were never freed, so a flight past the table size stopped every
    // terrain view with "placement table is full". Replace slots with random tiles, touching
    // many times more cells than the table holds: it must never fill, each slot's cells must be
    // within the per-level bound, an upload of only the dirty entries must keep a GPU mirror
    // equal to the CPU table, and every live slot must decode as a fresh placement does.
    #[test]
    fn replaced_slots_free_their_cells_and_live_slots_decode_unchanged() {
        let layout = layout();
        let quads = layout.quads();
        let slots = 48u32;
        let cap = slots * cells_per_patch(layout, 0);
        let mut placement = Placement::new(layout, slots, cap).unwrap();
        let mut mirror_lookup = vec![EMPTY; placement.lookup.len()];
        let mut mirror_cells: Vec<Cell> = Vec::new();
        let mut touched = std::collections::HashSet::new();
        let mut rng = Lcg(7);
        let mut tiles: Vec<Option<TileKey>> = vec![None; slots as usize];
        let mut probe_peak = 0;
        for step in 0..4000 {
            let slot = rng.next(slots);
            let level = rng.next(21) as u8;
            let face = CubeFace::ALL[rng.next(6) as usize];
            let last = (1u32 << level) - 1;
            // Cluster half the tiles near a corner of a face so they share cells and edges.
            let clustered = rng.next(2) == 0;
            let (x, y) = if clustered {
                (rng.next(last.min(7) + 1), rng.next(last.min(7) + 1))
            } else {
                (rng.next(last.saturating_add(1)), rng.next(last.saturating_add(1)))
            };
            let key = TileKey::new(face, level, x, y).unwrap();
            placement.set_slot(slot, key);
            for sy in 0..=quads {
                for sx in 0..=quads {
                    let address = placement.ensure(key, sx, sy).expect("the table must not fill");
                    touched.insert((address.face, address.cell_x, address.cell_y));
                }
            }
            assert!(
                placement.slot_cells[slot as usize].len() as u32 <= cells_per_patch(layout, level),
                "{key:?} addressed more cells than the per-level bound"
            );
            tiles[slot as usize] = Some(key);
            if step % 7 == 0 {
                upload(&mut placement, &mut mirror_lookup, &mut mirror_cells);
            }
            probe_peak = probe_peak.max(placement.stats().probe_max);
        }
        assert!(
            touched.len() as u32 > 8 * cap,
            "the run addressed {} distinct cells; it must far exceed the {cap}-cell table",
            touched.len()
        );
        assert!(placement.stats().peak <= cap);

        // Reference counts: a live cell is held by exactly the slots whose lists name it.
        let mut counts = std::collections::HashMap::new();
        for list in &placement.slot_cells {
            for &id in list {
                *counts.entry(id).or_insert(0u32) += 1;
            }
        }
        assert_eq!(counts.len() as u32, placement.live_cells());
        assert!(counts.iter().all(|(&id, &n)| placement.holders[id as usize] == n));

        // The mirror holds what the uploads carried, after one last upload.
        upload(&mut placement, &mut mirror_lookup, &mut mirror_cells);
        assert_eq!(mirror_lookup, placement.lookup, "dirty pairs missed a lookup change");

        // Decode every live slot through the mirror with the shader's probe, and against a
        // placement that has only ever seen that tile.
        let mask = placement.words.lookup_mask;
        for (slot, key) in tiles.iter().enumerate() {
            let key = key.unwrap();
            let mut fresh = Placement::new(layout, 1, cells_per_patch(layout, 0)).unwrap();
            fresh.set_slot(0, key);
            for sy in 0..=quads {
                for sx in 0..=quads {
                    let owned = owner(key, sx, sy, quads, &placement.table);
                    let wanted = (u32::from(owned.face) << 26) | (owned.x.cell << 13) | owned.y.cell;
                    let mut i = hash(wanted, mask);
                    while mirror_lookup[i as usize * 2] != wanted {
                        assert_ne!(mirror_lookup[i as usize * 2], EMPTY, "slot {slot} lost a cell");
                        i = (i + 1) & mask;
                    }
                    let id = mirror_lookup[i as usize * 2 + 1];
                    let height = sample_height(sx, sy);
                    let got = eval(&mirror_cells[id as usize], owned.x.t, owned.y.t, height).unwrap();
                    let again = fresh.ensure(key, sx, sy).unwrap();
                    assert_eq!(got, fresh.place(again, height).unwrap(), "slot {slot} {key:?} ({sx},{sy})");
                }
            }
        }

        // Releasing every slot empties the table: no tombstone or cell is left behind.
        for slot in 0..slots {
            placement.release_slot(slot);
        }
        assert_eq!(placement.live_cells(), 0);
        assert!(placement.lookup.iter().all(|&word| word == EMPTY));
        eprintln!(
            "placement churn: {} distinct cells over a {cap}-cell table, peak live {}, probe peak {probe_peak}",
            touched.len(),
            placement.stats().peak
        );
    }
}
