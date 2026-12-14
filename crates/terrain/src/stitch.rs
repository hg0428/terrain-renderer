use foldhash::{HashSet, HashSetExt};
use lod::{Draw, Edge, TileKey};

use crate::Layout;

/// Fine edges which meet a coarser neighbor. Each edge stores the neighbor's level
/// difference, so the transition can use every dyadic vertex representable in the patch grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EdgeMask(u16);

impl EdgeMask {
    /// Marks the specified edge as meeting a neighbor one level coarser.
    pub fn with(self, edge: Edge) -> Self {
        self.with_difference(edge, 1)
    }

    /// Marks the specified edge as meeting a neighbor `difference` levels coarser.
    ///
    /// The difference must fit in four bits. [`crate::Layout`] additionally limits it to
    /// `log2(quads)` for exact indexing; higher differences have no coarse vertices inside a
    /// fine patch edge and therefore cannot be stitched by sharing grid vertices.
    pub fn with_difference(self, edge: Edge, difference: u8) -> Self {
        assert!(
            difference < 16,
            "edge level difference must fit in four bits"
        );
        let shift = Self::shift(edge);
        Self((self.0 & !(0xf << shift)) | (u16::from(difference) << shift))
    }

    /// Whether this edge uses transition topology.
    pub fn contains(self, edge: Edge) -> bool {
        self.difference(edge) != 0
    }

    /// How many quadtree levels coarser the neighbor on this edge is. Zero means the edge
    /// does not use transition topology.
    pub fn difference(self, edge: Edge) -> u8 {
        (self.0 >> Self::shift(edge)) as u8 & 0xf
    }

    fn shift(edge: Edge) -> u16 {
        match edge {
            Edge::MinU => 0,
            Edge::MaxU => 4,
            Edge::MinV => 8,
            Edge::MaxV => 12,
        }
    }
}

/// One drawable patch and its edge transition requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StitchedTile {
    /// Tile address.
    pub key: TileKey,
    /// Fine edges that use the coarser grid's exact samples.
    pub stitches: EdgeMask,
}

/// Reusable scratch for balancing a terrain selection. Shared edges may differ by a bounded
/// number of quadtree levels. Balance is restored by coarsening using ancestors of the selected
/// tiles, so this step requests no extra data and cannot increase the number of drawn patches.
pub struct BalancedCut {
    max_difference: u8,
    tiles: HashSet<TileKey>,
    replacements: HashSet<TileKey>,
    output: Vec<StitchedTile>,
}

impl Default for BalancedCut {
    /// The conservative historical limit. Rendered terrain uses [`Self::for_layout`], which
    /// permits every transition ratio exactly representable by the patch grid.
    fn default() -> Self {
        Self::with_max_difference(1)
    }
}

impl BalancedCut {
    /// Creates a balancer allowing neighbors to differ by at most `max_difference` levels.
    ///
    /// When the result is indexed with [`patch_indices`], the limit must not exceed
    /// `log2(layout.quads())`; [`Self::for_layout`] derives that exact limit automatically.
    pub fn with_max_difference(max_difference: u8) -> Self {
        assert!(
            max_difference != 0,
            "terrain stitching requires one level of transition"
        );
        Self {
            max_difference,
            tiles: HashSet::new(),
            replacements: HashSet::new(),
            output: Vec::new(),
        }
    }

    /// Creates a balancer whose limit is the largest exactly indexable ratio for `layout`.
    /// Coarse edge vertices are present in a fine patch only when the level difference does
    /// not exceed `log2(layout.quads())`.
    pub fn for_layout(layout: Layout) -> Self {
        Self::with_max_difference(layout.quads().trailing_zeros() as u8)
    }

    /// The neighbor level difference this balancer preserves before coarsening.
    pub fn max_difference(&self) -> u8 {
        self.max_difference
    }

    /// Balances a cut returned by the LOD selector. Keep its ancestors resident until drawing
    /// has finished. The resulting patches may cover a superset of the conservatively culled
    /// input. Missing neighbors do not need a stitch. Results are sorted by address.
    pub fn build(&mut self, draws: &[Draw<TileKey>]) -> &[StitchedTile] {
        self.inspect(draws, |_| {});
        self.finish()
    }

    // Only original draws have refinable neighbors. Reuse the last inspection's
    // masks and fallback ancestors once the selector exhausts useful splits.
    pub(crate) fn inspect(&mut self, draws: &[Draw<TileKey>], nominate: impl FnMut(TileKey)) {
        self.tiles.clear();
        self.tiles.extend(draws.iter().map(|draw| draw.key));
        self.scan(nominate);
    }

    fn scan(&mut self, mut nominate: impl FnMut(TileKey)) {
        self.replacements.clear();
        // The last balance pass already has the exact neighbours needed for
        // stitching. Discard tentative masks only when the cut actually changes.
        self.output.clear();
        for &tile in &self.tiles {
            let mut stitches = EdgeMask::default();
            for edge in Edge::ALL {
                let adjacent = tile.neighbor(edge).0;
                let Some(neighbor) = covering(&self.tiles, adjacent) else {
                    continue;
                };
                if neighbor.level() >= tile.level() {
                    continue;
                }
                let difference = tile.level() - neighbor.level();
                if difference <= self.max_difference {
                    stitches = stitches.with_difference(edge, difference);
                    continue;
                }
                nominate(neighbor);
                let wanted = neighbor.level() + self.max_difference;
                let shift = tile.level() - wanted;
                let (x, y) = tile.xy();
                let parent = TileKey::new(tile.face(), wanted, x >> shift, y >> shift)
                    .expect("shifting a valid tile preserves its ancestor address");
                self.replacements.insert(parent);
            }
            self.output.push(StitchedTile {
                key: tile,
                stitches,
            });
        }
    }

    pub(crate) fn finish(&mut self) -> &[StitchedTile] {
        while !self.replacements.is_empty() {
            let replacements = &self.replacements;
            self.tiles
                .retain(|&tile| covering(replacements, tile).is_none());
            self.tiles
                .extend(replacements.iter().copied().filter(|tile| {
                    tile.parent()
                        .is_none_or(|parent| covering(replacements, parent).is_none())
                }));
            self.scan(|_| {});
        }

        self.output.sort_unstable_by_key(|tile| tile.key);
        &self.output
    }
}

fn covering(tiles: &HashSet<TileKey>, mut key: TileKey) -> Option<TileKey> {
    loop {
        if tiles.contains(&key) {
            return Some(key);
        }
        key = key.parent()?;
    }
}

/// Triangle indices into a patch's row-major vertex grid, with counter-clockwise winding.
/// Vertices on marked edges are omitted unless they coincide with the coarser neighbor's
/// dyadic grid. The remaining segments therefore match the coarse edge exactly, without
/// T-junctions or generated intermediate points. Build each needed mask once and share the
/// result across tiles with the same layout.
///
/// Panics if a marked level difference exceeds `log2(layout.quads())`: such a transition has
/// no exact representation in this patch's static vertex grid and must be prevented by
/// [`BalancedCut::for_layout`].
pub fn patch_indices(layout: Layout, stitches: EdgeMask) -> Vec<u32> {
    let mut indices = Vec::with_capacity((layout.quads() * layout.quads() * 6) as usize);
    emit_triangles(layout, stitches, |triangle| {
        indices.extend_from_slice(&triangle)
    });
    indices
}

pub(crate) fn emit_triangles(layout: Layout, stitches: EdgeMask, mut emit: impl FnMut([u32; 3])) {
    let quads = layout.quads();
    let max_difference = quads.trailing_zeros() as u8;
    for edge in Edge::ALL {
        assert!(
            stitches.difference(edge) <= max_difference,
            "edge transition exceeds the exact dyadic vertices in a {quads}-quad patch"
        );
    }
    let stride = |edge: Edge| 1_u32 << stitches.difference(edge);
    let index = |mut x: u32, mut y: u32| {
        if x == 0 {
            y -= y % stride(Edge::MinU);
        } else if x == quads {
            y -= y % stride(Edge::MaxU);
        }
        if y == 0 {
            x -= x % stride(Edge::MinV);
        } else if y == quads {
            x -= x % stride(Edge::MaxV);
        }
        y * (quads + 1) + x
    };
    for y in 0..quads {
        for x in 0..quads {
            let a = index(x, y);
            let b = index(x + 1, y);
            let c = index(x, y + 1);
            let d = index(x + 1, y + 1);
            // Alternate quad diagonals (diamond triangulation) so diagonal alpine
            // ridges do not form uniform sawtooth stairsteps along one grid axis.
            let tris = if (x + y) & 1 == 0 {
                [[a, b, d], [a, d, c]]
            } else {
                [[a, b, c], [b, d, c]]
            };
            for [a, b, c] in tris {
                if a != b && b != c && a != c {
                    emit([a, b, c]);
                }
            }
        }
    }
}
