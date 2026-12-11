use std::collections::HashSet;

use lod::{Draw, Edge, TileKey};

use crate::Layout;

/// Fine edges which meet a neighbor one level coarser.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EdgeMask(u8);

impl EdgeMask {
    pub(crate) fn variant(self) -> usize {
        usize::from(self.0)
    }

    /// Adds the specified edge to the mask.
    pub fn with(self, edge: Edge) -> Self {
        Self(self.0 | Self::bit(edge))
    }

    /// Whether this edge uses the transition topology.
    pub fn contains(self, edge: Edge) -> bool {
        self.0 & Self::bit(edge) != 0
    }

    fn bit(edge: Edge) -> u8 {
        match edge {
            Edge::MinU => 1,
            Edge::MaxU => 2,
            Edge::MinV => 4,
            Edge::MaxV => 8,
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

/// Reusable scratch for balancing a terrain selection. A shared edge may differ by at most
/// one quadtree level. Balance is restored by coarsening using ancestors of the selected tiles,
/// so this step requests no extra data and cannot increase the number of drawn patches.
#[derive(Default)]
pub struct BalancedCut {
    tiles: HashSet<TileKey>,
    replacements: HashSet<TileKey>,
    output: Vec<StitchedTile>,
}

impl BalancedCut {
    /// Balances a cut returned by the LOD selector. Keep its ancestors resident until drawing
    /// has finished. The resulting patches may cover a superset of the conservatively culled
    /// input. Missing neighbors do not need a stitch. Results are sorted by address.
    pub fn build(&mut self, draws: &[Draw<TileKey>]) -> &[StitchedTile] {
        self.tiles.clear();
        self.tiles.extend(draws.iter().map(|draw| draw.key));

        loop {
            self.replacements.clear();
            for &tile in &self.tiles {
                if tile.level() < 2 {
                    continue;
                }
                for edge in Edge::ALL {
                    let adjacent = tile.neighbor(edge).0;
                    if self.tiles.contains(&adjacent) {
                        continue;
                    }
                    let grandparent = adjacent
                        .parent()
                        .and_then(TileKey::parent)
                        .expect("both same-level neighbors have a grandparent");
                    let Some(neighbor) = covering(&self.tiles, grandparent) else {
                        continue;
                    };
                    let wanted = neighbor.level() + 1;
                    let shift = tile.level() - wanted;
                    let (x, y) = tile.xy();
                    let parent = TileKey::new(tile.face(), wanted, x >> shift, y >> shift)
                        .expect("shifting a valid tile preserves its ancestor address");
                    self.replacements.insert(parent);
                }
            }
            if self.replacements.is_empty() {
                break;
            }

            let replacements = &self.replacements;
            self.tiles
                .retain(|&tile| covering(replacements, tile).is_none());
            self.tiles
                .extend(replacements.iter().copied().filter(|tile| {
                    tile.parent()
                        .is_none_or(|parent| covering(replacements, parent).is_none())
                }));
        }

        self.output.clear();
        self.output.extend(self.tiles.iter().map(|&tile| {
            let mut stitches = EdgeMask::default();
            for edge in Edge::ALL {
                if tile
                    .neighbor(edge)
                    .0
                    .parent()
                    .is_some_and(|adjacent| self.tiles.contains(&adjacent))
                {
                    stitches = stitches.with(edge);
                }
            }
            StitchedTile {
                key: tile,
                stitches,
            }
        }));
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
/// Odd vertices on marked edges are omitted. The remaining segments therefore match the
/// coarser neighbor's actual edges, without T-junctions or generated intermediate points.
/// Build each needed mask once and share the result across tiles with the same layout.
pub fn patch_indices(layout: Layout, stitches: EdgeMask) -> Vec<u32> {
    let quads = layout.quads();
    let index = |mut x: u32, mut y: u32| {
        if (x == 0 && stitches.contains(Edge::MinU))
            || (x == quads && stitches.contains(Edge::MaxU))
        {
            y -= y % 2;
        }
        if (y == 0 && stitches.contains(Edge::MinV))
            || (y == quads && stitches.contains(Edge::MaxV))
        {
            x -= x % 2;
        }
        y * (quads + 1) + x
    };
    let mut indices = Vec::with_capacity((quads * quads * 6) as usize);
    for y in 0..quads {
        for x in 0..quads {
            let a = index(x, y);
            let b = index(x + 1, y);
            let c = index(x, y + 1);
            let d = index(x + 1, y + 1);
            for [a, b, c] in [[a, b, d], [a, d, c]] {
                if a != b && b != c && a != c {
                    indices.extend_from_slice(&[a, b, c]);
                }
            }
        }
    }
    indices
}
