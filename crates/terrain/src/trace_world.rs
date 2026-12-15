//! Which resident tiles the path tracer exports beyond the raster draw set.
//!
//! The draw set is unchanged. Near tiles are that set. A skirt tile is a same-level
//! face neighbour whose bounds fall within a small multiple of a selected patch's own
//! diagonal (the bounding-sphere diameter), walked outward through resident tiles only.
//! A far tile is a coarser resident page that does not overlap anything already exported.
//! A tile with no resident mesh is counted and not invented.

use std::collections::VecDeque;

use foldhash::{HashSet, HashSetExt};
use lod::{Edge, Sphere, TileKey};

use crate::EdgeMask;

/// One tile and the sphere that encloses it, in body metres.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WorldTile {
    pub key: TileKey,
    pub bounds: Sphere,
}

/// The trace set split the way the export and the draw list consume it.
#[derive(Clone, Debug)]
pub(crate) struct WorldTrace {
    /// The draw set, in the order it was given. Not extended with skirt or far tiles.
    pub near: Vec<TileKey>,
    /// Same-level resident neighbours of the cut, outside `near`.
    pub skirt: Vec<TileKey>,
    /// Coarser resident pages that cover ground beyond the near set and the skirt.
    pub far: Vec<TileKey>,
    /// Skirt neighbours that were in range and had no resident mesh.
    pub absent_skirt: u32,
    /// Coarser pages beyond the skirt that were not resident.
    pub absent_far: u32,
    /// The tiles counted by `absent_skirt`, in walk order.
    pub missing_skirt: Vec<TileKey>,
    /// The tiles counted by `absent_far`, one coarse page each.
    pub missing_far: Vec<TileKey>,
}

/// How many of a selected patch's diagonals a skirt neighbour may stand off that patch.
/// Two diameters reaches past the first overlapping ring into the rings after it.
const SKIRT_DIAGONALS: f64 = 2.0;

/// Selects the world trace set. `drawn` is the raster cut. `resident` is every mesh slot.
/// `bounds_of` reads the catalog, including tiles that are not resident.
pub(crate) fn select_world(
    drawn: &[WorldTile],
    resident: &[WorldTile],
    mut bounds_of: impl FnMut(TileKey) -> Option<Sphere>,
) -> WorldTrace {
    let near: Vec<TileKey> = drawn.iter().map(|tile| tile.key).collect();
    let Some(max_level) = drawn.iter().map(|tile| tile.key.level()).max() else {
        return WorldTrace {
            near,
            skirt: Vec::new(),
            far: Vec::new(),
            absent_skirt: 0,
            absent_far: 0,
            missing_skirt: Vec::new(),
            missing_far: Vec::new(),
        };
    };

    let mut resident_keys = HashSet::with_capacity(resident.len());
    for tile in resident {
        resident_keys.insert(tile.key);
    }

    let mut trace = HashSet::with_capacity(drawn.len());
    let mut seen = HashSet::with_capacity(drawn.len());
    let mut queue = VecDeque::new();
    for tile in drawn {
        trace.insert(tile.key);
        seen.insert(tile.key);
        queue.push_back(tile.key);
    }

    let mut skirt = Vec::new();
    let mut absent_skirt = 0u32;
    let mut missing_skirt = Vec::new();
    while let Some(key) = queue.pop_front() {
        for edge in Edge::ALL {
            let (neighbour, _) = key.neighbor(edge);
            if !seen.insert(neighbour) {
                continue;
            }
            let Some(bounds) = bounds_of(neighbour) else { continue };
            if !in_skirt(neighbour, bounds, drawn) {
                continue;
            }
            // Already covered by a coarser exported tile. Do not stack a second surface.
            if ancestor_in(&trace, neighbour) {
                continue;
            }
            if !resident_keys.contains(&neighbour) {
                absent_skirt += 1;
                missing_skirt.push(neighbour);
                continue;
            }
            skirt.push(neighbour);
            trace.insert(neighbour);
            queue.push_back(neighbour);
        }
    }

    let mut covered = HashSet::new();
    for key in trace.iter().copied() {
        cover_ancestors(&mut covered, key);
    }

    let mut far_candidates: Vec<&WorldTile> = resident
        .iter()
        .filter(|tile| {
            tile.key.level() < max_level
                && !trace.contains(&tile.key)
                && !covered.contains(&tile.key)
                && !ancestor_in(&trace, tile.key)
        })
        .collect();
    far_candidates.sort_by(|a, b| b.key.level().cmp(&a.key.level()).then(a.key.cmp(&b.key)));
    let mut far = Vec::new();
    for tile in far_candidates {
        if trace.contains(&tile.key) || covered.contains(&tile.key) || ancestor_in(&trace, tile.key) {
            continue;
        }
        far.push(tile.key);
        trace.insert(tile.key);
        cover_ancestors(&mut covered, tile.key);
    }

    let mut absent_far = 0u32;
    let mut missing_far = Vec::new();
    let mut counted = HashSet::new();
    for key in near.iter().copied().chain(skirt.iter().copied()) {
        for edge in Edge::ALL {
            let (neighbour, _) = key.neighbor(edge);
            if trace.contains(&neighbour) {
                continue;
            }
            let Some(bounds) = bounds_of(neighbour) else { continue };
            if in_skirt(neighbour, bounds, drawn) {
                continue;
            }
            let Some(parent) = neighbour.parent() else { continue };
            if trace.contains(&parent) || covered.contains(&parent) || resident_keys.contains(&parent) {
                continue;
            }
            if counted.insert(parent) {
                absent_far += 1;
                missing_far.push(parent);
            }
        }
    }

    WorldTrace { near, skirt, far, absent_skirt, absent_far, missing_skirt, missing_far }
}

/// Stitch masks of `keys` against that set. A difference above `max_difference` is clamped
/// to what the patch grid can index.
pub(crate) fn stitch_masks(keys: &[TileKey], max_difference: u8) -> Vec<EdgeMask> {
    let mut tiles = HashSet::with_capacity(keys.len());
    tiles.extend(keys.iter().copied());
    keys.iter().map(|key| stitch_mask(*key, &tiles, max_difference)).collect()
}

fn stitch_mask(key: TileKey, tiles: &HashSet<TileKey>, max_difference: u8) -> EdgeMask {
    let mut mask = EdgeMask::default();
    for edge in Edge::ALL {
        let adjacent = key.neighbor(edge).0;
        let Some(neighbour) = covering(tiles, adjacent) else { continue };
        if neighbour.level() >= key.level() {
            continue;
        }
        let difference = (key.level() - neighbour.level()).min(max_difference);
        if difference > 0 {
            mask = mask.with_difference(edge, difference);
        }
    }
    mask
}

fn covering(tiles: &HashSet<TileKey>, mut key: TileKey) -> Option<TileKey> {
    loop {
        if tiles.contains(&key) {
            return Some(key);
        }
        key = key.parent()?;
    }
}

fn diagonal(bounds: Sphere) -> f64 {
    2.0 * bounds.radius()
}

fn gap(a: Sphere, b: Sphere) -> f64 {
    (a.center() - b.center()).length() - a.radius() - b.radius()
}

fn in_skirt(candidate: TileKey, bounds: Sphere, drawn: &[WorldTile]) -> bool {
    let level = candidate.level();
    drawn.iter().filter(|tile| tile.key.level() == level).any(|tile| {
        gap(bounds, tile.bounds) <= SKIRT_DIAGONALS * diagonal(tile.bounds)
    })
}

fn ancestor_in(set: &HashSet<TileKey>, mut key: TileKey) -> bool {
    while let Some(parent) = key.parent() {
        if set.contains(&parent) {
            return true;
        }
        key = parent;
    }
    false
}

fn cover_ancestors(covered: &mut HashSet<TileKey>, mut key: TileKey) {
    while let Some(parent) = key.parent() {
        if !covered.insert(parent) {
            break;
        }
        key = parent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use lod::CubeFace;

    fn key(level: u8, x: u32, y: u32) -> TileKey {
        TileKey::new(CubeFace::PosZ, level, x, y).unwrap()
    }

    fn at(level: u8, x: u32, y: u32) -> WorldTile {
        WorldTile {
            key: key(level, x, y),
            bounds: Sphere::new(DVec3::new(f64::from(x) * 10.0, f64::from(y) * 10.0, 0.0), 8.0).unwrap(),
        }
    }

    // Catches an off-frustum resident neighbour dropped from the trace set or merged into the draw set.
    #[test]
    fn off_frustum_resident_neighbour_is_traced_not_drawn() {
        let drawn = [at(2, 0, 0), at(2, 1, 0)];
        let off = at(2, 2, 0);
        let missing = at(2, 3, 0);
        let far = at(1, 0, 1);
        let root = WorldTile {
            key: TileKey::root(CubeFace::PosZ),
            bounds: Sphere::new(DVec3::ZERO, 40.0).unwrap(),
        };
        let resident = [drawn[0], drawn[1], off, far, root];
        let known = [drawn[0], drawn[1], off, missing, far, root];
        let set = select_world(&drawn, &resident, |key| known.iter().find(|tile| tile.key == key).map(|tile| tile.bounds));

        assert_eq!(set.near, vec![drawn[0].key, drawn[1].key], "the draw set is the near set");
        assert_eq!(set.skirt, vec![off.key]);
        assert!(!set.near.contains(&off.key));
        assert!(!set.far.contains(&off.key));
        assert_eq!(set.far, vec![far.key]);
        assert!(!set.near.contains(&far.key));
        assert!(!set.skirt.contains(&root.key) && !set.far.contains(&root.key));
        assert_eq!(set.absent_skirt, 1, "the in-range neighbour without a mesh is counted");
        assert_eq!(set.missing_skirt, vec![missing.key]);
        assert!(set.missing_far.is_empty());
        assert_eq!(set.absent_far, 0);
    }
}
