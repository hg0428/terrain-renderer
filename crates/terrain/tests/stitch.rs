use std::collections::HashMap;

use lod::{CubeFace, Draw, Edge, TileKey};
use terrain::{BalancedCut, EdgeMask, Layout, patch_indices};

fn assert_mask_tiling(layout: Layout, mask: EdgeMask, label: String) {
    let quads = layout.quads();
    let coordinate = |i| (i % (quads + 1), i / (quads + 1));
    let indices = patch_indices(layout, mask);
    let mut edges = HashMap::new();
    let mut double_area = 0;
    for &[a, b, c] in indices.as_chunks::<3>().0 {
        assert!((c as usize) < layout.patch_len());
        let [(ax, ay), (bx, by), (cx, cy)] = [a, b, c]
            .map(coordinate)
            .map(|(x, y)| (i64::from(x), i64::from(y)));
        let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        assert!(area > 0, "{label}: {a} {b} {c}");
        double_area += area;
        for (start, end) in [(a, b), (b, c), (c, a)] {
            *edges
                .entry((start.min(end), start.max(end)))
                .or_insert(0u32) += 1;
        }
    }
    assert_eq!(double_area, i64::from(2 * quads * quads), "{label}");
    let mut border = edges
        .into_iter()
        .filter_map(|(edge, count)| {
            assert!(count == 1 || count == 2, "{label}");
            (count == 1).then_some(edge)
        })
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for edge in Edge::ALL {
        let stride = 1_usize << mask.difference(edge);
        let sample = |i| match edge {
            Edge::MinU => (0, i),
            Edge::MaxU => (quads, i),
            Edge::MinV => (i, 0),
            Edge::MaxV => (i, quads),
        };
        let index = |(x, y)| y * (quads + 1) + x;
        for base in (0..quads).step_by(stride) {
            expected.push((index(sample(base)), index(sample(base + stride as u32))));
        }
    }
    border.sort_unstable();
    expected.sort_unstable();
    assert_eq!(border, expected, "{label}");
}

#[test]
fn every_two_to_one_stitch_mask_tiles_the_patch_with_only_the_expected_boundary_edges() {
    for quads in [2, 4, 16] {
        let layout = Layout::new(1.0, quads).unwrap();
        for bits in 0..16 {
            let mask =
                Edge::ALL
                    .into_iter()
                    .enumerate()
                    .fold(EdgeMask::default(), |mask, (i, edge)| {
                        if bits & (1 << i) != 0 {
                            mask.with(edge)
                        } else {
                            mask
                        }
                    });
            assert_mask_tiling(layout, mask, format!("grid {quads}, mask {bits:b}"));
        }
    }
}

#[test]
fn every_exact_dyadic_stitch_ratio_tiles_the_patch_with_the_coarse_boundary_edges() {
    for quads in [2, 4, 16] {
        let layout = Layout::new(1.0, quads).unwrap();
        let base = quads.trailing_zeros() + 1;
        let combinations = base.pow(4);
        for encoded in 0..combinations {
            let mut remaining = encoded;
            let mut mask = EdgeMask::default();
            for edge in Edge::ALL {
                let difference = (remaining % base) as u8;
                remaining /= base;
                if difference != 0 {
                    mask = mask.with_difference(edge, difference);
                }
            }
            assert_mask_tiling(
                layout,
                mask,
                format!("grid {quads}, encoded transition {encoded}"),
            );
        }
    }
}

#[test]
fn a_deep_tile_across_a_cube_edge_coarsens_to_the_correct_transition() {
    let coarse = TileKey::root(CubeFace::PosX);
    for edge in Edge::ALL {
        let (other, shared) = coarse.neighbor(edge);
        let deep = match shared {
            Edge::MinU => (0, 2),
            Edge::MaxU => (7, 2),
            Edge::MinV => (2, 0),
            Edge::MaxV => (2, 7),
        };
        let deep = TileKey::new(other.face(), 3, deep.0, deep.1).unwrap();
        let expected = deep.parent().unwrap().parent().unwrap();
        let mut balance = BalancedCut::default();
        let draw = |key| Draw {
            key,
            error_pixels: 2.0,
        };
        let result = balance.build(&[draw(coarse), draw(deep)]);
        assert_eq!(result.len(), 2);
        let fine = result.iter().find(|node| node.key == expected).unwrap();
        assert!(fine.stitches.contains(shared));
        assert_eq!(
            result
                .iter()
                .find(|node| node.key == coarse)
                .unwrap()
                .stitches,
            EdgeMask::default()
        );
    }
}

#[test]
fn multi_level_transition_indices_use_bit_exact_shared_edge_vertices() {
    let quads = 16;
    let coarse = TileKey::new(CubeFace::PosZ, 5, 0, 0).unwrap();
    let fine = TileKey::new(CubeFace::PosZ, 8, 8, 0).unwrap();
    // The fine tile covers one eighth of the coarse edge, or two of the coarse patch's
    // sixteen sample intervals. Within the fine patch those coarse vertices are 0, 8, 16.
    for coarse_index in 0..=2 {
        let fine_index = coarse_index * 8;
        let coarse_sample = coarse
            .sample(quads, coarse_index, quads)
            .unwrap()
            .to_array()
            .map(f64::to_bits);
        let fine_sample = fine
            .sample(0, fine_index, quads)
            .unwrap()
            .to_array()
            .map(f64::to_bits);
        assert_eq!(fine_sample, coarse_sample);
    }
}

#[test]
fn multi_level_transition_vertices_are_bit_exact_across_cube_edges() {
    fn edge_sample(tile: TileKey, edge: Edge, along: u32, quads: u32) -> [u64; 3] {
        let (x, y) = match edge {
            Edge::MinU => (0, along),
            Edge::MaxU => (quads, along),
            Edge::MinV => (along, 0),
            Edge::MaxV => (along, quads),
        };
        tile.sample(x, y, quads)
            .unwrap()
            .to_array()
            .map(f64::to_bits)
    }

    let quads = 16;
    let coarse = TileKey::root(CubeFace::PosX);
    for edge in Edge::ALL {
        let (other, shared) = coarse.neighbor(edge);
        let along_tile = 2;
        let deep_xy = match shared {
            Edge::MinU => (0, along_tile),
            Edge::MaxU => (7, along_tile),
            Edge::MinV => (along_tile, 0),
            Edge::MaxV => (along_tile, 7),
        };
        let deep = TileKey::new(other.face(), 3, deep_xy.0, deep_xy.1).unwrap();
        // At level difference three, one fine tile spans two coarse-grid intervals.
        // They begin at coarse sample four because the tile is two eighths along the edge.
        for part in 0..=2 {
            let coarse_along = along_tile * 2 + part;
            let fine_along = part * 8;
            assert_eq!(
                edge_sample(deep, shared, fine_along, quads),
                edge_sample(coarse, edge, coarse_along, quads),
            );
        }
    }
}

#[test]
fn exact_multi_level_transitions_preserve_fine_selected_detail() {
    let layout = Layout::new(1.0, 16).unwrap();
    let coarse = TileKey::new(CubeFace::PosZ, 5, 0, 0).unwrap();
    // This level-8 tile shares its minimum-U edge with the level-5 tile: a three-level
    // transition. A sixteen-quad patch contains every eighth coarse-edge vertex exactly.
    let fine = TileKey::new(CubeFace::PosZ, 8, 8, 0).unwrap();
    let draw = |key| Draw {
        key,
        error_pixels: 2.0,
    };

    let mut balanced = BalancedCut::for_layout(layout);
    let result = balanced.build(&[draw(coarse), draw(fine)]);
    assert_eq!(result.len(), 2);
    let fine_output = result.iter().find(|tile| tile.key == fine).unwrap();
    assert_eq!(fine_output.stitches.difference(Edge::MinU), 3);
    assert_eq!(fine_output.stitches.difference(Edge::MaxU), 0);

    let mut historical = BalancedCut::default();
    let coarsened = historical.build(&[draw(coarse), draw(fine)]);
    assert!(
        coarsened
            .iter()
            .any(|tile| tile.key == TileKey::new(CubeFace::PosZ, 6, 2, 0).unwrap())
    );
    assert!(coarsened.iter().all(|tile| tile.key != fine));
}

fn pseudo_random_cut(seed: u64, splits: usize, max_level: u8) -> Vec<TileKey> {
    let mut tiles: Vec<_> = CubeFace::ALL.into_iter().map(TileKey::root).collect();
    let mut state = seed;
    for _ in 0..splits {
        let candidates: Vec<_> = tiles
            .iter()
            .enumerate()
            .filter_map(|(index, key)| (key.level() < max_level).then_some(index))
            .collect();
        if candidates.is_empty() {
            break;
        }
        state = state
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0xbf58_476d_1ce4_e5b9);
        let index = candidates[(state >> 32) as usize % candidates.len()];
        let key = tiles.swap_remove(index);
        tiles.extend(key.children().expect("candidate below the maximum level"));
    }
    tiles.sort_unstable();
    tiles
}

fn assert_exactly_covering_balanced_cut(
    input: &[TileKey],
    result: &[terrain::StitchedTile],
    max_difference: u8,
) {
    let find = |key| result.binary_search_by_key(&key, |tile| tile.key).ok();
    assert!(result.len() <= input.len());
    for tile in result {
        let mut ancestor = tile.key.parent();
        while let Some(key) = ancestor {
            assert!(find(key).is_none(), "overlapping ancestors in {result:?}");
            ancestor = key.parent();
        }
        assert!(
            input.iter().any(|&key| {
                let mut key = Some(key);
                while let Some(current) = key {
                    if current == tile.key {
                        return true;
                    }
                    key = current.parent();
                }
                false
            }),
            "balanced tile {:?} covers no input tile",
            tile.key
        );
    }
    for &key in input {
        let mut key = Some(key);
        while let Some(current) = key {
            if find(current).is_some() {
                break;
            }
            key = current.parent();
        }
        assert!(key.is_some(), "input tile is not covered by {result:?}");
    }
    for tile in result {
        for edge in Edge::ALL {
            let mut neighbor = Some(tile.key.neighbor(edge).0);
            let mut covering = None;
            while let Some(key) = neighbor {
                if find(key).is_some() {
                    covering = Some(key);
                    break;
                }
                neighbor = key.parent();
            }
            if let Some(neighbor) = covering {
                assert!(neighbor.level() <= tile.key.level());
                let difference = tile.key.level() - neighbor.level();
                assert!(
                    difference <= max_difference,
                    "{tile:?} has a {difference}-level {edge:?} transition"
                );
                assert_eq!(tile.stitches.difference(edge), difference);
            } else {
                // A finer neighbor does not use transition topology in this tile. Its own
                // edge is checked when iteration reaches that finer tile.
                assert_eq!(tile.stitches.difference(edge), 0);
            }
        }
    }
}

#[test]
fn pseudo_random_full_cuts_remain_exactly_covering_and_bounded() {
    for seed in 1..=8 {
        let input = pseudo_random_cut(seed, 160, 6);
        let draws: Vec<_> = input
            .iter()
            .map(|&key| Draw {
                key,
                error_pixels: 2.0,
            })
            .collect();
        let mut strict = BalancedCut::with_max_difference(1);
        let strict = strict.build(&draws).to_vec();
        let mut loose = BalancedCut::with_max_difference(4);
        let loose = loose.build(&draws).to_vec();
        assert_exactly_covering_balanced_cut(&input, &strict, 1);
        assert_exactly_covering_balanced_cut(&input, &loose, 4);
        assert!(
            loose.len() >= strict.len(),
            "the looser limit discarded detail: strict {}, loose {loose:?}",
            strict.len()
        );
    }
}

#[test]
fn a_dense_cut_has_no_overlapping_ancestors_or_neighbors_beyond_the_configured_difference() {
    let mut draws = Vec::new();
    let mut pending: Vec<_> = CubeFace::ALL.into_iter().map(TileKey::root).collect();
    while let Some(key) = pending.pop() {
        let (x, y) = key.xy();
        if key.face() != CubeFace::PosZ && key.level() < 6 && ((x + y) % 3 != 2 || y == 0) {
            pending.extend(key.children().unwrap());
        } else {
            draws.push(Draw {
                key,
                error_pixels: 2.0,
            });
        }
    }
    let original_order = draws.clone();
    for max_difference in [1, 4] {
        let mut balance = BalancedCut::with_max_difference(max_difference);
        let result = balance.build(&draws).to_vec();
        let find = |key| result.binary_search_by_key(&key, |tile| tile.key).ok();
        assert!(result.len() <= draws.len());
        for tile in &result {
            let mut ancestor = tile.key.parent();
            while let Some(key) = ancestor {
                assert!(find(key).is_none());
                ancestor = key.parent();
            }
            for edge in Edge::ALL {
                let mut neighbor = Some(tile.key.neighbor(edge).0);
                while let Some(key) = neighbor {
                    if find(key).is_some() {
                        let difference = tile.key.level() - key.level();
                        assert!(difference <= max_difference);
                        assert_eq!(tile.stitches.difference(edge), difference);
                        break;
                    }
                    neighbor = key.parent();
                }
            }
        }
        // The resulting coverage must include every region supplied by the input.
        for draw in &draws {
            let mut key = draw.key;
            while find(key).is_none() {
                key = key
                    .parent()
                    .expect("input tile not covered by balanced cut");
            }
        }
        draws.reverse();
        assert_eq!(result, balance.build(&draws));
        draws.clone_from(&original_order);
    }
}
