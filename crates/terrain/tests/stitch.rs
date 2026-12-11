use std::collections::HashMap;

use lod::{CubeFace, Draw, Edge, TileKey};
use terrain::{BalancedCut, EdgeMask, Layout, patch_indices};

#[test]
fn every_stitch_mask_tiles_the_patch_with_only_the_expected_boundary_edges() {
    for quads in [2, 4, 16] {
        let layout = Layout::new(1.0, quads).unwrap();
        let coordinate = |i| (i % (quads + 1), i / (quads + 1));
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
            let indices = patch_indices(layout, mask);
            let mut edges = HashMap::new();
            let mut double_area = 0;
            for &[a, b, c] in indices.as_chunks::<3>().0 {
                assert!((c as usize) < layout.patch_len());
                let [(ax, ay), (bx, by), (cx, cy)] = [a, b, c]
                    .map(coordinate)
                    .map(|(x, y)| (i64::from(x), i64::from(y)));
                let area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                assert!(area > 0, "grid {quads}, mask {bits:b}: {a} {b} {c}");
                double_area += area;
                for (start, end) in [(a, b), (b, c), (c, a)] {
                    *edges
                        .entry((start.min(end), start.max(end)))
                        .or_insert(0u32) += 1;
                }
            }
            assert_eq!(double_area, i64::from(2 * quads * quads));
            let mut border = edges
                .into_iter()
                .filter_map(|(edge, count)| {
                    assert!(count == 1 || count == 2);
                    (count == 1).then_some(edge)
                })
                .collect::<Vec<_>>();
            let mut expected = Vec::new();
            for edge in Edge::ALL {
                let stride = if mask.contains(edge) { 2 } else { 1 };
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
            assert_eq!(border, expected);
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
fn a_dense_cut_has_no_overlapping_ancestors_or_neighbor_levels_more_than_one_apart() {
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
    let mut balance = BalancedCut::default();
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
                    assert!(tile.key.level() - key.level() <= 1);
                    assert_eq!(tile.stitches.contains(edge), key.level() < tile.key.level());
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
}
