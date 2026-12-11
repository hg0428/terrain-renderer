use glam::DVec3;
use lod::{CubeFace, Edge, TileKey};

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

#[test]
fn cube_edges_are_reciprocal_and_have_identical_vertices() {
    for face in CubeFace::ALL {
        for level in 0..=3 {
            for x in 0..1 << level {
                for y in 0..1 << level {
                    let tile = TileKey::new(face, level, x, y).unwrap();
                    for edge in Edge::ALL {
                        let (neighbor, shared) = tile.neighbor(edge);
                        assert_eq!(neighbor.neighbor(shared), (tile, edge));
                        for sample in 0..=11 {
                            assert_eq!(
                                edge_sample(tile, edge, sample, 11),
                                edge_sample(neighbor, shared, sample, 11)
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn overlapping_parent_and_child_samples_are_exact() {
    for face in CubeFace::ALL {
        let parent = TileKey::new(face, 11, 2045, 1041).unwrap();
        for (i, child) in parent.children().unwrap().into_iter().enumerate() {
            assert_eq!(child.parent(), Some(parent));
            for y in (0..=20).step_by(2) {
                for x in (0..=20).step_by(2) {
                    let cx = (i as u32 % 2) * 10 + x / 2;
                    let cy = (i as u32 / 2) * 10 + y / 2;
                    let p = parent
                        .sample(cx, cy, 20)
                        .unwrap()
                        .to_array()
                        .map(f64::to_bits);
                    let c = child.sample(x, y, 20).unwrap().to_array().map(f64::to_bits);
                    assert_eq!(p, c);
                }
            }
        }
    }
}

#[test]
fn addresses_and_sample_indices_are_checked() {
    let face = CubeFace::PosY;
    assert!(TileKey::new(face, 0, 1, 0).is_none());
    assert!(TileKey::new(face, 31, 0, 0).is_none());
    let root = TileKey::root(face);
    assert_eq!(root.parent(), None);
    assert_eq!(root.sample(1, 1, 2), Some(DVec3::Y));
    let last = TileKey::new(face, 30, (1 << 30) - 1, (1 << 30) - 1).unwrap();
    assert!(last.children().is_none());
    assert!(last.sample(1, 1, u32::MAX).is_none());
    assert!(last.sample(3, 1, 2).is_none());
    assert!(last.sample(0, 0, 0).is_none());
}
