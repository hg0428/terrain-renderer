use std::collections::BTreeMap;

use glam::DVec3;
use lod::{
    Budget, DrawCost, Node, Quality, Residency, Selection, SelectionError, Selector, Source, Sphere,
};

#[derive(Default)]
struct Tree {
    capacity: Option<usize>,
    roots: Vec<u8>,
    nodes: BTreeMap<u8, (Node, Vec<u8>)>,
}

impl Tree {
    fn add(&mut self, key: u8, error: f64, residency: Residency, children: Vec<u8>) {
        self.nodes.insert(
            key,
            (
                Node {
                    bounds: Sphere::new(DVec3::ZERO, 1.0).unwrap(),
                    geometric_error: error,
                    cost: DrawCost {
                        draws: 1,
                        triangles: 24,
                    },
                    residency,
                },
                children,
            ),
        );
    }

    fn set_ready(&mut self, key: u8, residency: Residency) {
        self.nodes.get_mut(&key).unwrap().0.residency = residency;
    }
}

impl Source<u8> for Tree {
    fn replacement_capacity(&self) -> usize {
        self.capacity.unwrap_or(usize::MAX)
    }

    fn roots(&self) -> &[u8] {
        &self.roots
    }
    fn node(&self, key: u8) -> Option<Node> {
        self.nodes.get(&key).map(|entry| entry.0)
    }
    fn children(&self, key: u8) -> impl IntoIterator<Item = u8> {
        self.nodes[&key].1.iter().copied()
    }
}

const QUALITY: Quality = Quality {
    target_pixels: 2.0,
    hysteresis: 0.25,
};

fn keys(result: &Selection<u8>) -> Vec<u8> {
    result.draws.iter().map(|draw| draw.key).collect()
}

fn requests(result: &Selection<u8>) -> Vec<u8> {
    result.requests.iter().map(|request| request.key).collect()
}

fn select<'a>(selector: &'a mut Selector<u8>, tree: &Tree, budget: Budget) -> &'a Selection<u8> {
    selector
        .select(tree, QUALITY, budget, |_, node| Some(node.geometric_error))
        .unwrap()
}

#[test]
fn out_of_order_load_failure_and_eviction_keep_complete_coverage() {
    let mut tree = Tree::default();
    tree.roots.push(0);
    tree.add(0, 12.0, Residency::Ready, vec![1, 2, 3, 4]);
    for i in 1..=4 {
        tree.add(i, 1.0, Residency::Missing, Vec::new());
    }
    let mut selector = Selector::default();
    let budget = Budget {
        requests: 2,
        ..Budget::UNLIMITED
    };
    let initial = select(&mut selector, &tree, budget);
    assert_eq!(keys(initial), [0]);
    assert_eq!(requests(initial), [1, 2]);

    tree.set_ready(1, Residency::Pending);
    tree.set_ready(2, Residency::Ready);
    let waiting = select(&mut selector, &tree, budget);
    assert_eq!(keys(waiting), [0]);
    assert_eq!(requests(waiting), [3, 4]);

    tree.set_ready(1, Residency::Unavailable);
    let failed = select(&mut selector, &tree, budget);
    assert_eq!(keys(failed), [0]);
    assert!(failed.requests.is_empty());

    tree.set_ready(1, Residency::Missing);
    tree.set_ready(4, Residency::Ready);
    tree.set_ready(3, Residency::Ready);
    let retry = select(&mut selector, &tree, budget);
    assert_eq!(keys(retry), [0]);
    assert_eq!(requests(retry), [1]);

    tree.set_ready(1, Residency::Ready);
    let fine = select(&mut selector, &tree, budget);
    assert_eq!(keys(fine), [1, 2, 3, 4]);
    assert_eq!(
        fine.cost,
        DrawCost {
            draws: 4,
            triangles: 96
        }
    );
    assert!(fine.requests.is_empty());

    // Even an offscreen sibling must be ready. A subsequent camera move may reveal it.
    tree.set_ready(3, Residency::Missing);
    let evicted = selector
        .select(&tree, QUALITY, budget, |key, node| {
            (key != 3).then_some(node.geometric_error)
        })
        .unwrap();
    assert_eq!(keys(evicted), [0]);
    assert_eq!(requests(evicted), [3]);
}

#[test]
fn shared_draw_budgets_favor_the_highest_error_regardless_of_root_order() {
    let mut tree = Tree::default();
    tree.roots.extend([10, 20]);
    tree.add(10, 2.5, Residency::Ready, vec![11, 12]);
    tree.add(20, 3.5, Residency::Ready, vec![21, 22]);
    for leaf in [11, 12, 21, 22] {
        tree.add(leaf, 1.0, Residency::Ready, Vec::new());
    }
    let mut selector = Selector::default();
    for draw in [
        DrawCost {
            draws: 3,
            triangles: 200,
        },
        DrawCost {
            draws: 50,
            triangles: 72,
        },
    ] {
        let budget = Budget {
            draw,
            ..Budget::UNLIMITED
        };
        let result = select(&mut selector, &tree, budget);
        assert_eq!(keys(result), [10, 21, 22]);
        // A rejected sibling group can leave capacity unused.
        assert_eq!(result.draw_limited, draw.draws == 3);
        assert_eq!(result.triangle_limited, draw.triangles == 72);
        tree.roots.reverse();
        assert_eq!(keys(select(&mut selector, &tree, budget)), [10, 21, 22]);
    }
    let budget = Budget {
        checks: 0,
        ..Budget::UNLIMITED
    };
    assert_eq!(keys(select(&mut selector, &tree, budget)), [10, 20]);
}

#[test]
fn refine_and_coarsen_have_separate_thresholds() {
    let mut tree = Tree::default();
    tree.roots.push(10);
    tree.add(10, 2.1, Residency::Ready, vec![11, 12]);
    tree.add(11, 0.7, Residency::Ready, Vec::new());
    tree.add(12, 0.6, Residency::Ready, Vec::new());
    let mut selector = Selector::default();
    assert_eq!(
        keys(select(&mut selector, &tree, Budget::UNLIMITED)),
        [11, 12]
    );
    tree.nodes.get_mut(&10).unwrap().0.geometric_error = 1.7;
    assert_eq!(
        keys(select(&mut selector, &tree, Budget::UNLIMITED)),
        [11, 12]
    );
    tree.nodes.get_mut(&10).unwrap().0.geometric_error = 1.4;
    assert_eq!(keys(select(&mut selector, &tree, Budget::UNLIMITED)), [10]);
    tree.nodes.get_mut(&10).unwrap().0.geometric_error = 1.7;
    assert_eq!(keys(select(&mut selector, &tree, Budget::UNLIMITED)), [10]);
}

#[test]
fn request_budget_keeps_the_highest_priority_even_if_discovered_later() {
    let mut tree = Tree::default();
    tree.roots.extend([0, 30]);
    tree.add(0, 10.0, Residency::Ready, vec![2, 1]);
    tree.add(30, 5.0, Residency::Ready, vec![31]);
    tree.add(31, 16.0, Residency::Ready, vec![34, 33, 32]);
    for key in [1, 2, 32, 33, 34] {
        tree.add(key, 0.8, Residency::Missing, Vec::new());
    }
    let mut selector = Selector::default();
    let budget = Budget {
        requests: 2,
        ..Budget::UNLIMITED
    };
    let result = select(&mut selector, &tree, budget);
    assert_eq!(keys(result), [0, 31]);
    assert_eq!(requests(result), [32, 33]);
    assert!(
        result
            .requests
            .iter()
            .all(|request| request.parent == 31 && request.priority_pixels == 16.0)
    );
}

#[test]
fn rejects_missing_coverage_invalid_metadata_and_cycles() {
    let mut tree = Tree::default();
    tree.roots.push(7);
    let mut selector = Selector::default();
    let project = |_, node: &Node| Some(node.geometric_error);
    assert!(matches!(
        selector.select(&tree, QUALITY, Budget::UNLIMITED, project),
        Err(SelectionError::MissingMetadata(7))
    ));
    tree.add(7, 8.0, Residency::Pending, vec![7]);
    assert!(matches!(
        selector.select(&tree, QUALITY, Budget::UNLIMITED, project),
        Err(SelectionError::UnreadyRoot(7))
    ));
    tree.set_ready(7, Residency::Ready);
    assert!(matches!(
        selector.select(&tree, QUALITY, Budget::UNLIMITED, project),
        Err(SelectionError::RepeatedKey(7))
    ));
    let budget = Budget {
        draw: DrawCost {
            draws: 1,
            triangles: 0,
        },
        ..Budget::UNLIMITED
    };
    assert!(matches!(
        selector.select(&tree, QUALITY, budget, project),
        Err(SelectionError::InsufficientRootBudget(DrawCost {
            draws: 1,
            triangles: 24
        }))
    ));
    assert!(matches!(
        selector.select(&tree, QUALITY, Budget::UNLIMITED, |_, _| Some(f64::NAN)),
        Err(SelectionError::InvalidError(7))
    ));
}

// The summit return turn evicted siblings while filling another replacement group.
#[test]
fn pending_and_ready_replacements_share_one_capacity_limit() {
    let mut tree = Tree { roots: vec![0, 1], capacity: Some(1), ..Tree::default() };
    tree.add(0, 12.0, Residency::Ready, vec![2, 3]);
    tree.add(1, 6.0, Residency::Ready, vec![4, 5]);
    for key in 2..=5 {
        tree.add(key, 1.0, Residency::Ready, Vec::new());
    }
    tree.set_ready(3, Residency::Missing);
    let mut selector = Selector::default();
    let pending = select(&mut selector, &tree, Budget::UNLIMITED);
    assert_eq!(pending.replacements, [0]);
    assert_eq!(requests(pending), [3]);
    assert_eq!(keys(pending), [0, 1]);
    assert_eq!(pending.declined, 1);

    tree.set_ready(3, Residency::Ready);
    let ready = select(&mut selector, &tree, Budget::UNLIMITED);
    assert_eq!(ready.replacements, [0]);
    assert_eq!(keys(ready), [1, 2, 3]);
    assert_eq!(ready.declined, 1);
    assert!(ready.requests.is_empty());
}

// On a turn, a full request queue reserved hundreds of missing groups over usable detail.
#[test]
fn unrequested_groups_leave_room_for_ready_splits_but_pending_groups_stay_protected() {
    let mut tree = Tree { roots: vec![0, 1, 2], capacity: Some(2), ..Tree::default() };
    for root in 0..3 {
        let first = 3 + root * 2;
        tree.add(root, 12.0 - f64::from(root), Residency::Ready, vec![first, first + 1]);
        tree.add(first, 1.0, Residency::Ready, Vec::new());
        tree.add(first + 1, 1.0, Residency::Ready, Vec::new());
    }
    tree.set_ready(4, Residency::Missing);
    tree.set_ready(6, Residency::Missing);
    let budget = Budget { requests: 1, ..Budget::UNLIMITED };
    let mut selector = Selector::default();
    let cut = select(&mut selector, &tree, budget);
    assert_eq!(requests(cut), [4]);
    assert_eq!(cut.replacements, [0, 2]);
    assert_eq!(keys(cut), [0, 1, 7, 8]);
    tree.set_ready(6, Residency::Pending);
    let waiting = select(&mut selector, &tree, budget);
    assert_eq!(waiting.replacements, [0, 1]);
    assert_eq!(keys(waiting), [0, 1, 2]);
}

// The ledge lost detail when a shallow neighbor below the pixel threshold blocked stitching.
#[test]
fn supporting_splits_share_budgets_and_keep_pending_coverage() {
    let mut tree = Tree::default();
    tree.roots.extend([10, 20]);
    tree.add(10, 0.2, Residency::Ready, vec![11, 12]);
    tree.add(11, 0.1, Residency::Ready, vec![13]);
    tree.add(12, 0.1, Residency::Missing, vec![]);
    tree.add(13, 0.0, Residency::Ready, vec![]);
    tree.add(20, 3.0, Residency::Ready, vec![21]);
    tree.add(21, 0.0, Residency::Ready, vec![]);
    let mut selector = Selector::default();
    let mut run = |tree: &Tree, budget| {
        let mut last = Vec::new();
        let cut = selector.select_with_support(
            tree, QUALITY, budget, |_, node| Some(node.geometric_error),
            |draws, nominate| {
                last = draws.iter().map(|d| d.key).collect();
                assert!(last.contains(&21));
                for key in [10, 10, 11, 21] {
                    nominate(key);
                }
            },
        ).unwrap();
        last.sort_unstable();
        assert_eq!(last, keys(cut));
        (keys(cut), requests(cut), cut.cost.draws)
    };
    let all = Budget::UNLIMITED;
    assert_eq!(run(&tree, all), (vec![10, 21], vec![12], 2));
    tree.set_ready(12, Residency::Ready);
    let tight = Budget { draw: DrawCost { draws: 2, triangles: 72 }, ..all };
    assert_eq!(run(&tree, tight), (vec![10, 21], vec![], 2));
    assert_eq!(run(&tree, Budget { checks: 2, ..all }), (vec![11, 12, 21], vec![], 3));
    assert_eq!(run(&tree, all), (vec![12, 13, 21], vec![], 3));
}
