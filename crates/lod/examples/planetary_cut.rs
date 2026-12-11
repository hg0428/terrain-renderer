//! Reproducible orbit-to-ground traversal, including a second view and delayed residency.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use glam::{DQuat, DVec3};
use lod::{
    Budget, CubeFace, DrawCost, Node, PerspectiveView, Quality, Residency, Selector, Source,
    Sphere, TileKey, max_projected_error,
};

const RADIUS: f64 = 6_371_000.0;
const PATCH_QUADS: u32 = 8;
const MAX_LEVEL: u8 = 18;
const FRAMES: u32 = 360;
const BUDGET: Budget = Budget {
    draw: DrawCost {
        draws: 1_536,
        triangles: 196_608,
    },
    checks: 2_048,
    requests: 32,
};

struct Planet {
    roots: [TileKey; 6],
    resident: HashSet<TileKey>,
    pending: HashMap<TileKey, u32>,
}

impl Planet {
    fn advance(&mut self, frame: u32) {
        self.pending.retain(|&key, ready_at| {
            if frame >= *ready_at {
                self.resident.insert(key);
                false
            } else {
                true
            }
        });
    }
}

impl Source<TileKey> for Planet {
    fn roots(&self) -> &[TileKey] {
        &self.roots
    }

    fn node(&self, key: TileKey) -> Option<Node> {
        let center = key.sample(1, 1, 2)? * RADIUS;
        let divisions = f64::from(1 << u32::from(key.level()));
        // On [-1, 1] the tangent warp has a slope <= π/2. Projecting the cube face onto a
        // unit sphere cannot increase those distances, since the cube plane is a unit away.
        let angular_extent = std::f64::consts::FRAC_PI_2 * std::f64::consts::SQRT_2 / divisions;
        let radius = RADIUS * angular_extent.min(2.0);
        let sample_angle = angular_extent * 2.0 / f64::from(PATCH_QUADS);
        let residency = if key.level() == 0 || self.resident.contains(&key) {
            Residency::Ready
        } else if self.pending.contains_key(&key) {
            Residency::Pending
        } else {
            Residency::Missing
        };
        Some(Node {
            bounds: Sphere::new(center, radius)?,
            // Smooth sphere proxy using the chord sagitta, expressed without cancellation.
            geometric_error: 2.0 * RADIUS * (sample_angle * 0.25).sin().powi(2),
            cost: DrawCost {
                draws: 1,
                triangles: (2 * PATCH_QUADS * PATCH_QUADS).into(),
            },
            residency,
        })
    }

    fn children(&self, key: TileKey) -> impl IntoIterator<Item = TileKey> {
        key.children()
            .into_iter()
            .flatten()
            .filter(move |_| key.level() < MAX_LEVEL)
    }
}

fn camera(altitude: f64, size: (u32, u32)) -> PerspectiveView {
    PerspectiveView::new(
        DVec3::X * (RADIUS + altitude),
        DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2),
        std::f64::consts::FRAC_PI_3,
        size,
        0.05,
    )
    .unwrap()
}

fn main() {
    let mut planet = Planet {
        roots: CubeFace::ALL.map(TileKey::root),
        resident: HashSet::new(),
        pending: HashMap::new(),
    };
    let mut selector = Selector::default();
    let orbit = camera(12_000_000.0, (640, 360));
    let quality = Quality {
        target_pixels: 1.5,
        hysteresis: 0.15,
    };
    let mut times = Vec::new();
    let mut deepest = 0;
    let mut first_near_detail = None;
    let mut peak_tiles = 0;

    for frame in 0..FRAMES {
        planet.advance(frame);
        let t = (f64::from(frame) / 240.0).min(1.0);
        let altitude = 12_000_000.0 * (12.0f64 / 12_000_000.0).powf(t);
        let views = [camera(altitude, (1920, 1080)), orbit];
        let start = Instant::now();
        let selection = selector
            .select(&planet, quality, BUDGET, |_, node| {
                max_projected_error(&views, node.bounds, node.geometric_error)
            })
            .unwrap();
        times.push(start.elapsed().as_secs_f64() * 1_000.0);

        assert!(!selection.draws.is_empty());
        assert!(
            selection.cost.draws <= BUDGET.draw.draws
                && selection.cost.triangles <= BUDGET.draw.triangles
        );
        assert!(selection.requests.len() <= BUDGET.requests);
        for draw in &selection.draws {
            assert_eq!(planet.node(draw.key).unwrap().residency, Residency::Ready);
            let mut ancestor = draw.key.parent();
            while let Some(key) = ancestor {
                assert!(
                    selection
                        .draws
                        .binary_search_by_key(&key, |draw| draw.key)
                        .is_err()
                );
                ancestor = key.parent();
            }
            deepest = deepest.max(draw.key.level());
            if draw.key.level() >= 12 {
                first_near_detail.get_or_insert(frame);
            }
        }
        peak_tiles = peak_tiles.max(selection.draws.len());
        for request in &selection.requests {
            let (x, y) = request.key.xy();
            let delay = 2 + (x ^ y) % 5;
            assert!(planet.pending.insert(request.key, frame + delay).is_none());
        }
    }

    assert!(
        first_near_detail.is_some(),
        "the camera path should stream detail to at least level 12"
    );
    times.sort_unstable_by(f64::total_cmp);
    println!("{FRAMES} frames, two views, simulated 2–6 frame tile latency");
    println!(
        "Peak {peak_tiles} drawn tiles, deepest level {deepest}, first level 12 at frame {}",
        first_near_detail.unwrap()
    );
    println!(
        "CPU selection p50 {:.3} ms, p99 {:.3} ms, max {:.3} ms",
        times[times.len() / 2],
        times[times.len() * 99 / 100],
        times[times.len() - 1]
    );
}
