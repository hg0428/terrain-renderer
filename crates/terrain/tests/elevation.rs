use std::collections::VecDeque;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use glam::DVec3;
use host::{HostServices, Io, Jobs, StdIo};
use lod::{
    Budget, CubeFace, Draw, DrawCost, Edge, Quality, Request, Residency, Selection, Selector,
    Source, TileKey,
};
use terrain::{
    ElevationAsset, Layout, Patch, SnowState, StreamBudget, StreamingElevation, TerrainSurface,
    cook,
};

struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Self {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "renderer-elevation-{name}-{}-{suffix}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cook_asset(out: &Path, levels: u8, refine: impl Fn(TileKey) -> bool) -> Arc<ElevationAsset> {
    let layout = Layout::new(6_371_000.0, 4).unwrap();
    cook::bake(
        out,
        layout,
        levels,
        |d| (13.0 * d.x + 17.0 * d.y).sin() * 1_300.0 - d.z * 300.0,
        refine,
    )
    .unwrap();
    load_asset(out)
}

fn load_asset(out: &Path) -> Arc<ElevationAsset> {
    let (tx, rx) = mpsc::sync_channel(1);
    ElevationAsset::load(Arc::new(StdIo), out.to_owned(), move |result| {
        tx.send(result).unwrap()
    });
    Arc::new(rx.recv().unwrap().unwrap())
}

type Read = Box<dyn FnOnce(io::Result<Vec<u8>>) + Send>;

#[derive(Default)]
struct DelayedIo(Mutex<VecDeque<(PathBuf, Read)>>);

impl Io for DelayedIo {
    fn read(&self, path: &Path, done: Read) {
        self.0.lock().unwrap().push_back((path.to_owned(), done));
    }
}

impl DelayedIo {
    fn len(&self) -> usize {
        self.0.lock().unwrap().len()
    }

    fn finish(&self, modify: impl FnOnce(&mut Vec<u8>)) {
        let (path, done) = self.0.lock().unwrap().pop_front().unwrap();
        let mut bytes = fs::read(path).unwrap();
        modify(&mut bytes);
        done(Ok(bytes));
    }
}

const QUALITY: Quality = Quality {
    target_pixels: 10.0,
    hysteresis: 0.0,
};

fn select<'a>(
    selector: &'a mut Selector<TileKey>,
    stream: &StreamingElevation,
    face: CubeFace,
) -> &'a Selection<TileKey> {
    selector
        .select(stream, QUALITY, Budget::UNLIMITED, |key, node| {
            (key.face() == face).then_some(node.geometric_error)
        })
        .unwrap()
}

fn enqueue(root: TileKey) -> Selection<TileKey> {
    Selection {
        replacements: vec![root],
        declined: 0,
        draw_limited: false,
        triangle_limited: false,
        draws: vec![Draw {
            key: root,
            error_pixels: 50.0,
        }],
        requests: root
            .children()
            .unwrap()
            .into_iter()
            .map(|key| Request {
                key,
                parent: root,
                priority_pixels: 50.0,
            })
            .collect(),
        cost: DrawCost {
            draws: 1,
            triangles: 32,
        },
    }
}

#[test]
fn delayed_reads_publish_siblings_together_and_corrupt_pages_retry_from_the_parent() {
    let temp = Temp::new("delay");
    let asset = cook_asset(&temp.0.join("asset"), 1, |_| true);
    let io = Arc::new(DelayedIo::default());
    let host = HostServices {
        io: io.clone(),
        ..HostServices::inline()
    };
    let mut stream = StreamingElevation::new(
        asset,
        host,
        StreamBudget {
            height_bytes: 64 * 1024,
            in_flight: 1,
            retry_frames: 2,
        },
    )
    .unwrap();
    let mut selector = Selector::default();
    let root = TileKey::root(CubeFace::PosX);
    let children = root.children().unwrap();

    assert!(stream.begin_frame().is_empty());
    let coarse = select(&mut selector, &stream, root.face());
    assert_eq!(coarse.draws[0].key, root);
    assert_eq!(coarse.requests.len(), 4);
    assert_eq!(stream.request(coarse), 1);
    assert!(
        children
            .iter()
            .all(|&key| stream.node(key).unwrap().residency == Residency::Pending)
    );
    assert_eq!(io.len(), 1);

    assert!(stream.begin_frame().is_empty());
    let waiting = select(&mut selector, &stream, root.face());
    assert_eq!(waiting.draws[0].key, root);
    assert!(waiting.requests.is_empty());
    io.finish(|bytes| bytes[4] ^= 0x10);
    let failed = stream.begin_frame();
    assert_eq!(failed[0].parent, root);
    assert_eq!(failed[0].error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(stream.report().failed_pages, 1);
    assert!(children.iter().all(|&key| stream.patch(key).is_none()));
    assert!(
        select(&mut selector, &stream, root.face())
            .requests
            .is_empty()
    );

    assert!(stream.begin_frame().is_empty());
    assert!(
        select(&mut selector, &stream, root.face())
            .requests
            .is_empty()
    );
    assert!(stream.begin_frame().is_empty());
    let retry = select(&mut selector, &stream, root.face());
    assert_eq!(retry.requests.len(), 4);
    assert_eq!(stream.request(retry), 1);
    io.finish(|_| {});
    assert!(children.iter().all(|&key| stream.patch(key).is_none()));

    assert!(stream.begin_frame().is_empty());
    // The failed attempt and retry backoff must not count as successful read latency.
    assert_eq!(stream.report().completed_reads, 1);
    assert_eq!(stream.report().max_read_frames, Some(1));
    let fine = select(&mut selector, &stream, root.face());
    assert_eq!(fine.draws.len(), 4);
    assert!(children.iter().all(|&key| stream.patch(key).is_some()));
    assert!(!fine.draws.iter().any(|draw| draw.key == root));
}

#[test]
fn the_cache_budget_protects_the_drawn_page_and_evicts_it_after_a_view_change() {
    let temp = Temp::new("evict");
    let asset = cook_asset(&temp.0.join("asset"), 1, |_| true);
    let bytes = asset.layout().patch_len() * 4 * (6 + 4);
    let mut stream = StreamingElevation::new(
        asset,
        HostServices::inline(),
        StreamBudget {
            height_bytes: bytes,
            in_flight: 1,
            retry_frames: 1,
        },
    )
    .unwrap();
    let east = TileKey::root(CubeFace::PosX);
    let west = TileKey::root(CubeFace::NegX);
    assert!(stream.begin_frame().is_empty());
    assert_eq!(stream.request(&enqueue(east)), 1);
    assert!(stream.begin_frame().is_empty());

    let mut next = enqueue(west);
    let eastern_child = east.children().unwrap()[0];
    next.draws.push(Draw {
        key: eastern_child,
        error_pixels: 1.0,
    });
    assert_eq!(stream.request(&next), 0);
    assert!(stream.patch(eastern_child).is_some());
    assert_eq!(stream.report().reserved_bytes, bytes);

    assert!(stream.begin_frame().is_empty());
    assert_eq!(stream.request(&enqueue(west)), 1);
    assert_eq!(stream.report().page_evictions, 1);
    assert!(stream.patch(eastern_child).is_none());
    assert!(stream.patch(east).is_some());
    assert!(stream.patch(west).is_some());
    assert!(stream.begin_frame().is_empty());
    assert_eq!(stream.report().page_evictions, 0);
    assert_eq!(stream.report().ready_pages, 1);
    assert!(stream.patch(west.children().unwrap()[0]).is_some());
    assert_eq!(stream.report().reserved_bytes, bytes);
}

#[test]
fn page_bounds_and_deviation_cover_finest_mesh_and_shared_samples_agree() {
    let temp = Temp::new("bounds");
    let asset = cook_asset(&temp.0.join("asset"), 2, |_| true);
    check_hierarchy(asset);
}

// Snow must enlarge the conservative error and bounds without splitting shared edge positions.
#[test]
fn displaced_edges_agree_and_bounds_cover_snow() {
    let temp = Temp::new("surface");
    let path = temp.0.join("surface");
    let layout = Layout::new(100.0, 4).unwrap();
    let sample = |d: DVec3| TerrainSurface {
        ground_m: -2.0,
        snow: SnowState {
            depth_m: (2.0 + (d.x * 9.0 + d.y * 5.0).sin()) as f32,
            density_kg_m3: 360.0,
            grain_radius_m: 0.0008,
            crust: 0.45,
        },
    };
    let report = cook::bake_surface(&path, layout, 2, sample, |_| true).unwrap();
    assert_eq!(report.height_bytes, 126 * 25 * 20);
    let asset = load_asset(&path);
    assert!(asset.layout().has_snow_state());
    for &key in asset.roots() {
        let root = asset.root(key.face());
        assert_eq!(root.surface(5, 0), None);
        assert_eq!(root.surface(0, u32::MAX), None);
        for y in 0..=4 {
            for x in 0..=4 {
                let dir = key.sample(x, y, 4).unwrap();
                let expected = sample(dir);
                assert_eq!(root.surface(x, y), Some(expected));
                assert_eq!(
                    root.position(x, y),
                    Some(dir * (100.0 + expected.height_m()))
                );
            }
        }
    }
    let budget = |height_bytes| StreamBudget {
        height_bytes,
        in_flight: 1,
        retry_frames: 1,
    };
    let roots = 6 * 25 * 20;
    assert!(
        StreamingElevation::new(asset.clone(), HostServices::inline(), budget(roots - 1)).is_err()
    );
    let mut stream = StreamingElevation::new(
        asset.clone(),
        HostServices::inline(),
        budget(roots + 4 * 25 * 20),
    )
    .unwrap();
    let key = asset.roots()[0];
    stream.begin_frame();
    assert_eq!(stream.request(&enqueue(key)), 1);
    assert_eq!(stream.report().reserved_bytes, roots + 4 * 25 * 20);
    assert!(stream.begin_frame().is_empty());
    let child = key.children().unwrap()[3];
    assert_eq!(
        stream.patch(child).unwrap().surface(1, 3),
        Some(sample(child.sample(1, 3, 4).unwrap()))
    );
    check_hierarchy(asset);
}

// Invalid columns must never publish an asset that can poison geometry or lighting.
#[test]
fn invalid_snow_cannot_publish_a_catalog() {
    let temp = Temp::new("bad-state");
    let layout = Layout::new(100.0, 4).unwrap();
    let valid = SnowState {
        depth_m: 0.5,
        density_kg_m3: 300.0,
        grain_radius_m: 0.0003,
        crust: 0.25,
    };
    for (i, snow) in [
        SnowState {
            depth_m: -1.0,
            ..valid
        },
        SnowState {
            depth_m: 0.0,
            ..valid
        },
        SnowState {
            density_kg_m3: f32::NAN,
            ..valid
        },
        SnowState {
            grain_radius_m: 0.0,
            ..valid
        },
        SnowState {
            crust: 1.01,
            ..valid
        },
    ]
    .into_iter()
    .enumerate()
    {
        let path = temp.0.join(i.to_string());
        let result = cook::bake_surface(
            &path,
            layout,
            0,
            |_| TerrainSurface {
                ground_m: 0.0,
                snow,
            },
            |_| false,
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(!path.join("catalog.json").exists());
    }
}

fn check_hierarchy(asset: Arc<ElevationAsset>) {
    assert_eq!(asset.tile_count(), 126);
    let mut stream = StreamingElevation::new(
        asset.clone(),
        HostServices::inline(),
        StreamBudget {
            height_bytes: 256 * 1024,
            in_flight: 24,
            retry_frames: 1,
        },
    )
    .unwrap();
    assert!(stream.begin_frame().is_empty());
    for &level_zero in asset.roots() {
        assert_eq!(stream.request(&enqueue(level_zero)), 1);
    }
    assert!(stream.begin_frame().is_empty());
    for &level_zero in asset.roots() {
        for level_one in level_zero.children().unwrap() {
            assert_eq!(stream.request(&enqueue(level_one)), 1);
        }
    }
    assert!(stream.begin_frame().is_empty());

    for &level_zero in asset.roots() {
        let metadata = asset.info(level_zero).unwrap();
        assert!(metadata.error_metres > 0.0);
        for level_one in level_zero.children().unwrap() {
            for key in level_one.children().unwrap() {
                let leaf = stream.patch(key).unwrap();
                let quads = leaf.layout().quads();
                let (tx, ty) = key.xy();
                for y in 0..=quads {
                    for x in 0..=quads {
                        let position = leaf.position(x, y).unwrap();
                        assert!(
                            metadata.bounds.center().distance(position) <= metadata.bounds.radius()
                        );
                        let u = f64::from(tx * quads + x) / 4.0;
                        let v = f64::from(ty * quads + y) / 4.0;
                        let coarse = interpolate(asset.root(key.face()), u, v);
                        assert!(coarse.distance(position) <= metadata.error_metres);
                    }
                }
                for edge in Edge::ALL {
                    let (neighbor, shared) = key.neighbor(edge);
                    let other = stream.patch(neighbor).unwrap();
                    for i in 0..=quads {
                        let sample = edge_point(leaf, edge, i).to_array().map(f64::to_bits);
                        assert_eq!(
                            sample,
                            edge_point(other, shared, i).to_array().map(f64::to_bits)
                        );
                    }
                    if neighbor.parent() != key.parent() {
                        let coarse = stream.patch(neighbor.parent().unwrap()).unwrap();
                        let (x, y) = neighbor.xy();
                        let along = match shared {
                            Edge::MinU | Edge::MaxU => y,
                            Edge::MinV | Edge::MaxV => x,
                        };
                        let offset = (along % 2) * (quads / 2);
                        for i in (0..=quads).step_by(2) {
                            let fine_edge = edge_point(leaf, edge, i).to_array().map(f64::to_bits);
                            let coarse_edge = edge_point(coarse, shared, offset + i / 2)
                                .to_array()
                                .map(f64::to_bits);
                            assert_eq!(fine_edge, coarse_edge);
                        }
                    }
                }
            }
        }
    }
}

fn interpolate(patch: Patch<'_>, u: f64, v: f64) -> DVec3 {
    let max_cell = patch.layout().quads() - 1;
    let x = (u.floor() as u32).min(max_cell);
    let y = (v.floor() as u32).min(max_cell);
    let (tx, ty) = (u - f64::from(x), v - f64::from(y));
    let a = patch.position(x, y).unwrap();
    let b = patch.position(x + 1, y + 1).unwrap();
    if tx >= ty {
        a * (1.0 - tx) + patch.position(x + 1, y).unwrap() * (tx - ty) + b * ty
    } else {
        a * (1.0 - ty) + patch.position(x, y + 1).unwrap() * (ty - tx) + b * tx
    }
}

fn edge_point(patch: Patch<'_>, edge: Edge, i: u32) -> DVec3 {
    let quads = patch.layout().quads();
    match edge {
        Edge::MinU => patch.position(0, i),
        Edge::MaxU => patch.position(quads, i),
        Edge::MinV => patch.position(i, 0),
        Edge::MaxV => patch.position(i, quads),
    }
    .unwrap()
}

struct DroppedJobs;

impl Jobs for DroppedJobs {
    fn parallel_for(&self, count: usize, run: &(dyn Fn(usize) + Sync)) {
        for index in 0..count {
            run(index);
        }
    }
    fn spawn(&self, _: Box<dyn FnOnce() + Send>) {}
    fn parallelism(&self) -> usize {
        1
    }
}

#[test]
fn a_dropped_host_job_becomes_a_retryable_failure() {
    let temp = Temp::new("dropped");
    let asset = cook_asset(&temp.0.join("asset"), 1, |key| key.face() == CubeFace::NegZ);
    assert_eq!(asset.tile_count(), 10);
    let host = HostServices {
        jobs: Arc::new(DroppedJobs),
        ..HostServices::inline()
    };
    let mut stream = StreamingElevation::new(
        asset,
        host,
        StreamBudget {
            height_bytes: 64 * 1024,
            in_flight: 1,
            retry_frames: 1,
        },
    )
    .unwrap();
    let root = TileKey::root(CubeFace::NegZ);
    assert_eq!(stream.request(&enqueue(root)), 1);
    let failures = stream.begin_frame();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].error.kind(), io::ErrorKind::Interrupted);
    assert_eq!(stream.report().pending_pages, 0);
    assert!(stream.begin_frame().is_empty());
    assert_eq!(stream.request(&enqueue(root)), 1);
}
