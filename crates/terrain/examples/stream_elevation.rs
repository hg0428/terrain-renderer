//! Drive an actual cooked asset through the LOD selector over a repeatable moving camera.

use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use glam::{DMat3, DQuat, DVec3};
use host::HostServices;
use lod::{Budget, DrawCost, PerspectiveView, Quality, Selector, max_projected_error};
use terrain::{BalancedCut, EdgeMask, ElevationAsset, StreamBudget, StreamingElevation};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected an elevation asset directory")?,
    );
    let host = HostServices::desktop()?;
    let (tx, rx) = mpsc::sync_channel(1);
    ElevationAsset::load(host.io.clone(), directory, move |result| {
        let _ = tx.send(result);
    });
    let asset = Arc::new(rx.recv()??);
    let radius = asset.layout().radius();
    let tile_count = asset.tile_count();
    let mut stream = StreamingElevation::new(
        asset,
        host,
        StreamBudget {
            height_bytes: 2 * 1024 * 1024,
            in_flight: 8,
            retry_frames: 30,
        },
    )?;

    let camera = |altitude: f64, size| {
        let (sin_lat, cos_lat) = 46.5_f64.to_radians().sin_cos();
        let (sin_lon, cos_lon) = 11.5_f64.to_radians().sin_cos();
        let radial = DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat);
        let right = DVec3::Z.cross(radial).normalize();
        let up = radial.cross(right);
        let rotation = DQuat::from_mat3(&DMat3::from_cols(right, up, radial));
        PerspectiveView::new(
            radial * (radius + altitude),
            rotation,
            55_f64.to_radians(),
            size,
            0.05,
        )
    };

    let view_from_orbit = camera(12_000_000.0, (640, 360))?;
    let budget = Budget {
        draw: DrawCost {
            draws: 512,
            triangles: 262_144,
        },
        checks: 768,
        requests: 32,
    };
    let quality = Quality {
        target_pixels: 1.5,
        hysteresis: 0.15,
    };
    let mut selector = Selector::default();
    let mut balancer = BalancedCut::for_layout(stream.asset().layout());
    let mut times = Vec::with_capacity(300);
    let mut balance_times = Vec::with_capacity(300);
    let mut earliest_detail = None;
    let mut deepest = 0;
    let mut peak_tiles = 0;
    let mut peak_stitched = 0;
    let mut peak_bytes = 0;
    let mut reads = 0;
    let mut failures = 0;

    for frame in 0..300 {
        for failure in stream.begin_frame() {
            failures += 1;
            eprintln!("{:?}: {}", failure.parent, failure.error);
        }
        let t = (f64::from(frame) / 220.0).min(1.0);
        let altitude = 12_000_000.0 * (400.0_f64 / 12_000_000.0).powf(t);
        let views = [camera(altitude, (1920, 1080))?, view_from_orbit];
        let start = Instant::now();
        let selection = selector.select(&stream, quality, budget, |_, node| {
            max_projected_error(&views, node.bounds, node.geometric_error)
        })?;
        times.push(start.elapsed().as_secs_f64() * 1_000.0);
        assert!(!selection.draws.is_empty());
        let start = Instant::now();
        let stitched = balancer.build(&selection.draws);
        balance_times.push(start.elapsed().as_secs_f64() * 1_000.0);
        assert!(stitched.len() <= selection.draws.len());
        for tile in stitched {
            assert!(stream.patch(tile.key).is_some());
            if tile.key.level() > 0 {
                earliest_detail.get_or_insert(frame);
            }
            deepest = deepest.max(tile.key.level());
        }
        peak_tiles = peak_tiles.max(stitched.len());
        peak_stitched = peak_stitched.max(
            stitched
                .iter()
                .filter(|tile| tile.stitches != EdgeMask::default())
                .count(),
        );
        reads += stream.request(selection);
        peak_bytes = peak_bytes.max(stream.report().reserved_bytes);
        // Give background reads regular opportunities to finish through the moving view.
        std::thread::sleep(Duration::from_millis(3));
    }

    times.sort_unstable_by(f64::total_cmp);
    balance_times.sort_unstable_by(f64::total_cmp);
    println!("{tile_count} asset tiles, 300 frames from two cameras");
    println!(
        "First detail on frame {:?}, deepest level {deepest}, peak {peak_tiles} selected tiles and {peak_stitched} stitched tiles",
        earliest_detail
    );
    println!(
        "{reads} reads started, {failures} failed reads, peak {:.2} MiB reserved",
        peak_bytes as f64 / 1_048_576.0
    );
    println!(
        "CPU selector p50 {:.3} ms, p99 {:.3} ms",
        times[times.len() / 2],
        times[times.len() * 99 / 100]
    );
    println!(
        "CPU balancing p50 {:.3} ms, p99 {:.3} ms",
        balance_times[balance_times.len() / 2],
        balance_times[balance_times.len() * 99 / 100]
    );
    if tile_count > 6 && earliest_detail.is_none() {
        return Err("the path never reached a detailed patch".into());
    }
    if failures > 0 {
        return Err("elevation read errors occurred".into());
    }
    Ok(())
}
