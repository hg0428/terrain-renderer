//! CPU costs of the precision API. Plain timing (no harness): each figure is the median of
//! several runs. GPU conversion costs are measured in `lab/precision-spike` and
//! `tools/conformance`.
//!
//! `cargo bench -p precision`

use std::hint::black_box;
use std::time::Instant;

use glam::{DQuat, DVec3, IVec3};
use precision::*;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median ns per item of `f` over `n` items.
fn time(n: usize, mut f: impl FnMut()) -> f64 {
    let runs = (0..9)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e9 / n as f64
        })
        .collect();
    median(runs)
}

fn main() {
    const N: usize = 1_000_000;
    let points: Vec<DVec3> = (0..N)
        .map(|i| {
            let t = i as f64 * 0.618_033_988_75;
            DVec3::new(t.sin(), t.cos(), (t * 0.5).sin()) * 6.371e6 + DVec3::new(1.496e11, 0.0, 0.0)
        })
        .collect();
    let positions: Vec<GpuPos> = points.iter().map(|p| GpuPos::from_f64(*p).unwrap()).collect();
    let origin = positions[0];
    let mut out = vec![GpuPos::ORIGIN; N];

    println!("per item, median of 9 runs over {N} items:");
    let ns = time(N, || {
        for (o, p) in out.iter_mut().zip(&points) {
            *o = GpuPos::from_f64(*p).unwrap();
        }
        black_box(&out);
    });
    println!("  GpuPos::from_f64             {ns:6.2} ns");

    let mut rel = vec![glam::Vec3::ZERO; N];
    let ns = time(N, || {
        for (r, p) in rel.iter_mut().zip(&positions) {
            *r = p.relative_to(black_box(origin));
        }
        black_box(&rel);
    });
    println!("  GpuPos::relative_to (mirror) {ns:6.2} ns");

    let chunk = origin.align(4);
    let mut locals = vec![IVec3::ZERO; N];
    let near: Vec<GpuPos> = positions.iter().map(|p| chunk.offset(p.relative_to_f64(chunk) * 1e-4).unwrap()).collect();
    let ns = time(N, || {
        for (l, p) in locals.iter_mut().zip(&near) {
            *l = chunk.local_offset(*p, 4).unwrap();
        }
        black_box(&locals);
    });
    println!("  GpuPos::local_offset         {ns:6.2} ns");

    // Per-frame work: one FrameView per (view, frame). 16 views × 8 bodies.
    let poses: Vec<Pose> = (0..8).map(|b| Pose::spin(points[b * 1000], DQuat::from_rotation_x(0.4), 7.29e-5, b as f64, 1e6)).collect();
    let cameras: Vec<DVec3> = (0..16).map(|v| points[v * 7] + DVec3::splat(v as f64)).collect();
    let mut views = Vec::with_capacity(128);
    let ns = time(128, || {
        views.clear();
        for c in &cameras {
            for p in &poses {
                views.push(FrameView::new(*c, p).unwrap());
            }
        }
        black_box(&views);
    });
    println!("  FrameView::new               {ns:6.2} ns  ({:.2} µs for 16 views × 8 frames)", ns * 128.0 / 1e3);
}
