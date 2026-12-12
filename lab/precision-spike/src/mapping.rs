//! Compare the cooker's equiangular warp against the COBE spherical cube.
//! All costs here are CPU costs on one face, independent of paging or drawing.
use std::f64::consts::{FRAC_PI_4, PI};
use std::hint::black_box;
use std::time::Instant;

use glam::{DVec2, DVec3};
use lod::CubeFace;

const N: usize = 512;
const RADIUS: f64 = 6_371_000.0;

// Calabretta & Greisen, Representations of celestial coordinates in FITS,
// §5.6.2, eq. 172 and its parameter table, https://arxiv.org/pdf/astro-ph/0207413.
// Returns F(x,y) and its two first derivatives for the coupled inverse solve.
fn csc(x: f64, y: f64) -> (f64, f64, f64) {
    const G: f64 = 1.37484847732;
    const M: f64 = 0.004869491981;
    const GAMMA: f64 = -0.13161671474;
    const W: f64 = -0.159596235474;
    const C: [f64; 6] = [0.141189631152, 0.0809701286525, -0.281528535557,
        -0.178251207466, 0.15384112876, 0.106959469314];
    const D: [f64; 2] = [0.0759196200467, -0.0217762490699];
    let a = x * x;
    let b = y * y;
    let c = C[0] + a * (C[1] + a * C[3] + b * C[4]) + b * (C[2] + b * C[5]);
    let d = D[0] + a * D[1];
    let k = GAMMA + (M - GAMMA) * a + (1.0 - b) * c;
    let l = W - (1.0 - a) * d;
    let ka = M - GAMMA + (1.0 - b) * (C[1] + 2.0 * a * C[3] + b * C[4]);
    let kb = (1.0 - b) * (C[2] + a * C[4] + 2.0 * b * C[5]) - c;
    let la = d - (1.0 - a) * D[1];
    let h = G - 1.0 + b * k + a * l;
    let f = 1.0 + (1.0 - a) * h;
    let fa = (1.0 - a) * (b * ka + l + a * la) - h;
    let fb = (1.0 - a) * (k + b * kb);
    (x * f, f + 2.0 * a * fa, 2.0 * x * y * fb)
}

fn slopes(uv: DVec2) -> (DVec2, usize) {
    let mut p = uv;
    for iterations in 0..=8 {
        let (u, ux, uy) = csc(p.x, p.y);
        let (v, vy, vx) = csc(p.y, p.x);
        let e = DVec2::new(u, v) - uv;
        if e.abs().max_element() <= 2e-15 {
            return (p, iterations);
        }
        let det = ux * vy - uy * vx;
        assert!(det.is_finite() && det > 0.0);
        p -= DVec2::new(vy * e.x - uy * e.y, ux * e.y - vx * e.x) / det;
    }
    panic!("CSC inverse did not converge at {uv:?}");
}

#[derive(Clone, Copy, Debug)]
enum Warp {
    Normalized,
    Tangent,
    Cobe,
}

impl Warp {
    fn direction(self, uv: DVec2) -> DVec3 {
        let p = match self {
            Self::Normalized => uv,
            Self::Tangent => return CubeFace::PosX.direction(uv.x, uv.y),
            Self::Cobe => slopes(uv).0,
        };
        DVec3::new(1.0, p.x, p.y).normalize()
    }

    fn project(self, d: DVec3) -> DVec2 {
        let (x, y) = (d.y / d.x, d.z / d.x);
        match self {
            Self::Normalized => DVec2::new(x, y),
            Self::Tangent => DVec2::new(x.atan(), y.atan()) / FRAC_PI_4,
            Self::Cobe => DVec2::new(csc(x, y).0, csc(y, x).0),
        }
    }
}

fn median_ns<T>(inputs: &[T], f: impl Fn(&T) -> DVec3) -> f64 {
    let mut times = [0.0; 7];
    for t in &mut times {
        let start = Instant::now();
        let mut sum = DVec3::ZERO;
        for value in black_box(inputs) {
            sum += f(value);
        }
        black_box(sum);
        *t = start.elapsed().as_secs_f64() * 1e9 / inputs.len() as f64;
    }
    times.sort_unstable_by(f64::total_cmp);
    times[3]
}

// Exact solid angle of a chord triangle. Subtract first to avoid cancellation.
fn area(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    2.0 * a.dot((b - a).cross(c - a)).atan2(1.0 + a.dot(b) + b.dot(c) + c.dot(a))
}

pub(super) fn run() {
    let uv: Vec<_> = (0..=N).flat_map(|y| (0..=N).map(move |x| {
        DVec2::new(x as f64, y as f64) * (2.0 / N as f64) - DVec2::ONE
    })).collect();
    let mut histogram = [0usize; 9];
    for &p in &uv {
        let (q, count) = slopes(p);
        histogram[count] += 1;
        assert!(q.abs().max_element() <= 1.0);
        // An edge of a different face may be parameterized on the other axis.
        if p.x.abs() == 1.0 {
            assert_eq!(q.x, p.x);
            assert_eq!(q.y.to_bits(), slopes(DVec2::new(p.y, p.x)).0.x.to_bits());
        }
    }
    println!("{N}x{N} on +X, CSC Newton iterations 0..8: {histogram:?}");
    for warp in [Warp::Normalized, Warp::Tangent, Warp::Cobe] {
        let points: Vec<_> = uv.iter().map(|&p| warp.direction(p)).collect();
        let mut worst = 0.0f64;
        for &p in &points {
            let error = (warp.direction(warp.project(p)) - p).length() * RADIUS;
            assert!(error.is_finite() && error < 1e-6);
            worst = worst.max(error);
        }
        let mut areas = Vec::with_capacity(N * N);
        let mut ratios = Vec::with_capacity(N * N);
        let mut longest = 0.0f64;
        for y in 0..N {
            for x in 0..N {
                let i = y * (N + 1) + x;
                let [a, b, c, d] = [i, i + 1, i + N + 1, i + N + 2].map(|j| points[j]);
                let solid = area(a, b, d) + area(a, d, c);
                assert!(solid > 0.0);
                areas.push(solid);
                // Singular values of the cell's two averaged edge vectors account
                // for shear as well as the difference in their lengths.
                let u = ((b - a) + (d - c)) * 0.5;
                let v = ((c - a) + (d - b)) * 0.5;
                let trace = u.length_squared() + v.length_squared();
                let gap = (u.length_squared() - v.length_squared()).hypot(2.0 * u.dot(v));
                assert!(trace > gap);
                ratios.push(((trace + gap) / (trace - gap)).sqrt());
                longest = longest.max(((trace + gap) * 0.5).sqrt());
            }
        }
        let total: f64 = areas.iter().sum();
        assert!((total - 2.0 * PI / 3.0).abs() < 1e-10);
        let mean = total / areas.len() as f64;
        areas.sort_unstable_by(f64::total_cmp);
        ratios.sort_unstable_by(f64::total_cmp);
        let last = areas.len() - 1;
        println!("{warp:?}: area max/min {:.5}, shape p99/max {:.5}/{:.5}, max stretch / sqrt(mean area) {:.5}, roundtrip {:.3} nm",
            areas[last] / areas[0], ratios[last * 99 / 100], ratios[last], longest / mean.sqrt(), worst * 1e9);
        println!("  face to direction {:.2} ns, direction to face UV {:.2} ns",
            median_ns(&uv, |&p| warp.direction(p)), median_ns(&points, |&p| warp.project(p).extend(0.0)));
    }
}
