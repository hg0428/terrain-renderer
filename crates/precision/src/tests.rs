//! CPU tests. GPU agreement is tested in `tools/conformance`.

use glam::{DQuat, DVec3, I64Vec3, IVec3, Vec3};

use crate::*;

/// Deterministic xorshift.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn signed(&mut self) -> f64 {
        self.next() * 2.0 - 1.0
    }
    fn vec(&mut self, scale: f64) -> DVec3 {
        DVec3::new(self.signed(), self.signed(), self.signed()) * scale
    }
}

/// Spacing of f32 values at `v`.
fn ulp(v: f32) -> f64 {
    let a = v.abs();
    (f32::from_bits(a.to_bits() + 1) - a) as f64
}

fn wgsl_const(name: &str) -> &'static str {
    let line = WGSL.lines().find(|l| l.starts_with(&format!("const {name}:"))).unwrap_or_else(|| panic!("{name} not in WGSL"));
    line.split('=').nth(1).unwrap().split(';').next().unwrap().trim()
}

#[test]
fn constants_agree_with_the_wgsl_library() {
    assert_eq!(UNIT, 8192.0);
    assert_eq!(RESOLUTION, 2f64.powi(-19));
    assert_eq!(RESOLUTION, 2f64.powi(RESOLUTION_LOG2));
    assert_eq!(LIMIT, 2f64.powi(30) * UNIT);
    assert_eq!(LIMIT_FIXED as f64 * RESOLUTION, LIMIT);
    assert_eq!(NEAR, 4096.0);
    assert_eq!(wgsl_const("PRECISION_UNIT_LOG2").parse::<i32>().unwrap(), UNIT_LOG2);
    assert_eq!(wgsl_const("PRECISION_FRACTION_BITS").parse::<i32>().unwrap(), -RESOLUTION_LOG2);
    assert_eq!(wgsl_const("PRECISION_UNIT").parse::<f64>().unwrap(), UNIT);
    assert_eq!(wgsl_const("PRECISION_RESOLUTION").parse::<f64>().unwrap(), RESOLUTION);
}

#[test]
fn layouts_match_the_wgsl_structs() {
    // GpuPos: six 4-byte scalars. FrameView: vec3<i32> at 0, vec3<u32> at 16, vec4s at 32/48/64.
    assert_eq!(std::mem::size_of::<GpuPos>(), 24);
    assert_eq!(std::mem::align_of::<GpuPos>(), 4);
    assert_eq!(std::mem::size_of::<FrameView>(), 80);
    assert_eq!(std::mem::offset_of!(FrameView, origin_lo), 16);
    assert_eq!(std::mem::offset_of!(FrameView, axes), 32);
}

#[test]
fn round_trips_to_the_nearest_step() {
    let mut rng = Rng(1);
    for scale in [1e-6, 1.0, 1e3, 8192.0, 6.371e6, 1.5e11, LIMIT] {
        for _ in 0..2000 {
            let p = rng.vec(scale);
            let g = GpuPos::from_f64(p).unwrap();
            // Nearest step, exactly: to_fixed is round(p / RESOLUTION).
            let f = g.to_fixed();
            for a in 0..3 {
                assert_eq!(f[a], (p[a] / RESOLUTION).round() as i64);
            }
            assert_eq!(GpuPos::from_fixed(f).unwrap(), g);
            // The f64 read-back is within half a step, or f64's own spacing far out.
            let tol = (RESOLUTION / 2.0).max(p.abs().max_element() * f64::EPSILON);
            assert!((g.to_f64() - p).abs().max_element() <= tol, "{p:?}");
        }
    }
}

#[test]
fn high_word_is_the_floor_of_the_unit() {
    for (x, hi, lo) in [(0.0, 0, 0u32), (-RESOLUTION, -1, u32::MAX), (UNIT, 1, 0), (-UNIT, -1, 0), (1.5 * UNIT, 1, 1 << 31), (-0.5 * UNIT, -1, 1 << 31)] {
        let g = GpuPos::from_f64(DVec3::splat(x)).unwrap();
        assert_eq!((g.hi[0], g.lo[0]), (hi, lo), "x = {x}");
    }
}

#[test]
fn rejects_what_it_cannot_represent() {
    use PrecisionError::*;
    assert!(matches!(GpuPos::from_f64(DVec3::new(0.0, f64::NAN, 0.0)), Err(NotFinite { axis: 1, .. })));
    assert!(matches!(GpuPos::from_f64(DVec3::new(0.0, 0.0, f64::INFINITY)), Err(NotFinite { axis: 2, .. })));
    assert!(GpuPos::from_f64(DVec3::splat(LIMIT)).is_ok());
    assert!(GpuPos::from_f64(DVec3::splat(-LIMIT)).is_ok());
    assert!(matches!(GpuPos::from_f64(DVec3::new(LIMIT * 1.000001, 0.0, 0.0)), Err(OutOfRange { axis: 0, .. })));
    assert!(matches!(GpuPos::from_fixed(I64Vec3::new(0, LIMIT_FIXED + 1, 0)), Err(OutOfRange { axis: 1, .. })));
    assert!(matches!(GpuPos::from_fixed(I64Vec3::new(0, 0, i64::MIN)), Err(OutOfRange { axis: 2, .. })));
    let edge = GpuPos::from_f64(DVec3::splat(LIMIT)).unwrap();
    assert!(matches!(edge.offset(DVec3::new(1.0, 0.0, 0.0)), Err(OutOfRange { axis: 0, .. })));
    assert!(matches!(edge.offset(DVec3::new(f64::NAN, 0.0, 0.0)), Err(NotFinite { .. })));
    // The messages say what to do.
    let e = GpuPos::from_f64(DVec3::new(1e14, 0.0, 0.0)).unwrap_err().to_string();
    assert!(e.contains("rebase"), "{e}");
}

/// `sub` against the exact difference, within the documented bound.
#[test]
fn sub_is_within_its_bound() {
    let mut rng = Rng(2);
    let mut cases = 0;
    for origin_scale in [0.0, 8192.0, 6.371e6, 1.5e11, LIMIT / 2.0] {
        for dist in [1e-6, 1e-3, 1.0, 100.0, 4095.0, 4097.0, 1e5, 1e8, 1e11] {
            for _ in 0..300 {
                let o = GpuPos::from_f64(rng.vec(origin_scale)).unwrap();
                let Ok(p) = o.offset(rng.vec(dist)) else { continue };
                let exact = p.relative_to_f64(o);
                let r = p.relative_to(o);
                for a in 0..3 {
                    let e = (r[a] as f64 - exact[a]).abs();
                    let bound = if exact[a].abs() < NEAR { ulp(r[a]) / 2.0 } else { 2.0 * ulp(r[a]) };
                    assert!(e <= bound, "axis {a}: {} vs {} (err {e:e}, bound {bound:e})", r[a], exact[a]);
                }
                cases += 1;
            }
        }
    }
    assert!(cases > 10_000);
}

#[test]
fn shifting_camera_and_scene_together_changes_no_bits() {
    // Render space depends only on the exact difference, so a shift of everything by any
    // fixed-point amount (whole units or not) leaves every render-space bit unchanged.
    let mut rng = Rng(21);
    let unit = 1i64 << (UNIT_LOG2 - RESOLUTION_LOG2);
    let rot = DQuat::from_euler(glam::EulerRot::XYZ, 0.3, -1.1, 2.0);
    for _ in 0..2000 {
        let c = GpuPos::from_f64(rng.vec(1e11)).unwrap();
        let scale = [1.0, 3000.0, 1e6, 1e10][(rng.next() * 4.0) as usize];
        let Ok(p) = c.offset(rng.vec(scale)) else { continue };
        for k in [
            I64Vec3::new(unit * 123_457, -unit * 98_765, unit),
            I64Vec3::new((rng.signed() * 1e17) as i64, (rng.signed() * 1e17) as i64, (rng.signed() * 1e17) as i64),
        ] {
            let (Ok(c2), Ok(p2)) = (GpuPos::from_fixed(c.to_fixed() + k), GpuPos::from_fixed(p.to_fixed() + k)) else { continue };
            assert_eq!(p2.relative_to(c2).to_array().map(f32::to_bits), p.relative_to(c).to_array().map(f32::to_bits));
            let (a, b) = (FrameView::from_origin(c, rot), FrameView::from_origin(c2, rot));
            assert_eq!(b.to_render(p2).to_array().map(f32::to_bits), a.to_render(p).to_array().map(f32::to_bits));
        }
    }
}

#[test]
fn sub_is_exact_across_unit_boundaries() {
    // A camera just below a unit boundary, points just above: hi differs by one.
    let o = GpuPos::from_f64(DVec3::splat(3.0 * UNIT - 0.25)).unwrap();
    for d in [0.25, 0.5, 1.0, 100.0, 4000.0] {
        let p = GpuPos::from_f64(DVec3::splat(3.0 * UNIT - 0.25 + d)).unwrap();
        assert_eq!(p.relative_to(o), Vec3::splat(d as f32));
        assert_eq!(o.relative_to(p), Vec3::splat(-d as f32));
    }
}

#[test]
fn relative_to_f64_is_exact_at_the_envelope_edges() {
    let a = GpuPos::from_f64(DVec3::splat(LIMIT)).unwrap();
    let b = GpuPos::from_f64(DVec3::splat(-LIMIT)).unwrap();
    assert_eq!(a.relative_to_f64(b), DVec3::splat(2.0 * LIMIT));
    assert_eq!(b.relative_to_f64(a), DVec3::splat(-2.0 * LIMIT));
}

#[test]
fn far_anchors_keep_offsets_exact() {
    // At 50 AU, f64 spacing is ~1 mm. An anchor plus a small offset keeps 1.9 µm steps.
    let anchor = GpuPos::from_f64(DVec3::new(7.5e12, -3.0e12, 1.0e12)).unwrap();
    let p = anchor.offset(DVec3::new(0.123_456, -2.5, 1e-5)).unwrap();
    let d = p.relative_to_f64(anchor);
    assert!((d - DVec3::new(0.123_456, -2.5, 1e-5)).abs().max_element() <= RESOLUTION / 2.0);
}

#[test]
fn local_offsets_round_trip_and_meet_exactly() {
    let mut rng = Rng(3);
    for shift in [0u32, 1, 5, 12, 20] {
        let unit = local_unit(shift);
        let extent = 2_000_000_000.0 * unit; // inside the i32 range
        for _ in 0..500 {
            let centre = rng.vec(6.4e6);
            // Two neighbouring chunk origins, aligned to the local grid.
            let a = GpuPos::from_f64(centre).unwrap().align(shift);
            let b = GpuPos::from_f64(centre + rng.vec(extent / 2.0)).unwrap().align(shift);
            assert_eq!(a.align(shift), a);
            // A shared point, encoded by both chunks.
            let p = GpuPos::from_f64(centre + rng.vec(extent / 4.0)).unwrap();
            let (la, lb) = (a.local_offset(p, shift).unwrap(), b.local_offset(p, shift).unwrap());
            let (pa, pb) = (a.add_local(la, shift), b.add_local(lb, shift));
            assert_eq!(pa, pb, "the shared point differs between chunks");
            assert_eq!(pa, p.align(shift), "the shared point is not on the local grid");
            // So any camera sees them bit-identically.
            let cam = GpuPos::from_f64(centre + rng.vec(100.0)).unwrap();
            assert_eq!(pa.relative_to(cam).to_array().map(f32::to_bits), pb.relative_to(cam).to_array().map(f32::to_bits));
        }
    }
}

#[test]
fn add_local_matches_64_bit_arithmetic() {
    let mut rng = Rng(4);
    for _ in 0..20_000 {
        let base = GpuPos::from_f64(rng.vec(1e12)).unwrap();
        let local = IVec3::new((rng.signed() * 2.1e9) as i32, (rng.signed() * 3e4) as i32, (rng.signed() * 10.0) as i32);
        let shift = (rng.next() * 31.99) as u32;
        let expect = base.to_fixed() + local.as_i64vec3() * (1i64 << shift);
        assert_eq!(base.add_local(local, shift).to_fixed(), expect, "shift {shift}, local {local}");
    }
    // Extremes of the i32 range.
    let base = GpuPos::ORIGIN;
    for (l, s) in [(i32::MIN, 0), (i32::MAX, 0), (i32::MIN, 31), (i32::MAX, 31), (-1, 31)] {
        let got = base.add_local(IVec3::splat(l), s).to_fixed();
        assert_eq!(got, I64Vec3::splat(l as i64 * (1i64 << s)));
    }
}

#[test]
fn local_offset_refuses_misaligned_origins_and_long_offsets() {
    let origin = GpuPos::from_f64(DVec3::splat(1000.0 + RESOLUTION)).unwrap();
    let p = GpuPos::from_f64(DVec3::splat(1001.0)).unwrap();
    assert!(origin.local_offset(p, 0).is_ok());
    assert_eq!(origin.local_offset(p, 4), Err(PrecisionError::Misaligned { shift: 4 }));
    let aligned = origin.align(0);
    let far = GpuPos::from_f64(DVec3::new(1000.0 + 5000.0, 1000.0, 1000.0)).unwrap();
    assert_eq!(aligned.local_offset(far, 0), Err(PrecisionError::LocalOutOfRange { axis: 0, shift: 0 }));
    assert!(origin.align(1).local_offset(far, 1).is_ok());
    assert_eq!(shift_for_extent(4000.0), Some(0));
    assert_eq!(shift_for_extent(5000.0), Some(1));
    assert_eq!(shift_for_extent(1e6), Some(8));
    assert_eq!(shift_for_extent(1e20), None);
}

#[test]
fn cells_are_floors_of_the_position() {
    let mut rng = Rng(5);
    for log2 in [-19, -5, 0, 4, 13, 20, 44] {
        let size = 2f64.powi(log2);
        for _ in 0..2000 {
            let g = GpuPos::from_f64(rng.vec(1e6)).unwrap();
            let x = g.to_fixed();
            let c = g.cell(log2);
            for a in 0..3 {
                // floor(x / size), exactly, then wrapped to i32.
                let expect = (x[a] as i128 * 2i128.pow(19)).div_euclid(1) ; // x in steps
                let steps = (size / RESOLUTION) as i128;
                let floor = expect.div_euclid(steps * 2i128.pow(19));
                assert_eq!(c[a], floor as i64 as i32, "log2 {log2}");
            }
        }
    }
    // Negative positions round down, not toward zero.
    assert_eq!(GpuPos::from_f64(DVec3::splat(-0.5)).unwrap().cell(0), IVec3::splat(-1));
}

#[test]
fn periodic_coordinates_are_positions_modulo_the_period() {
    let mut rng = Rng(6);
    for log2 in [-10, 0, 3, 10, 13, 14, 20] {
        let period = 2f64.powi(log2);
        for _ in 0..2000 {
            let g = GpuPos::from_f64(rng.vec(1e7)).unwrap();
            let exact = g.to_f64().map(|v| v.rem_euclid(period));
            let r = g.periodic(log2);
            for a in 0..3 {
                let e = (r[a] as f64 - exact[a]).abs();
                // One f32 rounding of a value below the period (or wrap-around at the top).
                let tol = ulp(period as f32);
                assert!(e <= tol || (period - e).abs() <= tol, "log2 {log2}: {} vs {}", r[a], exact[a]);
                assert!(r[a] >= 0.0 && r[a] as f64 <= period);
            }
        }
    }
}

#[test]
fn spin_reduces_its_angle_before_rotating() {
    let day = 86164.0905;
    let rate = std::f64::consts::TAU / day;
    let pole = DQuat::from_rotation_x(0.409);
    let early = Pose::spin(DVec3::ZERO, pole, rate, 0.3, 1000.0);
    // A thousand years later, at the same phase of the day.
    let late = Pose::spin(DVec3::ZERO, pole, rate, 0.3, 1000.0 + day * 365_250.0 * 1.0027);
    let p = DVec3::new(6.371e6, 0.0, 0.0);
    let drift = (early.to_world(p) - late.to_world(p)).length();
    // The phase differs by the fractional day count (~a minute's turn), not by lost precision.
    let ideal = Pose::spin(DVec3::ZERO, pole, rate, 0.3 + (day * 365_250.0 * 1.0027 * rate).rem_euclid(std::f64::consts::TAU), 1000.0);
    assert!((ideal.to_world(p) - late.to_world(p)).length() < 1e-3, "lost precision over time");
    assert!(drift.is_finite());
    // Round trip through the frame.
    let q = DVec3::new(1.0, -2.0, 3.0) * 1e6;
    assert!((late.to_world(late.to_local(q)) - q).length() < 1e-8);
}

#[test]
fn frame_views_put_the_camera_at_the_origin() {
    let mut rng = Rng(7);
    for _ in 0..500 {
        let pose = Pose::spin(rng.vec(1.5e11), DQuat::from_rotation_y(rng.next()), 7.29e-5, rng.next(), rng.next() * 1e7);
        // A body-fixed point near the surface, and a camera up to 1 km from it.
        let local = rng.vec(1.0).normalize() * 6.371e6;
        let p = GpuPos::from_f64(local).unwrap();
        let camera = pose.to_world(local + rng.vec(1000.0));
        let view = FrameView::new(camera, &pose).unwrap();
        let r = view.to_render(p);
        // Truth in f64: rotate (p − camera in the frame) into world axes.
        let truth = pose.rotation * (p.to_f64() - pose.to_local(camera));
        let err = (r.as_dvec3() - truth).length();
        // f32 rotation of a ≤ 1.7 km vector (a few 1e-7 relative), plus the camera's f64
        // spacing at 1 AU (30 µm) and the encoding of both positions.
        assert!(err < 1e-6 * truth.length() + 1e-4, "err {err:e} at {}", truth.length());
    }
    // The world frame is the plain difference.
    let cam = DVec3::new(1.0e9, 2.0, -3.0);
    let view = FrameView::new(cam, &Pose::WORLD).unwrap();
    let p = GpuPos::from_f64(cam + DVec3::new(1.0, 2.0, 3.0)).unwrap();
    assert_eq!(view.to_render(p), Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(view.origin(), GpuPos::from_f64(cam).unwrap());
}
