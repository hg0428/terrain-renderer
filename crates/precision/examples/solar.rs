//! Precision across a star system, on the CPU mirror of what shaders compute.
//!
//! A planet orbits 30 AU from the world origin and spins once a day. A camera stands 1.7 m
//! above a pebble on its surface while the planet turns. The pebble is stored once, body-fixed.
//!
//! Two ways to give the camera:
//! - in f64 world coordinates (the plain API): at 30 AU f64 spacing is ~1 mm, so the pebble is
//!   placed to within that, a fraction of a millimetre. f32 world coordinates are ~600 km apart there.
//! - directly in the planet's frame (`FrameView::from_origin`): micrometres, because nothing
//!   passes through large f64 values.
//!
//! The same data also gives stable procedural coordinates and seam-tight local offsets.
//!
//! `cargo run -p precision --example solar`

use glam::{DQuat, DVec3};
use precision::{FrameView, GpuPos, Pose};

fn main() -> Result<(), precision::PrecisionError> {
    let au = 1.495978707e11;
    let day = 86164.0905;
    let radius = 6.371e6;
    let pole = DQuat::from_rotation_x(23.44f64.to_radians());
    let orbit = DVec3::new(30.0 * au, 0.0, 0.0);

    // Body-fixed: a pebble on the equator, stored once as a GpuPos in the planet's frame.
    let pebble_local = DVec3::new(radius, 0.0, 0.0);
    let pebble = GpuPos::from_f64(pebble_local)?;
    let eye_local = pebble_local + DVec3::new(1.7, 0.0, 0.0);

    let f64_spacing = |x: f64| x.next_up() - x;
    println!("planet at 30 AU (f64 spacing {:.2} mm, f32 spacing {:.0} km), camera 1.7 m above a pebble:", f64_spacing(orbit.x) * 1e3, (orbit.x as f32).next_up() as f64 / 1e3 - orbit.x / 1e3);
    println!("{:>10} {:>30} {:>20} {:>20}", "time (h)", "pebble in render space (m)", "camera via world f64", "camera in body frame");
    for hour in [0.0, 1.0, 6.0, 24.0 * 365.25] {
        let t = hour * 3600.0;
        let planet = Pose::spin(orbit, pole, std::f64::consts::TAU / day, 0.0, t);
        // Truth: the pebble is 1.7 m straight down the local vertical.
        let truth = planet.rotation * DVec3::new(-1.7, 0.0, 0.0);

        // 1. The camera as the host would usually give it: world f64.
        let via_world = FrameView::new(planet.to_world(eye_local), &planet)?;
        let r = via_world.to_render(pebble);
        // 2. The camera given in the planet's frame.
        let in_frame = FrameView::from_origin(GpuPos::from_f64(eye_local)?, planet.rotation);
        let q = in_frame.to_render(pebble);
        println!(
            "{hour:>10.1} {:>30} {:>17.1} µm {:>17.2} µm",
            format!("({:.4}, {:.4}, {:.4})", q.x, q.y, q.z),
            (r.as_dvec3() - truth).length() * 1e6,
            (q.as_dvec3() - truth).length() * 1e6
        );
    }

    // Procedural coordinates come from the position alone: the same for every camera.
    let tile = pebble.periodic(4); // metres within a 16 m tile
    let cell = pebble.cell(0); // the 1 m cell, for hashing
    println!("\npebble: 16 m tile coordinate {tile:.6}, 1 m cell {cell}");

    // Integer local offsets: two chunks encode a shared edge point to the same position.
    let shift = 0;
    let a = GpuPos::from_f64(DVec3::new(radius, -1000.0, 0.0))?.align(shift);
    let b = GpuPos::from_f64(DVec3::new(radius, 1000.0, 0.0))?.align(shift);
    let edge = GpuPos::from_f64(DVec3::new(radius, 0.123_456_789, 0.0))?;
    let (la, lb) = (a.local_offset(edge, shift)?, b.local_offset(edge, shift)?);
    println!("edge point: chunk A offset {la}, chunk B offset {lb}, same position: {}", a.add_local(la, shift) == b.add_local(lb, shift));
    Ok(())
}
