//! Golden-image tests: render fixed views of the synthetic planet offscreen and compare with
//! stored images. The synthetic planet keeps the test independent of simulator exports
//! (which are gitignored and change as the simulator changes).
//!
//! Bless (rewrite) the goldens after an intended visual change:
//!   FIRST_LIGHT_BLESS=1 cargo test -p first-light --test golden
//! Failing comparisons write `<name>.actual.png` and `<name>.diff.png` to lab/out/golden/.
//!
//! Goldens were blessed on an Apple M3 Max (Metal). Other GPUs rasterize and round slightly
//! differently, so the comparison allows small per-pixel differences (see `Tolerance`).
//! Without a GPU adapter the test prints a notice and passes vacuously: say so in CI logs.

use std::path::PathBuf;

use first_light::camera::GlobeCamera;
use first_light::heightmap::Heightmap;
use first_light::mesh;
use first_light::renderer::{create_device, Renderer};
use gpu::Format;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

struct Shot {
    name: &'static str,
    globe: GlobeCamera,
    time_h: f64,
    exaggeration: f32,
}

/// How different a render may be from its golden and still pass.
struct Tolerance {
    /// A pixel "differs" when any channel differs by more than this (0-255).
    channel: u8,
    /// At most this fraction of pixels may differ.
    fraction: f64,
}

const TOLERANCE: Tolerance = Tolerance { channel: 6, fraction: 0.002 };

fn shots() -> Vec<Shot> {
    let fov = 45f32.to_radians();
    vec![
        Shot {
            name: "synthetic_orbit_day",
            globe: GlobeCamera { lat: 0.35, lon: 0.4, altitude: 14_000e3, heading: 0.0, tilt: 0.0, fov_y: fov },
            time_h: 11.0,
            exaggeration: 1.0,
        },
        Shot {
            name: "synthetic_terminator",
            globe: GlobeCamera { lat: -0.2, lon: 1.9, altitude: 9_000e3, heading: 0.0, tilt: 0.0, fov_y: fov },
            time_h: 8.0,
            exaggeration: 1.0,
        },
        Shot {
            name: "synthetic_regional_exag10",
            globe: GlobeCamera { lat: 0.5, lon: 0.6, altitude: 600e3, heading: 2.5, tilt: 1.05, fov_y: fov },
            time_h: 9.5,
            exaggeration: 10.0,
        },
    ]
}

fn golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn out_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/golden")
}

#[test]
fn synthetic_planet_matches_goldens() {
    let device = match create_device() {
        Ok(device) => device,
        Err(e) => {
            eprintln!("SKIPPED golden test: {e}");
            return;
        }
    };
    let info = device.caps().adapter.clone();
    eprintln!("golden test on {} ({:?})", info.name, info.backend);

    let hm = Heightmap::synthetic(1024);
    let planet = mesh::build(&hm, 6.371e6, 16, 16);
    let mut renderer = Renderer::new(device, std::sync::Arc::new(planet), &[Format::Rgba8UnormSrgb]).expect("renderer");
    let bless = std::env::var_os("FIRST_LIGHT_BLESS").is_some();
    let mut failures = Vec::new();

    for shot in shots() {
        renderer.look.exaggeration = shot.exaggeration;
        let camera = shot.globe.camera(renderer.radius());
        let actual = renderer
            .render_to_image(camera, shot.time_h * 3600.0, WIDTH, HEIGHT)
            .expect("render failed");
        let golden_path = golden_dir().join(format!("{}.png", shot.name));

        if bless {
            std::fs::create_dir_all(golden_dir()).unwrap();
            actual.save(&golden_path).unwrap();
            eprintln!("blessed {}", golden_path.display());
            continue;
        }
        let golden = match image::open(&golden_path) {
            Ok(img) => img.into_rgba8(),
            Err(e) => {
                failures.push(format!("{}: no golden ({e}); run with FIRST_LIGHT_BLESS=1", shot.name));
                continue;
            }
        };
        if golden.dimensions() != actual.dimensions() {
            failures.push(format!("{}: size {:?} vs golden {:?}", shot.name, actual.dimensions(), golden.dimensions()));
            continue;
        }

        let mut differing = 0usize;
        let mut any_difference = 0usize;
        let mut worst = 0u8;
        let diff = image::RgbaImage::from_fn(WIDTH, HEIGHT, |x, y| {
            let (a, g) = (actual.get_pixel(x, y), golden.get_pixel(x, y));
            let d = (0..3).map(|c| a[c].abs_diff(g[c])).max().unwrap();
            worst = worst.max(d);
            any_difference += (d > 0) as usize;
            if d > TOLERANCE.channel {
                differing += 1;
                image::Rgba([255, 0, 255, 255])
            } else {
                let v = g[0] / 3 + g[1] / 3 + g[2] / 3;
                image::Rgba([v / 2, v / 2, v / 2, 255])
            }
        });
        let fraction = differing as f64 / (WIDTH * HEIGHT) as f64;
        eprintln!(
            "{}: {:.4}% of pixels differ by more than {}; {} pixels differ at all; worst channel difference {}",
            shot.name,
            fraction * 100.0,
            TOLERANCE.channel,
            any_difference,
            worst
        );
        if fraction > TOLERANCE.fraction {
            std::fs::create_dir_all(out_dir()).unwrap();
            actual.save(out_dir().join(format!("{}.actual.png", shot.name))).unwrap();
            diff.save(out_dir().join(format!("{}.diff.png", shot.name))).unwrap();
            failures.push(format!(
                "{}: {:.3}% of pixels differ (limit {:.3}%); see {}",
                shot.name,
                fraction * 100.0,
                TOLERANCE.fraction * 100.0,
                out_dir().display()
            ));
        }
    }
    assert!(failures.is_empty(), "golden mismatches:\n  {}", failures.join("\n  "));
}

/// The renderer is deterministic on one machine: same inputs, bit-identical pixels.
#[test]
fn rendering_is_repeatable() {
    let Ok(device) = create_device() else {
        eprintln!("SKIPPED repeatability test: no GPU adapter");
        return;
    };
    let hm = Heightmap::synthetic(256);
    let planet = mesh::build(&hm, 6.371e6, 4, 8);
    let mut renderer = Renderer::new(device, std::sync::Arc::new(planet), &[Format::Rgba8UnormSrgb]).expect("renderer");
    let shot = &shots()[0];
    let camera = shot.globe.camera(renderer.radius());
    let a = renderer.render_to_image(camera, 3600.0, 160, 90).unwrap();
    let b = renderer.render_to_image(camera, 3600.0, 160, 90).unwrap();
    assert!(a == b, "two renders of the same frame differ");
}
