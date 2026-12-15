//! A macro picture of the packed surface lit by a low sun, for comparison with a photograph.
//! Orthographic camera, square image pixels, fixed exposure, sRGB transfer curve, no other
//! tone mapping, no bloom, no noise reduction.
use crate::camera::{self, Counts, Light};
use crate::common::{Args, build, out_dir, write_json};
use crate::rng::{Rng, par_chunks};
use crate::stats::view_dir;
use glam::DVec3 as V3;
use serde_json::json;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub fn srgb(x: f64) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let v = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (v * 255.0 + 0.5) as u8
}

// Linear RGBA f32, top-left row first, like the Explorer film. Radiance units are
// relative to white Lambertian at normal incidence under the direct sun.
pub fn write_film(path: &Path, pixels: impl Iterator<Item = V3>) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    for c in pixels {
        for value in [c.x as f32, c.y as f32, c.z as f32, 1.0] {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()
}

pub fn run(a: &Args) {
    let b = build(a);
    let (zen, az) = (a.f64("view-zen", 60.0), a.f64("view-az", 180.0));
    let pixel = a.f64("pixel-mm", 0.02) * 1e-3;
    let (w, h) = (a.usize("width", 512), a.usize("height", 512));
    let spp = a.usize("spp", 32);
    let film_seed = a.usize("film-seed", 31) as u64;
    let exposure = a.f64("exposure", 0.8);
    let sun_zen = a.f64("sun-zen", 74.0);
    let sun_az = a.f64("sun-az", 0.0);
    let sun_radius = a.f64("sun-radius-deg", 0.265);
    let sky = a.f64("sky", 0.12);
    let light = Light::new(sun_zen, sun_az, sun_radius, sky);
    let (nx, nx_sun) = (a.usize("nx", 16) as u32, a.usize("nx-sun", 3) as u32);
    let view = view_dir(zen, az);
    let cl = camera::calibrate(&b.medium, &light, view, nx, b.lxy, a.usize("pilot", 100_000), 4242);
    // Image axes: `up` points away from the camera along the ground, `right` completes a
    // right-handed frame for a viewer looking along -view.
    let hz = V3::new(az.to_radians().cos(), az.to_radians().sin(), 0.0);
    let (sz, cz) = zen.to_radians().sin_cos();
    let up = -hz * cz + V3::Z * sz;
    let right = (-view).cross(up).normalize();
    let centre = V3::new(b.lxy / 2.0, b.lxy / 2.0, 0.0);
    let half = V3::new(w as f64 * pixel / 2.0, h as f64 * pixel / 2.0, 0.0);
    let dist = (half.y * sz + b.medium.scene.ztop + 1e-5) / cz;
    let t0 = std::time::Instant::now();
    let rows = par_chunks(h, 1, |j, _| {
        let mut counts = Counts::default();
        let mut row = vec![(V3::ZERO, V3::ZERO); w];
        for (i, px) in row.iter_mut().enumerate() {
            let mut rng = Rng::new(film_seed, (j * w + i) as u64);
            let mut first_event = V3::ZERO;
            let mut later_events = V3::ZERO;
            for _ in 0..spp {
                let x = (i as f64 + rng.unit()) * pixel - half.x;
                let y = (h as f64 - 1.0 - j as f64 + rng.unit()) * pixel - half.y;
                let o = centre + right * x + up * y + view * dist;
                if let Some(s) = camera::sample(&b.medium, &light, &cl, nx, nx_sun, o, -view, &mut rng, &mut counts) {
                    first_event += s.spec;
                    later_events += s.ns;
                }
            }
            *px = (first_event / spp as f64, later_events / spp as f64);
        }
        row
    });
    let mut img = image::RgbImage::new(w as u32, h as u32);
    let (mut mean, mut mx) = (0.0, 0.0f64);
    for (j, row) in rows.iter().enumerate() {
        for (i, &(first, later)) in row.iter().enumerate() {
            let c = first + later;
            let e = c * exposure;
            img.put_pixel(i as u32, j as u32, image::Rgb([srgb(e.x), srgb(e.y), srgb(e.z)]));
            mean += c.y;
            mx = mx.max(c.y);
        }
    }
    mean /= (w * h) as f64;
    let dir = out_dir(a);
    let stem = format!("macro-{}", b.info.shape);
    let path = dir.join(format!("{stem}.png"));
    let first_path = dir.join(format!("{stem}.first.radiance.f32"));
    let later_path = dir.join(format!("{stem}.later.radiance.f32"));
    write_film(&first_path, rows.iter().flatten().map(|&(first, _)| first))
        .expect("write first-interaction film");
    write_film(&later_path, rows.iter().flatten().map(|&(_, later)| later))
        .expect("write later-interaction film");
    img.save(&path).expect("write png");
    println!(
        "macro: {} grains, {w}x{h} pixels of {} mm, view zenith {zen} azimuth {az}, sun zenith {sun_zen}, spp {spp}; mean green radiance {mean:.4}, max {mx:.2}, exposure {exposure}, sRGB curve, {:.0}s\nwrote {}",
        b.info.shape, pixel * 1e3, t0.elapsed().as_secs_f64(), path.display()
    );
    write_json(a, &format!("{stem}.json"), &json!({
        "pack": b.info,
        "mean_green_radiance": mean,
        "max_green_radiance": mx,
        "exposure": exposure,
        "view_zenith": zen,
        "view_azimuth": az,
        "sun_zenith": sun_zen,
        "sun_azimuth": sun_az,
        "sun_radius_deg": sun_radius,
        "sky_radiance": sky,
        "spp": spp,
        "film_seed": film_seed,
        "explicit_events": nx,
        "exact_solar_events": nx_sun,
        "pixel_mm": pixel * 1e3,
        "width": w,
        "height": h,
        "films": {
            "first_interaction": first_path.file_name(),
            "later_interactions": later_path.file_name(),
            "format": "row-major, top-left origin, little-endian RGBA f32, relative radiance"
        }
    }));
}
