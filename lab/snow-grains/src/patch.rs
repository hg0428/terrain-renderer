//! Relight the same explicit grains across a crest and its cast shadow. Measure true
//! finite-disc exits alongside a wider-disc control, without using the flat-pack closure
//! after a fixed event count. Save linear components so glints cannot hide weak broad return.
use crate::camera::{Light, first_event};
use crate::common::{Args, build, out_dir, write_json};
use crate::geom::fresnel;
use crate::macro_img::{srgb, write_film};
use crate::rng::{Rng, par_chunks};
use crate::scene::{Air, Crest, Scene};
use crate::stats::view_dir;
use crate::walk::{End, N_ICE, WalkStats};
use glam::DVec3 as V3;
use serde_json::json;

#[derive(Clone, Copy, Default)]
struct Pixel {
    sky: V3,
    first_sun: V3,
    later_sun: V3,
    wide_sun: V3,
    wide_first: V3,
    truncated: V3,
    paths: u64,
    exact_hits: u64,
    wide_hits: u64,
    tail_paths: u64,
}

impl Pixel {
    fn observe(
        &mut self,
        light: Light,
        wide: Light,
        events: u32,
        dir: V3,
        weight: V3,
        sky_rgb: V3,
    ) {
        self.sky += weight * sky_rgb;
        let cosine = dir.dot(light.s);
        if cosine > light.cos_r {
            self.exact_hits += 1;
            let component = if events == 1 {
                &mut self.first_sun
            } else {
                &mut self.later_sun
            };
            *component += weight * light.l_sun;
        }
        if cosine > wide.cos_r {
            self.wide_hits += 1;
            let component = if events == 1 {
                &mut self.wide_first
            } else {
                &mut self.wide_sun
            };
            *component += weight * wide.l_sun;
        }
    }
}

/// Sample the emitter first and map each direction to the reflecting point on a sphere.
/// For a fixed orthographic view, dω_half = dω_sun / (4 dot(view, half)). That cosine
/// cancels in projected area, leaving r² dω_sun / 4. Visibility is traced at both ends.
pub(crate) fn sphere_reflections(
    scene: &Scene,
    light: Light,
    view: V3,
    right: V3,
    up: V3,
    centre: V3,
    width: usize,
    height: usize,
    pitch: f64,
    light_samples: usize,
    seed: u64,
) -> (Vec<f64>, u64) {
    let half_w = width as f64 * pitch * 0.5;
    let half_h = height as f64 * pitch * 0.5;
    let mut lo = V3::splat(f64::INFINITY);
    let mut hi = -lo;
    for x in [-half_w, half_w] {
        for y in [-half_h, half_h] {
            let base = centre + x * right + y * up;
            for z in [scene.floor_z, scene.ztop] {
                let corner = base + (z - base.z) / view.z * view;
                lo = lo.min(corner);
                hi = hi.max(corner);
            }
        }
    }
    let (u, v) = light.s.any_orthonormal_pair();
    let mut film = vec![0.0; width * height];
    let mut rng = Rng::new(seed, 0xe39);
    let mut visible = 0;
    scene.visit_spheres(lo, hi, |c, radius| {
        let relative = c - centre;
        if relative.dot(right).abs() > half_w + radius || relative.dot(up).abs() > half_h + radius {
            return;
        }
        let scale = light.e_perp * radius * radius / (4.0 * pitch * pitch * light_samples as f64);
        for _ in 0..light_samples {
            let mu = 1.0 - rng.unit() * (1.0 - light.cos_r);
            let (sin, cos) = (std::f64::consts::TAU * rng.unit()).sin_cos();
            let toward_sun = mu * light.s + (1.0 - mu * mu).sqrt() * (cos * u + sin * v);
            let normal = (view + toward_sun).normalize();
            let point = c + radius * normal;
            if point.z < scene.floor_z {
                continue;
            }
            let local = point - centre;
            let x = ((local.dot(right) + half_w) / pitch).floor() as isize;
            let y = ((half_h - local.dot(up)) / pitch).floor() as isize;
            if x < 0 || x >= width as isize || y < 0 || y >= height as isize {
                continue;
            }
            let outside = point + normal * 1e-10;
            if scene.locate(outside).is_some()
                || !matches!(scene.trace_air(outside, view), Air::Escaped)
                || !matches!(scene.trace_air(outside, toward_sun), Air::Escaped)
            {
                continue;
            }
            let reflectance = fresnel(view.dot(normal), 1.0 / N_ICE).0;
            film[y as usize * width + x as usize] += reflectance * scale;
            visible += 1;
        }
    });
    (film, visible)
}

pub fn run(args: &Args) {
    let started = std::time::Instant::now();
    let w = args.usize("width", 192);
    let h = args.usize("height", 128);
    let spp = args.usize("spp", 256);
    let nx = u32::try_from(args.usize("nx", 128)).expect("event limit exceeds u32");
    let pixel_pitch = args.f64("pixel-mm", 0.25) * 1e-3;
    let crest_height = args.f64("crest-mm", 12.0) * 1e-3;
    let cells = args.usize("crest-cells", 6);
    let sun_zen = args.f64("sun-zen", 78.0);
    let sun_az = args.f64("sun-az", 0.0);
    let wide_radius = args.f64("wide-deg", 8.0);
    let view_zen = args.f64("view-zen", 66.0);
    let view_az = args.f64("view-az", 180.0);
    let seed = args.usize("film-seed", 31) as u64;
    let disc_samples = args.usize("disc-samples", 32);
    let exposure = args.f64("exposure", 0.8);
    let sky = args.list("sky-rgb", &[0.08, 0.13, 0.22]);
    assert!(w > 0 && h > 0 && spp > 0 && nx >= 2 && cells > 0);
    assert!(
        pixel_pitch.is_finite()
            && pixel_pitch > 0.0
            && crest_height.is_finite()
            && crest_height >= 0.0
    );
    assert!((0.0..90.0).contains(&view_zen) && (0.0..90.0).contains(&sun_zen));
    assert!(wide_radius > 0.265 && wide_radius <= 90.0 - sun_zen);
    assert!(view_az.is_finite() && sun_az.is_finite() && exposure.is_finite() && exposure > 0.0);
    assert!(sky.len() == 3 && sky.iter().all(|v| v.is_finite() && *v >= 0.0));
    let sky_rgb = V3::new(sky[0], sky[1], sky[2]);
    let mut b = build(args);
    let wavelength = b.lxy * cells as f64;
    if crest_height > 0.0 {
        b.medium.scene = b.medium.scene.with_crest(Crest {
            height: crest_height,
            cells_per_wavelength: cells,
        });
    }
    let light = Light::new(sun_zen, sun_az, 0.265, 0.0);
    let wide = Light::new(sun_zen, sun_az, wide_radius, 0.0);
    let view = view_dir(view_zen, view_az);
    let right = V3::Z.cross(view).normalize_or(V3::Y);
    let up = view.cross(right);
    let centre = V3::new(
        args.f64("centre-x-mm", -wavelength * 0.16 * 1e3) * 1e-3,
        b.lxy * 0.5,
        crest_height * 0.5,
    );
    let half_w = w as f64 * pixel_pitch / 2.0;
    let half_h = h as f64 * pixel_pitch / 2.0;
    let distance = (b.medium.scene.ztop - centre.z + half_h * up.z + 1e-5) / view.z;
    let medium = &b.medium;
    let packed = started.elapsed();
    let conditioned = match b.spec.shape {
        crate::pack::Shape::Sphere | crate::pack::Shape::Cluster if disc_samples > 0 => {
            Some(sphere_reflections(
                &medium.scene,
                light,
                view,
                right,
                up,
                centre,
                w,
                h,
                pixel_pitch,
                disc_samples,
                seed,
            ))
        }
        _ => None,
    };
    let rows = par_chunks(h, 1, |j, _| {
        let mut row = vec![Pixel::default(); w];
        for (i, px) in row.iter_mut().enumerate() {
            let mut rng = Rng::new(seed, (j * w + i) as u64);
            for _ in 0..spp {
                let x = (i as f64 + rng.unit()) * pixel_pitch - half_w;
                let y = half_h - (j as f64 + rng.unit()) * pixel_pitch;
                let ray_origin = centre + view * distance + right * x + up * y;
                let Some(first) = first_event(medium, ray_origin, -view) else {
                    continue;
                };
                for (weight, mut state) in first.children {
                    if weight == 0.0 {
                        continue;
                    }
                    px.paths += 1;
                    let mut stats = WalkStats::default();
                    match medium.walk(&mut state, &mut rng, nx, &mut stats) {
                        End::Exit { dir, .. } => {
                            px.observe(light, wide, state.events, dir, state.w * weight, sky_rgb)
                        }
                        End::Truncated => px.truncated += state.w * weight,
                        End::Dead => {}
                    }
                    px.tail_paths += u64::from(stats.tail_visits > 0);
                }
            }
        }
        row
    });

    let dir = out_dir(args);
    type Component = fn(&Pixel) -> V3;
    let components: [(&str, Component); 8] = [
        ("sky", |px| px.sky),
        ("first-sun", |px| px.first_sun),
        ("later-sun", |px| px.later_sun),
        ("combined", |px| px.sky + px.first_sun + px.later_sun),
        ("wide-sun", |px| px.wide_sun + px.wide_first),
        ("wide-later", |px| px.wide_sun),
        ("wide-combined", |px| px.sky + px.wide_sun + px.wide_first),
        ("truncated", |px| px.truncated),
    ];
    let mut means = serde_json::Map::new();
    for (name, component) in components {
        let pixels = || rows.iter().flatten().map(|px| component(px) / spp as f64);
        write_film(&dir.join(format!("{name}.radiance.f32")), pixels())
            .expect("write component film");
        let mean = pixels().sum::<V3>() / (w * h) as f64;
        means.insert(name.into(), json!(mean.to_array()));
        // One recorded exposure for every component, with an sRGB preview and no spatial filter.
        let bytes = pixels()
            .flat_map(|p| (p * exposure).to_array().map(srgb))
            .collect();
        image::RgbImage::from_raw(w as u32, h as u32, bytes)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .expect("write component preview");
    }
    if let Some((first_sun, _)) = &conditioned {
        write_film(
            &dir.join("conditioned-first.radiance.f32"),
            first_sun.iter().copied().map(V3::splat),
        )
        .expect("write emitter-sampled film");
        let bytes = first_sun
            .iter()
            .flat_map(|x| [srgb(x * exposure); 3])
            .collect();
        image::RgbImage::from_raw(w as u32, h as u32, bytes)
            .unwrap()
            .save(dir.join("conditioned-first.png"))
            .expect("write emitter-sampled preview");
    }
    let counts = |f: fn(&Pixel) -> u64| rows.iter().flatten().map(f).sum::<u64>();
    write_json(
        args,
        "patch.json",
        &json!({
            "pack": b.info,
            "camera": {"view_zenith": view_zen, "view_azimuth": view_az, "centre_m": centre.to_array(),
                "right": right.to_array(), "up": up.to_array(), "pixel_mm": pixel_pitch * 1e3,
                "lens": "orthographic, sharp"},
            "image": {"width": w, "height": h, "exposure": exposure,
                "film": "top-left, row-major RGBA f32 little-endian; relative to a white Lambertian facing the sun"},
            "crest": {"height_mm": crest_height * 1e3, "wavelength_mm": wavelength * 1e3},
            "light": {"sun_zenith": sun_zen, "sun_azimuth": sun_az, "exact_radius_deg": 0.265,
                "diagnostic_radius_deg": wide_radius, "sky_rgb": sky},
            "spp": spp, "film_seed": seed, "max_events": nx, "tail": args.str("tail", "grain"),
            "explicit_floor_mm": b.medium.scene.floor_z * 1e3, "paths": counts(|px| px.paths),
            "exact_solar_hits": counts(|px| px.exact_hits), "wide_solar_hits": counts(|px| px.wide_hits),
            "conditioned_first": conditioned.as_ref().map(|(film, visible)| json!({
                "samples_per_sphere": disc_samples, "visible_samples": visible,
                "mean": film.iter().sum::<f64>() / (w * h) as f64,
            })),
            "paths_visiting_tail": counts(|px| px.tail_paths),
            "caps_or_lost_in_grain": crate::walk::CAPPED.load(std::sync::atomic::Ordering::Relaxed),
            "mean_film_rgb": means, "setup_seconds": packed.as_secs_f64(),
            "elapsed_seconds": started.elapsed().as_secs_f64(),
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Grain;

    // Detects a missing projected-area Jacobian, incorrect flux units or self-occlusion.
    #[test]
    fn emitter_sampled_sphere_matches_normal_incidence_reflection() {
        let centre = V3::new(5.0, 5.0, 9.0);
        let radius = 0.2f64;
        let grain = Grain::spheres(&[(centre, radius)], centre, radius);
        let scene = Scene::new(vec![grain], 10.0, 10.0, 1);
        let light = Light::new(0.0, 0.0, 0.265, 0.0);
        let pitch = 0.05f64;
        let (film, visible) = sphere_reflections(
            &scene,
            light,
            V3::Z,
            V3::X,
            V3::Y,
            centre - 10.0 * V3::Z,
            16,
            16,
            pitch,
            256,
            31,
        );
        let measured = film.iter().sum::<f64>() * pitch.powi(2);
        let expected = light.e_perp * radius.powi(2) * fresnel(1.0, 1.0 / N_ICE).0 / 4.0;
        assert_eq!(visible, 256);
        assert!((measured / expected - 1.0).abs() < 1e-8);
    }
}
