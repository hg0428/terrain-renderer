//! Source-sampled directional films for the explicit-grain lab. A camera cone
//! trades angular resolution for variance. The integrator reports each cone
//! separately so widening it cannot quietly become part of the snow material.
use crate::camera::Light;
use crate::common::{Args, build, out_dir, write_json};
use crate::geom::{fresnel, refract};
use crate::macro_img::{srgb, write_film};
use crate::rng::{Rng, par_chunks};
use crate::scene::{Air, Bank, Crest, Layer, Scene};
use crate::stats::view_dir;
use crate::walk::{End, Medium, N_ICE, WalkStats};
use glam::{DVec2 as V2, DVec3 as V3};
use serde_json::json;

struct Film {
    width: usize,
    height: usize,
    pitch: f64,
    centre: V3,
    view: V3,
    right: V3,
    up: V3,
    // World bounds of the camera prism from the floor to the highest grain.
    lo: V2,
    hi: V2,
}

impl Film {
    fn new(width: usize, height: usize, pitch: f64, centre: V3, view: V3, z: [f64; 2]) -> Self {
        let right = V3::Z.cross(view).normalize_or(V3::Y);
        let up = view.cross(right);
        let mut lo = V2::splat(f64::INFINITY);
        let mut hi = -lo;
        for x in [-0.5, 0.5] {
            for y in [-0.5, 0.5] {
                let edge =
                    centre + right * (x * pitch * width as f64) + up * (y * pitch * height as f64);
                for height in z {
                    let pos = edge + view * ((height - edge.z) / view.z);
                    let xy = V2::new(pos.x, pos.y);
                    lo = lo.min(xy);
                    hi = hi.max(xy);
                }
            }
        }
        Self {
            width,
            height,
            pitch,
            centre,
            view,
            right,
            up,
            lo,
            hi,
        }
    }

    fn camera_origin(&self, top: f64, x: usize, y: usize, rng: &mut Rng) -> V3 {
        let sx = (x as f64 + rng.unit() - self.width as f64 * 0.5) * self.pitch;
        let sy = (self.height as f64 * 0.5 - y as f64 - rng.unit()) * self.pitch;
        let point = self.centre + self.right * sx + self.up * sy;
        point + self.view * ((top + 1e-8 - point.z) / self.view.z)
    }

    fn deposit(&self, period: V2, point: V3, mut record: impl FnMut(usize)) {
        let x0 = ((self.lo.x - point.x) / period.x).ceil() as i64;
        let x1 = ((self.hi.x - point.x) / period.x).floor() as i64;
        let y0 = ((self.lo.y - point.y) / period.y).ceil() as i64;
        let y1 = ((self.hi.y - point.y) / period.y).floor() as i64;
        for tile_y in y0..=y1 {
            for tile_x in x0..=x1 {
                let repeated =
                    point + V3::new(tile_x as f64 * period.x, tile_y as f64 * period.y, 0.0);
                if let Some(pixel) = self.pixel(repeated) {
                    record(pixel);
                }
            }
        }
    }

    fn pixel(&self, point: V3) -> Option<usize> {
        let relative = point - self.centre;
        let px = (relative.dot(self.right) / self.pitch + self.width as f64 * 0.5).floor();
        let py = (self.height as f64 * 0.5 - relative.dot(self.up) / self.pitch).floor();
        (px >= 0.0 && px < self.width as f64 && py >= 0.0 && py < self.height as f64)
            .then(|| py as usize * self.width + px as usize)
    }
}

struct Transmission {
    entry_normal: V3,
    exit_normal: V3,
    chord_in_radii: f64,
    differential: f64,
}

/// Invert the deviation for two refractions through one sphere. The Jacobian
/// converts incident projected area to outgoing solid angle at the camera.
fn sphere_transmission(incident: V3, view: V3) -> Option<Transmission> {
    let eta = 1.0 / N_ICE;
    let cosine = incident.dot(view).clamp(-1.0, 1.0);
    let half_sin = ((1.0 - cosine) * 0.5).sqrt();
    let half_cos = ((1.0 + cosine) * 0.5).sqrt();
    if half_cos <= eta {
        return None;
    }
    let (sin_i, cos_i) = half_sin.atan2(half_cos - eta).sin_cos();
    let tangent = (view - incident * cosine).normalize_or_zero();
    let entry_normal = -incident * cos_i - tangent * sin_i;
    let (reflectance, cos_t) = fresnel(cos_i, eta);
    let cos_t = cos_t.unwrap();
    let inside = refract(incident, entry_normal, eta, cos_i, cos_t);
    let chord_in_radii = 2.0 * cos_t;
    let exit_normal = (entry_normal + inside * chord_in_radii).normalize();
    let angular_slope = 2.0 * (1.0 - eta * cos_i / cos_t);
    // sin(i) / sin(deviation), in a form with a finite collinear limit.
    let ratio = 0.5 / (half_cos * half_sin.hypot(half_cos - eta));
    let differential = ratio * cos_i / angular_slope * (1.0 - reflectance).powi(2);
    Some(Transmission {
        entry_normal,
        exit_normal,
        chord_in_radii,
        differential,
    })
}

fn visible(scene: &Scene, point: V3, normal: V3, outgoing: V3) -> bool {
    if point.z < scene.floor_z {
        return false;
    }
    let origin = point + normal * 1e-10;
    scene.locate(origin).is_none() && matches!(scene.trace_air(origin, outgoing), Air::Escaped)
}

fn conditioned_transmission(
    medium: &Medium,
    film: &Film,
    light: Light,
    samples: usize,
    seed: u64,
) -> Vec<V3> {
    let scene = &medium.scene;
    let (u, v) = light.s.any_orthonormal_pair();
    let mut result = vec![V3::ZERO; film.width * film.height];
    let mut rng = Rng::new(seed, 3856);
    scene.visit_spheres(
        V3::new(film.lo.x, film.lo.y, scene.floor_z),
        V3::new(film.hi.x, film.hi.y, scene.ztop),
        |centre, radius| {
            let scale = light.e_perp * radius.powi(2) / (film.pitch.powi(2) * samples as f64);
            for _ in 0..samples {
                let mu = 1.0 - rng.unit() * (1.0 - light.cos_r);
                let (s, c) = (std::f64::consts::TAU * rng.unit()).sin_cos();
                let sun = mu * light.s + (1.0 - mu * mu).sqrt() * (c * u + s * v);
                let Some(path) = sphere_transmission(-sun, film.view) else {
                    continue;
                };
                let exit = centre + radius * path.exit_normal;
                let Some(pixel) = film.pixel(exit) else {
                    continue;
                };
                if visible(scene, exit, path.exit_normal, film.view)
                    && visible(
                        scene,
                        centre + radius * path.entry_normal,
                        path.entry_normal,
                        sun,
                    )
                {
                    let absorption = (-medium.optics.k_ice * (radius * path.chord_in_radii)).exp();
                    result[pixel] += absorption * (scale * path.differential);
                }
            }
        },
    );
    result
}

fn write_visibility_guide(
    scene: &Scene,
    film: &Film,
    light: Light,
    samples: usize,
    seed: u64,
    dir: &std::path::Path,
) {
    let (u, v) = light.s.any_orthonormal_pair();
    let rows = par_chunks(film.height, 1, |y, _| {
        (0..film.width)
            .map(|x| {
                let mut rng = Rng::new(seed, (y * film.width + x) as u64);
                let mut result = V3::ZERO;
                for _ in 0..samples {
                    let origin = film.camera_origin(scene.ztop, x, y, &mut rng);
                    let Air::Hit { p, n, .. } = scene.trace_air(origin, -film.view) else {
                        continue;
                    };
                    let mu = 1.0 - rng.unit() * (1.0 - light.cos_r);
                    let (s, c) = (std::f64::consts::TAU * rng.unit()).sin_cos();
                    let sun = mu * light.s + (1.0 - mu * mu).sqrt() * (c * u + s * v);
                    let cosine = n.dot(sun);
                    if cosine > 0.0 && visible(scene, p, n, sun) {
                        result.x += 1.0;
                        result.y += cosine;
                    }
                    result.z += p.z;
                }
                result / samples as f64
            })
            .collect::<Vec<_>>()
    });
    write_film(&dir.join("geometry-guide.f32"), rows.into_iter().flatten())
        .expect("write geometry guide");
}

/// The two path classes replaced by disc integration must never leak back
/// into the remaining transport, including when walking from the camera.
fn path_class(events: u32, stats: &WalkStats) -> usize {
    match events {
        1 if stats.tail_visits == 0 => 0,
        2 if stats.single_sphere_transmission && stats.tail_visits == 0 => 1,
        _ => 2,
    }
}

/// Under uniform skylight every escaping eye path sees the same radiance.
/// Trace one ray per subpixel sample, with no acceptance cone or directional
/// closure. Keep the unreturned throughput separate from the lower estimate.
fn camera_sky(
    medium: &Medium,
    film: &Film,
    sky: V3,
    light: Light,
    guide_angle: f64,
    source_radii: &[f64],
    first_solar_event: u32,
    spp: usize,
    max_events: u32,
    seed: u64,
    dir: &std::path::Path,
) -> serde_json::Value {
    let pixels = film.width * film.height;
    // Record the fraction of residual paths reaching the neighbourhood of
    // the source. This is an auxiliary feature, never a radiance term.
    let cos_guide = guide_angle.to_radians().cos();
    // Integrate nested uniform source discs along exactly the same eye
    // paths. The interval [first_solar_event, max_events) counts explicit
    // interfaces only. The irradiance convention is the same as Light::new.
    let discs: Vec<_> = source_radii.iter().map(|&r| Light::disc(light.e_perp, r)).collect();
    let chunks = par_chunks(pixels, 64, |lo, hi| {
        (lo..hi)
            .map(|i| {
                let mut rng = Rng::new(seed ^ 0x57c9, i as u64);
                let mut value = V3::ZERO;
                let mut unfinished = V3::ZERO;
                let mut guide = V3::ZERO;
                let mut solar = vec![V3::ZERO; discs.len()];
                for _ in 0..spp {
                    let origin = film.camera_origin(
                        medium.scene.ztop, i % film.width, i / film.width, &mut rng,
                    );
                    let mut state = medium.start_state(origin, -film.view);
                    let mut stats = WalkStats::default();
                    match medium.walk(&mut state, &mut rng, max_events, &mut stats) {
                        End::Exit { dir, .. } => {
                            value += state.w;
                            let cosine = dir.dot(light.s);
                            if state.events >= first_solar_event {
                                for (sum, &(cutoff, _)) in solar.iter_mut().zip(&discs) {
                                    if cosine > cutoff {
                                        *sum += state.w;
                                    }
                                }
                            }
                            if guide_angle > 0.0 && path_class(state.events, &stats) == 2 {
                                if cosine > cos_guide {
                                    guide.x += state.w.y;
                                    guide.y += state.w.y * (cosine - cos_guide) / (1.0 - cos_guide);
                                }
                                guide.z += state.w.y;
                            }
                        }
                        End::Truncated => unfinished += state.w,
                        End::Dead => {}
                    }
                }
                (sky * value / spp as f64, unfinished / spp as f64, guide / spp as f64, solar)
            })
            .collect::<Vec<_>>()
    });
    let values = chunks.iter().flatten();
    for (index, &(_, energy)) in discs.iter().enumerate() {
        write_film(
            &dir.join(format!("camera-sun{index}.radiance.f32")),
            values.clone().map(|v| v.3[index] * (energy / spp as f64)),
        ).expect("write camera solar film");
    }
    if guide_angle > 0.0 {
        write_film(&dir.join("escape-guide.f32"), values.clone().map(|v| v.2))
            .expect("write residual escape probabilities");
    }
    write_film(&dir.join("camera-sky.radiance.f32"), values.clone().map(|v| v.0))
        .expect("write eye-path sky film");
    write_film(&dir.join("camera-unfinished.f32"), values.clone().map(|v| v.1))
        .expect("write unfinished eye throughput");
    let mean = values.clone().map(|v| v.0).sum::<V3>() / pixels as f64;
    let unfinished = values.map(|v| v.1).sum::<V3>() / pixels as f64;
    json!({"spp": spp, "mean": mean.to_array(), "unfinished_rgb": unfinished.to_array()})
}

#[derive(Clone, Copy)]
enum Emitter {
    Sun { light: Light, u: V3, v: V3 },
    Sky(V3),
}

impl Emitter {
    fn sample(self, rng: &mut Rng) -> (V3, V3) {
        let (s, c) = (std::f64::consts::TAU * rng.unit()).sin_cos();
        let t = rng.unit();
        match self {
            Self::Sun { light, u, v } => {
                let cosine = 1.0 - t * (1.0 - light.cos_r);
                let dir = cosine * light.s + (1.0 - cosine * cosine).sqrt() * (c * u + s * v);
                (-dir, V3::splat(light.e_perp * dir.z))
            }
            Self::Sky(rgb) => {
                let dir = V3::new(t.sqrt() * c, t.sqrt() * s, (1.0 - t).sqrt());
                // Cosine-weighting cancels the projected-area factor at launch.
                (-dir, std::f64::consts::PI * rgb)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Hit {
    pixel: usize,
    shell: usize,
    weight: V3,
    component: usize,
}

struct Batch {
    hits: Vec<Hit>,
    incident: V3,
    escaped: V3,
    truncated: V3,
    roulette_terminated: usize,
}

/// Continue long paths stochastically. An individual survivor can carry more
/// weight than the original launch, while the expected contribution is unchanged.
#[derive(Clone, Copy)]
struct PathLimit {
    last_event: u32,
    first_roulette: u32,
    event_step: u32,
    survival: f64,
}

fn trace(
    medium: &Medium,
    film: &Film,
    period: V2,
    cosines: &[f64],
    emitter: Emitter,
    count: usize,
    limit: PathLimit,
    seed: u64,
) -> Vec<Batch> {
    let height = medium.scene.ztop + 1e-9;
    par_chunks(count, 8192, |lo, hi| {
        let mut batch = Batch {
            hits: Vec::new(),
            incident: V3::ZERO,
            escaped: V3::ZERO,
            truncated: V3::ZERO,
            roulette_terminated: 0,
        };
        for index in lo..hi {
            let mut rng = Rng::new(seed, index as u64);
            let origin = V3::new(rng.unit() * period.x, rng.unit() * period.y, height);
            let (ray, flux) = emitter.sample(&mut rng);
            let mut state = medium.start_state(origin, ray);
            batch.incident += flux;
            let mut stats = WalkStats::default();
            let mut stop = limit.last_event.min(limit.first_roulette);
            let end = loop {
                let end = medium.walk(&mut state, &mut rng, stop, &mut stats);
                if !matches!(end, End::Truncated) || stop == limit.last_event {
                    break end;
                }
                if rng.unit() >= limit.survival {
                    batch.roulette_terminated += 1;
                    break End::Dead;
                }
                state.w /= limit.survival;
                stop = stop.saturating_add(limit.event_step).min(limit.last_event);
            };
            match end {
                End::Exit { dir, .. } => {
                    let weight = state.w * flux;
                    batch.escaped += weight;
                    if let Some(shell) = cosines.iter().position(|c| dir.dot(film.view) > *c) {
                        let component = path_class(state.events, &stats);
                        // Project the last air segment's origin in the central view. The
                        // point and the true ray converge to the same pixel as the cone closes.
                        film.deposit(period, state.pos, |pixel| {
                            batch.hits.push(Hit {
                                pixel,
                                shell,
                                weight,
                                component,
                            });
                        });
                    }
                }
                End::Truncated => batch.truncated += state.w * flux,
                End::Dead => {}
            }
        }
        batch
    })
}

fn write_source(
    dir: &std::path::Path,
    name: &str,
    film: &Film,
    period: V2,
    cosines: &[f64],
    count: usize,
    exposure: f64,
    batches: Vec<Batch>,
) -> serde_json::Value {
    let pixels = film.width * film.height;
    let mut films = std::array::from_fn::<_, 3, _>(|_| vec![V3::ZERO; cosines.len() * pixels]);
    let mut counts = vec![[0; 3]; cosines.len()];
    let (mut incident, mut escaped, mut truncated) = (V3::ZERO, V3::ZERO, V3::ZERO);
    let mut roulette_terminated = 0;
    for batch in batches {
        incident += batch.incident;
        escaped += batch.escaped;
        truncated += batch.truncated;
        roulette_terminated += batch.roulette_terminated;
        for hit in batch.hits {
            for cone in hit.shell..cosines.len() {
                films[hit.component][cone * pixels + hit.pixel] += hit.weight;
                counts[cone][hit.component] += 1;
            }
        }
    }
    let mut results = Vec::new();
    for (cone, &cosine) in cosines.iter().enumerate() {
        let omega = std::f64::consts::TAU * (1.0 - cosine);
        let factor = period.x * period.y / (count as f64 * film.pitch.powi(2) * omega);
        // A vanishing cone measures the central ray; finite cones mix a range of directions.
        let prefix = format!("{name}-cone{cone}");
        let range = cone * pixels..(cone + 1) * pixels;
        let passes = films.each_ref().map(|buffer| &buffer[range.clone()]);
        let labels = ["first", "single-transmission", "other"];
        let mut means = serde_json::Map::new();
        for (index, data) in passes.into_iter().enumerate() {
            let label = labels[index];
            write_film(
                &dir.join(format!("{prefix}-{label}.radiance.f32")),
                data.iter().map(|value| *value * factor),
            )
            .expect("write photon component film");
            let mean = data.iter().copied().sum::<V3>() * (factor / pixels as f64);
            means.insert(
                label.into(),
                json!({"deposits": counts[cone][index], "mean": mean.to_array()}),
            );
        }
        let bytes = (0..pixels)
            .flat_map(|i| {
                let sum = passes[0][i] + passes[1][i] + passes[2][i];
                (sum * factor * exposure).to_array().map(srgb)
            })
            .collect();
        image::RgbImage::from_raw(film.width as u32, film.height as u32, bytes)
            .unwrap()
            .save(dir.join(format!("{prefix}.png")))
            .expect("write photon preview");
        results.push(json!({
            "radius_degrees": cosine.acos().to_degrees(),
            "components": means,
        }));
    }
    json!({
        "launched": count,
        "escape_fraction_rgb": (escaped / incident).to_array(),
        "truncated_fraction_rgb": (truncated / incident).to_array(),
        "roulette_terminated": roulette_terminated,
        "cones": results,
    })
}

pub fn run(args: &Args) {
    let started = std::time::Instant::now();
    let w = args.usize("width", 144);
    let h = args.usize("height", 100);
    let pitch = args.f64("pixel-mm", 0.25) * 1e-3;
    let height = args.f64("crest-mm", 12.0) * 1e-3;
    let cells = args.usize("crest-cells", 8);
    let across = args.usize("across-cells", 4);
    let radius_mm = args.f64("mound-radius-mm", 0.0);
    assert!(radius_mm.is_finite() && radius_mm >= 0.0);
    let mound_radius = (radius_mm > 0.0).then_some(radius_mm * 1e-3);
    let depth = args.f64("layer-mm", 0.0) * 1e-3;
    assert!(depth.is_finite() && depth >= 0.0);
    let layer = (depth > 0.0).then(|| Layer {
        depth,
        radius: args.f64("packet-radius-mm", 0.0) * 1e-3,
        peak: args.f64("packet-peak-mm", 0.0) * 1e-3,
        seed: args.usize("layer-seed", 1) as u64,
    });
    let bend = args.f64("bend", if mound_radius.is_some() { 0.0 } else { 0.08 });
    let ripple = args.f64("ripple-mm", 0.0) * 1e-3;
    let ripple_count = args.usize("ripple-count", 20);
    let phase_rms = args.f64("phase-rms", 0.0);
    let phase_seed = args.usize("phase-seed", 1) as u64;
    assert!(phase_rms.is_finite() && phase_rms >= 0.0);
    let photons = args.usize("photons", 1_000_000);
    let sky_photons = args.usize("sky-photons", photons);
    let max_events = u32::try_from(args.usize("nx", 384)).expect("invalid event count");
    let limit = PathLimit {
        last_event: max_events,
        first_roulette: u32::try_from(args.usize("roulette-after", max_events as usize))
            .expect("invalid roulette start"),
        event_step: 64,
        survival: args.f64("roulette-survival", 0.8),
    };
    let seed = args.usize("film-seed", 31) as u64;
    let exposure = args.f64("exposure", 1.0);
    let sun_zen = args.f64("sun-zen", 78.0);
    let sun_az = args.f64("sun-az", 0.0);
    let view_zen = args.f64("view-zen", 66.0);
    let view_az = args.f64("view-az", 180.0);
    let cones = args.list("cones-deg", &[3.0, 7.0, 13.0]);
    let sky = args.list("sky-rgb", &[0.075, 0.112, 0.175]);
    let sky_spp = args.usize("camera-sky-spp", 0);
    let source_radii = args.list("camera-sun-deg", &[]);
    let first_solar_event = u32::try_from(args.usize("camera-sun-first", 0))
        .expect("invalid minimum solar event count");
    assert!(first_solar_event == 0 || (!source_radii.is_empty() && first_solar_event < max_events));
    assert!(source_radii.is_empty() || sky_spp > 0);
    assert!(source_radii.iter().all(|&r| r >= 0.001 && r < 90.0 - sun_zen));
    assert!(source_radii.windows(2).all(|pair| pair[0] < pair[1]));
    let guide_spp = args.usize("guide-spp", 0);
    let guide_angle = args.f64("escape-guide-deg", 0.0);
    assert!(guide_angle == 0.0 || (sky_spp > 0 && (0.001..90.0).contains(&guide_angle)));
    let disc_samples = args.usize("disc-samples", 0);
    assert!(w > 0 && h > 0 && cells > 0 && across > 0 && max_events > 0);
    assert!(photons > 0 || sky_photons > 0 || sky_spp > 0 || disc_samples > 0 || guide_spp > 0);
    assert!(height.is_finite() && height >= 0.0 && pitch.is_finite() && pitch > 0.0);
    assert!((0.0..0.5).contains(&bend) && (0.0..89.735).contains(&sun_zen));
    assert!(ripple.is_finite() && ripple >= 0.0 && ripple_count > 0);
    assert!((0.0..90.0).contains(&view_zen) && view_az.is_finite() && sun_az.is_finite());
    assert!(sky.len() == 3 && sky.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(exposure.is_finite() && exposure > 0.0);
    assert!(
        limit.first_roulette > 0
            && limit.survival.is_finite()
            && limit.survival > 0.0
            && limit.survival <= 1.0
    );
    assert!(!cones.is_empty() && cones.iter().all(|v| *v > 0.0 && *v < 90.0 - view_zen));
    assert!(cones.windows(2).all(|pair| pair[0] < pair[1]));
    let cosines: Vec<_> = cones.iter().map(|v| v.to_radians().cos()).collect();

    let mut b = build(args);
    let period = V2::new(b.lxy * cells as f64, b.lxy * across as f64);
    if height > 0.0 || ripple > 0.0 || layer.is_some() {
        b.medium.scene = b.medium.scene.with_bank(
            Crest {
                height,
                cells_per_wavelength: cells,
            },
            Bank {
                across_cells: across,
                layer,
                mound_radius,
                bend,
                ripple_height: ripple,
                ripple_count,
                phase_rms,
                phase_seed,
            },
        );
    }
    let view = view_dir(view_zen, view_az);
    let centre = V3::new(
        args.f64("centre-x-mm", -period.x * 0.16 * 1e3) * 1e-3,
        args.f64("centre-y-mm", period.y * 0.34 * 1e3) * 1e-3,
        height * 0.5,
    );
    assert!(centre.is_finite());
    let film = Film::new(
        w,
        h,
        pitch,
        centre,
        view,
        [b.medium.scene.floor_z, b.medium.scene.ztop],
    );
    let light = Light::new(sun_zen, sun_az, 0.265, 0.0);
    let (u, v) = light.s.any_orthonormal_pair();
    let dir = out_dir(args);
    if guide_spp > 0 {
        write_visibility_guide(&b.medium.scene, &film, light, guide_spp, seed, &dir);
    }
    if disc_samples > 0 {
        assert!(matches!(
            b.spec.shape,
            crate::pack::Shape::Sphere | crate::pack::Shape::Cluster
        ), "conditioned sampling requires spherical components");
        let (reflection, _) = crate::patch::sphere_reflections(
            &b.medium.scene,
            light,
            view,
            film.right,
            film.up,
            centre,
            w,
            h,
            pitch,
            disc_samples,
            seed,
        );
        let transmission = conditioned_transmission(&b.medium, &film, light, disc_samples, seed);
        write_film(
            &dir.join("conditioned-reflection.radiance.f32"),
            reflection.into_iter().map(V3::splat),
        )
        .expect("write exact first reflection");
        write_film(
            &dir.join("conditioned-transmission.radiance.f32"),
            transmission.into_iter(),
        )
        .expect("write exact sphere transmission");
    }
    let eye_sky = (sky_spp > 0).then(|| {
        camera_sky(&b.medium, &film, V3::from_slice(&sky), light, guide_angle, &source_radii,
            first_solar_event, sky_spp, max_events, seed, &dir)
    });
    let sun = (photons > 0).then(|| {
        let sun_batches = trace(
            &b.medium,
            &film,
            period,
            &cosines,
            Emitter::Sun { light, u, v },
            photons,
            limit,
            seed,
        );
        write_source(
            &dir,
            "sun",
            &film,
            period,
            &cosines,
            photons,
            exposure,
            sun_batches,
        )
    });
    let sky_source = if sky_photons > 0 {
        let batches = trace(
            &b.medium,
            &film,
            period,
            &cosines,
            Emitter::Sky(V3::new(sky[0], sky[1], sky[2])),
            sky_photons,
            limit,
            seed ^ 0x7c6f,
        );
        Some(write_source(
            &dir,
            "sky",
            &film,
            period,
            &cosines,
            sky_photons,
            exposure,
            batches,
        ))
    } else {
        None
    };
    write_json(
        args,
        "photon-film.json",
        &json!({
            "pack": b.info,
            "medium": {
                "pack_seed": b.spec.seed, "sigma": b.spec.sigma,
                "tilt_sigma_deg": b.spec.tilt_sigma_deg, "r_opt_m": b.spec.r_opt,
                "ice_absorption_per_m": b.medium.optics.k_ice.to_array(),
                "continuum": b.medium.tail.map(|tail| json!({
                    "extinction_per_m": tail.extinction, "g": tail.g,
                    "absorption_per_m": tail.absorption.to_array()
                })),
            },
            "image": {"width": w, "height": h, "pitch_mm": pitch * 1e3, "exposure": exposure},
            "camera": {"view_zenith": view_zen, "view_azimuth": view_az, "centre_m": centre.to_array()},
            "crest": {"height_mm": height * 1e3, "period_mm": (period * 1e3).to_array(), "bend_periods": bend,
                "ripple_height_mm": ripple * 1e3, "ripple_count": ripple_count,
                "phase_rms": phase_rms, "phase_seed": phase_seed,
                "mound_radius_mm": mound_radius.map(|r| r * 1e3),
                "layer": layer.map(|l| json!({"depth_mm": l.depth * 1e3, "seed": l.seed,
                    "radius_mm": l.radius * 1e3, "peak_mm": l.peak * 1e3}))},
            "light": {"sun_zenith": sun_zen, "sun_azimuth": sun_az, "sun_radius_deg": 0.265, "sky_rgb": sky},
            "sun": sun, "sky": sky_source, "camera_sky": eye_sky,
            "escape_guide_deg": guide_angle,
            "camera_sun_radii_deg": source_radii,
            "camera_sun_first": first_solar_event,
            "conditioned_disc_samples": disc_samples, "max_events": max_events, "film_seed": seed,
            "roulette_after": limit.first_roulette, "roulette_survival": limit.survival, "roulette_event_step": limit.event_step,
            "guide_spp": guide_spp, "geometry_guide_channels": ["visible_fraction", "cosine_weighted_visibility", "height_m"],
            "tail": args.str("tail", "grain"), "floor_mm": b.medium.scene.floor_z * 1e3,
            "capped_or_lost_in_grain": crate::walk::CAPPED.load(std::sync::atomic::Ordering::Relaxed),
            "elapsed_seconds": started.elapsed().as_secs_f64(),
        }),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_the_source_preserves_angular_integral() {
        let light = Light::new(78.0, 10.0, 0.265, 0.0);
        let mut previous = light.l_sun;
        for angle in [3., 7., 9.] {
            let (cutoff, radiance) = Light::disc(light.e_perp, angle);
            let solid_angle = 4.0 * std::f64::consts::PI * (angle.to_radians()/2.0).sin().powi(2);
            assert!((radiance * solid_angle - light.e_perp).abs() < 1e-12);
            assert!(cutoff < light.cos_r && radiance < previous);
            previous = radiance;
        }
    }

    // A two-event exit alone does not imply transmission through a single sphere.
    #[test]
    fn disc_replacement_excludes_compound_paths() {
        let mut stats = WalkStats::default();
        assert_eq!(path_class(1, &stats), 0);
        assert_eq!(path_class(2, &stats), 2);
        stats.single_sphere_transmission = true;
        assert_eq!(path_class(2, &stats), 1);
        assert_eq!(path_class(3, &stats), 2);
        stats.tail_visits = 1;
        assert_eq!(path_class(1, &stats), 2);
        assert_eq!(path_class(2, &stats), 2);
    }

    // Camera sky and conditioned glints must land on the same tilted pixel grid.
    #[test]
    fn sky_sample_projects_back_to_its_pixel_above_the_crest() {
        let mut rng = Rng::new(617, 0);
        for zenith in [0.0, 70.0, 85.0] {
            let film = Film::new(
                37, 23, 0.00022, V3::new(0.05, -0.03, 0.004),
                view_dir(zenith, 170.0), [-0.005, 0.014],
            );
            for i in 0..film.width * film.height {
                let p = film.camera_origin(0.014, i % film.width, i / film.width, &mut rng);
                assert!(p.z > 0.014);
                assert_eq!(film.pixel(p - 0.03 * film.view), Some(i));
            }
        }
    }

    // A photon from an unwrapped trajectory must project onto the same pixel
    // when represented by either of its periodic images.
    #[test]
    fn photon_deposition_repeats_without_a_seam() {
        let film = Film::new(10, 10, 0.1, V3::ZERO, V3::Z, [-1.0, 1.0]);
        let period = V2::splat(2.0);
        let mut pixels = Vec::new();
        let point = V3::new(0.24, 0.14, 0.25);
        film.deposit(period, point, |pixel| pixels.push(pixel));
        film.deposit(period, point + V3::new(6.0, -4.0, 0.0), |pixel| {
            pixels.push(pixel)
        });
        assert_eq!(pixels, vec![film.pixel(point).unwrap(); 2]);
    }

    // The inverse path must reproduce the requested outgoing direction, and
    // its projected-area density must integrate to the intercepted sphere area.
    #[test]
    fn sphere_transmission_reconstructs_the_ray_and_jacobian() {
        let incident = V3::X;
        let eta = 1.0 / N_ICE;
        let maximum = 2.0 * eta.acos();
        let mut integral = 0.0;
        let step = maximum / 10000.0;
        for i in 0..10000 {
            let deviation = (f64::from(i) + 0.5) * step;
            let view = V3::new(deviation.cos(), 0.0, deviation.sin());
            let path = sphere_transmission(incident, view).unwrap();
            let cosine = -incident.dot(path.entry_normal);
            let (r, cos_t) = fresnel(cosine, eta);
            let cos_t = cos_t.unwrap();
            let inside = refract(incident, path.entry_normal, eta, cosine, cos_t);
            let out = refract(inside, -path.exit_normal, 1.0 / eta, cos_t, cosine);
            assert!((out - view).length() < 1e-9);
            integral += path.differential / (1.0 - r).powi(2)
                * std::f64::consts::TAU
                * deviation.sin()
                * step;
        }
        assert!((integral - std::f64::consts::PI).abs() < 1e-7);
    }
}
