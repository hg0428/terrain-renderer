//! Footprint calibration for the powder cameras.
//!
//! One periodic pack is traced twice, with independent film seeds. Fine ground samples are
//! averaged into the elongated rectangles a perspective pixel covers. `broad` is every return
//! except an exact solar-disc hit within `nx_sun` events. `glint` is those disc hits. The
//! closure's smoothed sun stays in `broad`: it is a mean field, not a located highlight.
//!
//! Cross-seed covariance is the noise-free variance. A Pearson correlation near 1 means both
//! seeds saw the same spatial pattern. A correlation near 0 means the pattern is still the
//! sampler.

use crate::camera::{self, Light};
use crate::common::{Args, build, out_dir, write_json};
use crate::rng::{Rng, par_chunks};
use crate::stats::view_dir;
use glam::DVec3 as V3;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Grid {
    n: usize,
    broad_s: Vec<f64>,
    broad_q: Vec<f64>,
    glint_s: Vec<f64>,
    glint_q: Vec<f64>,
    first_s: Vec<f64>,
    first_glint_s: Vec<f64>,
    sun_hits: u64,
    grains: usize,
    seconds: f64,
}

struct ViewCase {
    name: &'static str,
    view_zen: f64,
    view_az: f64,
    sun_zen: f64,
    sun_az: f64,
    rects: &'static [(&'static str, f64, f64)],
}

fn powder_cases() -> Vec<ViewCase> {
    vec![
        ViewCase {
            name: "09-grazing",
            // Flat optical centre, 1920×1080, pitch −16.5°, fov 13.5°, height 0.91 m.
            // Toward-camera vs toward-sun azimuth is 158° (sun 22° east of the look heading).
            view_zen: 73.5,
            view_az: 158.0,
            sun_zen: 78.0,
            sun_az: 0.0,
            rects: &[
                ("center", 0.70, 2.50),
                // Lit hollow along the same ray is 0.83×3.07 mm, local zenith within 2° of this view.
                ("hollow-area", 0.80, 3.10),
            ],
        },
        ViewCase {
            name: "12-foreground",
            // Row 0.88 of 1920×1080. Slope there is 0.4°. Sun azimuth 38°, so the
            // toward-camera / toward-sun angle is 142°.
            view_zen: 65.2,
            view_az: 142.0,
            sun_zen: 71.4,
            sun_az: 0.0,
            rects: &[("foreground", 4.00, 9.00)],
        },
    ]
}

fn render(
    medium: &crate::walk::Medium,
    light: &Light,
    closure: &camera::Closure,
    view: V3,
    cross: V3,
    along: V3,
    n: usize,
    pixel: f64,
    spp: usize,
    nx: u32,
    nx_sun: u32,
    film_seed: u64,
) -> Grid {
    let t0 = Instant::now();
    let zt = medium.scene.ztop + 1e-6;
    let rows = par_chunks(n, 1, |j, _| {
        let mut broad_s = vec![0.0; n];
        let mut broad_q = vec![0.0; n];
        let mut glint_s = vec![0.0; n];
        let mut glint_q = vec![0.0; n];
        let mut first_s = vec![0.0; n];
        let mut first_glint_s = vec![0.0; n];
        let mut hits = 0u64;
        let mut seen = HashSet::new();
        for i in 0..n {
            let mut rng = Rng::new(film_seed, (j * n + i) as u64);
            for _ in 0..spp {
                let g = cross * ((i as f64 + rng.unit()) * pixel) + along * ((j as f64 + rng.unit()) * pixel);
                let o = g + view * (zt / view.z);
                let Some(smp) = camera::sample(medium, light, closure, nx, nx_sun, o, -view, &mut rng, &mut camera::Counts::default()) else {
                    continue;
                };
                seen.insert(smp.grain);
                let g = smp.glint.y;
                let broad = smp.spec.y + smp.ns.y - g;
                broad_s[i] += broad;
                broad_q[i] += broad * broad;
                glint_s[i] += g;
                glint_q[i] += g * g;
                first_s[i] += smp.spec.y;
                first_glint_s[i] += smp.first_glint.y;
                if g > 0.0 {
                    hits += 1;
                }
            }
        }
        (broad_s, broad_q, glint_s, glint_q, first_s, first_glint_s, hits, seen)
    });
    let mut grid = Grid {
        n,
        broad_s: Vec::with_capacity(n * n),
        broad_q: Vec::with_capacity(n * n),
        glint_s: Vec::with_capacity(n * n),
        glint_q: Vec::with_capacity(n * n),
        first_s: Vec::with_capacity(n * n),
        first_glint_s: Vec::with_capacity(n * n),
        sun_hits: 0,
        grains: 0,
        seconds: 0.0,
    };
    let mut all = HashSet::new();
    for (bs, bq, gs, gq, fs, fg, hits, seen) in rows {
        grid.broad_s.extend(bs);
        grid.broad_q.extend(bq);
        grid.glint_s.extend(gs);
        grid.glint_q.extend(gq);
        grid.first_s.extend(fs);
        grid.first_glint_s.extend(fg);
        grid.sun_hits += hits;
        all.extend(seen);
    }
    grid.grains = all.len();
    grid.seconds = t0.elapsed().as_secs_f64();
    grid
}

fn means(sum: &[f64], spp: usize) -> Vec<f64> {
    let s = spp as f64;
    sum.iter().map(|v| v / s).collect()
}

fn mean_of(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// Sample variance, covariance and Pearson r. Covariance is the noise-free scene covariance
/// when the two slices are independent seeds of one scene.
fn pair(x: &[f64], y: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n = x.len() as f64;
    let mx = mean_of(x);
    let my = mean_of(y);
    let mut vx = 0.0;
    let mut vy = 0.0;
    let mut c = 0.0;
    for (a, b) in x.iter().zip(y) {
        let dx = a - mx;
        let dy = b - my;
        vx += dx * dx;
        vy += dy * dy;
        c += dx * dy;
    }
    let den = n - 1.0;
    let (vx, vy, c) = (vx / den, vy / den, c / den);
    let r = if vx > 0.0 && vy > 0.0 { c / (vx * vy).sqrt() } else { 0.0 };
    (mx, my, vx, vy, r)
}

fn cv_of(var: f64, mean: f64) -> f64 {
    if mean.abs() < 1e-12 || var <= 0.0 { 0.0 } else { var.sqrt() / mean }
}

fn block_means(pix: &[f64], n: usize, bx: usize, by: usize) -> (Vec<f64>, usize, usize) {
    let nbx = n / bx;
    let nby = n / by;
    let mut out = Vec::with_capacity(nbx * nby);
    for bj in 0..nby {
        for bi in 0..nbx {
            let mut s = 0.0;
            for j in bj * by..(bj + 1) * by {
                let row = j * n;
                for i in bi * bx..(bi + 1) * bx {
                    s += pix[row + i];
                }
            }
            out.push(s / (bx * by) as f64);
        }
    }
    (out, nbx, nby)
}

fn noise_var_of_mean(sum: &[f64], sumsq: &[f64], spp: usize) -> Vec<f64> {
    let s = spp as f64;
    sum.iter().zip(sumsq).map(|(s1, q)| ((q - s1 * s1 / s) / (s - 1.0)).max(0.0) / s).collect()
}

fn block_mean_noise(var: &[f64], n: usize, bx: usize, by: usize) -> f64 {
    let (means, _, _) = block_means(var, n, bx, by);
    mean_of(&means) / (bx * by) as f64
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

fn neighbor_r(a: &[f64], b: &[f64], nbx: usize, nby: usize, sx: usize, sy: usize) -> (f64, usize) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for bj in 0..nby.saturating_sub(sy) {
        for bi in 0..nbx.saturating_sub(sx) {
            xs.push(a[bj * nbx + bi]);
            ys.push(b[(bj + sy) * nbx + bi + sx]);
        }
    }
    if xs.len() < 4 {
        return (f64::NAN, xs.len());
    }
    let (_, _, _, _, r) = pair(&xs, &ys);
    (r, xs.len())
}

fn axis_corr(a: &[f64], b: &[f64], n: usize, along_axis: bool, lags: &[usize]) -> Vec<f64> {
    let ma = mean_of(a);
    let mb = mean_of(b);
    lags.iter()
        .map(|&k| {
            let mut c = 0.0;
            let mut n_pairs = 0.0;
            if along_axis {
                for j in 0..n - k {
                    for i in 0..n {
                        c += (a[j * n + i] - ma) * (b[(j + k) * n + i] - mb);
                        c += (b[j * n + i] - mb) * (a[(j + k) * n + i] - ma);
                        n_pairs += 2.0;
                    }
                }
            } else {
                for j in 0..n {
                    for i in 0..n - k {
                        c += (a[j * n + i] - ma) * (b[j * n + i + k] - mb);
                        c += (b[j * n + i] - mb) * (a[j * n + i + k] - ma);
                        n_pairs += 2.0;
                    }
                }
            }
            if n_pairs == 0.0 { 0.0 } else { c / n_pairs }
        })
        .collect()
}

fn e_length(corr: &[f64], lags_mm: &[f64]) -> Option<f64> {
    let c0 = corr[0];
    if c0 <= 0.0 {
        return None;
    }
    let target = c0 / std::f64::consts::E;
    for w in corr.windows(2).zip(lags_mm.windows(2)) {
        let (c0, c1) = (w.0[0], w.0[1]);
        let (x0, x1) = (w.1[0], w.1[1]);
        if c0 >= target && c1 < target && c0 != c1 {
            let t = (c0 - target) / (c0 - c1);
            return Some(x0 + t * (x1 - x0));
        }
    }
    None
}

/// Overlapping-block cross-seed covariance. Unbiased for the block-mean covariance at any stride.
fn overlapping_cov(a: &[f64], b: &[f64], n: usize, bx: usize, by: usize) -> (f64, f64) {
    let stride = ((n as f64) / 64.0).ceil().max(1.0) as usize;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut bj = 0;
    while bj + by <= n {
        let mut bi = 0;
        while bi + bx <= n {
            let (mut sa, mut sb) = (0.0, 0.0);
            for j in bj..bj + by {
                let row = j * n;
                for i in bi..bi + bx {
                    sa += a[row + i];
                    sb += b[row + i];
                }
            }
            let area = (bx * by) as f64;
            xs.push(sa / area);
            ys.push(sb / area);
            bi += stride;
        }
        bj += stride;
    }
    if xs.len() < 4 {
        return (f64::NAN, f64::NAN);
    }
    let (mx, my, _, _, r) = pair(&xs, &ys);
    let c = {
        let n = xs.len() as f64;
        let mut c = 0.0;
        for (x, y) in xs.iter().zip(&ys) {
            c += (x - mx) * (y - my);
        }
        c / (n - 1.0)
    };
    let mean = 0.5 * (mx + my);
    (cv_of(c, mean), r)
}

fn quadrant_cv(a: &[f64], b: &[f64], nbx: usize, nby: usize) -> Vec<f64> {
    let mut out = Vec::new();
    for qy in 0..2 {
        for qx in 0..2 {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            let (i0, i1) = (qx * nbx / 2, (qx + 1) * nbx / 2);
            let (j0, j1) = (qy * nby / 2, (qy + 1) * nby / 2);
            for bj in j0..j1 {
                for bi in i0..i1 {
                    xs.push(a[bj * nbx + bi]);
                    ys.push(b[bj * nbx + bi]);
                }
            }
            if xs.len() >= 4 {
                let (mx, my, _, _, _) = pair(&xs, &ys);
                let n = xs.len() as f64;
                let mut c = 0.0;
                for (x, y) in xs.iter().zip(&ys) {
                    c += (x - mx) * (y - my);
                }
                out.push(cv_of(c / (n - 1.0), 0.5 * (mx + my)));
            }
        }
    }
    out
}

fn footprint_report(
    name: &str,
    a: &Grid,
    b: &Grid,
    broad_a: &[f64],
    broad_b: &[f64],
    glint_a: &[f64],
    glint_b: &[f64],
    first_a: &[f64],
    first_b: &[f64],
    noise_a: &[f64],
    noise_b: &[f64],
    bx: usize,
    by: usize,
    pixel_mm: f64,
) -> Option<Value> {
    if bx == 0 || by == 0 || a.n / bx < 2 || a.n / by < 2 {
        return None;
    }
    let (ba, nbx, nby) = block_means(broad_a, a.n, bx, by);
    let (bb, _, _) = block_means(broad_b, b.n, bx, by);
    let (ga, _, _) = block_means(glint_a, a.n, bx, by);
    let (gb, _, _) = block_means(glint_b, b.n, bx, by);
    let (fa, _, _) = block_means(first_a, a.n, bx, by);
    let (fb, _, _) = block_means(first_b, b.n, bx, by);
    let (mbx, mby, vbx, vby, rb) = pair(&ba, &bb);
    let (mgx, mgy, vgx, vgy, rg) = pair(&ga, &gb);
    let mean_broad = 0.5 * (mbx + mby);
    let mean_glint = 0.5 * (mgx + mgy);
    let cov_b = rb * (vbx * vby).sqrt();
    let cov_g = rg * (vgx * vgy).sqrt();
    // Cross covariance between broad and glint, across seeds, so a glint in one seed
    // does not correlate with that seed's own broad noise.
    let mut cbg = 0.0;
    let den = ba.len() as f64 - 1.0;
    for i in 0..ba.len() {
        cbg += (ba[i] - mbx) * (gb[i] - mgy) + (bb[i] - mby) * (ga[i] - mgx);
    }
    cbg /= 2.0 * den;
    let cov_t = cov_b + cov_g + 2.0 * cbg;
    let mean_first = 0.5 * (mean_of(&fa) + mean_of(&fb));
    let mean_total = mean_broad + mean_glint;
    let share = |c: f64| if cov_t > 0.0 { c / cov_t } else { f64::NAN };
    let pooled: Vec<f64> = ba.iter().zip(&bb).map(|(x, y)| 0.5 * (x + y)).collect();
    let pooled_g: Vec<f64> = ga.iter().zip(&gb).map(|(x, y)| 0.5 * (x + y)).collect();
    let pooled_t: Vec<f64> = pooled.iter().zip(&pooled_g).map(|(x, y)| x + y).collect();
    let mut sorted = pooled_t.clone();
    sorted.sort_by(f64::total_cmp);
    let med = percentile(&sorted, 0.5);
    let p95 = percentile(&sorted, 0.95);
    let clamped: Vec<f64> = pooled_t.iter().map(|v| v.min(p95)).collect();
    let var_w = {
        let m = mean_of(&clamped);
        clamped.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (clamped.len() as f64 - 1.0)
    };
    let above_5 = pooled_t.iter().filter(|v| **v > 5.0 * med).count();
    let noise = 0.25 * (block_mean_noise(noise_a, a.n, bx, by) + block_mean_noise(noise_b, b.n, bx, by));
    let (mx, my, vx, vy, _) = pair(&pooled, &pooled);
    let var_obs = 0.5 * (vx + vy);
    let _ = (mx, my);
    let (rh, nh) = neighbor_r(&ba, &bb, nbx, nby, 1, 0);
    let (rv, nv) = neighbor_r(&ba, &bb, nbx, nby, 0, 1);
    let (cv_over, r_over) = overlapping_cov(broad_a, broad_b, a.n, bx, by);
    let quads = quadrant_cv(&ba, &bb, nbx, nby);
    Some(json!({
        "name": name,
        "cross_px": bx,
        "along_px": by,
        "cross_mm": bx as f64 * pixel_mm,
        "along_mm": by as f64 * pixel_mm,
        "area_mm2": (bx * by) as f64 * pixel_mm * pixel_mm,
        "blocks": nbx * nby,
        "blocks_cross": nbx,
        "blocks_along": nby,
        "mean_broad": mean_broad,
        "mean_glint": mean_glint,
        "mean_first_event": mean_first,
        "mean_total": mean_total,
        "first_event_fraction": if mean_total > 0.0 { mean_first / mean_total } else { f64::NAN },
        "glint_energy_fraction": if mean_total > 0.0 { mean_glint / mean_total } else { f64::NAN },
        "cv_broad": cv_of(cov_b, mean_broad),
        "cv_glint": cv_of(cov_g, mean_glint),
        "cv_total": cv_of(cov_t, mean_total),
        "cv_broad_overlapping": cv_over,
        "r_broad": rb,
        "r_glint": rg,
        "r_broad_overlapping": r_over,
        "variance_share_broad": share(cov_b),
        "variance_share_glint": share(cov_g),
        "variance_share_cross": share(2.0 * cbg),
        "noise_share_broad_pooled": if var_obs > 0.0 { (noise / var_obs).clamp(0.0, 1.0) } else { 0.0 },
        "winsor95_cv_total_pooled": cv_of(var_w, mean_of(&clamped)),
        "blocks_above_5x_median": above_5,
        "p95_over_median_total": if med > 0.0 { p95 / med } else { f64::NAN },
        "image_neighbor_r_cross": rh,
        "image_neighbor_r_along": rv,
        "image_neighbor_pairs_cross": nh,
        "image_neighbor_pairs_along": nv,
        "quadrant_cv_broad": quads,
    }))
}

fn srgb_byte(x: f64) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let v = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (v * 255.0 + 0.5) as u8
}

fn write_f32(path: &Path, n: usize, values: &[f64]) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    // Far edge (large along index) at the top, matching a photograph.
    for j in (0..n).rev() {
        for i in 0..n {
            out.write_all(&(values[j * n + i] as f32).to_le_bytes())?;
        }
    }
    out.flush()
}

fn write_png(path: &Path, width: usize, height: usize, samples: impl Fn(usize, usize) -> f64, exposure: f64, scale: usize) {
    let w = width * scale;
    let h = height * scale;
    let mut img = image::RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        let src_y = height - 1 - y / scale;
        for x in 0..w {
            let v = samples(x / scale, src_y) * exposure;
            let b = srgb_byte(v);
            img.put_pixel(x as u32, y as u32, image::Rgb([b, b, b]));
        }
    }
    img.save(path).expect("write png");
}

fn square_sizes(n: usize) -> Vec<usize> {
    let mut s = vec![1usize, 2, 4, 8, 16, 32, 64];
    s.retain(|k| n / k >= 4);
    s
}

pub fn run(a: &Args) {
    let b = build(a);
    let pixel_req = a.f64("pixel-mm", 0.10) * 1e-3;
    let n = (b.lxy / pixel_req).round().max(8.0) as usize;
    let pixel = b.lxy / n as f64;
    let pixel_mm = pixel * 1e3;
    let spp = a.usize("spp", 24).max(2);
    let seeds: Vec<u64> = {
        let s = a.list("film-seeds", &[31.0, 97.0]);
        assert!(s.len() == 2, "--film-seeds needs two seeds");
        s.iter().map(|v| *v as u64).collect()
    };
    let nx = a.usize("nx", 16) as u32;
    let nx_sun = a.usize("nx-sun", 3) as u32;
    let sky = a.f64("sky", 0.12);
    let exposure = a.f64("exposure", 0.85);
    let pilot_n = a.usize("pilot", 20_000);
    let dir = out_dir(a);
    eprintln!(
        "calibrate: {} grains, cell {:.2} mm, pixel {:.4} mm, grid {n}×{n}, spp {spp}, seeds {:?} , threads {}, nx {nx}, exact sun to {nx_sun}",
        b.info.shape,
        b.lxy * 1e3,
        pixel_mm,
        seeds,
        crate::rng::threads()
    );
    let mut views = Vec::new();
    for case in powder_cases() {
        let t0 = Instant::now();
        let light = Light::new(case.sun_zen, case.sun_az, a.f64("sun-radius-deg", 0.265), sky);
        let view = view_dir(case.view_zen, case.view_az);
        let toward = V3::new(view.x, view.y, 0.0).normalize();
        let along = -toward;
        let cross = V3::new(-along.y, along.x, 0.0);
        let closure = camera::calibrate(&b.medium, &light, view, nx, b.lxy, pilot_n, 0xA11CE);
        eprintln!("  {}: closure {:.1}s", case.name, t0.elapsed().as_secs_f64());
        let g0 = render(&b.medium, &light, &closure, view, cross, along, n, pixel, spp, nx, nx_sun, seeds[0]);
        eprintln!("  {}: seed {} render {:.1}s, sun-hit samples {}", case.name, seeds[0], g0.seconds, g0.sun_hits);
        let g1 = render(&b.medium, &light, &closure, view, cross, along, n, pixel, spp, nx, nx_sun, seeds[1]);
        eprintln!("  {}: seed {} render {:.1}s, sun-hit samples {}", case.name, seeds[1], g1.seconds, g1.sun_hits);
        let broad0 = means(&g0.broad_s, spp);
        let broad1 = means(&g1.broad_s, spp);
        let glint0 = means(&g0.glint_s, spp);
        let glint1 = means(&g1.glint_s, spp);
        let first0 = means(&g0.first_s, spp);
        let first1 = means(&g1.first_s, spp);
        let fg0 = means(&g0.first_glint_s, spp);
        let fg1 = means(&g1.first_glint_s, spp);
        let noise0 = noise_var_of_mean(&g0.broad_s, &g0.broad_q, spp);
        let noise1 = noise_var_of_mean(&g1.broad_s, &g1.broad_q, spp);
        let mean_broad = 0.5 * (mean_of(&broad0) + mean_of(&broad1));
        let mean_glint = 0.5 * (mean_of(&glint0) + mean_of(&glint1));
        let mean_first = 0.5 * (mean_of(&first0) + mean_of(&first1));
        let mean_first_glint = 0.5 * (mean_of(&fg0) + mean_of(&fg1));
        let mean_total = mean_broad + mean_glint;
        let lags = [0usize, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
        let lags: Vec<usize> = lags.into_iter().filter(|k| *k < n / 2).collect();
        let lags_mm: Vec<f64> = lags.iter().map(|k| *k as f64 * pixel_mm).collect();
        let c_cross = axis_corr(&broad0, &broad1, n, false, &lags);
        let c_along = axis_corr(&broad0, &broad1, n, true, &lags);
        let norm = |c: &[f64]| -> Vec<f64> {
            let c0 = c[0];
            c.iter().map(|v| if c0 > 0.0 { v / c0 } else { f64::NAN }).collect::<Vec<_>>()
        };
        let ncross = norm(&c_cross);
        let nalong = norm(&c_along);
        let xi_cross = e_length(&c_cross, &lags_mm);
        let xi_along = e_length(&c_along, &lags_mm);
        let mut rects: Vec<(&str, f64, f64)> = case.rects.to_vec();
        if let Some(&(_, w, h)) = case.rects.first() {
            let side = (w * h).sqrt();
            rects.push(("equal-area-square", side, side));
        }
        for s in square_sizes(n) {
            let mm = s as f64 * pixel_mm;
            rects.push(("square", mm, mm));
        }
        let mut footprints = Vec::new();
        println!("\n{}  view zenith {}  sun zenith {}  azimuth {}  grains/mm² {:.2}", case.name, case.view_zen, case.sun_zen, case.view_az, g0.grains as f64 / (b.lxy * b.lxy) * 1e-6);
        println!(
            "  energy  broad {:.4}  glint {:.5} ({:.3}% )  first-event {:.4} ({:.2}% of total, of which sun {:.5})",
            mean_broad,
            mean_glint,
            100.0 * mean_glint / mean_total,
            mean_first,
            100.0 * mean_first / mean_total,
            mean_first_glint
        );
        println!(
            "  broad 1/e mm  cross {}  along {}   C(0) {:.6}",
            xi_cross.map(|v| format!("{v:.3}")).unwrap_or_else(|| "beyond lags".into()),
            xi_along.map(|v| format!("{v:.3}")).unwrap_or_else(|| "beyond lags".into()),
            c_cross[0]
        );
        println!(
            "  {:>16} {:>7} {:>7} {:>6} {:>8} {:>8} {:>8} {:>7} {:>7} {:>7} {:>7}",
            "footprint", "cross", "along", "blocks", "cvBroad", "cvGlint", "cvTot", "rBroad", "rGlint", "shrB", "shrG"
        );
        for (name, wmm, hmm) in &rects {
            let bx = ((*wmm / pixel_mm).round() as usize).max(1);
            let by = ((*hmm / pixel_mm).round() as usize).max(1);
            let Some(row) = footprint_report(name, &g0, &g1, &broad0, &broad1, &glint0, &glint1, &first0, &first1, &noise0, &noise1, bx, by, pixel_mm) else {
                println!("  {name:>16}  does not fit ({bx}×{by} px on {n})");
                continue;
            };
            println!(
                "  {:>16} {:7.2} {:7.2} {:6} {:8.4} {:8.4} {:8.4} {:7.3} {:7.3} {:7.3} {:7.3}",
                format!("{name} {}x{}", row["cross_px"], row["along_px"]),
                row["cross_mm"].as_f64().unwrap_or(0.0),
                row["along_mm"].as_f64().unwrap_or(0.0),
                row["blocks"],
                row["cv_broad"].as_f64().unwrap_or(0.0),
                row["cv_glint"].as_f64().unwrap_or(0.0),
                row["cv_total"].as_f64().unwrap_or(0.0),
                row["r_broad"].as_f64().unwrap_or(0.0),
                row["r_glint"].as_f64().unwrap_or(0.0),
                row["variance_share_broad"].as_f64().unwrap_or(0.0),
                row["variance_share_glint"].as_f64().unwrap_or(0.0),
            );
            footprints.push(row);
        }
        let pooled: Vec<f64> = broad0.iter().zip(&broad1).zip(glint0.iter().zip(&glint1)).map(|((b0, b1), (g0v, g1v))| 0.5 * (b0 + b1 + g0v + g1v)).collect();
        let pooled_broad: Vec<f64> = broad0.iter().zip(&broad1).map(|(x, y)| 0.5 * (x + y)).collect();
        let stem = dir.join(case.name);
        write_f32(&PathBuf::from(format!("{}.broad.f32", stem.display())), n, &pooled_broad).expect("broad film");
        write_f32(&PathBuf::from(format!("{}.total.f32", stem.display())), n, &pooled).expect("total film");
        write_png(&PathBuf::from(format!("{}.png", stem.display())), n, n, |x, y| pooled[y * n + x], exposure, 1);
        if let Some(primary) = footprints.iter().find(|r| r["name"] == "center" || r["name"] == "foreground") {
            let bx = primary["cross_px"].as_u64().unwrap() as usize;
            let by = primary["along_px"].as_u64().unwrap() as usize;
            let (nbx, nby) = (n / bx, n / by);
            let scale = (320 / nbx.max(nby)).max(1);
            let png = PathBuf::from(format!("{}.pixels.png", stem.display()));
            write_png(&png, nbx, nby, |x, y| {
                // y here is source row after the function's own flip... write_png flips.
                // samples(x, src_y) with src_y = height-1 - display/scale, and we want
                // src_y 0 = near = bj 0. write_png passes src_y already flipped from the top,
                // so src_y 0 is the bottom of the file = near if we treat y as bj.
                let (bi, bj) = (x, y);
                let mut s = 0.0;
                for j in bj * by..(bj + 1) * by {
                    for i in bi * bx..(bi + 1) * bx {
                        s += pooled[j * n + i];
                    }
                }
                s / (bx * by) as f64
            }, exposure, scale);
        }
        let anisotropy = match (xi_cross, xi_along) {
            (Some(x), Some(y)) if y > 0.0 => Some(x / y),
            _ => None,
        };
        views.push(json!({
            "name": case.name,
            "view_zenith_deg": case.view_zen,
            "view_azimuth_deg": case.view_az,
            "sun_zenith_deg": case.sun_zen,
            "sun_azimuth_deg": case.sun_az,
            "azimuth_note": "azimuth of the direction from the surface toward the camera, and toward the sun, in the lab frame",
            "visible_grains_per_mm2": g0.grains as f64 / (b.lxy * b.lxy) * 1e-6,
            "mean_broad": mean_broad,
            "mean_glint": mean_glint,
            "mean_first_event": mean_first,
            "mean_first_event_sun": mean_first_glint,
            "mean_total": mean_total,
            "first_event_fraction": mean_first / mean_total,
            "glint_energy_fraction": mean_glint / mean_total,
            "sun_hit_samples": [g0.sun_hits, g1.sun_hits],
            "camera_samples": n * n * spp,
            "render_seconds": [g0.seconds, g1.seconds],
            "broad_covariance_mm": {
                "lag_mm": lags_mm,
                "cross": c_cross,
                "along": c_along,
                "cross_normalized": ncross,
                "along_normalized": nalong,
                "e_length_cross_mm": xi_cross,
                "e_length_along_mm": xi_along,
                "e_length_ratio_cross_over_along": anisotropy,
            },
            "footprints": footprints,
            "films": {
                "broad": format!("{}.broad.f32", case.name),
                "total": format!("{}.total.f32", case.name),
                "preview": format!("{}.png", case.name),
                "perspective_pixels": format!("{}.pixels.png", case.name),
                "format": "broad/total: row-major f32, far edge at row 0, one value per ground pixel, pooled over the two seeds",
                "exposure_png": exposure,
            }
        }));
    }
    let report = json!({
        "question": "At the powder 09 grazing footprint and the coarser 12 foreground, what carries granular radiance variation: the repeatable broad field, or rare solar-disc glints? Is ground correlation isotropic, so that horizontal image structure is the perspective footprint?",
        "pack": b.info,
        "pixel_mm": pixel_mm,
        "grid": n,
        "spp": spp,
        "film_seeds": seeds,
        "threads": crate::rng::threads(),
        "nx": nx,
        "exact_sun_events": nx_sun,
        "sky": sky,
        "sun_radius_deg": a.f64("sun-radius-deg", 0.265),
        "angle_check": angle_check(),
        "views": views,
        "how_to_read": {
            "cv_broad": "sqrt(cross-seed covariance) / mean. Sampler noise does not contribute.",
            "r_broad": "Pearson correlation of non-overlapping block means across the two seeds. Near 1, the spatial pattern is converged. Near 0, it is not.",
            "variance_share_broad": "Share of noise-free total variance that is the broad field. The glint share is the solar-disc tail.",
            "image_neighbor_r_cross": "Correlation of adjacent perspective pixels left-right. image_neighbor_r_along is up-down. A larger cross value is horizontal image structure.",
            "e_length": "Ground lag where broad cross-seed covariance falls to 1/e. Equal lengths mean the ground field is isotropic and image elongation is the footprint."
        }
    });
    write_json(a, "calibration.json", &report);
    eprintln!("wrote {}", dir.join("calibration.json").display());
}

fn angle_check() -> Value {
    json!({
        "resolution": "1920x1080",
        "method": "Explorer camera rays intersected with the powder mound functions. Flat is a horizontal surface. Local uses the mound normal at the hit.",
        "09": {
            "camera": "0.91 m above the surface 3 m south of the origin, pitch -16.5°, vertical fov 13.5°, heading north, sun azimuth 22° elevation 12°",
            "flat_center": {"cross_mm": 0.703, "along_mm": 2.474, "view_zenith_deg": 73.5, "sun_zenith_deg": 78.0, "toward_camera_vs_sun_deg": 158.0},
            "local_center": {"cross_mm": 0.62, "along_mm": 1.20, "slope_deg": 14.5, "view_zenith_deg": 59.0, "sun_zenith_deg": 91.4, "sun_dot_normal": -0.02, "note": "The centre pixel is on a camera-facing slope. The sun is on that slope's horizon. This study does not render that terminator; the flat centre matches the lit hollow's zenith within 2°."},
            "lit_hollow_row_0.30": {"cross_mm": 0.83, "along_mm": 3.07, "slope_deg": 2.1, "view_zenith_deg": 74.4, "sun_zenith_deg": 80.1, "sun_dot_normal": 0.17}
        },
        "12": {
            "camera": "2.1 m above the surface 9 m south of the origin, pitch -5.5°, vertical fov 49°, heading north, sun azimuth 38° elevation 19°. The top 39% of the frame is above the geometric horizon.",
            "flat_center": {"cross_mm": 18.5, "along_mm": 191.0, "view_zenith_deg": 84.5, "sun_zenith_deg": 71.0},
            "local_center": {"cross_mm": 6.88, "along_mm": 10.41, "slope_deg": 35.6, "view_zenith_deg": 49.4, "sun_zenith_deg": 96.3, "sun_dot_normal": -0.11, "note": "Steep scoop face, sun below the local horizon."},
            "foreground_row_0.88": {"cross_mm": 4.00, "along_mm": 9.01, "slope_deg": 0.4, "view_zenith_deg": 65.2, "sun_zenith_deg": 71.4, "toward_camera_vs_sun_deg": 142.0, "sun_dot_normal": 0.32}
        },
        "previous_square_run": "target/powder-transport/grains12 used view zenith 77°. The foreground snow on this camera is 65°, and the optical centre on flat ground is 84.5°."
    })
}
