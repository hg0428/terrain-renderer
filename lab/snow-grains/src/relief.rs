//! Pore fraction, envelope slope and crest/pit appearance of a packed cluster surface.
//!
//! The production aggregate (`SNOW_AGG_*` in `crates/material/src/snow.wesl`) is a mean-zero
//! packing deviation plus a slope taken from the same amplitudes. This command measures the
//! packing those amplitudes are standing in for, at the powder density (150 kg/m³, optical
//! radius 0.18 mm) and at the same 09 view the shader comment uses. It does not fit pixels
//! to a photograph. Photographs are summarised in image space only: their millimetre scale
//! is unknown, and a photo cannot separate a shadowed hole from a longer ice path.

use crate::camera::{self, Light};
use crate::common::Args;
use crate::pack::{PackSpec, Shape, pack};
use crate::rng::{Rng, par_chunks};
use crate::scene::{Air, Scene};
use crate::stats::view_dir;
use crate::walk::{Continuum, Medium, Optics};
use glam::DVec3 as V3;
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

const FINE_AMP: f64 = 0.90;
const MID_AMP: f64 = 0.39;
const COARSE_AMP: f64 = 0.14;
const VALUE_SIGMA: f64 = 0.36966;
const GRADIENT_SIGMA: f64 = 0.66443;

struct Surf {
    z: Vec<f64>,
    nx: Vec<f64>,
    ny: Vec<f64>,
    nz: Vec<f64>,
    lit: Vec<u8>,
    sky: Vec<f64>,
    misses: usize,
}

fn num(x: f64) -> Value {
    if x.is_finite() { Value::from(x) } else { Value::Null }
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn filter_weight(feature: f64, footprint: f64) -> f64 {
    if footprint <= 0.0 { 1.0 } else { smoothstep(1.0, 2.0, feature / footprint.max(1e-9)) }
}

fn agg_weight(spacing: f64, minor: f64, major: f64) -> f64 {
    let gate = filter_weight(spacing, minor);
    if gate <= 0.0 || spacing <= 0.0 {
        return 0.0;
    }
    let minor_r = minor / spacing;
    let major_r = major / spacing;
    gate / ((1.0 + minor_r * minor_r) * (1.0 + major_r * major_r)).sqrt()
}

fn snow_forward(radius: f64, crust: f64) -> f64 {
    let t = smoothstep(0.00015, 0.0015, radius);
    (0.04 + 0.14 * t + 0.10 * crust).min(0.3)
}

fn rec709(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn srgb_encode(x: f64) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let v = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

fn srgb_decode(u: u8) -> f64 {
    let x = u as f64 / 255.0;
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

fn belong_rms() -> (f64, f64) {
    // belong(c) for c ~ N(0,1), the cluster mask in snow_porous_aggregate.
    // Returns (mean, sqrt(E[belong²])). Mid and fine amplitudes are multiplied by belong.
    let mut rng = Rng::new(0xB310, 1);
    let (mut s, mut q) = (0.0, 0.0);
    let n = 200_000.0;
    for _ in 0..200_000 {
        let c = rng.normal();
        let t = ((c + 0.25) / 1.20).clamp(0.0, 1.0);
        let b = t * t * (3.0 - 2.0 * t);
        s += b;
        q += b * b;
    }
    (s / n, (q / n).sqrt())
}

fn predicted_slope(amp: f64, wavelength: f64, centre: f64, radius: f64, weight: f64, contrast: f64, belong: f64) -> f64 {
    // RMS length of ∇(unit-variance noise) times the shader's slope scale.
    // Ignores the belong-edge term, which adds slope on the cluster boundary.
    if wavelength <= 0.0 || centre <= 0.0 {
        return 0.0;
    }
    let grad_p = (GRADIENT_SIGMA / VALUE_SIGMA) * 3.0_f64.sqrt();
    grad_p / wavelength * amp * weight * (wavelength / centre).sqrt() * radius * contrast * belong
}

fn response_std(af: f64, am: f64, ac: f64, wf: f64, wm: f64, wc: f64, belong: f64, contrast: f64) -> f64 {
    let t = (af * wf * belong).powi(2) + (am * wm * belong).powi(2) + (ac * wc).powi(2);
    contrast * t.sqrt()
}

fn cov_stats(a: &[f64], b: &[f64]) -> (f64, f64, f64, usize) {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (u, v) in a.iter().zip(b) {
        if u.is_finite() && v.is_finite() {
            xs.push(*u);
            ys.push(*v);
        }
    }
    let n = xs.len();
    if n < 8 {
        return (f64::NAN, f64::NAN, f64::NAN, n);
    }
    let mx = xs.iter().sum::<f64>() / n as f64;
    let my = ys.iter().sum::<f64>() / n as f64;
    let mut c = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (x, y) in xs.iter().zip(&ys) {
        let dx = x - mx;
        let dy = y - my;
        c += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let den = (n - 1) as f64;
    c /= den;
    vx /= den;
    vy /= den;
    let r = if vx > 0.0 && vy > 0.0 { c / (vx * vy).sqrt() } else { 0.0 };
    (0.5 * (mx + my), c, r, n)
}

fn cv_of(variance: f64, mean: f64) -> f64 {
    if mean.abs() < 1e-12 || variance <= 0.0 { 0.0 } else { variance.sqrt() / mean.abs() }
}

fn percentile(mut v: Vec<f64>, p: f64) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    let i = ((v.len() - 1) as f64 * p).round() as usize;
    v[i.min(v.len() - 1)]
}

fn box_mean(src: &[f64], w: usize, h: usize, rad: usize, strict: bool) -> Vec<f64> {
    if rad == 0 {
        return src.to_vec();
    }
    let stride = w + 1;
    let mut sat = vec![0.0; stride * (h + 1)];
    let mut cnt = vec![0u32; stride * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            let v = src[y * w + x];
            let (add, c) = if v.is_finite() { (v, 1) } else { (0.0, 0) };
            let i = (y + 1) * stride + (x + 1);
            sat[i] = add + sat[i - 1] + sat[i - stride] - sat[i - stride - 1];
            cnt[i] = c + cnt[i - 1] + cnt[i - stride] - cnt[i - stride - 1];
        }
    }
    let rect = |s: &[f64], x0: usize, y0: usize, x1: usize, y1: usize| {
        s[y1 * stride + x1] - s[y0 * stride + x1] - s[y1 * stride + x0] + s[y0 * stride + x0]
    };
    let rect_c = |s: &[u32], x0: usize, y0: usize, x1: usize, y1: usize| {
        s[y1 * stride + x1] + s[y0 * stride + x0] - s[y0 * stride + x1] - s[y1 * stride + x0]
    };
    let mut out = vec![f64::NAN; w * h];
    for y in 0..h {
        if strict && (y < rad || y + rad >= h) {
            continue;
        }
        let y0 = y.saturating_sub(rad);
        let y1 = (y + rad).min(h - 1);
        for x in 0..w {
            if strict && (x < rad || x + rad >= w) {
                continue;
            }
            let x0 = x.saturating_sub(rad);
            let x1 = (x + rad).min(w - 1);
            let c = rect_c(&cnt, x0, y0, x1 + 1, y1 + 1);
            if c > 0 {
                out[y * w + x] = rect(&sat, x0, y0, x1 + 1, y1 + 1) / c as f64;
            }
        }
    }
    out
}

fn box_max(src: &[f64], n: usize, rad: usize) -> Vec<f64> {
    if rad == 0 {
        return src.to_vec();
    }
    if rad.saturating_mul(2) >= n {
        return vec![f64::NAN; n * n];
    }
    let mut tmp = vec![f64::NAN; n * n];
    for j in 0..n {
        for i in rad..n - rad {
            let mut m = f64::MIN;
            let mut ok = true;
            for k in i - rad..=i + rad {
                let v = src[j * n + k];
                if !v.is_finite() {
                    ok = false;
                    break;
                }
                m = m.max(v);
            }
            if ok {
                tmp[j * n + i] = m;
            }
        }
    }
    let mut out = vec![f64::NAN; n * n];
    for j in rad..n - rad {
        for i in rad..n - rad {
            let mut m = f64::MIN;
            let mut ok = true;
            for k in j - rad..=j + rad {
                let v = tmp[k * n + i];
                if !v.is_finite() {
                    ok = false;
                    break;
                }
                m = m.max(v);
            }
            if ok {
                out[j * n + i] = m;
            }
        }
    }
    out
}

fn rad_for(scale: f64, pixel: f64) -> usize {
    let w = (scale / pixel).round().max(1.0);
    ((w - 1.0) * 0.5).round().max(0.0) as usize
}

fn slope_rms(h: &[f64], n: usize, pixel: f64) -> f64 {
    let mut acc = 0.0;
    let mut c = 0.0;
    if n < 3 {
        return f64::NAN;
    }
    for j in 1..n - 1 {
        for i in 1..n - 1 {
            let zc = h[j * n + i];
            let zx1 = h[j * n + i + 1];
            let zx0 = h[j * n + i - 1];
            let zy1 = h[(j + 1) * n + i];
            let zy0 = h[(j - 1) * n + i];
            if [zc, zx1, zx0, zy1, zy0].iter().all(|v| v.is_finite()) {
                let dx = (zx1 - zx0) / (2.0 * pixel);
                let dy = (zy1 - zy0) / (2.0 * pixel);
                acc += dx * dx + dy * dy;
                c += 1.0;
            }
        }
    }
    if c < 8.0 { f64::NAN } else { (acc / c).sqrt() }
}

fn residual(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(u, v)| if u.is_finite() && v.is_finite() { u - v } else { f64::NAN }).collect()
}

fn rms(xs: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut n = 0.0;
    for v in xs {
        if v.is_finite() {
            s += v * v;
            n += 1.0;
        }
    }
    if n < 8.0 { f64::NAN } else { (s / n).sqrt() }
}

fn mean_of(xs: &[f64]) -> f64 {
    let mut s = 0.0;
    let mut n = 0.0;
    for v in xs {
        if v.is_finite() {
            s += v;
            n += 1.0;
        }
    }
    if n == 0.0 { f64::NAN } else { s / n }
}

fn block_values(a: &[f64], n: usize, bx: usize, by: usize) -> Vec<f64> {
    if bx == 0 || by == 0 || bx > n || by > n {
        return Vec::new();
    }
    let sx = (bx / 2).max(1);
    let sy = (by / 2).max(1);
    let mut out = Vec::new();
    let mut j = 0;
    while j + by <= n {
        let mut i = 0;
        while i + bx <= n {
            let mut s = 0.0;
            let mut c = 0.0;
            for y in j..j + by {
                for x in i..i + bx {
                    let v = a[y * n + x];
                    if v.is_finite() {
                        s += v;
                        c += 1.0;
                    }
                }
            }
            if c >= 0.9 * (bx * by) as f64 {
                out.push(s / c);
            }
            i += sx;
        }
        j += sy;
    }
    out
}

fn block_cov(a: &[f64], b: &[f64], n: usize, bx: usize, by: usize) -> (f64, f64, usize) {
    let xa = block_values(a, n, bx, by);
    let xb = block_values(b, n, bx, by);
    if xa.len() != xb.len() || xa.len() < 8 {
        return (f64::NAN, f64::NAN, xa.len());
    }
    let (mean, c, r, k) = cov_stats(&xa, &xb);
    (cv_of(c, mean), r, k)
}

fn side_px(scale: f64, pixel: f64, n: usize) -> usize {
    (scale / pixel).round().max(1.0).min(n as f64) as usize
}

fn pore_fraction(z: &[f64], n: usize, rad: usize, depth: f64) -> (f64, f64, f64) {
    let crest = box_max(z, n, rad.max(1));
    let mut depths = Vec::new();
    let mut deep = 0.0;
    let mut deeper = 0.0;
    for (h, c) in z.iter().zip(&crest) {
        if h.is_finite() && c.is_finite() {
            let d = c - h;
            depths.push(d);
            if d > depth {
                deep += 1.0;
            }
            if d > 2.0 * depth {
                deeper += 1.0;
            }
        }
    }
    let n = depths.len() as f64;
    if n < 8.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    (deep / n, deeper / n, percentile(depths, 0.5))
}

fn sunlit(scene: &Scene, p: V3, nrm: V3, sun: V3) -> bool {
    if nrm.dot(sun) <= 1e-6 {
        return false;
    }
    matches!(scene.trace_air(p + nrm * 1e-5, sun), Air::Escaped)
}

fn sky_open(scene: &Scene, p: V3, nrm: V3, dirs: &[V3]) -> f64 {
    let mut seen = 0.0;
    let mut open = 0.0;
    for d in dirs {
        if nrm.dot(*d) <= 0.0 {
            continue;
        }
        seen += 1.0;
        if matches!(scene.trace_air(p + nrm * 1e-5, *d), Air::Escaped) {
            open += 1.0;
        }
    }
    if seen == 0.0 { 0.0 } else { open / seen }
}

fn sky_directions() -> Vec<V3> {
    let mut d = vec![V3::Z];
    let zen = 55.0_f64.to_radians();
    for k in 0..8 {
        let az = k as f64 * std::f64::consts::TAU / 8.0;
        d.push(V3::new(zen.sin() * az.cos(), zen.sin() * az.sin(), zen.cos()));
    }
    d
}

fn trace_plan(scene: &Scene, n: usize, pixel: f64) -> Surf {
    let rows = par_chunks(n, 1, |j, _| {
        let mut z = vec![f64::NAN; n];
        let mut nx = vec![0.0; n];
        let mut ny = vec![0.0; n];
        let mut nz = vec![1.0; n];
        let mut misses = 0usize;
        let y = (j as f64 + 0.5) * pixel;
        for i in 0..n {
            let o = V3::new((i as f64 + 0.5) * pixel, y, scene.ztop + 1e-4);
            if let Air::Hit { n, p, .. } = scene.trace_air(o, V3::new(0.0, 0.0, -1.0)) {
                z[i] = p.z;
                nx[i] = n.x;
                ny[i] = n.y;
                nz[i] = n.z;
            } else {
                misses += 1;
            }
        }
        (z, nx, ny, nz, misses)
    });
    let mut surf = Surf {
        z: Vec::with_capacity(n * n),
        nx: Vec::with_capacity(n * n),
        ny: Vec::with_capacity(n * n),
        nz: Vec::with_capacity(n * n),
        lit: vec![0; n * n],
        sky: vec![1.0; n * n],
        misses: 0,
    };
    for (z, nx, ny, nz, misses) in rows {
        surf.z.extend(z);
        surf.nx.extend(nx);
        surf.ny.extend(ny);
        surf.nz.extend(nz);
        surf.misses += misses;
    }
    surf
}

fn trace_view(scene: &Scene, n: usize, pixel: f64, view: V3, cross: V3, along: V3, sun: V3, dirs: &[V3]) -> Surf {
    let rows = par_chunks(n, 1, |j, _| {
        let mut z = vec![f64::NAN; n];
        let mut nx = vec![0.0; n];
        let mut ny = vec![0.0; n];
        let mut nz = vec![1.0; n];
        let mut lit = vec![0u8; n];
        let mut sky = vec![0.0; n];
        let mut misses = 0usize;
        for i in 0..n {
            let g = cross * ((i as f64 + 0.5) * pixel) + along * ((j as f64 + 0.5) * pixel);
            let o = g + view * ((scene.ztop + 1e-4) / view.z);
            if let Air::Hit { n, p, .. } = scene.trace_air(o, -view) {
                z[i] = p.z;
                nx[i] = n.x;
                ny[i] = n.y;
                nz[i] = n.z;
                lit[i] = u8::from(sunlit(scene, p, n, sun));
                sky[i] = sky_open(scene, p, n, dirs);
            } else {
                misses += 1;
            }
        }
        (z, nx, ny, nz, lit, sky, misses)
    });
    let mut surf = Surf {
        z: Vec::with_capacity(n * n),
        nx: Vec::with_capacity(n * n),
        ny: Vec::with_capacity(n * n),
        nz: Vec::with_capacity(n * n),
        lit: Vec::with_capacity(n * n),
        sky: Vec::with_capacity(n * n),
        misses: 0,
    };
    for (z, nx, ny, nz, lit, sky, misses) in rows {
        surf.z.extend(z);
        surf.nx.extend(nx);
        surf.ny.extend(ny);
        surf.nz.extend(nz);
        surf.lit.extend(lit);
        surf.sky.extend(sky);
        surf.misses += misses;
    }
    surf
}

fn topo_luminance(surf: &Surf, sun: V3, sky: f64) -> Vec<f64> {
    surf.z
        .iter()
        .enumerate()
        .map(|(i, z)| {
            if !z.is_finite() {
                return f64::NAN;
            }
            let n = V3::new(surf.nx[i], surf.ny[i], surf.nz[i]);
            let sun_l = if surf.lit[i] == 1 { n.dot(sun).max(0.0) } else { 0.0 };
            sun_l + sky * n.z.max(0.0) * surf.sky[i]
        })
        .collect()
}

struct RgbFilm {
    broad: Vec<[f64; 3]>,
    glint: Vec<[f64; 3]>,
    first: Vec<[f64; 3]>,
    sun_hits: u64,
    seconds: f64,
}

fn render_film(
    medium: &Medium,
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
) -> RgbFilm {
    let t0 = std::time::Instant::now();
    let zt = medium.scene.ztop + 1e-6;
    let rows = par_chunks(n, 1, |j, _| {
        let mut broad = vec![[0.0; 3]; n];
        let mut glint = vec![[0.0; 3]; n];
        let mut first = vec![[0.0; 3]; n];
        let mut hits = 0u64;
        for i in 0..n {
            let mut rng = Rng::new(film_seed, (j * n + i) as u64);
            for _ in 0..spp {
                let g = cross * ((i as f64 + rng.unit()) * pixel) + along * ((j as f64 + rng.unit()) * pixel);
                let o = g + view * (zt / view.z);
                let Some(smp) = camera::sample(medium, light, closure, nx, nx_sun, o, -view, &mut rng, &mut camera::Counts::default()) else {
                    continue;
                };
                let g = smp.glint;
                let broad_v = smp.spec + smp.ns - g;
                for k in 0..3 {
                    broad[i][k] += broad_v[k];
                    glint[i][k] += g[k];
                    first[i][k] += smp.spec[k];
                }
                if g.y > 0.0 {
                    hits += 1;
                }
            }
            let s = spp as f64;
            for k in 0..3 {
                broad[i][k] /= s;
                glint[i][k] /= s;
                first[i][k] /= s;
            }
        }
        (broad, glint, first, hits)
    });
    let mut film = RgbFilm { broad: Vec::new(), glint: Vec::new(), first: Vec::new(), sun_hits: 0, seconds: 0.0 };
    for (b, g, f, hits) in rows {
        film.broad.extend(b);
        film.glint.extend(g);
        film.first.extend(f);
        film.sun_hits += hits;
    }
    film.seconds = t0.elapsed().as_secs_f64();
    film
}

fn channel(rgb: &[[f64; 3]], k: usize) -> Vec<f64> {
    rgb.iter().map(|c| c[k]).collect()
}

fn add_rgb(a: &mut [[f64; 3]], b: &[[f64; 3]]) {
    for (u, v) in a.iter_mut().zip(b) {
        for k in 0..3 {
            u[k] += v[k];
        }
    }
}

fn scale_rgb(a: &mut [[f64; 3]], s: f64) {
    for u in a.iter_mut() {
        for k in 0..3 {
            u[k] *= s;
        }
    }
}

fn mean_rgb(rgb: &[[f64; 3]], mask: impl Fn(usize) -> bool) -> (f64, [f64; 3]) {
    let mut s = [0.0; 3];
    let mut n = 0.0;
    for (i, c) in rgb.iter().enumerate() {
        if mask(i) && c.iter().all(|v| v.is_finite()) {
            for k in 0..3 {
                s[k] += c[k];
            }
            n += 1.0;
        }
    }
    if n == 0.0 {
        return (0.0, [f64::NAN; 3]);
    }
    for k in 0..3 {
        s[k] /= n;
    }
    (n, s)
}

fn chroma(rgb: [f64; 3]) -> (f64, f64, f64) {
    let y = rec709(rgb[0], rgb[1], rgb[2]);
    let sum = rgb[0] + rgb[1] + rgb[2];
    let br = if rgb[0] > 1e-8 { rgb[2] / rgb[0] } else { f64::NAN };
    let excess = if sum > 1e-8 { (rgb[2] - rgb[0]) / sum } else { f64::NAN };
    (y, br, excess)
}

fn point_ice(scene: &Scene, lxy: f64, z0: f64, z1: f64, n: usize, seed: u64) -> f64 {
    if !(z1 > z0) || n == 0 {
        return f64::NAN;
    }
    let hit: usize = par_chunks(n, 4096, |lo, hi| {
        let mut rng = Rng::new(seed, lo as u64);
        (lo..hi)
            .filter(|_| {
                let p = V3::new(rng.unit() * lxy, rng.unit() * lxy, z0 + rng.unit() * (z1 - z0));
                scene.locate(p).is_some()
            })
            .count()
    })
    .into_iter()
    .sum();
    hit as f64 / n as f64
}

fn median_nn(grains: &[crate::geom::Grain], lxy: f64, lz: f64, ztop: f64, skin: f64) -> (f64, usize) {
    let mut pts = Vec::new();
    for g in grains {
        let top = g.c.z + g.br - lz;
        if top > ztop - skin {
            pts.push((g.c.x, g.c.y));
        }
    }
    if pts.len() < 3 {
        return (f64::NAN, pts.len());
    }
    let mut nn = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let mut best = f64::MAX;
        for j in 0..pts.len() {
            if i == j {
                continue;
            }
            let dx = {
                let d = (pts[i].0 - pts[j].0).abs();
                d.min(lxy - d)
            };
            let dy = {
                let d = (pts[i].1 - pts[j].1).abs();
                d.min(lxy - d)
            };
            best = best.min((dx * dx + dy * dy).sqrt());
        }
        nn.push(best);
    }
    nn.sort_by(f64::total_cmp);
    (nn[nn.len() / 2], pts.len())
}

fn acf_length(field: &[f64], n: usize, pixel_mm: f64, along: bool) -> Option<f64> {
    let mean = mean_of(field);
    if !mean.is_finite() {
        return None;
    }
    let lags = [0usize, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
    let mut corr = Vec::new();
    for k in lags {
        if k >= n / 3 {
            break;
        }
        let mut c = 0.0;
        let mut m = 0.0;
        if along {
            for j in 0..n - k {
                for i in 0..n {
                    let a = field[j * n + i];
                    let b = field[(j + k) * n + i];
                    if a.is_finite() && b.is_finite() {
                        c += (a - mean) * (b - mean);
                        m += 1.0;
                    }
                }
            }
        } else {
            for j in 0..n {
                for i in 0..n - k {
                    let a = field[j * n + i];
                    let b = field[j * n + i + k];
                    if a.is_finite() && b.is_finite() {
                        c += (a - mean) * (b - mean);
                        m += 1.0;
                    }
                }
            }
        }
        corr.push(if m > 0.0 { c / m } else { f64::NAN });
    }
    let c0 = *corr.first()?;
    if c0 <= 0.0 {
        return None;
    }
    let target = c0 / std::f64::consts::E;
    let mut prev = (0.0, c0);
    for (k, c) in lags.into_iter().zip(corr.iter().copied()).skip(1) {
        if !c.is_finite() {
            break;
        }
        if prev.1 >= target && c < target && prev.1 != c {
            let t = (prev.1 - target) / (prev.1 - c);
            let px = prev.0 + t * (k as f64 - prev.0);
            return Some(px * pixel_mm);
        }
        prev = (k as f64, c);
    }
    None
}

fn write_gray(path: &Path, n: usize, values: &[f64], lo: f64, hi: f64) {
    let mut img = image::RgbImage::new(n as u32, n as u32);
    let span = (hi - lo).max(1e-12);
    for y in 0..n {
        let src = n - 1 - y;
        for x in 0..n {
            let t = ((values[src * n + x] - lo) / span).clamp(0.0, 1.0);
            let b = srgb_encode(t);
            img.put_pixel(x as u32, y as u32, image::Rgb([b, b, b]));
        }
    }
    img.save(path).expect("write gray png");
}

fn write_rgb(path: &Path, n: usize, rgb: &[[f64; 3]], exposure: f64) {
    let mut img = image::RgbImage::new(n as u32, n as u32);
    for y in 0..n {
        let src = n - 1 - y;
        for x in 0..n {
            let c = rgb[src * n + x];
            img.put_pixel(
                x as u32,
                y as u32,
                image::Rgb([srgb_encode(c[0] * exposure), srgb_encode(c[1] * exposure), srgb_encode(c[2] * exposure)]),
            );
        }
    }
    img.save(path).expect("write rgb png");
}

fn write_class(path: &Path, n: usize, z: &[f64], crest: &[f64], lit: &[u8], radius: f64) {
    let mut img = image::RgbImage::new(n as u32, n as u32);
    for y in 0..n {
        let src = n - 1 - y;
        for x in 0..n {
            let i = src * n + x;
            let rgb = if !z[i].is_finite() || !crest[i].is_finite() {
                [0, 0, 0]
            } else {
                let depth = crest[i] - z[i];
                let pore = depth > radius;
                let crest_top = depth < 0.5 * radius;
                match (pore, crest_top, lit[i] == 1) {
                    (true, _, false) => [48, 78, 150],
                    (true, _, true) => [186, 176, 150],
                    (_, true, true) => [236, 214, 176],
                    (_, _, false) => [96, 108, 128],
                    _ => [168, 164, 156],
                }
            };
            img.put_pixel(x as u32, y as u32, image::Rgb(rgb));
        }
    }
    img.save(path).expect("write class png");
}

fn append_csv(path: &Path, header: &str, row: &str) {
    let fresh = !path.exists();
    let mut f = OpenOptions::new().create(true).append(true).open(path).expect("csv");
    if fresh {
        writeln!(f, "{header}").unwrap();
    }
    writeln!(f, "{row}").unwrap();
}

fn f6(x: f64) -> String {
    if x.is_finite() { format!("{x:.6}") } else { String::new() }
}

fn photo_metrics(path: &Path) -> Value {
    let img = image::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display())).to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut row_sky = vec![false; h];
    let mut sky_rows = 0usize;
    for y in 0..h {
        let mut s = [0.0; 3];
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32);
            s[0] += srgb_decode(p[0]);
            s[1] += srgb_decode(p[1]);
            s[2] += srgb_decode(p[2]);
        }
        let n = w as f64;
        let (r, g, b) = (s[0] / n, s[1] / n, s[2] / n);
        let yv = rec709(r, g, b);
        // A saturated blue band (sky or a letterbox), not a cool snow pit.
        if b > r * 1.35 && b > g * 1.15 && yv < 0.45 && b > 0.02 {
            row_sky[y] = true;
            sky_rows += 1;
        }
    }
    let crop = sky_rows * 5 < h * 2;
    let mut y0 = 0;
    let mut y1 = h;
    if crop {
        while y0 < y1 && row_sky[y0] {
            y0 += 1;
        }
        while y1 > y0 && row_sky[y1 - 1] {
            y1 -= 1;
        }
    }
    let (cw, ch) = (w, y1 - y0);
    let mut lin = vec![[0.0f64; 3]; cw * ch];
    let mut yv = vec![0.0; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let p = img.get_pixel(x as u32, (y + y0) as u32);
            let c = [srgb_decode(p[0]), srgb_decode(p[1]), srgb_decode(p[2])];
            yv[y * cw + x] = rec709(c[0], c[1], c[2]);
            lin[y * cw + x] = c;
        }
    }
    let short = cw.min(ch);
    let hp_rad = (short / 8).max(2);
    let slow = box_mean(&yv, cw, ch, hp_rad, false);
    let high: Vec<f64> = yv.iter().zip(&slow).map(|(y, m)| y - m).collect();
    let (xi_x, xi_y) = image_acf(&high, cw, ch);
    let xi = match (xi_x, xi_y) {
        (Some(a), Some(b)) => Some(a.hypot(b) / std::f64::consts::SQRT_2),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        _ => None,
    };
    let mut scales = Vec::new();
    for (name, mul) in [("half_xi", 0.5), ("one_xi", 1.0), ("two_xi", 2.0), ("four_xi", 4.0)] {
        let Some(xi) = xi else { break };
        let rad = (xi * mul).round().max(1.0) as usize;
        if rad * 4 >= short {
            continue;
        }
        scales.push(local_contrast(name, &yv, &lin, cw, ch, rad));
    }
    // Fixed pixel radii as well, so a reader can see the curve without trusting xi.
    let mut fixed = Vec::new();
    for rad in [2usize, 4, 8, 16, 32] {
        if rad * 4 < short {
            fixed.push(local_contrast("px", &yv, &lin, cw, ch, rad));
        }
    }
    let t_hi = percentile(yv.clone(), 0.8);
    let t_lo = percentile(yv.clone(), 0.2);
    let (n_hi, hi) = mean_rgb(&lin, |i| yv[i] >= t_hi);
    let (n_lo, lo) = mean_rgb(&lin, |i| yv[i] <= t_lo);
    let (y_hi, br_hi, ex_hi) = chroma(hi);
    let (y_lo, br_lo, ex_lo) = chroma(lo);
    let _ = (n_hi, n_lo);
    json!({
        "file": path.file_name().map(|s| s.to_string_lossy().to_string()),
        "width": w,
        "height": h,
        "sky_rows_detected": sky_rows,
        "cropped_sky": crop,
        "snow_rows": [y0, y1],
        "note": "Pixel radii are not millimetres. The photograph has an unknown lens and an unknown distance. Chromaticity is display-encoded sRGB, not a measured spectrum.",
        "correlation_length_px": {"cross": xi_x, "along": xi_y, "rms": xi, "highpass_radius_px": hp_rad},
        "global_quintiles": {
            "bright20_Y": num(y_hi),
            "dark20_Y": num(y_lo),
            "bright_over_dark_Y": num(y_hi / y_lo),
            "bright_B_over_R": num(br_hi),
            "dark_B_over_R": num(br_lo),
            "dark_minus_bright_blue_excess": num(ex_lo - ex_hi),
            "bright_rgb": hi,
            "dark_rgb": lo,
        },
        "local_at_correlation_lengths": scales,
        "local_at_fixed_pixel_radii": fixed,
    })
}

fn image_acf(field: &[f64], w: usize, h: usize) -> (Option<f64>, Option<f64>) {
    let mean = mean_of(field);
    let axis = |along_y: bool| -> Option<f64> {
        let limit = if along_y { h } else { w };
        let lags = [0usize, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128];
        let mut corr = Vec::new();
        let mut used = Vec::new();
        for k in lags {
            if k >= limit / 3 {
                break;
            }
            let mut c = 0.0;
            let mut m = 0.0;
            if along_y {
                for y in 0..h - k {
                    for x in 0..w {
                        let a = field[y * w + x];
                        let b = field[(y + k) * w + x];
                        if a.is_finite() && b.is_finite() {
                            c += (a - mean) * (b - mean);
                            m += 1.0;
                        }
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w - k {
                        let a = field[y * w + x];
                        let b = field[y * w + x + k];
                        if a.is_finite() && b.is_finite() {
                            c += (a - mean) * (b - mean);
                            m += 1.0;
                        }
                    }
                }
            }
            used.push(k);
            corr.push(if m > 0.0 { c / m } else { f64::NAN });
        }
        let c0 = *corr.first()?;
        if c0 <= 0.0 {
            return None;
        }
        let target = c0 / std::f64::consts::E;
        let mut prev = (0.0_f64, c0);
        for (k, c) in used.into_iter().zip(corr).skip(1) {
            if prev.1 >= target && c < target && prev.1 != c {
                let t = (prev.1 - target) / (prev.1 - c);
                return Some(prev.0 + t * (k as f64 - prev.0));
            }
            prev = (k as f64, c);
        }
        None
    };
    (axis(false), axis(true))
}

fn local_contrast(name: &str, yv: &[f64], lin: &[[f64; 3]], w: usize, h: usize, rad: usize) -> Value {
    let local = box_mean(yv, w, h, rad, true);
    let mut ratio = Vec::new();
    for (y, m) in yv.iter().zip(&local) {
        if y.is_finite() && m.is_finite() && *m > 1e-6 {
            ratio.push(y / m);
        }
    }
    let (mean_r, var_r) = {
        let m = mean_of(&ratio);
        let mut q = 0.0;
        let mut n = 0.0;
        for v in &ratio {
            q += (v - m) * (v - m);
            n += 1.0;
        }
        (m, if n > 1.0 { q / (n - 1.0) } else { f64::NAN })
    };
    let t_hi = percentile(ratio.clone(), 0.8);
    let t_lo = percentile(ratio.clone(), 0.2);
    let mut hi = [0.0; 3];
    let mut lo = [0.0; 3];
    let (mut nh, mut nl) = (0.0, 0.0);
    let mut specks = 0.0;
    let mut isolated = 0.0;
    let mut dark = 0.0;
    let mut dark_blob = 0.0;
    let mut counted = 0.0;
    for y in rad..h - rad {
        for x in rad..w - rad {
            let i = y * w + x;
            let m = local[i];
            if !m.is_finite() || m <= 1e-6 {
                continue;
            }
            counted += 1.0;
            let r = yv[i] / m;
            if r >= t_hi {
                for k in 0..3 {
                    hi[k] += lin[i][k];
                }
                nh += 1.0;
            }
            if r <= t_lo {
                for k in 0..3 {
                    lo[k] += lin[i][k];
                }
                nl += 1.0;
            }
            let speck = yv[i] > 2.0 * m;
            if speck {
                specks += 1.0;
                let neigh = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
                if neigh.iter().all(|&(xx, yy)| yv[yy * w + xx] < m) {
                    isolated += 1.0;
                }
            }
            if yv[i] < 0.75 * m {
                dark += 1.0;
                let neigh = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
                let buddies = neigh.iter().filter(|&&(xx, yy)| yv[yy * w + xx] < 0.75 * m).count();
                if buddies >= 2 {
                    dark_blob += 1.0;
                }
            }
        }
    }
    if nh > 0.0 {
        for k in 0..3 {
            hi[k] /= nh;
        }
    }
    if nl > 0.0 {
        for k in 0..3 {
            lo[k] /= nl;
        }
    }
    let (y_hi, br_hi, ex_hi) = chroma(hi);
    let (y_lo, br_lo, ex_lo) = chroma(lo);
    json!({
        "name": name,
        "radius_px": rad,
        "local_cv": num(cv_of(var_r, mean_r)),
        "bright20_over_dark20_Y": num(y_hi / y_lo),
        "bright_B_over_R": num(br_hi),
        "dark_B_over_R": num(br_lo),
        "dark_minus_bright_blue_excess": num(ex_lo - ex_hi),
        "fraction_above_2x_local": num(specks / counted),
        "fraction_isolated_speck": num(isolated / counted),
        "fraction_below_0.75_local": num(dark / counted),
        "fraction_dark_with_two_dark_neighbors": num(dark_blob / counted),
        "pixels": counted,
    })
}

struct SeedStats {
    phi: f64,
    seed: u64,
    cv_pixel: f64,
    cv_09: f64,
    share_fine: f64,
    share_mid: f64,
    share_coarse: f64,
    pore: f64,
    shadow_pore: f64,
    slope_raw: f64,
    slope_mid: f64,
    slope_coarse: f64,
    crest_y: f64,
    pore_y: f64,
    crest_br: f64,
    pore_br: f64,
    topo_cv: f64,
    film_r: f64,
    spacing: f64,
    pixel: f64,
}

fn weights_at(spacing: f64, minor: f64, major: f64) -> (f64, f64, f64) {
    (
        agg_weight(spacing, minor, major),
        agg_weight(3.0 * spacing, minor, major),
        agg_weight(8.0 * spacing, minor, major),
    )
}

pub fn run(a: &Args) {
    let dir = PathBuf::from(a.str("out", concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/powder-runtime/calib-iter1")));
    std::fs::create_dir_all(&dir).expect("create calib output");
    let photos: Vec<String> = {
        let s = a.str("photos", "");
        if s.is_empty() { Vec::new() } else { s.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect() }
    };
    let mut photo_rows = Vec::new();
    for p in &photos {
        eprintln!("photo {}", p);
        let t0 = std::time::Instant::now();
        let row = photo_metrics(Path::new(p));
        eprintln!("  photo {:.1}s", t0.elapsed().as_secs_f64());
        photo_rows.push(row);
    }
    let photo_path = dir.join("macros.json");
    std::fs::write(&photo_path, serde_json::to_string_pretty(&json!({"photos": photo_rows})).unwrap()).expect("macros.json");
    if a.f64("photos-only", 0.0) > 0.0 {
        eprintln!("wrote {}", photo_path.display());
        return;
    }

    let shape = Shape::parse(&a.str("shape", "cluster")).unwrap_or_else(|e| panic!("{e}"));
    let phis = a.list("phi", &[0.1636]);
    let seeds: Vec<u64> = a.list("seeds", &[1.0, 2.0]).into_iter().map(|v| v as u64).collect();
    let films: Vec<u64> = a.list("film-seeds", &[31.0, 97.0]).into_iter().map(|v| v as u64).collect();
    assert!(films.len() >= 2, "--film-seeds needs two seeds");
    let spp = a.usize("spp", 8);
    let pixel_req = a.f64("pixel-mm", 0.05) * 1e-3;
    let r_opt = a.f64("r-mm", 0.18) * 1e-3;
    let cell = a.f64("cell-mm", 8.32) * 1e-3;
    let nx = a.usize("nx", 8) as u32;
    let nx_sun = a.usize("nx-sun", 3) as u32;
    let pilot_n = a.usize("pilot", 3000);
    let sky = a.f64("sky", 0.12);
    let exposure = a.f64("exposure", 0.85);
    let (b_mean, b_rms) = belong_rms();
    let sun_zen = a.f64("sun-zen", 78.0);
    let sun_az = a.f64("sun-az", 0.0);
    let view_zen = a.f64("view-zen", 73.5);
    let view_az = a.f64("view-az", 158.0);
    let view = view_dir(view_zen, view_az);
    let toward = V3::new(view.x, view.y, 0.0).normalize();
    let along = -toward;
    let cross = V3::new(-along.y, along.x, 0.0);
    let light = Light::new(sun_zen, sun_az, a.f64("sun-radius-deg", 0.265), sky);
    let fwd = snow_forward(r_opt, 0.0);
    let tangent = (light.s.dot(view) - light.s.z * view.z).clamp(-1.0, 1.0);
    // d(forward_shape)/d(response) at grain_forward = (1-forward)*response, mean response 0.
    let d_shape = -(1.0 - fwd) * tangent;
    let mean_shape = 1.0 - fwd * tangent;
    let analytic_cv_per_std = d_shape.abs() / mean_shape.abs().max(1e-6);
    let dirs = sky_directions();
    let csv_path = dir.join("scales.csv");
    let _ = std::fs::remove_file(&csv_path);
    let header = "seed,phi,density_kg_m3,spacing_mm,pore_gt_1r,pore_gt_2r,shadow_pore,skin_air,bulk_air,nn_mm,slope_raw,slope_fine_band,slope_mid_band,slope_coarse_band,cv_pixel,cv_spacing,cv_mid,cv_coarse,cv_09,topo_cv,mixed22_cv,crest_Y,pore_Y,crest_B_over_R,pore_B_over_R,glint_fraction,first_fraction,film_r";
    let mut all_seeds = Vec::new();
    let mut stats = Vec::new();

    for phi in phis {
        for seed in seeds.iter().copied() {
            let t_seed = std::time::Instant::now();
            eprintln!("pack shape {} phi {phi} r {:.3} mm cell {:.2} mm seed {seed}", shape.name(), r_opt * 1e3, cell * 1e3);
            let spec = PackSpec {
                shape,
                r_opt,
                phi,
                sigma: a.f64("sigma", 0.25),
                cell_xy: cell,
                cell_z_min: a.f64("cell-z-mm", 0.0) * 1e-3,
                tilt_sigma_deg: a.f64("tilt-deg", 20.0),
                seed,
            };
            let packing = pack(&spec);
            let info = packing.info.clone();
            eprintln!(
                "  {} grains, phi {:.4}, density {:.1} kg/m³, r_mean {:.4} mm, {:.1}s, stalled {}",
                info.grains, info.phi_achieved, info.density_kg_m3, info.r_opt_mean_mm, info.seconds, info.stalled
            );
            let depth = a.f64("depth-mm", 8.0) * 1e-3;
            let tiles = (depth / packing.lz).ceil().max(1.0) as usize;
            let lxy = packing.lxy;
            let lz = packing.lz;
            let n = (lxy / pixel_req).round().clamp(32.0, 320.0) as usize;
            let pixel = lxy / n as f64;
            let optics = Optics::from_material();
            let tail = Continuum::matched(&optics, info.phi_achieved, info.r_sauter_mm * 1e-3);
            let scene = Scene::new(packing.grains, lxy, lz, tiles);
            let ztop = scene.ztop;
            eprintln!("  grid {n}×{n}, pixel {:.4} mm, explicit {:.2} mm ({} tiles), ztop {:.3} mm", pixel * 1e3, -scene.floor_z * 1e3, tiles, ztop * 1e3);
            let t_geo = std::time::Instant::now();
            let plan = trace_plan(&scene, n, pixel);
            let view_s = trace_view(&scene, n, pixel, view, cross, along, light.s, &dirs);
            eprintln!("  geometry {:.1}s, plan misses {}, view misses {}", t_geo.elapsed().as_secs_f64(), plan.misses, view_s.misses);
            let spacing = 2.0 * r_opt * info.phi_achieved.powf(-1.0 / 3.0);
            let (nn, nn_n) = median_nn(&scene.grains, lxy, lz, ztop, spacing);
            let z_max = plan.z.iter().copied().filter(|z| z.is_finite()).fold(f64::MIN, f64::max);
            let z_min = plan.z.iter().copied().filter(|z| z.is_finite()).fold(f64::MAX, f64::min);
            let bulk_ice = point_ice(&scene, lxy, -lz, 0.0, 80_000, seed ^ 0x51);
            let skin_ice = point_ice(&scene, lxy, z_max - 2.0 * r_opt, z_max, 40_000, seed ^ 0x52);
            let (pore1, pore2, depth_p50) = pore_fraction(&plan.z, n, rad_for(spacing, pixel), r_opt);
            let (vpore1, _, _) = pore_fraction(&view_s.z, n, rad_for(spacing, pixel), r_opt);
            let crest = box_max(&view_s.z, n, rad_for(spacing, pixel).max(1));
            let mut shadow_pore = 0.0f64;
            let mut lit_crest = 0.0f64;
            let mut counted = 0.0f64;
            let mut pore_mask = vec![false; n * n];
            let mut crest_mask = vec![false; n * n];
            for i in 0..n * n {
                if view_s.z[i].is_finite() && crest[i].is_finite() {
                    counted += 1.0;
                    let depth = crest[i] - view_s.z[i];
                    let pore = depth > r_opt;
                    let top = depth < 0.5 * r_opt;
                    pore_mask[i] = pore && view_s.lit[i] == 0;
                    crest_mask[i] = top && view_s.lit[i] == 1;
                    if pore_mask[i] {
                        shadow_pore += 1.0;
                    }
                    if crest_mask[i] {
                        lit_crest += 1.0;
                    }
                }
            }
            let shadow_pore_f = shadow_pore / counted.max(1.0);
            let lit_crest_f = lit_crest / counted.max(1.0);
            let mut sunlit_fraction = f64::NAN;
            let mut sunlit_n = 0.0f64;
            for i in 0..n * n {
                if view_s.z[i].is_finite() && view_s.lit[i] == 1 {
                    sunlit_n += 1.0;
                }
            }
            sunlit_fraction = sunlit_n / counted.max(1.0);
            let topo = topo_luminance(&view_s, light.s, sky);
            let flat = light.s.z.max(0.0) + sky;
            let mixed: Vec<f64> = topo.iter().map(|t| if t.is_finite() { 0.78 * flat + 0.22 * t } else { f64::NAN }).collect();
            let topo_cv = {
                let (m, _, _, _) = cov_stats(&topo, &topo);
                let mut q = 0.0;
                let mut c = 0.0;
                for v in &topo {
                    if v.is_finite() {
                        q += (v - m) * (v - m);
                        c += 1.0;
                    }
                }
                cv_of(if c > 1.0 { q / (c - 1.0) } else { f64::NAN }, m)
            };
            let mixed_cv = {
                let m = mean_of(&mixed);
                let mut q = 0.0;
                let mut c = 0.0;
                for v in &mixed {
                    if v.is_finite() {
                        q += (v - m) * (v - m);
                        c += 1.0;
                    }
                }
                cv_of(if c > 1.0 { q / (c - 1.0) } else { f64::NAN }, m)
            };
            let slope_raw = slope_rms(&plan.z, n, pixel);
            let fine_h = box_mean(&plan.z, n, n, rad_for(spacing, pixel), true);
            let mid_h = box_mean(&plan.z, n, n, rad_for(3.0 * spacing, pixel), true);
            let coarse_h = box_mean(&plan.z, n, n, rad_for(8.0 * spacing, pixel), true);
            let slope_fine = slope_rms(&residual(&plan.z, &fine_h), n, pixel);
            let slope_mid = slope_rms(&residual(&fine_h, &mid_h), n, pixel);
            let slope_coarse = slope_rms(&residual(&mid_h, &coarse_h), n, pixel);
            let height_fine = rms(&residual(&plan.z, &fine_h));
            let height_mid = rms(&residual(&fine_h, &mid_h));
            let height_coarse = rms(&residual(&mid_h, &coarse_h));
            let mut tilt = Vec::new();
            for i in 0..plan.nz.len() {
                if plan.z[i].is_finite() {
                    tilt.push(plan.nz[i].clamp(-1.0, 1.0).acos());
                }
            }
            let tilt_rms = rms(&tilt.iter().map(|t| *t).collect::<Vec<_>>());

            let (mut cv_pixel, mut cv_spacing, mut cv_mid, mut cv_coarse, mut cv_09) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            let (mut share_f, mut share_m, mut share_c) = (f64::NAN, f64::NAN, f64::NAN);
            let (mut crest_y, mut pore_y, mut crest_br, mut pore_br) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            let (mut glint_frac, mut first_frac, mut film_r) = (f64::NAN, f64::NAN, f64::NAN);
            let mut film_quintile: Option<(f64, f64, f64, f64, f64)> = None;
            let (mut mean_broad, mut xi_cross, mut xi_along) = (f64::NAN, None, None);
            let mut sun_hits = [0u64; 2];
            let mut render_seconds = [0.0; 2];
            let tag = format!("s{seed}-phi{:.4}", phi);
            let stem = dir.join(&tag);

            if spp >= 2 {
                let medium = Medium { scene, optics, tail: Some(tail) };
                let t_cl = std::time::Instant::now();
                let closure = camera::calibrate(&medium, &light, view, nx, lxy, pilot_n, 0xA11CE ^ seed);
                eprintln!("  closure {:.1}s", t_cl.elapsed().as_secs_f64());
                let f0 = render_film(&medium, &light, &closure, view, cross, along, n, pixel, spp, nx, nx_sun, films[0]);
                eprintln!("  film {} {:.1}s sun-hit samples {}", films[0], f0.seconds, f0.sun_hits);
                let f1 = render_film(&medium, &light, &closure, view, cross, along, n, pixel, spp, nx, nx_sun, films[1]);
                eprintln!("  film {} {:.1}s sun-hit samples {}", films[1], f1.seconds, f1.sun_hits);
                sun_hits = [f0.sun_hits, f1.sun_hits];
                render_seconds = [f0.seconds, f1.seconds];
                let y0 = channel(&f0.broad, 1);
                let y1 = channel(&f1.broad, 1);
                let (mean_y, var_y, r_y, _) = cov_stats(&y0, &y1);
                mean_broad = mean_y;
                film_r = r_y;
                cv_pixel = cv_of(var_y, mean_y);
                let bx = |scale: f64| side_px(scale, pixel, n);
                let cv_at = |scale: f64| block_cov(&y0, &y1, n, bx(scale), bx(scale)).0;
                cv_spacing = cv_at(spacing);
                cv_mid = cv_at(3.0 * spacing);
                cv_coarse = cv_at(8.0 * spacing);
                let (c09, r09, n09) = block_cov(&y0, &y1, n, bx(0.70e-3), bx(2.50e-3));
                cv_09 = c09;
                let _ = (r09, n09);
                let v = |cv: f64| if cv.is_finite() { (cv * mean_y).powi(2) } else { f64::NAN };
                let v_pix = v(cv_pixel);
                let v_sp = v(cv_spacing);
                let v_mid = v(cv_mid);
                let v_co = v(cv_coarse);
                let band = |hi: f64, lo: f64| if hi.is_finite() && lo.is_finite() { (hi - lo).max(0.0) } else { f64::NAN };
                // An 8-spacing window often does not fit the cell. The variance that
                // survives the 3-spacing blocks is then the coarse band.
                let b_fine = band(v_pix, v_sp);
                let b_mid = band(v_sp, v_mid);
                let b_coarse = if v_co.is_finite() { band(v_mid, v_co) } else { v_mid };
                let b_sum = [b_fine, b_mid, b_coarse].iter().copied().filter(|v| v.is_finite()).sum::<f64>();
                if b_sum > 0.0 {
                    share_f = b_fine / b_sum;
                    share_m = b_mid / b_sum;
                    share_c = b_coarse / b_sum;
                }
                let mut avg = f0.broad.clone();
                add_rgb(&mut avg, &f1.broad);
                scale_rgb(&mut avg, 0.5);
                let mut total = avg.clone();
                let mut glint = f0.glint.clone();
                add_rgb(&mut glint, &f1.glint);
                scale_rgb(&mut glint, 0.5);
                add_rgb(&mut total, &glint);
                let y_avg = channel(&avg, 1);
                xi_cross = acf_length(&y_avg, n, pixel * 1e3, false);
                xi_along = acf_length(&y_avg, n, pixel * 1e3, true);
                let mean_g = mean_of(&channel(&glint, 1));
                let mean_f = mean_of(&channel(&f0.first, 1)) * 0.5 + mean_of(&channel(&f1.first, 1)) * 0.5;
                let mean_t = mean_broad + mean_g;
                glint_frac = if mean_t > 0.0 { mean_g / mean_t } else { f64::NAN };
                first_frac = if mean_t > 0.0 { mean_f / mean_t } else { f64::NAN };
                let (_, crest_rgb) = mean_rgb(&avg, |i| crest_mask[i]);
                let (_, pore_rgb) = mean_rgb(&avg, |i| pore_mask[i]);
                let (cy, cbr, _) = chroma(crest_rgb);
                let (py, pbr, _) = chroma(pore_rgb);
                crest_y = cy;
                pore_y = py;
                crest_br = cbr;
                pore_br = pbr;
                let t_hi = percentile(y_avg.clone(), 0.8);
                let t_lo = percentile(y_avg.clone(), 0.2);
                let (_, q_hi) = mean_rgb(&avg, |i| y_avg[i] >= t_hi);
                let (_, q_lo) = mean_rgb(&avg, |i| y_avg[i] <= t_lo);
                let (qy_hi, qbr_hi, qex_hi) = chroma(q_hi);
                let (qy_lo, qbr_lo, qex_lo) = chroma(q_lo);
                film_quintile = Some((qy_hi, qy_lo, qbr_hi, qbr_lo, qex_lo - qex_hi));
                write_rgb(&PathBuf::from(format!("{}.broad.png", stem.display())), n, &avg, exposure);
                write_rgb(&PathBuf::from(format!("{}.total.png", stem.display())), n, &total, exposure);
                let _ = (mean_f,);
            }

            let zlo = percentile(plan.z.clone(), 0.02);
            let zhi = percentile(plan.z.clone(), 0.98);
            write_gray(&PathBuf::from(format!("{}.height.png", stem.display())), n, &plan.z, zlo, zhi);
            let tlo = percentile(topo.clone(), 0.02);
            let thi = percentile(topo.clone(), 0.98);
            write_gray(&PathBuf::from(format!("{}.topo.png", stem.display())), n, &topo, tlo, thi.max(tlo + 1e-6));
            write_class(&PathBuf::from(format!("{}.class.png", stem.display())), n, &view_s.z, &crest, &view_s.lit, r_opt);

            let q = film_quintile.unwrap_or((f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
            let transport_json = json!({
                "spp": spp,
                "film_seeds": films,
                "mean_broad_green": num(mean_broad),
                "cv_pixel_cross_seed": num(cv_pixel),
                "cv_spacing": num(cv_spacing),
                "cv_3spacing": num(cv_mid),
                "cv_8spacing": num(cv_coarse),
                "cv_09_0.70x2.50mm": num(cv_09),
                "variance_share_below_spacing": num(share_f),
                "variance_share_spacing_to_3": num(share_m),
                "variance_share_3_to_8": num(share_c),
                "film_pearson_r": num(film_r),
                "glint_energy_fraction": num(glint_frac),
                "first_event_fraction": num(first_frac),
                "sun_hit_samples": sun_hits,
                "render_seconds": render_seconds,
                "e_length_cross_mm": xi_cross,
                "e_length_along_mm": xi_along,
                "lit_crest_Y": num(crest_y),
                "shadow_pore_Y": num(pore_y),
                "lit_crest_over_shadow_pore_Y": num(crest_y / pore_y),
                "lit_crest_B_over_R": num(crest_br),
                "shadow_pore_B_over_R": num(pore_br),
                "broad_bright20_Y": num(q.0),
                "broad_dark20_Y": num(q.1),
                "broad_bright_over_dark_Y": num(q.0 / q.1),
                "broad_bright_B_over_R": num(q.2),
                "broad_dark_B_over_R": num(q.3),
                "broad_dark_minus_bright_blue_excess": num(q.4),
                "broad_definition": "spec + later − exact solar-disc hits within nx_sun events. The closure's smoothed sun stays in the broad field. Quintiles are of that broad green field, the same cut used on the photographs.",
            });
            let contrast = (0.1636 / info.phi_achieved).powf(1.6).clamp(0.2, 1.35);
            let (wf, wm, wc) = weights_at(spacing, pixel, pixel);
            let (wf09, wm09, wc09) = weights_at(spacing, 0.70e-3, 2.50e-3);
            let ice_mm = (-optics.k_ice * 1e-3).exp();
            let row = json!({
                "seed": seed,
                "phi_target": phi,
                "pack": {
                    "grains": info.grains,
                    "phi_achieved": info.phi_achieved,
                    "phi_point_sampled_bulk": bulk_ice,
                    "density_kg_m3": info.density_kg_m3,
                    "r_opt_mean_mm": info.r_opt_mean_mm,
                    "r_sauter_mm": info.r_sauter_mm,
                    "cell_xy_mm": info.cell_xy_mm,
                    "cell_z_mm": info.cell_z_mm,
                    "stalled": info.stalled,
                    "iterations": info.iterations,
                    "pack_seconds": info.seconds,
                    "explicit_depth_mm": -scene_floor_mm(tiles, lz),
                },
                "spacing_mm": spacing * 1e3,
                "shader_spacing_note": "2 * r_opt * phi^(-1/3), the spacing snow_crystal_facets uses. r_opt is the target 0.18 mm, phi is the achieved pack.",
                "nearest_neighbour_mm": nn * 1e3,
                "surface_grains_in_nn": nn_n,
                "height_mm": {"min": (z_min) * 1e3, "max": z_max * 1e3, "p50_local_depth": depth_p50 * 1e3},
                "pores": {
                    "plan_area_deeper_than_1_r": pore1,
                    "plan_area_deeper_than_2_r": pore2,
                    "view_area_deeper_than_1_r": vpore1,
                    "view_shadowed_and_deeper_than_1_r": shadow_pore_f,
                    "view_lit_crest_shallower_than_half_r": lit_crest_f,
                    "view_sunlit_fraction": sunlit_fraction,
                    "definition": "A plan or view sample is a pore when it sits more than one optical radius below the max height in a square of one centre-spacing. Shadowed means the outward normal faces away from the sun or a neighbour blocks the sun disc direction.",
                },
                "porosity": {
                    "bulk_air": 1.0 - bulk_ice,
                    "skin_air_top_two_radii": 1.0 - skin_ice,
                    "one_minus_phi": 1.0 - info.phi_achieved,
                },
                "slope_rms_rise_over_run": {
                    "unfiltered_grain_surface": slope_raw,
                    "below_spacing": slope_fine,
                    "spacing_to_3spacing": slope_mid,
                    "three_to_eight_spacing": slope_coarse,
                    "hit_normal_tilt_rms_rad": tilt_rms,
                },
                "height_rms_m": {"below_spacing": height_fine, "spacing_to_3": height_mid, "three_to_eight": height_coarse},
                "topographic_luminance": {
                    "cv": topo_cv,
                    "cv_if_only_22_percent_uses_the_normal": mixed_cv,
                    "model": "White Lambertian. Direct term is max(n·sun, 0) when a ray toward the sun escapes, else 0. Sky term is sky_radiance * max(n.z, 0) * fraction of nine upward samples the normal faces that escape. This is the occlusion mechanism without refraction.",
                },
                "transport": transport_json,
                "ice_transmission_of_1mm": [ice_mm.x, ice_mm.y, ice_mm.z],
                "filter_weights_at_sample_pixel": {"fine": wf, "mid": wm, "coarse": wc},
                "filter_weights_at_09": {"fine": wf09, "mid": wm09, "coarse": wc09, "minor_mm": 0.70, "major_mm": 2.50},
                "contrast_pow_1_6": contrast,
                "files": {
                    "height": format!("{tag}.height.png"),
                    "topo": format!("{tag}.topo.png"),
                    "class": format!("{tag}.class.png"),
                    "broad": format!("{tag}.broad.png"),
                    "total": format!("{tag}.total.png"),
                },
                "seconds": t_seed.elapsed().as_secs_f64(),
            });
            append_csv(
                &csv_path,
                header,
                &format!(
                    "{seed},{phi:.4},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    f6(info.density_kg_m3),
                    f6(spacing * 1e3),
                    f6(pore1),
                    f6(pore2),
                    f6(shadow_pore_f),
                    f6(1.0 - skin_ice),
                    f6(1.0 - bulk_ice),
                    f6(nn * 1e3),
                    f6(slope_raw),
                    f6(slope_fine),
                    f6(slope_mid),
                    f6(slope_coarse),
                    f6(cv_pixel),
                    f6(cv_spacing),
                    f6(cv_mid),
                    f6(cv_coarse),
                    f6(cv_09),
                    f6(topo_cv),
                    f6(mixed_cv),
                    f6(crest_y),
                    f6(pore_y),
                    f6(crest_br),
                    f6(pore_br),
                    f6(glint_frac),
                    f6(first_frac),
                    f6(film_r),
                ),
            );
            all_seeds.push(row);
            stats.push(SeedStats {
                phi,
                seed,
                cv_pixel,
                cv_09,
                share_fine: share_f,
                share_mid: share_m,
                share_coarse: share_c,
                pore: pore1,
                shadow_pore: shadow_pore_f,
                slope_raw,
                slope_mid,
                slope_coarse,
                crest_y,
                pore_y,
                crest_br,
                pore_br,
                topo_cv,
                film_r,
                spacing,
                pixel,
            });
            let partial = json!({
                "photos": photo_rows,
                "seeds_so_far": all_seeds,
            });
            std::fs::write(dir.join("summary.json"), serde_json::to_string_pretty(&partial).unwrap()).expect("summary");
            eprintln!("  seed {seed} done in {:.1}s", t_seed.elapsed().as_secs_f64());
        }
    }

    let powder: Vec<&SeedStats> = stats.iter().filter(|s| (s.phi - 0.1636).abs() < 1e-3).collect();
    let recommend = recommend_block(&powder, b_mean, b_rms, analytic_cv_per_std, tangent, fwd);
    let summary = json!({
        "question": "What pore fraction, envelope slope and crest-versus-pit luminance does a packed cluster surface have at powder density, and which part of that can a mean-zero SNOW_AGG amplitude carry?",
        "angles": {
            "view_zenith_deg": view_zen,
            "view_azimuth_deg": view_az,
            "sun_zenith_deg": sun_zen,
            "sun_azimuth_deg": sun_az,
            "tangent_dot": tangent,
            "optics_forward": fwd,
            "analytic_cv_per_response_std": analytic_cv_per_std,
            "belong_mean": b_mean,
            "belong_rms": b_rms,
            "note": "tangent_dot = dot(sun, view) − sun.z * view.z on a flat normal. forward_shape = 1 − (forward + grain_forward) * tangent_dot. grain_forward = (1 − forward) * response, and response = −packing. At this view a positive response (a gap, because packing is positive on positive coarse noise and the shader calls negative coarse values gaps) gets brighter.",
        },
        "current_amplitudes": {"fine": FINE_AMP, "mid": MID_AMP, "coarse": COARSE_AMP},
        "photos": photo_rows,
        "seeds": all_seeds,
        "candidate": recommend,
        "limitations": [
            "A photograph does not say whether a dark pixel is a hole in shadow or a longer path in ice. Ice transmission over 1 mm is reported; it is nearly one.",
            "The lab sky is spectrally flat. Cool pits in a photograph can be blue sky in a shadow. This tracer cannot paint that blue.",
            "The production continuum tail and the closure add a spatially smooth deep return. They are not a pore colour.",
            "Topographic luminance ignores refraction. Path-traced broad luminance includes it and is the appearance number.",
            "Slope prediction from the noise gradient ignores the belong-edge term.",
            "Two pack seeds and two film seeds. A Pearson r near 1 means the broad pattern is the same surface; near 0 means the spp is still the sampler.",
        ],
    });
    let summary_path = dir.join("summary.json");
    std::fs::write(&summary_path, serde_json::to_string_pretty(&summary).unwrap()).expect("summary");
    eprintln!("wrote {}", summary_path.display());
}

fn scene_floor_mm(tiles: usize, lz: f64) -> f64 {
    tiles as f64 * lz * 1e3
}

fn avg(xs: &[f64]) -> f64 {
    let v: Vec<f64> = xs.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn recommend_block(rows: &[&SeedStats], _belong_mean: f64, belong_rms: f64, cv_per_std: f64, tangent: f64, _fwd: f64) -> Value {
    if rows.is_empty() {
        return json!({"status": "no powder rows"});
    }
    let cv_pix = avg(&rows.iter().map(|r| r.cv_pixel).collect::<Vec<_>>());
    let cv_09 = avg(&rows.iter().map(|r| r.cv_09).collect::<Vec<_>>());
    let sf = avg(&rows.iter().map(|r| r.share_fine).collect::<Vec<_>>());
    let sm = avg(&rows.iter().map(|r| r.share_mid).collect::<Vec<_>>());
    let sc = avg(&rows.iter().map(|r| r.share_coarse).collect::<Vec<_>>());
    let spacing = avg(&rows.iter().map(|r| r.spacing).collect::<Vec<_>>());
    let pixel = avg(&rows.iter().map(|r| r.pixel).collect::<Vec<_>>());
    let (wf, wm, wc) = weights_at(spacing, pixel, pixel);
    let (wf09, wm09, wc09) = weights_at(spacing, 0.70e-3, 2.50e-3);
    let std_pix = response_std(FINE_AMP, MID_AMP, COARSE_AMP, wf, wm, wc, belong_rms, 1.0);
    let std_09 = response_std(FINE_AMP, MID_AMP, COARSE_AMP, wf09, wm09, wc09, belong_rms, 1.0);
    let slope_mid_pred = predicted_slope(MID_AMP, 3.0 * spacing, spacing, 0.00018, wm09, 1.0, belong_rms);
    let slope_coarse_pred = predicted_slope(COARSE_AMP, 8.0 * spacing, spacing, 0.00018, wc09, 1.0, 1.0);
    let sigma = if cv_per_std > 0.0 { cv_pix / cv_per_std } else { f64::NAN };
    // Candidate pre-filter amplitudes if the whole resolved broad CV is a three-octave packing response.
    let amp = |share: f64, belong: f64| if sigma.is_finite() && belong > 0.0 && share.is_finite() { sigma * share.max(0.0).sqrt() / belong } else { f64::NAN };
    let fine = amp(sf, belong_rms);
    let mid = amp(sm, belong_rms);
    let coarse = amp(sc, 1.0);
    json!({
        "averaged_over_seeds": rows.len(),
        "measured_cv_pixel": num(cv_pix),
        "measured_cv_09": num(cv_09),
        "variance_shares": {"fine": num(sf), "mid": num(sm), "coarse": num(sc)},
        "current_amplitudes_at_this_pack": {
            "spacing_mm": num(spacing * 1e3),
            "weights_pixel": {"fine": num(wf), "mid": num(wm), "coarse": num(wc)},
            "weights_09": {"fine": num(wf09), "mid": num(wm09), "coarse": num(wc09)},
            "predicted_response_std_pixel": num(std_pix),
            "predicted_response_std_09": num(std_09),
            "predicted_cv_pixel": num(std_pix * cv_per_std),
            "predicted_cv_09": num(std_09 * cv_per_std),
            "predicted_slope_rms_mid_at_09": num(slope_mid_pred),
            "predicted_slope_rms_coarse_at_09": num(slope_coarse_pred),
            "note": "Predicted CV is the linearised forward_shape gain times the response std. Predicted slope ignores the belong-edge term and uses weight at the 09 footprint.",
        },
        "if_response_carries_the_whole_pixel_cv": {
            "target_response_std": num(sigma),
            "fine_amp": num(fine),
            "mid_amp": num(mid),
            "coarse_amp": num(coarse),
            "uses": "std = CV / |d(forward_shape)/d(response)|, then split by noise-free band variance. Mid and fine are divided by sqrt(E[belong²]). This is an upper bound: it assigns grain curvature, caustics and pore shadow to the same scalar.",
        },
        "sign": {
            "tangent_dot": tangent,
            "clusters_are_positive_coarse_noise": true,
            "response_is_negative_packing": true,
            "gaps_get_the_positive_response": true,
            "positive_response_is_brighter_at_this_view": d_shape_positive(tangent),
            "measured_lit_crest_Y": num(avg(&rows.iter().map(|r| r.crest_y).collect::<Vec<_>>())),
            "measured_shadow_pore_Y": num(avg(&rows.iter().map(|r| r.pore_y).collect::<Vec<_>>())),
            "measured_lit_crest_B_over_R": num(avg(&rows.iter().map(|r| r.crest_br).collect::<Vec<_>>())),
            "measured_shadow_pore_B_over_R": num(avg(&rows.iter().map(|r| r.pore_br).collect::<Vec<_>>())),
            "seeds": rows.iter().map(|r| r.seed).collect::<Vec<_>>(),
        },
        "geometry_to_keep": {
            "plan_pore_fraction_gt_1r": num(avg(&rows.iter().map(|r| r.pore).collect::<Vec<_>>())),
            "shadowed_pore_fraction": num(avg(&rows.iter().map(|r| r.shadow_pore).collect::<Vec<_>>())),
            "slope_rms_unfiltered": num(avg(&rows.iter().map(|r| r.slope_raw).collect::<Vec<_>>())),
            "slope_rms_spacing_to_3": num(avg(&rows.iter().map(|r| r.slope_mid).collect::<Vec<_>>())),
            "slope_rms_3_to_8": num(avg(&rows.iter().map(|r| r.slope_coarse).collect::<Vec<_>>())),
            "topographic_cv": num(avg(&rows.iter().map(|r| r.topo_cv).collect::<Vec<_>>())),
            "film_pearson_r": num(avg(&rows.iter().map(|r| r.film_r).collect::<Vec<_>>())),
        }
    })
}

fn d_shape_positive(tangent: f64) -> bool {
    // d(shape)/d(response) = -(1-forward)*tangent. forward < 1, so the sign is the sign of -tangent.
    tangent < 0.0
}
