//! Fits linearly transformed cosines (Heitz, Dupuy, Hill and Neubelt 2016, "Real-Time Polygonal-Light
//! Shading with Linearly Transformed Cosines") to the renderer's GGX specular lobe, and writes the
//! table `lighting` reads for rectangle lights (`crates/lighting/src/ltc_ggx.bin`).
//!
//! Question: can one 32×32 table of 3-parameter transforms stand in for the GGX lobe when a
//! rectangle light is integrated over it, so every specular layer of a material (base, coat, snow
//! interfaces) gets area light from one polygon integral (foundations §6)?
//!
//! Fit, not copy: this tool derives the table from the renderer's own lobe (GGX normal distribution,
//! height-correlated Smith G2, Fresnel 1: the shape of `layered_dielectric`, whose magnitude the
//! lighting side takes from `layered_indirect`), so no published table or its licence is involved.
//! The method is the paper's: for each (view angle, roughness) find M = [[m11, 0, m13], [0, m22, 0],
//! [0, 0, 1]] so the density D(l) = D_o(M⁻¹l / |M⁻¹l|) |det M⁻¹| / |M⁻¹ l|³ (D_o the clamped cosine over π)
//! matches the lobe's normalised BRDF × cosine in L2, by Nelder–Mead from the neighbouring cell's
//! solution. The table holds the inverse, [[a, 0, b], [0, c, 0], [0, 0, 1]], as (a, b, c, 0).
//!
//! Layout: 32 rows by 32 columns of vec4f (f32, little-endian). Row r is roughness α = max((r/31)², α_min),
//! column k is cos θ_v = max(1 − (k/31)², 0.05). α_min = 4e-4 (perceptual roughness 0.02): sharper lobes
//! than that read the first row. Grazing views below cos 0.05 read the last column.
//!
//! Answer, written when run: see the printed summary (worst relative L2 error per roughness band).
//! Usage: `cargo run --release -p ltc-fit -- crates/lighting/src/ltc_ggx.bin`
//!
//! Second question (2026-12-14): how well does the committed table integrate the lobe over a rectangle?
//! `ltc-fit --check crates/lighting/src/ltc_ggx.bin` compares the lobe's covered mass with the table's
//! over a family of rectangles around the mirror direction and over the conformance scene (a 2 × 1 m
//! rectangle, a plane seen from 10 m, alpha 0.04). Answer: mean relative error 3.9 % over 773 rectangles
//! (worst 86 % at alpha 0.01, cos θ_v 0.1; under 4 % worst for cos θ_v ≥ 0.7 and alpha ≤ 0.1), and 0.54 % in
//! the scene's image sum. The table is not what put the raster's highlight 6 % above Mitsuba; the
//! directional-albedo fit was (`crates/shaders/README.md`). Weak region: grazing views at low roughness.

use std::f64::consts::PI;

const SIZE: usize = 32;
const ALPHA_MIN: f64 = 4e-4;
const COS_MIN: f64 = 0.05;

/// The column coordinate of a view cosine: t = (1 − cos^(1/3)) / (1 − COS_MIN^(1/3)), 0 at normal incidence
/// and 1 at COS_MIN. The cube root packs the columns toward grazing, where a lobe's shape changes fastest
/// (nodes 0.008 apart in cos at the grazing end, 0.09 at the normal; 1 − cos was 0.06 apart at grazing).
fn column_of(cos_v: f64) -> f64 {
    (1.0 - cos_v.clamp(COS_MIN, 1.0).cbrt()) / (1.0 - COS_MIN.cbrt())
}

fn cos_of_column(t: f64) -> f64 {
    (1.0 - t * (1.0 - COS_MIN.cbrt())).powi(3)
}
/// Samples per strategy (GGX half-vector and cosine) in the L2 integral.
const SAMPLES: usize = 2048;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn hammersley(i: usize, n: usize) -> (f64, f64) {
    let mut bits = i as u32;
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    ((i as f64 + 0.5) / n as f64, bits as f64 * 2.328_306_436_538_696_3e-10)
}

/// GGX normal distribution at half vector `h` (z up), isotropic, α.
fn ggx_d(h: V3, a: f64) -> f64 {
    let a2 = a * a;
    let d = h[2] * h[2] * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

/// Height-correlated Smith G2, the form `layered_smith_g2` uses.
fn smith_g2(l: V3, v: V3, a: f64) -> f64 {
    let a2 = a * a;
    let (nl, nv) = (l[2], v[2]);
    let ll = (nl * nl + a2 * (1.0 - nl * nl)).sqrt();
    let lv = (nv * nv + a2 * (1.0 - nv * nv)).sqrt();
    2.0 * nl * nv / (ll * nv + lv * nl)
}

/// The lobe: BRDF × cos θ_l with Fresnel 1, f·cos = D G2 / (4 n·v).
fn lobe(l: V3, v: V3, a: f64) -> f64 {
    if l[2] <= 0.0 {
        return 0.0;
    }
    let h = norm([l[0] + v[0], l[1] + v[1], l[2] + v[2]]);
    ggx_d(h, a) * smith_g2(l, v, a) / (4.0 * v[2])
}

struct Cell {
    /// The lobe's hemispherical integral (its albedo with Fresnel 1), which `samples`' target divides out.
    albedo: f64,
    /// Sample directions with their mixture pdf and the normalised target density there.
    samples: Vec<(V3, f64, f64)>,
    /// The largest target density: the scale of the error's weight.
    peak: f64,
}

impl Cell {
    fn new(v: V3, a: f64) -> Cell {
        // Strategy 1: GGX half vectors (pdf D cos θ_h, reflected pdf / (4 v·h)). Strategy 2: cosine.
        let mut dirs = Vec::with_capacity(2 * SAMPLES);
        for i in 0..SAMPLES {
            let (u1, u2) = hammersley(i, SAMPLES);
            let cos_h = ((1.0 - u1) / (1.0 + (a * a - 1.0) * u1)).sqrt();
            let sin_h = (1.0 - cos_h * cos_h).max(0.0).sqrt();
            let phi = 2.0 * PI * u2;
            let h = [sin_h * phi.cos(), sin_h * phi.sin(), cos_h];
            let vh = dot(v, h);
            let l = [2.0 * vh * h[0] - v[0], 2.0 * vh * h[1] - v[1], 2.0 * vh * h[2] - v[2]];
            dirs.push(l);
            let (u1, u2) = hammersley(i, SAMPLES);
            let r = u1.sqrt();
            let phi = 2.0 * PI * u2;
            dirs.push([r * phi.cos(), r * phi.sin(), (1.0 - u1).sqrt()]);
        }
        let pdf_mix = |l: V3| -> f64 {
            let h = norm([l[0] + v[0], l[1] + v[1], l[2] + v[2]]);
            let pdf_ggx = ggx_d(h, a) * h[2] / (4.0 * dot(v, h).max(1e-9));
            0.5 * pdf_ggx + 0.5 * l[2].max(0.0) / PI
        };
        // Albedo by the same mixture.
        let mut albedo = 0.0;
        let mut kept = Vec::new();
        for l in &dirs {
            if l[2] <= 0.0 {
                continue;
            }
            let p = pdf_mix(*l);
            albedo += lobe(*l, v, a) / p;
            kept.push((*l, p));
        }
        albedo /= dirs.len() as f64;
        let samples: Vec<(V3, f64, f64)> = kept.into_iter().map(|(l, p)| (l, p * dirs.len() as f64, lobe(l, v, a) / albedo)).collect();
        let peak = samples.iter().map(|s| s.2).fold(0.0, f64::max);
        Cell { albedo, samples, peak }
    }

    /// The error's weight at target density `t`: 1 / (t + EPS × peak), so the lobe's shoulders and tail, where a
    /// rectangle's mass is decided once it no longer covers the peak, count as much as the peak does.
    fn weight(&self, t: f64) -> f64 {
        let eps: f64 = std::env::var("LTC_EPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0e9);
        if eps > 1e8 { return 1.0; }
        1.0 / (t + eps * self.peak)
    }

    /// ∫ (D_ltc − target)² over the hemisphere, with the table's (a, b, c, d) = (ln a, b, ln c, d).
    fn error(&self, p: [f64; 4]) -> f64 {
        let (a, b, c, d) = (p[0].exp(), p[1], p[2].exp(), p[3]);
        let det = c * (a - b * d);
        if !(det > 1e-12) {
            return f64::INFINITY;
        }
        let mut sum = 0.0;
        for (l, pdf, target) in &self.samples {
            let w = [a * l[0] + b * l[2], c * l[1], d * l[0] + l[2]];
            let len2 = dot(w, w);
            let len = len2.sqrt();
            let cos_o = w[2] / len;
            let dens = cos_o.max(0.0) / PI * det / (len2 * len);
            sum += (dens - target) * (dens - target) * self.weight(*target) * (self.samples.len() as f64 / pdf);
        }
        sum / self.samples.len() as f64
    }

    /// The integral of the target squared, to turn the error into a relative one.
    fn target_energy(&self) -> f64 {
        let n = self.samples.len() as f64;
        self.samples.iter().map(|(_, pdf, t)| t * t * self.weight(*t) * (n / pdf)).sum::<f64>() / n
    }
}

/// Nelder–Mead on four parameters.
fn minimise(f: &dyn Fn([f64; 4]) -> f64, start: [f64; 4], step: f64) -> ([f64; 4], f64) {
    const N: usize = 4;
    let mut s: Vec<([f64; N], f64)> = vec![(start, f(start))];
    for i in 0..N {
        let mut p = start;
        p[i] += step;
        s.push((p, f(p)));
    }
    for _ in 0..1200 {
        s.sort_by(|x, y| x.1.total_cmp(&y.1));
        if (s[N].1 - s[0].1).abs() <= 1e-10 * (s[0].1.abs() + 1e-12) {
            break;
        }
        let centroid: [f64; N] = std::array::from_fn(|k| (0..N).map(|i| s[i].0[k]).sum::<f64>() / N as f64);
        let along = |t: f64| -> [f64; N] { std::array::from_fn(|k| centroid[k] + t * (s[N].0[k] - centroid[k])) };
        let reflected = along(-1.0);
        let fr = f(reflected);
        if fr < s[0].1 {
            let expanded = along(-2.0);
            let fe = f(expanded);
            s[N] = if fe < fr { (expanded, fe) } else { (reflected, fr) };
        } else if fr < s[N - 1].1 {
            s[N] = (reflected, fr);
        } else {
            let contracted = if fr < s[N].1 { along(-0.5) } else { along(0.5) };
            let fc = f(contracted);
            if fc < s[N].1.min(fr) {
                s[N] = (contracted, fc);
            } else {
                let best = s[0].0;
                for item in s.iter_mut().skip(1) {
                    let p: [f64; N] = std::array::from_fn(|k| best[k] + 0.5 * (item.0[k] - best[k]));
                    *item = (p, f(p));
                }
            }
        }
    }
    s.sort_by(|x, y| x.1.total_cmp(&y.1));
    s[0]
}

/// Fits one cell. Starts: the neighbour's solution, and the closed-form guess that puts the lobe's
/// centre on the reflection direction (b = a tan θ_v) with a width of about 2α; each is refined by
/// Nelder–Mead at shrinking steps and the best result wins. A sharp lobe offers no gradient to an
/// optimiser started off its peak, which is why the guess is needed.
fn fit_cell(cell: &Cell, alpha: f64, cos_v: f64, neighbour: [f64; 4]) -> ([f64; 4], f64) {
    let tan_v = (1.0 - cos_v * cos_v).sqrt() / cos_v;
    let mut starts = vec![neighbour];
    for scale in [0.25, 0.5, 1.0, 2.0] {
        let a = scale / (2.0 * alpha).min(1.0e9);
        let a = a.max(0.05);
        starts.push([a.ln(), a * tan_v, (a * cos_v.max(0.2)).max(0.05).ln(), 0.0]);
    }
    let f = |p: [f64; 4]| cell.error(p);
    let mut best = ([0.0; 4], f64::INFINITY);
    for start in starts {
        let mut r = minimise(&f, start, 0.4);
        for step in [0.1, 0.03, 0.01] {
            let again = minimise(&f, r.0, step);
            if again.1 < r.1 {
                r = again;
            }
        }
        if r.1 < best.1 {
            best = r;
        }
    }
    best
}

fn main() {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("--check") {
        let path = args.next().expect("usage: ltc-fit --check <table .bin>");
        check(&path);
        return;
    }
    let out = first.unwrap_or_else(|| {
        eprintln!("usage: ltc-fit <output .bin> | ltc-fit --check <table .bin>");
        std::process::exit(2)
    });
    let mut table = vec![[0f32; 4]; SIZE * SIZE];
    let mut relative = vec![0f64; SIZE * SIZE];
    // Rows from the roughest down, so each fit has a neighbour that worked to start from.
    let mut row_start = [0.0, 0.0, 0.0, 0.0]; // ln a, b, ln c, d: the identity is a cosine
    for row in (0..SIZE).rev() {
        let alpha = ((row as f64 / (SIZE - 1) as f64).powi(2)).max(ALPHA_MIN);
        let mut start = row_start;
        for col in 0..SIZE {
            let t = col as f64 / (SIZE - 1) as f64;
            let cos_v = cos_of_column(t);
            let v = [(1.0 - cos_v * cos_v).sqrt(), 0.0, cos_v];
            let cell = Cell::new(v, alpha);
            let (best, err) = fit_cell(&cell, alpha, cos_v, start);
            relative[row * SIZE + col] = (err / cell.target_energy()).sqrt();
            table[row * SIZE + col] = encode(best[0].exp(), best[1], best[2].exp(), best[3], cos_v);
            start = best;
            if col == 0 {
                row_start = best;
            }
        }
        let worst = (0..SIZE).map(|c| relative[row * SIZE + c]).fold(0.0, f64::max);
        let mean = (0..SIZE).map(|c| relative[row * SIZE + c]).sum::<f64>() / SIZE as f64;
        eprintln!("row {row:2} α = {alpha:.5}: relative L2 error mean {mean:.3}, worst {worst:.3} (col {})", (0..SIZE).max_by(|a, b| relative[row * SIZE + a].total_cmp(&relative[row * SIZE + b])).unwrap());
    }
    let bytes: Vec<u8> = table.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&out, bytes).expect("write the table");
    let mean = relative.iter().sum::<f64>() / relative.len() as f64;
    let worst = relative.iter().cloned().fold(0.0, f64::max);
    eprintln!("wrote {out}: mean relative L2 error {mean:.3}, worst {worst:.3}");
}

/// Table entries are stored as (ln a, δ, ln c, d) and interpolated in that form. a and c scale as
/// 1 / α, so linear interpolation of a itself is far off between the sharp rows, while ln a is nearly
/// linear in ln α. The lobe's mean direction makes the angle θ_c = atan(b / a) with the normal, within
/// a few widths of the view's mirror angle θ_v; the table keeps δ = θ_c − θ_v, which is smooth, because
/// interpolating θ_c (or b / a = tan θ_c) across cells of a few degrees moves a lobe a few widths wide
/// off its place. A lookup adds its own exact θ_v back.
fn encode(a: f64, b: f64, c: f64, d: f64, cos_v: f64) -> [f32; 4] {
    let theta_v = cos_v.clamp(0.0, 1.0).acos();
    [a.ln() as f32, ((b / a).atan() - theta_v) as f32, c.ln() as f32, d as f32]
}

/// The inverse of `encode` at the view's own `cos_v`.
fn decode(e: [f64; 4], cos_v: f64) -> [f64; 4] {
    let a = e[0].exp();
    let theta_v = cos_v.clamp(0.0, 1.0).acos();
    [a, a * (theta_v + e[1]).tan(), e[2].exp(), e[3]]
}

// ---- Checking a table ------------------------------------------------------------------------

/// The table entry the shader reads at (α, cos θ_v): bilinear in √α and √(1 − cos θ_v) over the
/// `SIZE`² vec4 table, exactly `ltc_inverse` in `lights.wesl`, as (a, b, c, d).
fn table_at(table: &[[f32; 4]], alpha: f64, cos_v: f64) -> [f64; 4] {
    let last = (SIZE - 1) as f64;
    let u = alpha.clamp(0.0, 1.0).sqrt() * last;
    let t = column_of(cos_v) * last;
    let (row, col) = ((u as usize).min(SIZE - 2), (t as usize).min(SIZE - 2));
    interpolate(table, row, col, t - col as f64, u - row as f64, cos_v)
}

fn interpolate(table: &[[f32; 4]], row: usize, col: usize, fx: f64, fy: f64, cos_v: f64) -> [f64; 4] {
    let e = |r: usize, c: usize, k: usize| table[r * SIZE + c][k] as f64;
    let m: [f64; 4] = std::array::from_fn(|k| {
        let a = e(row, col, k) * (1.0 - fx) + e(row, col + 1, k) * fx;
        let b = e(row + 1, col, k) * (1.0 - fx) + e(row + 1, col + 1, k) * fx;
        a * (1.0 - fy) + b * fy
    });
    decode(m, cos_v)
}

/// A rectangle's mass of two densities over the directions it subtends from the origin: the lobe
/// (normalised by its albedo) and the fitted cosine, each integrated on an `n` × `n` midpoint grid
/// of the rectangle's area, converted to solid angle. `centre`, `x` and `y` (the half-extent
/// vectors) are in the lobe's frame (z the normal, the view in the xz plane).
fn rectangle_mass(cell: &Cell, v: V3, a: f64, p: [f64; 4], centre: V3, x: V3, y: V3, n: usize) -> (f64, f64) {
    let normal = {
        let c = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        norm(c)
    };
    let area = 4.0 * (dot(x, x) * dot(y, y) - dot(x, y).powi(2)).sqrt();
    let (mut lobe_mass, mut ltc_mass) = (0.0, 0.0);
    for i in 0..n {
        for j in 0..n {
            let (s, t) = (2.0 * (i as f64 + 0.5) / n as f64 - 1.0, 2.0 * (j as f64 + 0.5) / n as f64 - 1.0);
            let q = [centre[0] + s * x[0] + t * y[0], centre[1] + s * x[1] + t * y[1], centre[2] + s * x[2] + t * y[2]];
            let d2 = dot(q, q);
            let l = norm(q);
            let weight = (dot(normal, l)).abs() * area / (d2 * (n * n) as f64);
            if l[2] <= 0.0 {
                continue;
            }
            lobe_mass += lobe(l, v, a) / cell.albedo * weight;
            let w = [p[0] * l[0] + p[1] * l[2], p[2] * l[1], p[3] * l[0] + l[2]];
            let len2 = dot(w, w);
            let len = len2.sqrt();
            ltc_mass += (w[2] / len).max(0.0) / PI * (p[2] * (p[0] - p[1] * p[3])) / (len2 * len) * weight;
        }
    }
    (lobe_mass, ltc_mass)
}

/// The rectangle family `check` uses at one (α, cos θ_v) with fitted parameters `params`: sizes and
/// offsets in lobe widths around the mirror direction. Returns (sum of relative errors, count with
/// lobe mass above 2 %, worst relative error, worst absolute error).
fn rectangle_family(alpha: f64, cos_v: f64, params: [f64; 4]) -> (f64, usize, f64, f64) {
    let v = [(1.0f64 - cos_v * cos_v).max(0.0).sqrt(), 0.0, cos_v];
    let cell = Cell::new(v, alpha);
    // The mirror direction and a frame perpendicular to it.
    let r = [-v[0], 0.0, v[2]];
    let ex = norm([r[2], 0.0, -r[0]]);
    let ey = [0.0, 1.0, 0.0];
    let (mut sum, mut n, mut worst, mut worst_abs) = (0.0, 0usize, 0.0f64, 0.0f64);
    for size in [0.5, 1.0, 2.0, 4.0] {
        for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.5), (2.0, 2.0), (-1.5, 0.5)] {
            // Half-extents tan-ish in lobe-width units, capped so the plane stays in front.
            let w = (size * alpha.max(0.02)).min(1.5);
            let off = (dx * alpha.max(0.02)).clamp(-2.0, 2.0);
            let offy = (dy * alpha.max(0.02)).clamp(-2.0, 2.0);
            let centre = [r[0] + ex[0] * off + ey[0] * offy, r[1] + ex[1] * off + ey[1] * offy, r[2] + ex[2] * off + ey[2] * offy];
            let x = [ex[0] * w, ex[1] * w, ex[2] * w];
            let y = [ey[0] * w, ey[1] * w, ey[2] * w];
            let (m_lobe, m_ltc) = rectangle_mass(&cell, v, alpha, params, centre, x, y, 384);
            worst_abs = worst_abs.max((m_ltc - m_lobe).abs());
            if m_lobe > 0.02 {
                let rel = (m_ltc / m_lobe - 1.0).abs();
                sum += rel;
                n += 1;
                worst = worst.max(rel);
            }
        }
    }
    (sum, n, worst, worst_abs)
}

/// Answers: how well does the table integrate the lobe over a rectangle? Reports the relative
/// error of the covered lobe mass over a family of rectangles (sizes and offsets in units of the
/// lobe's width, around the mirror direction), per roughness and view angle, and the rectangle
/// of the conformance scenes (2 × 1 m at 1.5 m, seen from 10 m) at the roughness the cross-check used.
fn check(path: &str) {
    let bytes = std::fs::read(path).expect("read the table");
    let table: Vec<[f32; 4]> = bytes.chunks_exact(16).map(|c| std::array::from_fn(|k| f32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap()))).collect();
    assert_eq!(table.len(), SIZE * SIZE);
    println!("alpha  cos_v   rectangles   mean rel err   worst rel err (lobe mass above 2% only)   worst abs err   | at the nearest table node, no interpolation: mean   worst");
    let (mut all_mean, mut all_n, mut all_worst) = (0.0, 0usize, 0.0f64);
    let (mut node_mean, mut node_n, mut node_worst) = (0.0, 0usize, 0.0f64);
    for alpha in [0.01, 0.04, 0.1, 0.25, 0.5, 1.0] {
        for cos_v in [1.0, 0.9, 0.7, 0.5, 0.3, 0.1] {
            let (sum, n, worst, worst_abs) = rectangle_family(alpha, cos_v, table_at(&table, alpha, cos_v));
            // The same family at the table node nearest this (alpha, cos_v): the fit itself, with no
            // interpolation between cells.
            let last = (SIZE - 1) as f64;
            let row = (alpha.sqrt() * last).round() as usize;
            let col = (column_of(cos_v) * last).round() as usize;
            let (alpha_n, cos_n) = (((row as f64 / last).powi(2)).max(ALPHA_MIN), cos_of_column(col as f64 / last));
            let e = table[row * SIZE + col];
            let (nsum, nn, nworst, _) = rectangle_family(alpha_n, cos_n, decode(std::array::from_fn(|k| e[k] as f64), cos_n));
            all_mean += sum;
            all_n += n;
            all_worst = all_worst.max(worst);
            node_mean += nsum;
            node_n += nn;
            node_worst = node_worst.max(nworst);
            println!("{alpha:5.2}  {cos_v:4.1}  {n:5}   {:8.4}   {worst:8.4}   {worst_abs:8.4}   | node (alpha {alpha_n:.4}, cos {cos_n:.3}): {:8.4}   {nworst:8.4}", sum / n.max(1) as f64, nsum / nn.max(1) as f64);
        }
    }
    println!("all: mean relative error {:.4}, worst {all_worst:.4} over {all_n} rectangles; at nodes mean {:.4}, worst {node_worst:.4}", all_mean / all_n as f64, node_mean / node_n as f64);
    scene_check(&table, 0.04);
}

/// The conformance scenes' geometry: a 2 × 1 m rectangle facing down at z = 1.5, a plane at z = 0
/// seen by a camera 10 m above it (128 × 128 pixels, vertical field of view 1 rad). Per pixel the
/// lobe's covered mass exactly and through the table; the image totals and the worst pixel.
fn scene_check(table: &[[f32; 4]], alpha: f64) {
    let (w, h) = (128usize, 128usize);
    let tan_half = 0.5f64.tan();
    let (mut sum_true, mut sum_ltc, mut worst) = (0.0, 0.0, 0.0f64);
    for py in 0..h {
        for px in 0..w {
            let ndc = [(px as f64 + 0.5) / w as f64 * 2.0 - 1.0, 1.0 - (py as f64 + 0.5) / h as f64 * 2.0];
            let d = norm([ndc[0] * tan_half, ndc[1] * tan_half, -1.0]);
            let t = 10.0 / -d[2];
            let point = [d[0] * t, d[1] * t, 0.0];
            let to_cam = norm([-point[0], -point[1], 10.0]);
            let cos_v = to_cam[2];
            // The shader's frame: first axis along the view's tangential part, z the normal.
            let tangent = [to_cam[0], to_cam[1], 0.0];
            let tl = dot(tangent, tangent).sqrt();
            let e1 = if tl > 1e-4 { [tangent[0] / tl, tangent[1] / tl, 0.0] } else { [1.0, 0.0, 0.0] };
            let e2 = [-e1[1], e1[0], 0.0];
            let to_frame = |q: V3| [dot(q, e1), dot(q, e2), q[2]];
            let v = [(1.0 - cos_v * cos_v).max(0.0).sqrt(), 0.0, cos_v];
            let centre = to_frame([-point[0], -point[1], 1.5]);
            let x = to_frame([1.0, 0.0, 0.0]);
            let y = to_frame([0.0, 1.0, 0.0]);
            // Skip pixels whose lobe is far from the rectangle: no mass either way.
            let cell = Cell::new(v, alpha);
            let params = table_at(table, alpha, cos_v);
            let (m_lobe, m_ltc) = rectangle_mass(&cell, v, alpha, params, centre, x, y, 160);
            sum_true += m_lobe;
            sum_ltc += m_ltc;
            if m_lobe > 0.05 {
                worst = worst.max((m_ltc / m_lobe - 1.0).abs());
            }
        }
    }
    println!("scene (alpha {alpha}): sum of covered lobe mass exact {sum_true:.3}, table {sum_ltc:.3} ({:+.2}%); worst pixel above 5% mass {worst:.3}", 100.0 * (sum_ltc / sum_true - 1.0));
}
