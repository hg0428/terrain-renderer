//! Questions 2 and 3: pixel radiance statistics against footprint. A flat patch is rendered with
//! square ground footprints at the finest size and block-averaged to larger footprints, so every
//! footprint sees the same samples. Reported radiance is the green channel.
use crate::camera::{self, Closure, Counts, Light};
use crate::common::{Args, Built, build, write_json};
use crate::rng::{Rng, par_chunks};
use glam::DVec3 as V3;
use serde_json::json;
use std::collections::HashSet;

pub struct Stack {
    pub m: usize,
    pub spp: usize,
    /// Per base pixel: sum and sum of squares of per-sample radiance, for spec, non-specular, total.
    pub s: [Vec<f64>; 3],
    pub q: [Vec<f64>; 3],
    pub counts: Counts,
    pub distinct_grains: usize,
    pub seconds: f64,
}

pub fn render_grid(b: &Built, l: &Light, cl: &Closure, nx: u32, nx_sun: u32, view: V3, m: usize, f0: f64, spp: usize, seed: u64) -> Stack {
    let t0 = std::time::Instant::now();
    let zt = b.medium.scene.ztop + 1e-6;
    let rows = par_chunks(m, 1, |j, _| {
        let mut s = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
        let mut q = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
        let mut counts = Counts::default();
        let mut seen = HashSet::new();
        for i in 0..m {
            let mut rng = Rng::new(seed, (j * m + i) as u64);
            for _ in 0..spp {
                let g = V3::new((i as f64 + rng.unit()) * f0, (j as f64 + rng.unit()) * f0, 0.0);
                let o = g + view * (zt / view.z);
                let Some(smp) = camera::sample(&b.medium, l, cl, nx, nx_sun, o, -view, &mut rng, &mut counts) else { continue };
                seen.insert(smp.grain);
                for (k, v) in [smp.spec.y, smp.ns.y, smp.spec.y + smp.ns.y].into_iter().enumerate() {
                    s[k][i] += v;
                    q[k][i] += v * v;
                }
            }
        }
        (s, q, counts, seen)
    });
    let mut st = Stack {
        m,
        spp,
        s: [Vec::with_capacity(m * m), Vec::with_capacity(m * m), Vec::with_capacity(m * m)],
        q: [Vec::with_capacity(m * m), Vec::with_capacity(m * m), Vec::with_capacity(m * m)],
        counts: Counts::default(),
        distinct_grains: 0,
        seconds: 0.0,
    };
    let mut all = HashSet::new();
    for (s, q, c, seen) in rows {
        for k in 0..3 {
            st.s[k].extend(&s[k]);
            st.q[k].extend(&q[k]);
        }
        for (a, b) in st.counts.by_depth.iter_mut().zip(c.by_depth) {
            *a += b;
        }
        st.counts.sun_hits += c.sun_hits;
        all.extend(seen);
    }
    st.distinct_grains = all.len();
    st.seconds = t0.elapsed().as_secs_f64();
    st
}

/// Mean, observed and sampler-corrected spread of block-averaged radiance.
#[derive(Clone, Copy, Default)]
pub struct Moments {
    pub mean: f64,
    pub cv_obs: f64,
    /// Share of the observed variance that is sampler noise.
    pub noise_share: f64,
    pub cv_scene: f64,
}

pub struct Blocks {
    pub b: usize,
    pub n: usize,
    pub moments: [Moments; 3],
    pub tot_means: Vec<f64>,
}

pub fn blocks(st: &Stack, b: usize) -> Blocks {
    let nb = st.m / b;
    let spp = st.spp as f64;
    let mut moments = [Moments::default(); 3];
    let mut tot_means = Vec::new();
    for k in 0..3 {
        let mut means = Vec::with_capacity(nb * nb);
        let mut mc = 0.0;
        for bj in 0..nb {
            for bi in 0..nb {
                let (mut sum, mut var) = (0.0, 0.0);
                for j in bj * b..(bj + 1) * b {
                    for i in bi * b..(bi + 1) * b {
                        let (s, q) = (st.s[k][j * st.m + i], st.q[k][j * st.m + i]);
                        sum += s / spp;
                        var += ((q - s * s / spp) / (spp - 1.0)).max(0.0) / spp;
                    }
                }
                let area = (b * b) as f64;
                means.push(sum / area);
                mc += var / (area * area);
            }
        }
        let n = means.len() as f64;
        let mu = means.iter().sum::<f64>() / n;
        let var_obs = means.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (n - 1.0);
        mc /= n;
        moments[k] = Moments {
            mean: mu,
            cv_obs: var_obs.sqrt() / mu,
            noise_share: if var_obs > 0.0 { (mc / var_obs).min(1.0) } else { 0.0 },
            cv_scene: (var_obs - mc).max(0.0).sqrt() / mu,
        };
        if k == 2 {
            tot_means = means;
        }
    }
    Blocks { b, n: nb * nb, moments, tot_means }
}

/// Least-squares slope of ln CV against ln N, and the median of CV sqrt(N).
fn fit(points: &[(f64, f64)]) -> serde_json::Value {
    let pts: Vec<_> = points.iter().filter(|p| p.1 > 0.0 && p.0 > 0.0).collect();
    if pts.len() < 3 {
        return json!(null);
    }
    let n = pts.len() as f64;
    let (sx, sy): (f64, f64) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0.ln(), a.1 + p.1.ln()));
    let (mx, my) = (sx / n, sy / n);
    let slope = pts.iter().map(|p| (p.0.ln() - mx) * (p.1.ln() - my)).sum::<f64>() / pts.iter().map(|p| (p.0.ln() - mx).powi(2)).sum::<f64>();
    let mut c: Vec<f64> = pts.iter().map(|p| p.1 * p.0.sqrt()).collect();
    c.sort_by(f64::total_cmp);
    json!({"slope": slope, "constant_median_cv_sqrt_n": c[c.len() / 2], "constant_min": c[0], "constant_max": c[c.len() - 1], "points": pts.len()})
}

pub struct Setup {
    pub light: Light,
    pub nx: u32,
    pub nx_sun: u32,
    pub m: usize,
    pub f0: f64,
    pub spp: usize,
    pub seed: u64,
}

pub fn setup(a: &Args, b: &Built, radius_deg: f64, default_nx_sun: usize) -> Setup {
    let f0 = a.f64("f0-mm", 0.02) * 1e-3;
    let m = (b.lxy / f0).round() as usize;
    Setup {
        light: Light::new(a.f64("sun-zen", 30.0), a.f64("sun-az", 0.0), radius_deg, a.f64("sky", 0.12)),
        nx: a.usize("nx", 16) as u32,
        nx_sun: a.usize("nx-sun", default_nx_sun) as u32,
        m,
        f0: b.lxy / m as f64,
        spp: a.usize("spp", 8),
        seed: a.usize("seed", 1) as u64 * 7919,
    }
}

pub fn view_dir(zen_deg: f64, az_deg: f64) -> V3 {
    let (z, a) = (zen_deg.to_radians(), az_deg.to_radians());
    V3::new(z.sin() * a.cos(), z.sin() * a.sin(), z.cos())
}

pub struct ViewRun {
    pub closure: Closure,
    pub stack: Stack,
    pub n_density_per_m2: f64,
    pub rows: Vec<Blocks>,
}

pub fn run_view(a: &Args, b: &Built, su: &Setup, view_zen: f64, view_az: f64) -> ViewRun {
    let view = view_dir(view_zen, view_az);
    let t0 = std::time::Instant::now();
    let cl = camera::calibrate(&b.medium, &su.light, view, su.nx, b.lxy, a.usize("pilot", 100_000), su.seed ^ 0xca11);
    eprintln!("  view {view_zen}: pilot {:.1}s, cut-path return sky {:?} broad {:?}", t0.elapsed().as_secs_f64(), cl.cut_sky, cl.cut_broad);
    let stack = render_grid(b, &su.light, &cl, su.nx, su.nx_sun, view, su.m, su.f0, su.spp, su.seed);
    let mut rows = Vec::new();
    let mut bs = 1;
    while su.m / bs >= 4 {
        rows.push(blocks(&stack, bs));
        bs *= 2;
    }
    ViewRun { closure: cl, n_density_per_m2: stack.distinct_grains as f64 / (b.lxy * b.lxy), stack, rows }
}

fn counts_json(c: &Counts) -> serde_json::Value {
    let t: u64 = c.by_depth.iter().sum();
    let names = ["1", "2", "3", "4", "5-8", "9+", "cut", "absorbed"];
    let mut o = serde_json::Map::new();
    for (n, v) in names.iter().zip(c.by_depth) {
        o.insert(n.to_string(), json!(v as f64 / t as f64));
    }
    o.insert("sun_disc_hits".into(), json!(c.sun_hits));
    o.into()
}

pub fn variance(a: &Args) {
    let b = build(a);
    let su = setup(a, &b, a.f64("sun-radius-deg", 0.265), 1);
    let mut report = Vec::new();
    println!("variance: {} grains, sun zenith {}, radius {} deg, nx {}, exact sun to {} events, spp {}, base footprint {:.4} mm, cell {:.1} mm", b.info.shape, a.f64("sun-zen", 30.0), a.f64("sun-radius-deg", 0.265), su.nx, su.nx_sun, su.spp, su.f0 * 1e3, b.lxy * 1e3);
    for z in a.list("view-zen", &[0.0, 60.0, 80.0]) {
        let r = run_view(a, &b, &su, z, a.f64("view-az", 90.0));
        println!("\nview zenith {z}: {:.0} visible grains per m^2 of ground ({:.1} per mm^2), mean radiance spec {:.4} non-spec {:.4}, render {:.0}s", r.n_density_per_m2, r.n_density_per_m2 * 1e-6, r.rows[0].moments[0].mean, r.rows[0].moments[1].mean, r.stack.seconds);
        println!("{:>9} {:>9} {:>7} | non-specular: {:>8} {:>7} {:>8} {:>8} | {:>8} {:>8}", "F mm", "grains N", "blocks", "CV obs", "noise", "CV", "CV sqrtN", "CV spec", "CV total");
        let mut fit_ns = Vec::new();
        let mut fit_tot = Vec::new();
        let mut rows = Vec::new();
        for bl in &r.rows {
            let f = bl.b as f64 * su.f0;
            let n = r.n_density_per_m2 * f * f;
            let (s, ns, tot) = (bl.moments[0], bl.moments[1], bl.moments[2]);
            println!("{:>9.4} {:>9.2} {:>7} | {:>22.4} {:>7.2} {:>8.4} {:>8.3} | {:>8.3} {:>8.4}", f * 1e3, n, bl.n, ns.cv_obs, ns.noise_share, ns.cv_scene, ns.cv_scene * n.sqrt(), s.cv_scene, tot.cv_scene);
            if bl.n >= 16 && ns.noise_share < 0.5 {
                fit_ns.push((n, ns.cv_scene));
                fit_tot.push((n, tot.cv_scene));
            }
            let m = |x: &Moments| json!({"mean": x.mean, "cv_obs": x.cv_obs, "noise_share": x.noise_share, "cv": x.cv_scene});
            rows.push(json!({"footprint_mm": f * 1e3, "grains_per_footprint": n, "blocks": bl.n, "specular": m(&s), "non_specular": m(&ns), "total": m(&tot)}));
        }
        let (f_ns, f_tot) = (fit(&fit_ns), fit(&fit_tot));
        println!("  fit over rows with >= 16 blocks and noise share < 0.5: non-specular {f_ns}; total {f_tot}");
        report.push(json!({"view_zenith": z, "visible_grains_per_m2": r.n_density_per_m2, "closure": r.closure, "path_end_fractions": counts_json(&r.stack.counts), "fit_non_specular": f_ns, "fit_total": f_tot, "rows": rows, "render_seconds": r.stack.seconds}));
    }
    write_json(a, &format!("variance-{}.json", b.info.shape), &json!({"pack": b.info, "nx": su.nx, "spp": su.spp, "base_footprint_mm": su.f0 * 1e3, "views": report}));
}

pub fn glints(a: &Args) {
    let b = build(a);
    let mut report = Vec::new();
    let radii = a.list("sun-radius-deg", &[0.265]);
    let (sun_zen, view_az) = (a.f64("sun-zen", 30.0), a.f64("view-az", 90.0));
    let mut cases: Vec<(f64, f64, f64)> = Vec::new(); // sun zenith, view zenith, view azimuth
    if a.f64("halo", 0.0) > 0.0 {
        cases.push((79.0, 79.0, 180.0));
    }
    for z in a.list("view-zen", &[0.0, 60.0, 80.0]) {
        cases.push((sun_zen, z, view_az));
    }
    for &rad in &radii {
        for &(sz, vz, va) in &cases {
            let su = setup(a, &b, rad, 3);
            let su = Setup { light: Light::new(sz, a.f64("sun-az", 0.0), rad, a.f64("sky", 0.12)), ..su };
            let r = run_view(a, &b, &su, vz, va);
            let sep = (su.light.s.dot(view_dir(vz, va))).clamp(-1.0, 1.0).acos().to_degrees();
            println!("\nsun radius {rad} deg, sun zenith {sz}, view zenith {vz} azimuth {va} (view-sun angle {sep:.1} deg): mean radiance {:.4}", r.rows[0].moments[2].mean);
            println!("{:>9} {:>9} {:>9} {:>9} {:>9} {:>9}", "F mm", "grains N", ">5x", ">20x", ">100x", "max/mean");
            let mut rows = Vec::new();
            for bl in &r.rows {
                let f = bl.b as f64 * su.f0;
                let mu = r.rows[0].moments[2].mean;
                let frac = |k: f64| bl.tot_means.iter().filter(|&&x| x > k * mu).count() as f64 / bl.n as f64;
                let mx = bl.tot_means.iter().cloned().fold(0.0, f64::max) / mu;
                let n = r.n_density_per_m2 * f * f;
                println!("{:>9.4} {:>9.2} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2}", f * 1e3, n, frac(5.0), frac(20.0), frac(100.0), mx);
                // Brightness distribution: pixels above 2^k times the mean, k = 0..10.
                let hist: Vec<f64> = (0..=10).map(|k| frac(2f64.powi(k))).collect();
                rows.push(json!({"footprint_mm": f * 1e3, "pixels": bl.n, "grains_per_footprint": n, "fraction_above_5x": frac(5.0), "fraction_above_20x": frac(20.0), "fraction_above_100x": frac(100.0), "max_over_mean": mx, "fraction_above_2_pow_k_times_mean": hist}));
            }
            let probe = crate::isolated::glint_probe(&b.spec, a.usize("probe-grains", 2_000_000), view_dir(vz, va), su.light.s, su.light.cos_r, su.nx_sun.max(1) as usize, a.usize("probe-rays", 50), 31);
            println!("  isolated-grain glint probe ({} rays): sun-glinting share of grain projected area by interface events 1..{}: {:?}; hit counts {:?}", probe.rays, su.nx_sun.max(1), probe.area_fraction_by_events, probe.hits_by_events);
            println!("  exact sun-disc hits among {} camera paths: {} ({:.1}% of paths cut at nx)", r.stack.m * r.stack.m * r.stack.spp * 2, r.stack.counts.sun_hits, 100.0 * r.stack.counts.by_depth[6] as f64 / r.stack.counts.by_depth.iter().sum::<u64>() as f64);
            report.push(json!({"sun_radius_deg": rad, "sun_zenith": sz, "view_zenith": vz, "view_azimuth": va, "view_sun_angle_deg": sep, "mean_radiance": r.rows[0].moments[2].mean, "sun_disc_hits": r.stack.counts.sun_hits, "isolated_grain_glint_probe": probe, "path_end_fractions": counts_json(&r.stack.counts), "rows": rows}));
        }
    }
    write_json(a, &format!("glints-{}.json", b.info.shape), &json!({"pack": b.info, "cases": report}));
}
