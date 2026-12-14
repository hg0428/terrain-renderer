//! Question 1: lateral transport. Radii that contain 50, 90 and 99 percent of the reflected
//! energy for a narrow beam, per channel, explicit grains against the matched continuum.
use crate::common::{Args, build, write_json};
use crate::photons::{self, Batch, Incidence, Rec};
use crate::rng::Rng;
use glam::DVec3 as V3;
use serde_json::json;

const LEVELS: [f64; 3] = [0.5, 0.9, 0.99];

/// Weighted quantiles of lateral distance, for the photons with `counts[i]` copies each.
fn quantiles(order: &[(f64, V3)], counts: Option<&[u32]>, ch: usize) -> [f64; 3] {
    let total: f64 = order.iter().enumerate().map(|(i, (_, w))| w[ch] * counts.map_or(1.0, |c| c[i] as f64)).sum();
    let mut out = [f64::NAN; 3];
    let (mut cum, mut k) = (0.0, 0);
    for (i, (r, w)) in order.iter().enumerate() {
        cum += w[ch] * counts.map_or(1.0, |c| c[i] as f64);
        while k < 3 && cum >= LEVELS[k] * total {
            out[k] = *r;
            k += 1;
        }
    }
    out
}

fn radii(recs: &[Rec], keep: impl Fn(&Rec) -> bool, seed: u64) -> serde_json::Value {
    let mut order: Vec<(f64, V3)> = recs.iter().filter(|r| keep(r)).map(|r| (r.rel.truncate().length(), r.w)).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = order.len();
    let mut rng = Rng::new(seed, 77);
    let boots = 100;
    let mut samples = vec![[[0.0; 3]; 3]; boots];
    let mut counts = vec![0u32; n];
    for s in samples.iter_mut() {
        counts.iter_mut().for_each(|c| *c = 0);
        for _ in 0..n {
            counts[(rng.unit() * n as f64) as usize % n] += 1;
        }
        for ch in 0..3 {
            s[ch] = quantiles(&order, Some(&counts), ch);
        }
    }
    let mut out = serde_json::Map::new();
    for (ci, name) in ["R", "G", "B"].iter().enumerate() {
        let q = quantiles(&order, None, ci);
        let sd: Vec<f64> = (0..3)
            .map(|k| {
                let m = samples.iter().map(|s| s[ci][k]).sum::<f64>() / boots as f64;
                (samples.iter().map(|s| (s[ci][k] - m).powi(2)).sum::<f64>() / (boots - 1) as f64).sqrt()
            })
            .collect();
        out.insert(name.to_string(), json!({"r50_mm": q[0] * 1e3, "r90_mm": q[1] * 1e3, "r99_mm": q[2] * 1e3, "sd_mm": sd.iter().map(|x| x * 1e3).collect::<Vec<_>>()}));
    }
    out.into()
}

fn energy(b: &Batch, keep: impl Fn(&Rec) -> bool) -> f64 {
    b.recs.iter().filter(|r| keep(r)).map(|r| r.w.y).sum::<f64>() / b.launched as f64
}

pub fn run(a: &Args) {
    let built = build(a);
    let n = a.usize("photons", 200_000);
    let cosines = a.list("cos", &[1.0, 0.5, 0.15]);
    let mut report = Vec::new();
    println!("transport: {} grains, {n} photons per case, radii in mm (bootstrap sd in brackets)", built.info.shape);
    println!("{:>5} {:>3} {:<27} {:>16} {:>16} {:>16}", "cos", "ch", "set", "r50", "r90", "r99");
    for (ci, &mu) in cosines.iter().enumerate() {
        let sin = (1.0 - mu * mu).sqrt();
        let inc = Incidence::Beam(V3::new(-sin, 0.0, -mu));
        let ex = photons::explicit(&built, inc, n, 500 + ci as u64);
        let co = photons::continuum(&built.continuum, inc, n, 500 + ci as u64);
        let cg = photons::continuum(&built.grain_continuum, inc, n, 500 + ci as u64);
        let sets = [
            ("explicit, all reflected", radii(&ex.recs, |_| true, 1)),
            ("explicit, non-specular", radii(&ex.recs, |r| !r.spec, 2)),
            ("continuum (production)", radii(&co.recs, |_| true, 3)),
            ("continuum (isolated grain)", radii(&cg.recs, |_| true, 4)),
        ];
        for ch in ["R", "G", "B"] {
            for (name, v) in &sets {
                let c = &v[ch];
                let f = |k: &str, i: usize| format!("{:.3} ({:.3})", c[k].as_f64().unwrap(), c["sd_mm"][i].as_f64().unwrap());
                println!("{mu:>5} {ch:>3} {name:<27} {:>16} {:>16} {:>16}", f("r50_mm", 0), f("r90_mm", 1), f("r99_mm", 2));
            }
        }
        let tail = energy(&ex, |r| r.tail) / energy(&ex, |_| true);
        println!("      green energy that went through the continuum below the explicit region: {:.3}; first-surface reflection {:.4}", tail, energy(&ex, |r| r.spec));
        report.push(json!({
            "incidence_cosine": mu,
            "explicit_all": sets[0].1, "explicit_nonspecular": sets[1].1, "continuum_production": sets[2].1, "continuum_isolated_grain": sets[3].1,
            "explicit_green_energy_fraction_through_continuum_below": tail,
            "explicit_green_albedo": energy(&ex, |_| true), "continuum_green_albedo": energy(&co, |_| true),
            "explicit_seconds": ex.seconds, "continuum_seconds": co.seconds,
        }));
    }
    write_json(a, &format!("transport-{}.json", built.info.shape), &json!({"pack": built.info, "photons": n, "isolated_grain_optics": built.grain_optics, "cases": report}));
}
