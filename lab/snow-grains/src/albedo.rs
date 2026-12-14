//! Question 4: does the explicit packing reflect differently near the surface than the
//! continuum? Total albedo and binned reflectance factors for a collimated sun.
use crate::common::{Acc, Args, build, write_json};
use crate::photons::{self, Batch, Incidence};
use glam::DVec3 as V3;
use serde_json::json;

/// Reflectance factor RF = pi L / E for a bin of exit directions: zenith +-2.5 degrees and
/// azimuth +-15 degrees about the view direction (a 5 degree cap at zenith 0). Azimuth is
/// measured from the sun's azimuth, so 0 looks back toward the sun and 180 is forward.
pub struct Bin {
    pub zen: f64,
    pub az: f64,
}

impl Bin {
    fn contains(&self, d: V3) -> bool {
        let zen = d.z.clamp(-1.0, 1.0).acos().to_degrees();
        if self.zen == 0.0 {
            return zen < 5.0;
        }
        let az = d.y.atan2(d.x).to_degrees();
        let da = (az - self.az + 540.0).rem_euclid(360.0) - 180.0;
        (zen - self.zen).abs() < 2.5 && da.abs() < 15.0
    }
    /// Integral of cos(theta) dOmega over the bin.
    fn cos_solid_angle(&self) -> f64 {
        let s2 = |deg: f64| deg.to_radians().sin().powi(2);
        if self.zen == 0.0 {
            return std::f64::consts::PI * s2(5.0);
        }
        30f64.to_radians() * (s2(self.zen + 2.5) - s2(self.zen - 2.5)) / 2.0
    }
}

pub struct Summary {
    pub albedo: [Acc; 3],
    pub spec: [Acc; 3],
}

pub fn summarize(b: &Batch) -> Summary {
    let mut s = Summary { albedo: [Acc { n: b.launched as f64, ..Acc::default() }; 3], spec: [Acc { n: b.launched as f64, ..Acc::default() }; 3] };
    for r in &b.recs {
        for c in 0..3 {
            s.albedo[c].add(r.w[c]);
            if r.spec {
                s.spec[c].add(r.w[c]);
            }
        }
    }
    s
}

pub fn rf(b: &Batch, bin: &Bin, nonspec_only: bool) -> ([f64; 3], [f64; 3]) {
    let mut acc = [Acc { n: b.launched as f64, ..Acc::default() }; 3];
    for r in &b.recs {
        if bin.contains(r.dir) && !(nonspec_only && r.spec) {
            for c in 0..3 {
                acc[c].add(r.w[c]);
            }
        }
    }
    let k = std::f64::consts::PI / bin.cos_solid_angle();
    (acc.map(|a| a.mean() * k), acc.map(|a| a.stderr() * k))
}

fn rgb(a: &[Acc; 3]) -> serde_json::Value {
    json!({"mean": a.map(|x| x.mean()), "stderr": a.map(|x| x.stderr())})
}

pub fn run(a: &Args) {
    let built = build(a);
    let n = a.usize("photons", 200_000);
    let suns = a.list("sun-zen", &[30.0, 70.0]);
    let views = [(0.0, 0.0), (60.0, 0.0), (60.0, 180.0), (80.0, 0.0), (80.0, 180.0)];
    let mut report = Vec::new();
    println!("albedo: {} grains, {} photons per case; columns are R G B", built.info.shape, n);
    println!("{:>9} {:>15} {:>26} {:>26} {:>26}", "sun zen", "medium", "albedo", "first-surface part", "non-specular part");
    let mut cases: Vec<(String, Incidence)> = suns
        .iter()
        .map(|&z| {
            let t = z.to_radians();
            (format!("sun {z}"), Incidence::Beam(V3::new(-t.sin(), 0.0, -t.cos())))
        })
        .collect();
    cases.push(("uniform sky".to_string(), Incidence::Sky));
    for (ci, (name, inc)) in cases.iter().enumerate() {
        let seed = 1000 + ci as u64;
        let ex = photons::explicit(&built, *inc, n, seed);
        let co = photons::continuum(&built.continuum, *inc, n, seed);
        let cg = photons::continuum(&built.grain_continuum, *inc, n, seed);
        let mut entry = json!({"case": name});
        for (label, batch) in [("explicit", &ex), ("continuum", &co), ("continuum_grain", &cg)] {
            let s = summarize(batch);
            let ns: Vec<f64> = (0..3).map(|c| s.albedo[c].mean() - s.spec[c].mean()).collect();
            let f = |v: [f64; 3]| format!("{:.4} {:.4} {:.4}", v[0], v[1], v[2]);
            println!("{name:>9} {label:>15} {:>26} {:>26} {:>26}", f(s.albedo.map(|x| x.mean())), f(s.spec.map(|x| x.mean())), f([ns[0], ns[1], ns[2]]));
            let tail_energy: f64 = batch.recs.iter().filter(|r| r.tail).map(|r| r.w.y).sum::<f64>() / batch.recs.iter().map(|r| r.w.y).sum::<f64>();
            let mut rfs = Vec::new();
            if matches!(inc, Incidence::Beam(_)) {
                for (zen, az) in views {
                    let bin = Bin { zen, az };
                    let (t, te) = rf(batch, &bin, false);
                    let (nsp, nse) = rf(batch, &bin, true);
                    rfs.push(json!({"view_zenith": zen, "relative_azimuth": az, "rf": t, "rf_stderr": te, "rf_nonspecular": nsp, "rf_nonspecular_stderr": nse}));
                }
            }
            entry[label] = json!({
                "albedo": rgb(&s.albedo), "first_surface": rgb(&s.spec), "nonspecular_albedo": ns,
                "green_energy_fraction_through_continuum_below": tail_energy,
                "exits": batch.recs.len(), "launched": batch.launched, "seconds": batch.seconds,
                "interface_events_or_scatters_per_photon": batch.events as f64 / batch.launched as f64,
                "reflectance_factor": rfs,
            });
        }
        report.push(entry);
        if matches!(inc, Incidence::Beam(_)) {
            println!("   reflectance factor RF (green) in bins, explicit total / explicit non-specular / production continuum / isolated-grain continuum");
            for (zen, az) in views {
                let bin = Bin { zen, az };
                let g = |b: &Batch, ns: bool| rf(b, &bin, ns).0[1];
                println!("   view {zen:>2} az {az:>3}: {:.4} / {:.4} / {:.4} / {:.4}", g(&ex, false), g(&ex, true), g(&co, false), g(&cg, false));
            }
        }
    }
    write_json(a, &format!("albedo-{}.json", built.info.shape), &json!({"pack": built.info, "photons": n, "isolated_grain_optics": built.grain_optics, "cases": report, "capped_paths": crate::walk::CAPPED.load(std::sync::atomic::Ordering::Relaxed)}));
}
