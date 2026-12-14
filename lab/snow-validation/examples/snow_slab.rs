//! Does the local two-flux snow layer match angular transport through the same medium?
//! Launch a narrow beam at z = 0, with positive z into a homogeneous, laterally
//! infinite layer. Both boundaries transmit freely, isolating volume transport
//! from dielectric reflection and light returning from the substrate.
use glam::DVec3;
use material::snow::{SnowState, snow_default_optics_params, snow_optics};
use shaders::pbr::layered::layered_snow_rt_scattering;

struct Random(u64);

impl Random {
    // SplitMix64 with an open unit interval for exponential free flights.
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 12) as f64 + 0.5) / (1u64 << 52) as f64
    }

    // Inverse CDF for Henyey–Greenstein. Positive g follows photon travel.
    fn scatter(&mut self, incoming: DVec3, g: f64) -> DVec3 {
        let u = 2.0 * self.unit() - 1.0;
        let mu = if g.abs() < 1e-8 {
            u
        } else {
            let r = (1.0 - g * g) / (1.0 + g * u);
            ((1.0 + g * g - r * r) / (2.0 * g)).clamp(-1.0, 1.0)
        };
        let (s, c) = (std::f64::consts::TAU * self.unit()).sin_cos();
        let (x, y) = incoming.any_orthonormal_pair();
        (incoming * mu + (x * c + y * s) * (1.0 - mu * mu).sqrt()).normalize()
    }
}

struct Slab {
    depth: f64,
    scattering: f64,
    absorption: DVec3,
    g: f64,
}

// For uniform illumination of x < 0, convolution with the exit-position
// distribution gives the reflected profile at x = offset. The beam travels
// toward +x. Measure in metres so the profile can be compared across cameras.
const EDGE_M: [f64; 5] = [-0.010, 0.0, 0.002, 0.010, 0.050];

#[derive(Default)]
struct Flux {
    reflected: DVec3,
    transmitted: DVec3,
    absorbed: DVec3,
    reflected_squared: DVec3,
    outside_cm: DVec3,
    edge: [DVec3; EDGE_M.len()],
}

impl Slab {
    // One walk per photon; `exit` gets the exit position (entry point at the origin),
    // the surviving energy per channel and whether the photon left through z = 0.
    fn walk(&self, mu: f64, count: u32, rng: &mut Random, mut exit: impl FnMut(DVec3, DVec3, bool)) {
        for _ in 0..count {
            let mut pos = DVec3::ZERO;
            let mut dir = DVec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
            let mut length = 0.0;
            loop {
                let boundary = if dir.z > 0.0 {
                    (self.depth - pos.z) / dir.z
                } else if dir.z < 0.0 {
                    -pos.z / dir.z
                } else {
                    f64::INFINITY
                };
                let step = if self.scattering > 0.0 {
                    -rng.unit().ln() / self.scattering
                } else {
                    f64::INFINITY
                };
                let segment = boundary.min(step);
                pos += dir * segment;
                length += segment;
                if step >= boundary {
                    // Flight lengths share a distribution across RGB. Integrate
                    // absorption exactly along each path without a bounce cutoff.
                    exit(pos, (-length * self.absorption).exp(), dir.z <= 0.0);
                    break;
                }
                dir = rng.scatter(dir, self.g);
            }
        }
    }

    fn trace(&self, mu: f64, count: u32, mut rng: Random) -> Flux {
        let mut flux = Flux::default();
        self.walk(mu, count, &mut rng, |pos, weight, up| {
            flux.absorbed += DVec3::ONE - weight;
            if !up {
                flux.transmitted += weight;
            } else {
                flux.reflected += weight;
                flux.reflected_squared += weight * weight;
                for (energy, offset) in flux.edge.iter_mut().zip(EDGE_M) {
                    if pos.x > offset {
                        *energy += weight;
                    }
                }
                if pos.truncate().length_squared() > 0.01 * 0.01 {
                    flux.outside_cm += weight;
                }
            }
        });
        flux
    }
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "reach") {
        args.next();
        let count = args.next().map_or(200_000, |s| s.parse::<u32>().expect("photon count"));
        // `core` runs only the cases that gate the shadow-edge decision: 2 m depth,
        // density 320, radius 0.2 mm, cosines 0.5 and 0.15, both asymmetries.
        reach(count, args.next().is_some_and(|a| a == "core"));
        return;
    }
    let count = std::env::args().nth(1).map_or(100_000, |s| s.parse::<u32>().expect("photon count"));
    assert!(count > 1);
    let n = f64::from(count);
    let p = snow_default_optics_params();
    println!("photons,depth_mm,radius_um,incidence_cos,channel,model_R,walk_R,stderr_R,model_T,walk_T,walk_A,reflected_fraction_beyond_10mm,edge_minus10mm,edge_0mm,edge_2mm,edge_10mm,edge_50mm");
    for depth_m in [0.002, 0.02, 0.10] {
        for grain_radius_m in [0.0002, 0.0008] {
            let state = SnowState { depth_m, density_kg_m3: 300.0, grain_radius_m, crust: 0.0 };
            let optical = snow_optics(state, &p);
            let model = layered_snow_rt_scattering(optical.color, depth_m, optical.scattering);
            let g = f64::from(p.geometric_asymmetry);
            let slab = Slab {
                depth: f64::from(depth_m),
                scattering: f64::from(optical.scattering) / (1.0 - g),
                absorption: (p.ice_absorption_rgb_m * (p.absorption_enhancement * state.density_kg_m3
                    / p.ice_density_kg_m3) + p.impurity_absorption_rgb_m).as_dvec3(),
                g,
            };
            for mu in [1.0, 0.5, 0.15] {
                let flux = slab.trace(mu, count, Random(0x9d7314));
                for (i, channel) in ["R", "G", "B"].iter().enumerate() {
                    let r = flux.reflected[i] / n;
                    let se = ((flux.reflected_squared[i] / n - r * r).max(0.0) / (n - 1.0)).sqrt();
                    let spread = flux.outside_cm[i] / flux.reflected[i].max(f64::MIN_POSITIVE);
                    print!("{count},{:.0},{:.0},{mu},{channel},{:.6},{r:.6},{se:.6},{:.6},{:.6},{:.6},{spread:.6}",
                        depth_m * 1e3, grain_radius_m * 1e6, model.reflectance[i],
                        model.transmittance[i], flux.transmitted[i] / n, flux.absorbed[i] / n);
                    for energy in flux.edge {
                        print!(",{:.6}", energy[i] / n);
                    }
                    println!();
                }
            }
        }
    }
}

// How far sideways does reflected light travel? Exit radii of reflected photons are binned
// on a logarithmic grid, 200 bins per decade from 1 um to 10 m, and weighted by the surviving
// energy of each RGB channel. Radii come from log-linear interpolation of the cumulative
// energy. Each case runs in independent batches (at least BATCHES); the spread of the batch results
// gives the standard errors.
const BATCHES: u32 = 20;
const BINS_PER_DECADE: f64 = 200.0;
const BINS: usize = 1600;
const R_MIN_M: f64 = 1e-6;
// Stop adding photons once every radius has a standard error below this fraction of itself.
const TARGET_REL_SE: f64 = 0.008;
const MAX_BATCHES: usize = 4000;
const QUANTILES: [f64; 3] = [0.5, 0.9, 0.99];
// Signed shadow depths in metres, at which the lateral profile is reported.
const SHADOW_M: [f64; 7] = [0.0005, 0.001, 0.002, 0.005, 0.010, 0.020, 0.050];

struct Case {
    depth_m: f32,
    g: f32,
    density: f32,
    radius_m: f32,
    mu: f64,
}

#[derive(Clone)]
struct Batch {
    hist: Vec<DVec3>, // BINS in range, one more for radii beyond 10 m
    reflected: DVec3,
    transmitted: DVec3,
    // Reflected energy exiting more than SHADOW_M downstream (+x) or upstream (-x) of the entry.
    down: [DVec3; SHADOW_M.len()],
    up: [DVec3; SHADOW_M.len()],
}

fn run_batch(slab: &Slab, mu: f64, photons: u32, seed: u64) -> Batch {
    let mut b = Batch {
        hist: vec![DVec3::ZERO; BINS + 1],
        reflected: DVec3::ZERO,
        transmitted: DVec3::ZERO,
        down: [DVec3::ZERO; SHADOW_M.len()],
        up: [DVec3::ZERO; SHADOW_M.len()],
    };
    slab.walk(mu, photons, &mut Random(seed), |pos, weight, reflected| {
        if !reflected {
            b.transmitted += weight;
            return;
        }
        b.reflected += weight;
        let radius = pos.truncate().length().max(R_MIN_M);
        let bin = (((radius / R_MIN_M).log10() * BINS_PER_DECADE) as usize).min(BINS);
        b.hist[bin] += weight;
        for (i, d) in SHADOW_M.iter().enumerate() {
            if pos.x > *d {
                b.down[i] += weight;
            }
            if pos.x < -*d {
                b.up[i] += weight;
            }
        }
    });
    b
}

// Radius in metres containing fraction q of channel c's reflected energy.
fn quantile(hist: &[DVec3], total: f64, c: usize, q: f64) -> f64 {
    let target = q * total;
    let mut below = 0.0;
    for (bin, h) in hist.iter().enumerate() {
        if below + h[c] >= target {
            if bin >= BINS {
                return f64::INFINITY;
            }
            let t = if h[c] > 0.0 { (target - below) / h[c] } else { 0.0 };
            return R_MIN_M * 10f64.powf((bin as f64 + t) / BINS_PER_DECADE);
        }
        below += h[c];
    }
    f64::INFINITY
}

// Pooled quantile (metres) and its relative standard error over the batches, channel c.
fn quantile_se(batches: &[Batch], c: usize, q: f64) -> (f64, f64) {
    let mut pooled = vec![DVec3::ZERO; BINS + 1];
    let mut total = 0.0;
    for b in batches {
        for (p, h) in pooled.iter_mut().zip(&b.hist) {
            *p += *h;
        }
        total += b.reflected[c];
    }
    let value = quantile(&pooled, total, c, q);
    let each: Vec<f64> = batches.iter().map(|b| quantile(&b.hist, b.reflected[c], c, q)).collect();
    (value, mean_se(&each).1 / value)
}

fn mean_se(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn reach(count: u32, core_only: bool) {
    let per_batch = count / BATCHES;
    assert!(per_batch > 1);
    let start = std::time::Instant::now();
    let mut cases = Vec::new();
    // Deep cases first: they dominate the run time, so the scheduler should start them early.
    for depth_m in [2.0f32, 0.02] {
        for g in [0.75f32, 0.875] {
            for density in [150.0f32, 320.0, 450.0] {
                for radius_m in [0.0001f32, 0.0002, 0.0005, 0.001] {
                    for mu in [1.0, 0.5, 0.15] {
                        cases.push(Case { depth_m, g, density, radius_m, mu });
                    }
                }
            }
        }
    }
    if core_only {
        cases.retain(|c| c.depth_m == 2.0 && c.density == 320.0 && c.radius_m == 0.0002 && c.mu < 0.6);
    }
    let slabs: Vec<Slab> = cases.iter().map(|c| {
        let mut p = snow_default_optics_params();
        p.geometric_asymmetry = c.g;
        let state = SnowState { depth_m: c.depth_m, density_kg_m3: c.density, grain_radius_m: c.radius_m, crust: 0.0 };
        let optical = snow_optics(state, &p);
        let g = f64::from(c.g);
        Slab {
            depth: f64::from(c.depth_m),
            scattering: f64::from(optical.scattering) / (1.0 - g),
            absorption: (p.ice_absorption_rgb_m * (p.absorption_enhancement * c.density / p.ice_density_kg_m3)
                + p.impurity_absorption_rgb_m).as_dvec3(),
            g,
        }
    }).collect();

    // Rounds of batches. After each round, a case that has not reached the target standard
    // error on every reported radius gets as many further batches as its current spread predicts.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(if core_only { 8 } else { usize::MAX });
    let mut results = vec![Vec::<Batch>::new(); cases.len()];
    let mut wanted = vec![BATCHES as usize; cases.len()];
    loop {
        let tasks: Vec<(usize, u64)> = (0..cases.len())
            .flat_map(|c| (results[c].len()..wanted[c]).map(move |b| (c, b as u64)))
            .collect();
        if tasks.is_empty() {
            break;
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| loop {
                    let task = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(case, batch)) = tasks.get(task) else { break };
                    let seed = 0x5eed_0000 + (case as u64) * 100_000 + batch;
                    let b = run_batch(&slabs[case], cases[case].mu, per_batch, seed);
                    out.lock().unwrap().push((case, batch, b));
                });
            }
        });
        let mut out = out.into_inner().unwrap();
        out.sort_by_key(|(case, batch, _)| (*case, *batch));
        for (case, _, b) in out {
            results[case].push(b);
        }
        for case in 0..cases.len() {
            let have = results[case].len();
            let rel = (0..3).map(|i| QUANTILES.map(|q| quantile_se(&results[case], i, q).1)).flatten().fold(0.0f64, f64::max);
            if rel > TARGET_REL_SE && have < MAX_BATCHES {
                let need = (have as f64 * (rel / TARGET_REL_SE).powi(2)).ceil() as usize;
                wanted[case] = need.clamp(have + BATCHES as usize, (have + 400).min(MAX_BATCHES));
            }
        }
        eprintln!("{:.0} s: {} batches pending", start.elapsed().as_secs_f64(),
            (0..cases.len()).map(|c| wanted[c] - results[c].len()).sum::<usize>());
    }

    println!("# Radial reach of reflected light. Radii in mm containing 50/90/99% of reflected energy; se = standard error from batches of {per_batch} photons (the batch count is in the photons column).");
    println!("photons,depth_mm,g,density,radius_um,incidence_cos,channel,reflectance,transmittance,mean_free_path_mm,transport_mfp_mm,diffusion_len_mm,r50_mm,se50_mm,r90_mm,se90_mm,r99_mm,se99_mm,max_rel_se");
    let mut worst: f64 = 0.0;
    let mut shadow = Vec::new();
    for (case, c) in cases.iter().enumerate() {
        let slab = &slabs[case];
        let batches = &results[case];
        let mut pooled = vec![DVec3::ZERO; BINS + 1];
        let (mut refl, mut trans) = (DVec3::ZERO, DVec3::ZERO);
        let n_batches = batches.len() as f64;
        for b in batches {
            for (p, h) in pooled.iter_mut().zip(&b.hist) {
                *p += *h;
            }
            refl += b.reflected;
            trans += b.transmitted;
        }
        let total_photons = f64::from(per_batch) * n_batches;
        let transport_mfp = 1.0 / (slab.scattering * (1.0 - slab.g));
        for (i, channel) in ["R", "G", "B"].iter().enumerate() {
            let mut row = format!("{:.0},{:.0},{},{},{:.0},{},{channel},{:.4},{:.2e},{:.4},{:.4},{:.2}",
                total_photons, c.depth_m * 1e3, c.g, c.density, c.radius_m * 1e6, c.mu, refl[i] / total_photons,
                trans[i] / total_photons, 1e3 / slab.scattering, transport_mfp * 1e3,
                1e3 / (3.0 * slab.absorption[i] * (slab.absorption[i] + slab.scattering * (1.0 - slab.g))).sqrt());
            let mut rel: f64 = 0.0;
            for q in QUANTILES {
                let value = quantile(&pooled, refl[i], i, q);
                let per_batch_q: Vec<f64> = batches.iter().map(|b| quantile(&b.hist, b.reflected[i], i, q)).collect();
                let se = mean_se(&per_batch_q).1;
                rel = rel.max(se / value);
                row += &format!(",{:.4},{:.4}", value * 1e3, se * 1e3);
            }
            worst = worst.max(rel);
            println!("{row},{rel:.4}");
            if c.density == 320.0 && c.radius_m == 0.0002 && c.mu < 0.6 {
                shadow.push((case, i));
            }
        }
    }
    println!();
    println!("# Shadow-edge profile: reflected flux at signed distance into the shadow as a fraction of the fully lit value. The beam travels toward +x. 'downstream' is shadow at x > 0 (light travelling into the shadow), 'upstream' is shadow at x < 0. se is the standard error over batches.");
    println!("depth_mm,g,density,radius_um,incidence_cos,channel,side,{}", SHADOW_M.iter().map(|d| format!("f{}mm,se{}mm", d * 1e3, d * 1e3)).collect::<Vec<_>>().join(","));
    for (case, i) in shadow {
        let c = &cases[case];
        for (side, name) in [(0, "downstream"), (1, "upstream")] {
            let mut row = format!("{:.0},{},{},{:.0},{},{},{name}", c.depth_m * 1e3, c.g, c.density, c.radius_m * 1e6, c.mu, ["R", "G", "B"][i]);
            for k in 0..SHADOW_M.len() {
                let fractions: Vec<f64> = results[case].iter().map(|b| {
                    let e = if side == 0 { b.down[k] } else { b.up[k] };
                    e[i] / b.reflected[i]
                }).collect();
                let (m, se) = mean_se(&fractions);
                row += &format!(",{m:.5},{se:.5}");
            }
            println!("{row}");
        }
    }
    eprintln!("worst relative se over all reported radii: {worst:.4}; {threads} threads; {:.1} s", start.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;

    // A clear absorbing layer checks the oblique path length and both exit signs.
    #[test]
    fn pure_absorption_matches_beer_lambert() {
        let slab = Slab { depth: 0.5, scattering: 0.0, absorption: DVec3::ONE, g: 0.0 };
        let flux = slab.trace(0.5, 1, Random(1));
        assert_eq!(flux.reflected, DVec3::ZERO);
        assert!((flux.transmitted.x - (-1.0f64).exp()).abs() < 1e-12);
    }

    // A flipped phase function would invert the near-surface reflection bias.
    #[test]
    fn scattering_preserves_the_requested_mean_cosine() {
        let mut rng = Random(7);
        let axis = DVec3::new(2.0, -3.0, 4.0).normalize();
        for g in [0.0, 0.75] {
            let mean = (0..65536).map(|_| rng.scatter(axis, g).dot(axis)).sum::<f64>() / 65536.0;
            assert!((mean - g).abs() < 0.01);
        }
    }

    // A symmetric scattering kernel must return half its energy at the beam cutoff.
    #[test]
    fn normal_incidence_edge_has_no_preferred_side() {
        let slab = Slab { depth: 0.02, scattering: 120.0, absorption: DVec3::ONE, g: 0.75 };
        let f = slab.trace(1.0, 32768, Random(11));
        assert!((f.edge[1].y / f.reflected.y - 0.5).abs() < 0.02);
        assert!(f.edge.windows(2).all(|w| w[0].cmpge(w[1]).all()));
        assert!(f.edge[0].cmple(f.reflected).all());
    }

    // In a conservative slab the fraction with no interaction must reach the bottom.
    #[test]
    fn conservative_layer_has_no_missing_photons() {
        let slab = Slab { depth: 0.02, scattering: 25.0, absorption: DVec3::ZERO, g: 0.0 };
        let f = slab.trace(1.0, 8192, Random(42));
        assert_eq!(f.reflected + f.transmitted, DVec3::splat(8192.0));
        assert!(f.transmitted.x / 8192.0 > (-0.5f64).exp() && f.reflected.x > 0.0);
    }
}
