//! Isolated-grain optics measured with the same tracer: geometric extinction, mean cosine of the
//! deflection angle (without diffraction) and the absorption enhancement B. These describe the
//! grains with no neighbours, so a continuum built from them differs from the explicit packing
//! only through packing effects, and from the production continuum through its parameters.
use crate::geom::{fresnel, reflect, refract};
use crate::rng::{Rng, par_chunks};
use crate::scene::Scene;
use crate::walk::N_ICE;

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct GrainOptics {
    /// Geometric extinction coefficient per metre (no diffraction term).
    pub extinction: f64,
    /// Same, as a multiple of c / r_opt (3/4 for any convex grain by Cauchy's formula).
    pub extinction_c_over_r: f64,
    /// Mean cosine of the deflection of a ray that hits a grain, orientation averaged.
    pub g: f64,
    /// Mean ice path of an intercepted ray times the cross-section, over the grain volume.
    pub b: f64,
    pub rays: usize,
}

pub fn measure(scene: &Scene, cell_volume: f64, c: f64, r_opt: f64, rays_per_grain: usize, seed: u64) -> GrainOptics {
    let parts = par_chunks(scene.grains.len(), 16, |lo, hi| {
        let (mut area, mut gsum, mut lsum) = (0.0, 0.0, 0.0);
        for gi in lo..hi {
            let g = &scene.grains[gi];
            let mut rng = Rng::new(seed, gi as u64);
            let a_bound = std::f64::consts::PI * g.br * g.br;
            for _ in 0..rays_per_grain {
                let d = rng.sphere();
                let (u, v) = d.any_orthonormal_pair();
                let r = g.br * rng.unit().sqrt();
                let phi = std::f64::consts::TAU * rng.unit();
                let o = g.c + u * (r * phi.cos()) + v * (r * phi.sin()) - d * (2.0 * g.br);
                let Some((_, n, p)) = g.cross(o, d, false) else { continue };
                let cos_i = -d.dot(n);
                let (rf, ct) = fresnel(cos_i, 1.0 / N_ICE);
                let (mut pos, mut dir, mut len) = (p, reflect(d, n), 0.0);
                if rng.unit() >= rf {
                    dir = refract(d, n, 1.0 / N_ICE, cos_i, ct.unwrap());
                    // Inside: follow internal reflections until the ray leaves.
                    for _ in 0..2000 {
                        let Some((t, n, q)) = g.cross(pos, dir, true) else { break };
                        len += t;
                        pos = q;
                        let ci = dir.dot(n);
                        let (rf, ct) = fresnel(ci, N_ICE);
                        if rng.unit() < rf {
                            dir = reflect(dir, n);
                        } else {
                            dir = refract(dir, -n, N_ICE, ci, ct.unwrap());
                            break;
                        }
                    }
                }
                area += a_bound;
                gsum += a_bound * d.dot(dir);
                lsum += a_bound * len;
            }
        }
        (area, gsum, lsum)
    });
    let (mut area, mut gsum, mut lsum) = (0.0, 0.0, 0.0);
    for p in parts {
        area += p.0;
        gsum += p.1;
        lsum += p.2;
    }
    let n = rays_per_grain as f64;
    let extinction = area / n / cell_volume;
    GrainOptics {
        extinction,
        extinction_c_over_r: extinction * r_opt / c,
        g: gsum / area,
        // sum_i A_i * lbar_i = lsum / n; the ice volume is c * cell_volume.
        b: lsum / n / (c * cell_volume),
        rays: scene.grains.len() * rays_per_grain,
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct GlintProbe {
    /// Fraction of grain projected area, seen along the view direction, whose ray leaves toward the
    /// sun disc after exactly e interface events (index e - 1). Neighbours are ignored.
    pub area_fraction_by_events: Vec<f64>,
    pub hits_by_events: Vec<u64>,
    pub rays: u64,
}

/// Isolated-grain glints: rays along `-view` hit freshly drawn grains (packed size and orientation laws)
/// and follow Fresnel branches for at most `max_events` interface events. Counts the rays that
/// leave within the sun disc (`cos_r`). Absorption in ice is negligible over a grain and ignored.
pub fn glint_probe(spec: &crate::pack::PackSpec, n_grains: usize, view: glam::DVec3, sun: glam::DVec3, cos_r: f64, max_events: usize, rays_per_grain: usize, seed: u64) -> GlintProbe {
    let d = -view;
    let (u, v) = d.any_orthonormal_pair();
    let parts = par_chunks(n_grains, 256, |lo, hi| {
        let mut hits = vec![0.0f64; max_events];
        let mut counts = vec![0u64; max_events];
        let mut area = 0.0;
        for gi in lo..hi {
            let mut rng = Rng::new(seed, gi as u64);
            let g = &crate::pack::sample_grain(spec, &mut rng);
            let a_bound = std::f64::consts::PI * g.br * g.br;
            for _ in 0..rays_per_grain {
                let r = g.br * rng.unit().sqrt();
                let phi = std::f64::consts::TAU * rng.unit();
                let o = g.c + u * (r * phi.cos()) + v * (r * phi.sin()) - d * (2.0 * g.br);
                let Some((_, n, p)) = g.cross(o, d, false) else { continue };
                area += a_bound;
                let cos_i = -d.dot(n);
                let (rf, ct) = fresnel(cos_i, 1.0 / N_ICE);
                let mut events = 1;
                let (mut pos, mut dir) = (p, reflect(d, n));
                let mut inside = false;
                if rng.unit() >= rf {
                    dir = refract(d, n, 1.0 / N_ICE, cos_i, ct.unwrap());
                    inside = true;
                }
                while inside && events < max_events {
                    let Some((_, n, q)) = g.cross(pos, dir, true) else { break };
                    pos = q;
                    events += 1;
                    let ci = dir.dot(n);
                    let (rf, ct) = fresnel(ci, N_ICE);
                    if rng.unit() < rf {
                        dir = reflect(dir, n);
                    } else {
                        dir = refract(dir, -n, N_ICE, ci, ct.unwrap());
                        inside = false;
                    }
                }
                if !inside && dir.dot(sun) > cos_r {
                    hits[events - 1] += a_bound;
                    counts[events - 1] += 1;
                }
            }
        }
        (hits, counts, area)
    });
    let mut hits = vec![0.0; max_events];
    let mut counts = vec![0u64; max_events];
    let mut area = 0.0;
    for p in parts {
        for e in 0..max_events {
            hits[e] += p.0[e];
            counts[e] += p.1[e];
        }
        area += p.2;
    }
    GlintProbe {
        area_fraction_by_events: hits.iter().map(|h| h / area).collect(),
        hits_by_events: counts,
        rays: (n_grains * rays_per_grain) as u64,
    }
}
