//! Arguments, medium construction and small helpers shared by the subcommands.
use crate::pack::{PackInfo, PackSpec, Shape, pack};
use crate::isolated::{self, GrainOptics};
use crate::scene::Scene;
use crate::walk::{Continuum, Medium, Optics};
use std::collections::HashMap;

pub struct Args(HashMap<String, String>);

impl Args {
    pub fn parse(list: &[String]) -> Result<Args, String> {
        let mut m = HashMap::new();
        let mut i = 0;
        while i < list.len() {
            let key = list[i].strip_prefix("--").ok_or_else(|| format!("expected --option, got {}", list[i]))?;
            {
                let v = list.get(i + 1).ok_or_else(|| format!("--{key} needs a value"))?;
                m.insert(key.to_string(), v.clone());
                i += 2;
            }
        }
        Ok(Args(m))
    }
    pub fn str(&self, k: &str, d: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    pub fn f64(&self, k: &str, d: f64) -> f64 {
        self.0.get(k).map_or(d, |v| v.parse().unwrap_or_else(|_| panic!("--{k} is not a number: {v}")))
    }
    pub fn usize(&self, k: &str, d: usize) -> usize {
        self.f64(k, d as f64) as usize
    }
    /// `--threads N` when the caller set it. Absent means the process default.
    pub fn threads_cap(&self) -> Option<usize> {
        self.0.get("threads").map(|v| v.parse().unwrap_or_else(|_| panic!("--threads is not a number: {v}")))
    }
    pub fn list(&self, k: &str, d: &[f64]) -> Vec<f64> {
        self.0.get(k).map_or(d.to_vec(), |v| v.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| panic!("--{k}: bad number {x}"))).collect())
    }
}

pub struct Built {
    pub spec: PackSpec,
    pub medium: Medium,
    pub info: PackInfo,
    /// The production continuum: extinction 1.5 c / r, g = 0.75, B = 1.6.
    pub continuum: Continuum,
    /// A continuum built from the isolated-grain optics measured on these grains.
    pub grain_continuum: Continuum,
    pub grain_optics: GrainOptics,
    pub lxy: f64,
}

/// Packs a cell and wraps it as a traceable medium with the matched continuum below.
pub fn build(a: &Args) -> Built {
    let shape = Shape::parse(&a.str("shape", "sphere")).unwrap_or_else(|e| panic!("{e}"));
    let spec = PackSpec {
        shape,
        r_opt: a.f64("r-mm", 0.2) * 1e-3,
        phi: a.f64("phi", 0.35),
        sigma: a.f64("sigma", 0.25),
        cell_xy: a.f64("cell-mm", 12.8) * 1e-3,
        cell_z_min: a.f64("cell-z-mm", 0.0) * 1e-3,
        tilt_sigma_deg: a.f64("tilt-deg", 20.0),
        seed: a.usize("seed", 1) as u64,
    };
    eprintln!("packing {} grains: phi {} r {} mm cell {} mm", shape.name(), spec.phi, spec.r_opt * 1e3, spec.cell_xy * 1e3);
    let packing = pack(&spec);
    let info = packing.info.clone();
    eprintln!(
        "  {} grains, phi achieved {:.4} (target {}), 3V/S mean {:.4} mm, Sauter {:.4} mm, scale {:.4}{}, {:.1}s",
        info.grains, info.phi_achieved, info.phi_target, info.r_opt_mean_mm, info.r_sauter_mm, info.final_scale,
        if info.stalled { "  STALLED" } else { "" }, info.seconds
    );
    let depth = a.f64("depth-mm", 10.0) * 1e-3;
    let tiles = (depth / packing.lz).ceil().max(1.0) as usize;
    let scene = Scene::new(packing.grains, packing.lxy, packing.lz, tiles);
    // Independent check of the volume fraction: random points in one cell, tested against the
    // traced grains (this is what the rays see, including unions of overlapping spheres).
    let samples = 400_000usize;
    let inside: usize = crate::rng::par_chunks(samples, 4096, |lo, hi| {
        let mut rng = crate::rng::Rng::new(0xf1, lo as u64);
        (lo..hi).filter(|_| scene.locate(glam::DVec3::new(rng.unit() * packing.lxy, rng.unit() * packing.lxy, -rng.unit() * packing.lz)).is_some()).count()
    })
    .into_iter()
    .sum();
    let mut info = info;
    info.phi_point_sampled = inside as f64 / samples as f64;
    eprintln!("  volume fraction by point sampling {:.4} +- {:.4}", info.phi_point_sampled, (info.phi_point_sampled * (1.0 - info.phi_point_sampled) / samples as f64).sqrt());
    let (nv, per) = scene.voxel_stats();
    eprintln!("  scene: {nv} voxels, {per:.1} grain entries per voxel, explicit depth {:.2} mm ({tiles} tiles), top {:.3} mm", -scene.floor_z * 1e3, scene.ztop * 1e3);
    let mut optics = Optics::from_material();
    // 0 switches ice absorption off: a conservation check, every photon must come back.
    optics.k_ice *= a.f64("k-scale", 1.0);
    let continuum = Continuum::matched(&optics, info.phi_achieved, info.r_sauter_mm * 1e-3);
    let vcell = packing.lxy * packing.lxy * packing.lz;
    let go = isolated::measure(&scene, vcell, info.phi_achieved, info.r_sauter_mm * 1e-3, a.usize("grain-rays", 400), 99);
    let grain_continuum = Continuum { extinction: go.extinction, g: go.g, absorption: optics.k_ice * (go.b * info.phi_achieved) };
    eprintln!(
        "  isolated grains: extinction {:.4} c/r_sauter (3/4 expected), g {:.4}, B {:.4}; production: 1.5 c/r, g {}, B {}",
        go.extinction * info.r_sauter_mm * 1e-3 / info.phi_achieved, go.g, go.b, optics.g, optics.absorption_enhancement
    );
    // The deep medium below the explicit region: the production numbers or the isolated-grain ones.
    let tail = match a.str("tail", "grain").as_str() {
        "grain" => Some(grain_continuum),
        "production" => Some(continuum),
        "none" => None,
        other => panic!("--tail {other}: use grain, production or none"),
    };
    let medium = Medium { scene, optics, tail };
    Built { spec, medium, info, continuum, grain_continuum, grain_optics: go, lxy: packing.lxy }
}

pub fn out_dir(a: &Args) -> std::path::PathBuf {
    let d = a.str("out", concat!(env!("CARGO_MANIFEST_DIR"), "/../out/snow-grains"));
    std::fs::create_dir_all(&d).expect("create output directory");
    d.into()
}

pub fn write_json(a: &Args, name: &str, v: &serde_json::Value) {
    let path = out_dir(a).join(name);
    std::fs::write(&path, serde_json::to_string_pretty(v).unwrap()).expect("write report");
    eprintln!("wrote {}", path.display());
}

/// Running sums for a mean and its standard error.
#[derive(Default, Clone, Copy)]
pub struct Acc {
    pub n: f64,
    pub s: f64,
    pub q: f64,
}

impl Acc {
    pub fn add(&mut self, x: f64) {
        self.s += x;
        self.q += x * x;
    }
    /// Mean over `n` trials (n counts every trial, including those that added nothing).
    pub fn mean(&self) -> f64 {
        self.s / self.n
    }
    pub fn stderr(&self) -> f64 {
        ((self.q / self.n - self.mean().powi(2)).max(0.0) / (self.n - 1.0)).sqrt()
    }
}
