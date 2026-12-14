//! Author a local fractured-bedrock overlay before snow transport. Both the simulator
//! and the cube-sphere cooker sample this same north-up regional raster.
use std::{env, fs, io, path::Path};

use glam::{DVec3, Vec2, Vec3};
use material::noise::{hash_unit, hash3i, noise3};
use serde::{Deserialize, Serialize};
use terrain::regional::RegionalHeightmap;

const RADIUS: f64 = 6_371_000.0;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    bounds: [f64; 4],
    origin: [f64; 2],
    spacing_m: f64,
    seed: u32,
    max_relief_m: f32,
    bed_spacing_m: f32,
    joint_spacing_m: f32,
    joint_azimuth_deg: f32,
    bed_gradient: [f32; 2],
    #[serde(default)]
    rock_preset: Option<String>,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn ramp(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

// A constant offset inside each block, with narrow weathered transitions
// through the joints. Random block heights prevent repeating identical ribs.
fn blocks(q: Vec2, width: f32, seed: u32) -> f32 {
    let cell = (q - 0.5).floor();
    let f = q - 0.5 - cell;
    let x = ramp(0.5 - width, 0.5 + width, f.x);
    let y = ramp(0.5 - width, 0.5 + width, f.y);
    let value =
        |dx, dy| hash_unit(hash3i(cell.x as i32 + dx, cell.y as i32 + dy, 0, seed)) * 2. - 1.;
    let row = |dy| value(0, dy) * (1. - x) + value(1, dy) * x;
    row(0) * (1. - y) + row(1) * y
}

impl Recipe {
    fn dimensions(&self) -> io::Result<(usize, usize)> {
        let [w, s, e, n] = self.bounds;
        let [lon, lat] = self.origin;
        if !(-180.0..e).contains(&w)
            || e > 180.
            || !(-90.0..n).contains(&s)
            || n > 90.
            || !(w..=e).contains(&lon)
            || !(s..=n).contains(&lat)
            || !(0.1..=5.).contains(&self.spacing_m)
            || !(0.0..=50.).contains(&self.max_relief_m)
            || !(6. * self.spacing_m as f32..=200.).contains(&self.joint_spacing_m)
            || !(6. * self.spacing_m as f32..=200.).contains(&self.bed_spacing_m)
            || !self.bed_gradient.iter().all(|v| v.abs() <= 1.)
            || !self.joint_azimuth_deg.is_finite()
        {
            return Err(invalid(
                "invalid local bounds, relief, or undersampled strata",
            ));
        }
        let size = RADIUS / self.spacing_m;
        let width = ((e - w).to_radians() * size * lat.to_radians().cos()).ceil() as usize;
        let height = ((n - s).to_radians() * size).ceil() as usize;
        if width < 2 || height < 2 || width.checked_mul(height).is_none() {
            return Err(invalid("invalid overlay extent"));
        }
        Ok((width, height))
    }

    fn relief(&self, xy: Vec2, z: f32, slope: f32) -> f32 {
        // Use the survey slope, never the already fractured slope. Leave flats alone.
        let exposed = ramp(0.40, 1.45, slope);
        if exposed == 0. {
            return 0.;
        }
        let p = xy.extend(z);
        let noise = |point: Vec3, salt| noise3(point, self.seed ^ salt).value * 2. - 1.;
        let scale = self.joint_spacing_m;
        let (sin, cos) = self.joint_azimuth_deg.to_radians().sin_cos();
        let axes = Vec2::new(sin, cos);
        let q = Vec2::new(xy.dot(axes), xy.dot(axes.perp())) / scale;
        let warp = Vec2::new(noise(p / (2.5 * scale), 17), noise(p / (1.7 * scale), 29));
        let joints = q * Vec2::new(1., 0.73) + warp * 0.36;
        let width = (self.spacing_m as f32 / scale).max(0.08);
        let pillars = blocks(joints, width, self.seed);
        let fragments = blocks(
            joints * 2.37 + warp,
            (width * 1.7).min(0.45),
            self.seed ^ 193,
        );
        // Resistant beds form shelves. The smoothed step has a continuous
        // periodic residual and tapers out on near-vertical, undersampled beds.
        let bedding = z - xy.dot(self.bed_gradient.into());
        let bed = bedding / self.bed_spacing_m + 0.48 * noise(p / (2.9 * scale), 71);
        // The bounding horizons vary in thickness. Adjacent beds share the
        // same boundary, including across negative coordinates.
        let horizon = |i: f32| i + 0.66 * (hash_unit(hash3i(0, 0, i as i32, self.seed ^ 53)) - 0.5);
        let mut layer = bed.floor();
        if bed < horizon(layer) {
            layer -= 1.;
        }
        if bed >= horizon(layer + 1.) {
            layer += 1.;
        }
        let thickness = horizon(layer + 1.) - horizon(layer);
        let f = (bed - horizon(layer)) / thickness;
        let hardness = ramp(-0.25, 0.55, noise(p / (1.8 * scale), 119));
        let resolved = thickness * self.bed_spacing_m / (slope * self.spacing_m as f32);
        let shelf = (ramp(0.33, 0.67, f) - f) * ramp(2., 5., resolved) * hardness;
        let fabric = self
            .rock_preset
            .as_deref()
            .and_then(material::rock_preset)
            .map(|d| d.fabric)
            .unwrap_or(material::RockFabric::Stratified);
        let (bed_weight, pillar_weight) = match fabric {
            material::RockFabric::Stratified => (1.0, 1.0),
            material::RockFabric::MassiveExfoliating => (0.20, 0.72),
            material::RockFabric::ColumnarVolcanic => (0.35, 1.15),
            material::RockFabric::FoliatedMetamorphic => (0.85, 0.85),
            material::RockFabric::ClasticFragmented => (0.12, 0.55),
        };
        let fracture = 0.55 * pillars * pillar_weight
            + 0.31 * fragments
            + 0.22 * noise(p / (0.62 * scale), 103)
            + 0.17 * noise(p / (0.33 * scale), 107);
        let delta = fracture * self.max_relief_m + shelf * self.bed_spacing_m * 0.56 * bed_weight;
        exposed * delta.clamp(-self.max_relief_m, self.max_relief_m)
    }

    fn generate(&self, source: &RegionalHeightmap) -> io::Result<Vec<f32>> {
        let (width, height) = self.dimensions()?;
        let [w, s, e, n] = self.bounds.map(f64::to_radians);
        let [lon0, lat0] = self.origin.map(f64::to_radians);
        let sample = |v| {
            source.survey_height(v).ok_or_else(|| {
                invalid("survey must cover the crop and 5 m slope stencil without gaps")
            })
        };
        let mut out = Vec::new();
        out.try_reserve_exact(width * height)
            .map_err(io::Error::other)?;
        for j in 0..height {
            let lat = n - (n - s) * (j as f64 + 0.5) / height as f64;
            let (slat, clat) = lat.sin_cos();
            for i in 0..width {
                let lon = w + (e - w) * (i as f64 + 0.5) / width as f64;
                let (slon, clon) = lon.sin_cos();
                let radial = DVec3::new(clon * clat, slon * clat, slat);
                let east = DVec3::new(-slon, clon, 0.);
                let gradient = |axis: DVec3| -> io::Result<f64> {
                    let d = axis * (5. / RADIUS);
                    Ok(
                        (sample((radial + d).normalize())? - sample((radial - d).normalize())?)
                            / 10.,
                    )
                };
                let z = sample(radial)? as f32;
                let slope = gradient(east)?.hypot(gradient(radial.cross(east))?) as f32;
                let xy = Vec2::new(
                    ((lon - lon0) * RADIUS * lat0.cos()) as f32,
                    ((lat - lat0) * RADIUS) as f32,
                );
                out.push(z + self.relief(xy, z, slope));
            }
        }
        Ok(out)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [input, config, output] = args.as_slice() else {
        return Err("usage: refine-limestone SOURCE.f32 RECIPE.json OUTPUT.f32".into());
    };
    let path = Path::new(output);
    let meta = path.with_extension("json");
    if path.extension().is_none_or(|e| e != "f32") || path.exists() || meta.exists() {
        return Err("choose an unused .f32 output and sidecar".into());
    }
    let source = RegionalHeightmap::load(Path::new(input))?;
    let recipe: Recipe = serde_json::from_slice(&fs::read(config)?)?;
    let (width, height) = recipe.dimensions()?;
    let mut samples = recipe.generate(&source)?;
    for z in &mut samples {
        *z = f32::from_bits(z.to_bits().to_le());
    }
    let bytes = bytemuck::cast_slice(&samples);
    let sidecar = serde_json::json!({
        "version": 1, "coordinate_system": "EPSG:4326", "units": "m",
        "width": width, "height": height, "bounds": recipe.bounds,
        "source": format!("Authored limestone relief v1 over {}", source.source()),
        "recipe": recipe, "crc32": crc32fast::hash(bytes),
    });
    fs::write(path, bytes)?;
    fs::write(meta, serde_json::to_vec_pretty(&sidecar)?)?;
    println!("{width} x {height} authored samples");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Recipe {
        serde_json::from_str(include_str!("../../examples/limestone-relief.json")).unwrap()
    }

    // The ledge authoring pass must not terrace flat snowfields or exceed its relief envelope.
    #[test]
    fn respects_slope_and_displacement_bounds() {
        let recipe = example();
        let mut peak = 0.0_f32;
        for i in -1024..1024 {
            let xy = Vec2::new(i as f32 * 0.5, i as f32 * -0.32);
            let z = 2220. + xy.x;
            assert_eq!(recipe.relief(xy, z, 0.2), 0.);
            let delta = recipe.relief(xy, z, 1.5);
            assert!(delta.abs() <= recipe.max_relief_m);
            peak = peak.max(delta.abs());
        }
        assert!(peak > 0.5 * recipe.max_relief_m);
    }

    // Adjacent independently cooked windows must retain a common material phase.
    #[test]
    fn phase_is_independent_of_window_and_block_boundaries_are_continuous() {
        let mut recipe = example();
        let xy = Vec2::new(-83.2, 15.1);
        let h = recipe.relief(xy, 2286., 1.9);
        recipe.bounds[0] -= 0.01;
        assert_eq!(recipe.relief(xy, 2286., 1.9), h);
        for i in -20..20 {
            let p = Vec2::new(i as f32 * 0.5, -0.128);
            let d = Vec2::X * 1e-5;
            assert!((blocks(p + d, 0.08, 42) - blocks(p - d, 0.08, 42)).abs() < 0.001);
        }
    }

    // Catches unbounded relief or broken fabric dispatch when selecting non-limestone rock presets.
    #[test]
    fn rock_preset_fabric_stays_within_relief_envelope() {
        let mut recipe = example();
        for preset in ["granite", "basalt", "sandstone", "gneiss"] {
            recipe.rock_preset = Some(preset.to_owned());
            let delta = recipe.relief(Vec2::new(14.3, -9.7), 2240.0, 1.6);
            assert!(delta.is_finite() && delta.abs() <= recipe.max_relief_m);
        }
    }
}
