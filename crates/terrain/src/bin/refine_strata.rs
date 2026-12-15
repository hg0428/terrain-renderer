//! Author structurally coupled sedimentary terrain before snow transport: resistance-driven
//! differential erosion plus angle-of-repose talus relaxation over the raw survey, using the
//! same two-tier formation field the rock shader evaluates. Replaces the ad-hoc additive
//! overlay of `refine-limestone` for stratified lithologies (`docs/plans/rock-realism.md`
//! Phase 2). Both the simulator and the cube-sphere cooker sample the written north-up
//! regional raster.
use std::{env, fs, io, path::Path};

use serde::{Deserialize, Serialize};
use terrain::refine::{StructuralGrid, StructuralParams, refine_structural};
use terrain::regional::RegionalHeightmap;
use terrain::strata::{MaterialFrame, StrataField};

const RADIUS: f64 = 6_371_000.0;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    /// Raster crop [west, south, east, north] in EPSG:4326 degrees.
    bounds: [f64; 4],
    /// Raster frame origin [lon, lat] in degrees (row/column metric reference latitude).
    origin: [f64; 2],
    /// Alpine material anchor [lon, lat] in degrees. This MUST match the scene's `alpine`
    /// object: the shader builds its material frame at that anchor, and coupling breaks
    /// wherever the frames disagree.
    anchor: [f64; 2],
    /// Target grid spacing in metres.
    spacing_m: f64,
    /// Rock preset id from `material::rock_model::rock_preset` (e.g. "sandstone").
    rock_preset: String,
    /// Override for the loose-debris angle of repose in degrees; defaults to the preset's
    /// `repose_cos` so geometry and shader debris burial agree exactly.
    #[serde(default)]
    repose_deg: Option<f64>,
    /// Bedrock limiting slope angle in degrees at resistance 0.
    #[serde(default = "default_min_angle")]
    min_angle_deg: f32,
    /// Bedrock limiting slope angle in degrees at resistance 1.
    #[serde(default = "default_max_angle")]
    max_angle_deg: f32,
    /// Exponent of the resistance-to-angle mapping.
    #[serde(default = "default_angle_power")]
    angle_power: f32,
    /// Fraction of freshly eroded bedrock mass retained as debris.
    #[serde(default = "default_retention")]
    retention: f32,
    /// Per-pair Courant fraction of one relaxation iteration.
    #[serde(default = "default_cfl")]
    cfl: f32,
    /// Relaxation iteration cap.
    #[serde(default = "default_max_iterations")]
    max_iterations: u32,
    /// Convergence error norm in metres: maximum per-cell height change of one iteration.
    #[serde(default = "default_tolerance")]
    tolerance_m: f64,
    /// Raster-edge transport fade width in metres.
    #[serde(default = "default_edge_fade")]
    edge_fade_m: f32,
    /// Bedrock z change in metres triggering formation re-evaluation.
    #[serde(default = "default_z_refresh")]
    z_refresh_m: f32,
    /// Debris thickness in metres over which the limiting slope relaxes fully to repose.
    #[serde(default = "default_debris_transition")]
    debris_transition_m: f32,
    /// Transport coefficient of resistance-0 bare bedrock as a fraction of debris speed.
    #[serde(default = "default_erod_scale")]
    bedrock_erod_scale: f32,
    /// Exponent of the erodibility curve `(1 - resistance)^power`.
    #[serde(default = "default_erod_power")]
    bedrock_erod_power: f32,
    /// Sub-threshold weathering creep fraction for bare bedrock.
    #[serde(default = "default_creep")]
    bedrock_creep: f32,
    /// Extra exported-fines fraction of creep flux relative to retention.
    #[serde(default = "default_creep_fines_loss")]
    creep_fines_loss: f32,
}

fn default_min_angle() -> f32 {
    45.0
}
fn default_max_angle() -> f32 {
    87.0
}
fn default_angle_power() -> f32 {
    1.5
}
fn default_retention() -> f32 {
    0.75
}
fn default_cfl() -> f32 {
    0.5
}
fn default_max_iterations() -> u32 {
    3000
}
fn default_tolerance() -> f64 {
    5e-4
}
fn default_edge_fade() -> f32 {
    200.0
}
fn default_z_refresh() -> f32 {
    0.05
}
fn default_debris_transition() -> f32 {
    0.4
}
/// Weakest bare bedrock erodes at 5% of the debris sliding speed; massive units are orders
/// of magnitude slower still. Detachment-limited erosion is what keeps the relaxation from
/// demolishing non-equilibrium cliff topography.
fn default_erod_scale() -> f32 {
    0.05
}
fn default_erod_power() -> f32 {
    2.0
}
/// Weak units must recede even on moderate slopes or no differential-erosion structure
/// develops; 2% of the pair height difference per iteration at full erodibility.
fn default_creep() -> f32 {
    0.25
}
/// Weathering products are mostly washout fines, not talus: 65% of the creep-retained mass
/// leaves the region, so strong differential erosion does not flood the massif with debris.
fn default_creep_fines_loss() -> f32 {
    0.65
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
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
            || self.rock_preset.trim().is_empty()
        {
            return Err(invalid("invalid structural recipe bounds or spacing"));
        }
        let size = RADIUS / self.spacing_m;
        let width = ((e - w).to_radians() * size * lat.to_radians().cos()).ceil() as usize;
        let height = ((n - s).to_radians() * size).ceil() as usize;
        if width < 8 || height < 8 || width.checked_mul(height).is_none() {
            return Err(invalid("invalid structural raster extent"));
        }
        Ok((width, height))
    }

    fn params(&self, repose_cos: f32) -> io::Result<StructuralParams> {
        let repose_tan = if let Some(deg) = self.repose_deg {
            if !(5.0..60.0).contains(&deg) {
                return Err(invalid("repose angle outside [5, 60) degrees"));
            }
            (deg as f32).to_radians().tan()
        } else {
            if !(0.5..1.0).contains(&repose_cos) {
                return Err(invalid("rock preset carries no usable repose_cos"));
            }
            repose_cos.acos().tan()
        };
        Ok(StructuralParams {
            repose_tan,
            min_angle_deg: self.min_angle_deg,
            max_angle_deg: self.max_angle_deg,
            angle_power: self.angle_power,
            retention: self.retention,
            cfl: self.cfl,
            max_iterations: self.max_iterations,
            tolerance_m: self.tolerance_m,
            edge_fade_m: self.edge_fade_m,
            z_refresh_m: self.z_refresh_m,
            debris_transition_m: self.debris_transition_m,
            bedrock_erod_scale: self.bedrock_erod_scale,
            bedrock_erod_power: self.bedrock_erod_power,
            bedrock_creep: self.bedrock_creep,
            creep_fines_loss: self.creep_fines_loss,
        })
    }
}

/// Builds the metric structural grid over the recipe crop: bicubic survey heights at pixel
/// centers plus per-cell coefficients of the shader's exact material frame at the anchor.
fn build_grid(
    recipe: &Recipe,
    source: &RegionalHeightmap,
    width: usize,
    height: usize,
) -> io::Result<StructuralGrid> {
    let [w, s, e, n] = recipe.bounds.map(f64::to_radians);
    let [alon, alat] = recipe.anchor;
    let frame = MaterialFrame::new(alon, alat, RADIUS)
        .ok_or_else(|| invalid("invalid alpine material anchor"))?;
    // Metric cell size: row spacing is exact everywhere; column spacing uses the origin
    // latitude and varies by less than 5e-4 across the few kilometres of a crop.
    let lat0 = recipe.origin[1].to_radians();
    let spacing_x = ((e - w) * RADIUS * lat0.cos() / width as f64) as f32;
    let spacing_y = ((n - s) * RADIUS / height as f64) as f32;
    let cells = width * height;
    let mut heights = Vec::with_capacity(cells);
    let mut base = Vec::with_capacity(cells);
    let mut vertical = Vec::with_capacity(cells);
    for j in 0..height {
        let lat = n - (n - s) * (j as f64 + 0.5) / height as f64;
        for i in 0..width {
            let lon = w + (e - w) * (i as f64 + 0.5) / width as f64;
            let dir = MaterialFrame::direction(lon, lat);
            let z = source
                .survey_height(dir)
                .ok_or_else(|| {
                    invalid("survey must cover the structural crop without gaps")
                })?;
            heights.push(z);
            let (b, v) = frame.position_coefficients(dir);
            base.push(b);
            vertical.push(v);
        }
    }
    Ok(StructuralGrid {
        width,
        height,
        spacing_x,
        spacing_y,
        heights,
        base,
        vertical,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [input, config, output] = args.as_slice() else {
        return Err("usage: refine-strata SOURCE.f32 RECIPE.json OUTPUT.f32".into());
    };
    let path = Path::new(output);
    let meta = path.with_extension("json");
    if path.extension().is_none_or(|e| e != "f32") || path.exists() || meta.exists() {
        return Err("choose an unused .f32 output and sidecar".into());
    }
    let source = RegionalHeightmap::load(Path::new(input))?;
    let recipe: Recipe = serde_json::from_slice(&fs::read(config)?)?;
    let descriptor = material::rock_model::rock_preset(&recipe.rock_preset)
        .ok_or_else(|| invalid("unknown rock preset"))?;
    let field = StrataField::new(&descriptor)
        .ok_or_else(|| invalid("rock preset carries no stratified bedding"))?;
    let params = recipe.params(descriptor.repose_cos)?;
    params.validate().map_err(|e| invalid(&e))?;
    let (width, height) = recipe.dimensions()?;
    let started = std::time::Instant::now();
    let mut grid = build_grid(&recipe, &source, width, height)?;
    println!(
        "built {width} x {height} structural grid in {:.1}s; relaxing",
        started.elapsed().as_secs_f64()
    );
    let (report, debris) = refine_structural(&mut grid, &field, &params)
        .map_err(|e| invalid(&e))?;
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "converged={} iterations={} final norm {:.3e} m, active cells {} in {:.1}s",
        report.converged, report.iterations, report.final_max_delta_m, report.final_active_cells,
        elapsed
    );
    println!(
        "moved {:.3e} m^3, exported {:.3e} m^3, net {:.3e} m^3 (balance residual {:.3e})",
        report.moved_m3,
        report.exported_m3,
        report.net_volume_m3,
        report.net_volume_m3 + report.exported_m3
    );
    println!(
        "erosion max {:.2} m, deposition max {:.2} m, debris cover {:.1}% mean {:.2} m",
        report.max_erosion_m,
        report.max_deposition_m,
        report.debris_cover_fraction * 100.0,
        report.mean_debris_m
    );
    println!("slope by resistance, all bedrock / steeper than 30 deg (centre, deg, cells):");
    for &(centre, slope, count) in &report.slope_by_resistance {
        let steep = report
            .steep_slope_by_resistance
            .iter()
            .find(|(c, _, _)| (c - centre).abs() < 1e-6)
            .map(|&(_, s, n)| (s, n));
        match steep {
            Some((ss, sn)) => println!(
                "  r {centre:.2}: {slope:5.1} deg ({count}) | steep {ss:5.1} deg ({sn})"
            ),
            None => println!("  r {centre:.2}: {slope:5.1} deg ({count}) | steep —"),
        }
    }
    let mut samples: Vec<f32> = grid.heights.iter().map(|&z| z as f32).collect();
    for z in &mut samples {
        *z = f32::from_bits(z.to_bits().to_le());
    }
    let bytes = bytemuck::cast_slice(&samples);
    let sidecar = serde_json::json!({
        "version": 1, "coordinate_system": "EPSG:4326", "units": "m",
        "width": width, "height": height, "bounds": recipe.bounds,
        "source": format!("Structural strata refinement v1 over {}", source.source()),
        "recipe": recipe,
        "structural": {
            "converged": report.converged,
            "iterations": report.iterations,
            "final_max_delta_m": report.final_max_delta_m,
            "convergence": report.convergence,
            "moved_m3": report.moved_m3,
            "exported_m3": report.exported_m3,
            "net_volume_m3": report.net_volume_m3,
            "max_erosion_m": report.max_erosion_m,
            "max_deposition_m": report.max_deposition_m,
            "debris_cover_fraction": report.debris_cover_fraction,
            "mean_debris_m": report.mean_debris_m,
            "slope_by_resistance": report.slope_by_resistance,
            "steep_slope_by_resistance": report.steep_slope_by_resistance,
            "resistance_evaluations": report.resistance_evaluations,
            "elapsed_seconds": elapsed,
        },
        "crc32": crc32fast::hash(bytes),
    });
    fs::write(path, bytes)?;
    fs::write(meta, serde_json::to_vec_pretty(&sidecar)?)?;

    // The loose-debris thickness layer: the physical burial depth the surface shading keys on
    // (`docs/plans/rock-realism.md` Phase 2). Written as a sibling raster so the cook/shader
    // integration can consume it as a first-class terrain channel.
    let debris_path = path.with_file_name(format!(
        "{}-debris.f32",
        path.file_stem().and_then(|s| s.to_str()).unwrap_or("output")
    ));
    if debris_path.exists() || debris_path.with_extension("json").exists() {
        return Err("choose an unused debris output and sidecar".into());
    }
    let mut debris_samples = debris.clone();
    for z in &mut debris_samples {
        *z = f32::from_bits(z.to_bits().to_le());
    }
    let debris_bytes = bytemuck::cast_slice(&debris_samples);
    let debris_sidecar = serde_json::json!({
        "version": 1, "coordinate_system": "EPSG:4326", "units": "m",
        "width": width, "height": height, "bounds": recipe.bounds,
        "source": format!("Structural debris thickness v1 over {}", source.source()),
        "crc32": crc32fast::hash(debris_bytes),
    });
    fs::write(&debris_path, debris_bytes)?;
    fs::write(debris_path.with_extension("json"), serde_json::to_vec_pretty(&debris_sidecar)?)?;
    println!(
        "{width} x {height} structurally refined samples (+ {} debris layer)",
        debris_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Catches recipe/schema drift that would silently drop the coupling-critical anchor:
    // the recipe must round-trip every structural knob and reject unknown fields.
    #[test]
    fn recipe_round_trips_and_validates() {
        let text = r#"{
            "bounds": [11.653, 46.443, 11.687, 46.467],
            "origin": [11.67, 46.455],
            "anchor": [11.67, 46.455],
            "spacing_m": 1.0,
            "rock_preset": "sandstone"
        }"#;
        let recipe: Recipe = serde_json::from_str(text).unwrap();
        let (width, height) = recipe.dimensions().unwrap();
        assert_eq!((width, height), (2605, 2669));
        let descriptor = material::rock_model::rock_preset(&recipe.rock_preset).unwrap();
        let params = recipe.params(descriptor.repose_cos).unwrap();
        params.validate().unwrap();
        // Default repose derives from the preset's repose_cos: tan(acos(0.829)) ~ 34 deg.
        let expected = descriptor.repose_cos.acos().tan();
        assert!((params.repose_tan - expected).abs() < 1e-6);
        assert!(serde_json::from_str::<Recipe>(&text.replace("1.0,", "1.0,\n\"bogus\": 1,")).is_err());
    }
}
