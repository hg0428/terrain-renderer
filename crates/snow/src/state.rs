//! Snow column state and exact producer-side mass/depth semantics.
//!
//! The simulation tracks mass per horizontal square metre separately from bulk density. Depth is
//! always derived as `mass / density`; compaction therefore lowers the surface without losing mass.
//! The renderer receives only the four `terrain::SnowState` channels after this physical state has
//! been baked on the connected grid.

use std::sync::Arc;

use terrain::SnowState;

use crate::grid::{TerrainGrid, bilinear_cell_weights};

/// Minimum density accepted for a snowy column. Loose avalanche snow can be lighter than settled
/// snow, but zero or negative density is never physical.
pub const MIN_DENSITY_KG_M3: f64 = 20.0;
/// Density of pore-free ice. Compaction models may approach but not cross this value.
pub const ICE_DENSITY_KG_M3: f64 = 917.0;

/// Mutable snow columns in the connected simulation domain. All arrays use the terrain grid's
/// south-to-north row-major cell order.
#[derive(Debug, Clone)]
pub struct SnowColumns {
    /// Mass per horizontal area, kg/m².
    pub mass_kg_m2: Vec<f64>,
    /// Bulk density, kg/m³. Meaningful only where mass is positive.
    pub density_kg_m3: Vec<f64>,
    /// Effective optical grain radius in metres.
    pub grain_radius_m: Vec<f64>,
    /// Crust coverage in `[0, 1]`.
    pub crust: Vec<f64>,
}

impl SnowColumns {
    /// Allocates empty columns for `len` grid cells.
    pub fn empty(len: usize) -> Self {
        Self {
            mass_kg_m2: vec![0.0; len],
            density_kg_m3: vec![0.0; len],
            grain_radius_m: vec![0.0; len],
            crust: vec![0.0; len],
        }
    }

    /// Number of columns.
    pub fn len(&self) -> usize {
        self.mass_kg_m2.len()
    }

    /// Whether there are no columns. Always false for a non-empty grid.
    pub fn is_empty(&self) -> bool {
        self.mass_kg_m2.is_empty()
    }

    /// Depth in metres at one cell. Bare cells have exactly zero depth.
    pub fn depth(&self, index: usize) -> f64 {
        let mass = self.mass_kg_m2[index];
        if mass > 0.0 {
            mass / self.density_kg_m3[index]
        } else {
            0.0
        }
    }

    /// Adds snow mass with its own physical properties. Volume mixing is exact for the vertical
    /// column model: total mass divided by the sum of old and added volumes is the new bulk density.
    pub fn add_mass(
        &mut self,
        index: usize,
        mass_add: f64,
        density_add: f64,
        grain_add: f64,
        crust_add: f64,
    ) {
        if mass_add <= 0.0 {
            return;
        }
        debug_assert!(mass_add.is_finite());
        debug_assert!(density_add > 0.0 && density_add.is_finite());
        debug_assert!(grain_add > 0.0 && grain_add.is_finite());
        debug_assert!((0.0..=1.0).contains(&crust_add));
        let old_mass = self.mass_kg_m2[index];
        if old_mass <= 0.0 {
            self.mass_kg_m2[index] = mass_add;
            self.density_kg_m3[index] = density_add;
            self.grain_radius_m[index] = grain_add;
            self.crust[index] = crust_add;
            return;
        }
        let total_mass = old_mass + mass_add;
        let volume = old_mass / self.density_kg_m3[index] + mass_add / density_add;
        self.density_kg_m3[index] = total_mass / volume;
        self.grain_radius_m[index] =
            (old_mass * self.grain_radius_m[index] + mass_add * grain_add) / total_mass;
        self.crust[index] = (old_mass * self.crust[index] + mass_add * crust_add) / total_mass;
        self.mass_kg_m2[index] = total_mass;
    }

    /// Removes up to `mass_remove` kg/m² and returns the exact amount removed. Density and surface
    /// state represent the remaining column and therefore do not change under uniform removal.
    pub fn remove_mass(&mut self, index: usize, mass_remove: f64) -> f64 {
        if mass_remove <= 0.0 {
            return 0.0;
        }
        let old = self.mass_kg_m2[index];
        let removed = old.min(mass_remove);
        let remaining = old - removed;
        self.mass_kg_m2[index] = remaining;
        if remaining == 0.0 {
            self.density_kg_m3[index] = 0.0;
            self.grain_radius_m[index] = 0.0;
            self.crust[index] = 0.0;
        }
        removed
    }

    /// Total mass per unit area summed in fixed index order with compensated addition. The state
    /// updates themselves are plain floating-point operations; this function is a measurement of
    /// what is actually present, not a correction applied afterwards.
    pub fn total_mass_per_m2(&self) -> f64 {
        compensated_sum(&self.mass_kg_m2)
    }

    /// Writes compensated per-partition mass-per-area sums in partition order.
    pub fn mass_per_m2_by_partition(&self, partition: &[u32], out: &mut [f64]) {
        out.fill(0.0);
        let mut compensation = vec![0.0; out.len()];
        for (index, &value) in self.mass_kg_m2.iter().enumerate() {
            let p = partition[index] as usize;
            let sum = out[p];
            let t = sum + value;
            if sum.abs() >= value.abs() {
                compensation[p] += (sum - t) + value;
            } else {
                compensation[p] += (value - t) + sum;
            }
            out[p] = t;
        }
        for (sum, correction) in out.iter_mut().zip(compensation) {
            *sum += correction;
        }
    }

    /// Validates finite physical columns. Returns the first offending index and reason.
    pub fn validate(&self) -> Result<(), (usize, &'static str)> {
        for i in 0..self.len() {
            let mass = self.mass_kg_m2[i];
            let density = self.density_kg_m3[i];
            let grain = self.grain_radius_m[i];
            let crust = self.crust[i];
            if !mass.is_finite() || mass < 0.0 {
                return Err((i, "invalid snow mass"));
            }
            if mass == 0.0 {
                if density != 0.0 || grain != 0.0 || crust != 0.0 {
                    return Err((i, "bare snow column has residual optical state"));
                }
            } else {
                if !density.is_finite()
                    || density < MIN_DENSITY_KG_M3
                    || density > ICE_DENSITY_KG_M3
                {
                    return Err((i, "snow density outside physical range"));
                }
                if !grain.is_finite() || grain <= 0.0 {
                    return Err((i, "invalid snow grain radius"));
                }
                if !crust.is_finite() || !(0.0..=1.0).contains(&crust) {
                    return Err((i, "invalid snow crust coverage"));
                }
            }
        }
        Ok(())
    }
}

/// Neumaier compensated summation in deterministic index order.
pub fn compensated_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for &value in values {
        let t = sum + value;
        if sum.abs() >= value.abs() {
            compensation += (sum - t) + value;
        } else {
            compensation += (value - t) + sum;
        }
        sum = t;
    }
    sum + compensation
}

/// Immutable simulated snow on its terrain grid. Quantities are stored at the precision of the
/// terrain surface contract so byte output is exactly what a bake consumes.
#[derive(Debug, Clone)]
pub struct SnowGrid {
    terrain: Arc<TerrainGrid>,
    mass_kg_m2: Vec<f32>,
    density_kg_m3: Vec<f32>,
    grain_radius_m: Vec<f32>,
    crust: Vec<f32>,
}

impl SnowGrid {
    /// Converts mutable columns into the immutable output representation. Columns violating the
    /// physical range are errors rather than being silently clamped.
    pub fn from_columns(terrain: Arc<TerrainGrid>, columns: &SnowColumns) -> Result<Self, String> {
        columns
            .validate()
            .map_err(|(index, reason)| format!("snow column {index}: {reason}"))?;
        if columns.len() != terrain.len() {
            return Err(format!(
                "snow column count {} does not match terrain cell count {}",
                columns.len(),
                terrain.len()
            ));
        }
        let mut mass_kg_m2 = Vec::with_capacity(columns.len());
        let mut density_kg_m3 = Vec::with_capacity(columns.len());
        let mut grain_radius_m = Vec::with_capacity(columns.len());
        let mut crust = Vec::with_capacity(columns.len());
        for i in 0..columns.len() {
            let mass = columns.mass_kg_m2[i];
            if mass == 0.0 {
                mass_kg_m2.push(0.0);
                density_kg_m3.push(0.0);
                grain_radius_m.push(0.0);
                crust.push(0.0);
                continue;
            }
            mass_kg_m2.push(mass as f32);
            density_kg_m3.push(columns.density_kg_m3[i] as f32);
            grain_radius_m.push(columns.grain_radius_m[i] as f32);
            crust.push(columns.crust[i] as f32);
        }
        let grid = Self {
            terrain,
            mass_kg_m2,
            density_kg_m3,
            grain_radius_m,
            crust,
        };
        grid.validate_contract()?;
        Ok(grid)
    }

    /// Constructs from already-quantised arrays. Used by the deterministic file reader.
    pub fn from_quantised_parts(
        terrain: Arc<TerrainGrid>,
        mass_kg_m2: Vec<f32>,
        density_kg_m3: Vec<f32>,
        grain_radius_m: Vec<f32>,
        crust: Vec<f32>,
    ) -> Result<Self, String> {
        let len = terrain.len();
        if mass_kg_m2.len() != len
            || density_kg_m3.len() != len
            || grain_radius_m.len() != len
            || crust.len() != len
        {
            return Err("snow field array lengths do not match the terrain grid".into());
        }
        let grid = Self {
            terrain,
            mass_kg_m2,
            density_kg_m3,
            grain_radius_m,
            crust,
        };
        grid.validate_contract()?;
        Ok(grid)
    }

    /// Connected terrain grid.
    pub fn terrain(&self) -> &TerrainGrid {
        &self.terrain
    }

    /// Mass per horizontal area, row-major.
    pub fn mass_kg_m2(&self) -> &[f32] {
        &self.mass_kg_m2
    }

    /// Bulk density, row-major.
    pub fn density_kg_m3(&self) -> &[f32] {
        &self.density_kg_m3
    }

    /// Effective grain radius, row-major.
    pub fn grain_radius_m(&self) -> &[f32] {
        &self.grain_radius_m
    }

    /// Crust coverage, row-major.
    pub fn crust(&self) -> &[f32] {
        &self.crust
    }

    /// Depth at one cell in metres.
    pub fn depth_at_index(&self, index: usize) -> f32 {
        let mass = self.mass_kg_m2[index];
        if mass > 0.0 {
            mass / self.density_kg_m3[index]
        } else {
            0.0
        }
    }

    /// Depths as a freshly allocated row-major array.
    pub fn depths(&self) -> Vec<f32> {
        (0..self.mass_kg_m2.len())
            .map(|index| self.depth_at_index(index))
            .collect()
    }

    /// Snow state at one grid cell in the exact terrain contract.
    pub fn state_at_index(&self, index: usize) -> SnowState {
        let depth_m = self.depth_at_index(index);
        if depth_m > 0.0 {
            SnowState {
                depth_m,
                density_kg_m3: self.density_kg_m3[index],
                grain_radius_m: self.grain_radius_m[index],
                crust: self.crust[index],
            }
        } else {
            SnowState::BARE
        }
    }

    /// Physically interpolated snow state at metric grid coordinates.
    ///
    /// Mass per area and volume per area (`depth`) are interpolated independently, then density is
    /// recomputed as mass/volume. Grain radius and crust are mass weighted. This avoids treating a
    /// bare neighbour as if it had the snow's density or grain properties.
    pub fn sample(&self, x: f64, y: f64) -> SnowState {
        if !x.is_finite() || !y.is_finite() {
            return SnowState::BARE;
        }
        let taps = bilinear_cell_weights(&self.terrain, x, y);
        let mut mass = 0.0;
        let mut volume = 0.0;
        let mut grain_sum = 0.0;
        let mut crust_sum = 0.0;
        for (tx, ty, weight) in taps {
            if weight == 0.0
                || tx < 0
                || ty < 0
                || tx as usize >= self.terrain.width()
                || ty as usize >= self.terrain.height()
            {
                continue;
            }
            let index = ty as usize * self.terrain.width() + tx as usize;
            let cell_mass = f64::from(self.mass_kg_m2[index]);
            if cell_mass == 0.0 {
                continue;
            }
            let weighted_mass = cell_mass * weight;
            let depth = f64::from(self.depth_at_index(index));
            mass += weighted_mass;
            volume += depth * weight;
            grain_sum += weighted_mass * f64::from(self.grain_radius_m[index]);
            crust_sum += weighted_mass * f64::from(self.crust[index]);
        }
        if mass <= 0.0 || volume <= 0.0 {
            return SnowState::BARE;
        }
        let state = SnowState {
            depth_m: volume as f32,
            density_kg_m3: (mass / volume) as f32,
            grain_radius_m: (grain_sum / mass) as f32,
            crust: (crust_sum / mass).clamp(0.0, 1.0) as f32,
        };
        if state.is_valid() {
            state
        } else {
            SnowState::BARE
        }
    }

    /// Samples the terrain contract at a body-local direction. Outside the connected simulation
    /// domain this returns bare snow state; callers remain responsible for supplying the bare
    /// ground height from their planetary terrain source.
    pub fn sample_direction(&self, direction: glam::DVec3) -> SnowState {
        let Some((x, y)) = self.terrain.project_direction(direction) else {
            return SnowState::BARE;
        };
        if !self.terrain.contains(x, y) {
            return SnowState::BARE;
        }
        self.sample(x, y)
    }

    /// Validates every cell exactly as the terrain asset loader will.
    pub fn validate_contract(&self) -> Result<(), String> {
        for (index, mass) in self.mass_kg_m2.iter().copied().enumerate() {
            let state = self.state_at_index(index);
            if !mass.is_finite() || mass < 0.0 {
                return Err(format!("snow mass at {index} is invalid"));
            }
            if (mass == 0.0) != (state == SnowState::BARE) {
                return Err(format!(
                    "snow mass at {index} is inconsistent with quantised depth/state"
                ));
            }
            if !state.is_valid() {
                return Err(format!("terrain snow state at {index} is invalid"));
            }
        }
        Ok(())
    }
}
