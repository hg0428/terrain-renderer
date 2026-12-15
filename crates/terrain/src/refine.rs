//! Structural terrain refinement: lithology-coupled differential erosion and physical
//! angle-of-repose talus relaxation on a metric heightfield grid.
//!
//! This is the generalized successor of the ad-hoc strata math in
//! `crates/terrain/src/bin/refine_limestone.rs` (`docs/plans/rock-realism.md` Phase 2): the
//! erosion resistance field is the same two-tier stratigraphic formation field the rock
//! shader evaluates (`crate::strata`), so cliff risers, benches and talus aprons in the
//! terrain geometry line up with the surface striping instead of draping over a smooth dome.
//!
//! The operator is a resistance-dependent slope-limiting relaxation with downslope transport:
//!
//! - A bedrock surface cell sheds material downslope wherever the slope to a lower neighbour
//!   exceeds its limiting angle `theta(resistance)`, interpolated between `min_angle_deg`
//!   (weakest rock) and `max_angle_deg` (strongest rock), at a detachment rate scaled by
//!   `(1 - resistance)^bedrock_erod_power` — loose debris slides at full transport speed while
//!   massive bedrock barely erodes. The rate contrast is what carves cliff-and-bench
//!   topography as a non-equilibrium landform: resistant units stand as surveyed because
//!   erosion has not had time to strip them, exactly like real massif walls. As erosion lowers
//!   the surface, the resistance of the freshly exposed stratum is re-evaluated, so soft units
//!   strip until a resistant bed armours the surface.
//! - Material moved off a cell is loose debris: it accumulates on lower cells as a tracked
//!   debris layer whose limiting angle relaxes continuously from bedrock strength toward the
//!   angle of repose (the rock descriptor's `repose_cos`) as the mantle thickens over
//!   `debris_transition_m`, filling gullies, saddles and bench treads with talus aprons that
//!   flatten to exactly the angle the shader's debris-burial term keys on. The continuous
//!   transition is both physical (thin regolith inherits bedrock buttressing) and necessary:
//!   a stepped switch makes cells oscillate between armoured and loose states without
//!   converging.
//! - Bare bedrock also weathers below its limiting angle: a sub-threshold creep flux
//!   proportional to the pair height difference (`bedrock_creep`, scaled by the same
//!   erodibility curve). Without it, erosion keys only on lithology-independent slope excess
//!   and the differential signal never develops — weak units must recede even on moderate
//!   slopes for benches to carve. Creep products are mostly washout fines: they keep only
//!   `(1 - creep_fines_loss)` of the usual retained fraction, so strong differential erosion
//!   does not flood the massif with in-transit debris. Over-limit detachment is clastic
//!   rockfall and keeps the full `retention` share.
//! - A `1 - retention` fraction of freshly detached bedrock mass leaves the region as
//!   dissolved/fine load; transport of already-loose debris is fully conserving.
//!
//! Iteration is a parallel Jacobi relaxation. Because of sub-threshold creep the landscape
//! never reaches a true equilibrium: the run is a fixed-duration time slice of landform
//! evolution, and `max_iterations` is the erosion-duration control rather than a numerical
//! cap. What the report calls convergence is the stronger rate-independent condition that no
//! cell anywhere retains resolvable slope excess — reachable only when erosion has stripped
//! everything unstable, which real non-equilibrium topography never does. Mass balance and
//! the slope/resistance coupling statistics are reported in [`RefineReport`].
//!
//! Determinism: every pair flux is a pure function of the immutable iteration state,
//! evaluated identically from both endpoints, so results do not depend on thread count or
//! scheduling. Approximations, stated plainly:
//!
//! - Pair-level retention keys on whether the source surface is loose at the start of the
//!   iteration; a cell that strips its last debris mid-iteration is still accounted as loose
//!   for that iteration. The debris layer is bookkeeping for surface type and burial depth,
//!   not an exact mass partition; ground-surface mass balance is exact up to exported fines.
//! - Transport is damped to zero across the outer `edge_fade_m` of the raster so the refined
//!   surface meets the unrefined base terrain continuously; flux is scaled by the smaller
//!   edge weight of the pair, which slightly over-steepens slopes inside the fade.

use crate::strata::StrataField;
use glam::Vec3;

/// Physical and numerical parameters of one structural refinement run.
#[derive(Clone, Copy, Debug)]
pub struct StructuralParams {
    /// Tangent of the loose-debris angle of repose (rise over run).
    pub repose_tan: f32,
    /// Bedrock limiting slope angle in degrees at resistance 0.
    pub min_angle_deg: f32,
    /// Bedrock limiting slope angle in degrees at resistance 1.
    pub max_angle_deg: f32,
    /// Exponent of the resistance-to-angle mapping (1 = linear; >1 concentrates contrast).
    pub angle_power: f32,
    /// Fraction of freshly eroded bedrock mass retained as debris; the rest is exported.
    pub retention: f32,
    /// Per-pair Courant fraction of one iteration. Multi-neighbour outflux is separately
    /// budget-capped against crossing below the bounding neighbour, so values up to 0.5 are
    /// stable; larger values mostly speed the conveyor along steep paths.
    pub cfl: f32,
    /// Iteration cap. With detachment-limited erosion this is the erosion-duration control:
    /// the run is a time slice of landform evolution, and equilibrium before the cap is a
    /// special case rather than the goal.
    pub max_iterations: u32,
    /// Kept for recipe compatibility; equilibrium is decided by remaining slope excess, not by
    /// a movement norm. Currently unused.
    pub tolerance_m: f64,
    /// Width of the raster-edge fade in metres over which transport ceases, so the frozen
    /// boundary frame never develops a step against the unrefined base terrain.
    pub edge_fade_m: f32,
    /// Bedrock z change in metres triggering re-evaluation of formation resistance.
    pub z_refresh_m: f32,
    /// Debris thickness in metres over which the limiting slope relaxes fully from bedrock
    /// strength to the loose angle of repose.
    pub debris_transition_m: f32,
    /// Transport coefficient of the weakest bare bedrock (resistance 0) as a fraction of the
    /// loose-debris transport speed. Bare bedrock cannot flow; it loses mass only through
    /// detachment (weathering and rockfall), which is slow and resistance-dependent. Without
    /// this, cliffs behave as cohesionless debris and the whole massif demolishes into scree:
    /// real cliff-and-bench topography is a *non-equilibrium* feature, and a relaxation that
    /// lets bedrock slide at debris speed drives everything to its fully relaxed end state.
    pub bedrock_erod_scale: f32,
    /// Exponent of the erodibility curve: transport coefficient of bare bedrock scales with
    /// `(1 - resistance)^power`, so massive units stand while weak units recede — the rate
    /// contrast that carves benches rather than uniform softening.
    pub bedrock_erod_power: f32,
    /// Sub-threshold weathering creep as a fraction of the over-limit detachment driver:
    /// bare bedrock sheds `creep x height difference` per pair even when the slope is within
    /// its limiting angle. Without this, erosion is keyed only to lithology-independent slope
    /// excess and the differential-erosion signal never develops: weak units must recede on
    /// moderate slopes while massive units resist, or no benches form. Debris-mantled cells
    /// are exempt — their full-speed sliding already dominates.
    pub bedrock_creep: f32,
    /// Exported-fines fraction of creep flux relative to `retention`. Weathering creep products
    /// are mostly fine soil and dissolved load that wash out of steep terrain rather than
    /// building talus, while over-limit detachment is clastic rockfall that stays. Without the
    /// split, erosion strong enough to carve benches floods the whole massif with debris.
    pub creep_fines_loss: f32,
}

impl StructuralParams {
    /// Validates finite, physically meaningful parameter ranges.
    pub fn validate(&self) -> Result<(), String> {
        let finite = [
            ("repose_tan", self.repose_tan),
            ("min_angle_deg", self.min_angle_deg),
            ("max_angle_deg", self.max_angle_deg),
            ("angle_power", self.angle_power),
            ("retention", self.retention),
            ("cfl", self.cfl),
            ("edge_fade_m", self.edge_fade_m),
            ("z_refresh_m", self.z_refresh_m),
        ];
        for (name, value) in finite {
            if !value.is_finite() {
                return Err(format!("{name} is not finite"));
            }
        }
        if self.repose_tan <= 0.0 || self.repose_tan > 2.0 {
            return Err("repose_tan outside (0, 2]".into());
        }
        if !(0.0..80.0).contains(&self.min_angle_deg)
            || !(self.min_angle_deg..=89.5).contains(&self.max_angle_deg)
        {
            return Err("bedrock angle range outside (0, 89.5] degrees".into());
        }
        if !(0.25..=4.0).contains(&self.angle_power) {
            return Err("angle_power outside [0.25, 4]".into());
        }
        if !(0.0..=1.0).contains(&self.retention) {
            return Err("retention outside [0, 1]".into());
        }
        if !(0.01..=0.5).contains(&self.cfl) {
            return Err("cfl outside the stable range [0.01, 0.5]".into());
        }
        if self.max_iterations == 0 || !self.tolerance_m.is_finite() || self.tolerance_m <= 0.0 {
            return Err("invalid iteration cap or tolerance".into());
        }
        if self.edge_fade_m < 0.0 || self.z_refresh_m <= 0.0 {
            return Err("invalid edge fade or resistance refresh interval".into());
        }
        if !(0.02..=2.0).contains(&self.debris_transition_m) {
            return Err("debris_transition_m outside [0.02, 2]".into());
        }
        if !(0.001..=1.0).contains(&self.bedrock_erod_scale) {
            return Err("bedrock_erod_scale outside [0.001, 1]".into());
        }
        if !(0.5..=4.0).contains(&self.bedrock_erod_power) {
            return Err("bedrock_erod_power outside [0.5, 4]".into());
        }
        if !(0.0..=0.5).contains(&self.bedrock_creep) {
            return Err("bedrock_creep outside [0, 0.5]".into());
        }
        if !(0.0..=1.0).contains(&self.creep_fines_loss) {
            return Err("creep_fines_loss outside [0, 1]".into());
        }
        Ok(())
    }

    /// Bedrock limiting slope (rise over run) at a formation resistance.
    pub fn bedrock_limit(&self, resistance: f32) -> f32 {
        let degrees = self.min_angle_deg
            + (self.max_angle_deg - self.min_angle_deg) * resistance.powf(self.angle_power);
        degrees.to_radians().tan()
    }
}

/// Debris thicker than this makes the surface loose for transport purposes. Well below the
/// smallest feature the shader's debris burial resolves.
const DEBRIS_SURFACE_M: f32 = 0.05;

/// A row-major metric heightfield grid with per-cell material-frame coefficients.
///
/// `base`/`vertical` give each cell's material-frame position as `base + vertical * h` for
/// surface elevation `h` in metres (see [`crate::strata::MaterialFrame`]). Rows run north to
/// south, columns west to east, matching `RegionalHeightmap`.
pub struct StructuralGrid {
    /// Columns per row.
    pub width: usize,
    /// Rows in the grid.
    pub height: usize,
    /// Column spacing in metres.
    pub spacing_x: f32,
    /// Row spacing in metres.
    pub spacing_y: f32,
    /// Surface elevation per cell in metres, row-major.
    pub heights: Vec<f64>,
    /// Material-frame position coefficients per cell.
    pub base: Vec<[f32; 3]>,
    /// Material-frame direction of increasing elevation per cell.
    pub vertical: Vec<[f32; 3]>,
}

impl StructuralGrid {
    fn validate(&self) -> Result<(), String> {
        let cells = self.width.checked_mul(self.height).unwrap_or(0);
        if self.width < 3
            || self.height < 3
            || cells == 0
            || self.heights.len() != cells
            || self.base.len() != cells
            || self.vertical.len() != cells
        {
            return Err("structural grid dimensions disagree with cell data".into());
        }
        if !self.spacing_x.is_finite()
            || !self.spacing_y.is_finite()
            || self.spacing_x <= 0.0
            || self.spacing_y <= 0.0
        {
            return Err("structural grid spacing is not positive and finite".into());
        }
        if self.heights.iter().any(|h| !h.is_finite()) {
            return Err("structural refinement needs complete survey coverage (no NaNs)".into());
        }
        Ok(())
    }
}

/// Outcome of one structural refinement run, measured on the final grid.
#[derive(Clone, Debug)]
pub struct RefineReport {
    /// Iterations executed.
    pub iterations: u32,
    /// Whether the grid reached equilibrium (no resolvable slope excess anywhere) before the
    /// iteration cap. With detachment-limited erosion, runs that stop at the cap are not
    /// failures but *time slices* of an evolving landform: real cliff-and-bench topography is
    /// a non-equilibrium feature.
    pub converged: bool,
    /// Interior cells still holding resolvable slope excess after the final iteration — the
    /// remaining potential work of the relaxation.
    pub final_active_cells: u64,
    /// Final error norm: maximum absolute per-cell height change of the last iteration.
    pub final_max_delta_m: f64,
    /// Cells whose last-iteration height change exceeded `(1 mm, 1 cm, 10 cm, 1 m)`. Distinguishes
    /// bulk non-convergence (many cells moving) from localized avalanche paths (a few cells moving
    /// fast while the bulk of the raster is at rest).
    pub final_delta_counts: (u64, u64, u64, u64),
    /// Error norm at selected iterations (iteration index, max delta), densely at first then
    /// at powers of two.
    pub convergence: Vec<(u32, f64)>,
    /// Total volume transported downhill, in cubic metres.
    pub moved_m3: f64,
    /// Volume exported from the region as fine/dissolved load, in cubic metres.
    pub exported_m3: f64,
    /// Net volume balance of the raster (final minus input): negative means net erosion, in
    /// cubic metres. Mass conservation requires `net_volume_m3 == -exported_m3` up to
    /// floating-point accumulation order.
    pub net_volume_m3: f64,
    /// Deepest erosion at one cell relative to the input surface, in metres.
    pub max_erosion_m: f64,
    /// Highest deposition at one cell relative to the input surface, in metres.
    pub max_deposition_m: f64,
    /// Fraction of interior cells whose surface is loose debris at the end.
    pub debris_cover_fraction: f32,
    /// Mean surface slope angle in degrees per resistance bin of width 0.1, measured on
    /// exposed-bedrock cells fully inside the edge fade: `(bin centre, mean slope, cells)`.
    /// The direct signature of differential erosion — monotone growth with resistance.
    pub slope_by_resistance: Vec<(f32, f32, u32)>,
    /// The same binning restricted to cells steeper than 30 degrees, where the slope is
    /// transport- or armour-limited rather than inherited from the surveyed valley floors;
    /// gentle substrate dilutes `slope_by_resistance` regardless of lithology.
    pub steep_slope_by_resistance: Vec<(f32, f32, u32)>,
    /// Mean debris thickness over debris-covered interior cells, in metres.
    pub mean_debris_m: f32,
    /// Number of formation resistance evaluations performed.
    pub resistance_evaluations: u64,
}

/// Per-cell structural state that evolves with the relaxation. Grouped so row-parallel
/// mutation touches one array.
#[derive(Clone, Copy)]
struct CellState {
    /// Bedrock resistance of the stratum at the current bedrock surface.
    resistance: f32,
    /// Bedrock limiting slope (rise over run) for that resistance.
    limit: f32,
    /// Bedrock surface elevation at which `resistance` was evaluated.
    eval_z: f64,
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn material_position(base: [f32; 3], vertical: [f32; 3], z: f64) -> Vec3 {
    Vec3::from(base) + Vec3::from(vertical) * z as f32
}

/// Rows grouped per parallel work item. Wide rows make small groups plenty of work; small
/// groups keep load balanced across workers.
const ROWS_PER_CHUNK: usize = 8;

/// Slope excess below which a pair counts as relaxed: 2 mm per cell step is far below anything
/// the cooked mesh or the shader can resolve.
const ACTIVE_EXCESS_M: f32 = 2e-3;
/// Edge-fade weight below which a pair is treated as frozen boundary rather than active work.
const ACTIVE_EDGE_WEIGHT: f32 = 0.05;

/// Per-chunk reduction payload of one flux pass: max height change, volume moved, volume
/// exported, and the count of cells whose change exceeded `(1 mm, 1 cm, 10 cm, 1 m)`.
type FluxStats = (f64, f64, f64, (u64, u64, u64, u64));

/// Re-evaluates the formation resistance of one cell when its bedrock surface moved far
/// enough to possibly cross into another stratum, updating its limiting slope in place.
/// Returns true when the stratum was re-evaluated.
#[inline]
fn refresh_cell(
    cell: &mut CellState,
    bedrock_z: f64,
    base: [f32; 3],
    vertical: [f32; 3],
    field: &StrataField,
    params: &StructuralParams,
) -> bool {
    if !cell.eval_z.is_nan() && (bedrock_z - cell.eval_z).abs() <= f64::from(params.z_refresh_m)
    {
        return false;
    }
    let pos = material_position(base, vertical, bedrock_z);
    let sample = field.sample(pos);
    cell.resistance = sample.resistance;
    cell.eval_z = bedrock_z;
    cell.limit = params.bedrock_limit(sample.resistance);
    true
}

/// Runs resistance-coupled differential erosion and talus relaxation to convergence,
/// overwriting `grid.heights` with the structurally refined surface. Returns the measured
/// outcome and the final loose-debris thickness per cell in metres — the burial layer the
/// surface shading keys on (`docs/plans/rock-realism.md` Phase 2), row-major like the grid.
/// The formation field and the grid's material-frame coefficients must belong to the same
/// rock descriptor whose repose angle `params.repose_tan` reflects, or geometry and shading
/// decouple again.
pub fn refine_structural(
    grid: &mut StructuralGrid,
    field: &StrataField,
    params: &StructuralParams,
) -> Result<(RefineReport, Vec<f32>), String> {
    use rayon::prelude::*;

    grid.validate()?;
    params.validate()?;
    let width = grid.width;
    let height = grid.height;
    let cells_len = width * height;
    let pool = rayon::ThreadPoolBuilder::new()
        .thread_name(|i| format!("strata-refine-{i}"))
        .build()
        .map_err(|e| format!("cannot spawn refinement workers: {e}"))?;
    let initial_heights = grid.heights.clone();

    // Edge fade weight: zero exactly on the boundary frame, one inside the core.
    let mut edge = vec![0.0f32; cells_len];
    {
        let fade_x = (params.edge_fade_m / grid.spacing_x).max(1.0);
        let fade_y = (params.edge_fade_m / grid.spacing_y).max(1.0);
        for row in 0..height {
            let wy = smooth01(row as f32 / fade_y).min(smooth01((height - 1 - row) as f32 / fade_y));
            for col in 0..width {
                let wx = smooth01(col as f32 / fade_x).min(smooth01((width - 1 - col) as f32 / fade_x));
                edge[row * width + col] = wx.min(wy);
            }
        }
    }

    let mut state = vec![
        CellState {
            resistance: 0.5,
            limit: params.bedrock_limit(0.5),
            eval_z: f64::NAN,
        };
        cells_len
    ];
    let mut debris = vec![0.0f32; cells_len];
    let mut h = initial_heights.clone();

    // Neighbour offsets (row, col) and metric distances; diagonals use the exact diagonal
    // length of the cell rectangle.
    let diag = grid.spacing_x.hypot(grid.spacing_y);
    let neighbours: [(isize, isize, f32); 8] = [
        (-1, 0, grid.spacing_y),
        (1, 0, grid.spacing_y),
        (0, -1, grid.spacing_x),
        (0, 1, grid.spacing_x),
        (-1, -1, diag),
        (-1, 1, diag),
        (1, -1, diag),
        (1, 1, diag),
    ];

    // Initial formation resistance at the untouched bedrock surface.
    let mut resistance_evaluations = pool.install(|| {
        state
            .par_chunks_mut(ROWS_PER_CHUNK * width)
            .enumerate()
            .map(|(chunk, states)| {
                let first = chunk * ROWS_PER_CHUNK * width;
                let mut count = 0u64;
                for (offset, cell) in states.iter_mut().enumerate() {
                    let i = first + offset;
                    if refresh_cell(cell, h[i], grid.base[i], grid.vertical[i], field, params) {
                        count += 1;
                    }
                }
                count
            })
            .sum::<u64>()
    });

    let chunk_len = ROWS_PER_CHUNK * width;
    // Per-cell pair coefficient: `cfl_half x transport_rate x budget_scale`, applied to the
    // excess of every downhill pair sourced at the cell. Transport rate interpolates
    // detachment-limited bedrock erosion to full debris sliding by the mantle fraction.
    // `creep_buf` carries the sub-threshold weathering coefficient of bare bedrock.
    let mut coeff_buf = vec![1.0f32; cells_len];
    let mut creep_buf = vec![0.0f32; cells_len];
    let mut delta_h = vec![0.0f64; cells_len];
    let mut delta_debris = vec![0.0f32; cells_len];
    let mut convergence = Vec::new();
    let mut final_delta_counts = (0u64, 0u64, 0u64, 0u64);
    let mut final_active_cells = u64::MAX;
    let mut moved_m3 = 0.0f64;
    let mut exported_m3 = 0.0f64;
    let cell_area = f64::from(grid.spacing_x) * f64::from(grid.spacing_y);
    let mut final_max_delta = 0.0f64;
    let mut iterations = 0u32;
    let mut converged = false;

    for iteration in 0..params.max_iterations {
        iterations = iteration + 1;

        // Pass 0: per-cell pair coefficient — detachment rate times the outflux budget
        // scale. Rate: bare bedrock erodes at `bedrock_erod_scale x (1 - r)^power` of the
        // debris sliding speed; the mantle interpolates continuously. Budget: a cell
        // shedding to several lower neighbours in one iteration must not drop below them
        // (the only slosh mode of this scheme, since pair undershoot below the limiting
        // slope is self-correcting). Both factors are pure functions of the immutable
        // iteration state, so both endpoints of every pair agree bit-for-bit.
        let active_cells: u64 = pool.install(|| {
            coeff_buf
                .par_chunks_mut(chunk_len)
                .zip(creep_buf.par_chunks_mut(chunk_len))
                .enumerate()
                .map(|(chunk, (coeffs, creeps))| {
                    let first_row = chunk * ROWS_PER_CHUNK;
                    let rows_in_chunk = coeffs.len() / width;
                    let repose = params.repose_tan;
                    let cfl_half = params.cfl * 0.5;
                    let erod_scale = params.bedrock_erod_scale;
                    let erod_power = params.bedrock_erod_power;
                    let debris_transition = params.debris_transition_m;
                    let mut active = 0u64;
                    for local_row in 0..rows_in_chunk {
                        let row = first_row + local_row;
                        for col in 0..width {
                            let i = row * width + col;
                            let hi = h[i];
                            let mantle = (debris[i] / debris_transition).clamp(0.0, 1.0);
                            let mantle = mantle * mantle * (3.0 - 2.0 * mantle);
                            let bedrock_rate =
                                erod_scale * (1.0 - state[i].resistance).max(0.0).powf(erod_power);
                            let rate = bedrock_rate * (1.0 - mantle) + mantle;
                            let lim = state[i].limit * (1.0 - mantle) + repose * mantle;
                            let mut raw_total = 0.0f32;
                            let mut max_excess = 0.0f32;
                            let mut cell_active = false;
                            for &(dr, dc, dist) in &neighbours {
                                let r = row as isize + dr;
                                let c = col as isize + dc;
                                if r < 0 || c < 0 || r >= height as isize || c >= width as isize
                                {
                                    continue;
                                }
                                let j = r as usize * width + c as usize;
                                if hi <= h[j] {
                                    continue;
                                }
                                let excess = (hi - h[j]) as f32 - lim * dist;
                                if excess > 0.0 {
                                    raw_total += cfl_half * rate * excess;
                                    max_excess = max_excess.max(excess);
                                    // Counted as remaining work when the excess is
                                    // geomorphically resolvable and the edge fade does not
                                    // nearly freeze the pair. Rate-independent, so slow
                                    // detachment cannot fake convergence.
                                    if excess > ACTIVE_EXCESS_M
                                        && edge[i].min(edge[j]) > ACTIVE_EDGE_WEIGHT
                                    {
                                        cell_active = true;
                                    }
                                }
                            }
                            active += u64::from(cell_active);
                            let budget = 0.5 * max_excess;
                            let budget_scale = if raw_total > budget && raw_total > 0.0 {
                                budget / raw_total
                            } else {
                                1.0
                            };
                            let local = local_row * width + col;
                            coeffs[local] = cfl_half * rate * budget_scale;
                            creeps[local] = cfl_half * bedrock_rate * params.bedrock_creep
                                * (1.0 - mantle) * budget_scale;
                        }
                    }
                    active
                })
                .sum::<u64>()
        });

        // Pass 1: signed pair fluxes per cell against the immutable iteration state. Every
        // pair is evaluated twice (once per endpoint) with identical inputs and operation
        // order, so both endpoints agree bit-for-bit and no synchronisation is needed.
        let stats: Vec<FluxStats> = pool.install(|| {
            delta_h
                .par_chunks_mut(chunk_len)
                .zip(delta_debris.par_chunks_mut(chunk_len))
                .enumerate()
                .map(|(chunk, (dh_chunk, dd_chunk))| {
                    let first_row = chunk * ROWS_PER_CHUNK;
                    let rows_in_chunk = dh_chunk.len() / width;
                    let mut max_delta = 0.0f64;
                    let mut moved = 0.0f64;
                    let mut exported = 0.0f64;
                    let mut counts = (0u64, 0u64, 0u64, 0u64);
                    let repose = params.repose_tan;
                    let retention = params.retention;
                    let debris_transition = params.debris_transition_m;
                    for local_row in 0..rows_in_chunk {
                        let row = first_row + local_row;
                        for col in 0..width {
                            let i = row * width + col;
                            let hi = h[i];
                            let mut dh_i = 0.0f64;
                            let mut dd_i = 0.0f32;
                            for &(dr, dc, dist) in &neighbours {
                                let r = row as isize + dr;
                                let c = col as isize + dc;
                                if r < 0 || c < 0 || r >= height as isize || c >= width as isize
                                {
                                    continue;
                                }
                                let j = r as usize * width + c as usize;
                                if hi == h[j] {
                                    continue;
                                }
                                let (src, dst) = if hi > h[j] { (i, j) } else { (j, i) };
                                // Continuous mantle-strength transition: bare bedrock holds
                                // its resistance limit; a thick loose mantle sits at repose.
                                let mantle =
                                    (debris[src] / debris_transition).clamp(0.0, 1.0);
                                let mantle = mantle * mantle * (3.0 - 2.0 * mantle);
                                let lim = state[src].limit * (1.0 - mantle) + repose * mantle;
                                let diff = (h[src] - h[dst]) as f32;
                                let excess = diff - lim * dist;
                                let drive_over = excess.max(0.0) * coeff_buf[src];
                                let drive_creep = diff * creep_buf[src];
                                let drive = drive_over + drive_creep;
                                if drive <= 0.0 {
                                    continue;
                                }
                                let weight = edge[src].min(edge[dst]);
                                let flux = f64::from(drive) * f64::from(weight);
                                if flux <= 0.0 {
                                    continue;
                                }
                                // Freshly exposed bedrock erosion exports fines; remobilised
                                // debris keeps its mass. Interpolated by the same mantle
                                // fraction the limiting slope uses. The creep fraction of the
                                // flux exports additional fines: weathering products wash out
                                // instead of mantling the massif in transit debris.
                                let rockfall_keeping = f64::from(retention)
                                    + (1.0 - f64::from(retention)) * f64::from(mantle);
                                let creep_keeping = rockfall_keeping
                                    * f64::from(1.0 - params.creep_fines_loss);
                                let keeping = if drive > 0.0 {
                                    (f64::from(drive_over) * rockfall_keeping
                                        + f64::from(drive_creep) * creep_keeping)
                                        / f64::from(drive)
                                } else {
                                    rockfall_keeping
                                };
                                let loose = debris[src] > DEBRIS_SURFACE_M;
                                if src == i {
                                    dh_i -= flux;
                                    if loose {
                                        dd_i -= flux as f32;
                                    }
                                    moved += flux;
                                    exported += flux * (1.0 - keeping);
                                } else {
                                    dh_i += flux * keeping;
                                    dd_i += (flux * keeping) as f32;
                                }
                            }
                            let local = local_row * width + col;
                            dh_chunk[local] = dh_i;
                            dd_chunk[local] = dd_i;
                            let abs = dh_i.abs();
                            max_delta = max_delta.max(abs);
                            counts.0 += u64::from(abs > 1e-3);
                            counts.1 += u64::from(abs > 1e-2);
                            counts.2 += u64::from(abs > 1e-1);
                            counts.3 += u64::from(abs > 1.0);
                        }
                    }
                    (max_delta, moved, exported, counts)
                })
                .collect()
        });

        // `moved`/`exported` count each flux exactly once (on the source side of the pair).
        // Reduction order is fixed by the constant chunk geometry, so reports are exact.
        let mut max_delta = 0.0f64;
        let mut iter_moved = 0.0f64;
        let mut iter_exported = 0.0f64;
        let mut counts = (0u64, 0u64, 0u64, 0u64);
        for (maxd, mv, ex, cc) in stats {
            max_delta = max_delta.max(maxd);
            iter_moved += mv;
            iter_exported += ex;
            counts.0 += cc.0;
            counts.1 += cc.1;
            counts.2 += cc.2;
            counts.3 += cc.3;
        }
        moved_m3 += iter_moved * cell_area;
        exported_m3 += iter_exported * cell_area;
        final_max_delta = max_delta;
        final_delta_counts = counts;
        final_active_cells = active_cells;

        // Pass 2: apply, fused with formation re-evaluation of cells whose bedrock surface
        // just crossed into another stratum. Everything is cell-local, so there are no
        // cross-thread hazards. Debris clamps at zero; the mismatch against bedrock erosion
        // when a loose cell strips completely mid-iteration is the documented approximation.
        resistance_evaluations += pool.install(|| {
            h.par_chunks_mut(chunk_len)
                .zip(debris.par_chunks_mut(chunk_len))
                .zip(state.par_chunks_mut(chunk_len))
                .zip(delta_h.par_chunks(chunk_len))
                .zip(delta_debris.par_chunks(chunk_len))
                .enumerate()
                .map(
                    |(chunk, ((((h_c, deb_c), st_c), dh_c), dd_c))| {
                        let first = chunk * chunk_len;
                        let mut count = 0u64;
                        for offset in 0..h_c.len() {
                            let i = first + offset;
                            h_c[offset] += dh_c[offset];
                            let loose = deb_c[offset] + dd_c[offset];
                            deb_c[offset] = if loose.abs() > 1e-6 { loose.max(0.0) } else { 0.0 };
                            let bedrock_z = h_c[offset] - f64::from(deb_c[offset]);
                            if refresh_cell(
                                &mut st_c[offset],
                                bedrock_z,
                                grid.base[i],
                                grid.vertical[i],
                                field,
                                params,
                            ) {
                                count += 1;
                            }
                        }
                        count
                    },
                )
                .sum::<u64>()
        });

        if iteration < 8 || iterations.is_power_of_two() {
            convergence.push((iteration, max_delta));
        }
        // Equilibrium means no cell has any geomorphically resolvable slope excess left —
        // remaining potential work, not per-iteration movement. Detachment-throttled erosion
        // is slow by design, so a movement-norm test would fake convergence on the first
        // iterations while the whole massif still stands unstable.
        if active_cells == 0 {
            converged = true;
            break;
        }
    }

    grid.heights.clone_from(&h);

    // Measured outcome on the final grid.
    let mut max_erosion = 0.0f64;
    let mut max_deposition = 0.0f64;
    let mut net = 0.0f64;
    for i in 0..cells_len {
        let diff = h[i] - initial_heights[i];
        max_erosion = max_erosion.max(-diff);
        max_deposition = max_deposition.max(diff);
        net += diff;
    }
    let mut bins = [(0.0f64, 0u32); 10];
    let mut steep_bins = [(0.0f64, 0u32); 10];
    let mut debris_covered = 0usize;
    let mut debris_sum = 0.0f64;
    for row in 1..height - 1 {
        for col in 1..width - 1 {
            let i = row * width + col;
            if debris[i] > DEBRIS_SURFACE_M {
                debris_covered += 1;
                debris_sum += f64::from(debris[i]);
                continue;
            }
            if edge[i] < 1.0 {
                continue;
            }
            let dz_dx = (h[i + 1] - h[i - 1]) / (2.0 * f64::from(grid.spacing_x));
            let dz_dy = (h[i + width] - h[i - width]) / (2.0 * f64::from(grid.spacing_y));
            let slope = dz_dx.hypot(dz_dy).atan().to_degrees() as f32;
            let bin = (state[i].resistance * 10.0).floor().clamp(0.0, 9.0) as usize;
            bins[bin].0 += f64::from(slope);
            bins[bin].1 += 1;
            if slope > 30.0 {
                steep_bins[bin].0 += f64::from(slope);
                steep_bins[bin].1 += 1;
            }
        }
    }
    let interior = (width - 2) * (height - 2);

    let report = RefineReport {
        iterations,
        converged,
        final_active_cells,
        final_max_delta_m: final_max_delta,
        final_delta_counts,
        convergence,
        moved_m3,
        exported_m3,
        net_volume_m3: net * cell_area,
        max_erosion_m: max_erosion,
        max_deposition_m: max_deposition,
        debris_cover_fraction: debris_covered as f32 / interior as f32,
        slope_by_resistance: bins
            .iter()
            .enumerate()
            .filter(|&(_, &(_, count))| count > 0)
            .map(|(b, &(sum, count))| {
                (b as f32 / 10.0 + 0.05, (sum / f64::from(count)) as f32, count)
            })
            .collect(),
        steep_slope_by_resistance: steep_bins
            .iter()
            .enumerate()
            .filter(|&(_, &(_, count))| count > 0)
            .map(|(b, &(sum, count))| {
                (b as f32 / 10.0 + 0.05, (sum / f64::from(count)) as f32, count)
            })
            .collect(),
        mean_debris_m: if debris_covered > 0 {
            (debris_sum / debris_covered as f64) as f32
        } else {
            0.0
        },
        resistance_evaluations,
    };
    Ok((report, debris))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strata::StrataField;
    use material::rock_model::rock_preset;

    fn params() -> StructuralParams {
        StructuralParams {
            repose_tan: 34.0f32.to_radians().tan(),
            min_angle_deg: 45.0,
            max_angle_deg: 87.0,
            angle_power: 1.5,
            retention: 0.75,
            cfl: 0.5,
            max_iterations: 4000,
            tolerance_m: 2e-3,
            edge_fade_m: 2.0,
            z_refresh_m: 0.05,
            debris_transition_m: 0.4,
            bedrock_erod_scale: 0.05,
            bedrock_erod_power: 1.5,
            bedrock_creep: 0.02,
            creep_fines_loss: 0.65,
        }
    }

    fn sandstone() -> StrataField {
        StrataField::new(&rock_preset("sandstone").expect("preset")).expect("stratified")
    }

    /// A west-high ramp descending eastward onto flat floor, with simple material
    /// coefficients: position is (col, row, h) in metres, bedding coordinate nearly vertical.
    /// `zbase` is the floor elevation; the ramp crest sits `slope * ramp_cols` above it.
    fn ramp_grid(width: usize, height: usize, ramp_cols: usize, zbase: f64, slope: f64) -> StructuralGrid {
        let cells = width * height;
        let mut heights = Vec::with_capacity(cells);
        let mut base = Vec::with_capacity(cells);
        let mut vertical = Vec::with_capacity(cells);
        for row in 0..height {
            for col in 0..width {
                let rise = slope * ramp_cols.saturating_sub(col) as f64;
                heights.push(zbase + rise);
                base.push([col as f32, row as f32, 0.0]);
                vertical.push([0.0, 0.0, 1.0]);
            }
        }
        StructuralGrid {
            width,
            height,
            spacing_x: 1.0,
            spacing_y: 1.0,
            heights,
            base,
            vertical,
        }
    }

    /// Scans the deterministic sandstone column for a floor elevation whose ramp window holds
    /// at least one weak bed (resistance below `weak`), so coupling tests never depend on
    /// lucky formation placement. Fails loudly if the shader field lost weak beds entirely —
    /// that would itself be a coupling-breaking shader regression.
    fn weak_window_base(field: &StrataField, weak: f32) -> f64 {
        let mut run = 0;
        for k in 0..20000 {
            let z = 1990.0 + k as f32 * 0.1;
            let s = field.sample(Vec3::new(24.0, 12.0, z));
            if s.resistance < weak {
                run += 1;
                if run >= 30 {
                    return z as f64 - 4.0;
                }
            } else {
                run = 0;
            }
        }
        panic!("no sustained weak beds below {weak} in the sandstone column");
    }

    // Catches mass-conservation regressions in the flux bookkeeping: with retention below one
    // the raster must lose exactly the exported volume, never gain mass, and the relaxation
    // must measurably progress. Convergence is *not* asserted: with sub-threshold weathering
    // creep the operator is a fixed-duration landform-evolution time slice by design — an
    // ever-eroding landscape is the correct outcome, not a failure.
    #[test]
    fn relaxation_conserves_mass_and_weak_ramps_erode() {
        let field = sandstone();
        let zbase = weak_window_base(&field, 0.5);
        let mut grid = ramp_grid(48, 24, 32, zbase, 2.0);
        let initial: f64 = grid.heights.iter().sum();
        let (report, _debris) = refine_structural(&mut grid, &field, &params()).expect("refine");
        assert!(report.iterations > 1, "nothing moved in a weak-bed ramp");
        assert!(report.moved_m3 > 0.0);
        let final_sum: f64 = grid.heights.iter().sum();
        let net = final_sum - initial;
        assert!(net <= 1e-6, "the raster gained volume: {net}");
        // Mass balance is exact up to accumulation ordering; demand 0.1% agreement.
        assert!(
            (report.net_volume_m3 + report.exported_m3).abs()
                <= 1e-3 * report.moved_m3.max(1.0) + 1e-6,
            "mass balance net {:.4} vs exported {:.4}",
            report.net_volume_m3,
            report.exported_m3
        );
    }

    // Catches a decoupled resistance drive: on a ramp through the sandstone column, final
    // bedrock slope angles must grow with measured resistance.
    #[test]
    fn resistant_beds_end_up_steeper_than_weak_beds() {
        let field = sandstone();
        let zbase = weak_window_base(&field, 0.5);
        let mut grid = ramp_grid(64, 24, 44, zbase, 2.0);
        let (report, _debris) = refine_structural(&mut grid, &field, &params()).expect("refine");
        let mut weak = 0.0f32;
        let mut strong = 0.0f32;
        let mut weak_n = 0u32;
        let mut strong_n = 0u32;
        for &(centre, slope, count) in &report.slope_by_resistance {
            if centre < 0.55 {
                weak = weak.max(slope);
                weak_n += count;
            }
            if centre > 0.8 {
                strong = strong.max(slope);
                strong_n += count;
            }
        }
        assert!(
            weak_n > 0 && strong_n > 0,
            "coupling statistic empty: {weak_n} weak, {strong_n} strong cells"
        );
        assert!(
            strong > weak + 5.0,
            "slope by resistance not ordered: strong {strong} weak {weak}"
        );
    }

    // Catches talus-accounting regressions: material shed off the ramp must accumulate as
    // loose debris on the flat floor at the toe, never mid-air or uphill.
    #[test]
    fn debris_accumulates_on_the_flat_toe() {
        let field = sandstone();
        let zbase = weak_window_base(&field, 0.5);
        let mut grid = ramp_grid(64, 24, 32, zbase, 2.0);
        let (report, _debris) = refine_structural(&mut grid, &field, &params()).expect("refine");
        assert!(
            report.debris_cover_fraction > 0.0,
            "no debris cover accumulated"
        );
        assert!(report.mean_debris_m > 0.0);
        assert!(
            report.max_deposition_m > 0.5,
            "nothing deposited: max deposition {}",
            report.max_deposition_m
        );
    }

    // Catches angle-mapping regressions: the limiting bedrock slope must sit inside the
    // configured degree range and grow monotonically with resistance.
    #[test]
    fn bedrock_limit_is_monotonic_within_range() {
        let p = params();
        let mut last = 0.0f32;
        for k in 0..=20 {
            let r = k as f32 / 20.0;
            let limit = p.bedrock_limit(r);
            assert!(limit >= last);
            assert!(limit >= p.min_angle_deg.to_radians().tan() - 1e-6);
            assert!(limit <= p.max_angle_deg.to_radians().tan() + 1e-6);
            last = limit;
        }
    }

    // Catches thread-count-dependent results: the relaxation must be bitwise deterministic
    // because pair fluxes are pure functions of the immutable iteration state.
    #[test]
    fn result_is_deterministic_across_runs() {
        let field = sandstone();
        let zbase = weak_window_base(&field, 0.5);
        let mut grid_a = ramp_grid(32, 16, 20, zbase, 2.0);
        let mut grid_b = ramp_grid(32, 16, 20, zbase, 2.0);
        let mut p = params();
        p.max_iterations = 150;
        refine_structural(&mut grid_a, &field, &p).expect("a");
        refine_structural(&mut grid_b, &field, &p).expect("b");
        assert_eq!(grid_a.heights, grid_b.heights);
    }
}
