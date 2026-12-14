//! Explicit snow-mass accounting.
//!
//! The ledger records kilograms, not depths. Internal transfer entries are donor/receiver pairs,
//! so a terrain-page diagnostic can close its own budget rather than merely observing the global
//! total. No accounting value is ever used to correct the simulation; it is measurement apparatus.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::state::SnowColumns;

/// Kilogram mass ledger for one simulation run.
#[derive(Debug, Clone)]
pub struct MassLedger {
    cell_area_m2: f64,
    partition_count: usize,
    initial_kg: Vec<f64>,
    snowfall_input_kg: Vec<f64>,
    melt_loss_kg: Vec<f64>,
    wind_export_kg: Vec<f64>,
    gravity_export_kg: Vec<f64>,
    transfer_kg: BTreeMap<(u32, u32), f64>,
}

impl MassLedger {
    /// Starts a zeroed ledger for `partition_count` diagnostic partitions.
    pub fn new(partition_count: usize, cell_area_m2: f64) -> Self {
        Self {
            cell_area_m2,
            partition_count,
            initial_kg: vec![0.0; partition_count],
            snowfall_input_kg: vec![0.0; partition_count],
            melt_loss_kg: vec![0.0; partition_count],
            wind_export_kg: vec![0.0; partition_count],
            gravity_export_kg: vec![0.0; partition_count],
            transfer_kg: BTreeMap::new(),
        }
    }

    /// Number of diagnostic partitions.
    pub fn partition_count(&self) -> usize {
        self.partition_count
    }

    /// Captures initial mass in fixed cell order.
    pub fn capture_initial(&mut self, columns: &SnowColumns, partitions: &[u32]) {
        let mut per_area = vec![0.0; self.partition_count];
        columns.mass_per_m2_by_partition(partitions, &mut per_area);
        for (mass, sum) in self.initial_kg.iter_mut().zip(per_area) {
            *mass = sum * self.cell_area_m2;
        }
    }

    /// Records snowfall input for one cell.
    pub fn record_snowfall(&mut self, partition: u32, mass_per_area: f64) {
        self.snowfall_input_kg[partition as usize] += mass_per_area * self.cell_area_m2;
    }

    /// Records meltwater/runoff loss for one cell.
    pub fn record_melt_loss(&mut self, partition: u32, mass_per_area: f64) {
        self.melt_loss_kg[partition as usize] += mass_per_area * self.cell_area_m2;
    }

    /// Records wind-transported mass crossing the outer simulation boundary.
    pub fn record_wind_export(&mut self, partition: u32, mass_per_area: f64) {
        self.wind_export_kg[partition as usize] += mass_per_area * self.cell_area_m2;
    }

    /// Records gravitational mass crossing the outer simulation boundary.
    pub fn record_gravity_export(&mut self, partition: u32, mass_per_area: f64) {
        self.gravity_export_kg[partition as usize] += mass_per_area * self.cell_area_m2;
    }

    /// Records an internal mass transfer. Donor and receiver are diagnostic partition indices.
    /// Equal partitions are not stored because they cannot affect either budget.
    pub fn record_transfer(&mut self, donor: u32, receiver: u32, mass_per_area: f64) {
        if donor == receiver || mass_per_area == 0.0 {
            return;
        }
        *self.transfer_kg.entry((donor, receiver)).or_insert(0.0) +=
            mass_per_area * self.cell_area_m2;
    }

    /// Measures final mass per partition in fixed cell order and produces the immutable report.
    pub fn finalize(
        &self,
        columns: &SnowColumns,
        partitions: &[u32],
        partition_names: &[String],
    ) -> MassBudgetReport {
        let mut final_per_area = vec![0.0; self.partition_count];
        columns.mass_per_m2_by_partition(partitions, &mut final_per_area);
        let final_kg = final_per_area
            .into_iter()
            .map(|mass| mass * self.cell_area_m2)
            .collect::<Vec<_>>();
        let mut inbound = vec![0.0; self.partition_count];
        let mut outbound = vec![0.0; self.partition_count];
        for (&(from, to), &mass) in &self.transfer_kg {
            outbound[from as usize] += mass;
            inbound[to as usize] += mass;
        }

        let mut partitions_out = Vec::with_capacity(self.partition_count);
        let mut worst_abs_error = 0.0f64;
        let mut worst_index = 0usize;
        for index in 0..self.partition_count {
            let expected = self.initial_kg[index] + self.snowfall_input_kg[index]
                - self.melt_loss_kg[index]
                - self.wind_export_kg[index]
                - self.gravity_export_kg[index]
                + inbound[index]
                - outbound[index];
            let error = final_kg[index] - expected;
            if error.abs() > worst_abs_error {
                worst_abs_error = error.abs();
                worst_index = index;
            }
            partitions_out.push(PartitionMassBudget {
                partition: index as u32,
                name: partition_names
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| index.to_string()),
                initial_kg: self.initial_kg[index],
                snowfall_input_kg: self.snowfall_input_kg[index],
                melt_loss_kg: self.melt_loss_kg[index],
                wind_export_kg: self.wind_export_kg[index],
                gravity_export_kg: self.gravity_export_kg[index],
                boundary_inflow_kg: inbound[index],
                boundary_outflow_kg: outbound[index],
                final_kg: final_kg[index],
                closure_error_kg: error,
            });
        }

        let sum = |values: &[f64]| values.iter().copied().sum::<f64>();
        let initial = sum(&self.initial_kg);
        let snowfall = sum(&self.snowfall_input_kg);
        let melt = sum(&self.melt_loss_kg);
        let wind_export = sum(&self.wind_export_kg);
        let gravity_export = sum(&self.gravity_export_kg);
        let final_mass = sum(&final_kg);
        let expected = initial + snowfall - melt - wind_export - gravity_export;
        let global_error = final_mass - expected;
        MassBudgetReport {
            initial_kg: initial,
            snowfall_input_kg: snowfall,
            melt_loss_kg: melt,
            wind_export_kg: wind_export,
            gravity_export_kg: gravity_export,
            final_kg: final_mass,
            expected_final_kg: expected,
            closure_error_kg: global_error,
            closure_error_relative: global_error.abs() / expected.abs().max(1.0),
            worst_partition_index: worst_index as u32,
            worst_partition_closure_error_kg: worst_abs_error,
            partitions: partitions_out,
        }
    }
}

/// Per-partition mass budget. Boundary inflow/outflow are transport across diagnostic partition
/// edges, not physical loss unless they belong to the outer-domain export rows above.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionMassBudget {
    /// Numeric partition index.
    pub partition: u32,
    /// Human-readable cooked tile or regular-grid name.
    pub name: String,
    /// Mass at the start of simulation.
    pub initial_kg: f64,
    /// Snowfall input inside this partition.
    pub snowfall_input_kg: f64,
    /// Meltwater/evaporation loss inside this partition.
    pub melt_loss_kg: f64,
    /// Wind transport leaving the whole simulation domain from this partition.
    pub wind_export_kg: f64,
    /// Gravitational transport leaving the whole simulation domain from this partition.
    pub gravity_export_kg: f64,
    /// Internal transport entering across diagnostic partition edges.
    pub boundary_inflow_kg: f64,
    /// Internal transport leaving across diagnostic partition edges.
    pub boundary_outflow_kg: f64,
    /// Measured final mass.
    pub final_kg: f64,
    /// `final - (initial + snowfall - melt - exports + inflow - outflow)`.
    pub closure_error_kg: f64,
}

/// Immutable mass conservation report for one simulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MassBudgetReport {
    /// Initial mass over the connected domain.
    pub initial_kg: f64,
    /// Total snowfall input.
    pub snowfall_input_kg: f64,
    /// Total melt/runoff loss.
    pub melt_loss_kg: f64,
    /// Wind transport across the outer boundary.
    pub wind_export_kg: f64,
    /// Avalanche/sloughing transport across the outer boundary.
    pub gravity_export_kg: f64,
    /// Measured final mass.
    pub final_kg: f64,
    /// Expected final mass from inputs and exports.
    pub expected_final_kg: f64,
    /// Final minus expected mass.
    pub closure_error_kg: f64,
    /// Absolute closure error divided by expected mass (with a one-kilogram floor).
    pub closure_error_relative: f64,
    /// Partition with the largest absolute closure error.
    pub worst_partition_index: u32,
    /// Largest absolute per-partition closure error.
    pub worst_partition_closure_error_kg: f64,
    /// All partition budgets in stable numeric order.
    pub partitions: Vec<PartitionMassBudget>,
}
