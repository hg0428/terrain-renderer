//! Fixed, interactive, and terrain-replay capture observability.
//!
//! This module owns PNG sidecar metadata, terrain validation, timing summaries,
//! provenance, and deterministic headless replay capture so `main.rs` can focus
//! on application and window orchestration.

mod replay;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use glam::{DQuat, DVec3, Mat4, Vec3};
use gpu::{Device, MemoryPool, TextureDesc, TextureUsage};
use render_core::{CpuTimes, FrameReport, Projection, SpaceId, Target, determinism::SimTime};
use serde::Serialize;

use crate::planet::{PlanetScene, TerrainView};
use crate::preview::{CAPTURE_FORMAT, Frame, PreviewRenderer, capture_formats};
use crate::scene::Scene;
use crate::{Options, World, alloc};

const CAPTURE_METADATA_SCHEMA: &str = "explorer.capture/v1";
const TERRAIN_REPLAY_TIMESTEP_SECONDS: f64 = 1.0 / 60.0;
// PreviewRenderer currently submits Seed(0) for every Explorer frame. The seed is recorded
// here because render_core::FrameReport does not echo the seed back to the application.
const EXPLORER_FRAME_SEED: u64 = 0;
/// Missed raster pixels may be this percent of the raster geometry. World and match use it.
/// Extra hits are outside the budget: world rays legitimately hit skirt and far tiles the raster
/// did not draw, and a view of empty sky has no raster geometry to miss.
const COVERAGE_MISS_PERCENT: u64 = 1;
/// Frames spent waiting for world-trace tiles before a partial export is refused.
const WORLD_TRACE_WAIT_FRAMES: u32 = 240;
/// Path-traced linear radiance. A miss carries sky radiance, not a geometry mask of zero.
const PATH_RADIANCE_LAYOUT: &str = "image width x height, row-major from the top, 4 little-endian f32 per pixel: linear RGB radiance in nits (not exposed; sky radiance on misses, 0 only when that sky is black or left out), standard error of the mean luminance";

#[derive(Clone, Copy)]
pub(crate) enum CaptureMode {
    Fixed,
    Interactive,
    TerrainFlight,
    TerrainReplay,
}

impl CaptureMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Interactive => "interactive",
            Self::TerrainReplay => "terrain_replay",
            Self::TerrainFlight => "terrain_flight",
        }
    }
}

#[derive(Clone, Serialize)]
struct TerrainReportMetadata {
    drawn: usize,
    deepest: u8,
    selected_deepest: u8,
    selected: usize,
    cost_draws: u64,
    cost_triangles: u64,
    selected_error_pixels: f64,
    declined_splits: usize,
    draw_limited: bool,
    triangle_limited: bool,
    drawn_error_pixels: f64,
    balance_coarsened: usize,
    balance_loss_levels: u8,
    stitched: usize,
    max_stitch_difference: u8,
    requests: usize,
    awaiting_mesh_upload: usize,
    staged_meshes: usize,
    reads: usize,
    failures: usize,
    completed_reads: usize,
    max_read_frames: Option<u64>,
    page_evictions: usize,
    mesh_evictions: usize,
    ready_pages: usize,
    pending_pages: usize,
    failed_pages: usize,
    boundary_upload_bytes: u64,
    upload_bytes: u64,
    refining: bool,
    mesh_bytes: u64,
    resident: usize,
    resident_deepest: u8,
    placement: PlacementMetadata,
}

/// Cell-table use of the terrain's shared grid: cells live and at peak against the cap, the
/// mesh slots that share its buffer, patches declined for want of a cell, and lookup probes.
#[derive(Clone, Serialize)]
struct PlacementMetadata {
    cells_live: u32,
    cells_peak: u32,
    cell_cap: u32,
    mesh_slots: u32,
    declined_patches: u32,
    probe_mean: f32,
    probe_max: u32,
    probe_peak: u32,
}

impl From<terrain::TerrainReport> for TerrainReportMetadata {
    fn from(report: terrain::TerrainReport) -> Self {
        Self {
            drawn: report.drawn,
            deepest: report.deepest,
            selected_deepest: report.selected_deepest,
            selected: report.selected,
            cost_draws: report.cost_draws,
            cost_triangles: report.cost_triangles,
            selected_error_pixels: report.selected_error_pixels,
            declined_splits: report.declined_splits,
            draw_limited: report.draw_limited,
            triangle_limited: report.triangle_limited,
            drawn_error_pixels: report.drawn_error_pixels,
            balance_coarsened: report.balance_coarsened,
            balance_loss_levels: report.balance_loss_levels,
            stitched: report.stitched,
            max_stitch_difference: report.max_stitch_difference,
            requests: report.requests,
            awaiting_mesh_upload: report.awaiting_mesh_upload,
            staged_meshes: report.staged_meshes,
            reads: report.reads,
            failures: report.failures,
            completed_reads: report.completed_reads,
            max_read_frames: report.max_read_frames,
            page_evictions: report.page_evictions,
            mesh_evictions: report.mesh_evictions,
            ready_pages: report.ready_pages,
            pending_pages: report.pending_pages,
            failed_pages: report.failed_pages,
            boundary_upload_bytes: report.boundary_upload_bytes,
            upload_bytes: report.upload_bytes,
            refining: report.refining,
            mesh_bytes: report.mesh_bytes,
            resident: report.resident,
            resident_deepest: report.resident_deepest,
            placement: PlacementMetadata {
                cells_live: report.placement.live,
                cells_peak: report.placement.peak,
                cell_cap: report.placement.cap,
                mesh_slots: report.placement.slots,
                declined_patches: report.placement.declines,
                probe_mean: report.placement.probe_mean,
                probe_max: report.placement.probe_max,
                probe_peak: report.placement.probe_peak,
            },
        }
    }
}

#[derive(Clone, Serialize)]
struct TerrainIssue {
    severity: &'static str,
    code: &'static str,
    detail: String,
}

#[derive(Clone, Serialize)]
struct TerrainValidationMetadata {
    status: &'static str,
    max_drawn_error_pixels: Option<f64>,
    drawn_error_exceeds_threshold: bool,
    total_failure_events: usize,
    selection_draw_level_gap: i32,
    resident_selection_level_gap: i32,
    drawn_below_selected_depth: bool,
    issues: Vec<TerrainIssue>,
}

fn assess_terrain(
    report: terrain::TerrainReport,
    total_failures: usize,
    max_drawn_error_pixels: Option<f64>,
) -> TerrainValidationMetadata {
    let mut issues = Vec::new();
    let error_is_finite = report.drawn_error_pixels.is_finite();
    if !error_is_finite {
        issues.push(TerrainIssue {
            severity: "error",
            code: "drawn_error_not_finite",
            detail: format!(
                "drawn terrain screen error is not finite: {}",
                report.drawn_error_pixels
            ),
        });
    }
    if !report.selected_error_pixels.is_finite() {
        issues.push(TerrainIssue {
            severity: "error",
            code: "selected_error_not_finite",
            detail: format!(
                "selected terrain screen error is not finite: {}",
                report.selected_error_pixels
            ),
        });
    }
    if error_is_finite && report.drawn_error_pixels < 0.0 {
        issues.push(TerrainIssue {
            severity: "error",
            code: "drawn_error_negative",
            detail: format!(
                "drawn terrain screen error is negative: {:.6} px",
                report.drawn_error_pixels
            ),
        });
    }
    if report.selected_error_pixels.is_finite() && report.selected_error_pixels < 0.0 {
        issues.push(TerrainIssue {
            severity: "error",
            code: "selected_error_negative",
            detail: format!(
                "selected terrain screen error is negative: {:.6} px",
                report.selected_error_pixels
            ),
        });
    }
    let exceeds_threshold = max_drawn_error_pixels
        .is_some_and(|limit| error_is_finite && report.drawn_error_pixels > limit);
    if let (Some(limit), true) = (max_drawn_error_pixels, exceeds_threshold) {
        issues.push(TerrainIssue {
            severity: "error",
            code: "drawn_error_exceeds_threshold",
            detail: format!(
                "drawn terrain screen error {:.6} px exceeds the {:.6} px budget",
                report.drawn_error_pixels, limit
            ),
        });
    }
    if total_failures > 0 || report.failed_pages > 0 {
        issues.push(TerrainIssue {
            severity: "error",
            code: "terrain_page_failures",
            detail: format!(
                "{total_failures} terrain page read or validation failures were observed; {} detail pages remain in retry backoff",
                report.failed_pages
            ),
        });
    }
    if report.refining {
        issues.push(TerrainIssue {
            severity: "warning",
            code: "terrain_still_refining",
            detail:
                "terrain detail is still refining; this capture may not show the final resident cut"
                    .into(),
        });
    }
    if report.declined_splits > 0 {
        issues.push(TerrainIssue {
            severity: "warning",
            code: "mesh_capacity",
            detail: format!("{} splits declined to preserve complete terrain coverage", report.declined_splits),
        });
    }
    let settings = terrain::TerrainSettings::default();
    let draw_budget_hit = report.draw_limited;
    let triangle_budget_hit = report.triangle_limited;
    if error_is_finite
        && report.drawn_error_pixels > settings.quality.target_pixels
        && (draw_budget_hit || triangle_budget_hit)
    {
        let saturated = match (draw_budget_hit, triangle_budget_hit) {
            (true, true) => "draw and triangle budgets are",
            (true, false) => "draw budget is",
            (false, true) => "triangle budget is",
            (false, false) => unreachable!(),
        };
        issues.push(TerrainIssue {
            severity: "warning",
            code: "selection_budget_saturated",
            detail: format!(
                "drawn screen error {:.6} px exceeds the {:.6} px quality target while the selection {saturated} saturated",
                report.drawn_error_pixels, settings.quality.target_pixels
            ),
        });
    }
    if report.balance_coarsened > 0 {
        issues.push(TerrainIssue {
            severity: "warning",
            code: "edge_balance_coarsened_selection",
            detail: format!(
                "edge balancing coarsened {} selected patches, losing up to {} quadtree levels",
                report.balance_coarsened, report.balance_loss_levels
            ),
        });
    }
    let resident_selection_level_gap =
        i32::from(report.selected_deepest) - i32::from(report.resident_deepest);
    if report.selected > 0 && resident_selection_level_gap > 0 {
        issues.push(TerrainIssue {
            severity: "warning",
            code: "resident_level_below_selected",
            detail: format!(
                "deepest committed resident level {} is coarser than deepest selected resident level {}",
                report.resident_deepest, report.selected_deepest
            ),
        });
    }
    let selection_draw_level_gap = i32::from(report.selected_deepest) - i32::from(report.deepest);
    let drawn_below_selected_depth = selection_draw_level_gap > 0;
    if drawn_below_selected_depth {
        issues.push(TerrainIssue {
            severity: "warning",
            code: "drawn_level_below_selected",
            detail: format!(
                "deepest drawn level {} is coarser than deepest selected resident level {}",
                report.deepest, report.selected_deepest
            ),
        });
    }
    let has_error = issues.iter().any(|issue| issue.severity == "error");
    let has_warning = issues.iter().any(|issue| issue.severity == "warning");
    TerrainValidationMetadata {
        status: if has_error {
            "failed"
        } else if has_warning {
            "warning"
        } else {
            "passed"
        },
        max_drawn_error_pixels,
        drawn_error_exceeds_threshold: exceeds_threshold,
        total_failure_events: total_failures,
        selection_draw_level_gap,
        resident_selection_level_gap,
        drawn_below_selected_depth,
        issues,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PathCoverageSplit {
    raster: u32,
    traced: u32,
    disagree: u32,
    missed: u32,
    extra: u32,
}

/// Splits `disagree` into raster pixels the rays missed and extra traced hits.
/// `missed + extra = disagree` and `extra - missed = traced - raster`.
fn path_coverage(coverage: trace::Coverage) -> Result<PathCoverageSplit, String> {
    let raster = u64::from(coverage.raster);
    let traced = u64::from(coverage.traced);
    let disagree = u64::from(coverage.disagree);
    let missed_twice = disagree.checked_add(raster).and_then(|sum| sum.checked_sub(traced));
    let extra_twice = disagree.checked_add(traced).and_then(|sum| sum.checked_sub(raster));
    let (Some(missed_twice), Some(extra_twice)) = (missed_twice, extra_twice) else {
        return Err(format!(
            "Path trace coverage counters are inconsistent: raster {raster}, traced {traced}, disagree {disagree}"
        ));
    };
    if missed_twice % 2 != 0
        || extra_twice % 2 != 0
        || missed_twice / 2 + extra_twice / 2 != disagree
    {
        return Err(format!(
            "Path trace coverage counters are inconsistent: raster {raster}, traced {traced}, disagree {disagree}"
        ));
    }
    Ok(PathCoverageSplit {
        raster: coverage.raster,
        traced: coverage.traced,
        disagree: coverage.disagree,
        missed: u32::try_from(missed_twice / 2).unwrap_or(u32::MAX),
        extra: u32::try_from(extra_twice / 2).unwrap_or(u32::MAX),
    })
}

fn path_coverage_rejection(split: &PathCoverageSplit) -> Option<String> {
    let raster = u64::from(split.raster);
    let missed = u64::from(split.missed);
    if raster == 0 || missed * 100 <= raster * COVERAGE_MISS_PERCENT {
        return None;
    }
    Some(format!(
        "Traced rays missed {missed} of {raster} raster geometry pixels (traced hits {}, extra {} px). A silent miss of the drawn cut is not a reference. Tolerance is {COVERAGE_MISS_PERCENT}% of raster geometry, the same for world and match; extra hits are not failures",
        split.traced, split.extra,
    ))
}

struct PathNoise {
    relative_p50: Option<f32>,
    relative_p95: Option<f32>,
    relative_pixels: u32,
    absolute_p50: Option<f32>,
    absolute_p95: Option<f32>,
    absolute_pixels: u32,
}

fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn quantile(sorted: &[f32], q: f64) -> Option<f32> {
    if sorted.is_empty() {
        return None;
    }
    let last = sorted.len() - 1;
    let index = ((last as f64) * q).round() as usize;
    sorted.get(index.min(last)).copied()
}

/// Relative error is over finite positive luminance. Absolute error includes sky pixels at zero.
fn summarize_path_noise(mean: &[[f32; 3]], std_error: &[f32]) -> Result<PathNoise, String> {
    if mean.len() != std_error.len() {
        return Err(format!(
            "Path trace noise: {} radiance pixels and {} error samples",
            mean.len(),
            std_error.len(),
        ));
    }
    let mut relative = Vec::new();
    let mut absolute = Vec::new();
    for (rgb, error) in mean.iter().zip(std_error) {
        if !error.is_finite() || *error < 0.0 {
            continue;
        }
        let y = luminance(*rgb);
        if !y.is_finite() {
            continue;
        }
        absolute.push(*error);
        if y > 0.0 {
            relative.push(error / y);
        }
    }
    relative.sort_by(f32::total_cmp);
    absolute.sort_by(f32::total_cmp);
    let pixels = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    Ok(PathNoise {
        relative_p50: quantile(&relative, 0.5),
        relative_p95: quantile(&relative, 0.95),
        relative_pixels: pixels(relative.len()),
        absolute_p50: quantile(&absolute, 0.5),
        absolute_p95: quantile(&absolute, 0.95),
        absolute_pixels: pixels(absolute.len()),
    })
}

/// Heading of one terrain-capture frame. Fixed shots, including the world-geometry wait and the
/// path trace, keep the requested camera. Only a terrain replay applies [`replay::pose`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum ShotMotion {
    Fixed { phase: &'static str },
    Replay { phase: &'static str, yaw_offset_deg: f32, far: bool },
}

fn shot_motion(
    index: u32,
    warmup_end: Option<u32>,
    settled: u32,
    world_waiting: bool,
    path_started: bool,
    replay_motion: bool,
    cut: bool,
) -> ShotMotion {
    if path_started {
        return ShotMotion::Fixed { phase: "path" };
    }
    if world_waiting {
        return ShotMotion::Fixed { phase: "world" };
    }
    if let Some(end) = warmup_end {
        let step = index.saturating_sub(end);
        if step < settled || !replay_motion {
            return ShotMotion::Fixed { phase: "settled" };
        }
        if cut {
            let (phase, far) = replay::cut_pose(step - settled);
            return ShotMotion::Replay { phase, yaw_offset_deg: 0.0, far };
        }
        let (phase, yaw_offset_deg) = replay::pose(step - settled);
        return ShotMotion::Replay { phase, yaw_offset_deg, far: false };
    }
    ShotMotion::Fixed { phase: "startup" }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorldWait {
    Continue,
    Ready,
    Partial { blocked: u32 },
}

/// `blocked == 0` exports. A timeout without `--path-partial` is an error, not a reference.
fn world_wait_decision(blocked: u32, waited: u32, allow_partial: bool) -> Result<WorldWait, String> {
    if blocked == 0 {
        return Ok(WorldWait::Ready);
    }
    if waited <= WORLD_TRACE_WAIT_FRAMES {
        return Ok(WorldWait::Continue);
    }
    if blocked == u32::MAX {
        return Err(
            "World trace never reported how many tiles were still loading; refusing to export a partial set as the reference."
                .into(),
        );
    }
    if !allow_partial {
        return Err(format!(
            "World trace still has {blocked} tiles without a mesh after {WORLD_TRACE_WAIT_FRAMES} frames. Refusing to treat that partial set as the reference. Pass --path-partial to trace what is resident and record geometry_status \"partial\"."
        ));
    }
    Ok(WorldWait::Partial { blocked })
}

/// Reads back the converged reference and writes its linear radiance beside the PNG.
/// A silent miss of raster geometry fails here. An empty sky and extra world hits do not:
/// world and match share one miss tolerance.
fn finish_path_trace(
    renderer: &PreviewRenderer,
    device: &Device,
    settings: trace::PathSettings,
    shot: &Path,
    tracing_frames: u32,
    wall: std::time::Duration,
    tiles_still_missing: Option<u32>,
) -> Result<PathTraceMetadata, String> {
    let tracer = renderer.path_tracer().ok_or("path tracer missing")?;
    let report = tracer.report();
    let coverage = tracer.read_coverage(device).map_err(|err| err.to_string())?;
    let image = tracer.read_mean(device).map_err(|err| err.to_string())?;
    let geometry_status = if tiles_still_missing.is_some() { "partial" } else { "complete" };
    println!(
        "Path trace: {} paths per pixel, {} triangles, {} instances, {} bytes, geometry {}, status {}, skirt absent {}, far absent {}, {} restarts, {tracing_frames} frames, {:.1} s",
        report.samples,
        report.triangles,
        report.instances,
        report.buffer_bytes,
        report.mode.label(),
        geometry_status,
        report.absent_skirt,
        report.absent_far,
        report.restarts,
        wall.as_secs_f64(),
    );
    if let Some(missing) = tiles_still_missing {
        println!(
            "Path trace geometry is partial: {missing} world tiles had no mesh when the export was armed. This is not a complete reference."
        );
    }
    println!(
        "Path trace coverage: raster geometry {} px, traced hits {} px, disagreeing {} px",
        coverage.raster, coverage.traced, coverage.disagree,
    );
    let split = path_coverage(coverage)?;
    println!(
        "Path trace coverage split: missed {} px, extra {} px (miss tolerance {COVERAGE_MISS_PERCENT}% of raster geometry; empty sky and extra hits are allowed, for world and match)",
        split.missed, split.extra,
    );
    let noise = summarize_path_noise(&image.mean, &image.std_error)?;
    match (noise.relative_p50, noise.relative_p95) {
        (Some(p50), Some(p95)) => println!(
            "Path trace noise: relative standard error of pixel luminance p50 {p50:.4} p95 {p95:.4} over {} pixels",
            noise.relative_pixels
        ),
        _ => println!(
            "Path trace noise: relative standard error undefined ({} pixels with finite positive luminance)",
            noise.relative_pixels
        ),
    }
    match (noise.absolute_p50, noise.absolute_p95) {
        (Some(p50), Some(p95)) => println!(
            "Path trace noise: absolute standard error of pixel luminance p50 {p50:.4} p95 {p95:.4} nits over {} pixels",
            noise.absolute_pixels
        ),
        _ => println!("Path trace noise: absolute standard error undefined (no finite pixels)"),
    }
    if let Some(rejection) = path_coverage_rejection(&split) {
        return Err(rejection);
    }
    let radiance = shot.with_extension("pathtrace.f32");
    let mut bytes = Vec::with_capacity(image.mean.len() * 16);
    for (m, e) in image.mean.iter().zip(&image.std_error) {
        for v in [m[0], m[1], m[2], *e] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(&radiance, bytes).map_err(|err| format!("Write {}: {err}", radiance.display()))?;
    Ok(PathTraceMetadata {
        samples_per_pixel: report.samples,
        max_bounces: settings.max_bounces,
        sky_steps: settings.sky_steps,
        no_sky: settings.no_sky,
        no_sun: settings.no_sun,
        seed: settings.seed,
        triangles: report.triangles,
        geometry: report.mode.label(),
        instances: report.instances,
        buffer_bytes: report.buffer_bytes,
        absent_skirt: report.absent_skirt,
        absent_far: report.absent_far,
        restarts: report.restarts,
        tracing_frames,
        tracing_wall_seconds: wall.as_secs_f64(),
        coverage: PathCoverageMetadata {
            raster_geometry_pixels: split.raster,
            traced_hit_pixels: split.traced,
            disagreeing_pixels: split.disagree,
            missed_raster_pixels: split.missed,
            extra_hit_pixels: split.extra,
        },
        relative_std_error_p50: noise.relative_p50,
        relative_std_error_p95: noise.relative_p95,
        relative_std_error_pixels: noise.relative_pixels,
        absolute_std_error_p50_nits: noise.absolute_p50,
        absolute_std_error_p95_nits: noise.absolute_p95,
        absolute_std_error_pixels: noise.absolute_pixels,
        geometry_status,
        world_tiles_still_missing: tiles_still_missing,
        radiance_file: path_text(&radiance),
        radiance_layout: PATH_RADIANCE_LAYOUT,
    })
}

fn terrain_validation_error(validation: &TerrainValidationMetadata) -> Option<String> {
    let errors = validation
        .issues
        .iter()
        .filter(|issue| issue.severity == "error")
        .map(|issue| issue.detail.as_str())
        .collect::<Vec<_>>();
    (!errors.is_empty())
        .then(|| format!("terrain capture validation failed: {}", errors.join("; ")))
}

fn print_terrain_issues(validation: &TerrainValidationMetadata) {
    for issue in &validation.issues {
        eprintln!(
            "Terrain validation {} [{}]: {}",
            issue.severity, issue.code, issue.detail
        );
    }
}

#[derive(Clone, Copy)]
struct TerrainRunTotals {
    final_frame_index: u32,
    settled_frames: Option<u32>,
    total_reads: usize,
    total_failures: usize,
    total_upload_bytes: u64,
    total_staged_meshes: usize,
    peak_stitched: usize,
    peak_requests: usize,
    peak_awaiting_mesh_upload: usize,
    peak_pending_pages: usize,
    peak_drawn_error_pixels: f64,
    requested_flight_frames: Option<u32>,
    quiet_frame_allocations: Option<alloc::QuietFrameAllocations>,
}

#[derive(Clone, Serialize)]
struct TerrainRunMetadata {
    frames_rendered: usize,
    final_frame_index: u32,
    requested_flight_frames: Option<u32>,
    settled_frames: Option<u32>,
    fixed_time_step_seconds: f64,
    total_reads: usize,
    total_failure_events: usize,
    total_upload_bytes: u64,
    total_staged_meshes: usize,
    peak_stitched: usize,
    peak_requests: usize,
    peak_awaiting_mesh_upload: usize,
    peak_pending_pages: usize,
    peak_drawn_error_pixels: f64,
    /// Heap allocations per `render` call in frames where streaming read and uploaded nothing.
    quiet_frame_allocations: Option<alloc::QuietFrameAllocations>,
}

#[derive(Clone, Copy, Serialize)]
struct DistributionSummary {
    samples: usize,
    mean_ms: f64,
    min_ms: f64,
    p50_ms: f64,
    p99_ms: f64,
    worst_ms: f64,
}

fn summarize_ms(values: &[f64], label: &str) -> Result<DistributionSummary, String> {
    if values.is_empty() {
        return Err(format!("{label} timing summary needs at least one sample"));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "{label} timing summary contains a non-finite sample"
        ));
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let percentile = |pct: usize| sorted[(sorted.len() * pct).div_ceil(100).saturating_sub(1)];
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    Ok(DistributionSummary {
        samples: values.len(),
        mean_ms: mean,
        min_ms: sorted[0],
        p50_ms: percentile(50),
        p99_ms: percentile(99),
        worst_ms: sorted[sorted.len() - 1],
    })
}

#[derive(Clone, Copy, Serialize)]
struct CpuTimesMetadata {
    wait: f64,
    updates: f64,
    prepare: f64,
    build: f64,
    compile: f64,
    record: f64,
    total: f64,
}

impl From<CpuTimes> for CpuTimesMetadata {
    fn from(times: CpuTimes) -> Self {
        Self {
            wait: times.wait,
            updates: times.updates,
            prepare: times.prepare,
            build: times.build,
            compile: times.compile,
            record: times.record,
            total: times.total,
        }
    }
}

#[derive(Clone, Serialize)]
struct CpuTimingMetadata {
    frames: usize,
    total_ms: DistributionSummary,
    p99_by_stage_ms: CpuTimesMetadata,
    final_frame_ms: CpuTimesMetadata,
}

#[derive(Clone, Serialize)]
struct GpuTimingMetadata {
    timed_frames: usize,
    newest_source_frame: u64,
    total_ms: DistributionSummary,
}

#[derive(Clone, Serialize)]
struct FrameReportMetadata {
    frame: u64,
    views: u32,
    passes: u32,
    culled: u32,
    submissions: u32,
    update_errors: u32,
    gpu_errors: u32,
}

impl From<FrameReport> for FrameReportMetadata {
    fn from(report: FrameReport) -> Self {
        Self {
            frame: report.frame,
            views: report.views,
            passes: report.passes,
            culled: report.culled,
            submissions: report.submissions,
            update_errors: report.update_errors,
            gpu_errors: report.gpu_errors,
        }
    }
}

#[derive(Clone, Serialize)]
struct TimingMetadata {
    cpu: CpuTimingMetadata,
    gpu: Option<GpuTimingMetadata>,
    final_frame: FrameReportMetadata,
    evidence: replay::Evidence,
}

impl TimingMetadata {
    fn new(
        cpu_times: &[CpuTimes],
        gpu_samples: &[(u64, f64)],
        final_frame: FrameReport,
    ) -> Result<Self, String> {
        let stage_values =
            |select: fn(&CpuTimes) -> f64| cpu_times.iter().map(select).collect::<Vec<_>>();
        let stage_p99 = |select: fn(&CpuTimes) -> f64, label: &str| {
            summarize_ms(&stage_values(select), label).map(|summary| summary.p99_ms)
        };
        let total_values = stage_values(|times| times.total);
        let total_ms = summarize_ms(&total_values, "CPU total")?;
        let p99_by_stage_ms = CpuTimesMetadata {
            wait: stage_p99(|times| times.wait, "CPU wait")?,
            updates: stage_p99(|times| times.updates, "CPU updates")?,
            prepare: stage_p99(|times| times.prepare, "CPU prepare")?,
            build: stage_p99(|times| times.build, "CPU build")?,
            compile: stage_p99(|times| times.compile, "CPU compile")?,
            record: stage_p99(|times| times.record, "CPU record")?,
            total: total_ms.p99_ms,
        };
        let final_cpu = *cpu_times
            .last()
            .ok_or("CPU timing summary needs a final frame")?;
        let gpu = if gpu_samples.is_empty() {
            None
        } else {
            let values = gpu_samples
                .iter()
                .map(|(_, elapsed)| *elapsed)
                .collect::<Vec<_>>();
            Some(GpuTimingMetadata {
                timed_frames: gpu_samples.len(),
                newest_source_frame: gpu_samples
                    .iter()
                    .map(|(frame, _)| *frame)
                    .max()
                    .unwrap_or(0),
                total_ms: summarize_ms(&values, "GPU total")?,
            })
        };
        Ok(Self {
            cpu: CpuTimingMetadata {
                frames: cpu_times.len(),
                total_ms,
                p99_by_stage_ms,
                final_frame_ms: final_cpu.into(),
            },
            gpu,
            final_frame: final_frame.into(),
            evidence: replay::Evidence::default(),
        })
    }
}

#[derive(Clone, Serialize)]
struct AdapterProvenance {
    name: String,
    backend: &'static str,
    device_type: &'static str,
    driver: String,
}

fn backend_name(backend: gpu::Backend) -> &'static str {
    match backend {
        gpu::Backend::Metal => "metal",
        gpu::Backend::Vulkan => "vulkan",
        gpu::Backend::Dx12 => "dx12",
        gpu::Backend::Gl => "gl",
        gpu::Backend::BrowserWebGpu => "browser-webgpu",
        gpu::Backend::Other => "other",
        _ => "other",
    }
}

fn device_type_name(device_type: gpu::DeviceType) -> &'static str {
    match device_type {
        gpu::DeviceType::Integrated => "integrated",
        gpu::DeviceType::Discrete => "discrete",
        gpu::DeviceType::Virtual => "virtual",
        gpu::DeviceType::Cpu => "cpu",
        gpu::DeviceType::Other => "other",
    }
}

fn adapter_provenance(device: &Device) -> AdapterProvenance {
    let adapter = &device.caps().adapter;
    AdapterProvenance {
        name: adapter.name.clone(),
        backend: backend_name(adapter.backend),
        device_type: device_type_name(adapter.device_type),
        driver: adapter.driver.clone(),
    }
}

#[derive(Clone, Serialize)]
struct GitProvenance {
    available: bool,
    commit: Option<String>,
    branch: Option<String>,
    dirty: Option<bool>,
    status_porcelain_v1: Option<String>,
    /// FNV-1a/64 fingerprint over runtime source, shader, scene, manifest, and lockfile bytes
    /// below the renderer workspace. It is not cryptographic; it exists so captures can tell
    /// whether two dirty worktrees actually contained the same source bytes.
    source_fingerprint_fnv1a64: Option<String>,
    error: Option<String>,
}

fn git_output(root: &Path, arguments: &[&str]) -> Result<std::process::Output, String> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(arguments)
        .output()
        .map_err(|err| format!("run git: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "git {} failed: {}",
            arguments.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(output)
}

fn git_text(root: &Path, arguments: &[&str]) -> Result<String, String> {
    let output = git_output(root, arguments)?;
    Ok(String::from_utf8_lossy(&output.stdout)
        .trim_end()
        .to_string())
}

fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn file_fingerprint_fnv1a64(path: &Path) -> Result<String, String> {
    use std::io::Read as _;

    let mut file = std::fs::File::open(path)
        .map_err(|err| format!("open {} for fingerprinting: {err}", path.display()))?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut byte_count = 0u64;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|err| format!("read {} for fingerprinting: {err}", path.display()))?;
        if read == 0 {
            break;
        }
        hash = fnv1a64(hash, &buffer[..read]);
        byte_count += read as u64;
    }
    Ok(format!("fnv1a64:{hash:016x}:{byte_count}"))
}

fn runtime_source_path(path: &str) -> bool {
    if matches!(
        path,
        "Cargo.toml" | "Cargo.lock" | "apps/explorer/Cargo.toml"
    ) || path.starts_with("apps/explorer/src/")
        || path.starts_with("apps/explorer/scenes/")
        || path.starts_with("crates/shaders/wesl/")
    {
        return true;
    }
    let Some(crate_relative) = path.strip_prefix("crates/") else {
        return false;
    };
    let mut parts = crate_relative.split('/');
    let _crate_name = parts.next();
    matches!(parts.next(), Some("src" | "Cargo.toml"))
}

fn source_fingerprint(root: &Path) -> Result<String, String> {
    let output = git_output(
        root,
        &[
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            ".",
        ],
    )?;
    let mut paths = output
        .stdout
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .filter(|path| std::str::from_utf8(path).is_ok_and(runtime_source_path))
        .map(|path| path.to_vec())
        .collect::<Vec<_>>();
    paths.sort_unstable();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut hashed_files = 0usize;
    for relative in paths {
        let relative_text = String::from_utf8_lossy(&relative);
        let path = root.join(relative_text.as_ref());
        hash = fnv1a64(hash, &relative);
        hash = fnv1a64(hash, &(relative.len() as u64).to_le_bytes());
        let metadata = std::fs::symlink_metadata(&path)
            .map_err(|err| format!("read source file metadata {}: {err}", path.display()))?;
        if metadata.file_type().is_symlink() {
            let target = std::fs::read_link(&path)
                .map_err(|err| format!("read source symlink {}: {err}", path.display()))?;
            hash = fnv1a64(hash, b"symlink\0");
            hash = fnv1a64(hash, target.to_string_lossy().as_bytes());
        } else if metadata.is_file() {
            let bytes = std::fs::read(&path)
                .map_err(|err| format!("read source file {}: {err}", path.display()))?;
            hash = fnv1a64(hash, b"file\0");
            hash = fnv1a64(hash, &(bytes.len() as u64).to_le_bytes());
            hash = fnv1a64(hash, &bytes);
        } else {
            continue;
        }
        hashed_files += 1;
    }
    hash = fnv1a64(hash, &(hashed_files as u64).to_le_bytes());
    Ok(format!("fnv1a64:{hash:016x}:{hashed_files}"))
}

fn git_provenance() -> GitProvenance {
    let Some(root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2) else {
        return GitProvenance {
            available: false,
            commit: None,
            branch: None,
            dirty: None,
            status_porcelain_v1: None,
            source_fingerprint_fnv1a64: None,
            error: Some("could not locate the renderer workspace from CARGO_MANIFEST_DIR".into()),
        };
    };
    let commit = match git_text(root, &["rev-parse", "HEAD"]) {
        Ok(commit) => commit,
        Err(error) => {
            return GitProvenance {
                available: false,
                commit: None,
                branch: None,
                dirty: None,
                status_porcelain_v1: None,
                source_fingerprint_fnv1a64: None,
                error: Some(error),
            };
        }
    };
    let mut errors = Vec::new();
    let branch = git_text(root, &["branch", "--show-current"])
        .map_err(|err| errors.push(err))
        .ok()
        .filter(|branch| !branch.is_empty());
    let status = git_text(
        root,
        &[
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            ".",
        ],
    )
    .map_err(|err| errors.push(err))
    .ok();
    let dirty = status.as_ref().map(|status| !status.is_empty());
    let source_fingerprint = source_fingerprint(root)
        .map_err(|err| errors.push(err))
        .ok();
    GitProvenance {
        available: true,
        commit: Some(commit),
        branch,
        dirty,
        status_porcelain_v1: status,
        source_fingerprint_fnv1a64: source_fingerprint,
        error: (!errors.is_empty()).then(|| errors.join("; ")),
    }
}

fn rustc_version() -> Option<String> {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let output = std::process::Command::new(rustc)
        .arg("--version")
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[derive(Clone, Serialize)]
struct ProvenanceMetadata {
    explorer_package: &'static str,
    explorer_version: &'static str,
    platform_os: &'static str,
    platform_arch: &'static str,
    rustc_version: Option<String>,
    /// FNV-1a/64 over the running executable. Dirty source fingerprints describe the worktree;
    /// this fingerprint identifies the binary that actually rendered the capture.
    executable_fingerprint_fnv1a64: Option<String>,
    git: GitProvenance,
    adapter: AdapterProvenance,
}

#[derive(Clone, Serialize)]
struct ImageMetadata {
    path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    absolute_path: Option<String>,
    width: u32,
    height: u32,
    internal_width: u32,
    internal_height: u32,
    resolution_policy: &'static str,
    file_format: &'static str,
    pixel_format: &'static str,
}

#[derive(Clone, Serialize)]
struct CaptureRunMetadata {
    subject: &'static str,
    mode: &'static str,
    frames_rendered: usize,
    shadows: bool,
    empty: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    lod_colors: Option<bool>,
    arguments: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    working_directory: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scene_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    terrain_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    terrain_view_path: Option<String>,
}

#[derive(Clone, Serialize)]
struct ProjectionMetadata {
    kind: &'static str,
    vertical_fov_radians: f32,
    vertical_fov_degrees: f32,
    near_m: f32,
}

#[derive(Clone, Serialize)]
struct CameraMetadata {
    coordinate_frame: &'static str,
    position_m: [f64; 3],
    rotation_quaternion_xyzw: [f64; 4],
    forward_vector: [f64; 3],
    projection: ProjectionMetadata,
}

#[derive(Clone, Serialize)]
struct ExposureMetadata {
    ev100: f32,
    adjustment_stops: f32,
    source: &'static str,
    pre_exposure: f32,
}

#[derive(Clone, Serialize)]
struct TimeMetadata {
    simulation_seconds: f64,
    replay_frame_index: Option<u32>,
    time_step_seconds: Option<f64>,
    frame_seed: u64,
    seed_policy: &'static str,
    time_policy: &'static str,
}

#[derive(Clone, Serialize)]
struct CameraPresetMetadata {
    position: [f32; 3],
    target: [f32; 3],
    vertical_fov_degrees: f32,
}

#[derive(Clone, Serialize)]
struct FixtureLightingMetadata {
    sun_direction_scene_frame: [f32; 3],
    effective_sun_direction_scene_frame: [f32; 3],
    sun_radiance: [f32; 3],
    sky_zenith: [f32; 3],
    sky_horizon: [f32; 3],
    sky_ground: [f32; 3],
    configured_exposure: f32,
    light_turn_radians: f32,
    shadows_enabled: bool,
}

#[derive(Clone, Serialize)]
struct FixtureCaptureMetadata {
    name: String,
    camera_preset: CameraPresetMetadata,
    lighting: FixtureLightingMetadata,
}

#[derive(Clone, Serialize)]
struct TerrainAssetMetadata {
    path: String,
    name: String,
    reference_radius_m: f64,
    patch_quads_per_edge: u32,
    stitch_max_level_difference: u8,
    /// FNV-1a/64 over catalog.json. The cooked catalog carries CRC32s for the root and child
    /// height pages, so this is a compact non-cryptographic fingerprint of the asset contents.
    catalog_fingerprint_fnv1a64: String,
}

#[derive(Clone, Serialize)]
struct TerrainSettingsMetadata {
    source: &'static str,
    quality_target_error_pixels: f64,
    quality_hysteresis: f64,
    draw_budget_draws: u64,
    draw_budget_triangles: u64,
    selection_checks_per_frame: usize,
    page_requests_per_frame: usize,
    height_cache_budget_bytes: usize,
    concurrent_page_reads: usize,
    failed_page_retry_frames: u64,
    mesh_budget_bytes: u64,
    upload_budget_bytes_per_frame: u64,
    layers_mask: u32,
}

#[derive(Clone, Serialize)]
struct TerrainLightingMetadata {
    sun_azimuth_degrees: f64,
    sun_elevation_degrees: f64,
    sun_illuminance_at_1au_lux: f64,
    sun_color: [f32; 3],
    sun_distance_from_body_center_m: f64,
    sun_radius_m: f64,
    sun_luminous_intensity_cd: f64,
    toward_sun_planet_frame: [f64; 3],
    effective_toward_sun_planet_frame: [f64; 3],
    light_turn_radians: f32,
    shadows_enabled: bool,
}

#[derive(Clone, Serialize)]
struct AtmosphereMetadata {
    model: &'static str,
    rayleigh_scattering_per_m: [f32; 3],
    rayleigh_scale_height_m: f32,
    mie_scattering_per_m: [f32; 3],
    mie_scale_height_m: f32,
    mie_absorption_per_m: [f32; 3],
    mie_asymmetry: f32,
    absorber_absorption_per_m: [f32; 3],
    absorber_center_m: f32,
    absorber_width_m: f32,
    ground_albedo_linear: [f32; 3],
    bottom_radius_m: f32,
    top_radius_m: f32,
}

#[derive(Clone, Serialize)]
struct TerrainCaptureMetadata {
    asset: TerrainAssetMetadata,
    view: TerrainView,
    settings: TerrainSettingsMetadata,
    atmosphere: AtmosphereMetadata,
    lighting: TerrainLightingMetadata,
    report: TerrainReportMetadata,
    #[serde(skip_serializing_if = "Option::is_none")]
    run: Option<TerrainRunMetadata>,
    validation: TerrainValidationMetadata,
}

#[derive(Clone, Serialize)]
struct CaptureMetadata {
    schema: &'static str,
    captured_at_unix_ms: u64,
    image: ImageMetadata,
    capture: CaptureRunMetadata,
    camera: CameraMetadata,
    exposure: ExposureMetadata,
    time: TimeMetadata,
    #[serde(skip_serializing_if = "Option::is_none")]
    fixture: Option<FixtureCaptureMetadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    terrain: Option<TerrainCaptureMetadata>,
    /// Present when surface light is the reference path tracer's, not the raster's.
    #[serde(skip_serializing_if = "Option::is_none")]
    path_trace: Option<PathTraceMetadata>,
    /// Present with `--linear`: the raster's linear radiance, saved beside the PNG.
    #[serde(skip_serializing_if = "Option::is_none")]
    radiance: Option<RadianceMetadata>,
    timing: TimingMetadata,
    provenance: ProvenanceMetadata,
}

#[derive(Clone, Serialize)]
struct PathCoverageMetadata {
    raster_geometry_pixels: u32,
    traced_hit_pixels: u32,
    disagreeing_pixels: u32,
    /// Raster depth with no traced centre-ray hit. This is the coverage failure.
    missed_raster_pixels: u32,
    /// Traced hits where the raster has no geometry. Allowed for world and match.
    extra_hit_pixels: u32,
}

#[derive(Clone, Serialize)]
struct PathTraceMetadata {
    samples_per_pixel: u32,
    max_bounces: u32,
    sky_steps: u32,
    no_sky: bool,
    no_sun: bool,
    seed: u32,
    triangles: u32,
    /// `world` or `camera-cut`.
    geometry: &'static str,
    instances: u32,
    buffer_bytes: u64,
    absent_skirt: u32,
    absent_far: u32,
    restarts: u32,
    tracing_frames: u32,
    tracing_wall_seconds: f64,
    /// Last frame: raster depth coverage against traced centre rays.
    coverage: PathCoverageMetadata,
    /// Relative standard error of mean luminance, over pixels with finite positive luminance.
    #[serde(skip_serializing_if = "Option::is_none")]
    relative_std_error_p50: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    relative_std_error_p95: Option<f32>,
    relative_std_error_pixels: u32,
    /// Standard error of mean luminance in nits, over every finite pixel, sky included.
    #[serde(skip_serializing_if = "Option::is_none")]
    absolute_std_error_p50_nits: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    absolute_std_error_p95_nits: Option<f32>,
    absolute_std_error_pixels: u32,
    /// `complete`, or `partial` when `--path-partial` armed an export that still had tiles missing.
    geometry_status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    world_tiles_still_missing: Option<u32>,
    /// Raw linear radiance beside the PNG.
    radiance_file: String,
    radiance_layout: &'static str,
}

#[derive(Clone, Serialize)]
struct RadianceMetadata {
    file: String,
    layout: &'static str,
    /// What the HDR colour buffer was multiplied by; the file has it divided out again.
    divided_pre_exposure: f32,
    /// Where in the pipeline the radiance was taken, and what it leaves out.
    stage: &'static str,
}

/// The raster's linear radiance, `width * height` RGB triples in nits, as the path tracer's
/// `.pathtrace.f32` lays it out (the fourth float, an error estimate there, is 0).
const RADIANCE_LAYOUT: &str = "image width x height, row-major from the top, 4 little-endian f32 per pixel: linear RGB radiance in nits (not exposed), 0";

fn radiance_path(path: &Path) -> PathBuf {
    path.with_extension("radiance.f32")
}

fn finite_f32(value: f32, label: &str) -> Result<f32, String> {
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| format!("{label} must be finite"))
}

fn finite_f64(value: f64, label: &str) -> Result<f64, String> {
    value
        .is_finite()
        .then_some(value)
        .ok_or_else(|| format!("{label} must be finite"))
}

fn finite_f32_array<const N: usize>(values: [f32; N], label: &str) -> Result<[f32; N], String> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(values)
    } else {
        Err(format!("{label} must contain only finite values"))
    }
}

fn finite_f64_array<const N: usize>(values: [f64; N], label: &str) -> Result<[f64; N], String> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(values)
    } else {
        Err(format!("{label} must contain only finite values"))
    }
}

fn camera_metadata(
    camera: crate::camera::Camera,
    ev100: f32,
    coordinate_frame: &'static str,
) -> Result<CameraMetadata, String> {
    // The space handle is irrelevant to these numeric camera parameters. INVALID lets us use
    // Camera's public conversion without inventing a parallel transform implementation.
    let engine = camera.engine_camera(SpaceId::INVALID, ev100);
    let position = finite_f64_array(engine.placement.position.to_array(), "camera position")?;
    let rotation = finite_f64_array(
        engine.placement.rotation.to_array(),
        "camera rotation quaternion",
    )?;
    let forward = finite_f64_array(
        (engine.placement.rotation * DVec3::NEG_Z).to_array(),
        "camera forward vector",
    )?;
    let projection = match engine.projection {
        Projection::Perspective { fov_y, near } => ProjectionMetadata {
            kind: "perspective",
            vertical_fov_radians: finite_f32(fov_y, "camera vertical field of view")?,
            vertical_fov_degrees: finite_f32(fov_y.to_degrees(), "camera vertical field of view")?,
            near_m: finite_f32(near, "camera near distance")?,
        },
        _ => return Err("capture metadata does not support this camera projection".into()),
    };
    Ok(CameraMetadata {
        coordinate_frame,
        position_m: position,
        rotation_quaternion_xyzw: rotation,
        forward_vector: forward,
        projection,
    })
}

fn exposure_ev100(world: &World, frame: Frame) -> (f32, &'static str) {
    match world {
        World::Fixtures(scene) => (
            -(1.2_f32.log2() + scene.lighting.exposure.log2() + frame.exposure_stops),
            "fixture scene lighting exposure",
        ),
        World::Planet(planet) => (
            planet.view.exposure_ev100 - frame.exposure_stops,
            "terrain view exposure_ev100",
        ),
    }
}

fn exposure_metadata(world: &World, frame: Frame) -> Result<ExposureMetadata, String> {
    let (ev100, source) = exposure_ev100(world, frame);
    let ev100 = finite_f32(ev100, "exposure EV100")?;
    let pre_exposure = finite_f32(
        1.0 / (1.2_f32 * 2.0_f32.powf(ev100)),
        "exposure pre-exposure",
    )?;
    Ok(ExposureMetadata {
        ev100,
        adjustment_stops: finite_f32(frame.exposure_stops, "exposure adjustment")?,
        source,
        pre_exposure,
    })
}

fn fixture_metadata(scene: &Scene, frame: Frame) -> Result<FixtureCaptureMetadata, String> {
    let lighting = scene.lighting;
    let effective_sun_direction = Mat4::from_rotation_y(frame.light_turn)
        .transform_vector3(Vec3::from(lighting.sun_direction))
        .to_array();
    Ok(FixtureCaptureMetadata {
        name: scene.name.clone(),
        camera_preset: CameraPresetMetadata {
            position: finite_f32_array(scene.camera.position, "camera preset position")?,
            target: finite_f32_array(scene.camera.target, "camera preset target")?,
            vertical_fov_degrees: finite_f32(
                scene.camera.vertical_fov_degrees,
                "camera preset vertical field of view",
            )?,
        },
        lighting: FixtureLightingMetadata {
            sun_direction_scene_frame: finite_f32_array(
                lighting.sun_direction,
                "fixture sun direction",
            )?,
            effective_sun_direction_scene_frame: finite_f32_array(
                effective_sun_direction,
                "effective fixture sun direction",
            )?,
            sun_radiance: finite_f32_array(lighting.sun_radiance, "fixture sun radiance")?,
            sky_zenith: finite_f32_array(lighting.sky_zenith, "fixture sky zenith")?,
            sky_horizon: finite_f32_array(lighting.sky_horizon, "fixture sky horizon")?,
            sky_ground: finite_f32_array(lighting.sky_ground, "fixture sky ground")?,
            configured_exposure: finite_f32(lighting.exposure, "fixture configured exposure")?,
            light_turn_radians: finite_f32(frame.light_turn, "fixture light turn")?,
            shadows_enabled: frame.shadows,
        },
    })
}

fn terrain_settings_metadata(settings: terrain::TerrainSettings) -> Result<TerrainSettingsMetadata, String> {
    Ok(TerrainSettingsMetadata {
        source: "PlanetScene settings used by PreviewRenderer::for_planet",
        quality_target_error_pixels: finite_f64(
            settings.quality.target_pixels,
            "terrain quality target error",
        )?,
        quality_hysteresis: finite_f64(settings.quality.hysteresis, "terrain quality hysteresis")?,
        draw_budget_draws: settings.selection.draw.draws,
        draw_budget_triangles: settings.selection.draw.triangles,
        selection_checks_per_frame: settings.selection.checks,
        page_requests_per_frame: settings.selection.requests,
        height_cache_budget_bytes: settings.heights.height_bytes,
        concurrent_page_reads: settings.heights.in_flight,
        failed_page_retry_frames: settings.heights.retry_frames,
        mesh_budget_bytes: settings.mesh_bytes,
        upload_budget_bytes_per_frame: settings.upload_bytes,
        layers_mask: settings.layers,
    })
}

fn atmosphere_metadata(
    medium: render_core::shaders::atmosphere::Atmosphere,
) -> Result<AtmosphereMetadata, String> {
    Ok(AtmosphereMetadata {
        model: "Earth atmosphere clipped to the terrain asset reference radius",
        rayleigh_scattering_per_m: finite_f32_array(
            medium.rayleigh_scattering.to_array(),
            "atmosphere Rayleigh scattering",
        )?,
        rayleigh_scale_height_m: finite_f32(
            medium.rayleigh_scale_height,
            "atmosphere Rayleigh scale height",
        )?,
        mie_scattering_per_m: finite_f32_array(
            medium.mie_scattering.to_array(),
            "atmosphere Mie scattering",
        )?,
        mie_scale_height_m: finite_f32(medium.mie_scale_height, "atmosphere Mie scale height")?,
        mie_absorption_per_m: finite_f32_array(
            medium.mie_absorption.to_array(),
            "atmosphere Mie absorption",
        )?,
        mie_asymmetry: finite_f32(medium.mie_asymmetry, "atmosphere Mie asymmetry")?,
        absorber_absorption_per_m: finite_f32_array(
            medium.absorber_absorption.to_array(),
            "atmosphere absorber absorption",
        )?,
        absorber_center_m: finite_f32(medium.absorber_center, "atmosphere absorber center")?,
        absorber_width_m: finite_f32(medium.absorber_width, "atmosphere absorber width")?,
        ground_albedo_linear: finite_f32_array(
            medium.ground_albedo.to_array(),
            "atmosphere ground albedo",
        )?,
        bottom_radius_m: finite_f32(medium.bottom_radius, "atmosphere bottom radius")?,
        top_radius_m: finite_f32(medium.top_radius, "atmosphere top radius")?,
    })
}

fn terrain_lighting_metadata(
    planet: &PlanetScene,
    frame: Frame,
) -> Result<TerrainLightingMetadata, String> {
    let toward_sun = planet.sun_direction();
    let effective_toward_sun = DQuat::from_axis_angle(
        planet.up(),
        f64::from(finite_f32(frame.light_turn, "terrain light turn")?),
    ) * toward_sun;
    Ok(TerrainLightingMetadata {
        sun_azimuth_degrees: finite_f64(planet.view.sun_azimuth_degrees, "terrain sun azimuth")?,
        sun_elevation_degrees: finite_f64(
            planet.view.sun_elevation_degrees,
            "terrain sun elevation",
        )?,
        sun_illuminance_at_1au_lux: finite_f64(planet.view.sun_lux, "terrain sun illuminance")?,
        sun_color: finite_f32_array(planet.view.sun_color, "terrain sun color")?,
        sun_distance_from_body_center_m: finite_f64(
            crate::planet::SUN_DISTANCE_M,
            "terrain sun distance",
        )?,
        sun_radius_m: finite_f64(crate::planet::SUN_RADIUS_M, "terrain sun radius")?,
        sun_luminous_intensity_cd: finite_f64(
            planet.sun_luminous_intensity(),
            "terrain sun luminous intensity",
        )?,
        toward_sun_planet_frame: finite_f64_array(toward_sun.to_array(), "terrain sun direction")?,
        effective_toward_sun_planet_frame: finite_f64_array(
            effective_toward_sun.to_array(),
            "effective terrain sun direction",
        )?,
        light_turn_radians: frame.light_turn,
        shadows_enabled: frame.shadows,
    })
}

fn path_text(path: &Path) -> String {
    path.display().to_string()
}

pub(crate) struct CaptureContext<'a> {
    pub(crate) device: &'a Device,
    pub(crate) world: &'a World,
    pub(crate) options: &'a Options,
    pub(crate) mode: CaptureMode,
    pub(crate) interactive_terrain_failure_events: Option<&'a mut usize>,
}

struct CaptureRequest<'a> {
    device: &'a Device,
    world: &'a World,
    options: &'a Options,
    path: &'a Path,
    size: (u32, u32),
    time: SimTime,
    frame: Frame,
    mode: CaptureMode,
    terrain_run: Option<TerrainRunTotals>,
    terrain_failure_events: Option<usize>,
}

struct RenderedCapture {
    pixels: Vec<u8>,
    final_frame_report: FrameReport,
    cpu_times: Vec<CpuTimes>,
    gpu_samples: Vec<(u64, f64)>,
    terrain_report: Option<terrain::TerrainReport>,
    evidence: replay::Evidence,
    path_trace: Option<PathTraceMetadata>,
    /// `--linear`: RGB nits for every pixel, from [`render_linear_capture`].
    linear: Option<Vec<f32>>,
}

/// Renders `frame` once more for `--linear` (see `PreviewRenderer::render_linear`).
fn render_linear_capture(
    renderer: &mut PreviewRenderer,
    world: &World,
    size: (u32, u32),
    time: SimTime,
    frame: Frame,
) -> Result<Vec<f32>, String> {
    let pre_exposure = exposure_metadata(world, frame)?.pre_exposure;
    renderer
        .render_linear(size, time, frame, pre_exposure)
        .map_err(|err| err.to_string())
}

fn build_capture_metadata(
    request: &CaptureRequest<'_>,
    rendered: &RenderedCapture,
) -> Result<CaptureMetadata, String> {
    let (ev100, _) = exposure_ev100(request.world, request.frame);
    let coordinate_frame = match request.world {
        World::Fixtures(_) => "fixture scene coordinates, metres, Y up",
        World::Planet(_) => "terrain body-centered planet frame, metres",
    };
    let camera = camera_metadata(request.frame.camera, ev100, coordinate_frame)?;
    let exposure = exposure_metadata(request.world, request.frame)?;
    let pre_exposure = exposure.pre_exposure;
    let captured_at_unix_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|err| err.to_string())?
            .as_millis(),
    )
    .unwrap_or(u64::MAX);
    let (subject, lod_colors) = match request.world {
        World::Fixtures(_) => ("fixture", None),
        World::Planet(planet) => ("terrain", Some(planet.diagnostic_levels)),
    };
    let fixture = match request.world {
        World::Fixtures(scene) => Some(fixture_metadata(scene, request.frame)?),
        World::Planet(_) => None,
    };
    let terrain = match request.world {
        World::Fixtures(_) => None,
        World::Planet(planet) => {
            let report = rendered
                .terrain_report
                .ok_or("terrain observations missing for capture metadata")?;
            let run = request.terrain_run;
            let total_failures = run.map_or(
                request.terrain_failure_events.unwrap_or(report.failures),
                |run| run.total_failures,
            );
            let validation = assess_terrain(
                report,
                total_failures,
                request.options.max_drawn_error_pixels,
            );
            let run = run
                .map(|run| {
                    Ok::<_, String>(TerrainRunMetadata {
                        frames_rendered: rendered.cpu_times.len(),
                        final_frame_index: run.final_frame_index,
                        requested_flight_frames: run.requested_flight_frames,
                        settled_frames: run.settled_frames,
                        fixed_time_step_seconds: TERRAIN_REPLAY_TIMESTEP_SECONDS,
                        total_reads: run.total_reads,
                        total_failure_events: run.total_failures,
                        total_upload_bytes: run.total_upload_bytes,
                        total_staged_meshes: run.total_staged_meshes,
                        peak_stitched: run.peak_stitched,
                        peak_requests: run.peak_requests,
                        peak_awaiting_mesh_upload: run.peak_awaiting_mesh_upload,
                        peak_pending_pages: run.peak_pending_pages,
                        peak_drawn_error_pixels: finite_f64(
                            run.peak_drawn_error_pixels,
                            "peak drawn terrain error",
                        )?,
                        quiet_frame_allocations: run.quiet_frame_allocations,
                    })
                })
                .transpose()?;
            let layout = planet.asset.layout();
            Some(TerrainCaptureMetadata {
                asset: TerrainAssetMetadata {
                    path: path_text(&planet.source_path),
                    name: planet.name.clone(),
                    reference_radius_m: finite_f64(layout.radius(), "terrain reference radius")?,
                    patch_quads_per_edge: layout.quads(),
                    stitch_max_level_difference: layout.quads().trailing_zeros() as u8,
                    catalog_fingerprint_fnv1a64: file_fingerprint_fnv1a64(
                        &planet.source_path.join("catalog.json"),
                    )?,
                },
                view: planet.view.clone(),
                settings: terrain_settings_metadata(planet.settings)?,
                atmosphere: atmosphere_metadata(planet.atmosphere_medium())?,
                lighting: terrain_lighting_metadata(planet, request.frame)?,
                report: report.into(),
                run,
                validation,
            })
        }
    };
    let mut timing = TimingMetadata::new(
        &rendered.cpu_times,
        &rendered.gpu_samples,
        rendered.final_frame_report,
    )?;
    timing.evidence = rendered.evidence.clone();
    let time_policy = if request.terrain_run.is_some() {
        "fixed 1/60 s terrain replay steps"
    } else if matches!(request.mode, CaptureMode::Interactive) {
        "interactive elapsed wall-clock time"
    } else {
        "fixed capture time"
    };
    Ok(CaptureMetadata {
        schema: CAPTURE_METADATA_SCHEMA,
        captured_at_unix_ms,
        image: ImageMetadata {
            path: path_text(request.path),
            absolute_path: std::fs::canonicalize(request.path)
                .ok()
                .map(|path| path_text(&path)),
            width: request.size.0,
            height: request.size.1,
            internal_width: request.size.0,
            internal_height: request.size.1,
            resolution_policy: "offscreen capture target size equals PNG size",
            file_format: "png",
            pixel_format: "rgba8-srgb",
        },
        capture: CaptureRunMetadata {
            subject,
            mode: request.mode.as_str(),
            frames_rendered: rendered.cpu_times.len(),
            shadows: request.frame.shadows,
            empty: request.frame.empty,
            lod_colors,
            arguments: request.options.arguments.clone(),
            working_directory: std::env::current_dir().ok().map(|path| path_text(&path)),
            scene_path: request.options.scene.as_deref().map(path_text),
            terrain_path: request.options.terrain.as_deref().map(path_text),
            terrain_view_path: request.options.terrain_view_path.as_deref().map(path_text),
        },
        camera,
        exposure,
        time: TimeMetadata {
            simulation_seconds: finite_f64(request.time.0, "simulation time")?,
            replay_frame_index: request.terrain_run.map(|run| run.final_frame_index),
            time_step_seconds: request.terrain_run.map(|_| TERRAIN_REPLAY_TIMESTEP_SECONDS),
            frame_seed: EXPLORER_FRAME_SEED,
            seed_policy: "constant Seed(0) for every rendered frame",
            time_policy,
        },
        fixture,
        terrain,
        path_trace: rendered.path_trace.clone(),
        radiance: rendered.linear.as_ref().map(|_| RadianceMetadata {
            file: path_text(&radiance_path(request.path)),
            layout: RADIANCE_LAYOUT,
            divided_pre_exposure: pre_exposure,
            stage: "scene colour after sky, aerial perspective and surface shading (and temporal resolve, when the raster has it); before bloom, tonemap, sharpening and grading",
        }),
        timing,
        provenance: ProvenanceMetadata {
            explorer_package: env!("CARGO_PKG_NAME"),
            explorer_version: env!("CARGO_PKG_VERSION"),
            platform_os: std::env::consts::OS,
            platform_arch: std::env::consts::ARCH,
            rustc_version: rustc_version(),
            executable_fingerprint_fnv1a64: std::env::current_exe()
                .ok()
                .and_then(|path| file_fingerprint_fnv1a64(&path).ok()),
            git: git_provenance(),
            adapter: adapter_provenance(request.device),
        },
    })
}

fn capture_metadata_path(path: &Path) -> PathBuf {
    path.with_extension("capture.json")
}

fn write_capture_metadata(path: &Path, metadata: &CaptureMetadata) -> Result<PathBuf, String> {
    let sidecar = capture_metadata_path(path);
    let mut json = serde_json::to_vec_pretty(metadata)
        .map_err(|err| format!("Serialize capture metadata {}: {err}", sidecar.display()))?;
    json.push(b'\n');
    std::fs::write(&sidecar, json)
        .map_err(|err| format!("Write capture metadata {}: {err}", sidecar.display()))?;
    println!("Saved capture metadata {}", sidecar.display());
    Ok(sidecar)
}

struct CaptureSaveOutcome {
    terrain_validation: Option<TerrainValidationMetadata>,
}

fn save_rendered_capture(
    request: &CaptureRequest<'_>,
    rendered: &RenderedCapture,
) -> Result<CaptureSaveOutcome, String> {
    save_capture(request.path, request.size, &rendered.pixels)?;
    if let Some(radiance) = &rendered.linear {
        save_radiance(&radiance_path(request.path), request.size, radiance)?;
    }
    let metadata = build_capture_metadata(request, rendered)?;
    let terrain_validation = metadata
        .terrain
        .as_ref()
        .map(|terrain| terrain.validation.clone());
    write_capture_metadata(request.path, &metadata)?;
    if let Some(validation) = &terrain_validation {
        print_terrain_issues(validation);
    }
    Ok(CaptureSaveOutcome { terrain_validation })
}

fn render_offscreen_capture(
    device: &Device,
    renderer: &mut PreviewRenderer,
    size: (u32, u32),
    time: SimTime,
    frame: Frame,
    profile: bool,
) -> Result<RenderedCapture, String> {
    let target = device
        .create_texture(&TextureDesc::d2(
            "explorer capture",
            size.0,
            size.1,
            CAPTURE_FORMAT,
            TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            MemoryPool::TARGETS,
        ))
        .map_err(|err| err.to_string())?;
    let final_frame_report = renderer
        .render(Target::Texture(&target), time, frame)
        .map_err(|err| err.to_string())?;
    let pixels = device
        .read_texture_rgba8(&target)
        .map_err(|err| err.to_string())?;
    let terrain_report = renderer.terrain_report();
    device.wait_idle().map_err(|e| e.to_string())?;
    let gpu_samples = renderer.gpu_time(final_frame_report.frame)
        .map(|ms| (final_frame_report.frame, ms)).into_iter().collect();
    let mut evidence = replay::Evidence::default();
    evidence.final_vsm = replay::read_vsm(renderer)?;
    let (messages, total) = renderer.light_messages();
    evidence.light_messages = messages.to_vec();
    evidence.light_message_total = total;
    if profile && device.timer_status().submissions {
        evidence.diagnostic_passes = replay::profile(renderer, device, &target, frame, time, 1)?;
    }
    Ok(RenderedCapture {
        pixels,
        final_frame_report,
        cpu_times: vec![final_frame_report.cpu],
        gpu_samples,
        terrain_report,
        evidence,
        path_trace: None,
        linear: None,
    })
}

pub(crate) fn capture_frame(
    context: CaptureContext<'_>,
    renderer: &mut PreviewRenderer,
    path: &Path,
    size: (u32, u32),
    time: SimTime,
    frame: Frame,
) -> Result<(), String> {
    let CaptureContext {
        device,
        world,
        options,
        mode,
        interactive_terrain_failure_events,
    } = context;
    let mut rendered = render_offscreen_capture(
        device, renderer, size, time, frame, matches!(mode, CaptureMode::Fixed),
    )?;
    if options.linear {
        rendered.linear = Some(render_linear_capture(renderer, world, size, time, frame)?);
    }
    let capture_failures = rendered.terrain_report.map_or(0, |report| report.failures);
    let mut interactive_terrain_failure_events = interactive_terrain_failure_events;
    if let Some(total) = interactive_terrain_failure_events.as_mut() {
        **total = (**total).saturating_add(capture_failures);
    }
    let terrain_failure_events = interactive_terrain_failure_events.map(|total| *total);
    let request = CaptureRequest {
        device,
        world,
        options,
        path,
        size,
        time,
        frame,
        mode,
        terrain_run: None,
        terrain_failure_events,
    };
    let outcome = save_rendered_capture(&request, &rendered)?;
    if let Some(validation) = &outcome.terrain_validation
        && let Some(error) = terrain_validation_error(validation)
    {
        return Err(error);
    }
    Ok(())
}

fn save_radiance(path: &Path, size: (u32, u32), rgb: &[f32]) -> Result<(), String> {
    if rgb.len() != size.0 as usize * size.1 as usize * 3 {
        return Err(format!("Linear radiance has {} values for {} × {} pixels", rgb.len(), size.0, size.1));
    }
    let mut bytes = Vec::with_capacity(rgb.len() / 3 * 16);
    for texel in rgb.chunks_exact(3) {
        for v in [texel[0], texel[1], texel[2], 0.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).map_err(|err| format!("Write {}: {err}", path.display()))?;
    println!("Saved linear radiance {} ({} × {})", path.display(), size.0, size.1);
    Ok(())
}

fn save_capture(path: &Path, size: (u32, u32), pixels: &[u8]) -> Result<(), String> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("Create {}: {err}", parent.display()))?;
    }
    image::save_buffer_with_format(
        path,
        pixels,
        size.0,
        size.1,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|err| format!("Write {}: {err}", path.display()))?;
    println!("Saved {} ({} × {})", path.display(), size.0, size.1);
    Ok(())
}

pub(crate) fn terrain_capture(
    device: &Device,
    world: &World,
    planet: &PlanetScene,
    options: &Options,
) -> Result<(), String> {
    let mut renderer =
        PreviewRenderer::for_planet(device, planet, capture_formats(options.linear), options.shadows, options.path_trace)
            .map_err(|err| err.to_string())?;
    let (width, height) = options.size;
    let desc = TextureDesc::d2(
        "Explorer terrain replay", width, height, CAPTURE_FORMAT,
        TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS,
    );
    let mut recorder = replay::Recorder::default();
    let timed = device.timer_status().submissions;
    if options.frame_passes {
        if !timed {
            return Err("--frame-passes needs GPU submission timing".into());
        }
        recorder.profile_every_frame(&mut renderer);
    }
    let mut frame = planet.frame(options.shadows);
    let settled = std::env::var("EXPLORER_SETTLED_FRAMES").ok()
        .map(|v| v.parse::<u32>().map_err(|_| "Invalid EXPLORER_SETTLED_FRAMES"))
        .transpose()?.unwrap_or(if options.pass_times { 120 } else { 0 });
    let extra = match (options.terrain_replay, &options.terrain_cut) {
        (false, _) => 0,
        (true, Some(_)) => replay::CUT_LEN,
        (true, None) => replay::PATH_LEN,
    };
    // The camera `--terrain-cut` jumps to: the pose of another view of the same terrain, with its
    // ground clearance resolved against the terrain like the first view's.
    let cut_camera = match &options.terrain_cut {
        Some(path) => {
            let view = TerrainView::load(path)?;
            view.validate().map_err(|err| format!("{}: {err}", path.display()))?;
            let destination = PlanetScene::load(planet.source_path.clone(), view, false, None)?;
            Some(destination.frame(options.shadows).camera)
        }
        None => None,
    };
    let mut settled_frames = None;
    let mut cpu_times = Vec::new();
    let mut peak_stitched = 0usize;
    let mut total_reads = 0usize;
    let mut failures = 0usize;
    let mut total_upload_bytes = 0u64;
    let mut total_staged_meshes = 0usize;
    let mut peak_requests = 0usize;
    let mut peak_awaiting_mesh_upload = 0usize;
    let mut peak_pending_pages = 0usize;
    let mut peak_drawn_error_pixels = 0.0f64;
    let mut quiet_allocations = Vec::new();
    let mut observe_terrain = |terrain: terrain::TerrainReport, frame_allocations: u64| {
        peak_stitched = peak_stitched.max(terrain.stitched);
        total_reads = total_reads.saturating_add(terrain.reads);
        failures = failures.saturating_add(terrain.failures);
        total_upload_bytes = total_upload_bytes.saturating_add(terrain.upload_bytes);
        total_staged_meshes = total_staged_meshes.saturating_add(terrain.staged_meshes);
        peak_requests = peak_requests.max(terrain.requests);
        peak_awaiting_mesh_upload = peak_awaiting_mesh_upload.max(terrain.awaiting_mesh_upload);
        peak_pending_pages = peak_pending_pages.max(terrain.pending_pages);
        peak_drawn_error_pixels = peak_drawn_error_pixels.max(terrain.drawn_error_pixels);
        if !terrain.refining && terrain.reads == 0 && terrain.completed_reads == 0
            && terrain.failures == 0 && terrain.mesh_evictions == 0 && terrain.page_evictions == 0
        {
            quiet_allocations.push(frame_allocations);
        }
    };
    let mut warmup_end = None;
    // Path trace: the frame the cut was frozen and exported, and when tracing began.
    let mut path_start: Option<(u32, std::time::Instant)> = None;
    let mut world_wait: Option<u32> = None;
    let mut partial_tiles: Option<u32> = None;
    let mut i = 0u32;
    let (target, final_frame_report, report) = loop {
        let (phase, yaw) = if let Some(frames) = options.terrain_flight {
            let t = (f64::from(i) / (f64::from(frames.max(2) - 1) * 0.8)).min(1.0);
            let altitude = 12_000_000.0 * (planet.view.altitude_m / 12_000_000.0).powf(t);
            let pitch = -90.0 + (planet.view.pitch_degrees + 90.0) * t as f32;
            frame.camera = planet.camera(altitude, pitch);
            ("flight", 0.0)
        } else {
            match shot_motion(
                i,
                warmup_end,
                settled,
                world_wait.is_some(),
                path_start.is_some(),
                options.terrain_replay,
                options.terrain_cut.is_some(),
            ) {
                ShotMotion::Fixed { phase } => {
                    // Requested camera. A longer stream or the world wait must not turn a still shot.
                    frame = planet.frame(options.shadows);
                    (phase, 0.0)
                }
                ShotMotion::Replay { phase, yaw_offset_deg, far } => {
                    frame = planet.frame(options.shadows);
                    frame.camera.offset_heading(yaw_offset_deg.to_radians());
                    if let (true, Some(camera)) = (far, &cut_camera) {
                        frame.camera = camera.clone();
                    }
                    (phase, yaw_offset_deg)
                }
            }
        };
        let target = recorder.target(device, &desc)?;
        let allocations_before = alloc::count();
        let report = renderer.render(
            Target::Texture(&target), SimTime(f64::from(i) * TERRAIN_REPLAY_TIMESTEP_SECONDS), frame,
        ).map_err(|err| err.to_string())?;
        let allocations = alloc::count() - allocations_before;
        if (report.submissions != 1 && !options.frame_passes) || report.submissions == 0 || report.gpu_errors != 0 || report.update_errors != 0 {
            return Err(format!("Invalid replay submission at frame {}: {report:?}", report.frame));
        }
        let terrain = renderer.terrain_report().ok_or("terrain observations missing")?;
        observe_terrain(terrain, allocations);
        if let (Some(every), Some(end), Some(shot)) = (options.replay_every, warmup_end, &options.shot)
            && let Some(step) = (i - end as u32).checked_sub(settled)
            && step % every == 0
            && path_start.is_none()
        {
            let pixels = device.read_texture_rgba8(&target).map_err(|e| e.to_string())?;
            save_capture(&shot.with_extension(format!("replay-{step:04}.png")), options.size, &pixels)?;
        }
        cpu_times.push(report.cpu);
        let vsm = if options.vsm_stats { replay::read_vsm(&renderer)? } else { None };
        recorder.record(replay::Sample {
            frame: report.frame, phase, yaw_offset_deg: yaw, cpu_ms: report.cpu.into(),
            gpu_ms: None, terrain: terrain.into(), allocations, vsm, passes: Vec::new(),
        }, &mut renderer, device, timed)?;
        i = i.checked_add(1).ok_or("Replay frame overflow")?;
        if let Some(frames) = options.terrain_flight {
            if i == frames { break (target, report, terrain); }
        } else {
            if warmup_end.is_none() && !terrain.refining {
                warmup_end = Some(i);
                settled_frames = (settled != 0).then_some(settled);
            }
            if let Some(path) = options.path_trace {
                if warmup_end.is_none() && i >= 360 {
                    return Err("Terrain did not settle in 360 frames; refusing to freeze a refining cut".into());
                }
                match path_start {
                    // Honour the diagnostic window before switching phases. Starting immediately
                    // after warmup left --pass-times with zero settled samples and no saved shot.
                    None if warmup_end.is_some_and(|end| i - end >= settled) => {
                        if options.path_match {
                            renderer.start_path_trace(false).map_err(|err| err.to_string())?;
                            path_start = Some((i, std::time::Instant::now()));
                        } else if world_wait.is_none() {
                            renderer.start_path_trace(true).map_err(|err| err.to_string())?;
                            world_wait = Some(i);
                        } else {
                            let waited = i.saturating_sub(world_wait.unwrap_or(i));
                            match world_wait_decision(
                                renderer.world_trace_blocked(),
                                waited,
                                options.path_partial,
                            )? {
                                WorldWait::Continue => {}
                                WorldWait::Ready => {
                                    renderer.finish_world_trace().map_err(|err| err.to_string())?;
                                    path_start = Some((i, std::time::Instant::now()));
                                }
                                WorldWait::Partial { blocked } => {
                                    eprintln!(
                                        "World trace partial: {blocked} tiles still have no mesh after {WORLD_TRACE_WAIT_FRAMES} frames; tracing the resident set because --path-partial was set. geometry_status is partial, not a complete reference."
                                    );
                                    partial_tiles = Some(blocked);
                                    renderer.finish_world_trace().map_err(|err| err.to_string())?;
                                    path_start = Some((i, std::time::Instant::now()));
                                }
                            }
                        }
                    }
                    Some(_) if renderer.path_tracer().is_some_and(trace::PathTracer::converged) => {
                        break (target, report, terrain);
                    }
                    Some((start, _)) if i - start > 8 + 2 * path.target_samples.div_ceil(path.samples_per_frame.max(1)) => {
                        return Err(format!("Path tracer did not reach {} samples: {:?}", path.target_samples,
                            renderer.path_tracer().map(trace::PathTracer::report)));
                    }
                    _ => {}
                }
            } else if let Some(end) = warmup_end {
                if i - end >= settled.checked_add(extra).ok_or("Replay length overflow")? {
                    break (target, report, terrain);
                }
            } else if i >= 360 {
                if options.terrain_replay || settled != 0 {
                    return Err("Terrain did not settle in 360 frames".into());
                }
                break (target, report, terrain);
            }
        }
        if warmup_end.is_none() {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    };
    recorder.finish(&mut renderer, device, options)?;
    let final_frame_index = i - 1;
    let path_trace = match (options.path_trace, path_start) {
        (Some(settings), Some((start, began))) => {
            let shot = options.shot.as_deref().ok_or("--path-trace needs --shot")?;
            Some(finish_path_trace(
                &renderer,
                device,
                settings,
                shot,
                final_frame_index + 1 - start,
                began.elapsed(),
                partial_tiles,
            )?)
        }
        _ => None,
    };
    let mut evidence = recorder.evidence;
    evidence.final_vsm = replay::read_vsm(&renderer)?;
    let (messages, total) = renderer.light_messages();
    evidence.light_messages = messages.to_vec();
    evidence.light_message_total = total;
    if options.terrain_cut.is_some() {
        let rows: Vec<_> = evidence.frames.iter().map(|r| replay::CutRow {
            phase: r.phase,
            cpu_ms: r.cpu_ms.total,
            gpu_ms: r.gpu_ms,
            refining: r.terrain.refining,
            shadow: r.vsm.as_ref().map(|v| (v.drawn, v.pending, v.overflow)),
        }).collect();
        evidence.cuts = replay::cut_reports(&rows);
        for c in &evidence.cuts {
            println!(
                "Cut {}: {} frames, shadows settled after {:?}, terrain settled after {:?}, frames with incomplete shadows {:?}, peak pages drawn {:?}, worst CPU {:.2} ms, worst GPU {:?} ms",
                c.phase, c.frames, c.frames_until_shadows_settled, c.frames_until_terrain_settled,
                c.frames_with_incomplete_shadows, c.peak_drawn_pages, c.worst_cpu_ms, c.worst_gpu_ms,
            );
        }
    }
    let gpu_samples: Vec<_> = evidence.frames.iter()
        .filter_map(|row| row.gpu_ms.map(|ms| (row.frame, ms))).collect();
    if settled_frames.is_some() {
        let rows = evidence.frames.iter().filter(|row| row.phase == "settled");
        let cpu = summarize_ms(&rows.clone().map(|row| row.cpu_ms.total).collect::<Vec<_>>(), "settled CPU")?;
        println!("Settled CPU p50 {:.3} p99 {:.3} ms over {} frames", cpu.p50_ms, cpu.p99_ms, cpu.samples);
        if timed {
            let gpu = summarize_ms(&rows.filter_map(|row| row.gpu_ms).collect::<Vec<_>>(), "settled GPU")?;
            println!("Settled whole-frame GPU p50 {:.3} p99 {:.3} ms over {} frames", gpu.p50_ms, gpu.p99_ms, gpu.samples);
        }
    }
    let time = SimTime(f64::from(final_frame_index) * TERRAIN_REPLAY_TIMESTEP_SECONDS);
    if options.pass_times || (timed && options.shot.is_some()) {
        let diagnostic = device.create_texture(&desc).map_err(|e| e.to_string())?;
        let mut count = if options.pass_times { settled.max(1) } else { 1 };
        if let Some(settings) = options.path_trace {
            // Reference readback is complete, and the diagnostic target is independent.
            // Profile actual path dispatches, not just repeated resolves of a finished image.
            renderer.restart_path_trace().map_err(|e| e.to_string())?;
            count = count.min(settings.target_samples.div_ceil(settings.samples_per_frame.max(1)));
        }
        evidence.diagnostic_passes = replay::profile(&mut renderer, device, &diagnostic, frame, time, count)?;
    }
    let run_totals = TerrainRunTotals {
        final_frame_index,
        settled_frames,
        total_reads,
        total_failures: failures,
        total_upload_bytes,
        total_staged_meshes,
        peak_stitched,
        peak_requests,
        peak_awaiting_mesh_upload,
        peak_pending_pages,
        peak_drawn_error_pixels,
        requested_flight_frames: options.terrain_flight,
        quiet_frame_allocations: alloc::QuietFrameAllocations::new(&quiet_allocations),
    };
    let validation = assess_terrain(report, failures, options.max_drawn_error_pixels);
    println!(
        "{} rendered terrain frames at {width}×{height}; final replay frame {final_frame_index}",
        cpu_times.len(),
    );
    println!(
        "Terrain final report: drawn={} deepest={} selected={} cost_draws={} cost_triangles={} selected_deepest={} resident_deepest={} selected_error_pixels={:.6} drawn_error_pixels={:.6} balance_coarsened={} balance_loss_levels={} stitched={} max_stitch_difference={}",
        report.drawn,
        report.deepest,
        report.selected,
        report.cost_draws,
        report.cost_triangles,
        report.selected_deepest,
        report.resident_deepest,
        report.selected_error_pixels,
        report.drawn_error_pixels,
        report.balance_coarsened,
        report.balance_loss_levels,
        report.stitched,
        report.max_stitch_difference,
    );
    println!(
        "Terrain streaming/residency: requests={} awaiting_mesh_upload={} staged_meshes={} reads={} failures={} ready_pages={} pending_pages={} failed_pages={} upload_bytes={} refining={} mesh_bytes={} resident={}",
        report.requests,
        report.awaiting_mesh_upload,
        report.staged_meshes,
        report.reads,
        report.failures,
        report.ready_pages,
        report.pending_pages,
        report.failed_pages,
        report.upload_bytes,
        report.refining,
        report.mesh_bytes,
        report.resident,
    );
    println!(
        "Terrain replay totals: reads={total_reads} failures={failures} upload_bytes={total_upload_bytes} staged_meshes={total_staged_meshes} peak_stitched={peak_stitched} peak_requests={peak_requests} peak_awaiting_mesh_upload={peak_awaiting_mesh_upload} peak_pending_pages={peak_pending_pages} peak_drawn_error_pixels={peak_drawn_error_pixels:.6}"
    );
    if let Some(s) = renderer.virtual_shadow_stats().map_err(|e| e.to_string())? {
        println!(
            "Virtual shadow pages (last frame): requested={} needed={} resident={} drawn={} pending={} overflow={} free={} level bias={}; since the last of {} resets: peak drawn={} peak pending={}",
            s.requested,
            s.needed,
            s.resident,
            s.dirty - s.pending.min(s.dirty),
            s.pending,
            s.overflow,
            s.free,
            s.level_bias,
            s.resets,
            s.peak_drawn,
            s.peak_pending
        );
    }
    match run_totals.quiet_frame_allocations {
        Some(quiet) => println!(
            "Heap allocations per quiet frame: least {} median {} worst {} over {} frames",
            quiet.least, quiet.median, quiet.worst, quiet.frames
        ),
        None => println!("Heap allocations per quiet frame: no frame was free of streaming work"),
    }
    println!(
        "Terrain validation status: {} (drawn_error_pixels={:.6})",
        validation.status, report.drawn_error_pixels
    );
    let cpu_values = cpu_times
        .iter()
        .map(|times| times.total)
        .collect::<Vec<_>>();
    let cpu_summary = summarize_ms(&cpu_values, "CPU total")?;
    println!(
        "CPU p50 {:.2} ms, p99 {:.2} ms, worst {:.2} ms over {} frames",
        cpu_summary.p50_ms, cpu_summary.p99_ms, cpu_summary.worst_ms, cpu_summary.samples
    );
    if gpu_samples.is_empty() {
        println!("GPU timing unavailable: no completed frame timing was reported");
    } else {
        let gpu_values = gpu_samples
            .iter()
            .map(|(_, elapsed)| *elapsed)
            .collect::<Vec<_>>();
        let gpu_summary = summarize_ms(&gpu_values, "GPU total")?;
        println!(
            "GPU p50 {:.2} ms, p99 {:.2} ms, worst {:.2} ms over {} completed frames",
            gpu_summary.p50_ms, gpu_summary.p99_ms, gpu_summary.worst_ms, gpu_summary.samples
        );
    }

    let validation_failure = terrain_validation_error(&validation);
    if let Some(path) = &options.shot {
        let pixels = device
            .read_texture_rgba8(&target)
            .map_err(|err| err.to_string())?;
        let rendered = RenderedCapture {
            pixels,
            final_frame_report,
            cpu_times,
            gpu_samples,
            terrain_report: Some(report),
            evidence,
            path_trace,
            linear: if options.linear { Some(render_linear_capture(&mut renderer, world, options.size, time, frame)?) } else { None },
        };
        let request = CaptureRequest {
            device,
            world,
            options,
            path,
            size: options.size,
            time: SimTime(f64::from(final_frame_index) * TERRAIN_REPLAY_TIMESTEP_SECONDS),
            frame,
            mode: if options.terrain_replay {
                CaptureMode::TerrainReplay
            } else if options.terrain_flight.is_some() {
                CaptureMode::TerrainFlight
            } else {
                CaptureMode::Fixed
            },
            terrain_run: Some(run_totals),
            terrain_failure_events: Some(failures),
        };
        save_rendered_capture(&request, &rendered)?;
    } else {
        print_terrain_issues(&validation);
    }
    if let Some(error) = validation_failure {
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(arguments: &[&str]) -> Vec<String> {
        arguments
            .iter()
            .map(|argument| (*argument).to_string())
            .collect()
    }

    #[test]
    fn capture_metadata_path_replaces_the_image_extension() {
        assert_eq!(
            capture_metadata_path(Path::new("target/captures/baseline.png")),
            PathBuf::from("target/captures/baseline.capture.json")
        );
        assert_eq!(
            capture_metadata_path(Path::new("baseline")),
            PathBuf::from("baseline.capture.json")
        );
    }

    #[test]
    fn runtime_source_fingerprint_covers_runtime_inputs_not_tests_or_docs() {
        for path in [
            "Cargo.toml",
            "Cargo.lock",
            "apps/explorer/src/main.rs",
            "apps/explorer/scenes/rosengarten-reference.json",
            "crates/terrain/src/feature.rs",
            "crates/shaders/wesl/atmosphere.wesl",
            "crates/sky/Cargo.toml",
        ] {
            assert!(runtime_source_path(path), "{path} should be covered");
        }
        for path in [
            "apps/explorer/README.md",
            "crates/gpu/tests/allocations.rs",
            "lab/rayquery-spike/src/main.rs",
            "docs/plans/snow-panorama.md",
        ] {
            assert!(!runtime_source_path(path), "{path} should be excluded");
        }
    }

    #[test]
    fn drawn_error_threshold_requires_terrain_and_rejects_invalid_values() {
        let options = Options::parse_args(&strings(&[
            "--terrain",
            "target/elevation/earth",
            "--max-drawn-error-pixels",
            "1.5",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(options.max_drawn_error_pixels, Some(1.5));

        for value in ["-1", "NaN", "inf"] {
            assert!(
                Options::parse_args(&strings(&[
                    "--terrain",
                    "target/elevation/earth",
                    "--max-drawn-error-pixels",
                    value,
                ]))
                .is_err(),
                "threshold {value} should be rejected"
            );
        }
        assert!(
            Options::parse_args(&strings(&["--max-drawn-error-pixels", "1"]))
                .err()
                .unwrap()
                .contains("require --terrain")
        );
    }

    #[test]
    fn terrain_validation_reports_thresholds_failures_and_coarser_draw_depth() {
        let report = terrain::TerrainReport {
            declined_splits: 0,
            deepest: 3,
            selected_deepest: 5,
            selected: 4,
            drawn_error_pixels: 2.5,
            balance_coarsened: 2,
            balance_loss_levels: 1,
            failed_pages: 1,
            refining: true,
            resident_deepest: 4,
            ..Default::default()
        };
        let validation = assess_terrain(report, 2, Some(1.0));
        assert_eq!(validation.status, "failed");
        assert!(validation.drawn_error_exceeds_threshold);
        assert!(validation.drawn_below_selected_depth);
        assert_eq!(validation.selection_draw_level_gap, 2);
        assert_eq!(validation.resident_selection_level_gap, 1);
        let codes = validation
            .issues
            .iter()
            .map(|issue| issue.code)
            .collect::<Vec<_>>();
        assert!(codes.contains(&"drawn_error_exceeds_threshold"));
        assert!(codes.contains(&"terrain_page_failures"));
        assert!(codes.contains(&"terrain_still_refining"));
        assert!(codes.contains(&"edge_balance_coarsened_selection"));
        assert!(codes.contains(&"resident_level_below_selected"));
        assert!(codes.contains(&"drawn_level_below_selected"));
        assert!(terrain_validation_error(&validation).is_some());
    }

    #[test]
    fn saturated_selection_budget_is_reported_when_error_exceeds_quality_target() {
        let settings = terrain::TerrainSettings::default();
        let report = terrain::TerrainReport {
            declined_splits: 0,
            cost_draws: settings.selection.draw.draws - 1,
            draw_limited: true,
            drawn_error_pixels: settings.quality.target_pixels + 0.5,
            ..Default::default()
        };
        let validation = assess_terrain(report, 0, None);
        assert_eq!(validation.status, "warning");
        assert!(
            validation
                .issues
                .iter()
                .any(|issue| issue.code == "selection_budget_saturated")
        );
        assert!(terrain_validation_error(&validation).is_none());

        let below_target = terrain::TerrainReport {
            drawn_error_pixels: settings.quality.target_pixels,
            ..report
        };
        assert!(
            assess_terrain(below_target, 0, None)
                .issues
                .iter()
                .all(|issue| issue.code != "selection_budget_saturated")
        );
    }

    #[test]
    fn terrain_pages_in_retry_backoff_are_failures_without_new_events() {
        let report = terrain::TerrainReport {
            declined_splits: 0,
            failed_pages: 1,
            ..Default::default()
        };
        let validation = assess_terrain(report, 0, None);
        assert_eq!(validation.status, "failed");
        assert_eq!(validation.total_failure_events, 0);
        assert!(
            validation
                .issues
                .iter()
                .any(|issue| issue.code == "terrain_page_failures")
        );
        assert!(terrain_validation_error(&validation).is_some());
    }

    #[test]
    fn non_finite_selected_or_drawn_error_is_a_validation_failure() {
        for (selected, drawn) in [(f64::NAN, 0.0), (0.0, f64::INFINITY)] {
            let report = terrain::TerrainReport {
            declined_splits: 0,
                selected_error_pixels: selected,
                drawn_error_pixels: drawn,
                ..Default::default()
            };
            let validation = assess_terrain(report, 0, None);
            assert_eq!(validation.status, "failed");
            assert!(terrain_validation_error(&validation).is_some());
        }
    }

    #[test]
    fn negative_selected_or_drawn_error_is_a_validation_failure() {
        for (selected, drawn) in [(-0.1, 0.0), (0.0, -0.1)] {
            let report = terrain::TerrainReport {
            declined_splits: 0,
                selected_error_pixels: selected,
                drawn_error_pixels: drawn,
                ..Default::default()
            };
            let validation = assess_terrain(report, 0, None);
            assert_eq!(validation.status, "failed");
            assert!(terrain_validation_error(&validation).is_some());
        }
    }

    #[test]
    fn drawn_error_equal_to_threshold_does_not_exceed_it() {
        let report = terrain::TerrainReport {
            declined_splits: 0,
            deepest: 5,
            selected_deepest: 5,
            drawn_error_pixels: 2.5,
            ..Default::default()
        };
        let validation = assess_terrain(report, 0, Some(2.5));
        assert_eq!(validation.status, "passed");
        assert!(!validation.drawn_error_exceeds_threshold);
        assert!(validation.issues.is_empty());
        assert!(terrain_validation_error(&validation).is_none());
    }

    #[test]
    fn timing_distribution_reports_p50_p99_and_worst() {
        let summary = summarize_ms(&[1.0, 2.0, 3.0, 100.0], "test").unwrap();
        assert_eq!(summary.samples, 4);
        assert_eq!(summary.mean_ms, 26.5);
        assert_eq!(summary.min_ms, 1.0);
        assert_eq!(summary.p50_ms, 2.0);
        assert_eq!(summary.p99_ms, 100.0);
        assert_eq!(summary.worst_ms, 100.0);
        assert!(summarize_ms(&[f64::NAN], "test").is_err());
        assert!(summarize_ms(&[], "test").is_err());
    }

    fn sample_capture_metadata() -> CaptureMetadata {
        let report = terrain::TerrainReport {
            declined_splits: 0,
            draw_limited: false,
            triangle_limited: false,
            drawn: 12,
            deepest: 5,
            selected_deepest: 5,
            selected: 12,
            cost_draws: 12,
            cost_triangles: 98_304,
            selected_error_pixels: 0.2,
            drawn_error_pixels: 0.25,
            balance_coarsened: 0,
            balance_loss_levels: 0,
            stitched: 2,
            max_stitch_difference: 1,
            requests: 0,
            awaiting_mesh_upload: 0,
            staged_meshes: 0,
            reads: 1,
            failures: 0,
            completed_reads: 1,
            max_read_frames: Some(2),
            page_evictions: 0,
            mesh_evictions: 0,
            ready_pages: 4,
            pending_pages: 0,
            failed_pages: 0,
            boundary_upload_bytes: 0,
            upload_bytes: 4096,
            refining: false,
            mesh_bytes: 1 << 20,
            resident: 20,
            resident_deepest: 5,
            placement: Default::default(),
        };
        let validation = assess_terrain(report, 0, Some(1.0));
        CaptureMetadata {
            schema: CAPTURE_METADATA_SCHEMA,
            captured_at_unix_ms: 0,
            image: ImageMetadata {
                path: "target/capture.png".into(),
                absolute_path: None,
                width: 1920,
                height: 1080,
                internal_width: 1920,
                internal_height: 1080,
                resolution_policy: "offscreen capture target size equals PNG size",
                file_format: "png",
                pixel_format: "rgba8-srgb",
            },
            capture: CaptureRunMetadata {
                subject: "terrain",
                mode: "fixed",
                frames_rendered: 3,
                shadows: true,
                empty: false,
                lod_colors: Some(false),
                arguments: vec!["--terrain".into(), "target/elevation/earth".into()],
                working_directory: Some("test-workdir".into()),
                scene_path: None,
                terrain_path: Some("target/elevation/earth".into()),
                terrain_view_path: None,
            },
            camera: CameraMetadata {
                coordinate_frame: "terrain body-centered planet frame, metres",
                position_m: [0.0, 6_400_000.0, 0.0],
                rotation_quaternion_xyzw: [0.0, 0.0, 0.0, 1.0],
                forward_vector: [0.0, 0.0, -1.0],
                projection: ProjectionMetadata {
                    kind: "perspective",
                    vertical_fov_radians: 55.0f32.to_radians(),
                    vertical_fov_degrees: 55.0,
                    near_m: 0.05,
                },
            },
            exposure: ExposureMetadata {
                ev100: 14.0,
                adjustment_stops: 0.0,
                source: "test exposure",
                pre_exposure: 0.0001,
            },
            time: TimeMetadata {
                simulation_seconds: 2.0 / 60.0,
                replay_frame_index: Some(2),
                time_step_seconds: Some(1.0 / 60.0),
                frame_seed: EXPLORER_FRAME_SEED,
                seed_policy: "constant Seed(0) for every rendered frame",
                time_policy: "fixed 1/60 s terrain replay steps",
            },
            fixture: None,
            terrain: Some(TerrainCaptureMetadata {
                asset: TerrainAssetMetadata {
                    path: "target/elevation/earth".into(),
                    name: "earth".into(),
                    reference_radius_m: 6_371_000.0,
                    patch_quads_per_edge: 32,
                    stitch_max_level_difference: 5,
                    catalog_fingerprint_fnv1a64: "fnv1a64:0123456789abcdef:1024".into(),
                },
                view: TerrainView::default(),
                settings: terrain_settings_metadata(terrain::TerrainSettings::default()).unwrap(),
                atmosphere: atmosphere_metadata(
                    render_core::shaders::atmosphere::Atmosphere::earth(),
                )
                .unwrap(),
                lighting: TerrainLightingMetadata {
                    sun_azimuth_degrees: 180.0,
                    sun_elevation_degrees: 30.0,
                    sun_illuminance_at_1au_lux: 100_000.0,
                    sun_color: [1.0, 1.0, 1.0],
                    sun_distance_from_body_center_m: crate::planet::SUN_DISTANCE_M,
                    sun_radius_m: crate::planet::SUN_RADIUS_M,
                    sun_luminous_intensity_cd: 100_000.0
                        * crate::planet::SUN_DISTANCE_M
                        * crate::planet::SUN_DISTANCE_M,
                    toward_sun_planet_frame: [0.0, 0.5, 0.8660254],
                    effective_toward_sun_planet_frame: [0.0, 0.5, 0.8660254],
                    light_turn_radians: 0.0,
                    shadows_enabled: true,
                },
                report: report.into(),
                run: Some(TerrainRunMetadata {
                    frames_rendered: 3,
                    final_frame_index: 2,
                    requested_flight_frames: None,
                    settled_frames: Some(1),
                    quiet_frame_allocations: None,
                    fixed_time_step_seconds: 1.0 / 60.0,
                    total_reads: 4,
                    total_failure_events: 0,
                    total_upload_bytes: 8192,
                    total_staged_meshes: 2,
                    peak_stitched: 2,
                    peak_requests: 1,
                    peak_awaiting_mesh_upload: 1,
                    peak_pending_pages: 1,
                    peak_drawn_error_pixels: 0.5,
                }),
                validation,
            }),
            path_trace: None,
            radiance: None,
            timing: TimingMetadata::new(
                &[CpuTimes::default()],
                &[(1, 2.0)],
                FrameReport::default(),
            )
            .unwrap(),
            provenance: ProvenanceMetadata {
                explorer_package: "explorer",
                explorer_version: "test",
                platform_os: "test-os",
                platform_arch: "test-arch",
                rustc_version: Some("rustc test".into()),
                executable_fingerprint_fnv1a64: Some("fnv1a64:fedcba9876543210:4096".into()),
                git: GitProvenance {
                    available: true,
                    commit: Some("0123456789abcdef".into()),
                    branch: Some("main".into()),
                    dirty: Some(false),
                    status_porcelain_v1: Some(String::new()),
                    source_fingerprint_fnv1a64: Some("fnv1a64:0123456789abcdef:1".into()),
                    error: None,
                },
                adapter: AdapterProvenance {
                    name: "test adapter".into(),
                    backend: "test",
                    device_type: "test",
                    driver: "test driver".into(),
                },
            },
        }
    }

    #[test]
    fn capture_metadata_serializes_required_machine_readable_fields() {
        let json = serde_json::to_value(sample_capture_metadata()).unwrap();
        assert_eq!(json["schema"], CAPTURE_METADATA_SCHEMA);
        assert_eq!(json["image"]["path"], "target/capture.png");
        assert_eq!(json["image"]["width"].as_u64(), Some(1920));
        assert_eq!(json["image"]["height"].as_u64(), Some(1080));
        assert!(json["camera"]["position_m"].is_array());
        assert_eq!(
            json["camera"]["projection"]["vertical_fov_degrees"].as_f64(),
            Some(55.0)
        );
        assert!(json["terrain"]["view"]["latitude"].is_number());
        assert!(
            json["terrain"]["settings"]["quality_target_error_pixels"].is_number(),
            "terrain quality settings should be machine-readable"
        );
        assert!(json["terrain"]["asset"]["catalog_fingerprint_fnv1a64"].is_string());
        assert!(json["terrain"]["lighting"]["sun_illuminance_at_1au_lux"].is_number());
        assert!(json["exposure"]["ev100"].is_number());
        assert_eq!(json["time"]["frame_seed"].as_u64(), Some(0));
        assert!(json["timing"]["cpu"]["total_ms"]["p50_ms"].is_number());
        assert!(json["timing"]["gpu"]["total_ms"]["p99_ms"].is_number());
        assert!(json["provenance"]["git"]["commit"].is_string());
        assert!(json["provenance"]["git"]["source_fingerprint_fnv1a64"].is_string());
        assert_eq!(json["provenance"]["rustc_version"], "rustc test");
        assert!(json["provenance"]["executable_fingerprint_fnv1a64"].is_string());
        assert!(json["provenance"]["adapter"]["backend"].is_string());
        for field in [
            "drawn",
            "deepest",
            "selected_deepest",
            "selected",
            "cost_draws",
            "cost_triangles",
            "selected_error_pixels",
            "drawn_error_pixels",
            "balance_coarsened",
            "balance_loss_levels",
            "stitched",
            "max_stitch_difference",
            "requests",
            "awaiting_mesh_upload",
            "staged_meshes",
            "reads",
            "failures",
            "ready_pages",
            "pending_pages",
            "failed_pages",
            "upload_bytes",
            "refining",
            "mesh_bytes",
            "resident",
            "resident_deepest",
        ] {
            assert!(
                json["terrain"]["report"].get(field).is_some(),
                "terrain report is missing {field}"
            );
        }
        assert_eq!(json["terrain"]["run"]["settled_frames"].as_u64(), Some(1));
        assert_eq!(
            json["terrain"]["run"]["total_staged_meshes"].as_u64(),
            Some(2)
        );
        assert_eq!(
            json["terrain"]["run"]["peak_awaiting_mesh_upload"].as_u64(),
            Some(1)
        );
        assert_eq!(json["terrain"]["validation"]["status"], "passed");
        assert_eq!(
            json["terrain"]["validation"]["total_failure_events"].as_u64(),
            Some(0)
        );
    }

    #[test]
    fn capture_metadata_sidecar_is_written_as_parseable_json() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "explorer-capture-metadata-test-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let image_path = directory.join("capture.png");
        let mut metadata = sample_capture_metadata();
        metadata.image.path = path_text(&image_path);
        let sidecar = write_capture_metadata(&image_path, &metadata).unwrap();
        assert_eq!(sidecar, directory.join("capture.capture.json"));
        let written = std::fs::read_to_string(&sidecar).unwrap();
        let json: serde_json::Value = serde_json::from_str(&written).unwrap();
        assert_eq!(json["schema"], CAPTURE_METADATA_SCHEMA);
        assert_eq!(json["image"]["path"], path_text(&image_path));
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn world_wait_and_match_keep_the_same_requested_camera() {
        // Catches world_wait falling through into replay::pose and turning a still shot.
        let world = shot_motion(220, Some(20), 0, true, false, false, false);
        let matched = shot_motion(22, Some(12), 0, false, true, false, false);
        let tracing_after_wait = shot_motion(220, Some(20), 0, true, true, false, false);
        assert_eq!(world, ShotMotion::Fixed { phase: "world" });
        assert_eq!(matched, ShotMotion::Fixed { phase: "path" });
        assert_eq!(tracing_after_wait, ShotMotion::Fixed { phase: "path" });
        assert_eq!(super::replay::pose(200).1, 180.0);
        assert_eq!(super::replay::pose(10).1, 15.0);
        let still = shot_motion(220, Some(20), 0, false, false, false, false);
        assert_eq!(still, ShotMotion::Fixed { phase: "settled" });
    }

    #[test]
    fn replay_motion_still_uses_pose_after_settled_frames() {
        // Catches a camera lock that also freezes the terrain replay's turn.
        let holding = shot_motion(100, Some(20), 120, false, false, true, false);
        assert_eq!(holding, ShotMotion::Fixed { phase: "settled" });
        let turning = shot_motion(220, Some(20), 0, false, false, true, false);
        let (phase, yaw) = super::replay::pose(200);
        assert_eq!(turning, ShotMotion::Replay { phase, yaw_offset_deg: yaw, far: false });
        assert_eq!(yaw, 180.0);
    }

    #[test]
    fn world_wait_timeout_is_not_a_silent_reference() {
        // Catches the 240-frame give-up exporting missing tiles as a complete ground truth.
        assert_eq!(world_wait_decision(0, 500, false).unwrap(), WorldWait::Ready);
        assert_eq!(world_wait_decision(4, WORLD_TRACE_WAIT_FRAMES, false).unwrap(), WorldWait::Continue);
        let refused = world_wait_decision(12, WORLD_TRACE_WAIT_FRAMES + 1, false).unwrap_err();
        assert!(refused.contains("12"));
        assert!(refused.contains("partial"));
        assert!(refused.contains("reference"));
        assert_eq!(
            world_wait_decision(12, WORLD_TRACE_WAIT_FRAMES + 1, true).unwrap(),
            WorldWait::Partial { blocked: 12 },
        );
        assert!(world_wait_decision(u32::MAX, WORLD_TRACE_WAIT_FRAMES + 1, true).is_err());
    }

    #[test]
    fn coverage_allows_empty_sky_and_extra_hits_and_rejects_missed_raster() {
        // Catches a check that fails an empty sky or extra world hits, or accepts a silent miss.
        let empty_sky = path_coverage(trace::Coverage { raster: 0, traced: 0, disagree: 0 }).unwrap();
        assert!(path_coverage_rejection(&empty_sky).is_none());
        let extra = path_coverage(trace::Coverage { raster: 10_000, traced: 14_900, disagree: 5_100 }).unwrap();
        assert_eq!((extra.missed, extra.extra), (100, 5_000));
        assert!(path_coverage_rejection(&extra).is_none());
        let sky_with_hits = path_coverage(trace::Coverage { raster: 0, traced: 40, disagree: 40 }).unwrap();
        assert_eq!((sky_with_hits.missed, sky_with_hits.extra), (0, 40));
        assert!(path_coverage_rejection(&sky_with_hits).is_none());
        let silent = path_coverage(trace::Coverage { raster: 800, traced: 0, disagree: 800 }).unwrap();
        let rejection = path_coverage_rejection(&silent).unwrap();
        assert!(rejection.contains("missed 800"));
        assert!(rejection.contains("800"));
        let over = path_coverage(trace::Coverage { raster: 10_000, traced: 9_899, disagree: 101 }).unwrap();
        assert_eq!(over.missed, 101);
        assert!(path_coverage_rejection(&over).is_some());
        assert!(path_coverage(trace::Coverage { raster: 3, traced: 1, disagree: 1 }).is_err());
    }

    #[test]
    fn path_noise_reports_pixels_including_dark_sky() {
        // Catches noise quantiles that drop zero-luminance sky or hide how many pixels they used.
        let mean = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]];
        let error = [0.0, 0.1, 0.2, 0.4];
        let noise = summarize_path_noise(&mean, &error).unwrap();
        assert_eq!(noise.absolute_pixels, 4);
        assert_eq!(noise.relative_pixels, 2);
        assert_eq!(noise.absolute_p50, Some(0.2));
        assert!(noise.relative_p50.unwrap() > 0.0);
        let black = summarize_path_noise(&[[0.0, 0.0, 0.0]], &[0.05]).unwrap();
        assert_eq!(black.relative_pixels, 0);
        assert!(black.relative_p50.is_none());
        assert_eq!(black.absolute_pixels, 1);
        assert_eq!(black.absolute_p50, Some(0.05));
    }

    #[test]
    fn path_radiance_layout_names_sky_on_misses() {
        // Catches the layout string that called a miss zero instead of sky radiance.
        assert!(PATH_RADIANCE_LAYOUT.contains("sky radiance on misses"));
        assert!(!PATH_RADIANCE_LAYOUT.contains("0 where no geometry"));
    }

    #[test]
    fn path_direct_is_sun_only_and_bounces_default_to_32() {
        // Catches --path-direct leaving the sky on, and the help claiming a bounce default of 6.
        let direct = Options::parse_args(&strings(&[
            "--terrain",
            "terrain",
            "--shot",
            "out.png",
            "--path-trace",
            "16",
            "--path-direct",
        ]))
        .unwrap()
        .unwrap();
        let path = direct.path_trace.unwrap();
        assert_eq!(path.max_bounces, 0);
        assert!(path.no_sky);
        assert!(!path.no_sun);
        let defaults = Options::parse_args(&strings(&[
            "--terrain",
            "terrain",
            "--shot",
            "out.png",
            "--path-trace",
            "16",
        ]))
        .unwrap()
        .unwrap();
        let path = defaults.path_trace.unwrap();
        assert_eq!(path.max_bounces, 32);
        assert_eq!(path.sky_steps, 32);
        assert!(!path.no_sky);
        assert!(!path.no_sun);
        assert!(crate::USAGE.contains("default 32"));
        assert!(crate::USAGE.contains("sun only, no sky"));
        assert!(!crate::USAGE.contains("default 6"));
        assert!(!crate::USAGE.contains("only through bounces"));
        let partial = Options::parse_args(&strings(&[
            "--terrain",
            "terrain",
            "--shot",
            "out.png",
            "--path-trace",
            "16",
            "--path-partial",
        ]))
        .unwrap()
        .unwrap();
        assert!(partial.path_partial);
        assert!(!partial.path_match);
        assert!(
            Options::parse_args(&strings(&[
                "--terrain",
                "terrain",
                "--shot",
                "out.png",
                "--path-trace",
                "16",
                "--path-match",
                "--path-partial",
            ]))
            .is_err()
        );
    }
}
