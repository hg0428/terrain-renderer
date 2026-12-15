//! Capture-only instrumentation. Normal frames run in one submission. Profiling happens
//! after the saved frame, so a pass timestamp can never enter the frame distribution.
use super::*;
use gpu::Texture;
use render_core::graph::PassTime;

pub(super) const PATH_LEN: u32 = 1020;

pub(super) fn pose(i: u32) -> (&'static str, f32) {
    match i {
        0..120 => ("turn", 1.5 * i as f32),
        120..300 => ("away", 180.0),
        300..420 => ("reverse", 1.5 * (420 - i) as f32),
        420..660 => ("return", 0.0),
        660..780 => ("pan", (i - 660) as f32 / 20.0),
        780..900 => ("pan_back", (900 - i) as f32 / 20.0),
        _ => ("recovery", 0.0),
    }
}

/// Unfinished submissions allowed while every pass is its own submission. `gpu` keeps the times
/// of the latest 1,024 submissions, and the graph looks each pass's time up there after the frame
/// ran: if the GPU lags the CPU by more than that, the whole backlog finishes at once and the
/// oldest times are gone before anyone reads them. That was the intermittent "Missing GPU time
/// for diagnostic frame": it needs a GPU slower than the CPU by 30 frames (a loaded machine) and
/// shows in the earliest frames of the run (`gpu` reproduction: 4,000 submissions with no reads
/// between left times for the last 1,024 only).
const BACKLOG_LIMIT: u64 = 400;

/// Waits for the GPU when per-pass submissions have piled up beyond [`BACKLOG_LIMIT`].
pub(super) fn bound_backlog(device: &Device) -> Result<(), String> {
    let (submitted, completed) = device.submission_counts();
    if submitted.saturating_sub(completed) > BACKLOG_LIMIT {
        device.wait_idle().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// `--terrain-cut` replay: hold the view, cut to another view's camera, hold, cut back and hold.
pub(super) const CUT_BASE: u32 = 60;
pub(super) const CUT_HOLD: u32 = 240;
pub(super) const CUT_LEN: u32 = CUT_BASE + 2 * CUT_HOLD;

/// Phase of step `i` of the cut replay, and whether the camera is at the destination.
pub(super) fn cut_pose(i: u32) -> (&'static str, bool) {
    match i {
        0..CUT_BASE => ("cut_base", false),
        _ if i < CUT_BASE + CUT_HOLD => ("cut_far", true),
        _ => ("cut_back", false),
    }
}

#[derive(Clone, Serialize)]
pub(super) struct Sample {
    pub frame: u64,
    pub phase: &'static str,
    pub yaw_offset_deg: f32,
    pub cpu_ms: CpuTimesMetadata,
    pub gpu_ms: Option<f64>,
    pub terrain: TerrainReportMetadata,
    pub allocations: u64,
    /// Virtual shadow counters after this frame (`--vsm-stats`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vsm: Option<VsmRow>,
    /// This frame's passes and their GPU ms, in submission order (`--frame-passes`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub passes: Vec<(&'static str, f64)>,
}

/// The virtual shadow and local-light counters after one frame (`Lighting::virtual_shadow_stats`,
/// `virtual_shadow_map_drawn`, `cluster_stats`, `view_lights`).
#[derive(Clone, Serialize)]
pub(super) struct VsmRow {
    /// Pages asked for by pixels and around the camera.
    pub requested: u32,
    /// Requested pages that had no physical page before allocation.
    pub needed: u32,
    /// Pages drawn this frame (needed drawing, less those left for later frames).
    pub drawn: u32,
    /// Pages left for later frames (a coarser level stands in meanwhile).
    pub pending: u32,
    /// Requested pages that got no physical page (a coarser level stands in).
    pub overflow: u32,
    pub resident: u32,
    pub free: u32,
    /// Levels every pixel's shadow is coarsened by because the pool was full.
    pub level_bias: f32,
    /// Times every cached page was dropped, since lighting was registered.
    pub resets: u32,
    /// `resets` by cause (`lighting::vsm::RESET_CAUSES`), pages' page-table ranges released and
    /// maps redrawn in place since registration.
    pub reset_causes: Vec<u32>,
    pub released: u32,
    pub redrawn: u32,
    /// Page-table entries the planned maps use, of the configured budget.
    pub entries: u32,
    /// Caster spheres reported changed this frame, and the page rectangles they and moved spaces
    /// made (a rectangle redraws the resident requested pages under it).
    pub changed_casters: u32,
    pub invalid_rects: [u32; 2],
    pub peak_drawn: u32,
    pub peak_pending: u32,
    /// Maps planned this frame, and the pages each one drew (the first maps only).
    pub maps: u32,
    pub map_drawn: Vec<u32>,
    /// Lights resolved for the view, and those with a shadow map (the rest are unshadowed).
    pub lights: u32,
    pub shadowed_lights: u32,
    /// One entry per view with local lights.
    pub clusters: Vec<ClusterRow>,
}

#[derive(Clone, Serialize)]
pub(super) struct ClusterRow {
    pub view: u32,
    pub lights: u32,
    pub occupied: u32,
    pub entries: u64,
    pub longest: u32,
    pub overflowed: u32,
    pub words_used: u32,
    pub capacity: u32,
}

/// Reads the counters of the frame just rendered. Each read blocks until the GPU has finished
/// that frame (`Device::read_buffer` submits a copy and waits), so a capture that reads every
/// frame runs CPU and GPU one after the other; planet scenes only, `None` elsewhere.
pub(super) fn read_vsm(renderer: &PreviewRenderer) -> Result<Option<VsmRow>, String> {
    let Some(s) = renderer.virtual_shadow_stats().map_err(|e| e.to_string())? else { return Ok(None) };
    let map_drawn = renderer.virtual_shadow_map_drawn().map_err(|e| e.to_string())?;
    let clusters = renderer.cluster_stats().map_err(|e| e.to_string())?;
    let (lights, shadowed_lights) = renderer.light_counts().unwrap_or((0, 0));
    Ok(Some(VsmRow {
        requested: s.requested,
        needed: s.needed,
        drawn: s.dirty - s.pending.min(s.dirty),
        pending: s.pending,
        overflow: s.overflow,
        resident: s.resident,
        free: s.free,
        level_bias: s.level_bias,
        resets: s.resets,
        reset_causes: s.reset_causes.to_vec(),
        released: s.released,
        redrawn: s.redrawn,
        entries: s.entries,
        changed_casters: s.changed_casters,
        invalid_rects: s.invalid_rects,
        peak_drawn: s.peak_drawn,
        peak_pending: s.peak_pending,
        maps: map_drawn.len() as u32,
        map_drawn,
        lights,
        shadowed_lights,
        clusters: clusters.iter().map(|c| ClusterRow {
            view: c.view, lights: c.lights, occupied: c.occupied, entries: c.entries, longest: c.longest,
            overflowed: c.overflowed, words_used: c.words_used, capacity: c.capacity,
        }).collect(),
    }))
}

#[derive(Clone, Serialize)]
pub(super) struct Pass {
    frame: u64,
    ordinal: usize,
    name: &'static str,
    gpu_ms: f64,
}

#[derive(Clone, Default, Serialize)]
pub(super) struct Evidence {
    pub frames: Vec<Sample>,
    pub diagnostic_passes: Vec<Pass>,
    pub retained: Vec<(u64, PathBuf)>,
    /// Every frame ran one submission per pass (`--frame-passes`): `gpu_ms` is the sum of the
    /// passes, with the split's overhead, and is not comparable with a normal run's frame time.
    pub frame_passes: bool,
    /// The virtual shadow counters after the last frame, for every planet capture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_vsm: Option<VsmRow>,
    /// What `lighting` reported (lights that did not fit the page table, and so on).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub light_messages: Vec<String>,
    /// How many messages `lighting` gave in all (it repeats a light's while it stays unshadowed).
    pub light_message_total: u64,
    /// `--terrain-cut`: how each cut settled.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cuts: Vec<CutReport>,
}


#[derive(Default)]
pub(super) struct Recorder {
    pub evidence: Evidence,
    /// `--frame-passes`: the graph runs one submission per pass, and each frame's pass times are
    /// collected as they come back and joined to its row in `finish`.
    profiling: bool,
    pass_times: Vec<PassTime>,
    next: usize,
    worst_cpu: Option<usize>,
    worst_gpu: Option<usize>,
    thinnest_return: Option<usize>,
    targets: Vec<(usize, Texture)>,
}

impl Recorder {
    /// Profile every frame from now on (`--frame-passes`).
    pub fn profile_every_frame(&mut self, renderer: &mut PreviewRenderer) {
        self.profiling = true;
        self.evidence.frame_passes = true;
        renderer.set_profiling(true);
    }

    // Two neighbours and the event itself for each peak, plus the GPU completion
    // backlog and its preceding frame. Reuse textures without GPU readback mid-run.
    pub fn target(&mut self, device: &Device, desc: &TextureDesc) -> Result<Texture, String> {
        let i = self.evidence.frames.len();
        let peaks = [self.worst_cpu, self.worst_gpu, self.thinnest_return];
        let free = self.targets.iter_mut().find(|(slot, _)| {
            *slot + 1 < self.next && peaks.iter().flatten().all(|k| k.abs_diff(*slot) > 1)
        });
        if let Some((slot, texture)) = free {
            *slot = i;
            return Ok(texture.clone());
        }
        if self.targets.len() >= 16 {
            return Err(format!("GPU timing backlog at replay index {}, cannot retain neighbours", self.next));
        }
        let texture = device.create_texture(desc).map_err(|e| e.to_string())?;
        self.targets.push((i, texture.clone()));
        Ok(texture)
    }

    pub fn record(&mut self, sample: Sample, renderer: &mut PreviewRenderer, device: &Device, timed: bool) -> Result<(), String> {
        let rows = &mut self.evidence.frames;
        let i = rows.len();
        if self.worst_cpu.is_none_or(|k| rows[k].cpu_ms.total < sample.cpu_ms.total) {
            self.worst_cpu = Some(i);
        }
        if sample.phase == "return" && self.thinnest_return.is_none_or(|k| rows[k].terrain.drawn > sample.terrain.drawn) {
            self.thinnest_return = Some(i);
        }
        rows.push(sample);
        if self.profiling {
            renderer.pass_times(&mut self.pass_times);
            bound_backlog(device)?;
            renderer.pass_times(&mut self.pass_times);
        }
        if timed && !self.profiling {
            self.drain(renderer);
        } else {
            self.next = i + 1;
        }
        Ok(())
    }

    /// Puts each collected pass time on its frame's row and makes the frame's GPU time their sum.
    fn join_passes(&mut self) -> Result<(), String> {
        let rows = &mut self.evidence.frames;
        for t in self.pass_times.drain(..) {
            let at = rows.binary_search_by_key(&t.frame, |r| r.frame)
                .map_err(|_| format!("Pass '{}' timed for frame {}, which the replay did not record", t.name, t.frame))?;
            rows[at].passes.push((t.name, t.gpu_ms));
        }
        for row in rows.iter_mut() {
            if row.passes.is_empty() || row.passes.iter().any(|p| !p.1.is_finite()) {
                return Err(format!("No complete pass times for frame {}", row.frame));
            }
            row.gpu_ms = Some(row.passes.iter().map(|p| p.1).sum());
        }
        Ok(())
    }

    fn drain(&mut self, renderer: &PreviewRenderer) {
        let rows = &mut self.evidence.frames;
        while let Some(row) = rows.get(self.next) {
            let Some(ms) = renderer.gpu_time(row.frame) else { break };
            if self.worst_gpu.is_none_or(|k| rows[k].gpu_ms.is_none_or(|t| t < ms)) {
                self.worst_gpu = Some(self.next);
            }
            rows[self.next].gpu_ms = Some(ms);
            self.next += 1;
        }
    }

    pub fn finish(&mut self, renderer: &mut PreviewRenderer, device: &Device, options: &Options) -> Result<(), String> {
        device.wait_idle().map_err(|e| e.to_string())?;
        if self.profiling {
            renderer.pass_times(&mut self.pass_times);
            self.join_passes()?;
        }
        self.drain(renderer);
        let rows = &self.evidence.frames;
        if self.next != rows.len() {
            return Err(format!("Incomplete GPU timing at frame {} ({}/{} samples)", rows[self.next].frame, self.next, rows.len()));
        }
        let Some(path) = &options.shot else { return Ok(()) };
        let peaks = [self.worst_cpu, self.worst_gpu, self.thinnest_return];
        for (slot, texture) in &self.targets {
            let i = *slot;
            if peaks.iter().flatten().any(|k| k.abs_diff(i) <= 1) {
                let frame = rows[i].frame;
                let file = path.with_extension(format!("frame-{frame:05}.png"));
                let pixels = device.read_texture_rgba8(texture).map_err(|e| e.to_string())?;
                save_capture(&file, options.size, &pixels)?;
                self.evidence.retained.push((frame, file));
            }
        }
        self.evidence.retained.sort_by_key(|entry| entry.0);
        Ok(())
    }
}

pub(super) fn profile(
    renderer: &mut PreviewRenderer, device: &Device, target: &Texture, frame: Frame,
    time: SimTime, count: u32,
) -> Result<Vec<Pass>, String> {
    if !device.timer_status().submissions {
        return Err("Pass timing requires GPU submission timing".into());
    }
    renderer.set_profiling(true);
    let result = (|| {
        let mut times = Vec::new();
        let mut expected = Vec::new();
        for _ in 0..count {
            let report = renderer.render(Target::Texture(target), time, frame).map_err(|e| e.to_string())?;
            if report.gpu_errors != 0 || report.update_errors != 0 || report.submissions == 0 {
                return Err(format!("Invalid diagnostic submission: {report:?}"));
            }
            expected.push((report.frame, report.submissions));
            renderer.pass_times(&mut times);
            bound_backlog(device)?;
            renderer.pass_times(&mut times);
        }
        device.wait_idle().map_err(|e| e.to_string())?;
        renderer.pass_times(&mut times);
        let mut samples = Vec::with_capacity(times.len());
        let mut times = times.into_iter();
        for (frame, submissions) in expected {
            for ordinal in 0..submissions as usize {
                let t = times.next().filter(|t| t.frame == frame && t.gpu_ms.is_finite())
                    .ok_or_else(|| format!("Missing GPU time for diagnostic frame {frame}, pass {ordinal}"))?;
                samples.push(Pass { frame, ordinal, name: t.name, gpu_ms: t.gpu_ms });
            }
        }
        if times.next().is_some() || samples.is_empty() {
            return Err("Diagnostic pass count mismatch".into());
        }
        let mut groups = std::collections::BTreeMap::new();
        for p in &samples {
            groups.entry((p.ordinal, p.name)).or_insert_with(Vec::new).push(p.gpu_ms);
        }
        for ((ordinal, name), values) in groups {
            let s = summarize_ms(&values, name)?;
            println!("Diagnostic pass {ordinal:2} {name:32} p50 {:.3} p99 {:.3} ms ({} samples)", s.p50_ms, s.p99_ms, s.samples);
        }
        Ok(samples)
    })();
    renderer.set_profiling(false);
    result
}

/// One frame as `cut_reports` needs it.
pub(super) struct CutRow {
    pub phase: &'static str,
    pub cpu_ms: f64,
    pub gpu_ms: Option<f64>,
    pub refining: bool,
    /// Pages drawn, pages pending and pages without a physical page, when counters were read.
    pub shadow: Option<(u32, u32, u32)>,
}

/// How one hold after a cut went.
#[derive(Clone, Serialize)]
pub struct CutReport {
    pub phase: &'static str,
    pub frames: u32,
    /// Frames from the cut to the last one that drew or left pending a shadow page, or had a
    /// requested page without a physical one; `None` without counters or if the hold ended with
    /// one still going.
    pub frames_until_shadows_settled: Option<u32>,
    /// Likewise for terrain still refining.
    pub frames_until_terrain_settled: Option<u32>,
    /// Frames with a page pending or a requested page unplaced: a coarser level stood in.
    pub frames_with_incomplete_shadows: Option<u32>,
    pub peak_drawn_pages: Option<u32>,
    pub total_drawn_pages: Option<u64>,
    pub worst_cpu_ms: f64,
    pub worst_gpu_ms: Option<f64>,
}

/// One report per contiguous run of the cut replay's `cut_far` and `cut_back` frames.
pub(super) fn cut_reports(rows: &[CutRow]) -> Vec<CutReport> {
    let mut reports = Vec::new();
    let mut start = 0;
    while start < rows.len() {
        let phase = rows[start].phase;
        let end = start + rows[start..].iter().take_while(|r| r.phase == phase).count();
        if phase.starts_with("cut_") && phase != "cut_base" {
            let hold = &rows[start..end];
            let settled = |busy: &dyn Fn(&CutRow) -> Option<bool>| -> Option<u32> {
                let flags: Option<Vec<bool>> = hold.iter().map(busy).collect();
                let flags = flags?;
                let last = flags.iter().rposition(|b| *b);
                match last {
                    None => Some(0),
                    Some(k) if k + 1 < flags.len() => Some(k as u32 + 1),
                    _ => None,
                }
            };
            let incomplete: Option<Vec<bool>> = hold.iter()
                .map(|r| r.shadow.map(|(_, pending, overflow)| pending > 0 || overflow > 0))
                .collect();
            let shadows: Option<Vec<(u32, u32, u32)>> = hold.iter().map(|r| r.shadow).collect();
            reports.push(CutReport {
                phase,
                frames: hold.len() as u32,
                frames_until_shadows_settled: settled(&|r| r.shadow.map(|(drawn, pending, overflow)| drawn > 0 || pending > 0 || overflow > 0)),
                frames_until_terrain_settled: settled(&|r| Some(r.refining)),
                frames_with_incomplete_shadows: incomplete.map(|v| v.iter().filter(|b| **b).count() as u32),
                peak_drawn_pages: shadows.as_ref().map(|s| s.iter().map(|x| x.0).max().unwrap_or(0)),
                total_drawn_pages: shadows.as_ref().map(|s| s.iter().map(|x| u64::from(x.0)).sum()),
                worst_cpu_ms: hold.iter().map(|r| r.cpu_ms).fold(0.0, f64::max),
                worst_gpu_ms: hold.iter().map(|r| r.gpu_ms).collect::<Option<Vec<_>>>().map(|v| v.into_iter().fold(0.0, f64::max)),
            });
        }
        start = end;
    }
    reports
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(phase: &'static str, shadow: (u32, u32, u32), refining: bool) -> CutRow {
        CutRow { phase, cpu_ms: 1.0, gpu_ms: Some(2.0), refining, shadow: Some(shadow) }
    }

    // Guards the cut report's definition of "settled": the frames up to the last one that drew or
    // left a page pending, not the first quiet frame, so a quiet gap between bursts is not a settle.
    #[test]
    fn a_cut_settles_after_its_last_busy_frame() {
        let mut rows = vec![row("cut_base", (0, 0, 0), false)];
        for shadow in [(900, 100, 0), (0, 0, 0), (40, 0, 0), (0, 0, 0), (0, 0, 0)] {
            rows.push(row("cut_far", shadow, false));
        }
        let reports = cut_reports(&rows);
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].frames_until_shadows_settled, Some(3));
        assert_eq!(reports[0].frames_with_incomplete_shadows, Some(1));
        assert_eq!(reports[0].peak_drawn_pages, Some(900));
        rows.push(row("cut_back", (5, 0, 0), true));
        assert_eq!(cut_reports(&rows)[1].frames_until_shadows_settled, None, "still drawing when the hold ended");
    }

    // Guards the replay's phase table: the cut replay holds the origin, then the destination for
    // the same length as the way back.
    #[test]
    fn the_cut_replay_visits_the_destination_once() {
        let far: Vec<u32> = (0..CUT_LEN).filter(|i| cut_pose(*i).1).collect();
        assert_eq!((far[0], far.len() as u32), (CUT_BASE, CUT_HOLD));
    }
}
