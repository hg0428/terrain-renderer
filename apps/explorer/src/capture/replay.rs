//! Capture-only instrumentation. Normal frames run in one submission. Profiling happens
//! after the saved frame, so a pass timestamp can never enter the frame distribution.
use super::*;
use gpu::Texture;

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

#[derive(Clone, Serialize)]
pub(super) struct Sample {
    pub frame: u64,
    pub phase: &'static str,
    pub yaw_offset_deg: f32,
    pub cpu_ms: CpuTimesMetadata,
    pub gpu_ms: Option<f64>,
    pub terrain: TerrainReportMetadata,
    pub allocations: u64,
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
}

#[derive(Default)]
pub(super) struct Recorder {
    pub evidence: Evidence,
    next: usize,
    worst_cpu: Option<usize>,
    worst_gpu: Option<usize>,
    thinnest_return: Option<usize>,
    targets: Vec<(usize, Texture)>,
}

impl Recorder {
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

    pub fn record(&mut self, sample: Sample, renderer: &PreviewRenderer, timed: bool) {
        let rows = &mut self.evidence.frames;
        let i = rows.len();
        if self.worst_cpu.is_none_or(|k| rows[k].cpu_ms.total < sample.cpu_ms.total) {
            self.worst_cpu = Some(i);
        }
        if sample.phase == "return" && self.thinnest_return.is_none_or(|k| rows[k].terrain.drawn > sample.terrain.drawn) {
            self.thinnest_return = Some(i);
        }
        rows.push(sample);
        if timed {
            self.drain(renderer);
        } else {
            self.next = i + 1;
        }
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

    pub fn finish(&mut self, renderer: &PreviewRenderer, device: &Device, options: &Options) -> Result<(), String> {
        device.wait_idle().map_err(|e| e.to_string())?;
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
