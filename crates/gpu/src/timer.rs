//! GPU timing, read back a few submissions later without stalling.
//!
//! Two kinds of time (measurements: `lab/timing-spike`):
//!
//! - **Per submission**, on every backend that can time at all. On Metal each submission is
//!   bracketed by two empty marker command buffers on the same queue; the gap between them
//!   (`after.GPUStartTime − before.GPUEndTime`) matched wall-clock time within 0.06 ms on the
//!   M3 Max for every workload tried, including mixed render and compute passes. Elsewhere it is
//!   the span from the earliest pass-begin to the latest pass-end timestamp of the submission
//!   (unverified: no non-Metal hardware has run it).
//! - **Per pass**, from timestamp queries, only where they are trusted: not on Metal. There,
//!   render-pass timestamps came back with end before begin in every run, and passes in one
//!   encoder overlap and reorder so their samples don't form a timeline. For per-pass costs on
//!   Metal, put passes in separate submissions (the render graph's profiling mode does this).
//!
//! Nothing here allocates per frame once warm: labels are stored inline, query sets and marker
//! records are pooled, and readers fill buffers they own.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const QUERIES_PER_FRAME: u32 = 64;
/// Completed submission times kept for lookup by number.
const HISTORY: usize = 1024;
const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

/// A short label stored inline (no heap allocation). Longer text is cut at a character
/// boundary to fit 47 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label {
    bytes: [u8; 47],
    len: u8,
}

impl Label {
    /// Copies `text`, cut to at most 47 bytes at a character boundary.
    pub fn new(text: &str) -> Label {
        let mut end = text.len().min(47);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let mut bytes = [0u8; 47];
        bytes[..end].copy_from_slice(&text.as_bytes()[..end]);
        Label { bytes, len: end as u8 }
    }

    /// The label's text.
    pub fn as_str(&self) -> &str {
        // The bytes are a prefix of a str, cut at a character boundary.
        std::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

impl fmt::Debug for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// GPU time of one pass, from timestamp queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassTime {
    /// The pass's label.
    pub label: Label,
    /// Milliseconds between the pass's begin and end timestamps.
    pub ms: f64,
}

/// Where a submission's GPU time came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeSource {
    /// Metal command-buffer times of markers around the submission (verified on the M3 Max).
    CommandBufferMarkers,
    /// Earliest pass begin to latest pass end within the submission (unverified).
    PassTimestamps,
}

/// GPU time of one submission.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubmissionTime {
    /// The submission's number (see `Submission::number`).
    pub number: u64,
    /// The encoder's label.
    pub label: Label,
    /// Time the GPU spent on the submission, in milliseconds.
    pub gpu_ms: f64,
    /// How the time was measured.
    pub source: TimeSource,
}

/// What timing this device does, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimerStatus {
    /// Per-submission GPU times are produced.
    pub submissions: bool,
    /// Per-pass GPU times are produced (timestamps trusted on this backend).
    pub passes: bool,
    /// One-line explanation, for logs and tools.
    pub note: &'static str,
}

/// How a device times its work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TimerMode {
    pub(crate) markers: bool,
    pub(crate) pass_timestamps: bool,
}

pub(crate) struct TimerFrame {
    pub(crate) query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    labels: Vec<Label>,
    state: Arc<AtomicU8>,
}

impl TimerFrame {
    /// Query indices (begin, end) for one more pass, if there is room.
    pub(crate) fn next_pair(&mut self, label: &str) -> Option<(u32, u32)> {
        let begin = self.labels.len() as u32 * 2;
        if begin + 2 > QUERIES_PER_FRAME {
            return None;
        }
        self.labels.push(Label::new(label));
        Some((begin, begin + 1))
    }

    pub(crate) fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.labels.len() as u32 * 2;
        if n > 0 {
            encoder.resolve_query_set(&self.query_set, 0..n, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, n as u64 * 8);
        }
    }
}

/// The first marker of a pair, committed just before a submission.
pub(crate) struct MarkerBegin {
    #[cfg(target_vendor = "apple")]
    before: metal::Marker,
}

/// Marker command buffers committed around one submission (Metal only).
pub(crate) struct Markers {
    #[cfg(target_vendor = "apple")]
    before: metal::Marker,
    #[cfg(target_vendor = "apple")]
    after: metal::Marker,
}

impl MarkerBegin {
    /// Commits the "before" marker. Call immediately before submitting.
    pub(crate) fn commit(queue: &wgpu::Queue) -> Option<MarkerBegin> {
        #[cfg(target_vendor = "apple")]
        {
            metal::Marker::commit(queue).map(|before| MarkerBegin { before })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = queue;
            None
        }
    }

    /// Commits the "after" marker. Call immediately after submitting.
    pub(crate) fn finish(self, queue: &wgpu::Queue) -> Option<Markers> {
        #[cfg(target_vendor = "apple")]
        {
            metal::Marker::commit(queue).map(|after| Markers { before: self.before, after })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (self, queue);
            None
        }
    }
}

impl Markers {
    fn wait(&self) {
        #[cfg(target_vendor = "apple")]
        self.after.wait();
    }

    /// `None` while either marker is still running; `Some(None)` if they finished but gave no
    /// usable time (an error, or zero times).
    fn time_ms(&self) -> Option<Option<f64>> {
        #[cfg(target_vendor = "apple")]
        {
            let (a, b) = (self.before.finished()?, self.after.finished()?);
            Some(match (a, b) {
                (Some((_, a_end)), Some((b_start, _))) if a_end > 0.0 && b_start >= a_end => Some((b_start - a_end) * 1e3),
                _ => None,
            })
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Some(None)
        }
    }
}

#[cfg(target_vendor = "apple")]
mod metal {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue};

    /// An empty, committed command buffer whose GPU start and end times mark a point in the
    /// queue's execution.
    pub(crate) struct Marker(Retained<ProtocolObject<dyn MTLCommandBuffer>>);

    // SAFETY: a committed command buffer is only read afterwards (status and times), which
    // Metal allows from any thread. `gpu` keeps markers behind a mutex, so access is never
    // concurrent.
    unsafe impl Send for Marker {}

    impl Marker {
        /// Creates and commits an empty command buffer on the device's queue. `None` when the
        /// queue isn't a Metal queue (another backend on an Apple machine).
        pub(crate) fn commit(queue: &wgpu::Queue) -> Option<Marker> {
            // SAFETY: the hal queue is alive while the guard is held. The command buffer we make
            // on its MTLCommandQueue is empty and committed at once, so it can't conflict with
            // wgpu's own command buffers or its count of uncommitted ones.
            unsafe {
                let hal = queue.as_hal::<wgpu::hal::api::Metal>()?;
                let buffer = hal.as_raw().commandBufferWithUnretainedReferences()?;
                buffer.commit();
                Some(Marker(buffer))
            }
        }

        /// `None` while running; `Some(Some((start, end)))` in seconds once completed,
        /// `Some(None)` if it failed.
        pub(crate) fn finished(&self) -> Option<Option<(f64, f64)>> {
            let status = self.0.status();
            if status == MTLCommandBufferStatus::Completed {
                Some(Some((self.0.GPUStartTime(), self.0.GPUEndTime())))
            } else if status == MTLCommandBufferStatus::Error {
                Some(None)
            } else {
                None
            }
        }

        pub(crate) fn wait(&self) {
            self.0.waitUntilCompleted();
        }
    }
}

struct InFlight {
    number: u64,
    label: Label,
    markers: Option<Markers>,
    frame: Option<TimerFrame>,
}

pub(crate) struct TimerPool {
    mode: TimerMode,
    note: &'static str,
    period_ns: f64,
    free: Vec<TimerFrame>,
    in_flight: Vec<InFlight>,
    /// Completed submission times, ordered by number; at most `HISTORY`.
    history: VecDeque<SubmissionTime>,
    latest_passes: Vec<PassTime>,
    latest_passes_submission: Option<u64>,
}

impl TimerPool {
    pub(crate) fn new(mode: TimerMode, note: &'static str, period_ns: f64) -> Self {
        Self {
            mode,
            note,
            period_ns,
            free: Vec::new(),
            in_flight: Vec::with_capacity(16),
            history: VecDeque::with_capacity(HISTORY),
            latest_passes: Vec::with_capacity(QUERIES_PER_FRAME as usize / 2),
            latest_passes_submission: None,
        }
    }

    pub(crate) fn mode(&self) -> TimerMode {
        self.mode
    }

    pub(crate) fn status(&self) -> TimerStatus {
        TimerStatus { submissions: self.mode.markers || self.mode.pass_timestamps, passes: self.mode.pass_timestamps, note: self.note }
    }

    /// A query set for an encoder's timed passes, if pass timestamps are on.
    pub(crate) fn acquire(&mut self, device: &wgpu::Device) -> Option<TimerFrame> {
        if !self.mode.pass_timestamps {
            return None;
        }
        Some(self.free.pop().unwrap_or_else(|| TimerFrame {
            query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gpu timer queries"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERIES_PER_FRAME,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu timer resolve"),
                size: QUERIES_PER_FRAME as u64 * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu timer readback"),
                size: QUERIES_PER_FRAME as u64 * 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            labels: Vec::with_capacity(QUERIES_PER_FRAME as usize / 2),
            state: Arc::new(AtomicU8::new(FREE)),
        }))
    }

    /// Records a submission: its markers (if any) and timed passes (if any).
    pub(crate) fn submitted(&mut self, number: u64, label: Label, markers: Option<Markers>, frame: Option<TimerFrame>) {
        let frame = match frame {
            Some(f) if f.labels.is_empty() => {
                self.free.push(f);
                None
            }
            Some(f) => {
                f.state.store(PENDING, Ordering::Release);
                let state = f.state.clone();
                f.readback.map_async(wgpu::MapMode::Read, .., move |r| {
                    state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
                });
                Some(f)
            }
            None => None,
        };
        if markers.is_none() && frame.is_none() {
            return;
        }
        self.in_flight.push(InFlight { number, label, markers, frame });
    }

    /// Metal's trailing markers are committed outside wgpu's submission tracking. An idle
    /// wgpu queue can still have a marker in flight for the last measured frame.
    pub(crate) fn wait_for_markers(&self) {
        for entry in &self.in_flight {
            if let Some(markers) = &entry.markers {
                markers.wait();
            }
        }
    }

    /// Moves every finished submission's times into the history. Never waits.
    pub(crate) fn collect(&mut self) {
        let mut i = 0;
        while i < self.in_flight.len() {
            let entry = &self.in_flight[i];
            let markers = match &entry.markers {
                Some(m) => match m.time_ms() {
                    None => {
                        i += 1;
                        continue;
                    }
                    Some(t) => t,
                },
                None => None,
            };
            if entry.frame.as_ref().is_some_and(|f| f.state.load(Ordering::Acquire) == PENDING) {
                i += 1;
                continue;
            }
            let InFlight { number, label, frame, .. } = self.in_flight.swap_remove(i);
            let mut span: Option<f64> = None;
            if let Some(mut frame) = frame {
                if frame.state.load(Ordering::Acquire) == READY {
                    span = self.read_passes(&frame, number);
                    frame.readback.unmap();
                }
                frame.labels.clear();
                frame.state.store(FREE, Ordering::Release);
                self.free.push(frame);
            }
            let time = match (markers, span) {
                (Some(ms), _) => Some((ms, TimeSource::CommandBufferMarkers)),
                (None, Some(ms)) => Some((ms, TimeSource::PassTimestamps)),
                _ => None,
            };
            if let Some((gpu_ms, source)) = time {
                if self.history.len() == HISTORY {
                    self.history.pop_front();
                }
                // Completion order can differ from submission order; keep the history sorted.
                let at = self.history.partition_point(|t| t.number < number);
                self.history.insert(at, SubmissionTime { number, label, gpu_ms, source });
            }
        }
    }

    /// Reads a frame's pass times into `latest_passes` (when newer) and returns the span from
    /// the earliest begin to the latest end.
    fn read_passes(&mut self, frame: &TimerFrame, number: u64) -> Option<f64> {
        let view = frame.readback.get_mapped_range(..).ok()?;
        let t: &[u64] = bytemuck::cast_slice(&view);
        let newer = self.latest_passes_submission.is_none_or(|s| number >= s);
        if newer {
            self.latest_passes.clear();
            self.latest_passes_submission = Some(number);
        }
        let (mut first, mut last) = (u64::MAX, 0u64);
        for (k, label) in frame.labels.iter().enumerate() {
            let (a, b) = (t[2 * k], t[2 * k + 1]);
            if b >= a && a > 0 {
                first = first.min(a);
                last = last.max(b);
                if newer {
                    self.latest_passes.push(PassTime { label: *label, ms: (b - a) as f64 * self.period_ns / 1e6 });
                }
            } else {
                log::warn!("GPU timestamps for pass '{label}' out of order; dropped");
            }
        }
        (last > first).then(|| (last - first) as f64 * self.period_ns / 1e6)
    }

    pub(crate) fn submission_time(&self, number: u64) -> Option<SubmissionTime> {
        let at = self.history.partition_point(|t| t.number < number);
        self.history.get(at).filter(|t| t.number == number).copied()
    }

    pub(crate) fn latest_submission_time(&self) -> Option<SubmissionTime> {
        self.history.back().copied()
    }

    pub(crate) fn pass_times(&self, out: &mut Vec<PassTime>) -> Option<u64> {
        out.clear();
        out.extend_from_slice(&self.latest_passes);
        self.latest_passes_submission
    }
}

#[cfg(test)]
mod tests {
    use super::Label;

    #[test]
    fn labels_are_cut_at_character_boundaries() {
        assert_eq!(Label::new("shadow cascades").as_str(), "shadow cascades");
        let long = "é".repeat(30); // 60 bytes
        let l = Label::new(&long);
        assert_eq!(l.as_str().len(), 46);
        assert!(l.as_str().chars().all(|c| c == 'é'));
    }
}
