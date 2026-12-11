//! GPU pass timing with timestamp queries, read back a few submissions later without stalling.
//!
//! Off on Metal: on the M3 Max (wgpu 31), render-pass timestamps (sampled at start-of-vertex /
//! end-of-fragment) came back with end before begin in most frames, and bracketing with compute
//! passes gave out-of-order or implausibly small values (lab/first-light README). A wrong number
//! is worse than none. Other backends use pass begin/end timestamps; that path is untested on
//! hardware we own, so treat its numbers as unverified until a high-tier machine checks them.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

const QUERIES_PER_FRAME: u32 = 64;
const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

#[derive(Clone, Debug, PartialEq)]
pub struct PassTime {
    pub label: String,
    pub ms: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimerReport {
    /// Whether timing runs on this device.
    pub enabled: bool,
    /// Why it is or isn't enabled.
    pub note: &'static str,
    /// Which submission these times belong to.
    pub submission: Option<u64>,
    pub passes: Vec<PassTime>,
}

pub(crate) struct TimerFrame {
    pub(crate) query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    pub(crate) labels: Vec<String>,
    state: Arc<AtomicU8>,
}

impl TimerFrame {
    /// Query indices (begin, end) for one more pass, if there is room.
    pub(crate) fn next_pair(&mut self, label: &str) -> Option<(u32, u32)> {
        let begin = self.labels.len() as u32 * 2;
        if begin + 2 > QUERIES_PER_FRAME {
            return None;
        }
        self.labels.push(label.to_string());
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

pub(crate) struct TimerPool {
    enabled: bool,
    note: &'static str,
    period_ns: f64,
    free: Vec<TimerFrame>,
    in_flight: Vec<(TimerFrame, u64)>,
    latest: TimerReport,
}

impl TimerPool {
    pub(crate) fn new(enabled: bool, note: &'static str, period_ns: f64) -> Self {
        Self {
            enabled,
            note,
            period_ns,
            free: Vec::new(),
            in_flight: Vec::new(),
            latest: TimerReport { enabled, note, submission: None, passes: Vec::new() },
        }
    }

    pub(crate) fn acquire(&mut self, device: &wgpu::Device) -> Option<TimerFrame> {
        if !self.enabled {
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
            labels: Vec::new(),
            state: Arc::new(AtomicU8::new(FREE)),
        }))
    }

    pub(crate) fn submitted(&mut self, frame: TimerFrame, submission: u64) {
        if frame.labels.is_empty() {
            self.free.push(frame);
            return;
        }
        frame.state.store(PENDING, Ordering::Release);
        let state = frame.state.clone();
        frame.readback.map_async(wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
        });
        self.in_flight.push((frame, submission));
    }

    pub(crate) fn collect(&mut self) {
        let mut i = 0;
        while i < self.in_flight.len() {
            let state = self.in_flight[i].0.state.load(Ordering::Acquire);
            if state == PENDING {
                i += 1;
                continue;
            }
            let (mut frame, submission) = self.in_flight.swap_remove(i);
            if state == READY {
                let mut passes = Vec::with_capacity(frame.labels.len());
                if let Ok(view) = frame.readback.get_mapped_range(..) {
                    let t: &[u64] = bytemuck::cast_slice(&view);
                    for (k, label) in frame.labels.iter().enumerate() {
                        let (a, b) = (t[2 * k], t[2 * k + 1]);
                        if b >= a {
                            passes.push(PassTime { label: label.clone(), ms: (b - a) as f64 * self.period_ns / 1e6 });
                        } else {
                            log::warn!("GPU timestamps for pass '{label}' out of order; dropped");
                        }
                    }
                }
                frame.readback.unmap();
                if self.latest.submission.is_none_or(|s| submission >= s) {
                    self.latest = TimerReport { enabled: true, note: self.note, submission: Some(submission), passes };
                }
            }
            frame.labels.clear();
            frame.state.store(FREE, Ordering::Release);
            self.free.push(frame);
        }
    }

    pub(crate) fn latest(&self) -> TimerReport {
        self.latest.clone()
    }
}
