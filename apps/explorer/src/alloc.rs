//! Counts heap allocations, so a capture can report how many a quiet frame makes.
//!
//! The count covers the whole process, every thread. A capture reads it before and after
//! `render` and keeps the difference for frames in which terrain streaming did nothing.
//! The cost is one relaxed atomic add per allocation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

pub struct Counting;

static COUNT: AtomicU64 = AtomicU64::new(0);

// SAFETY: every call forwards to `System` with the arguments it was given.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Allocations and reallocations made by the process so far.
pub fn count() -> u64 {
    COUNT.load(Ordering::Relaxed)
}

/// Allocations per `render` call over the frames in which streaming did nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct QuietFrameAllocations {
    pub frames: usize,
    pub least: u64,
    pub median: u64,
    pub worst: u64,
}

impl QuietFrameAllocations {
    /// `None` when no frame was quiet.
    pub fn new(per_frame: &[u64]) -> Option<Self> {
        let mut sorted = per_frame.to_vec();
        sorted.sort_unstable();
        Some(Self {
            frames: sorted.len(),
            least: *sorted.first()?,
            median: sorted[sorted.len() / 2],
            worst: *sorted.last()?,
        })
    }
}
