//! A GPU array of records indexed by handle slot, with dirty-range uploads.
//!
//! Material parameters, lights and instances are all "a record per object, read by index in a
//! shader". [`GpuTable`] keeps the CPU copy, tracks which records changed, and uploads only those
//! (coalesced into runs) through the staging belt from a graph transfer pass. A steady frame
//! with no changes uploads nothing and allocates nothing.
//!
//! Growth doubles the buffer and re-uploads everything; [`GpuTable::generation`] changes so
//! binding sets that name the buffer are remade.
//!
//! Start with [`GpuTable::begin_frame`] in `prepare`. Apply changes and call
//! [`GpuTable::reserve`], then [`GpuTable::upload`] from a transfer pass. Call
//! [`GpuTable::commit`] from the feature's submission callback. A culled pass or a failed
//! frame leaves its records dirty for the next successful upload.

use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::Pod;
use gpu::{Buffer, BufferDesc, BufferUsage, Device, Encoder, MemoryPool};

/// See the module documentation.
#[derive(Debug)]
pub struct GpuTable<T: Pod> {
    label: &'static str,
    usage: BufferUsage,
    records: Vec<T>,
    /// One bit per record: changed since the last upload.
    dirty: Vec<u64>,
    any_dirty: bool,
    buffer: Buffer,
    /// Records the buffer holds.
    capacity: usize,
    generation: u64,
    /// Set by `upload`; `commit` clears the dirty bits when it is set.
    recorded: AtomicBool,
}

impl<T: Pod> GpuTable<T> {
    /// An empty table with room for `capacity` records (at least 1). The buffer is
    /// `STORAGE | COPY_DST` plus `extra_usage`.
    pub fn new(device: &Device, label: &'static str, capacity: usize, extra_usage: BufferUsage) -> gpu::Result<Self> {
        assert!(std::mem::size_of::<T>() > 0 && std::mem::size_of::<T>().is_multiple_of(4), "records must be a non-zero multiple of 4 bytes");
        let capacity = capacity.max(1);
        let usage = BufferUsage::STORAGE | BufferUsage::COPY_DST | extra_usage;
        let buffer = Self::create(device, label, usage, capacity)?;
        Ok(GpuTable { label, usage, records: Vec::new(), dirty: Vec::new(), any_dirty: false, buffer, capacity, generation: 0, recorded: AtomicBool::new(false) })
    }

    fn create(device: &Device, label: &'static str, usage: BufferUsage, capacity: usize) -> gpu::Result<Buffer> {
        device.create_buffer(&BufferDesc { label, size: (capacity * std::mem::size_of::<T>()) as u64, usage, pool: MemoryPool::BUFFERS })
    }

    /// Writes record `index`, growing the table (with zeroed records) if needed.
    pub fn set(&mut self, index: u32, value: T) {
        let i = index as usize;
        if i >= self.records.len() {
            self.records.resize(i + 1, T::zeroed());
            self.dirty.resize(self.records.len().div_ceil(64), 0);
        }
        self.records[i] = value;
        self.dirty[i / 64] |= 1 << (i % 64);
        self.any_dirty = true;
    }

    /// Zeroes record `index` (a removed object), if it exists.
    pub fn clear(&mut self, index: u32) {
        if (index as usize) < self.records.len() {
            self.set(index, T::zeroed());
        }
    }

    /// Record `index` as last set.
    pub fn get(&self, index: u32) -> Option<&T> {
        self.records.get(index as usize)
    }

    /// Number of records (one past the highest index set).
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether no record was ever set.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The GPU buffer. Changes when the table grows: see [`GpuTable::generation`].
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Changes every time the buffer is replaced.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether [`GpuTable::upload`] has anything to write.
    pub fn needs_upload(&self) -> bool {
        self.any_dirty
    }

    /// Grows the buffer to hold every record (at least doubling). Call before building the
    /// frame's passes, so they import the buffer the upload will write. Returns whether the
    /// buffer was replaced.
    pub fn reserve(&mut self, device: &Device) -> gpu::Result<bool> {
        if self.records.len() <= self.capacity {
            return Ok(false);
        }
        let capacity = self.records.len().next_power_of_two().max(self.capacity * 2);
        self.buffer = Self::create(device, self.label, self.usage, capacity)?;
        self.capacity = capacity;
        self.generation += 1;
        // The new buffer is empty: everything is dirty.
        self.dirty.iter_mut().for_each(|w| *w = !0);
        self.any_dirty = !self.records.is_empty();
        Ok(true)
    }

    /// Replaces the buffer with one made on `device` (a new device after loss), keeping every
    /// record; all of them upload again.
    pub fn recreate(&mut self, device: &Device) -> gpu::Result<()> {
        self.buffer = Self::create(device, self.label, self.usage, self.capacity)?;
        self.generation += 1;
        self.recorded.store(false, Ordering::Release);
        self.dirty.iter_mut().for_each(|w| *w = !0);
        self.any_dirty = !self.records.is_empty();
        Ok(())
    }

    /// Starts a new recording attempt. Forgets the marker from any abandoned encoder while
    /// retaining its dirty records for a retry.
    pub fn begin_frame(&mut self) {
        *self.recorded.get_mut() = false;
    }

    /// Forgets dirty records after a recorded upload was submitted. Call from
    /// [`crate::RenderFeature::submitted`], or after submitting a standalone upload encoder.
    pub fn commit(&mut self) {
        if self.recorded.swap(false, Ordering::AcqRel) {
            self.dirty.iter_mut().for_each(|w| *w = 0);
            self.any_dirty = false;
        }
    }

    /// Uploads the changed records in runs. Call from a transfer pass that writes
    /// [`GpuTable::buffer`], after [`GpuTable::reserve`]. The changes stay marked until
    /// [`GpuTable::commit`].
    pub fn upload(&self, encoder: &mut Encoder) -> gpu::Result<()> {
        if !self.any_dirty {
            return Ok(());
        }
        let n = self.records.len().min(self.capacity);
        let mut i = 0;
        while i < n {
            let word = self.dirty[i / 64] >> (i % 64);
            if word == 0 {
                i = (i / 64 + 1) * 64; // skip the rest of a clean word
                continue;
            }
            i += word.trailing_zeros() as usize;
            if i >= n {
                break;
            }
            let start = i;
            while i < n && self.dirty[i / 64] & (1 << (i % 64)) != 0 {
                i += 1;
            }
            let size = std::mem::size_of::<T>();
            encoder.upload(&self.buffer, (start * size) as u64, bytemuck::cast_slice(&self.records[start..i]))?;
        }
        self.recorded.store(true, Ordering::Release);
        Ok(())
    }

    /// The runs `upload` would write now, as record ranges (for tests and statistics).
    pub fn dirty_runs(&self) -> Vec<std::ops::Range<usize>> {
        let mut out = Vec::new();
        let mut start = None;
        for i in 0..self.records.len().min(self.capacity) {
            let d = self.dirty[i / 64] & (1 << (i % 64)) != 0;
            match (d, start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    out.push(s..i);
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            out.push(s..self.records.len().min(self.capacity));
        }
        out
    }
}
