//! Typed buffer pools: the buffer half of the binding model (decision 0003 §2).
//!
//! A `Pool<T>` is one storage buffer of `T` elements, suballocated by range. Shaders index it
//! as `pool[offset + i]` with default bounds checks. Growth doubles the buffer and copies the
//! old contents on the GPU; offsets stay valid, but binding sets that reference the buffer must
//! be rebuilt (watch `generation()`).
//!
//! `offset-allocator` cannot resize, so each growth adds a segment with its own allocator
//! covering the new range.

use std::marker::PhantomData;

use offset_allocator::{Allocation, Allocator};

use crate::device::{Device, QueueKind};
use crate::error::{Error, Result};
use crate::memory::MemoryPool;
use crate::resource::{Buffer, BufferDesc, BufferUsage};

#[derive(Clone, Debug)]
pub struct PoolDesc<'a> {
    pub label: &'a str,
    /// Initial capacity in elements.
    pub capacity: u32,
    /// Usage on top of `STORAGE | COPY_SRC | COPY_DST` (e.g. `VERTEX`, `INDEX`, `INDIRECT`).
    pub extra_usage: BufferUsage,
    pub memory: MemoryPool,
}

/// A range of elements in a pool. Not `Clone`: freeing it twice is impossible.
#[derive(Debug)]
pub struct PoolRange {
    /// First element (absolute, valid across growth).
    pub offset: u32,
    pub len: u32,
    segment: u32,
    allocation: AllocationBits,
}

/// `Allocation` is not `Debug`; keep it opaque.
struct AllocationBits(Allocation);

impl std::fmt::Debug for AllocationBits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Allocation({})", self.0.offset)
    }
}

struct Segment {
    base: u32,
    size: u32,
    allocator: Allocator,
}

pub struct Pool<T: bytemuck::Pod> {
    device: Device,
    label: String,
    usage: BufferUsage,
    memory: MemoryPool,
    buffer: Buffer,
    capacity: u32,
    max_capacity: u32,
    segments: Vec<Segment>,
    used: u32,
    generation: u64,
    _t: PhantomData<T>,
}

impl<T: bytemuck::Pod> Pool<T> {
    pub fn new(device: &Device, desc: &PoolDesc) -> Result<Self> {
        let elem = std::mem::size_of::<T>() as u64;
        if elem == 0 || !elem.is_multiple_of(4) {
            return Err(Error::Invalid(format!("pool '{}': element size {elem} must be a non-zero multiple of 4", desc.label)));
        }
        let limit = device.caps().limits.max_storage_binding_size.min(device.caps().limits.max_buffer_size);
        let max_capacity = (limit / elem).min(u32::MAX as u64 / 2) as u32;
        let capacity = desc.capacity.max(1);
        if capacity > max_capacity {
            return Err(Error::Invalid(format!("pool '{}': {capacity} elements exceed the binding limit of {max_capacity}", desc.label)));
        }
        let usage = BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST | desc.extra_usage;
        let buffer = device.create_buffer(&BufferDesc { label: desc.label, size: capacity as u64 * elem, usage, pool: desc.memory })?;
        Ok(Self {
            device: device.clone(),
            label: desc.label.to_string(),
            usage,
            memory: desc.memory,
            buffer,
            capacity,
            max_capacity,
            segments: vec![Segment { base: 0, size: capacity, allocator: Allocator::new(capacity) }],
            used: 0,
            generation: 0,
            _t: PhantomData,
        })
    }

    /// The pool's buffer. Replaced when the pool grows (see `generation`).
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Increments every time the buffer is replaced.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn used(&self) -> u32 {
        self.used
    }

    /// Allocates `len` contiguous elements, growing the pool if needed.
    pub fn alloc(&mut self, len: u32) -> Result<PoolRange> {
        if len == 0 {
            return Err(Error::Invalid(format!("pool '{}': zero-length allocation", self.label)));
        }
        loop {
            for (i, seg) in self.segments.iter_mut().enumerate().rev() {
                if let Some(a) = seg.allocator.allocate(len) {
                    self.used += len;
                    return Ok(PoolRange { offset: seg.base + a.offset, len, segment: i as u32, allocation: AllocationBits(a) });
                }
            }
            self.grow(len)?;
        }
    }

    pub fn free(&mut self, range: PoolRange) {
        self.segments[range.segment as usize].allocator.free(range.allocation.0);
        self.used -= range.len;
    }

    /// Writes elements at `range.offset + start` (before the next submission's commands).
    pub fn write(&self, range: &PoolRange, start: u32, data: &[T]) -> Result<()> {
        if start as u64 + data.len() as u64 > range.len as u64 {
            return Err(Error::Invalid(format!("pool '{}': write of {} elements at {start} overruns a range of {}", self.label, data.len(), range.len)));
        }
        let elem = std::mem::size_of::<T>() as u64;
        self.device.write_buffer(&self.buffer, (range.offset + start) as u64 * elem, bytemuck::cast_slice(data));
        Ok(())
    }

    fn grow(&mut self, at_least: u32) -> Result<()> {
        let new_capacity = (self.capacity as u64 * 2).max(self.capacity as u64 + at_least as u64);
        if new_capacity > self.max_capacity as u64 {
            return Err(Error::Invalid(format!(
                "pool '{}' cannot grow past {} elements (needed {new_capacity})",
                self.label, self.max_capacity
            )));
        }
        let new_capacity = new_capacity as u32;
        let elem = std::mem::size_of::<T>() as u64;
        let new_buffer = self.device.create_buffer(&BufferDesc {
            label: &self.label,
            size: new_capacity as u64 * elem,
            usage: self.usage,
            pool: self.memory,
        })?;
        let mut enc = self.device.encoder("pool growth");
        enc.copy_buffer(&self.buffer, 0, &new_buffer, 0, self.capacity as u64 * elem);
        self.device.submit(QueueKind::Transfer, enc);
        let size = new_capacity - self.capacity;
        self.segments.push(Segment { base: self.capacity, size, allocator: Allocator::new(size) });
        log::debug!("pool '{}' grew {} -> {new_capacity} elements", self.label, self.capacity);
        self.buffer = new_buffer;
        self.capacity = new_capacity;
        self.generation += 1;
        Ok(())
    }

    /// Bytes still free, and the largest free run in elements.
    pub fn free_space(&self) -> (u64, u32) {
        let elem = std::mem::size_of::<T>() as u64;
        let mut largest = 0;
        let mut total = 0u64;
        for s in &self.segments {
            let r = s.allocator.storage_report();
            total += r.total_free_space as u64;
            largest = largest.max(r.largest_free_region);
            debug_assert!(r.total_free_space <= s.size);
        }
        (total * elem, largest)
    }
}
