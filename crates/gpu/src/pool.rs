//! Typed buffer pools: the buffer half of the binding model (decision 0003 §2).
//!
//! A `Pool<T>` is one storage buffer of `T` elements, suballocated by range. Shaders index it
//! as `pool[offset + i]` with default bounds checks. Growth (to twice the capacity, or more if one
//! request needs it) copies the old contents on the GPU; offsets stay valid, but binding sets that reference the buffer must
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

/// Describes a pool for `Pool::new`.
#[derive(Clone, Debug)]
pub struct PoolDesc<'a> {
    /// Debug label of the buffer (every generation); also names the pool in error messages.
    pub label: &'a str,
    /// Initial capacity in elements.
    pub capacity: u32,
    /// Usage on top of `STORAGE | COPY_SRC | COPY_DST` (e.g. `VERTEX`, `INDEX`, `INDIRECT`).
    pub extra_usage: BufferUsage,
    /// The memory pool the buffer is counted in. Growth needs room for the old and the new
    /// buffer at once.
    pub memory: MemoryPool,
}

/// A range of elements in a pool. Not `Clone`: freeing it twice is impossible.
#[derive(Debug)]
pub struct PoolRange {
    /// First element (absolute, valid across growth).
    pub offset: u32,
    /// Number of elements.
    pub len: u32,
    segment: u32,
    allocation: AllocationBits,
    /// The pool it came from (`Pool::id`), so a range from another pool is refused, not freed.
    pool: u64,
}

/// Distinct ids for pools, so `free` can recognise its own ranges. Only identity: no behaviour
/// depends on the value, so this counter is not shared state between renderers.
static NEXT_POOL_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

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

/// One storage buffer of `T`, suballocated into `PoolRange`s (see `PoolDesc`). `T`'s size must
/// be a non-zero multiple of 4 bytes and match the WGSL element type's stride.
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
    id: u64,
    _t: PhantomData<T>,
}

impl<T: bytemuck::Pod> std::fmt::Debug for Pool<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool")
            .field("label", &self.label)
            .field("element", &std::any::type_name::<T>())
            .field("capacity", &self.capacity)
            .field("used", &self.used)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl<T: bytemuck::Pod> Pool<T> {
    /// Creates the pool's buffer with room for `desc.capacity` elements (at least 1). Fails
    /// with `Error::Invalid` if `T`'s size is not a non-zero multiple of 4 or the capacity
    /// exceeds what one storage binding can hold, or as `Device::create_buffer` fails.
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
            id: NEXT_POOL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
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

    /// Capacity in elements.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Elements held by live ranges.
    pub fn used(&self) -> u32 {
        self.used
    }

    /// Allocates `len` contiguous elements, growing the pool if needed. Contents are whatever
    /// was there before. Fails with `Error::Invalid` for `len == 0` or when growth would exceed
    /// the storage binding limit, or as `Device::create_buffer` fails (e.g. `OverBudget`).
    ///
    /// Growth submits a GPU copy on its own and bumps `generation`: rebuild binding sets that
    /// use `buffer()`.
    pub fn alloc(&mut self, len: u32) -> Result<PoolRange> {
        if len == 0 {
            return Err(Error::Invalid(format!("pool '{}': zero-length allocation", self.label)));
        }
        loop {
            for (i, seg) in self.segments.iter_mut().enumerate().rev() {
                if let Some(a) = seg.allocator.allocate(len) {
                    self.used += len;
                    return Ok(PoolRange { offset: seg.base + a.offset, len, segment: i as u32, allocation: AllocationBits(a), pool: self.id });
                }
            }
            self.grow(len)?;
        }
    }

    /// Returns `range` to the pool. The elements may be handed out and written again at once;
    /// writes land before the next submission, so encoders recorded but not yet submitted must
    /// not read the range. A range from another pool is refused: it is reported by `take_errors`
    /// and nothing is freed.
    pub fn free(&mut self, range: PoolRange) {
        if range.pool != self.id {
            self.device.report_misuse(format!("pool '{}': free of a range from another pool; ignored", self.label));
            return;
        }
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
