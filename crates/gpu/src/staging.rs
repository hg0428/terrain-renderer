//! Staging memory for uploads recorded in encoders.
//!
//! Replaces wgpu's `StagingBelt`, with the same design: mapped chunks are written on the CPU,
//! copied into their destination by the encoder, unmapped when the encoder finishes, and mapped
//! again for reuse once the GPU is done with them. The differences:
//! - every failure is an `Error` (wgpu's belt panics when a mapping fails, as on a lost device);
//! - chunks count against `MemoryPool::STAGING`, so a budget limits them;
//! - free chunks are shared by every encoder on the device, so steady state creates none.

use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::memory::{self, MemoryLease, MemoryPool, SharedTracker};

/// Size of a standard chunk. Larger uploads get a chunk of their own size.
pub(crate) const CHUNK: u64 = 1 << 20;
/// wgpu's alignment for mapped ranges and buffer copies.
const ALIGN: u64 = 8;

pub(crate) struct Chunk {
    buffer: wgpu::Buffer,
    size: u64,
    used: u64,
    _lease: MemoryLease,
}

/// Chunks that are mapped and ready, shared by all encoders of a device.
pub(crate) type FreeChunks = Arc<Mutex<Vec<Chunk>>>;

/// One encoder's staging: the chunks it is writing into.
#[derive(Default)]
pub(crate) struct Belt {
    active: Vec<Chunk>,
    /// Where chunks go back to; set on the first write.
    free: Option<FreeChunks>,
    /// The active chunks are still mapped (written, not yet handed to the GPU).
    mapped: bool,
}

impl Drop for Belt {
    /// An encoder dropped without being submitted: its chunks are still mapped and the GPU never
    /// read them, so they go straight back to the free list instead of being destroyed.
    fn drop(&mut self) {
        if let (true, Some(free)) = (self.mapped, &self.free) {
            let mut free = crate::sync::lock(free);
            for mut chunk in self.active.drain(..) {
                chunk.used = 0;
                free.push(chunk);
            }
        }
    }
}

impl Belt {
    /// Copies `data` into a staging chunk and records its copy into `dst` at `offset`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write(
        &mut self,
        device: &wgpu::Device,
        free: &FreeChunks,
        memory: &SharedTracker,
        encoder: &mut wgpu::CommandEncoder,
        dst: &wgpu::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        let size = data.len() as u64;
        let need = size.div_ceil(ALIGN) * ALIGN;
        self.free.get_or_insert_with(|| free.clone());
        self.mapped = true;
        let index = match self.active.iter().position(|c| c.size - c.used >= need) {
            Some(i) => i,
            None => {
                let chunk = take_free(free, need).map(Ok).unwrap_or_else(|| new_chunk(device, memory, need.max(CHUNK)))?;
                self.active.push(chunk);
                self.active.len() - 1
            }
        };
        let chunk = &mut self.active[index];
        let at = chunk.used;
        chunk
            .buffer
            .get_mapped_range_mut(at..at + size)
            .map_err(|e| Error::DeviceLost(format!("staging chunk could not be written: {e:?}")))?
            .slice(..)
            .copy_from_slice(data);
        chunk.used += need;
        encoder.copy_buffer_to_buffer(&chunk.buffer, at, dst, offset, size);
        Ok(())
    }

    /// Unmaps the chunks before the encoder is finished, and hands them over for recall.
    pub(crate) fn finish(&mut self) {
        for c in &self.active {
            c.buffer.unmap();
        }
        self.mapped = false;
    }

    /// After submission: maps every used chunk again and returns it to `free` when the GPU is
    /// done with it. A chunk whose mapping fails (lost device) is dropped, releasing its memory.
    pub(crate) fn recall(&mut self, free: &FreeChunks) {
        for mut chunk in self.active.drain(..) {
            chunk.used = 0;
            let free = free.clone();
            let buffer = chunk.buffer.clone();
            buffer.map_async(wgpu::MapMode::Write, .., move |r| {
                if r.is_ok() {
                    crate::sync::lock(&free).push(chunk);
                }
            });
        }
    }
}

fn take_free(free: &FreeChunks, need: u64) -> Option<Chunk> {
    let mut free = crate::sync::lock(free);
    let i = free.iter().position(|c| c.size >= need)?;
    Some(free.swap_remove(i))
}

fn new_chunk(device: &wgpu::Device, memory: &SharedTracker, size: u64) -> Result<Chunk> {
    let lease = memory::reserve(memory, MemoryPool::STAGING, size)?;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gpu staging chunk"),
        size,
        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    Ok(Chunk { buffer, size, used: 0, _lease: lease })
}

/// Drops free chunks beyond `keep_bytes` (largest first), returning their memory.
pub(crate) fn trim(free: &FreeChunks, keep_bytes: u64) -> u64 {
    let mut free = crate::sync::lock(free);
    free.sort_by_key(|c| c.size);
    let mut kept = 0;
    let mut released = 0;
    free.retain(|c| {
        if kept + c.size <= keep_bytes {
            kept += c.size;
            true
        } else {
            released += c.size;
            false
        }
    });
    released
}
