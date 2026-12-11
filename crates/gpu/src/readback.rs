//! Blocking readback, for tests, tools and offline use. Interactive code should not wait on
//! the GPU; an asynchronous path arrives with its first real user (sensors, F3's observe channel).

use crate::device::{Device, QueueKind};
use crate::error::{Error, Result};
use crate::format::Format;
use crate::memory::MemoryPool;
use crate::resource::{Buffer, BufferDesc, BufferUsage, Texture};

impl Device {
    /// Copies `size` bytes of `buffer` (which needs `COPY_SRC`) back to the CPU. Blocks.
    pub fn read_buffer(&self, buffer: &Buffer, offset: u64, size: u64) -> Result<Vec<u8>> {
        let staging = self.create_buffer(&BufferDesc {
            label: "readback",
            size,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            pool: MemoryPool::STAGING,
        })?;
        let mut enc = self.encoder("readback");
        enc.copy_buffer(buffer, offset, &staging, 0, size);
        let sub = self.submit(QueueKind::Transfer, enc);
        self.map_blocking(&staging, &sub)?;
        let data = staging.raw().get_mapped_range(..).map_err(|e| Error::Readback(format!("{e:?}")))?.to_vec();
        staging.raw().unmap();
        Ok(data)
    }

    /// Reads mip 0 of an 8-bit RGBA or BGRA texture (which needs `COPY_SRC`) as tightly packed
    /// RGBA8 rows. BGRA is swizzled. Blocks.
    pub fn read_texture_rgba8(&self, texture: &Texture) -> Result<Vec<u8>> {
        let swap = match texture.format() {
            Format::Rgba8Unorm | Format::Rgba8UnormSrgb => false,
            Format::Bgra8Unorm | Format::Bgra8UnormSrgb => true,
            other => return Err(Error::Invalid(format!("read_texture_rgba8: {other:?} is not an 8-bit RGBA/BGRA format"))),
        };
        let (w, h) = texture.size();
        let row = (w * 4).div_ceil(256) * 256;
        let staging = self.create_buffer(&BufferDesc {
            label: "texture readback",
            size: row as u64 * h as u64,
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            pool: MemoryPool::STAGING,
        })?;
        let mut enc = self.encoder("texture readback");
        let pitch = enc.copy_texture_to_buffer(texture, 0, &staging)?;
        let sub = self.submit(QueueKind::Transfer, enc);
        self.map_blocking(&staging, &sub)?;
        let mapped = staging.raw().get_mapped_range(..).map_err(|e| Error::Readback(format!("{e:?}")))?;
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h as usize {
            let start = y * pitch as usize;
            out.extend_from_slice(&mapped[start..start + (w * 4) as usize]);
        }
        drop(mapped);
        staging.raw().unmap();
        if swap {
            out.as_chunks_mut::<4>().0.iter_mut().for_each(|p| p.swap(0, 2));
        }
        Ok(out)
    }

    fn map_blocking(&self, buffer: &Buffer, after: &crate::Submission) -> Result<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.raw().map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.wait(after)?;
        self.shared
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Readback(e.to_string()))?;
        rx.recv()
            .map_err(|_| Error::Readback("map callback never ran".into()))?
            .map_err(|e| Error::Readback(e.to_string()))
    }
}
