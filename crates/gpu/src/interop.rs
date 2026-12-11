//! The only door to wgpu (decision 0002 §2): enabled by the `interop` feature.
//!
//! Use it to share a device with a host engine (Bevy's `RenderCreation::Manual`, another wgpu
//! program) or to reach raw handles for narrow interop (MetalFX, DLSS, CUDA/DLPack). Code that
//! uses it is tied to this wgpu version (31).

pub use wgpu;

use crate::device::{Device, DeviceDesc};
use crate::encoder::Encoder;
use crate::error::Result;
use crate::resource::{Buffer, Sampler, Texture, TextureView};

/// wgpu objects a host already created. The device must have the features listed in
/// decision 0003 §4 enabled (`TEXTURE_BINDING_ARRAY`,
/// `SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING`,
/// `PARTIALLY_BOUND_BINDING_ARRAY`).
pub struct WgpuHandles {
    /// The instance the adapter came from (surfaces are created on it).
    pub instance: wgpu::Instance,
    /// The adapter the device was created on.
    pub adapter: wgpu::Adapter,
    /// The device. `gpu` builds its tables on it and reads its features and limits.
    pub device: wgpu::Device,
    /// The device's queue; `gpu` submits to it.
    pub queue: wgpu::Queue,
}

impl std::fmt::Debug for WgpuHandles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuHandles").field("adapter", &self.adapter.get_info().name).finish_non_exhaustive()
    }
}

/// The wgpu features `gpu` needs on a host-supplied device.
pub fn required_features() -> wgpu::Features {
    crate::device::REQUIRED_WGPU
}

impl Device {
    /// Wraps a host's wgpu device. `gpu` installs its own uncaptured-error and device-lost
    /// handlers on it.
    pub fn from_wgpu(handles: WgpuHandles, desc: &DeviceDesc) -> Result<Device> {
        Device::from_parts(handles.instance, handles.adapter, handles.device, handles.queue, desc)
    }
    /// The wgpu device. Errors from calls made on it directly go to `gpu`'s handlers (and
    /// `Device::take_errors`) unless you push your own error scope.
    pub fn wgpu_device(&self) -> &wgpu::Device {
        &self.shared.device
    }
    /// The wgpu queue that `Device::submit` uses.
    pub fn wgpu_queue(&self) -> &wgpu::Queue {
        &self.shared.queue
    }
    /// The wgpu adapter.
    pub fn wgpu_adapter(&self) -> &wgpu::Adapter {
        &self.shared.adapter
    }
}

impl Buffer {
    /// The wgpu buffer. Don't `destroy()` it: `gpu` still owns it.
    pub fn wgpu(&self) -> &wgpu::Buffer {
        self.raw()
    }
}

impl Texture {
    /// The wgpu texture. Don't `destroy()` it: `gpu` still owns it, and the bindless table may
    /// reference it.
    pub fn wgpu(&self) -> &wgpu::Texture {
        self.raw()
    }
}

impl TextureView {
    /// The wgpu texture view.
    pub fn wgpu(&self) -> &wgpu::TextureView {
        &self.raw
    }
}

impl Sampler {
    /// The wgpu sampler.
    pub fn wgpu(&self) -> &wgpu::Sampler {
        self.raw()
    }
}

impl Encoder {
    /// Records raw wgpu commands into this encoder. They see no group 0 unless you bind it.
    pub fn wgpu_encoder(&mut self) -> &mut wgpu::CommandEncoder {
        self.raw_mut()
    }
}
