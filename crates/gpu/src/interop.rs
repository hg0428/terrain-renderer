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
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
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
    pub fn wgpu_device(&self) -> &wgpu::Device {
        &self.shared.device
    }
    pub fn wgpu_queue(&self) -> &wgpu::Queue {
        &self.shared.queue
    }
    pub fn wgpu_adapter(&self) -> &wgpu::Adapter {
        &self.shared.adapter
    }
}

impl Buffer {
    pub fn wgpu(&self) -> &wgpu::Buffer {
        self.raw()
    }
}

impl Texture {
    pub fn wgpu(&self) -> &wgpu::Texture {
        self.raw()
    }
}

impl TextureView {
    pub fn wgpu(&self) -> &wgpu::TextureView {
        &self.raw
    }
}

impl Sampler {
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
