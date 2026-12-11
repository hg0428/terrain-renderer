//! The `interop` door: wrapping a host's wgpu device. Run with `cargo test -p gpu --all-features`.
#![cfg(feature = "interop")]

use gpu::interop::{WgpuHandles, required_features, wgpu};
use gpu::*;

/// A host's device. `features` are requested if the adapter has them (none of the tests' needs
/// are optional except where they say so).
fn host(features: wgpu::Features) -> WgpuHandles {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
    let features = features & adapter.features();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("host"),
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("device");
    WgpuHandles { instance, adapter, device, queue }
}

#[test]
fn a_host_device_without_bindless_is_refused_with_the_missing_features() {
    match Device::from_wgpu(host(wgpu::Features::empty()), &DeviceDesc::default()) {
        Err(Error::MissingFeatures { missing, .. }) => {
            assert!(missing.iter().any(|m| m.contains("TEXTURE_BINDING_ARRAY")), "{missing:?}");
        }
        other => panic!("expected MissingFeatures, got ok={}", other.is_ok()),
    }
}

#[test]
fn a_host_device_with_bindless_works_through_gpu_and_shares_objects() {
    let handles = host(required_features() | wgpu::Features::IMMEDIATES);
    let raw_device = handles.device.clone();
    let device = Device::from_wgpu(handles, &DeviceDesc::default()).expect("wrap");
    if !device.caps().features.contains(Features::IMMEDIATES) {
        eprintln!("skipped: the adapter has no IMMEDIATES");
        return;
    }
    assert!(device.wgpu_device() == &raw_device, "gpu uses the host's device, not a new one");

    let texture = device
        .create_texture(&TextureDesc::d2("host tex", 1, 1, Format::Rgba8Unorm, TextureUsage::SAMPLED | TextureUsage::COPY_DST, MemoryPool::TEXTURES))
        .unwrap();
    device.write_texture(&texture, 0, &[0, 0, 255, 255]).unwrap();
    let out = device
        .create_buffer(&BufferDesc { label: "out", size: 16, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
        .unwrap();
    let layout = device.create_binding_layout(&BindingLayoutDesc { label: "out", entries: &[BindingKind::Storage { read_only: false }] }).unwrap();
    let set = device.create_binding_set(&layout, &[Binding::Buffer(&out)]).unwrap();
    let shader = device
        .create_shader(&ShaderDesc {
            label: "probe",
            source: "
@group(1) @binding(0) var<storage, read_write> out: vec4<f32>;
var<immediate> id: u32;
@compute @workgroup_size(1) fn main() { out = tex2d_load(id, vec2<i32>(0, 0), 0); }",
        })
        .unwrap();
    let pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc { label: "probe", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 4 })
        .unwrap();
    let mut enc = device.encoder("probe");
    {
        let mut pass = enc.compute_pass("probe", false);
        pass.set_pipeline(&pipeline);
        pass.set_binding_set(1, &set);
        pass.set_immediates(0, bytemuck::bytes_of(&texture.id().unwrap().index()));
        pass.dispatch(1, 1, 1);
    }
    // Raw wgpu commands can share the encoder.
    enc.wgpu_encoder().insert_debug_marker("host work");
    device.submit(QueueKind::Compute, enc);
    let bytes = device.read_buffer(&out, 0, 16).unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, f32>(&bytes), &[0.0, 0.0, 1.0, 1.0]);
    assert!(device.take_errors().is_empty());
}
