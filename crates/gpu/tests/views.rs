//! Texture views of part of a texture: one mip of a cube array written as a 2D-array storage
//! target, a face rendered as a 2D attachment, the whole sampled as a cube array, per-layer
//! uploads and readback, and the range and dimension checks.

use gpu::*;

fn device() -> Device {
    Device::new(&DeviceDesc { label: "view test".into(), ..Default::default() }).expect("a GPU")
}

const SIZE: u32 = 8;
const MIPS: u32 = 3;
const CUBES: u32 = 2;

fn cube_array(d: &Device) -> Texture {
    d.create_texture(&TextureDesc {
        label: "probes",
        width: SIZE,
        height: SIZE,
        depth_or_layers: 6 * CUBES,
        mip_levels: MIPS,
        dimension: TextureDimension::CubeArray,
        format: Format::Rgba32Float,
        usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        pool: MemoryPool::TEXTURES,
    })
    .unwrap()
}

fn texels(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytemuck::cast_slice::<u8, [f32; 4]>(bytes).to_vec()
}

#[test]
fn every_mip_of_a_cube_array_is_written_through_its_own_view_and_sampled_as_a_cube_array() {
    let d = device();
    let probes = cube_array(&d);
    let storage = d
        .create_binding_layout(&BindingLayoutDesc {
            label: "write mip",
            entries: &[BindingKind::StorageTexture { format: Format::Rgba32Float, access: StorageAccess::WriteOnly, dimension: TextureDimension::D2Array }],
        })
        .unwrap();
    let write = d
        .create_shader(&ShaderDesc {
            label: "write mip",
            source: "
            @group(1) @binding(0) var dst: texture_storage_2d_array<rgba32float, write>;
            var<immediate> mip: u32;
            @compute @workgroup_size(4, 4, 1) fn main(@builtin(global_invocation_id) id: vec3u) {
                let size = textureDimensions(dst);
                if id.x >= size.x || id.y >= size.y { return; }
                textureStore(dst, id.xy, id.z, vec4f(f32(id.z), f32(mip), f32(id.x), f32(id.y)));
            }",
        })
        .unwrap();
    let pipeline = d.create_compute_pipeline(&ComputePipelineDesc { label: "write mip", shader: &write, entry: "main", sets: &[&storage], immediate_size: 4 }).unwrap();

    // One storage view per mip, all 12 faces as a 2D array.
    let views: Vec<TextureView> = (0..MIPS).map(|m| probes.create_view(&TextureViewDesc::layers_mip(0, 6 * CUBES, m)).unwrap()).collect();
    let mut enc = d.encoder("write mips");
    {
        let mut cp = enc.compute_pass("write mips", false);
        cp.set_pipeline(&pipeline);
        for (m, v) in views.iter().enumerate() {
            assert_eq!(v.size(), (SIZE >> m, SIZE >> m));
            let set = d.create_binding_set(&storage, &[Binding::Texture(v)]).unwrap();
            cp.set_binding_set(1, &set);
            cp.set_immediates(0, &(m as u32).to_le_bytes());
            let n = (SIZE >> m).div_ceil(4);
            cp.dispatch(n, n, 6 * CUBES);
        }
    }
    let s = d.submit(QueueKind::Graphics, enc);
    d.wait(&s).unwrap();
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
    for m in 0..MIPS {
        for layer in [0, 5, 6, 11] {
            let got = texels(&d.read_texture(&probes, m, layer).unwrap());
            let w = SIZE >> m;
            assert_eq!(got.len() as u32, w * w);
            for (i, t) in got.iter().enumerate() {
                let (x, y) = (i as u32 % w, i as u32 / w);
                assert_eq!(*t, [layer as f32, m as f32, x as f32, y as f32], "mip {m} layer {layer} texel ({x}, {y})");
            }
        }
    }

    // Sample the whole thing as a cube array: the centre of face +z (layer 4) of cube 1 at mip 2.
    let sample_layout = d
        .create_binding_layout(&BindingLayoutDesc {
            label: "sample cubes",
            entries: &[
                BindingKind::Storage { read_only: false },
                BindingKind::Texture { sample: SampleKind::Float { filterable: false }, dimension: TextureDimension::CubeArray },
                BindingKind::Sampler { filtering: false },
            ],
        })
        .unwrap();
    let sample = d
        .create_shader(&ShaderDesc {
            label: "sample cubes",
            source: "
            @group(1) @binding(0) var<storage, read_write> out: array<vec4f>;
            @group(1) @binding(1) var cubes: texture_cube_array<f32>;
            @group(1) @binding(2) var smp: sampler;
            @compute @workgroup_size(1) fn main() {
                out[0] = textureSampleLevel(cubes, smp, vec3f(0.01, 0.02, 1.0), 1, 2.0);
                out[1] = textureSampleLevel(cubes, smp, vec3f(-1.0, 0.01, 0.02), 0, 0.0);
            }",
        })
        .unwrap();
    let sp = d.create_compute_pipeline(&ComputePipelineDesc { label: "sample cubes", shader: &sample, entry: "main", sets: &[&sample_layout], immediate_size: 0 }).unwrap();
    let out = d.create_buffer(&BufferDesc { label: "out", size: 32, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let nearest = d.create_sampler(&SamplerDesc { label: "nearest", mag: Filter::Nearest, min: Filter::Nearest, mip: Filter::Nearest, ..Default::default() }).unwrap();
    let set = d.create_binding_set(&sample_layout, &[Binding::Buffer(&out), Binding::Texture(probes.view()), Binding::Sampler(&nearest)]).unwrap();
    let mut enc = d.encoder("sample");
    {
        let mut cp = enc.compute_pass("sample", false);
        cp.set_pipeline(&sp);
        cp.set_binding_set(1, &set);
        cp.dispatch(1, 1, 1);
    }
    let s = d.submit(QueueKind::Graphics, enc);
    d.wait(&s).unwrap();
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
    let got = texels(&d.read_buffer(&out, 0, 32).unwrap());
    assert_eq!(got[0][..2], [10.0, 2.0], "cube 1 face +z (layer 10) at mip 2");
    assert_eq!(got[1][..2], [1.0, 0.0], "cube 0 face −x (layer 1) at mip 0");
}

#[test]
fn a_face_mip_renders_as_a_2d_attachment_and_layers_upload_separately() {
    let d = device();
    let probes = cube_array(&d);
    // Upload two faces of mip 1 at once, then clear one face of mip 2 through a render pass.
    let w = SIZE >> 1;
    let face = |v: f32| vec![[v, 0.0, 0.0, 1.0]; (w * w) as usize];
    let two: Vec<[f32; 4]> = [face(7.0), face(8.0)].concat();
    d.write_texture_layers(&probes, 1, 8, bytemuck::cast_slice(&two)).unwrap();
    let target = probes.create_view(&TextureViewDesc::layer_mip(9, 2)).unwrap();
    assert_eq!((target.size(), target.dimension(), target.mip_count()), ((2, 2), TextureDimension::D2, 1));
    let mut enc = d.encoder("clear face");
    {
        let _rp = enc.render_pass(&RenderPassDesc {
            label: "clear face",
            color: &[ColorAttachment { view: &target, load: Load::Clear([3.0, 4.0, 5.0, 6.0]), store: true }],
            depth: None,
            timed: false,
        });
    }
    let s = d.submit(QueueKind::Graphics, enc);
    d.wait(&s).unwrap();
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
    assert!(texels(&d.read_texture(&probes, 1, 8).unwrap()).iter().all(|t| t[0] == 7.0));
    assert!(texels(&d.read_texture(&probes, 1, 9).unwrap()).iter().all(|t| t[0] == 8.0));
    assert!(texels(&d.read_texture(&probes, 2, 9).unwrap()).iter().all(|t| *t == [3.0, 4.0, 5.0, 6.0]));
}

#[test]
fn bad_views_and_mismatched_bindings_are_refused() {
    let d = device();
    let probes = cube_array(&d);
    let invalid = |r: Result<TextureView>| assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
    invalid(probes.create_view(&TextureViewDesc::mip(MIPS)));
    invalid(probes.create_view(&TextureViewDesc::layers_mip(6, 7, 0)));
    invalid(probes.create_view(&TextureViewDesc { layer_count: Some(2), ..TextureViewDesc::layer_mip(0, 0) }));
    invalid(probes.create_view(&TextureViewDesc { dimension: TextureDimension::Cube, ..TextureViewDesc::layers_mip(0, 5, 0) }));
    invalid(probes.create_view(&TextureViewDesc { dimension: TextureDimension::CubeArray, ..TextureViewDesc::layers_mip(0, 9, 0) }));
    invalid(probes.create_view(&TextureViewDesc::whole(TextureDimension::D3)));
    assert!(probes.create_view(&TextureViewDesc { dimension: TextureDimension::Cube, ..TextureViewDesc::layers_mip(6, 6, 1) }).is_ok());
    // A cube needs square faces and 6 layers.
    let bad = d.create_texture(&TextureDesc { label: "bad", width: 4, height: 4, depth_or_layers: 5, mip_levels: 1, dimension: TextureDimension::Cube, format: Format::Rgba8Unorm, usage: TextureUsage::SAMPLED, pool: MemoryPool::TEXTURES });
    assert!(matches!(bad, Err(Error::Invalid(_))));
    // Bindings check the view: dimension, and one mip for storage.
    let cube_layout = d
        .create_binding_layout(&BindingLayoutDesc { label: "cube", entries: &[BindingKind::Texture { sample: SampleKind::Float { filterable: false }, dimension: TextureDimension::Cube }] })
        .unwrap();
    assert!(matches!(d.create_binding_set(&cube_layout, &[Binding::Texture(probes.view())]), Err(Error::Invalid(_))), "a cube array is not a cube");
    let storage = d
        .create_binding_layout(&BindingLayoutDesc {
            label: "storage",
            entries: &[BindingKind::StorageTexture { format: Format::Rgba32Float, access: StorageAccess::WriteOnly, dimension: TextureDimension::D2Array }],
        })
        .unwrap();
    let two_mips = probes.create_view(&TextureViewDesc::mips(TextureDimension::D2Array, 0, 2)).unwrap();
    assert!(matches!(d.create_binding_set(&storage, &[Binding::Texture(&two_mips)]), Err(Error::Invalid(_))), "storage views have one mip");
    // Views compare by identity; the uid never repeats.
    let v = probes.create_view(&TextureViewDesc::mip(0).with_layer(3)).unwrap();
    assert!(v.same(&v.clone()) && !v.same(probes.view()));
    let other = cube_array(&d);
    assert_ne!(probes.uid(), other.uid());
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
}
