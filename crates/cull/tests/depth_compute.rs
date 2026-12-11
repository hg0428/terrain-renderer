//! Platform contract for Hi-Z: a compute shader can `textureLoad` a `texture_depth_2d` on
//! Metal. The pyramid builder depends on this exact capability; if a backend rejects it, this
//! test must fail loudly rather than the builder silently falling back to a copy.

use render_core::gpu::*;

#[test]
fn depth_texture_loads_in_compute() {
    let device = Device::new(&DeviceDesc {
        label: "cull depth-in-compute".into(),
        ..Default::default()
    })
    .expect("a GPU");
    let depth = device
        .create_texture(&TextureDesc {
            label: "depth input",
            width: 4,
            height: 4,
            depth_or_layers: 1,
            mip_levels: 1,
            dimension: TextureDimension::D2,
            format: Format::Depth32Float,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::RENDER_TARGET,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    // wgpu forbids CPU writes directly into a depth texture, so produce one the way the
    // renderer does: a depth-only render pass. The fragment writes a constant reversed-Z depth.
    let render_shader = device
        .create_shader_standalone(&ShaderDesc {
            label: "depth probe renderer",
            source: r#"
@vertex
fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));
    return vec4f(p[vertex], 0.0, 1.0);
}

@fragment
fn fs() -> @builtin(frag_depth) f32 {
    return 0.625;
}
"#,
        })
        .unwrap();
    let render_pipeline = device
        .create_render_pipeline(&RenderPipelineDesc {
            label: "depth probe renderer",
            shader: &render_shader,
            vertex_entry: "vs",
            fragment_entry: Some("fs"),
            vertex_buffers: &[],
            targets: &[],
            depth: Some(DepthState {
                format: Format::Depth32Float,
                write: true,
                compare: Compare::Always,
            }),
            primitive: Primitive {
                topology: Topology::TriangleList,
                cull: Cull::None,
                front_ccw: true,
            },
            sets: &[],
            immediate_size: 0,
        })
        .unwrap();

    let shader = device
        .create_shader_standalone(&ShaderDesc {
            label: "depth compute probe",
            source: r#"
@group(1) @binding(0) var depth: texture_depth_2d;
@group(1) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn probe() {
    out[0] = textureLoad(depth, vec2i(1, 2), 0);
}
"#,
        })
        .unwrap();
    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "depth compute probe",
            entries: &[
                BindingKind::Texture {
                    sample: SampleKind::Depth,
                    dimension: TextureDimension::D2,
                },
                BindingKind::Storage { read_only: false },
            ],
        })
        .unwrap();
    let pipeline = device
        .create_compute_pipeline(&ComputePipelineDesc {
            label: "depth compute probe",
            shader: &shader,
            entry: "probe",
            sets: &[&layout],
            immediate_size: 0,
        })
        .unwrap();
    let out = device
        .create_buffer(&BufferDesc {
            label: "depth probe out",
            size: 4,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let set = device
        .create_binding_set(
            &layout,
            &[Binding::Texture(depth.view()), Binding::Buffer(&out)],
        )
        .unwrap();
    let mut enc = device.encoder("depth compute probe");
    {
        let depth_attachment = DepthAttachment {
            view: depth.view(),
            load: Load::Clear(0.0),
            store: true,
        };
        let mut rp = enc.render_pass(&RenderPassDesc {
            label: "write depth",
            color: &[],
            depth: Some(depth_attachment),
            timed: false,
        });
        rp.set_pipeline(&render_pipeline);
        rp.draw(0..3, 0..1);
    }
    {
        let mut cp = enc.compute_pass("depth compute probe", false);
        cp.set_pipeline(&pipeline);
        cp.set_binding_set(1, &set);
        cp.dispatch(1, 1, 1);
    }
    let submission = device.submit(QueueKind::Graphics, enc);
    device.wait(&submission).unwrap();
    assert_eq!(
        device.take_errors(),
        Vec::<String>::new(),
        "depth-in-compute was rejected"
    );
    let got: Vec<f32> = bytemuck::cast_slice(&device.read_buffer(&out, 0, 4).unwrap()).to_vec();
    assert_eq!(
        got,
        [0.625],
        "the depth texel did not round-trip through compute"
    );
}
