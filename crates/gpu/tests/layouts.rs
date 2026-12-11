//! Binding layouts are compatible by structure: a set made with one layout binds to a pipeline
//! made with another, separately created layout with the same entries. Features rely on this to
//! share a group (lighting's group 2) without holding each other's objects (decision 0005 §5).
//! Also: comparison samplers sample depth with hardware comparison.

use gpu::*;

fn device() -> Device {
    Device::new(&DeviceDesc { label: "layout test".into(), ..Default::default() }).expect("a GPU")
}

#[test]
fn equal_layouts_are_interchangeable_and_comparison_samplers_compare() {
    let d = device();
    let entries =
        [BindingKind::Storage { read_only: false }, BindingKind::Texture { sample: SampleKind::Depth, dimension: TextureDimension::D2 }, BindingKind::ComparisonSampler];
    let a = d.create_binding_layout(&BindingLayoutDesc { label: "a", entries: &entries }).unwrap();
    let b = d.create_binding_layout(&BindingLayoutDesc { label: "b", entries: &entries }).unwrap();
    // wgpu deduplicates layouts with equal entries (measured: wgpu 31), so these are one layout.
    assert!(a.same(&b), "wgpu no longer deduplicates equal layouts: check that sets still bind across them");
    let shader = d
        .create_shader(&ShaderDesc {
            label: "compare",
            source: "
            @group(1) @binding(0) var<storage, read_write> out: array<f32>;
            @group(1) @binding(1) var depth: texture_depth_2d;
            @group(1) @binding(2) var cmp: sampler_comparison;
            @compute @workgroup_size(4) fn main(@builtin(local_invocation_index) i: u32) {
                // Stored depth is 0.5 everywhere; reference 0.25, 0.5, 0.75, 1.0 with >=.
                let reference = f32(i + 1u) * 0.25;
                out[i] = textureSampleCompareLevel(depth, cmp, vec2f(0.5), reference);
            }",
        })
        .unwrap();
    let pipeline = d.create_compute_pipeline(&ComputePipelineDesc { label: "compare", shader: &shader, entry: "main", sets: &[&a], immediate_size: 0 }).unwrap();
    let out = d.create_buffer(&BufferDesc { label: "out", size: 16, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let depth = d.create_texture(&TextureDesc::d2("depth", 4, 4, Format::Depth32Float, TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED, MemoryPool::TARGETS)).unwrap();
    let cmp = d.create_comparison_sampler(&SamplerDesc { label: "shadow", ..Default::default() }, Compare::GreaterEqual).unwrap();
    // The set is made with layout `b`, the pipeline with `a`.
    let set = d.create_binding_set(&b, &[Binding::Buffer(&out), Binding::Texture(depth.view()), Binding::ComparisonSampler(&cmp)]).unwrap();

    let mut enc = d.encoder("compare");
    {
        let _clear = enc.render_pass(&RenderPassDesc {
            label: "clear depth",
            color: &[],
            depth: Some(DepthAttachment { view: depth.view(), load: Load::Clear(0.5), store: true }),
            timed: false,
        });
    }
    {
        let mut cp = enc.compute_pass("compare", false);
        cp.set_pipeline(&pipeline);
        cp.set_binding_set(1, &set);
        cp.dispatch(1, 1, 1);
    }
    let s = d.submit(QueueKind::Graphics, enc);
    d.wait(&s).unwrap();
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
    let got: Vec<f32> = bytemuck::cast_slice(&d.read_buffer(&out, 0, 16).unwrap()).to_vec();
    assert_eq!(got, [0.0, 1.0, 1.0, 1.0], "reference >= stored passes");
}

/// `depth_gather`: a depth texture from a pass set read with a table sampler (the shadow
/// filtering path of decision 0009 §3): it validates and reads the depths. The gather order is
/// checked where casters draw distinct depths (lighting's shadow test).
#[test]
fn depth_gather_reads_a_pass_set_depth_texture_with_a_table_sampler() {
    let d = device();
    let layout = d
        .create_binding_layout(&BindingLayoutDesc {
            label: "gather",
            entries: &[BindingKind::Storage { read_only: false }, BindingKind::Texture { sample: SampleKind::Depth, dimension: TextureDimension::D2 }],
        })
        .unwrap();
    let nearest = d.create_sampler(&SamplerDesc { label: "nearest", mag: Filter::Nearest, min: Filter::Nearest, mip: Filter::Nearest, ..Default::default() }).unwrap();
    let shader = d
        .create_shader(&ShaderDesc {
            label: "gather",
            source: &format!(
                "@group(1) @binding(0) var<storage, read_write> out: array<vec4f>;
                 @group(1) @binding(1) var depth: texture_depth_2d;
                 @compute @workgroup_size(1) fn main() {{ out[0] = depth_gather(depth, {}u, vec2f(0.5, 0.5)); }}",
                nearest.id().index()
            ),
        })
        .unwrap();
    let pipeline = d.create_compute_pipeline(&ComputePipelineDesc { label: "gather", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 }).unwrap();
    let out = d.create_buffer(&BufferDesc { label: "out", size: 16, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let depth = d.create_texture(&TextureDesc::d2("depth", 2, 2, Format::Depth32Float, TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED, MemoryPool::TARGETS)).unwrap();
    let set = d.create_binding_set(&layout, &[Binding::Buffer(&out), Binding::Texture(depth.view())]).unwrap();
    let mut enc = d.encoder("gather");
    {
        let _clear = enc.render_pass(&RenderPassDesc {
            label: "clear depth",
            color: &[],
            depth: Some(DepthAttachment { view: depth.view(), load: Load::Clear(0.25), store: true }),
            timed: false,
        });
    }
    {
        let mut cp = enc.compute_pass("gather", false);
        cp.set_pipeline(&pipeline);
        cp.set_binding_set(1, &set);
        cp.dispatch(1, 1, 1);
    }
    let s = d.submit(QueueKind::Graphics, enc);
    d.wait(&s).unwrap();
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
    let got: Vec<f32> = bytemuck::cast_slice(&d.read_buffer(&out, 0, 16).unwrap()).to_vec();
    assert_eq!(got, [0.25; 4]);
}
