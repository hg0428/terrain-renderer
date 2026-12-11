//! Views of part of a texture through the graph: a max-reduction mip chain where each pass
//! samples one mip and writes the next (the shape of a depth pyramid), cube faces rendered one
//! at a time and then sampled as a cube, and the checks on overlapping and out-of-range parts.

use gpu::*;
use graph::*;

const SIZE: u32 = 16;
const MIPS: u32 = 5;

fn device() -> Device {
    Device::new(&DeviceDesc { label: "graph views".into(), ..Default::default() }).expect("a GPU")
}

struct Chain {
    seed_layout: BindingLayout,
    seed: ComputePipeline,
    reduce_layout: BindingLayout,
    reduce: ComputePipeline,
}

impl Chain {
    fn new(d: &Device) -> Chain {
        let storage = BindingKind::StorageTexture { format: Format::R32Float, access: StorageAccess::WriteOnly, dimension: TextureDimension::D2 };
        let seed_layout = d.create_binding_layout(&BindingLayoutDesc { label: "seed", entries: &[storage] }).unwrap();
        let reduce_layout = d
            .create_binding_layout(&BindingLayoutDesc {
                label: "reduce",
                entries: &[BindingKind::Texture { sample: SampleKind::Float { filterable: false }, dimension: TextureDimension::D2 }, storage],
            })
            .unwrap();
        let shader = d
            .create_shader(&ShaderDesc {
                label: "chain",
                source: "
                @group(1) @binding(0) var seed_dst: texture_storage_2d<r32float, write>;
                @compute @workgroup_size(8, 8) fn seed(@builtin(global_invocation_id) id: vec3u) {
                    let size = textureDimensions(seed_dst);
                    if id.x >= size.x || id.y >= size.y { return; }
                    // A value with no order along x or y, so the reduction is checked for real.
                    textureStore(seed_dst, id.xy, vec4f(f32((id.x * 7u + id.y * 13u) % 31u)));
                }
                @group(1) @binding(0) var src: texture_2d<f32>;
                @group(1) @binding(1) var dst: texture_storage_2d<r32float, write>;
                @compute @workgroup_size(8, 8) fn reduce(@builtin(global_invocation_id) id: vec3u) {
                    let size = textureDimensions(dst);
                    if id.x >= size.x || id.y >= size.y { return; }
                    let p = vec2i(id.xy) * 2;
                    let m = max(max(textureLoad(src, p, 0).x, textureLoad(src, p + vec2i(1, 0), 0).x),
                                max(textureLoad(src, p + vec2i(0, 1), 0).x, textureLoad(src, p + vec2i(1, 1), 0).x));
                    textureStore(dst, id.xy, vec4f(m));
                }",
            })
            .unwrap();
        let seed = d.create_compute_pipeline(&ComputePipelineDesc { label: "seed", shader: &shader, entry: "seed", sets: &[&seed_layout], immediate_size: 0 }).unwrap();
        let reduce = d.create_compute_pipeline(&ComputePipelineDesc { label: "reduce", shader: &shader, entry: "reduce", sets: &[&reduce_layout], immediate_size: 0 }).unwrap();
        Chain { seed_layout, seed, reduce_layout, reduce }
    }
}

/// Pass `i`: 0 seeds mip 0; `k` > 0 reduces mip k−1 into mip k.
struct ChainRunner<'a> {
    chain: &'a Chain,
    views: [TextureViewRes; MIPS as usize],
}

impl PassRunner for ChainRunner<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
        let k = owner.1 as usize;
        let n = (SIZE >> k).div_ceil(8);
        if k == 0 {
            let set = ctx.binding_set(&self.chain.seed_layout, [PassBinding::StorageView(self.views[0])])?;
            let cp = ctx.compute()?;
            cp.set_pipeline(&self.chain.seed);
            cp.set_binding_set(1, &set);
            cp.dispatch(n, n, 1);
        } else {
            let set = ctx.binding_set(&self.chain.reduce_layout, [PassBinding::SampledView(self.views[k - 1]), PassBinding::StorageView(self.views[k])])?;
            let cp = ctx.compute()?;
            cp.set_pipeline(&self.chain.reduce);
            cp.set_binding_set(1, &set);
            cp.dispatch(n, n, 1);
        }
        Ok(())
    }
}

fn declare_chain(fg: &mut FrameGraph, pyramid: TextureRes) -> [TextureViewRes; MIPS as usize] {
    let views: [TextureViewRes; MIPS as usize] = std::array::from_fn(|m| fg.view(pyramid, TextureViewDesc::mip(m as u32)));
    fg.compute_pass("seed", PassOwner(0, 0)).texture_view(views[0], TextureAccess::StorageWrite).finish().unwrap();
    for k in 1..MIPS as usize {
        fg.compute_pass("reduce", PassOwner(0, k as u32)).sample_view(views[k - 1]).texture_view(views[k], TextureAccess::StorageWrite).finish().unwrap();
    }
    views
}

#[test]
fn a_mip_chain_reads_one_mip_and_writes_the_next_in_each_pass() {
    let d = device();
    let chain = Chain::new(&d);
    let out = d
        .create_texture(&TextureDesc {
            label: "pyramid",
            width: SIZE,
            height: SIZE,
            depth_or_layers: 1,
            mip_levels: MIPS,
            dimension: TextureDimension::D2,
            format: Format::R32Float,
            usage: TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC,
            pool: MemoryPool::TEXTURES,
        })
        .unwrap();
    let mut graph = Graph::new(&d, GraphDesc::default());
    for frame in 0..3 {
        let mut fg = graph.begin();
        let pyramid = fg.import_texture(&out, Import::READ_WRITE);
        let views = declare_chain(&mut fg, pyramid);
        let (sub, stats) = fg.execute(&ChainRunner { chain: &chain, views }).unwrap();
        d.wait(&sub.unwrap()).unwrap();
        assert_eq!((stats.passes, stats.culled, stats.cached), (MIPS, 0, frame > 0));
    }
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
    // The CPU reduction of the same seed.
    let mut level: Vec<f32> = (0..SIZE * SIZE).map(|i| ((i % SIZE * 7 + i / SIZE * 13) % 31) as f32).collect();
    for m in 0..MIPS {
        let w = SIZE >> m;
        let got: Vec<f32> = bytemuck::cast_slice(&d.read_texture(&out, m, 0).unwrap()).to_vec();
        assert_eq!(got, level, "mip {m}");
        if m + 1 == MIPS {
            break;
        }
        let half = w / 2;
        level = (0..half * half)
            .map(|i| {
                let (x, y) = (i % half * 2, i / half * 2);
                [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)].iter().map(|&(x, y)| level[(y * w + x) as usize]).fold(f32::MIN, f32::max)
            })
            .collect();
    }
}

#[test]
fn cube_faces_render_one_at_a_time_then_sample_as_a_cube() {
    let d = device();
    let layout = d
        .create_binding_layout(&BindingLayoutDesc {
            label: "sample cube",
            entries: &[
                BindingKind::Texture { sample: SampleKind::Float { filterable: false }, dimension: TextureDimension::Cube },
                BindingKind::Storage { read_only: false },
                BindingKind::Sampler { filtering: false },
            ],
        })
        .unwrap();
    let shader = d
        .create_shader(&ShaderDesc {
            label: "sample cube",
            source: "
            @group(1) @binding(0) var cube: texture_cube<f32>;
            @group(1) @binding(1) var<storage, read_write> out: array<f32, 6>;
            @group(1) @binding(2) var smp: sampler;
            @compute @workgroup_size(1) fn main() {
                let dirs = array(vec3f(1.0, 0.1, 0.2), vec3f(-1.0, 0.1, 0.2), vec3f(0.1, 1.0, 0.2),
                                 vec3f(0.1, -1.0, 0.2), vec3f(0.1, 0.2, 1.0), vec3f(0.1, 0.2, -1.0));
                for (var i = 0u; i < 6u; i++) {
                    out[i] = textureSampleLevel(cube, smp, dirs[i], 0.0).x;
                }
            }",
        })
        .unwrap();
    let pipeline = d.create_compute_pipeline(&ComputePipelineDesc { label: "sample cube", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 }).unwrap();
    let sampler = d.create_sampler(&SamplerDesc { label: "nearest", mag: Filter::Nearest, min: Filter::Nearest, mip: Filter::Nearest, ..Default::default() }).unwrap();
    let out = d.create_buffer(&BufferDesc { label: "faces", size: 24, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();

    struct Runner<'a> {
        device: &'a Device,
        layout: &'a BindingLayout,
        pipeline: &'a ComputePipeline,
        sampler: &'a Sampler,
        cube: TextureRes,
        out: BufferRes,
    }
    impl PassRunner for Runner<'_> {
        fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
            if owner.1 < 6 {
                return Ok(()); // the clears are the attachments' load actions
            }
            let view = ctx.texture(self.cube)?.view().clone();
            let out = ctx.buffer(self.out)?.clone();
            let set = self.device.create_binding_set(self.layout, &[Binding::Texture(&view), Binding::Buffer(&out), Binding::Sampler(self.sampler)])?;
            let cp = ctx.compute()?;
            cp.set_pipeline(self.pipeline);
            cp.set_binding_set(1, &set);
            cp.dispatch(1, 1, 1);
            Ok(())
        }
    }
    let mut graph = Graph::new(&d, GraphDesc::default());
    let mut fg = graph.begin();
    let cube = fg.create_texture(TextureInfo::d2("cube", 4, 4, Format::R32Float).cube());
    let o = fg.import_buffer(&out, Import::READ_WRITE);
    for face in 0..6u32 {
        let v = fg.view(cube, TextureViewDesc::layer_mip(face, 0));
        fg.render_pass("face", PassOwner(0, face)).color_view(v, Attach::Clear([face as f64 + 1.0, 0.0, 0.0, 0.0])).finish().unwrap();
    }
    fg.compute_pass("sample", PassOwner(0, 6)).sample(cube).buffer(o, BufferAccess::StorageWrite).side_effects().finish().unwrap();
    let (sub, stats) = fg.execute(&Runner { device: &d, layout: &layout, pipeline: &pipeline, sampler: &sampler, cube, out: o }).unwrap();
    d.wait(&sub.unwrap()).unwrap();
    assert_eq!(stats.culled, 0);
    assert!(d.take_errors().is_empty(), "{:?}", d.take_errors());
    let got: Vec<f32> = bytemuck::cast_slice(&d.read_buffer(&out, 0, 24).unwrap()).to_vec();
    assert_eq!(got, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "each face kept its own clear");
}

#[test]
fn overlapping_parts_and_ranges_past_the_texture_are_errors() {
    let d = device();
    let mut graph = Graph::new(&d, GraphDesc::default());
    let info = TextureInfo::d2("t", SIZE, SIZE, Format::R32Float).with_mips(MIPS);
    struct Nothing;
    impl PassRunner for Nothing {
        fn run(&self, _: PassOwner, _: &mut PassContext) -> std::result::Result<(), PassError> {
            Ok(())
        }
    }
    // Reading and writing the same mip in one pass.
    let mut fg = graph.begin();
    let t = fg.create_texture(info);
    let m0 = fg.view(t, TextureViewDesc::mip(0));
    fg.compute_pass("seed", PassOwner(0, 0)).texture_view(m0, TextureAccess::StorageWrite).side_effects().finish().unwrap();
    fg.compute_pass("same mip", PassOwner(0, 1)).sample_view(m0).texture_view(m0, TextureAccess::StorageWrite).side_effects().finish().unwrap();
    let e = fg.execute(&Nothing).unwrap_err().to_string();
    assert!(e.contains("don't overlap"), "{e}");
    // Writing a mip while sampling the whole texture overlaps too.
    let mut fg = graph.begin();
    let t = fg.create_texture(info);
    let m1 = fg.view(t, TextureViewDesc::mip(1));
    fg.compute_pass("seed", PassOwner(0, 0)).texture(t, TextureAccess::StorageWrite).side_effects().finish().unwrap();
    fg.compute_pass("whole and part", PassOwner(0, 1)).sample(t).texture_view(m1, TextureAccess::StorageWrite).side_effects().finish().unwrap();
    assert!(fg.execute(&Nothing).unwrap_err().to_string().contains("don't overlap"));
    // A mip past the chain.
    let mut fg = graph.begin();
    let t = fg.create_texture(info);
    let m9 = fg.view(t, TextureViewDesc::mip(MIPS));
    fg.compute_pass("seed", PassOwner(0, 0)).texture_view(m9, TextureAccess::StorageWrite).side_effects().finish().unwrap();
    let e = fg.execute(&Nothing).unwrap_err().to_string();
    assert!(e.contains("mips"), "{e}");
    // A binding through a view the pass didn't declare.
    let mut fg = graph.begin();
    let t = fg.create_texture(info);
    let [a, b] = [fg.view(t, TextureViewDesc::mip(0)), fg.view(t, TextureViewDesc::mip(1))];
    fg.compute_pass("a", PassOwner(0, 0)).texture_view(a, TextureAccess::StorageWrite).side_effects().finish().unwrap();
    struct Wrong(TextureViewRes);
    impl PassRunner for Wrong {
        fn run(&self, _: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
            ctx.view(self.0)?;
            Ok(())
        }
    }
    assert!(fg.execute(&Wrong(b)).unwrap_err().to_string().contains("didn't declare"));
}

/// Two features importing the same buffer get one resource: a write through one handle and a
/// read through the other are ordered (and the read sees the write), and the merged import is
/// writable if either import was.
#[test]
fn importing_an_object_twice_gives_one_resource() {
    let d = device();
    let buffer = d.create_buffer(&BufferDesc { label: "shared", size: 16, usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let out = d.create_buffer(&BufferDesc { label: "out", size: 16, usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let mut graph = Graph::new(&d, GraphDesc::default());
    struct Runner<'a> {
        buffer: &'a Buffer,
        out: &'a Buffer,
    }
    impl PassRunner for Runner<'_> {
        fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
            let enc = ctx.encoder()?;
            if owner.1 == 0 {
                enc.upload(self.buffer, 0, bytemuck::cast_slice(&[7u32, 8, 9, 10]))?;
            } else {
                enc.copy_buffer(self.buffer, 0, self.out, 0, 16);
            }
            Ok(())
        }
    }
    let mut fg = graph.begin();
    let reader = fg.import_buffer(&buffer, Import::READ); // a reader's import, first
    let writer = fg.import_buffer(&buffer, Import::READ_WRITE); // a writer's, second
    assert_eq!(reader, writer);
    let o = fg.import_buffer(&out, Import::READ_WRITE);
    fg.transfer_pass("write", PassOwner(0, 0)).buffer(writer, BufferAccess::CopyDst).finish().unwrap();
    fg.transfer_pass("read", PassOwner(0, 1)).buffer(reader, BufferAccess::CopySrc).buffer(o, BufferAccess::CopyDst).finish().unwrap();
    let (sub, _) = fg.execute(&Runner { buffer: &buffer, out: &out }).unwrap();
    d.wait(sub.as_ref().unwrap()).unwrap();
    let bytes = d.read_buffer(&out, 0, 16).unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, u32>(&bytes), &[7, 8, 9, 10]);
}
