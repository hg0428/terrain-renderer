//! Hi-Z pyramid correctness against a CPU reference reduction. The adversarial cases are odd
//! sizes (127×113), a single far texel hidden on the final odd row/column, and randomized
//! depth. Exact bit comparisons make the test sensitive to the two fatal mutations: reducing
//! with MAX instead of MIN, and dropping the odd edge row or column from the edge footprints.

use cull::{HiZ, HiZDepth, HiZPyramid, mip_chain_len};
use render_core::ShaderLibrary;
use render_core::gpu::*;
use render_core::graph::{
    BufferAccess, Graph, GraphDesc, Import, PassContext, PassError, PassOwner, PassRunner,
    TextureAccess,
};

fn mip_size(width: u32, height: u32, mip: u32) -> (u32, u32) {
    ((width >> mip).max(1), (height >> mip).max(1))
}

/// The exact edge-conservative MIN reduction the shader must implement.
fn reference(width: u32, height: u32, mip0: &[f32]) -> Vec<Vec<f32>> {
    let levels = mip_chain_len(width, height);
    let mut mips = vec![mip0.to_vec()];
    for level in 1..levels {
        let (sw, sh) = mip_size(width, height, level - 1);
        let (dw, dh) = mip_size(width, height, level);
        let src = &mips[(level - 1) as usize];
        let mut dst = vec![0.0; (dw * dh) as usize];
        for y in 0..dh {
            for x in 0..dw {
                let (bx, by) = (2 * x, 2 * y);
                let ex = if x == dw - 1 { sw } else { (bx + 2).min(sw) };
                let ey = if y == dh - 1 { sh } else { (by + 2).min(sh) };
                let mut farthest = f32::MAX;
                for sy in by..ey {
                    for sx in bx..ex {
                        farthest = farthest.min(src[(sy * sw + sx) as usize]);
                    }
                }
                dst[(y * dw + x) as usize] = farthest;
            }
        }
        mips.push(dst);
    }
    mips
}

/// Renders the supplied texels into a depth texture through `@builtin(frag_depth)`. wgpu
/// deliberately forbids CPU writes to depth textures, and this is the same kind of depth input
/// the renderer produces.
fn depth_texture(device: &Device, width: u32, height: u32, texels: &[f32]) -> Texture {
    assert_eq!(texels.len(), (width * height) as usize);
    let depth = device
        .create_texture(&TextureDesc {
            label: "hiz test depth",
            width,
            height,
            depth_or_layers: 1,
            mip_levels: 1,
            dimension: TextureDimension::D2,
            format: Format::Depth32Float,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    let values = device
        .create_buffer(&BufferDesc {
            label: "hiz test depth values",
            size: (texels.len() * 4) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })
        .unwrap();
    device.write_buffer(&values, 0, bytemuck::cast_slice(texels));
    let source = format!(
        r#"
@vertex
fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {{
    var p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));
    return vec4f(p[vertex], 0.0, 1.0);
}}

@group(1) @binding(0) var<storage, read> depths: array<f32>;

@fragment
fn fs(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {{
    let x = u32(at.x);
    let y = u32(at.y);
    return depths[y * {width}u + x];
}}
"#
    );
    let shader = device
        .create_shader_standalone(&ShaderDesc {
            label: "hiz test depth renderer",
            source: &source,
        })
        .unwrap();
    let layout = device
        .create_binding_layout(&BindingLayoutDesc {
            label: "hiz test depth values",
            entries: &[BindingKind::Storage { read_only: true }],
        })
        .unwrap();
    let pipeline = device
        .create_render_pipeline(&RenderPipelineDesc {
            label: "hiz test depth renderer",
            shader: &shader,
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
            sets: &[&layout],
            immediate_size: 0,
        })
        .unwrap();
    let set = device
        .create_binding_set(&layout, &[Binding::Buffer(&values)])
        .unwrap();
    let mut enc = device.encoder("hiz test depth renderer");
    {
        let depth_attachment = DepthAttachment {
            view: depth.view(),
            load: Load::Clear(0.0),
            store: true,
        };
        let mut rp = enc.render_pass(&RenderPassDesc {
            label: "hiz test depth",
            color: &[],
            depth: Some(depth_attachment),
            timed: false,
        });
        rp.set_pipeline(&pipeline);
        rp.set_binding_set(1, &set);
        rp.draw(0..3, 0..1);
    }
    let submission = device.submit(QueueKind::Graphics, enc);
    device.wait(&submission).unwrap();
    depth
}

fn copy_bytes(width: u32, height: u32) -> u64 {
    let pitch = (width as u64 * 4).div_ceil(256) * 256;
    pitch * height as u64
}

struct Copies {
    pyramid: HiZPyramid,
    buffers: Vec<BufferRes>,
    physical: Vec<Buffer>,
}

use render_core::graph::BufferRes;

struct Runner<'a> {
    hiz: &'a HiZ,
    copies: &'a Copies,
}

impl PassRunner for Runner<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
        if owner.0 == 0 {
            return self.hiz.execute(owner.1, ctx);
        }
        let texture = ctx.texture(self.copies.pyramid.texture)?.clone();
        let mut destinations = Vec::new();
        for &res in &self.copies.buffers {
            destinations.push(ctx.buffer(res)?.clone());
        }
        let enc = ctx.encoder()?;
        for (mip, dst) in destinations.iter().enumerate() {
            enc.copy_texture_to_buffer(&texture, mip as u32, dst)?;
        }
        Ok(())
    }
}

/// Builds a pyramid through the real graph passes and reads every mip back tightly packed.
fn build_pyramid(
    device: &Device,
    width: u32,
    height: u32,
    texels: &[f32],
    depth_as_view: bool,
) -> Vec<Vec<f32>> {
    let depth = depth_texture(device, width, height, texels);
    let levels = mip_chain_len(width, height);
    let physical: Vec<Buffer> = (0..levels)
        .map(|mip| {
            let (w, h) = mip_size(width, height, mip);
            device
                .create_buffer(&BufferDesc {
                    label: "hiz mip readback",
                    size: copy_bytes(w, h),
                    usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                    pool: MemoryPool::BUFFERS,
                })
                .unwrap()
        })
        .collect();
    let mut shaders = ShaderLibrary::new();
    let mut hiz = HiZ::new(device, &mut shaders).unwrap();
    let mut graph = Graph::new(device, GraphDesc::default());
    let mut fg = graph.begin();
    let depth_res = fg.import_texture(&depth, Import::READ);
    let depth_input = if depth_as_view {
        HiZDepth::View(fg.view(depth_res, TextureViewDesc::mip(0)))
    } else {
        HiZDepth::Texture(depth_res)
    };
    let pyramid = HiZ::pyramid(&mut fg, 0, width, height).unwrap();
    hiz.declare_build(&mut fg, |p| PassOwner(0, p), depth_input, &pyramid)
        .unwrap();
    let mut copy_res = Vec::new();
    for buffer in &physical {
        copy_res.push(fg.import_buffer(buffer, Import::TARGET));
    }
    let mut copy_pass = fg
        .transfer_pass("hiz readback", PassOwner(1, 0))
        .texture(pyramid.texture, TextureAccess::CopySrc);
    for &res in &copy_res {
        copy_pass = copy_pass.buffer(res, BufferAccess::CopyDst);
    }
    copy_pass.finish().unwrap();
    let copies = Copies {
        pyramid,
        buffers: copy_res,
        physical,
    };
    let (submission, _) = fg
        .execute(&Runner {
            hiz: &hiz,
            copies: &copies,
        })
        .unwrap();
    if let Some(submission) = submission {
        device.wait(&submission).unwrap();
    }
    assert_eq!(device.take_errors(), Vec::<String>::new());
    let mut out = Vec::new();
    for (mip, buffer) in copies.physical.iter().enumerate() {
        let (w, h) = mip_size(width, height, mip as u32);
        let pitch = (w as usize * 4).div_ceil(256) * 256;
        let raw = device.read_buffer(buffer, 0, buffer.size()).unwrap();
        let mut mip = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            let row = &raw[y * pitch..y * pitch + w as usize * 4];
            mip.extend_from_slice(bytemuck::cast_slice(row));
        }
        out.push(mip);
    }
    out
}

struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f32(&mut self) -> f32 {
        // Keep away from exact 0/1 only to make every value an ordinary depth in (0, 1).
        0.001 + 0.998 * ((self.u64() >> 40) as f32 / (1u64 << 24) as f32)
    }
}

fn assert_bits_equal(width: u32, height: u32, got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len());
    for mip in 0..got.len() {
        let (w, h) = mip_size(width, height, mip as u32);
        assert_eq!(got[mip].len(), (w * h) as usize, "mip {mip} length");
        assert_eq!(got[mip].len(), want[mip].len(), "mip {mip} length");
        for (i, (&g, &e)) in got[mip].iter().zip(&want[mip]).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "mip {mip} texel {} ({}, {})",
                i,
                i as u32 % w,
                i as u32 / w
            );
        }
    }
}

#[test]
fn odd_sized_pyramid_matches_the_conservative_cpu_reduction() {
    let device = Device::new(&DeviceDesc {
        label: "cull hiz test".into(),
        ..Default::default()
    })
    .expect("a GPU");
    let (width, height) = (127, 113);
    let mut rng = Rng(17);
    let mut texels: Vec<f32> = (0..width * height).map(|_| rng.f32()).collect();
    // A sea of near depth with one far texel on the final odd row and column. If either odd
    // edge is dropped, this value never reaches the coarse mips; MAX reduction also drops it.
    for texel in &mut texels {
        *texel = 0.9;
    }
    texels[112 * 127 + 126] = 0.125;
    let got = build_pyramid(&device, width, height, &texels, false);
    let want = reference(width, height, &texels);
    assert_bits_equal(width, height, &got, &want);
    let last = got.last().unwrap();
    assert_eq!(last, &[0.125], "the far odd-edge texel must reach 1×1");
}

#[test]
fn randomized_odd_pyramid_matches_bit_for_bit() {
    let device = Device::new(&DeviceDesc {
        label: "cull hiz random test".into(),
        ..Default::default()
    })
    .expect("a GPU");
    let (width, height) = (127, 113);
    let mut rng = Rng(23);
    let texels: Vec<f32> = (0..width * height).map(|_| rng.f32()).collect();
    let got = build_pyramid(&device, width, height, &texels, true);
    let want = reference(width, height, &texels);
    assert_bits_equal(width, height, &got, &want);
}

#[test]
fn mismatched_depth_size_is_rejected_when_recording() {
    let device = Device::new(&DeviceDesc {
        label: "cull hiz mismatch test".into(),
        ..Default::default()
    })
    .expect("a GPU");
    let depth = depth_texture(&device, 32, 32, &vec![0.5; 32 * 32]);
    let mut shaders = ShaderLibrary::new();
    let mut hiz = HiZ::new(&device, &mut shaders).unwrap();
    let mut graph = Graph::new(&device, GraphDesc::default());
    let mut fg = graph.begin();
    let depth_res = fg.import_texture(&depth, Import::READ);
    let pyramid = HiZ::pyramid(&mut fg, 0, 64, 64).unwrap();
    hiz.declare_build(&mut fg, |p| PassOwner(0, p), depth_res, &pyramid)
        .unwrap();
    let copies = Copies {
        pyramid,
        buffers: Vec::new(),
        physical: Vec::new(),
    };
    let err = fg
        .execute(&Runner {
            hiz: &hiz,
            copies: &copies,
        })
        .err()
        .expect("a depth/pyramid size mismatch must fail recording");
    assert!(
        err.to_string()
            .contains("depth input is 32×32 but pyramid mip 0 is 64×64"),
        "{err}"
    );
}

#[test]
fn persistent_pyramid_validity_tracks_writes_and_resize() {
    let device = Device::new(&DeviceDesc {
        label: "cull hiz persistent test".into(),
        ..Default::default()
    })
    .expect("a GPU");
    let depth64 = depth_texture(&device, 64, 64, &vec![0.5; 64 * 64]);
    let depth65 = depth_texture(&device, 65, 64, &vec![0.5; 65 * 64]);
    let mut shaders = ShaderLibrary::new();
    let mut hiz = HiZ::new(&device, &mut shaders).unwrap();
    let mut graph = Graph::new(&device, GraphDesc::default());

    for (width, depth, want_valid) in [
        (64, &depth64, false),
        (64, &depth64, true),
        (65, &depth65, false),
    ] {
        let mut fg = graph.begin();
        let depth_res = fg.import_texture(depth, Import::READ);
        let pyramid = HiZ::pyramid(&mut fg, 0, width, 64).unwrap();
        assert_eq!(pyramid.valid, want_valid, "{width}×64 validity");
        hiz.declare_build(&mut fg, |p| PassOwner(0, p), depth_res, &pyramid)
            .unwrap();
        let copies = Copies {
            pyramid,
            buffers: Vec::new(),
            physical: Vec::new(),
        };
        let (submission, _) = fg
            .execute(&Runner {
                hiz: &hiz,
                copies: &copies,
            })
            .unwrap();
        if let Some(submission) = submission {
            device.wait(&submission).unwrap();
        }
    }
    assert_eq!(device.take_errors(), Vec::<String>::new());
}
