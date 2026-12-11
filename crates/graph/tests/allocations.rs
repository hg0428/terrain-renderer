//! A steady frame through the graph allocates no more than the same passes recorded directly
//! with `gpu` (decision 0006 §7). Its own process: the counting allocator is global.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gpu::*;
use graph::*;

struct Counting;
static COUNT: AtomicU64 = AtomicU64::new(0);
static ON: AtomicBool = AtomicBool::new(false);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if ON.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if ON.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn measure(frames: u32, mut f: impl FnMut()) -> f64 {
    for _ in 0..20 {
        f(); // warm up: pools, caches, wgpu's own growth
    }
    COUNT.store(0, Ordering::Relaxed);
    ON.store(true, Ordering::Relaxed);
    for _ in 0..frames {
        f();
    }
    ON.store(false, Ordering::Relaxed);
    COUNT.load(Ordering::Relaxed) as f64 / frames as f64
}

struct ResolvePostBinding<'a> {
    layout: &'a BindingLayout,
    source: TextureRes,
}

impl PassRunner for ResolvePostBinding<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
        if owner.1 == 2 {
            ctx.binding_set(self.layout, [PassBinding::SampledTexture(self.source)])?;
        }
        Ok(())
    }
}

#[test]
fn a_steady_graph_frame_allocates_no_more_than_direct_recording() {
    let device = Device::new(&DeviceDesc { label: "alloc".into(), ..Default::default() }).unwrap();
    let out = device.create_texture(&TextureDesc::d2("out", 64, 64, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    let mid = device.create_texture(&TextureDesc::d2("mid", 64, 64, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    let depth = device.create_texture(&TextureDesc::d2("depth", 64, 64, Format::Depth32Float, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
    let post = device.create_binding_layout(&BindingLayoutDesc {
        label: "post source",
        entries: &[BindingKind::Texture { sample: SampleKind::Float { filterable: false }, dimension: TextureDimension::D2 }],
    }).unwrap();

    // Three passes: depth prepass, colour into a transient, colour into the output.
    let mut graph = Graph::new(&device, GraphDesc::default());
    let through_graph = measure(200, || {
        let mut fg = graph.begin();
        let d = fg.create_texture(TextureInfo::d2("depth", 64, 64, Format::Depth32Float));
        let m = fg.create_texture(TextureInfo::d2("mid", 64, 64, Format::Rgba8Unorm));
        let o = fg.import_texture(&out, Import::TARGET);
        fg.render_pass("prepass", PassOwner(0, 0)).depth(d, Attach::Clear(0.0)).finish().unwrap();
        fg.render_pass("main", PassOwner(0, 1)).depth(d, Attach::Keep).color(m, Attach::Clear([0.0; 4])).finish().unwrap();
        fg.render_pass("post", PassOwner(0, 2)).texture(m, TextureAccess::Sampled).color(o, Attach::Clear([0.0; 4])).finish().unwrap();
        let (sub, stats) = fg.execute(&ResolvePostBinding { layout: &post, source: m }).unwrap();
        assert!(stats.cached || stats.frame <= 1);
        device.wait(&sub.unwrap()).unwrap();
    });

    let direct = measure(200, || {
        let mut enc = device.encoder("direct");
        drop(enc.render_pass(&RenderPassDesc {
            label: "prepass",
            color: &[],
            depth: Some(DepthAttachment { view: depth.view(), load: Load::Clear(0.0), store: true }),
            timed: false,
        }));
        drop(enc.render_pass(&RenderPassDesc {
            label: "main",
            color: &[ColorAttachment { view: mid.view(), load: Load::Clear([0.0; 4]), store: true }],
            depth: Some(DepthAttachment { view: depth.view(), load: Load::Load, store: false }),
            timed: false,
        }));
        drop(enc.render_pass(&RenderPassDesc {
            label: "post",
            color: &[ColorAttachment { view: out.view(), load: Load::Clear([0.0; 4]), store: true }],
            depth: None,
            timed: false,
        }));
        let sub = device.submit(QueueKind::Graphics, enc);
        device.wait(&sub).unwrap();
    });
    println!("allocations per frame: graph {through_graph:.2}, direct {direct:.2}");
    assert!(through_graph <= direct + 0.05, "the graph adds allocations: {through_graph:.2} vs {direct:.2}");

    // Views: a 4-mip chain rendered one mip per pass, each pass binding the mip before it
    // through a view. The graph's view cache and binding cache must make this allocation-free
    // beyond what recording the same passes with views made up front costs.
    const MIPS: u32 = 4;
    let chain = device
        .create_texture(&TextureDesc {
            label: "chain",
            width: 64,
            height: 64,
            depth_or_layers: 1,
            mip_levels: MIPS,
            dimension: TextureDimension::D2,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
            pool: MemoryPool::TARGETS,
        })
        .unwrap();
    let source = device.create_binding_layout(&BindingLayoutDesc {
        label: "previous mip",
        entries: &[BindingKind::Texture { sample: SampleKind::Float { filterable: true }, dimension: TextureDimension::D2 }],
    }).unwrap();
    struct ChainBindings<'a> {
        layout: &'a BindingLayout,
        views: [TextureViewRes; MIPS as usize],
    }
    impl PassRunner for ChainBindings<'_> {
        fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
            if owner.1 > 0 {
                ctx.binding_set(self.layout, [PassBinding::SampledView(self.views[owner.1 as usize - 1])])?;
            }
            Ok(())
        }
    }
    let mut graph = Graph::new(&device, GraphDesc::default());
    let through_graph = measure(200, || {
        let mut fg = graph.begin();
        let t = fg.import_texture(&chain, Import::READ_WRITE);
        let views: [TextureViewRes; MIPS as usize] = std::array::from_fn(|m| fg.view(t, TextureViewDesc::mip(m as u32)));
        fg.render_pass("mip 0", PassOwner(0, 0)).color_view(views[0], Attach::Clear([0.0; 4])).finish().unwrap();
        for m in 1..MIPS as usize {
            fg.render_pass("mip", PassOwner(0, m as u32)).sample_view(views[m - 1]).color_view(views[m], Attach::Clear([0.0; 4])).finish().unwrap();
        }
        let (sub, stats) = fg.execute(&ChainBindings { layout: &source, views }).unwrap();
        assert!(stats.cached || stats.frame <= 1);
        device.wait(&sub.unwrap()).unwrap();
    });
    let views: Vec<TextureView> = (0..MIPS).map(|m| chain.create_view(&TextureViewDesc::mip(m)).unwrap()).collect();
    let direct = measure(200, || {
        let mut enc = device.encoder("direct");
        for v in &views {
            drop(enc.render_pass(&RenderPassDesc {
                label: "mip",
                color: &[ColorAttachment { view: v, load: Load::Clear([0.0; 4]), store: true }],
                depth: None,
                timed: false,
            }));
        }
        let sub = device.submit(QueueKind::Graphics, enc);
        device.wait(&sub).unwrap();
    });
    println!("allocations per frame with views: graph {through_graph:.2}, direct {direct:.2}");
    assert!(through_graph <= direct + 0.05, "views through the graph add allocations: {through_graph:.2} vs {direct:.2}");
}
