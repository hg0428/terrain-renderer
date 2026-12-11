//! A steady `Renderer::render` frame allocates nothing in render-core's own code (decision
//! 0005). Its own process: the counting allocator is global.
//!
//! The baseline is the same passes through `graph::Graph` directly, with the same imports, the
//! same frames-in-flight waiting, the same upload of view constants through `gpu`'s staging
//! belt (the renderer's own pass), and a runner that otherwise does nothing. Raw `gpu` encoder calls would
//! leave out the graph's own per-frame cost, which render-core cannot avoid and which the graph's
//! own allocation test already bounds; comparing against the graph isolates what render-core
//! itself adds (updates, spaces, view information, `prepare`/`build` contexts, reports).

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use determinism::{Seed, SimTime};
use glam::{DQuat, DVec3};
use gpu::{Buffer, BufferDesc, BufferUsage, Device, DeviceDesc, Format, MemoryPool, Submission, Texture, TextureDesc, TextureUsage};
use graph::{Attach, BufferAccess, FrameGraph, Graph, GraphDesc, Import, PassContext, PassError, PassOwner, PassRunner};
use precision::Pose;
use render_core::*;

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
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if ON.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(l) }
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

const WARMUP: u32 = 20;
const FRAMES: u32 = 100;

/// Allocations per frame, as the least of three rounds: wgpu's Metal backend occasionally
/// allocates on another thread (a few allocations in a hundred frames), in the baseline as much
/// as in render-core; a steady frame's own allocations repeat in every round.
fn measure(mut f: impl FnMut()) -> f64 {
    for _ in 0..WARMUP {
        f(); // compile and cache the graph, fill pools and the frames-in-flight queue
    }
    let mut least = f64::MAX;
    for _ in 0..3 {
        COUNT.store(0, Ordering::Relaxed);
        ON.store(true, Ordering::Relaxed);
        for _ in 0..FRAMES {
            f();
        }
        ON.store(false, Ordering::Relaxed);
        least = least.min(COUNT.load(Ordering::Relaxed) as f64 / FRAMES as f64);
    }
    least
}

/// One clear pass per view; `execute` does nothing.
struct Clear;

impl RenderFeature for Clear {
    fn name(&self) -> &'static str {
        "clear"
    }
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError> {
        ctx.build_in(&[Phase::Output]);
        Ok(())
    }
    fn prepare(&mut self, _: &mut PrepareContext) -> Result<(), FeatureError> {
        Ok(())
    }
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError> {
        for (i, &t) in ctx.targets.iter().enumerate() {
            graph.render_pass("clear", ctx.owner(i as u32)).color(t, Attach::Clear([0.0; 4])).finish()?;
        }
        Ok(())
    }
    fn execute(&self, _: u32, _: &mut PassContext) -> Result<(), FeatureError> {
        Ok(())
    }
}

/// Uploads `views` view entries and the frame constants for owner 1, as render-core's own
/// pass does; nothing for other passes.
struct Upload<'a> {
    views: &'a Buffer,
    frame: &'a Buffer,
    data: &'a [GpuView],
}
impl PassRunner for Upload<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> Result<(), PassError> {
        if owner.0 == 1 {
            let enc = ctx.encoder()?;
            enc.upload(self.views, 0, bytemuck::cast_slice(self.data))?;
            enc.upload(self.frame, 0, bytemuck::bytes_of(&GpuFrame { seed: [0; 4], time: [0.0; 4] }))?;
        }
        Ok(())
    }
}

fn texture(device: &Device, name: &str, size: u32) -> Texture {
    device.create_texture(&TextureDesc::d2(name, size, size, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap()
}

/// `views` views drawn into `targets` (one texture shared by all of them, or one each).
/// Returns (render-core, graph-direct) allocations per frame.
fn compare(device: &Device, label: &str, targets: &[Texture], views: usize) -> (f64, f64) {
    let shared = targets.len() == 1;
    let tex = |i: usize| if shared { &targets[0] } else { &targets[i] };

    // Through the renderer.
    let mut renderer = Renderer::new(device, RendererDesc::default()).unwrap();
    renderer.add_feature(Clear).unwrap();
    let q = renderer.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let camera = Camera {
        placement: Placement { space: world, position: DVec3::new(0.0, 0.0, 5.0), rotation: DQuat::IDENTITY },
        projection: Projection::Perspective { fov_y: 1.0, near: 0.1 },
        ev100: 0.0,
    };
    let ids: Vec<ViewId> = (0..views).map(|_| q.create_view()).collect();
    let size = targets[0].size().0;
    let quarter = |i: usize| {
        let (w, h) = (size / 2, size / 2);
        shared.then_some(Viewport { x: (i as u32 % 2) * w, y: (i as u32 / 2) * h, width: w, height: h })
    };
    let descs: Vec<ViewDesc> = (0..views).map(|i| ViewDesc { view: ids[i], camera, target: Target::Texture(tex(i)), viewport: quarter(i), layers: !0 }).collect();
    let mut n = 0u64;
    let through_renderer = measure(|| {
        n += 1;
        let report = renderer.render(&FrameDesc { time: SimTime(n as f64), seed: Seed(1), views: &descs }).unwrap();
        assert_eq!((report.views as usize, report.passes as usize), (views, views + 1), "a clear per view, and the view upload");
    });
    renderer.wait_idle().unwrap();
    assert!(renderer.take_gpu_errors().is_empty());

    // The same passes through the graph, waiting on the same frames in flight.
    let mut graph = Graph::new(device, GraphDesc::default());
    let mut in_flight: VecDeque<Submission> = VecDeque::with_capacity(4);
    let buffer = |size: usize, usage| device.create_buffer(&BufferDesc { label: "baseline", size: size as u64, usage, pool: MemoryPool::BUFFERS }).unwrap();
    let view_buffer = buffer(views * std::mem::size_of::<GpuView>(), BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let frame_buffer = buffer(std::mem::size_of::<GpuFrame>(), BufferUsage::UNIFORM | BufferUsage::COPY_DST);
    let data = vec![bytemuck::Zeroable::zeroed(); views];
    let upload = Upload { views: &view_buffer, frame: &frame_buffer, data: &data };
    let direct = measure(|| {
        while in_flight.len() >= 2 {
            if let Some(sub) = in_flight.pop_front() {
                device.wait(&sub).unwrap();
            }
        }
        let mut fg = graph.begin();
        let (v, f) = (fg.import_buffer(&view_buffer, Import::READ_WRITE), fg.import_buffer(&frame_buffer, Import::READ_WRITE));
        fg.transfer_pass("views", PassOwner(1, 0)).buffer(v, BufferAccess::CopyDst).buffer(f, BufferAccess::CopyDst).side_effects().finish().unwrap();
        let mut imported = [None; 4];
        for i in 0..views {
            let slot = if shared { 0 } else { i };
            let res = *imported[slot].get_or_insert_with(|| fg.import_texture(tex(i), Import::TARGET));
            fg.render_pass("clear", PassOwner(0, i as u32)).color(res, Attach::Clear([0.0; 4])).finish().unwrap();
        }
        let (sub, _) = fg.execute(&upload).unwrap();
        if let Some(sub) = sub {
            in_flight.push_back(sub);
        }
    });
    for sub in in_flight {
        device.wait(&sub).unwrap();
    }
    println!("{label}: render-core {through_renderer:.2}, graph-direct {direct:.2} allocations per frame");
    (through_renderer, direct)
}

#[test]
fn a_steady_render_frame_allocates_nothing_beyond_the_graph() {
    let device = match Device::new(&DeviceDesc { label: "render-core alloc".into(), ..Default::default() }) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SKIPPED: no suitable GPU adapter ({e})");
            println!("SKIPPED: no suitable GPU adapter ({e})");
            return;
        }
    };
    let one = [texture(&device, "one", 64)];
    let shared = [texture(&device, "atlas", 64)];
    let distinct = [texture(&device, "a", 32), texture(&device, "b", 32), texture(&device, "c", 32), texture(&device, "d", 32)];

    let results = [
        ("1 view", compare(&device, "1 view", &one, 1)),
        ("4 views, one shared target", compare(&device, "4 views, one shared target", &shared, 4)),
        ("4 views, 4 targets", compare(&device, "4 views, 4 targets", &distinct, 4)),
    ];
    for (label, (renderer, direct)) in results {
        assert!(renderer <= direct + 0.05, "render-core adds allocations ({label}): {renderer:.2} vs {direct:.2}");
    }
}
