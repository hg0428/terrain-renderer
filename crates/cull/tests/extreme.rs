//! The F6 proof (decision 0012 §7): 100,000 items in 50 frames, 16 camera views and 4 shadow
//! cascades each (80 cull views), 200 batches. The GPU's lists must contain the f64-exact
//! visible set of every cull view; extras may only be items within the stated inflation of a
//! plane, and 2,000 items are placed in a band 10⁻⁹–10⁻⁴ |c| either side of a plane to
//! exercise exactly that.
//! Deterministic mode must give identical, slot-ordered lists run after run.

use std::collections::HashSet;
use std::time::Instant;

use cull::{Batch, CullFrame, CullItem, CullOutput, CullView, Culler, FrameEntry, ITEM_CASTS_SHADOWS, PASSES};
use glam::{DMat4, DQuat, DVec3, DVec4, Mat4, Vec3, Vec4};
use render_core::gpu::*;
use render_core::graph::{BufferAccess, Graph, GraphDesc, Import, PassContext, PassError, PassOwner, PassRunner};
use render_core::precision::{FrameView, GpuPos, Pose};
use render_core::{Mode, ShaderLibrary};

const ITEMS: usize = 100_000;
const BAND: usize = 2_000;
const FRAMES: usize = 50;
const CAMERAS: usize = 16;
const CASCADES: usize = 4;
const BATCHES: usize = 200;

/// splitmix64: a reproducible stream without a dependency.
struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f64()
    }
    fn vec(&mut self, s: f64) -> DVec3 {
        DVec3::new(self.range(-s, s), self.range(-s, s), self.range(-s, s))
    }
    fn quat(&mut self) -> DQuat {
        // Uniform rotation (Shoemake).
        let (u1, u2, u3) = (self.f64(), self.f64() * std::f64::consts::TAU, self.f64() * std::f64::consts::TAU);
        let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
        DQuat::from_xyzw(a * u2.sin(), a * u2.cos(), b * u3.sin(), b * u3.cos())
    }
}

struct Scene {
    poses: Vec<Pose>,
    cameras: Vec<(DVec3, DQuat)>,
    views: Vec<CullView>,
    frames: Vec<FrameEntry>,
    items: Vec<CullItem>,
    batches: Vec<Batch>,
    /// Per (camera, frame): valid.
    valid: Vec<bool>,
}

/// f64 planes of an f32 clip matrix, unnormalized (the sign test needs no normalization).
fn planes_f64(clip: &[[f32; 4]; 4]) -> Vec<DVec4> {
    let m = DMat4::from_cols_array_2d(&clip.map(|c| c.map(f64::from)));
    let row = |i: usize| DVec4::new(m.x_axis[i], m.y_axis[i], m.z_axis[i], m.w_axis[i]);
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2, r2]
        .into_iter()
        .filter(|p| p.truncate().length() > 1e-12 * p.w.abs().max(1.0))
        .map(|p| p / p.truncate().length())
        .collect()
}

impl Scene {
    fn new(seed: u64) -> Scene {
        let mut rng = Rng(seed);
        let poses: Vec<Pose> = (0..FRAMES).map(|_| Pose::new(rng.vec(1e5), rng.quat())).collect();
        // Cameras inside the item clouds, so plenty is visible.
        let cameras: Vec<(DVec3, DQuat)> = (0..CAMERAS)
            .map(|_| {
                let f = &poses[(rng.u64() % FRAMES as u64) as usize];
                (f.to_world(rng.vec(2500.0)), rng.quat())
            })
            .collect();
        let mut views = Vec::new();
        for (v, (_, rot)) in cameras.iter().enumerate() {
            let proj = render_core::reversed_infinite_perspective(1.0, 1.6, 0.1);
            let clip = proj * Mat4::from_quat(rot.inverse().as_quat());
            views.push(CullView::camera(v as u32, clip));
        }
        for (v, camera) in cameras.iter().enumerate() {
            let toward = rng.vec(1.0).normalize().as_vec3();
            for c in 0..CASCADES {
                let half = 50.0 * 4f32.powi(c as i32);
                let centre = camera.1.as_quat() * Vec3::new(0.0, 0.0, -half);
                // The light looks down its −z (toward −toward); the box starts 4·half before the centre.
                let z = toward;
                let x = (if z.z.abs() < 0.9 { Vec3::Z } else { Vec3::X }).cross(z).normalize();
                let y = z.cross(x);
                let eye = centre + toward * 4.0 * half;
                let light_view = Mat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), Vec4::W).transpose() * Mat4::from_translation(-eye);
                let d = 8.0 * half;
                let proj = Mat4::from_cols(Vec4::new(1.0 / half, 0.0, 0.0, 0.0), Vec4::new(0.0, 1.0 / half, 0.0, 0.0), Vec4::new(0.0, 0.0, 1.0 / d, 0.0), Vec4::new(0.0, 0.0, 1.0, 1.0));
                views.push(CullView::shadow(v as u32, proj * light_view));
            }
        }
        // Frames 48 and 49 are in another world for even cameras.
        let valid: Vec<bool> = (0..CAMERAS * FRAMES).map(|i| !((i / FRAMES).is_multiple_of(2) && i % FRAMES >= 48)).collect();
        let frames: Vec<FrameEntry> = (0..CAMERAS * FRAMES)
            .map(|i| {
                let (cam, f) = (i / FRAMES, i % FRAMES);
                let fv = FrameView::new(cameras[cam].0, &poses[f]).unwrap();
                FrameEntry::new(valid[i].then_some(fv), None)
            })
            .collect();
        let mut counts = vec![0u32; BATCHES];
        let mut items = Vec::with_capacity(ITEMS + BAND);
        let mut push = |items: &mut Vec<CullItem>, frame: usize, local: DVec3, radius: f32, flags: u32, rng: &mut Rng| {
            let batch = (rng.u64() % BATCHES as u64) as usize;
            let slot = counts[batch];
            counts[batch] += 1;
            items.push(CullItem { center: GpuPos::from_f64(local).unwrap(), radius, frame: frame as u32, batch: batch as u32, payload: items.len() as u32, flags, slot });
        };
        for _ in 0..ITEMS {
            let frame = (rng.u64() % FRAMES as u64) as usize;
            let flags = if rng.f64() < 0.7 { ITEM_CASTS_SHADOWS } else { 0 };
            let (local, radius) = (rng.vec(3000.0), rng.range(0.5, 20.0) as f32);
            push(&mut items, frame, local, radius, flags, &mut rng);
        }
        // The band: spheres whose signed distance to a side plane of a camera view is −r ± 1e-4·|c|.
        for _ in 0..BAND {
            let v = (rng.u64() % CAMERAS as u64) as usize;
            let planes = planes_f64(&views[v].clip_from_render);
            let k = (rng.u64() % 4) as usize;
            let (cam, rot) = cameras[v];
            let dir = rot * DVec3::new(rng.range(-0.5, 0.5), rng.range(-0.4, 0.4), -1.0).normalize();
            let mut c = dir * rng.range(5.0, 2000.0);
            let p = planes[k];
            let radius = rng.range(0.5, 10.0);
            // Log-uniform from 1e-9 to 1e-4 of |c|, either side: down at the f32 rounding scale.
            let sign = if rng.f64() < 0.5 { -1.0 } else { 1.0 };
            let s = sign * 10f64.powf(rng.range(-9.0, -4.0)) * c.length();
            c -= p.truncate() * (p.truncate().dot(c) + p.w + radius - s);
            // Render space → frame-local: render axes are world axes, the camera at the origin.
            let frame = (rng.u64() % 48) as usize; // valid for every camera
            let local = poses[frame].to_local(cam + c);
            push(&mut items, frame, local, radius as f32, ITEM_CASTS_SHADOWS, &mut rng);
        }
        let batches = counts.iter().enumerate().map(|(i, &c)| Batch { index_count: 36 + i as u32, first_index: 3 * i as u32, base_vertex: i as i32, capacity: c, ..Default::default() }).collect();
        Scene { poses, cameras, views, frames, items, batches, valid }
    }

    /// The f64-exact visible set of cull view `vi`, and for an item outside it, how close
    /// (relative) it came to being inside.
    fn exact(&self, vi: usize) -> (HashSet<u32>, Vec<f64>) {
        let v = &self.views[vi];
        let planes = planes_f64(&v.clip_from_render);
        let cam = v.view as usize;
        let mut inside = HashSet::new();
        let mut closeness = vec![f64::INFINITY; self.items.len()];
        for (i, item) in self.items.iter().enumerate() {
            if v.flags & cull::VIEW_SHADOW != 0 && item.flags & ITEM_CASTS_SHADOWS == 0 {
                continue;
            }
            if !self.valid[cam * FRAMES + item.frame as usize] {
                continue;
            }
            // The renderer's camera is the GpuPos of FrameView::new; subtract exactly in f64.
            let fv = FrameView::new(self.cameras[cam].0, &self.poses[item.frame as usize]).unwrap();
            let rel = item.center.relative_to_f64(fv.origin());
            let c = self.poses[item.frame as usize].rotation * rel;
            let r = item.radius as f64;
            let worst = planes.iter().map(|p| (p.truncate().dot(c) + p.w + r) / (c.length() + p.w.abs()).max(1e-9)).fold(f64::INFINITY, f64::min);
            if worst >= 0.0 {
                inside.insert(item.payload);
            } else {
                closeness[i] = -worst;
            }
        }
        (inside, closeness)
    }
}

struct Readback {
    args: Buffer,
    visible: Buffer,
}

struct Runner<'a> {
    culler: &'a Culler,
    out: CullOutput,
    readback: &'a Readback,
}

impl PassRunner for Runner<'_> {
    fn run(&self, owner: PassOwner, ctx: &mut PassContext) -> std::result::Result<(), PassError> {
        if owner.0 == 0 {
            return self.culler.execute(owner.1, ctx);
        }
        let args = ctx.buffer(self.out.args)?.clone();
        let visible = ctx.buffer(self.out.visible)?.clone();
        let enc = ctx.encoder()?;
        enc.copy_buffer(&args, 0, &self.readback.args, 0, args.size().min(self.readback.args.size()));
        enc.copy_buffer(&visible, 0, &self.readback.visible, 0, visible.size().min(self.readback.visible.size()));
        Ok(())
    }
}

/// Runs one frame of culling; returns (per draw: its arguments, per cull view: its lists).
fn run(device: &Device, scene: &Scene, mode: Mode, first_instance: bool) -> (Vec<[u32; 5]>, Vec<u32>, CullOutput, f64) {
    let mut shaders = ShaderLibrary::new();
    let mut culler = Culler::new(device, &mut shaders, mode).unwrap();
    culler.set_first_instance(first_instance).unwrap();
    let items = device
        .create_buffer(&BufferDesc { label: "items", size: (scene.items.len() * 48) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_DST, pool: MemoryPool::BUFFERS })
        .unwrap();
    device.write_buffer(&items, 0, bytemuck::cast_slice(&scene.items));
    let total: u64 = scene.batches.iter().map(|b| b.capacity as u64).sum();
    let readback = Readback {
        args: device.create_buffer(&BufferDesc { label: "args readback", size: (scene.views.len() * BATCHES * 20) as u64, usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap(),
        visible: device.create_buffer(&BufferDesc { label: "visible readback", size: scene.views.len() as u64 * total * 4, usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap(),
    };
    let mut graph = Graph::new(device, GraphDesc::default());
    let mut seconds = 0.0;
    let mut result = None;
    // Two frames: the second measures a warm run.
    for _ in 0..2 {
        let mut fg = graph.begin();
        let items_res = fg.import_buffer(&items, Import::READ);
        let frame = CullFrame { items: items_res, item_count: scene.items.len() as u32, views: &scene.views, frames: &scene.frames, frame_count: FRAMES as u32, batches: &scene.batches };
        let out = culler.build(&mut fg, |p| PassOwner(0, p), &frame).unwrap();
        let ra = fg.import_buffer(&readback.args, Import::READ_WRITE);
        let rv = fg.import_buffer(&readback.visible, Import::READ_WRITE);
        fg.transfer_pass("readback", PassOwner(1, 0)).buffer(out.args, BufferAccess::CopySrc).buffer(out.visible, BufferAccess::CopySrc).buffer(ra, BufferAccess::CopyDst).buffer(rv, BufferAccess::CopyDst).finish().unwrap();
        let start = Instant::now();
        let (sub, _) = fg.execute(&Runner { culler: &culler, out, readback: &readback }).unwrap();
        device.wait(sub.as_ref().unwrap()).unwrap();
        seconds = start.elapsed().as_secs_f64();
        result = Some(out);
    }
    assert!(device.take_errors().is_empty());
    let _ = PASSES;
    let args: Vec<[u32; 5]> = bytemuck::cast_slice(&device.read_buffer(&readback.args, 0, readback.args.size()).unwrap()).to_vec();
    let visible: Vec<u32> = bytemuck::cast_slice(&device.read_buffer(&readback.visible, 0, readback.visible.size()).unwrap()).to_vec();
    (args, visible, result.unwrap(), seconds)
}

fn device() -> Device {
    Device::new(&DeviceDesc { label: "cull extreme".into(), ..Default::default() }).expect("a GPU")
}

#[test]
fn every_exactly_visible_item_is_drawn_in_every_view() {
    let device = device();
    let scene = Scene::new(7);
    let (args, visible, out, seconds) = run(&device, &scene, Mode::Realtime, true);
    let bases: Vec<u32> = scene.batches.iter().scan(0, |acc, b| {
        let base = *acc;
        *acc += b.capacity;
        Some(base)
    }).collect();
    let mut drawn_total = 0usize;
    let mut drawn_shadow = 0usize;
    let mut extras = 0usize;
    let mut worst_extra = 0.0f64;
    let mut band_kept = 0usize;
    for vi in 0..scene.views.len() {
        let (exact, closeness) = scene.exact(vi);
        let mut drawn = HashSet::new();
        for (b, batch) in scene.batches.iter().enumerate() {
            let a = args[vi * BATCHES + b];
            // The templates came through.
            assert_eq!([a[0], a[2], a[3] as i32 as u32, a[4]], [batch.index_count, batch.first_index, batch.base_vertex as u32, vi as u32 * out.total + bases[b]]);
            assert!(a[1] <= batch.capacity, "view {vi} batch {b}: {} > capacity {}", a[1], batch.capacity);
            let start = (vi as u32 * out.total + bases[b]) as usize;
            for &payload in &visible[start..start + a[1] as usize] {
                assert_eq!(scene.items[payload as usize].batch, b as u32, "payload {payload} in the wrong batch's list");
                assert!(drawn.insert(payload), "payload {payload} twice in view {vi}");
            }
        }
        let missing: Vec<_> = exact.difference(&drawn).collect();
        assert!(missing.is_empty(), "view {vi}: {} exactly visible items not drawn, e.g. {:?}", missing.len(), &missing[..missing.len().min(5)]);
        for &p in drawn.difference(&exact) {
            extras += 1;
            worst_extra = worst_extra.max(closeness[p as usize]);
            if p as usize >= ITEMS {
                band_kept += 1;
            }
        }
        drawn_total += drawn.len();
        if vi >= CAMERAS {
            drawn_shadow += drawn.len();
        }
    }
    eprintln!(
        "{} items × {} cull views: {drawn_total} drawn ({drawn_shadow} in shadow views); {extras} extra (worst {worst_extra:.2e} of |c| + |d| outside), {band_kept} of them band items; execute + wait {:.2} ms (wall clock, warm)",
        scene.items.len(),
        scene.views.len(),
        seconds * 1e3
    );
    // Extras only within the inflation: 4 ULPs of |c| plus 4 of |d|, with margin for the f32
    // rotation of the frame axes.
    assert!(worst_extra < 2e-6, "an extra item was {worst_extra:e} outside");
    assert!(drawn_total > 100_000, "the scene should show a lot: {drawn_total}");
    assert!(drawn_shadow > 10_000 && drawn_total - drawn_shadow > 10_000, "both kinds of view should see items: {drawn_shadow} of {drawn_total} in shadow views");
}

#[test]
fn deterministic_mode_gives_the_same_lists_in_slot_order() {
    let device = device();
    let scene = Scene::new(11);
    let (args_a, visible_a, out, _) = run(&device, &scene, Mode::Deterministic, true);
    let (args_b, visible_b, _, _) = run(&device, &scene, Mode::Deterministic, true);
    let (args_r, _, _, _) = run(&device, &scene, Mode::Realtime, true);
    let mut lists = 0;
    for vi in 0..scene.views.len() {
        let mut base = 0;
        for (b, batch) in scene.batches.iter().enumerate() {
            let (a, bb, r) = (args_a[vi * BATCHES + b], args_b[vi * BATCHES + b], args_r[vi * BATCHES + b]);
            assert_eq!(a, bb);
            assert_eq!(a[1], r[1], "deterministic and realtime counts agree (view {vi}, batch {b})");
            let start = (vi as u32 * out.total + base) as usize;
            let list = &visible_a[start..start + a[1] as usize];
            assert_eq!(list, &visible_b[start..start + a[1] as usize]);
            let slots: Vec<u32> = list.iter().map(|&p| scene.items[p as usize].slot).collect();
            assert!(slots.windows(2).all(|w| w[0] < w[1]), "view {vi} batch {b} not in slot order");
            base += batch.capacity;
            lists += 1;
        }
    }
    eprintln!("{lists} deterministic lists identical across runs and in slot order");
}

#[test]
fn without_first_instance_the_draws_start_at_zero_and_count_the_same() {
    let device = device();
    let scene = Scene::new(13);
    let (with, visible_with, out, _) = run(&device, &scene, Mode::Deterministic, true);
    let (without, visible_without, _, _) = run(&device, &scene, Mode::Deterministic, false);
    for (a, b) in with.iter().zip(&without) {
        assert_eq!(b[4], 0, "the fallback's first_instance is 0");
        assert_eq!([a[0], a[1], a[2], a[3]], [b[0], b[1], b[2], b[3]]);
    }
    // The lists are where `list_start` (= the first_instance path's first_instance) says.
    for vi in 0..scene.views.len() {
        for b in 0..BATCHES {
            let a = with[vi * BATCHES + b];
            let start = a[4] as usize;
            assert_eq!(start as u32 / out.total, vi as u32);
            assert_eq!(&visible_with[start..start + a[1] as usize], &visible_without[start..start + a[1] as usize]);
        }
    }
}
