//! Local-light froxel lists (`lighting::cluster`) against the full loop over every local light.
//! A 40 m plane seen from eye height, tilted 20° down, so depth spans many slices and the lights
//! (all three kinds, explicit ranges that each reach only part of the screen) fall in some
//! froxels and not others. The same frame is drawn with the lists and with `light_terms::CLUSTERS`
//! hidden; `cluster_stats` says how selective the lists were, so equality is not vacuous.

use glam::{DQuat, DVec3, Vec3};
use lighting::{ClusterSettings, Intensity, Lighting, Luminance, RectLight, SphereLight, SpotLight, light_terms};
use material::{Materials, OpenPbr};
use mesh::{MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::precision::Pose;
use render_core::*;

mod common;
use common::Capture;

const EV100: f32 = 12.0;

struct Rig {
    device: Device,
    renderer: Renderer,
    target: Texture,
    capture: FeatureId<Capture>,
    lighting: FeatureId<Lighting>,
    view: ViewId,
    camera: Camera,
    world: SpaceId,
}

fn rig(size: (u32, u32)) -> Rig {
    let device = Device::new(&DeviceDesc { label: "clusters".into(), ..Default::default() }).expect("a GPU");
    let mut renderer = Renderer::new(&device, RendererDesc::default()).unwrap();
    let out = device.create_buffer(&BufferDesc { label: "capture", size: (size.0 * size.1 * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let materials = renderer.add_feature(Materials::new()).unwrap();
    let lighting = renderer.add_feature(Lighting::new()).unwrap();
    let meshes = renderer.add_feature(Meshes::new()).unwrap();
    let capture = renderer.add_feature(Capture::new(out, size)).unwrap();
    renderer.add_feature(post::Tonemap::new(&[Format::Rgba8Unorm], post::Display::default())).unwrap();
    let q = renderer.queue();
    let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
    let view = q.create_view();
    let m = renderer.feature(materials).unwrap().queue().create(OpenPbr { base_color: Vec3::splat(0.5), specular_roughness: 0.4, ..Default::default() });
    let gq = renderer.feature(meshes).unwrap().queue();
    let plane = gq.create_mesh(MeshData::plane(80.0, 16));
    let at = |p: DVec3| Placement { space: world, position: p, rotation: DQuat::IDENTITY };
    gq.create_instance(MeshInstance { mesh: plane, material: m, placement: at(DVec3::ZERO), scale: Vec3::ONE, cast_shadows: false });
    let target = device.create_texture(&TextureDesc::d2("target", size.0, size.1, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS)).unwrap();
    // Looking along +y, 20° down: rotating the camera's −z about x by 70° gives (0, sin 70°, −cos 70°).
    let placement = Placement { space: world, position: DVec3::new(0.0, -10.0, 1.7), rotation: DQuat::from_rotation_x(70f64.to_radians()) };
    let camera = Camera { placement, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: EV100 };
    Rig { device, renderer, target, capture, lighting, view, camera, world }
}

impl Rig {
    fn frame(&mut self) {
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        self.renderer.render(&FrameDesc { time: SimTime(0.0), seed: Seed(1), views: &views }).unwrap();
        let errors = self.renderer.feature_mut(self.lighting).unwrap().take_errors();
        assert!(errors.is_empty(), "lighting: {errors:?}");
        assert!(self.device.take_errors().is_empty());
    }

    /// The captured HDR colour of one frame, as the f32 bit patterns.
    fn image(&mut self) -> Vec<[u32; 4]> {
        self.frame();
        let out = &self.renderer.feature(self.capture).unwrap().out;
        bytemuck::cast_slice::<u8, [u32; 4]>(&self.device.read_buffer(out, 0, out.size()).unwrap()).to_vec()
    }

    fn stats(&self) -> lighting::ClusterStats {
        self.renderer.feature(self.lighting).unwrap().cluster_stats(&self.device).unwrap()[0]
    }

    fn lighting(&mut self) -> &mut Lighting {
        self.renderer.feature_mut(self.lighting).unwrap()
    }

    /// `count` lights spread deterministically over the visible plane, kinds cycling sphere, spot,
    /// rectangle, each with a range of `range` metres.
    fn scatter(&self, count: u32, range: f64) {
        let q = self.renderer.feature(self.lighting).unwrap().queue();
        let mut state = 0x9e3779b9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as f64 / u32::MAX as f64
        };
        for i in 0..count {
            let position = DVec3::new(-30.0 + 60.0 * next(), -5.0 + 55.0 * next(), 0.8 + 1.5 * next());
            let sphere = SphereLight { space: self.world, position, radius: 0.05, intensity: Intensity::Candela(300.0), color: [1.0, 0.8, 0.6], range: Some(range), shadows: None };
            match i % 3 {
                0 => {
                    q.create(sphere);
                }
                1 => {
                    q.create(SpotLight { light: sphere, direction: DVec3::new(0.2, 0.1, -1.0), inner: 0.3, outer: 0.7 });
                }
                _ => {
                    q.create(RectLight {
                        space: self.world,
                        position,
                        rotation: DQuat::from_rotation_x(std::f64::consts::PI),
                        width: 0.6,
                        height: 0.4,
                        luminance: Luminance::CdPerM2(2000.0),
                        color: [0.7, 0.9, 1.0],
                        range: Some(range),
                        shadows: None,
                    });
                }
            }
        }
    }
}

fn differing(a: &[[u32; 4]], b: &[[u32; 4]]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

// Decision measured: the lists are a pure culling structure. Every froxel's list must hold every
// light that contributes to any pixel in it, so the image with the lists is bit-identical to the
// full loop (lights are summed in the same order and the skipped ones add exact zeros). Run at
// several tile sizes and slice counts so tile and slice edges are exercised, and with a list
// budget so small that most froxels overflow into the full loop.
#[test]
fn clustered_lights_give_the_same_image_as_the_full_loop() {
    let mut r = rig((256, 192));
    r.scatter(64, 6.0);
    r.lighting().set_hidden_terms(light_terms::CLUSTERS);
    let full = r.image();
    let lit = full.iter().filter(|p| f32::from_bits(p[0]) > 0.0).count();
    assert!(lit > 20_000, "the plane is lit: {lit} pixels");
    for (tile, slices, per_froxel) in [(32, 24, 32), (16, 24, 32), (64, 12, 32), (32, 48, 32), (8, 5, 32), (32, 24, 1)] {
        r.lighting().set_clusters(ClusterSettings { tile, slices, list_per_froxel: per_froxel }).unwrap();
        r.lighting().set_hidden_terms(0);
        let clustered = r.image();
        let stats = r.stats();
        let mean = stats.entries as f64 / stats.occupied.max(1) as f64;
        eprintln!("tile {tile} slices {slices} budget {per_froxel}: {stats:?}, mean list {mean:.2} over occupied froxels, {} pixels differ", differing(&full, &clustered));
        assert_eq!(differing(&full, &clustered), 0, "tile {tile}, slices {slices}: the lists changed the image");
        // The lists are selective (not every light in every froxel), so equality means something.
        assert!(mean < 16.0 && stats.occupied > 0, "mean list {mean}");
        if per_froxel == 1 {
            assert!(stats.overflowed > 0, "the one-word budget overflows: {stats:?}");
        } else {
            assert_eq!(stats.overflowed, 0, "{stats:?}");
        }
        r.lighting().set_hidden_terms(light_terms::CLUSTERS);
    }
}

/// Lower-quartile GPU milliseconds of the passes called `name` over the frames of one batch after
/// its first three. The machine is shared with other sessions' GPU work, which only ever adds to
/// a pass's time, so a low quantile is nearer the pass's own cost than the median; the minimum
/// is not used because the timer sometimes reads a near-zero for a pass that ran.
fn typical(times: &[render_core::graph::PassTime], name: &str) -> f64 {
    let mut frames: Vec<u64> = times.iter().map(|t| t.frame).collect();
    frames.sort_unstable();
    frames.dedup();
    let measured: Vec<u64> = frames.iter().copied().skip(3).collect();
    let mut v: Vec<f64> = times.iter().filter(|t| measured.contains(&t.frame) && t.name == name).map(|t| t.gpu_ms).collect();
    v.sort_unstable_by(f64::total_cmp);
    v.get(v.len() / 4).copied().unwrap_or(f64::INFINITY)
}

/// Manual cost measurement at 1080p; run with
/// `cargo test --release -p mesh --test clusters local_light_pass_cost -- --ignored --nocapture`.
/// Profiling mode submits passes separately: these are isolated pass costs. Three rounds of
/// 40 frames per variant, interleaved; the smallest round's lower quartile.
#[test]
#[ignore = "performance measurement, not a correctness test"]
fn local_light_pass_cost() {
    for (tile, slices) in [(32, 24), (16, 24), (64, 24), (32, 48)] {
        for count in [1u32, 16, 64, 256] {
            let mut r = rig((1920, 1080));
            r.lighting().set_clusters(ClusterSettings { tile, slices, ..Default::default() }).unwrap();
            r.scatter(count, 8.0);
            r.renderer.set_profiling(true);
            // (clusters pass, forward pass) for the lists and for the full loop.
            let mut best = [(f64::INFINITY, f64::INFINITY); 2];
            for _ in 0..3 {
                for (k, hidden) in [0, light_terms::CLUSTERS].into_iter().enumerate() {
                    r.lighting().set_hidden_terms(hidden);
                    let mut times = Vec::new();
                    r.renderer.pass_times(&mut times);
                    times.clear();
                    for _ in 0..40 {
                        r.frame();
                    }
                    // Times come back a frame or two late: more frames until the batch's are in.
                    for _ in 0..3 {
                        r.frame();
                    }
                    r.renderer.pass_times(&mut times);
                    best[k] = (best[k].0.min(typical(&times, "lighting clusters")), best[k].1.min(typical(&times, "meshes forward")));
                }
            }
            r.lighting().set_hidden_terms(0);
            r.frame();
            let stats = r.stats();
            eprintln!(
                "tile {tile:2} slices {slices:2} lights {count:3}: clusters pass {:.3} ms, forward {:.3} ms with lists, {:.3} ms full loop; occupied {} of {} froxels, mean list {:.2}, longest {}, overflowed {}",
                best[0].0,
                best[0].1,
                best[1].1,
                stats.occupied,
                stats.grid[0] * stats.grid[1] * stats.grid[2],
                stats.entries as f64 / stats.occupied.max(1) as f64,
                stats.longest,
                stats.overflowed
            );
        }
    }
}
