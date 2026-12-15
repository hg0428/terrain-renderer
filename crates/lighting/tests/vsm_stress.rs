//! Stress cases for the virtual shadow page table and pool, through the lighting feature alone
//! (no casters: the pages are the ones the camera and its coarse levels ask for). The explorer's
//! `--terrain-cut`, `--vsm-pool` and 32-light captures run the same cases on real terrain.

use glam::{DQuat, DVec3};
use lighting::*;
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::{Device, DeviceDesc, Format, MemoryPool, TextureDesc, TextureUsage};
use render_core::precision::Pose;
use render_core::*;

struct Rig {
    device: Device,
    out: render_core::gpu::Texture,
    r: Renderer,
    lights: FeatureId<Lighting>,
    world: SpaceId,
    view: ViewId,
    t: f64,
}

impl Rig {
    fn new(config: VirtualShadowConfig) -> Rig {
        let device = Device::new(&DeviceDesc { label: "vsm stress".into(), ..Default::default() }).expect("a GPU with bindless support");
        let out = device.create_texture(&TextureDesc::d2("out", 8, 8, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS)).unwrap();
        let mut r = Renderer::new(&device, RendererDesc::default()).unwrap();
        let lights = r.add_feature(Lighting::new()).unwrap();
        r.feature_mut(lights).unwrap().set_virtual_shadows(config).unwrap();
        let q = r.queue();
        let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
        let view = q.create_view();
        Rig { device, out, r, lights, world, view, t: 0.0 }
    }

    fn render(&mut self, at: DVec3) -> VsmStats {
        let camera = Camera { placement: Placement { space: self.world, position: at, rotation: DQuat::IDENTITY }, projection: Projection::Perspective { fov_y: 1.0, near: 0.1 }, ev100: 15.0 };
        let views = [ViewDesc { view: self.view, camera, target: Target::Texture(&self.out), viewport: None, layers: !0 }];
        self.r.render(&FrameDesc { time: SimTime(self.t), seed: Seed(1), views: &views }).unwrap();
        self.t += 1.0;
        self.r.feature(self.lights).unwrap().virtual_shadow_stats(&self.device).unwrap().unwrap()
    }

    fn sun(&mut self) {
        let lq = self.r.feature(self.lights).unwrap().queue();
        lq.create(DirectionalLight { source: Source::Direction { space: self.world, toward: DVec3::new(0.3, 0.2, 1.0) }, illuminance: Illuminance::Lux(1000.0), color: [1.0; 3], shadows: Some(LightShadows::default()) });
    }
}

// Guards the page-table budget with many lights: 32 shadowed sphere lights (six faces of
// `face_entries` each) fill the default 1,048,576 entries with 7, and the others are each reported
// once and left unshadowed rather than dropping a light that fit or the whole set.
#[test]
fn thirty_two_sphere_lights_report_the_ones_that_do_not_fit() {
    let mut rig = Rig::new(VirtualShadowConfig::default());
    let lq = rig.r.feature(rig.lights).unwrap().queue();
    for i in 0..32 {
        let light = SphereLight { space: rig.world, position: DVec3::new(i as f64, 0.0, 3.0), radius: 0.1, intensity: Intensity::Candela(100.0), color: [1.0; 3], range: None, shadows: Some(LightShadows::default()) };
        lq.create(light);
    }
    rig.render(DVec3::ZERO);
    let resolved = rig.r.feature(rig.lights).unwrap().view_lights();
    assert_eq!(resolved.len(), 32);
    let shadowed = resolved.iter().filter(|l| l.vsm.is_some()).count();
    let per_light = 6 * lighting::vsm::face_entries(VirtualShadowConfig::default().face_levels);
    assert_eq!(shadowed as u32, VirtualShadowConfig::default().page_table_entries / per_light, "the default table holds as many sphere lights of {per_light} entries as divide into it");
    let errors = rig.r.feature_mut(rig.lights).unwrap().take_errors();
    assert_eq!(errors.len(), 32 - shadowed, "{errors:?}");
    assert!(errors.iter().all(|e| e.contains("page table is full")), "{errors:?}");
}

// Guards pool pressure: a pool of 16 pages cannot hold what the sun's clipmap asks for, so pages
// go unplaced (overflow), the level bias coarsens every pixel evenly instead of leaving holes,
// and no frame draws more pages than the pool holds.
#[test]
fn a_small_pool_coarsens_instead_of_leaving_holes() {
    let config = VirtualShadowConfig { pool_size: 512, ..Default::default() };
    let pool_pages = config.pool_pages();
    let mut rig = Rig::new(config);
    rig.sun();
    let mut worst_drawn = 0;
    let mut last = rig.render(DVec3::new(0.0, 0.0, 2.0));
    for _ in 0..10 {
        last = rig.render(DVec3::new(0.0, 0.0, 2.0));
        worst_drawn = worst_drawn.max(last.dirty - last.pending.min(last.dirty));
    }
    println!("small pool: {last:?}");
    assert!(last.resident <= pool_pages, "{last:?}");
    assert!(worst_drawn <= pool_pages, "drew {worst_drawn} pages with a pool of {pool_pages}");
    assert!(last.requested > pool_pages, "the case must exceed the pool: {last:?}");
    assert!(last.overflow > 0 || last.level_bias > 0.0, "pressure must show as overflow or bias: {last:?}");
    assert_eq!(last.pending, 0, "everything that has a page is drawn: {last:?}");
}

// Guards the camera cut: after a 5 km jump the sun's pages are drawn within the per-frame
// limit, nothing stays pending, and the next frames draw nothing new.
#[test]
fn a_camera_cut_settles_within_the_draw_limit() {
    let config = VirtualShadowConfig::default();
    let max_draws = config.max_draws;
    let mut rig = Rig::new(config);
    rig.sun();
    for _ in 0..4 {
        rig.render(DVec3::new(0.0, 0.0, 2.0));
    }
    let mut drawn = Vec::new();
    let mut pending = Vec::new();
    for _ in 0..8 {
        let s = rig.render(DVec3::new(5000.0, 0.0, 2.0));
        drawn.push(s.dirty - s.pending.min(s.dirty));
        pending.push(s.pending);
    }
    println!("cut: drawn {drawn:?} pending {pending:?}");
    assert!(drawn.iter().all(|d| *d <= max_draws), "{drawn:?}");
    assert_eq!(*pending.last().unwrap(), 0, "{pending:?}");
    assert_eq!(*drawn.last().unwrap(), 0, "the cut's pages are cached by frame 8: {drawn:?}");
}
