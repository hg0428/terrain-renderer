//! Motion-vector conformance (decision 0008 §5): screen motion in pixels toward last frame's
//! position, zero without history. The expected vectors are analytic: each interior pixel's ray
//! is intersected with the quad's plane in the current frame, carried back as the same material
//! point through the inverse rigid object transform, and projected with the previous camera.
//!
//! The cases are chosen so the usual wrong implementations fail outright: flipping the motion
//! sign roughly doubles the nonzero vector; using the current frame view as the previous one
//! gives zero; dropping instance previous transforms breaks case 4; and transposing rather than
//! flipping y in the pixel mapping disagrees in the vertical component.

use glam::{DQuat, DVec3, Mat4, Vec2, Vec3, Vec4};
use lighting::Lighting;
use material::{Materials, OpenPbr};
use mesh::{InstanceId, MeshData, MeshInstance, Meshes};
use render_core::determinism::{Seed, SimTime};
use render_core::gpu::*;
use render_core::precision::Pose;
use render_core::*;

mod common;
use common::{Capture, MotionCapture, hash_bytes, unpack_motion};

const W: u32 = 128;
const H: u32 = 96;
const FOV: f32 = 0.9;
const NEAR: f32 = 0.1;
const DISTANCE: f64 = 10.0;
const PLANE_SIZE: f32 = 8.0;
const FAR_AWAY: f64 = 1.0e7;

struct CapturedFrame {
    color: Vec<Vec4>,
    motion: Vec<Vec2>,
    raw_motion: Vec<u32>,
    motion_bytes: Vec<u8>,
}

struct MotionScene {
    device: Device,
    renderer: Renderer,
    target: Texture,
    color_capture: FeatureId<Capture>,
    motion_capture: FeatureId<MotionCapture>,
    lighting: FeatureId<Lighting>,
    meshes: FeatureId<Meshes>,
    materials: FeatureId<Materials>,
    object_space: SpaceId,
    view: ViewId,
    camera: Camera,
    object: InstanceId,
    instance: MeshInstance,
    space_pose: Pose,
}

/// A rigid transform from object space to the world root. The test quad is unscaled, so this is
/// all the material-point correspondence needs.
#[derive(Clone, Copy, Debug)]
struct Rigid {
    position: DVec3,
    rotation: DQuat,
}

impl Rigid {
    fn apply(self, local: DVec3) -> DVec3 {
        self.position + self.rotation * local
    }

    fn inverse_apply(self, world: DVec3) -> DVec3 {
        self.rotation.inverse() * (world - self.position)
    }
}

fn object_transform(space_pose: Pose, instance: &MeshInstance) -> Rigid {
    Rigid {
        position: space_pose.to_world(instance.placement.position),
        rotation: (space_pose.rotation * instance.placement.rotation).normalize(),
    }
}

impl MotionScene {
    /// A large fronto-parallel emissive quad in a driven child space. `space_pose` may put the
    /// space far away and rotated; the instance counter-rotates so the quad itself is always
    /// world-axis-aligned, making the analytic reference exact and independent of the distance.
    fn new(mode: Mode, space_pose: Pose) -> Self {
        let device = Device::new(&DeviceDesc { label: "motion".into(), ..Default::default() }).expect("a GPU");
        let mut renderer = Renderer::new(&device, RendererDesc { mode, ..Default::default() }).unwrap();
        let color_out = device
            .create_buffer(&BufferDesc { label: "colour capture", size: (W * H * 16) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
            .unwrap();
        let motion_out = device
            .create_buffer(&BufferDesc { label: "motion capture", size: (W * H * 4) as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS })
            .unwrap();
        let materials = renderer.add_feature(Materials::new()).unwrap();
        let lighting = renderer.add_feature(Lighting::new()).unwrap();
        let meshes = renderer.add_feature(Meshes::new()).unwrap();
        let color_capture = renderer.add_feature(Capture::new(color_out, (W, H))).unwrap();
        let motion_capture = renderer.add_feature(MotionCapture::new(motion_out, (W, H))).unwrap();
        renderer.add_feature(post::Tonemap::new(&[Format::Rgba8Unorm], post::Display::default())).unwrap();

        let q = renderer.queue();
        let world = q.create_space(SpaceDesc { label: "world".into(), parent: None, motion: SpaceMotion::Fixed(Pose::WORLD) });
        let object_space = q.create_space(SpaceDesc { label: "object space".into(), parent: Some(world), motion: SpaceMotion::Driven(space_pose) });
        let view = q.create_view();

        let mq = renderer.feature(materials).unwrap().queue();
        // Emission makes the quad independently bright without needing a light or shadows; the
        // colour capture is only a coverage mask for the object pixels.
        let material = mq.create(OpenPbr { emission_luminance: 1_000.0, emission_color: Vec3::ONE, ..Default::default() });
        let gq = renderer.feature(meshes).unwrap().queue();
        let quad = gq.create_mesh(MeshData::plane(PLANE_SIZE, 1));
        let instance = MeshInstance {
            mesh: quad,
            material,
            placement: Placement { space: object_space, position: DVec3::ZERO, rotation: space_pose.rotation.inverse() },
            scale: Vec3::ONE,
            cast_shadows: false,
        };
        let object = gq.create_instance(instance);

        // A second instance behind the camera keeps the mesh pass present even in frames where
        // the test object is removed. It is outside the frustum, so it contributes no pixels.
        let object_world = object_transform(space_pose, &instance);
        gq.create_instance(MeshInstance {
            mesh: quad,
            material,
            placement: Placement { space: world, position: object_world.position + DVec3::new(0.0, 0.0, DISTANCE + 2.0), rotation: DQuat::IDENTITY },
            scale: Vec3::ONE,
            cast_shadows: false,
        });

        let target = device
            .create_texture(&TextureDesc::d2("target", W, H, Format::Rgba8Unorm, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC, MemoryPool::TARGETS))
            .unwrap();
        let camera = Camera {
            placement: Placement { space: world, position: object_world.position + DVec3::new(0.0, 0.0, DISTANCE), rotation: DQuat::IDENTITY },
            projection: Projection::Perspective { fov_y: FOV, near: NEAR },
            ev100: 12.0,
        };
        MotionScene {
            device,
            renderer,
            target,
            color_capture,
            motion_capture,
            lighting,
            meshes,
            materials,
            object_space,
            view,
            camera,
            object,
            instance,
            space_pose,
        }
    }

    fn object_transform(&self) -> Rigid {
        object_transform(self.space_pose, &self.instance)
    }

    fn render(&mut self, frame: u32) -> CapturedFrame {
        let views = [ViewDesc { view: self.view, camera: self.camera, target: Target::Texture(&self.target), viewport: None, layers: !0 }];
        self.renderer.render(&FrameDesc { time: SimTime(frame as f64 / 60.0), seed: Seed(17), views: &views }).unwrap();

        let errors = self.renderer.feature_mut(self.lighting).unwrap().take_errors();
        assert!(errors.is_empty(), "lighting: {errors:?}");
        let errors = self.renderer.feature_mut(self.meshes).unwrap().take_errors();
        assert!(errors.is_empty(), "meshes: {errors:?}");
        let errors = self.renderer.feature_mut(self.materials).unwrap().take_errors();
        assert!(errors.is_empty(), "materials: {errors:?}");
        let errors = self.renderer.take_update_errors();
        assert!(errors.is_empty(), "renderer updates: {errors:?}");
        let errors = self.renderer.take_gpu_errors();
        assert!(errors.is_empty(), "renderer GPU: {errors:?}");
        let errors = self.device.take_errors();
        assert!(errors.is_empty(), "device: {errors:?}");

        let color_out = &self.renderer.feature(self.color_capture).unwrap().out;
        let color_bytes = self.device.read_buffer(color_out, 0, color_out.size()).unwrap();
        let color = bytemuck::cast_slice::<u8, [f32; 4]>(&color_bytes).iter().map(|&a| Vec4::from_array(a)).collect();
        let motion_out = &self.renderer.feature(self.motion_capture).unwrap().out;
        let motion_bytes = self.device.read_buffer(motion_out, 0, motion_out.size()).unwrap();
        let raw_motion = bytemuck::cast_slice::<u8, u32>(&motion_bytes).to_vec();
        let motion = raw_motion.iter().map(|&w| unpack_motion(w)).collect();
        CapturedFrame { color, motion, raw_motion, motion_bytes }
    }
}

/// Matrix construction identical to the renderer for a camera in the unrotated world root.
fn view_projection(camera: &Camera) -> Mat4 {
    let rotation = camera.placement.rotation.normalize();
    let view = Mat4::from_quat(rotation.conjugate().as_quat());
    camera.projection.matrix(W as f32 / H as f32) * view
}

fn pixel_of_clip(clip: Vec4) -> Vec2 {
    let ndc = Vec2::new(clip.x, clip.y) / clip.w;
    Vec2::new((ndc.x * 0.5 + 0.5) * W as f32, (0.5 - ndc.y * 0.5) * H as f32)
}

fn project(camera: &Camera, view_projection: Mat4, world: DVec3) -> Vec4 {
    let relative = (world - camera.placement.position).as_vec3();
    view_projection * relative.extend(1.0)
}

/// Intersect the ray through pixel centre `(x + 0.5, y + 0.5)` with the current quad plane.
/// The inverse ray follows directly from the perspective matrix: ndc x is
/// `view_x / (tan(fov/2) · aspect · -view_z)`, and likewise for y.
fn point_on_plane(camera: &Camera, x: u32, y: u32, plane_point: DVec3, plane_normal: DVec3) -> DVec3 {
    let ndc = glam::DVec2::new((x as f64 + 0.5) / W as f64 * 2.0 - 1.0, 1.0 - (y as f64 + 0.5) / H as f64 * 2.0);
    let tan_y = (FOV as f64 * 0.5).tan();
    let direction_view = DVec3::new(ndc.x * tan_y * W as f64 / H as f64, ndc.y * tan_y, -1.0);
    let direction = camera.placement.rotation.normalize() * direction_view;
    let eye = camera.placement.position;
    eye + direction * (plane_normal.dot(plane_point - eye) / plane_normal.dot(direction))
}

struct Reference {
    previous_camera: Camera,
    current_camera: Camera,
    previous_object: Rigid,
    current_object: Rigid,
    previous_view_projection: Mat4,
    current_view_projection: Mat4,
}

impl Reference {
    fn new(previous_camera: Camera, current_camera: Camera, previous_object: Rigid, current_object: Rigid) -> Self {
        Reference {
            previous_camera,
            current_camera,
            previous_object,
            current_object,
            previous_view_projection: view_projection(&previous_camera),
            current_view_projection: view_projection(&current_camera),
        }
    }

    /// The analytic motion vector at one pixel centre, in the same `previous − current` pixel
    /// convention as the shader.
    fn expected(&self, x: u32, y: u32) -> Vec2 {
        let plane_point = self.current_object.position;
        let plane_normal = self.current_object.rotation * DVec3::Z;
        let current_world = point_on_plane(&self.current_camera, x, y, plane_point, plane_normal);
        let material = self.current_object.inverse_apply(current_world);
        let previous_world = self.previous_object.apply(material);
        let current_clip = project(&self.current_camera, self.current_view_projection, current_world);
        let previous_clip = project(&self.previous_camera, self.previous_view_projection, previous_world);
        pixel_of_clip(previous_clip) - pixel_of_clip(current_clip)
    }
}

/// Interior pixels covered by the quad, using the emissive colour capture as the coverage mask.
/// The margin keeps rasterization edges out of the conformance comparison.
fn interior_object_pixels(frame: &CapturedFrame) -> Vec<(u32, u32)> {
    let mut pixels = Vec::new();
    for y in 4..H - 4 {
        for x in 4..W - 4 {
            if frame.color[(y * W + x) as usize].x > 1.0e-3 {
                pixels.push((x, y));
            }
        }
    }
    pixels
}

fn assert_zero_on_object(name: &str, frame: &CapturedFrame) -> usize {
    let pixels = interior_object_pixels(frame);
    assert!(pixels.len() > 1_000, "{name}: only {} interior object pixels", pixels.len());
    let mut nonzero = 0;
    let mut first = None;
    for &(x, y) in &pixels {
        let word = frame.raw_motion[(y * W + x) as usize];
        if word != 0 {
            nonzero += 1;
            if first.is_none() {
                first = Some((x, y, word, frame.motion[(y * W + x) as usize]));
            }
        }
    }
    if let Some((x, y, word, motion)) = first {
        panic!("{name}: {nonzero} object pixels have nonzero motion; first ({x}, {y}) raw {word:#x} = {motion:?}");
    }
    eprintln!("{name}: exactly zero on {} interior object pixels", pixels.len());
    pixels.len()
}

fn assert_zero_everywhere(name: &str, frame: &CapturedFrame) {
    let nonzero = frame.raw_motion.iter().filter(|&&word| word != 0).count();
    assert_eq!(nonzero, 0, "{name}: {nonzero} motion texels are not bit-exact zero");
    eprintln!("{name}: exactly zero on all {} motion texels", frame.raw_motion.len());
}

struct ErrorStats {
    pixels: usize,
    mean: f32,
    worst: f32,
    worst_at: (u32, u32),
    worst_got: Vec2,
    worst_want: Vec2,
}

fn assert_matches_reference(name: &str, frame: &CapturedFrame, reference: &Reference) -> ErrorStats {
    let pixels = interior_object_pixels(frame);
    assert!(pixels.len() > 1_000, "{name}: only {} interior object pixels", pixels.len());
    let mut sum = 0.0;
    let mut stats = ErrorStats { pixels: pixels.len(), mean: 0.0, worst: 0.0, worst_at: (0, 0), worst_got: Vec2::ZERO, worst_want: Vec2::ZERO };
    for &(x, y) in &pixels {
        let i = (y * W + x) as usize;
        let got = frame.motion[i];
        let want = reference.expected(x, y);
        let error = (got - want).length();
        // f16 quantization is included in this bound; the relative term keeps large camera
        // rotations honest while the absolute floor dominates the translations tested here.
        let tolerance = 0.05f32.max(1.0e-2 * want.length());
        assert!(
            error <= tolerance,
            "{name}: pixel ({x}, {y}) motion {got:?}, analytic {want:?}: error {error:.5}px exceeds {tolerance:.5}px"
        );
        sum += error;
        if error > stats.worst {
            stats.worst = error;
            stats.worst_at = (x, y);
            stats.worst_got = got;
            stats.worst_want = want;
        }
    }
    stats.mean = sum / stats.pixels as f32;
    eprintln!(
        "{name}: {} pixels, worst error {:.5}px at {:?} (got {:?}, want {:?}), mean {:.5}px",
        stats.pixels, stats.worst, stats.worst_at, stats.worst_got, stats.worst_want, stats.mean
    );
    stats
}

#[test]
fn static_camera_and_object_have_bit_exact_zero_motion() {
    let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
    scene.render(0);
    let frame = scene.render(1);
    // This catches any fallback arithmetic that is close to but not bit-identically the current
    // transform. Cases below catch the complementary mistake of using the current transform when
    // real history is required.
    assert_zero_on_object("static camera and object", &frame);
    // The instance record was uploaded on frame 0 and is byte-stable. Camera and space motion
    // live in the frame table, so a steady frame rewrites no instance or cull-item bytes.
    assert_eq!(scene.renderer.feature(scene.meshes).unwrap().last_instance_upload_bytes(), 0, "static frame rewrote instance records");
}

#[test]
fn camera_translation_matches_analytic_reprojection() {
    let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
    scene.render(0);
    let previous_camera = scene.camera;
    let object = scene.object_transform();
    scene.camera.placement.position.x += 1.0;
    let frame = scene.render(1);
    // A camera move +x makes the static quad move left in the current image, so correct motion
    // points back toward the previous, rightward position. A sign flip is about twice the vector
    // away and cannot pass; using the current matrix as the previous one gives zero.
    let reference = Reference::new(previous_camera, scene.camera, object, object);
    assert_matches_reference("camera translation +1m x", &frame, &reference);
    assert_eq!(scene.renderer.feature(scene.meshes).unwrap().last_instance_upload_bytes(), 0, "a camera move rewrote instance records");
}

#[test]
fn camera_rotation_matches_analytic_reprojection() {
    let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
    scene.render(0);
    let previous_camera = scene.camera;
    let object = scene.object_transform();
    scene.camera.placement.rotation = DQuat::from_rotation_y(2.0f64.to_radians());
    let frame = scene.render(1);
    // Rotation exercises both pixel components. Besides the sign mutation, a missing y-flip in
    // clip-to-pixel conversion shows up as a systematic vertical error here.
    let reference = Reference::new(previous_camera, scene.camera, object, object);
    assert_matches_reference("camera yaw 2 degrees", &frame, &reference);
}

#[test]
fn instance_translation_uses_instance_history_then_stops() {
    let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
    scene.render(0);
    let previous_object = scene.object_transform();
    let camera = scene.camera;
    let mut moved = scene.instance;
    moved.placement.position.x += 0.5;
    scene.renderer.feature(scene.meshes).unwrap().queue().set_instance(scene.object, moved);
    scene.instance = moved;
    let frame = scene.render(1);
    // This is the case only per-instance previous transforms can solve: the space and camera frame
    // views are unchanged. Omitting `prev_origin`/`prev_linear` (or filling them with the current
    // transform) gives zero; flipping the sign flips the roughly −x vector.
    let reference = Reference::new(camera, camera, previous_object, scene.object_transform());
    assert_matches_reference("instance translation +0.5m x", &frame, &reference);

    // Exact sequencing: once the instance stops, frame N+1 pairs frame N's transform with itself.
    assert!(scene.renderer.feature(scene.meshes).unwrap().last_instance_upload_bytes() > 0, "the moving frame did not upload the instance");
    let stopped = scene.render(2);
    assert_zero_on_object("instance stopped in frame N+1", &stopped);
    // Stopping rewrites previous to equal current. The frame after that is resident and clean.
    assert!(scene.renderer.feature(scene.meshes).unwrap().last_instance_upload_bytes() > 0, "the stopped frame did not publish previous = current");
    let settled = scene.render(3);
    assert_zero_on_object("instance still stopped", &settled);
    assert_eq!(scene.renderer.feature(scene.meshes).unwrap().last_instance_upload_bytes(), 0, "a settled instance was uploaded again");
}

#[test]
fn instance_rotation_uses_previous_linear_rows() {
    let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
    scene.render(0);
    let previous_object = scene.object_transform();
    let camera = scene.camera;
    let mut moved = scene.instance;
    moved.placement.rotation = DQuat::from_rotation_x(3.0f64.to_radians());
    scene.renderer.feature(scene.meshes).unwrap().queue().set_instance(scene.object, moved);
    scene.instance = moved;
    let frame = scene.render(1);
    // Translation alone would never read `prev_linear`: this tilt does. Using the current rows
    // for the previous transform makes the rotational component vanish; transposing the rows or
    // flipping the motion sign puts the vertical component in the wrong direction.
    let reference = Reference::new(camera, camera, previous_object, scene.object_transform());
    assert_matches_reference("instance rotation 3 degrees about x", &frame, &reference);
}

#[test]
fn space_pose_motion_uses_previous_frame_view() {
    let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
    scene.render(0);
    let previous_object = scene.object_transform();
    let camera = scene.camera;
    let moved_pose = Pose::new(scene.space_pose.position + DVec3::new(0.5, 0.0, 0.0), scene.space_pose.rotation);
    scene.renderer.queue().set_space_pose(scene.object_space, moved_pose);
    scene.space_pose = moved_pose;
    let frame = scene.render(1);
    // The instance transform inside its space never changes here. This isolates the
    // `FrameEntry.previous` path: using the current frame view for both entries gives zero even
    // if instance history is correct.
    let reference = Reference::new(camera, camera, previous_object, scene.object_transform());
    assert_matches_reference("object-space pose +0.5m x", &frame, &reference);
    assert_eq!(scene.renderer.feature(scene.meshes).unwrap().last_instance_upload_bytes(), 0, "a space-pose move rewrote instance records");
}

#[test]
fn recreated_instance_does_not_inherit_stale_motion() {
    let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
    scene.render(0);
    let mut moved = scene.instance;
    moved.placement.position.x += 0.5;
    scene.renderer.feature(scene.meshes).unwrap().queue().set_instance(scene.object, moved);
    scene.instance = moved;
    scene.render(1);

    // Free the slot in one frame, then reuse it in the next. The new generation starts with
    // prev = current even though the old occupant's last rendered transform was 0.5 m away.
    // Keying history only by the slot index (dropping the generation) makes this frame nonzero.
    scene.renderer.feature(scene.meshes).unwrap().queue().remove_instance(scene.object);
    scene.render(2);
    let mut recreated = scene.instance;
    recreated.placement.position.x += 0.5;
    let object = scene.renderer.feature(scene.meshes).unwrap().queue().create_instance(recreated);
    assert_eq!(object.index(), scene.object.index(), "the test did not reuse the removed slot");
    assert_ne!(object, scene.object, "the reused slot did not advance its generation");
    scene.object = object;
    scene.instance = recreated;
    let frame = scene.render(3);
    assert_zero_on_object("recreated instance's first frame", &frame);
}

#[test]
fn first_frame_and_deterministic_mode_have_exact_zero_motion() {
    let mut first = MotionScene::new(Mode::Realtime, Pose::WORLD);
    let frame = first.render(0);
    // No previous view or frame transform exists on the first frame; both fall back bit-for-bit
    // to the current values.
    assert_zero_on_object("first frame without history", &frame);
    assert_zero_everywhere("first frame without history", &frame);

    let mut deterministic = MotionScene::new(Mode::Deterministic, Pose::WORLD);
    deterministic.render(0);
    deterministic.camera.placement.position.x += 1.0;
    let mut moved = deterministic.instance;
    moved.placement.position.x += 0.5;
    deterministic.renderer.feature(deterministic.meshes).unwrap().queue().set_instance(deterministic.object, moved);
    deterministic.instance = moved;
    let frame = deterministic.render(1);
    // Deterministic mode has no temporal state at all (decision 0007 §2), even when both the
    // camera and instance inputs changed. This catches accidentally carrying instance history
    // while view history is disabled.
    assert_zero_on_object("deterministic mode moving inputs", &frame);
    assert_zero_everywhere("deterministic mode moving inputs", &frame);
}

#[test]
fn identical_renderer_instances_have_identical_motion_bits() {
    fn run() -> Vec<u64> {
        let mut scene = MotionScene::new(Mode::Realtime, Pose::WORLD);
        let mut hashes = Vec::new();
        for frame_number in 0..3 {
            if frame_number == 1 {
                scene.camera.placement.position.x += 0.3;
                let mut moved = scene.instance;
                moved.placement.position.x -= 0.1;
                scene.renderer.feature(scene.meshes).unwrap().queue().set_instance(scene.object, moved);
                scene.instance = moved;
            } else if frame_number == 2 {
                scene.camera.placement.rotation = DQuat::from_rotation_y(0.01);
                let mut moved = scene.instance;
                moved.placement.position.y += 0.15;
                scene.renderer.feature(scene.meshes).unwrap().queue().set_instance(scene.object, moved);
                scene.instance = moved;
            }
            let frame = scene.render(frame_number);
            hashes.push(hash_bytes(&frame.motion_bytes));
        }
        hashes
    }

    let a = run();
    let b = run();
    eprintln!("three-frame motion hashes: {a:?}");
    assert_ne!(a[0], a[1], "the moving sequence should not collapse to the zero first frame");
    assert_eq!(a, b, "independent renderers diverged bit-for-bit");
}

#[test]
fn motion_stays_exact_at_large_world_coordinates() {
    // The same far, rotated child-space arrangement as the culling conformance scene. The quad
    // counter-rotates so it remains fronto-parallel in world axes; the GPU still has to carry the
    // large fixed-point positions through the frame table correctly.
    let rotation = DQuat::from_rotation_z(0.6) * DQuat::from_rotation_x(0.2);
    let pose = Pose::new(DVec3::new(FAR_AWAY, 3.0, 0.0), rotation);
    let mut scene = MotionScene::new(Mode::Realtime, pose);
    scene.render(0);
    let previous_camera = scene.camera;
    let object = scene.object_transform();
    scene.camera.placement.position.x += 0.5;
    let frame = scene.render(1);
    // At 10,000 km, naive f32 world positions are spaced about a metre: this 0.5 m camera move
    // would round away or snap by a full metre. Fixed-point subtraction keeps the motion at the
    // analytic few-pixel value within the same tolerance as the near cases.
    let reference = Reference::new(previous_camera, scene.camera, object, object);
    assert_matches_reference("10,000 km fixed-point camera translation", &frame, &reference);
}
