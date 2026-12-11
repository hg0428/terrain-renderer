//! The first-light renderer. Lab code, but the API already has the shape the real renderer
//! will have: a frame is a batch of views rendered at an explicit time.
//!
//! Built on the `gpu` crate only (no wgpu): group 0 is `gpu`'s bindless tables (unused here),
//! group 1 holds the view array and chunk offsets, and an immediate selects the view.

use std::collections::HashMap;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4};
use gpu::{
    Binding, BindingKind, BindingLayoutDesc, BindingSet, Buffer, BufferDesc, BufferUsage, ColorAttachment, ColorTarget, Compare, Cull,
    DepthAttachment, DepthState, Device, DeviceDesc, Features, Format, IndexFormat, Load, MemoryPool, Primitive, QueueKind, RenderPassDesc,
    RenderPipeline, RenderPipelineDesc, ShaderDesc, StepMode, Texture, TextureDesc, TextureUsage, TextureView, Topology, VertexAttribute,
    VertexFormat, VertexLayout,
};

use crate::camera::Camera;
use crate::mesh::{PlanetMesh, Vertex};

const MAX_VIEWS: usize = 16;
const DEPTH_FORMAT: Format = Format::Depth32Float;

/// The device first-light needs: `gpu`'s defaults plus immediates (the per-draw view index).
pub fn create_device() -> Result<Device, String> {
    Device::new(&DeviceDesc { label: "first-light".into(), required: Features::IMMEDIATES, ..Default::default() }).map_err(|e| e.to_string())
}

/// Sun position from an explicit time: no wall clock anywhere in rendering.
///
/// Lab model: time is seconds since 00:00 "UTC" on the vernal equinox. The sub-solar point
/// moves west once per solar day (noon at longitude 0 at 12:00) and its latitude follows the
/// axial tilt over the year. No orbital eccentricity or equation of time.
#[derive(Clone, Copy, Debug)]
pub struct SunModel {
    pub solar_day_s: f64,
    pub year_s: f64,
    pub tilt_rad: f64,
}

impl SunModel {
    pub fn earth_like() -> Self {
        Self { solar_day_s: 86_400.0, year_s: 365.25 * 86_400.0, tilt_rad: 23.44f64.to_radians() }
    }

    /// Unit direction to the sun in body-fixed space at `time` seconds.
    pub fn direction(&self, time: f64) -> DVec3 {
        let lon = -std::f64::consts::TAU * (time / self.solar_day_s - 0.5);
        let dec = self.tilt_rad * (std::f64::consts::TAU * time / self.year_s).sin();
        crate::heightmap::lat_lon_to_dir(dec, lon)
    }
}

/// Look settings that aren't part of the world (lab only).
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub exaggeration: f32,
    pub exposure: f32,
    pub sun_scale: f32,
    pub ambient: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self { exaggeration: 1.0, exposure: 1.0, sun_scale: 1.6, ambient: 0.01 }
    }
}

/// One view of the world: a camera and where its pixels go (format and size come from the
/// target).
pub struct ViewDesc<'a> {
    pub camera: Camera,
    pub target: &'a TextureView,
}

/// One frame: a batch of views at an explicit time.
pub struct FrameDesc<'a> {
    pub time: f64,
    pub views: &'a [ViewDesc<'a>],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    /// GPU time of the most recent frame whose timestamps have come back (a few frames old).
    /// `None` when the backend has no trustworthy timestamps (Metal; see `gpu`'s timer notes).
    pub gpu_ms: Option<f64>,
    /// CPU time spent inside `render`.
    pub cpu_ms: f64,
}

/// One entry of the view array (group 1, binding 0), indexed by the view index immediate.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewData {
    view_proj: [[f32; 4]; 4],
    sun: [f32; 4],
    params: [f32; 4],
    index: [u32; 4],
}

pub struct Renderer {
    pub device: Device,
    pipelines: HashMap<Format, RenderPipeline>,
    vertex_buffer: Buffer,
    index_buffer: Buffer,
    index_count: u32,
    chunk_origins: Vec<DVec3>,
    radius: f64,
    offsets_buffer: Buffer,
    views_buffer: Buffer,
    set: BindingSet,
    depth: HashMap<(u32, u32), Texture>,
    offsets_scratch: Vec<[f32; 4]>,
    views_scratch: Vec<ViewData>,
    pub sun: SunModel,
    pub look: Look,
}

impl Renderer {
    /// Creates the renderer and compiles a pipeline for every colour format in `formats`.
    /// Pipelines are never created later (the prewarm rule, in miniature).
    pub fn new(device: Device, mesh: &PlanetMesh, formats: &[Format]) -> Result<Self, String> {
        Self::build(device, mesh, formats).map_err(|e| e.to_string())
    }

    fn build(device: Device, mesh: &PlanetMesh, formats: &[Format]) -> gpu::Result<Self> {
        let shader = device.create_shader(&ShaderDesc { label: "planet", source: include_str!("planet.wgsl") })?;
        let layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "planet views",
            entries: &[BindingKind::Storage { read_only: true }, BindingKind::Storage { read_only: true }],
        })?;
        let attributes = [
            VertexAttribute { location: 0, format: VertexFormat::Float32x3, offset: std::mem::offset_of!(Vertex, local) as u64 },
            VertexAttribute { location: 1, format: VertexFormat::Float32, offset: std::mem::offset_of!(Vertex, height) as u64 },
            VertexAttribute { location: 2, format: VertexFormat::Float32x3, offset: std::mem::offset_of!(Vertex, dir) as u64 },
            VertexAttribute { location: 3, format: VertexFormat::Uint32, offset: std::mem::offset_of!(Vertex, chunk) as u64 },
            VertexAttribute { location: 4, format: VertexFormat::Float32x3, offset: std::mem::offset_of!(Vertex, grad) as u64 },
            VertexAttribute { location: 5, format: VertexFormat::Float32, offset: std::mem::offset_of!(Vertex, skirt) as u64 },
        ];
        let mut pipelines = HashMap::new();
        for &format in formats {
            let pipeline = device.create_render_pipeline(&RenderPipelineDesc {
                label: "planet",
                shader: &shader,
                vertex_entry: "vs_main",
                fragment_entry: Some("fs_main"),
                vertex_buffers: &[VertexLayout { stride: std::mem::size_of::<Vertex>() as u64, step: StepMode::Vertex, attributes: &attributes }],
                targets: &[ColorTarget { format, blend: gpu::Blend::Replace }],
                // Reversed-Z: near = 1, infinitely far = 0.
                depth: Some(DepthState { format: DEPTH_FORMAT, write: true, compare: Compare::Greater }),
                primitive: Primitive { topology: Topology::TriangleList, cull: Cull::Back, front_ccw: true },
                sets: &[&layout],
                immediate_size: 4,
            })?;
            pipelines.insert(format, pipeline);
        }

        let vertex_buffer = device.create_buffer_init(
            &BufferDesc { label: "planet vertices", size: 0, usage: BufferUsage::VERTEX, pool: MemoryPool::BUFFERS },
            bytemuck::cast_slice(&mesh.vertices),
        )?;
        let index_buffer = device.create_buffer_init(
            &BufferDesc { label: "planet indices", size: 0, usage: BufferUsage::INDEX, pool: MemoryPool::BUFFERS },
            bytemuck::cast_slice(&mesh.indices),
        )?;
        let offsets_buffer = device.create_buffer(&BufferDesc {
            label: "chunk offsets (camera-relative)",
            size: (MAX_VIEWS * mesh.chunk_origins.len() * 16) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        let views_buffer = device.create_buffer(&BufferDesc {
            label: "views",
            size: (MAX_VIEWS * std::mem::size_of::<ViewData>()) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;
        let set = device.create_binding_set(&layout, &[Binding::Buffer(&views_buffer), Binding::Buffer(&offsets_buffer)])?;

        Ok(Self {
            pipelines,
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices.len() as u32,
            chunk_origins: mesh.chunk_origins.clone(),
            radius: mesh.radius,
            offsets_buffer,
            views_buffer,
            set,
            depth: HashMap::new(),
            offsets_scratch: Vec::with_capacity(MAX_VIEWS * mesh.chunk_origins.len()),
            views_scratch: Vec::with_capacity(MAX_VIEWS),
            sun: SunModel::earth_like(),
            look: Look::default(),
            device,
        })
    }

    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Renders a batch of views at `frame.time`. Returns timings (GPU time lags a few frames).
    pub fn render(&mut self, frame: &FrameDesc) -> Result<FrameStats, String> {
        let start = Instant::now();
        if frame.views.len() > MAX_VIEWS {
            return Err(format!("at most {MAX_VIEWS} views per frame in the lab renderer"));
        }
        let sun_dir = self.sun.direction(frame.time).as_vec3();
        let chunks = self.chunk_origins.len();

        // Camera-relative chunk offsets, computed in f64 and only then rounded to f32.
        self.offsets_scratch.clear();
        self.views_scratch.clear();
        for (i, view) in frame.views.iter().enumerate() {
            let cam = view.camera.position;
            self.offsets_scratch.extend(self.chunk_origins.iter().map(|o| {
                let d = (*o - cam).as_vec3();
                [d.x, d.y, d.z, 0.0]
            }));
            self.views_scratch.push(ViewData {
                view_proj: self.view_proj(&view.camera, view.target.size()).to_cols_array_2d(),
                sun: [sun_dir.x, sun_dir.y, sun_dir.z, self.look.exposure],
                params: [self.look.exaggeration, self.radius as f32, self.look.sun_scale, self.look.ambient],
                index: [i as u32, chunks as u32, 0, 0],
            });
        }
        self.device.write_buffer(&self.offsets_buffer, 0, bytemuck::cast_slice(&self.offsets_scratch));
        self.device.write_buffer(&self.views_buffer, 0, bytemuck::cast_slice(&self.views_scratch));

        for view in frame.views {
            self.ensure_depth(view.target.size())?;
            if !self.pipelines.contains_key(&view.target.format()) {
                return Err(format!("no pipeline was prewarmed for {:?}", view.target.format()));
            }
        }

        let mut encoder = self.device.encoder("frame");
        for (i, view) in frame.views.iter().enumerate() {
            let depth = &self.depth[&view.target.size()];
            let mut pass = encoder.render_pass(&RenderPassDesc {
                label: "planet view",
                color: &[ColorAttachment { view: view.target, load: Load::Clear([0.0, 0.0, 0.0, 1.0]), store: true }],
                depth: Some(DepthAttachment { view: depth.view(), load: Load::Clear(0.0), store: false }),
                timed: true,
            });
            pass.set_pipeline(&self.pipelines[&view.target.format()]);
            pass.set_binding_set(1, &self.set);
            pass.set_immediates(0, bytemuck::bytes_of(&(i as u32)));
            pass.set_vertex_buffer(0, &self.vertex_buffer, 0);
            pass.set_index_buffer(&self.index_buffer, 0, IndexFormat::U32);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
        self.device.submit(QueueKind::Graphics, encoder);
        let errors = self.device.take_errors();
        if !errors.is_empty() {
            return Err(errors.join("\n"));
        }
        Ok(FrameStats { gpu_ms: self.gpu_ms(), cpu_ms: start.elapsed().as_secs_f64() * 1e3 })
    }

    /// Sum of the pass times of the latest frame whose timestamps came back.
    fn gpu_ms(&self) -> Option<f64> {
        let report = self.device.timer_report();
        (report.enabled && report.submission.is_some()).then(|| report.passes.iter().map(|p| p.ms).sum())
    }

    /// Blocks until the GPU has finished all submitted work, then returns the GPU time of the
    /// latest frame. For benchmarks and tests; interactive code should never wait.
    pub fn finish(&mut self) -> Result<Option<f64>, String> {
        self.device.wait_idle().map_err(|e| e.to_string())?;
        Ok(self.gpu_ms())
    }

    fn view_proj(&self, camera: &Camera, size: (u32, u32)) -> Mat4 {
        // Render space: camera at the origin, world-aligned axes. Only rotation remains.
        let view = Mat4::from_quat(camera.orientation.as_quat().conjugate());
        let altitude = (camera.position.length() - self.radius).max(1.0);
        let near = (altitude * 0.02).clamp(0.05, 50_000.0) as f32;
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        reversed_infinite_perspective(camera.fov_y, aspect, near) * view
    }

    fn ensure_depth(&mut self, size: (u32, u32)) -> Result<(), String> {
        if !self.depth.contains_key(&size) {
            let texture = self
                .device
                .create_texture(&TextureDesc::d2("depth", size.0, size.1, DEPTH_FORMAT, TextureUsage::RENDER_TARGET, MemoryPool::TARGETS))
                .map_err(|e| e.to_string())?;
            self.depth.insert(size, texture);
        }
        Ok(())
    }

    /// Drops depth buffers for sizes no longer in use (call after a window resize).
    pub fn forget_size(&mut self, size: (u32, u32)) {
        self.depth.remove(&size);
    }

    /// Renders one view offscreen and reads it back as RGBA8 (sRGB).
    pub fn render_to_image(&mut self, camera: Camera, time: f64, width: u32, height: u32) -> Result<image::RgbaImage, String> {
        let texture = self
            .device
            .create_texture(&TextureDesc::d2(
                "offscreen",
                width,
                height,
                Format::Rgba8UnormSrgb,
                TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
                MemoryPool::TARGETS,
            ))
            .map_err(|e| e.to_string())?;
        self.render(&FrameDesc { time, views: &[ViewDesc { camera, target: texture.view() }] })?;
        self.read_rgba8(&texture)
    }

    /// Reads an 8-bit RGBA or BGRA texture (sRGB or not) back as RGBA8. The texture needs
    /// `COPY_SRC`. Blocks until the GPU is done.
    pub fn read_rgba8(&self, texture: &Texture) -> Result<image::RgbaImage, String> {
        let (width, height) = texture.size();
        let pixels = self.device.read_texture_rgba8(texture).map_err(|e| e.to_string())?;
        image::RgbaImage::from_raw(width, height, pixels).ok_or_else(|| "bad image size".to_string())
    }
}

/// Right-handed perspective with reversed depth and no far plane: depth 1 at `near`, tending
/// to 0 at infinity. Clip depth range is [0, 1].
pub fn reversed_infinite_perspective(fov_y: f32, aspect: f32, near: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y).tan();
    Mat4::from_cols(
        glam::Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, f, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 0.0, -1.0),
        glam::Vec4::new(0.0, 0.0, near, 0.0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_depth_is_one_at_near_and_falls_toward_zero() {
        let p = reversed_infinite_perspective(1.0, 1.5, 0.5);
        let depth = |z: f32| {
            let c = p * glam::Vec4::new(0.0, 0.0, z, 1.0);
            c.z / c.w
        };
        assert!((depth(-0.5) - 1.0).abs() < 1e-6);
        assert!(depth(-10.0) > depth(-1000.0));
        assert!(depth(-1.0e9) > 0.0 && depth(-1.0e9) < 1e-8);
    }

    /// Projects a body-fixed point the way the renderer does (camera-relative, then rotate).
    fn ndc(camera: &Camera, p: DVec3) -> glam::Vec3 {
        let view = Mat4::from_quat(camera.orientation.as_quat().conjugate());
        let rel = (p - camera.position).as_vec3();
        let c = reversed_infinite_perspective(camera.fov_y, 16.0 / 9.0, 1.0) * view * rel.extend(1.0);
        c.truncate() / c.w
    }

    #[test]
    fn north_is_up_and_east_is_right_looking_down() {
        use crate::camera::GlobeCamera;
        use crate::heightmap::lat_lon_to_dir;
        let r = 6.371e6;
        let g = GlobeCamera { lat: 0.3, lon: 1.0, altitude: 2.0e6, heading: 0.0, tilt: 0.0, fov_y: 1.0 };
        let cam = g.camera(r);
        let east = ndc(&cam, lat_lon_to_dir(0.3, 1.05) * r);
        let north = ndc(&cam, lat_lon_to_dir(0.35, 1.0) * r);
        assert!(east.x > 0.05 && east.y.abs() < 0.05, "east projects to {east}");
        assert!(north.y > 0.05 && north.x.abs() < 0.05, "north projects to {north}");
        // In front of the camera and inside the reversed depth range.
        assert!(east.z > 0.0 && east.z < 1.0);
    }

    #[test]
    fn sun_direction_is_deterministic_and_unit() {
        let s = SunModel::earth_like();
        let a = s.direction(12_345.6);
        assert_eq!(a, s.direction(12_345.6));
        assert!((a.length() - 1.0).abs() < 1e-12);
        // Noon at longitude 0 at 12:00, longitude 90° E at 06:00.
        let noon = s.direction(12.0 * 3600.0);
        assert!(noon.dot(DVec3::X) > 0.9999);
        let six = s.direction(6.0 * 3600.0);
        assert!(six.dot(DVec3::Y) > 0.9999);
    }
}
