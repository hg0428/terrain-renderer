//! The first-light renderer. Lab code, but the API already has the shape the real renderer
//! will have: a frame is a batch of views rendered at an explicit time.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat4};
use wgpu::util::DeviceExt;

use crate::camera::Camera;
use crate::mesh::{PlanetMesh, Vertex};

const MAX_VIEWS: usize = 16;
const UNIFORM_STRIDE: u64 = 256;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Device, queue and what the adapter can do.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl Gpu {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let wanted = wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("first-light"),
            required_features: adapter.features() & wanted,
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| format!("device request failed: {e}"))?;
        Ok(Self { instance, adapter, device, queue })
    }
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

/// One view of the world: a camera and where its pixels go.
pub struct ViewDesc<'a> {
    pub camera: Camera,
    pub target: &'a wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    pub size: (u32, u32),
}

/// One frame: a batch of views at an explicit time.
pub struct FrameDesc<'a> {
    pub time: f64,
    pub views: &'a [ViewDesc<'a>],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    /// GPU time of the most recent frame whose timestamps have come back (a few frames old).
    /// `None` when the backend has no trustworthy timestamps (Metal, see `GpuTimer`).
    pub gpu_ms: Option<f64>,
    /// CPU time spent inside `render`.
    pub cpu_ms: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewUniform {
    view_proj: [[f32; 4]; 4],
    sun: [f32; 4],
    params: [f32; 4],
    index: [u32; 4],
}

pub struct Renderer {
    pub gpu: Gpu,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    chunk_origins: Vec<DVec3>,
    radius: f64,
    offsets_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    depth: HashMap<(u32, u32), (wgpu::Texture, wgpu::TextureView)>,
    timer: Option<GpuTimer>,
    offsets_scratch: Vec<[f32; 4]>,
    pub sun: SunModel,
    pub look: Look,
}

impl Renderer {
    /// Creates the renderer and compiles a pipeline for every colour format in `formats`.
    /// Pipelines are never created later (the prewarm rule, in miniature).
    pub fn new(gpu: Gpu, mesh: &PlanetMesh, formats: &[wgpu::TextureFormat]) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planet"),
            source: wgpu::ShaderSource::Wgsl(include_str!("planet.wgsl").into()),
        });
        let layout_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<ViewUniform>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("planet"),
            bind_group_layouts: &[Some(&layout_bgl)],
            immediate_size: 0,
        });
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Uint32, 4 => Float32x3, 5 => Float32
        ];
        let pipelines = formats
            .iter()
            .map(|&format| {
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("planet"),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<Vertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &attributes,
                        })],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        // Reversed-Z: near = 1, infinitely far = 0.
                        depth_compare: Some(wgpu::CompareFunction::Greater),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                (format, pipeline)
            })
            .collect();

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet vertices"),
            contents: bytemuck::cast_slice(&mesh.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("planet indices"),
            contents: bytemuck::cast_slice(&mesh.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let offsets_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk offsets (camera-relative)"),
            size: (MAX_VIEWS * mesh.chunk_origins.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("views"),
            size: MAX_VIEWS as u64 * UNIFORM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view"),
            layout: &layout_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<ViewUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: offsets_buffer.as_entire_binding() },
            ],
        });
        let timestamps_trusted = gpu.adapter.get_info().backend != wgpu::Backend::Metal;
        let timer = (timestamps_trusted && gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY))
            .then(|| GpuTimer::new(&gpu.device, gpu.queue.get_timestamp_period()));

        Self {
            pipelines,
            vertex_buffer,
            index_buffer,
            index_count: mesh.indices.len() as u32,
            chunk_origins: mesh.chunk_origins.clone(),
            radius: mesh.radius,
            offsets_buffer,
            uniform_buffer,
            bind_group,
            depth: HashMap::new(),
            timer,
            offsets_scratch: Vec::with_capacity(MAX_VIEWS * mesh.chunk_origins.len()),
            sun: SunModel::earth_like(),
            look: Look::default(),
            gpu,
        }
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
        for view in frame.views {
            let cam = view.camera.position;
            self.offsets_scratch.extend(self.chunk_origins.iter().map(|o| {
                let d = (*o - cam).as_vec3();
                [d.x, d.y, d.z, 0.0]
            }));
        }
        self.gpu.queue.write_buffer(&self.offsets_buffer, 0, bytemuck::cast_slice(&self.offsets_scratch));

        for (i, view) in frame.views.iter().enumerate() {
            let uniform = ViewUniform {
                view_proj: self.view_proj(&view.camera, view.size).to_cols_array_2d(),
                sun: [sun_dir.x, sun_dir.y, sun_dir.z, self.look.exposure],
                params: [self.look.exaggeration, self.radius as f32, self.look.sun_scale, self.look.ambient],
                index: [i as u32, chunks as u32, 0, 0],
            };
            self.gpu
                .queue
                .write_buffer(&self.uniform_buffer, i as u64 * UNIFORM_STRIDE, bytemuck::bytes_of(&uniform));
        }

        for view in frame.views {
            self.ensure_depth(view.size);
            if !self.pipelines.contains_key(&view.format) {
                return Err(format!("no pipeline was prewarmed for {:?}", view.format));
            }
        }

        let mut encoder = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        let timing_slot = self.timer.as_mut().and_then(|t| t.begin());
        let last = frame.views.len().saturating_sub(1);
        for (i, view) in frame.views.iter().enumerate() {
            let timestamp_writes = match (&self.timer, timing_slot) {
                (Some(t), Some(_)) if i == 0 || i == last => Some(wgpu::RenderPassTimestampWrites {
                    query_set: &t.query_set,
                    beginning_of_pass_write_index: (i == 0).then_some(0),
                    end_of_pass_write_index: (i == last).then_some(1),
                }),
                _ => None,
            };
            let depth_view = &self.depth[&view.size].1;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("planet view"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: view.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines[&view.format]);
            pass.set_bind_group(0, &self.bind_group, &[(i as u64 * UNIFORM_STRIDE) as u32]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
        if let (Some(t), Some(slot)) = (&self.timer, timing_slot) {
            t.resolve(&mut encoder, slot);
        }
        self.gpu.queue.submit([encoder.finish()]);
        if let (Some(t), Some(slot)) = (&self.timer, timing_slot) {
            t.after_submit(slot);
        }
        let gpu_ms = self.timer.as_mut().and_then(|t| {
            t.collect(&self.gpu.device);
            t.latest_ms
        });
        Ok(FrameStats { gpu_ms, cpu_ms: start.elapsed().as_secs_f64() * 1e3 })
    }

    /// Blocks until the GPU has finished all submitted work, then returns the GPU time of the
    /// latest frame. For benchmarks and tests; interactive code should never wait.
    pub fn finish(&mut self) -> Result<Option<f64>, String> {
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU wait failed: {e}"))?;
        Ok(self.timer.as_mut().and_then(|t| t.collect(&self.gpu.device)))
    }

    fn view_proj(&self, camera: &Camera, size: (u32, u32)) -> Mat4 {
        // Render space: camera at the origin, world-aligned axes. Only rotation remains.
        let view = Mat4::from_quat(camera.orientation.as_quat().conjugate());
        let altitude = (camera.position.length() - self.radius).max(1.0);
        let near = (altitude * 0.02).clamp(0.05, 50_000.0) as f32;
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        reversed_infinite_perspective(camera.fov_y, aspect, near) * view
    }

    fn ensure_depth(&mut self, size: (u32, u32)) {
        if self.depth.contains_key(&size) {
            return;
        }
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        self.depth.insert(size, (texture, view));
    }

    /// Drops depth buffers for sizes no longer in use (call after a window resize).
    pub fn forget_size(&mut self, size: (u32, u32)) {
        self.depth.remove(&size);
    }

    /// Renders one view offscreen and reads it back as RGBA8 (sRGB).
    pub fn render_to_image(&mut self, camera: Camera, time: f64, width: u32, height: u32) -> Result<image::RgbaImage, String> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        self.render(&FrameDesc { time, views: &[ViewDesc { camera, target: &view, format, size: (width, height) }] })?;

        self.read_rgba8(&texture)
    }

    /// Reads a 4-byte-per-pixel colour texture (RGBA8 or BGRA8, sRGB or not) back as RGBA8.
    /// The texture needs `COPY_SRC`. Blocks until the GPU is done.
    pub fn read_rgba8(&self, texture: &wgpu::Texture) -> Result<image::RgbaImage, String> {
        let (width, height) = (texture.width(), texture.height());
        let swap_rb = match texture.format().remove_srgb_suffix() {
            wgpu::TextureFormat::Rgba8Unorm => false,
            wgpu::TextureFormat::Bgra8Unorm => true,
            other => return Err(format!("read_rgba8: unsupported format {other:?}")),
        };
        let row = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(height) },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.gpu.queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.expect("readback map failed"));
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU wait failed: {e}"))?;
        let data = readback.get_mapped_range(..).map_err(|e| format!("mapping readback: {e:?}"))?;
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            let start = (y * row) as usize;
            pixels.extend_from_slice(&data[start..start + (width * 4) as usize]);
        }
        drop(data);
        readback.unmap();
        if swap_rb {
            pixels.as_chunks_mut::<4>().0.iter_mut().for_each(|p| p.swap(0, 2));
        }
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

/// GPU frame timing with render-pass timestamp queries, read back a few frames later without
/// stalling.
///
/// Not used on Metal. Measured on the M3 Max (wgpu 31): render-pass timestamps, sampled at
/// start-of-vertex / end-of-fragment, come back with end before begin in most frames, and
/// bracketing the frame with one-thread compute passes gives out-of-order or implausibly small
/// values (Metal overlaps encoders that have no dependency). A wrong number is worse than
/// none, so Metal reports no GPU time; see `first-light bench` for wall-clock timing.
struct GpuTimer {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    slots: Vec<(wgpu::Buffer, Arc<AtomicU8>)>,
    period_ns: f64,
    latest_ms: Option<f64>,
}

const SLOT_FREE: u8 = 0;
const SLOT_PENDING: u8 = 1;
const SLOT_READY: u8 = 2;

impl GpuTimer {
    fn new(device: &wgpu::Device, period_ns: f32) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("frame timestamps"), ty: wgpu::QueryType::Timestamp, count: 2 });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp resolve"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let slots = (0..4)
            .map(|_| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp readback"),
                    size: 16,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                (buffer, Arc::new(AtomicU8::new(SLOT_FREE)))
            })
            .collect();
        Self { query_set, resolve, slots, period_ns: period_ns as f64, latest_ms: None }
    }


    fn begin(&mut self) -> Option<usize> {
        self.slots.iter().position(|(_, s)| s.load(Ordering::Acquire) == SLOT_FREE)
    }

    fn resolve(&self, encoder: &mut wgpu::CommandEncoder, slot: usize) {
        encoder.resolve_query_set(&self.query_set, 0..2, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.slots[slot].0, 0, 16);
    }

    fn after_submit(&self, slot: usize) {
        let (buffer, state) = &self.slots[slot];
        state.store(SLOT_PENDING, Ordering::Release);
        let state = state.clone();
        buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            state.store(if r.is_ok() { SLOT_READY } else { SLOT_FREE }, Ordering::Release);
        });
    }

    /// Reads back every finished slot. Returns the newest fresh measurement, if any.
    fn collect(&mut self, device: &wgpu::Device) -> Option<f64> {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut fresh = None;
        for (buffer, state) in &self.slots {
            if state.load(Ordering::Acquire) == SLOT_READY {
                if let Ok(view) = buffer.get_mapped_range(..) {
                    let t: &[u64] = bytemuck::cast_slice(&view);
                    log::debug!("timestamps {} {}", t[0], t[1]);
                    if t[1] < t[0] {
                        log::warn!("GPU timestamps out of order ({} > {}); sample dropped", t[0], t[1]);
                    }
                    if t[1] >= t[0] {
                        let ms = (t[1] - t[0]) as f64 * self.period_ns / 1e6;
                        self.latest_ms = Some(ms);
                        fresh = Some(ms);
                    }
                }
                buffer.unmap();
                state.store(SLOT_FREE, Ordering::Release);
            }
        }
        fresh
    }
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
