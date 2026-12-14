//! GPU real-time renderer for the valley-fog experiment.
//!
//! The production candidate is a frame-graph-shaped compute sequence: validation opaque
//! depth/radiance generation, a quarter-resolution participating-medium pass terminated by that
//! opaque depth, and a full-resolution bilateral composite with sparse per-pixel refinement.
//! A direct full-resolution control entry is retained only for ablations. The atmosphere lookup
//! tables are shared lighting data; fog density/optical depth are the same baked inputs the CPU
//! validation mirror reads.

use std::time::Instant;

use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use glam::Vec3;
use gpu::{
    AddressMode, Binding, BindingKind, BindingLayout, BindingLayoutDesc, BindingSet, Buffer,
    BufferDesc, BufferUsage, ComputePipeline, ComputePipelineDesc, Device, DeviceDesc, Encoder,
    Filter, Format, MemoryPool, QueueKind, SampleKind, Sampler, SamplerDesc, StorageAccess,
    Texture, TextureDesc, TextureDimension, TextureUsage,
};
use lighting::atmosphere::{MULTISCATTERING_LUT_SIZE, TRANSMITTANCE_LUT_SIZE};
use render_core::ShaderLibrary;
use render_core::shaders::atmosphere::AtmosphereGpu;
use shaders::compose::Link;

use crate::medium::{
    AEROSOL_EXTINCTION, AEROSOL_SCALE_HEIGHT, AEROSOL_SCATTERING_ALBEDO, DENSITY_X, DENSITY_Y,
    DENSITY_Z, FOG_BACKWARD_G, FOG_EXTINCTION, FOG_FORWARD_G, FOG_FORWARD_WEIGHT, FOG_MAX, FOG_MIN,
    FOG_MS_VERTICAL_ATTENUATION, FOG_MULTIPLE_SCATTERING, FOG_SCATTERING_ALBEDO, FOG_VERTICAL_STEP,
    HEIGHT_X, HEIGHT_Z, INVERSION_TOP, LIGHT_X, LIGHT_Y, LIGHT_Z, NOISE_N, NOISE_TILE,
    TERRAIN_BLOCK_CELLS, TERRAIN_BLOCK_X, TERRAIN_BLOCK_Z, WORLD_MIN_X, WORLD_MIN_Z, WORLD_SIZE_X,
    WORLD_SIZE_Z,
};
use crate::reference::{CpuAtmosphereLuts, IntegratorSettings};
use crate::scene::{Camera, DemoScene};

/// Errors the isolated renderer reports. The text keeps the underlying shader/compiler detail:
/// these are developer-facing diagnostics, not user-facing strings.
#[derive(Debug)]
pub enum Error {
    /// GPU creation, validation, memory or readback failure.
    Gpu(gpu::Error),
    /// WESL/WGSL composition or compilation failure.
    Shader(String),
    /// Invalid host input.
    Invalid(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Gpu(e) => write!(f, "{e}"),
            Error::Shader(e) => write!(f, "{e}"),
            Error::Invalid(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<gpu::Error> for Error {
    fn from(value: gpu::Error) -> Self {
        Error::Gpu(value)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BakeParams {
    atmosphere: u32,
    sampler: u32,
    steps: u32,
    dirs: u32,
}

/// Runtime render parameters, exactly matching `RenderParams` in fog.wesl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct RenderParamsGpu {
    camera_pos_exposure: [f32; 4],
    camera_right_tanx: [f32; 4],
    camera_up_tany: [f32; 4],
    camera_forward_heightmax: [f32; 4],
    sun_dir: [f32; 4],
    sun_illuminance: [f32; 4],
    step_lengths: [f32; 4],
    valley_strengths: [f32; 4],
    size_counts: [u32; 4],
    sample_counts: [u32; 4],
    surface_counts: [u32; 4],
    spatial_counts: [u32; 4],
    numerical_controls: [f32; 4],
    shadow_right_minu: [f32; 4],
    shadow_up_minv: [f32; 4],
    shadow_forward_mindepth: [f32; 4],
    shadow_misc: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<RenderParamsGpu>() == 272);

fn fmt_f32(v: f32) -> String {
    // Rust Debug keeps a decimal point for finite integral floats, which WGSL requires.
    format!("{v:?}")
}

fn fog_link() -> Link {
    Link::new("valley_fog::fog")
        .constant("WORLD_MIN_X", fmt_f32(WORLD_MIN_X))
        .constant("WORLD_MIN_Z", fmt_f32(WORLD_MIN_Z))
        .constant("WORLD_SIZE_X", fmt_f32(WORLD_SIZE_X))
        .constant("WORLD_SIZE_Z", fmt_f32(WORLD_SIZE_Z))
        .constant("HEIGHT_X", format!("{HEIGHT_X}u"))
        .constant("HEIGHT_Z", format!("{HEIGHT_Z}u"))
        .constant("TERRAIN_BLOCK_CELLS", format!("{TERRAIN_BLOCK_CELLS}u"))
        .constant("TERRAIN_BLOCK_X", format!("{TERRAIN_BLOCK_X}u"))
        .constant("TERRAIN_BLOCK_Z", format!("{TERRAIN_BLOCK_Z}u"))
        .constant("FOG_VERTICAL_STEP", fmt_f32(FOG_VERTICAL_STEP))
        .constant("NOISE_TILE", fmt_f32(NOISE_TILE))
        .constant("INVERSION_TOP", fmt_f32(INVERSION_TOP))
        .constant("FOG_EXTINCTION", fmt_f32(FOG_EXTINCTION))
        .constant("FOG_SCATTERING_ALBEDO", fmt_f32(FOG_SCATTERING_ALBEDO))
        .constant("AEROSOL_EXTINCTION", fmt_f32(AEROSOL_EXTINCTION))
        .constant(
            "AEROSOL_SCATTERING_ALBEDO",
            fmt_f32(AEROSOL_SCATTERING_ALBEDO),
        )
        .constant("AEROSOL_SCALE_HEIGHT", fmt_f32(AEROSOL_SCALE_HEIGHT))
        .constant("FOG_FORWARD_G", fmt_f32(FOG_FORWARD_G))
        .constant("FOG_BACKWARD_G", fmt_f32(FOG_BACKWARD_G))
        .constant("FOG_FORWARD_WEIGHT", fmt_f32(FOG_FORWARD_WEIGHT))
        .constant("FOG_MULTIPLE_SCATTERING", fmt_f32(FOG_MULTIPLE_SCATTERING))
        .constant(
            "FOG_MS_VERTICAL_ATTENUATION",
            fmt_f32(FOG_MS_VERTICAL_ATTENUATION),
        )
        .constant("FOG_MIN_X", fmt_f32(FOG_MIN.x))
        .constant("FOG_MIN_Y", fmt_f32(FOG_MIN.y))
        .constant("FOG_MIN_Z", fmt_f32(FOG_MIN.z))
        .constant("FOG_MAX_X", fmt_f32(FOG_MAX.x))
        .constant("FOG_MAX_Y", fmt_f32(FOG_MAX.y))
        .constant("FOG_MAX_Z", fmt_f32(FOG_MAX.z))
}

fn shader_library() -> ShaderLibrary {
    let mut shaders = ShaderLibrary::new();
    shaders.add("lighting::atmosphere", lighting::gpu::ATMOSPHERE_WGSL);
    shaders.add(
        "lighting::atmosphere_bake",
        lighting::gpu::ATMOSPHERE_BAKE_WGSL,
    );
    shaders.add("valley_fog::fog", include_str!("fog.wesl"));
    shaders
}

fn compile(
    shaders: &mut ShaderLibrary,
    device: &Device,
    label: &str,
    link: &Link,
) -> Result<gpu::Shader> {
    shaders
        .shader(device, label, link)
        .map_err(|e| Error::Shader(e.to_string()))
}

struct AtmosphereTables {
    transmittance: Texture,
    multiscattering: Texture,
    cpu: CpuAtmosphereLuts,
}

fn read_lut(device: &Device, texture: &Texture, width: u32, height: u32) -> Result<Vec<Vec3>> {
    let row_bytes = width * 8;
    let pitch = row_bytes.div_ceil(256) * 256;
    let size = pitch as u64 * height as u64;
    let copy = device.create_buffer(&BufferDesc {
        label: "atmosphere lut readback",
        size,
        usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        pool: MemoryPool::STAGING,
    })?;
    let mut encoder = device.encoder("atmosphere lut copy");
    let actual_pitch = encoder.copy_texture_layer_to_buffer(texture, 0, 0, &copy)?;
    device.submit(QueueKind::Transfer, encoder);
    let bytes = device.read_buffer(&copy, 0, size)?;
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let row = (y * actual_pitch) as usize;
        for x in 0..width {
            let at = row + x as usize * 8;
            let c = &bytes[at..at + 8];
            let r = half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            let g = half::f16::from_bits(u16::from_le_bytes([c[2], c[3]])).to_f32();
            let b = half::f16::from_bits(u16::from_le_bytes([c[4], c[5]])).to_f32();
            out.push(Vec3::new(r, g, b));
        }
    }
    Ok(out)
}

fn bake_atmosphere_tables(
    device: &Device,
    shaders: &mut ShaderLibrary,
    atmosphere_buffer: &Buffer,
    lut_sampler: &Sampler,
) -> Result<AtmosphereTables> {
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE | TextureUsage::COPY_SRC;
    let transmittance = device.create_texture(&TextureDesc {
        label: "valley fog transmittance lut",
        width: TRANSMITTANCE_LUT_SIZE.0,
        height: TRANSMITTANCE_LUT_SIZE.1,
        depth_or_layers: 1,
        mip_levels: 1,
        dimension: TextureDimension::D2Array,
        format: Format::Rgba16Float,
        usage,
        pool: MemoryPool::TEXTURES,
    })?;
    let multiscattering = device.create_texture(&TextureDesc {
        label: "valley fog multiscattering lut",
        width: MULTISCATTERING_LUT_SIZE.0,
        height: MULTISCATTERING_LUT_SIZE.1,
        depth_or_layers: 1,
        mip_levels: 1,
        dimension: TextureDimension::D2Array,
        format: Format::Rgba16Float,
        usage,
        pool: MemoryPool::TEXTURES,
    })?;

    let bake_shader = compile(
        shaders,
        device,
        "atmosphere bake",
        &Link::new("lighting::atmosphere_bake"),
    )?;
    let storage_texture = BindingKind::StorageTexture {
        format: Format::Rgba16Float,
        access: StorageAccess::WriteOnly,
        dimension: TextureDimension::D2Array,
    };
    let trans_layout = device.create_binding_layout(&BindingLayoutDesc {
        label: "transmittance bake",
        entries: &[BindingKind::Storage { read_only: true }, storage_texture],
    })?;
    let multi_layout = device.create_binding_layout(&BindingLayoutDesc {
        label: "multiscattering bake",
        entries: &[
            BindingKind::Storage { read_only: true },
            BindingKind::Texture {
                sample: SampleKind::Float { filterable: true },
                dimension: TextureDimension::D2Array,
            },
            storage_texture,
        ],
    })?;
    let trans_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        label: "transmittance bake",
        shader: &bake_shader,
        entry: "transmittance_lut",
        sets: &[&trans_layout],
        immediate_size: std::mem::size_of::<BakeParams>() as u32,
    })?;
    let multi_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        label: "multiscattering bake",
        shader: &bake_shader,
        entry: "multiscattering_lut",
        sets: &[&multi_layout],
        immediate_size: std::mem::size_of::<BakeParams>() as u32,
    })?;
    let trans_set = device.create_binding_set(
        &trans_layout,
        &[
            Binding::Buffer(atmosphere_buffer),
            Binding::Texture(transmittance.view()),
        ],
    )?;
    let multi_set = device.create_binding_set(
        &multi_layout,
        &[
            Binding::Buffer(atmosphere_buffer),
            Binding::Texture(transmittance.view()),
            Binding::Texture(multiscattering.view()),
        ],
    )?;

    let mut encoder = device.encoder("atmosphere lut bake");
    {
        let mut pass = encoder.compute_pass("transmittance lut", true);
        pass.set_pipeline(&trans_pipeline);
        pass.set_binding_set(1, &trans_set);
        pass.set_immediates(
            0,
            bytes_of(&BakeParams {
                atmosphere: 0,
                sampler: 0,
                steps: 2048,
                dirs: 0,
            }),
        );
        pass.dispatch(
            TRANSMITTANCE_LUT_SIZE.0.div_ceil(8),
            TRANSMITTANCE_LUT_SIZE.1.div_ceil(8),
            1,
        );
    }
    {
        let mut pass = encoder.compute_pass("multiscattering lut", true);
        pass.set_pipeline(&multi_pipeline);
        pass.set_binding_set(1, &multi_set);
        pass.set_immediates(
            0,
            bytes_of(&BakeParams {
                atmosphere: 0,
                sampler: lut_sampler.id().index(),
                steps: 32,
                dirs: 256,
            }),
        );
        pass.dispatch(
            MULTISCATTERING_LUT_SIZE.0.div_ceil(8),
            MULTISCATTERING_LUT_SIZE.1.div_ceil(8),
            1,
        );
    }
    let submission = device.submit(QueueKind::Compute, encoder);
    device.wait(&submission)?;

    let cpu = CpuAtmosphereLuts {
        transmittance: read_lut(
            device,
            &transmittance,
            TRANSMITTANCE_LUT_SIZE.0,
            TRANSMITTANCE_LUT_SIZE.1,
        )?,
        multiscattering: read_lut(
            device,
            &multiscattering,
            MULTISCATTERING_LUT_SIZE.0,
            MULTISCATTERING_LUT_SIZE.1,
        )?,
    };
    Ok(AtmosphereTables {
        transmittance,
        multiscattering,
        cpu,
    })
}

/// One rendered frame plus honest timing measurements.
pub struct RenderOutput {
    /// Linear RGB in nits before exposure, row-major.
    pub pixels: Vec<Vec3>,
    /// Full-resolution sparse-refinement decisions carried in output alpha for validation.
    pub edge_mask: Vec<bool>,
    /// CPU wall time spent encoding/submitting before the blocking wait.
    pub submit_cpu_ms: f64,
    /// Wall time of submit plus blocking wait, excluding output readback.
    pub submit_wall_ms: f64,
    /// CPU wall time spent in the output readback copy after GPU completion.
    pub readback_wall_ms: f64,
    /// Compute-pass GPU timestamp where the backend reports one.
    pub pass_gpu_ms: Option<f64>,
    /// Total memory attributed to the device pools at the end of the render.
    pub memory_bytes: u64,
}

/// GPU renderer and its long-lived resources.
pub struct GpuRenderer {
    device: Device,
    direct_pipeline: ComputePipeline,
    depth_pipeline: ComputePipeline,
    volume_pipeline: ComputePipeline,
    composite_pipeline: ComputePipeline,
    layout: BindingLayout,
    atmosphere_buffer: Buffer,
    tables: AtmosphereTables,
    noise_texture: Texture,
    noise_sampler: Sampler,
    density_texture: Texture,
    density_sampler: Sampler,
    lighting_texture: Texture,
    lut_sampler: Sampler,
    height_buffer: Buffer,
    terrain_block_buffer: Buffer,
    sun_shadow_buffer: Buffer,
    params_buffer: Buffer,
    output_buffer: Option<Buffer>,
    medium_inscatter_buffer: Option<Buffer>,
    medium_transdepth_buffer: Option<Buffer>,
    surface_depth_buffer: Option<Buffer>,
    surface_color_buffer: Option<Buffer>,
    output_set: Option<BindingSet>,
    output_width: u32,
    output_height: u32,
    output_divisor: u32,
}

impl GpuRenderer {
    /// Creates the device, uploads the scene and bakes the production atmosphere LUTs.
    pub fn new(scene: &DemoScene) -> Result<Self> {
        let device = Device::new(&DeviceDesc {
            label: "valley fog".into(),
            ..Default::default()
        })?;
        let mut shaders = shader_library();

        let atmosphere_gpu = AtmosphereGpu::from(&scene.atmosphere);
        let atmosphere_buffer = device.create_buffer_init(
            &BufferDesc {
                label: "atmosphere",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            bytes_of(&atmosphere_gpu),
        )?;
        let lut_sampler = device.create_sampler(&SamplerDesc {
            label: "lut clamp linear",
            address: AddressMode::Clamp,
            ..Default::default()
        })?;
        let tables =
            bake_atmosphere_tables(&device, &mut shaders, &atmosphere_buffer, &lut_sampler)?;

        let noise_f16: Vec<half::f16> = scene
            .noise
            .iter()
            .copied()
            .map(half::f16::from_f32)
            .collect();
        let noise_texture = device.create_texture(&TextureDesc {
            label: "tiled valley noise",
            width: NOISE_N as u32,
            height: NOISE_N as u32,
            depth_or_layers: NOISE_N as u32,
            mip_levels: 1,
            dimension: TextureDimension::D3,
            format: Format::R16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            pool: MemoryPool::TEXTURES,
        })?;
        device.write_texture(&noise_texture, 0, cast_slice(&noise_f16))?;
        let noise_sampler = device.create_sampler(&SamplerDesc {
            label: "noise repeat linear",
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Nearest,
            address: AddressMode::Repeat,
            anisotropy: 1,
        })?;

        let density_texture = device.create_texture(&TextureDesc {
            label: "baked valley density",
            width: DENSITY_X as u32,
            height: DENSITY_Y as u32,
            depth_or_layers: DENSITY_Z as u32,
            mip_levels: 1,
            dimension: TextureDimension::D3,
            format: Format::Rg16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            pool: MemoryPool::TEXTURES,
        })?;
        device.write_texture(&density_texture, 0, cast_slice(&scene.density.data))?;
        let density_sampler = device.create_sampler(&SamplerDesc {
            label: "density clamp linear",
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Filter::Nearest,
            address: AddressMode::Clamp,
            anisotropy: 1,
        })?;

        let lighting_texture = device.create_texture(&TextureDesc {
            label: "baked valley optical depth",
            width: LIGHT_X as u32,
            height: LIGHT_Y as u32,
            depth_or_layers: LIGHT_Z as u32,
            mip_levels: 1,
            dimension: TextureDimension::D3,
            format: Format::Rgba16Float,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            pool: MemoryPool::TEXTURES,
        })?;
        device.write_texture(&lighting_texture, 0, cast_slice(&scene.lighting.data))?;
        let height_buffer = device.create_buffer_init(
            &BufferDesc {
                label: "heightfield",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            cast_slice(&scene.heightfield.heights),
        )?;
        let terrain_block_buffer = device.create_buffer_init(
            &BufferDesc {
                label: "terrain traversal block bounds",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            cast_slice(&scene.heightfield.block_minmax),
        )?;
        let sun_shadow_buffer = device.create_buffer_init(
            &BufferDesc {
                label: "sun terrain shadow depth",
                size: 0,
                usage: BufferUsage::STORAGE,
                pool: MemoryPool::BUFFERS,
            },
            cast_slice(&scene.sun_shadow.depth),
        )?;

        let params_buffer = device.create_buffer(&BufferDesc {
            label: "render params",
            size: std::mem::size_of::<RenderParamsGpu>() as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        })?;

        let layout = device.create_binding_layout(&BindingLayoutDesc {
            label: "valley fog render",
            entries: &[
                BindingKind::Storage { read_only: true },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D2Array,
                },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D2Array,
                },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D3,
                },
                BindingKind::Sampler { filtering: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D3,
                },
                BindingKind::Sampler { filtering: true },
                BindingKind::Texture {
                    sample: SampleKind::Float { filterable: true },
                    dimension: TextureDimension::D3,
                },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
                BindingKind::Storage { read_only: false },
                BindingKind::Storage { read_only: false },
                BindingKind::Storage { read_only: true },
                BindingKind::Storage { read_only: false },
            ],
        })?;
        let fog_shader = compile(&mut shaders, &device, "valley fog", &fog_link())?;
        let direct_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: "valley fog direct full-resolution control",
            shader: &fog_shader,
            entry: "render",
            sets: &[&layout],
            immediate_size: 0,
        })?;
        let depth_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: "valley fog validation opaque depth",
            shader: &fog_shader,
            entry: "depth_prepass",
            sets: &[&layout],
            immediate_size: 0,
        })?;
        let volume_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: "valley fog low-resolution volume",
            shader: &fog_shader,
            entry: "volume",
            sets: &[&layout],
            immediate_size: 0,
        })?;
        let composite_pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
            label: "valley fog full-resolution composite",
            shader: &fog_shader,
            entry: "composite",
            sets: &[&layout],
            immediate_size: 0,
        })?;

        Ok(Self {
            device,
            direct_pipeline,
            depth_pipeline,
            volume_pipeline,
            composite_pipeline,
            layout,
            atmosphere_buffer,
            tables,
            noise_texture,
            noise_sampler,
            density_texture,
            density_sampler,
            lighting_texture,
            lut_sampler,
            height_buffer,
            terrain_block_buffer,
            sun_shadow_buffer,
            params_buffer,
            output_buffer: None,
            medium_inscatter_buffer: None,
            medium_transdepth_buffer: None,
            surface_depth_buffer: None,
            surface_color_buffer: None,
            output_set: None,
            output_width: 0,
            output_height: 0,
            output_divisor: 0,
        })
    }

    /// CPU-readable copies of the same production LUTs this renderer uses.
    pub fn cpu_luts(&self) -> &CpuAtmosphereLuts {
        &self.tables.cpu
    }

    /// Device memory report, for the experiment's cost table.
    pub fn memory_bytes(&self) -> u64 {
        self.device.memory_report().total_bytes
    }

    /// The underlying gpu device (tests use it for error checks and timing status).
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn ensure_output(&mut self, width: u32, height: u32, divisor: u32) -> Result<(u32, u32)> {
        let divisor = divisor.max(1);
        let low_width = width.div_ceil(divisor).max(1);
        let low_height = height.div_ceil(divisor).max(1);
        if self.output_width == width
            && self.output_height == height
            && self.output_divisor == divisor
            && self.output_buffer.is_some()
            && self.output_set.is_some()
        {
            return Ok((low_width, low_height));
        }
        let pixels = width * height;
        let low_pixels = low_width * low_height;
        let output = self.device.create_buffer(&BufferDesc {
            label: "valley fog output",
            size: pixels as u64 * 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })?;
        let medium_inscatter = self.device.create_buffer(&BufferDesc {
            label: "valley fog low-resolution inscatter",
            size: low_pixels as u64 * 8,
            usage: BufferUsage::STORAGE,
            pool: MemoryPool::BUFFERS,
        })?;
        let medium_transdepth = self.device.create_buffer(&BufferDesc {
            label: "valley fog low-resolution transmittance depth",
            size: low_pixels as u64 * 8,
            usage: BufferUsage::STORAGE,
            pool: MemoryPool::BUFFERS,
        })?;
        let surface_depth = self.device.create_buffer(&BufferDesc {
            label: "valley fog validation opaque depth",
            size: pixels as u64 * 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            pool: MemoryPool::BUFFERS,
        })?;
        let surface_color = self.device.create_buffer(&BufferDesc {
            label: "valley fog validation opaque radiance",
            size: pixels as u64 * 16,
            usage: BufferUsage::STORAGE,
            pool: MemoryPool::BUFFERS,
        })?;
        let set = self.device.create_binding_set(
            &self.layout,
            &[
                Binding::Buffer(&self.atmosphere_buffer),
                Binding::Texture(self.tables.transmittance.view()),
                Binding::Texture(self.tables.multiscattering.view()),
                Binding::Texture(self.noise_texture.view()),
                Binding::Sampler(&self.noise_sampler),
                Binding::Buffer(&self.height_buffer),
                Binding::Buffer(&self.params_buffer),
                Binding::Buffer(&output),
                Binding::Texture(self.density_texture.view()),
                Binding::Sampler(&self.density_sampler),
                Binding::Texture(self.lighting_texture.view()),
                Binding::Buffer(&self.terrain_block_buffer),
                Binding::Buffer(&medium_inscatter),
                Binding::Buffer(&medium_transdepth),
                Binding::Buffer(&surface_depth),
                Binding::Buffer(&self.sun_shadow_buffer),
                Binding::Buffer(&surface_color),
            ],
        )?;
        self.output_buffer = Some(output);
        self.medium_inscatter_buffer = Some(medium_inscatter);
        self.medium_transdepth_buffer = Some(medium_transdepth);
        self.surface_depth_buffer = Some(surface_depth);
        self.surface_color_buffer = Some(surface_color);
        self.output_set = Some(set);
        self.output_width = width;
        self.output_height = height;
        self.output_divisor = divisor;
        Ok((low_width, low_height))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_render_params(
        &self,
        scene: &DemoScene,
        camera: &Camera,
        settings: &IntegratorSettings,
        width: u32,
        height: u32,
        low_width: u32,
        low_height: u32,
    ) {
        let volume_divisor = settings.volume_resolution_divisor.max(1);
        let params = RenderParamsGpu {
            camera_pos_exposure: [
                camera.position.x,
                camera.position.y,
                camera.position.z,
                settings.exposure,
            ],
            camera_right_tanx: [
                camera.right.x,
                camera.right.y,
                camera.right.z,
                camera.tan_half_x,
            ],
            camera_up_tany: [camera.up.x, camera.up.y, camera.up.z, camera.tan_half_y],
            camera_forward_heightmax: [
                camera.forward.x,
                camera.forward.y,
                camera.forward.z,
                scene.heightfield.max_height,
            ],
            sun_dir: [
                scene.sun_direction.x,
                scene.sun_direction.y,
                scene.sun_direction.z,
                0.0,
            ],
            sun_illuminance: [
                scene.sun_illuminance.x,
                scene.sun_illuminance.y,
                scene.sun_illuminance.z,
                0.0,
            ],
            step_lengths: [
                settings.fog_step_length,
                settings.air_step_length,
                settings.terrain_shadow_distance,
                0.0,
            ],
            valley_strengths: [
                settings.valley_strengths[0],
                settings.valley_strengths[1],
                if settings.use_baked_lighting {
                    1.0
                } else {
                    0.0
                },
                if settings.exact_volume_terrain_visibility {
                    1.0
                } else {
                    0.0
                },
            ],
            size_counts: [
                width,
                height,
                settings.max_fog_steps,
                settings.max_air_steps,
            ],
            sample_counts: [
                settings.shadow_steps,
                settings.ambient_steps,
                0,
                self.lut_sampler.id().index(),
            ],
            surface_counts: [
                settings.surface_shadow_steps,
                settings.surface_ambient_steps,
                0,
                0,
            ],
            spatial_counts: [low_width, low_height, volume_divisor, 0],
            numerical_controls: [
                settings.lowres_edge_optical_depth,
                settings.lowres_edge_luminance,
                0.0,
                0.0,
            ],
            shadow_right_minu: [
                scene.sun_shadow.right.x,
                scene.sun_shadow.right.y,
                scene.sun_shadow.right.z,
                scene.sun_shadow.min_u,
            ],
            shadow_up_minv: [
                scene.sun_shadow.up.x,
                scene.sun_shadow.up.y,
                scene.sun_shadow.up.z,
                scene.sun_shadow.min_v,
            ],
            shadow_forward_mindepth: [
                scene.sun_shadow.forward.x,
                scene.sun_shadow.forward.y,
                scene.sun_shadow.forward.z,
                scene.sun_shadow.min_depth,
            ],
            shadow_misc: [
                scene.sun_shadow.size_u,
                scene.sun_shadow.size_v,
                scene.sun_shadow.bias,
                scene.sun_shadow.resolution as f32,
            ],
        };
        self.device
            .write_buffer(&self.params_buffer, 0, bytes_of(&params));
    }

    fn encode_depth_pass(
        &self,
        encoder: &mut Encoder,
        output_set: &BindingSet,
        width: u32,
        height: u32,
    ) {
        let mut pass = encoder.compute_pass("valley fog validation opaque depth", true);
        pass.set_pipeline(&self.depth_pipeline);
        pass.set_binding_set(1, output_set);
        pass.dispatch(width.div_ceil(8), height.div_ceil(8), 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_volume_pass(
        &self,
        encoder: &mut Encoder,
        output_set: &BindingSet,
        width: u32,
        height: u32,
        low_width: u32,
        low_height: u32,
        divisor: u32,
    ) {
        if divisor == 1 {
            let mut pass = encoder.compute_pass("valley fog direct full-resolution control", true);
            pass.set_pipeline(&self.direct_pipeline);
            pass.set_binding_set(1, output_set);
            pass.dispatch(width.div_ceil(8), height.div_ceil(8), 1);
        } else {
            let mut pass = encoder.compute_pass("valley fog low-resolution volume", true);
            pass.set_pipeline(&self.volume_pipeline);
            pass.set_binding_set(1, output_set);
            pass.dispatch(low_width.div_ceil(8), low_height.div_ceil(8), 1);
        }
    }

    fn encode_composite_pass(
        &self,
        encoder: &mut Encoder,
        output_set: &BindingSet,
        width: u32,
        height: u32,
    ) {
        let mut pass = encoder.compute_pass("valley fog bilateral composite", true);
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_binding_set(1, output_set);
        pass.dispatch(width.div_ceil(8), height.div_ceil(8), 1);
    }

    /// Reads the validation opaque-depth input generated by the depth prepass. Production does not
    /// perform this readback; it exists so the CPU mirror consumes exactly the same depth input as
    /// the GPU instead of independently re-intersecting the validation heightfield.
    pub fn read_opaque_depth(&self, width: u32, height: u32) -> Result<Vec<f32>> {
        let Some(buffer) = &self.surface_depth_buffer else {
            return Err(Error::Invalid(
                "opaque depth buffer has not been allocated".into(),
            ));
        };
        let bytes = self
            .device
            .read_buffer(buffer, 0, (width * height) as u64 * 16)?;
        Ok(cast_slice::<u8, f32>(&bytes)
            .chunks(4)
            .map(|c| c[0])
            .collect())
    }

    /// Diagnostic split timing for the production input/volume/composite path. The submissions are serialized
    /// with host waits, so this is an attribution breakdown rather than a strictly additive or
    /// production-overlap timing model. Prefer `volume_composite_timing_ms` for marginal cost.
    pub fn split_timing_ms(
        &mut self,
        scene: &DemoScene,
        camera: &Camera,
        settings: &IntegratorSettings,
        width: u32,
        height: u32,
    ) -> Result<(Option<f64>, Option<f64>, Option<f64>)> {
        let volume_divisor = settings.volume_resolution_divisor.max(1);
        let (low_width, low_height) = self.ensure_output(width, height, volume_divisor)?;
        self.write_render_params(
            scene, camera, settings, width, height, low_width, low_height,
        );
        let output_set = self.output_set.as_ref().expect("set exists").clone();

        let mut depth_encoder = self.device.encoder("valley fog opaque-depth timing");
        self.encode_depth_pass(&mut depth_encoder, &output_set, width, height);
        let depth_submission = self.device.submit(QueueKind::Compute, depth_encoder);
        self.device.wait(&depth_submission)?;
        let depth_ms = self
            .device
            .submission_time(depth_submission.number)
            .map(|t| t.gpu_ms);

        let mut volume_encoder = self.device.encoder("valley fog volume timing");
        // Even for divisor 1, measure the production-shaped volume entry reading opaque depth.
        // The direct full-frame control remains available through end-to-end rendering, but it
        // includes a private validation heightfield traversal and is not the marginal-cost control.
        {
            let mut pass =
                volume_encoder.compute_pass("valley fog volume scaling measurement", true);
            pass.set_pipeline(&self.volume_pipeline);
            pass.set_binding_set(1, &output_set);
            pass.dispatch(low_width.div_ceil(8), low_height.div_ceil(8), 1);
        }
        let volume_submission = self.device.submit(QueueKind::Compute, volume_encoder);
        self.device.wait(&volume_submission)?;
        let volume_ms = self
            .device
            .submission_time(volume_submission.number)
            .map(|t| t.gpu_ms);

        if volume_divisor == 1 {
            return Ok((depth_ms, volume_ms, Some(0.0)));
        }
        let mut composite_encoder = self.device.encoder("valley fog composite timing");
        self.encode_composite_pass(&mut composite_encoder, &output_set, width, height);
        let composite_submission = self.device.submit(QueueKind::Compute, composite_encoder);
        self.device.wait(&composite_submission)?;
        let composite_ms = self
            .device
            .submission_time(composite_submission.number)
            .map(|t| t.gpu_ms);
        Ok((depth_ms, volume_ms, composite_ms))
    }

    /// Times the production-marginal medium portion as one dependent command buffer: low-res
    /// volume followed by full-resolution composite. Unlike `split_timing_ms`, this includes any
    /// backend scheduling cost between those two passes and is the preferred marginal-cost number.
    /// The opaque input pass remains deliberately separate because production already owns it.
    pub fn volume_composite_timing_ms(
        &mut self,
        scene: &DemoScene,
        camera: &Camera,
        settings: &IntegratorSettings,
        width: u32,
        height: u32,
    ) -> Result<Option<f64>> {
        let volume_divisor = settings.volume_resolution_divisor.max(1);
        let (low_width, low_height) = self.ensure_output(width, height, volume_divisor)?;
        self.write_render_params(
            scene, camera, settings, width, height, low_width, low_height,
        );
        let output_set = self.output_set.as_ref().expect("set exists").clone();
        let mut encoder = self
            .device
            .encoder("valley fog production-marginal volume+composite timing");
        self.encode_volume_pass(
            &mut encoder,
            &output_set,
            width,
            height,
            low_width,
            low_height,
            volume_divisor,
        );
        if volume_divisor != 1 {
            self.encode_composite_pass(&mut encoder, &output_set, width, height);
        }
        let submission = self.device.submit(QueueKind::Compute, encoder);
        self.device.wait(&submission)?;
        Ok(self
            .device
            .submission_time(submission.number)
            .map(|t| t.gpu_ms))
    }

    /// Renders one frame. The same camera and integrator settings are meaningful for the CPU
    /// reference; step-count fields are the only intentional difference.
    pub fn render(
        &mut self,
        scene: &DemoScene,
        camera: &Camera,
        settings: &IntegratorSettings,
        width: u32,
        height: u32,
    ) -> Result<RenderOutput> {
        if width == 0 || height == 0 {
            return Err(Error::Invalid("render dimensions must be non-zero".into()));
        }
        let volume_divisor = settings.volume_resolution_divisor.max(1);
        // Measure host encode+submit cost, not merely the final backend submit call. The first
        // frame is discarded by the timing harness, so one-time target allocation does not skew it.
        let host_start = Instant::now();
        let (low_width, low_height) = self.ensure_output(width, height, volume_divisor)?;
        self.write_render_params(
            scene, camera, settings, width, height, low_width, low_height,
        );

        let output_buffer = self.output_buffer.as_ref().expect("output exists").clone();
        let output_set = self.output_set.as_ref().expect("set exists").clone();
        let mut encoder = self.device.encoder("valley fog frame");
        if volume_divisor != 1 {
            self.encode_depth_pass(&mut encoder, &output_set, width, height);
        }
        self.encode_volume_pass(
            &mut encoder,
            &output_set,
            width,
            height,
            low_width,
            low_height,
            volume_divisor,
        );
        if volume_divisor != 1 {
            self.encode_composite_pass(&mut encoder, &output_set, width, height);
        }
        let submission = self.device.submit(QueueKind::Compute, encoder);
        let submit_cpu_ms = host_start.elapsed().as_secs_f64() * 1000.0;
        self.device.wait(&submission)?;
        let submit_wall_ms = host_start.elapsed().as_secs_f64() * 1000.0;

        // Metal pass timestamps are deliberately distrusted by `gpu` (see its timer module), so
        // this is the command-buffer marker time for the complete direct or three-pass submission. Split
        // volume/composite diagnostics use serialized diagnostic submissions in `split_timing_ms`; the
        // combined production-marginal measurement is `volume_composite_timing_ms`.
        let pass_gpu_ms = self
            .device
            .submission_time(submission.number)
            .map(|t| t.gpu_ms);

        let readback_start = Instant::now();
        let bytes = self
            .device
            .read_buffer(&output_buffer, 0, (width * height) as u64 * 16)?;
        let readback_wall_ms = readback_start.elapsed().as_secs_f64() * 1000.0;
        let mut pixels = Vec::with_capacity((width * height) as usize);
        let mut edge_mask = Vec::with_capacity((width * height) as usize);
        for c in cast_slice::<u8, f32>(&bytes).chunks(4) {
            pixels.push(Vec3::new(c[0], c[1], c[2]));
            edge_mask.push(c[3] > 0.5);
        }
        Ok(RenderOutput {
            pixels,
            edge_mask,
            submit_cpu_ms,
            submit_wall_ms,
            readback_wall_ms,
            pass_gpu_ms,
            memory_bytes: self.memory_bytes(),
        })
    }
}
