//! Statistical height detail below a regional raster's spacing, computed on the GPU by
//! `refine.wesl`. See that file for the method and `README.md` beside this crate for the
//! measurements behind the defaults.

use std::error::Error;

use bytemuck::{Pod, Zeroable, bytes_of};
use render_core::ShaderLibrary;
use render_core::gpu::{
    Binding, BindingKind, BindingLayout, BindingLayoutDesc, Buffer, BufferDesc, BufferUsage, ComputePipeline,
    ComputePipelineDesc, Device, MemoryPool, QueueKind,
};
use render_core::shaders::compose::Link;

use terrain::regional::RegionalHeightmap;

/// Noise lattices are anchored to multiples of 2^12 m (`LATTICE_LOG2` in `refine.wesl`).
const LATTICE_M: f64 = 4096.0;

/// Times the resolved part is removed from the detail.
const PROJECTIONS: usize = 3;

/// How a raster is refined.
#[derive(Clone, Copy, Debug)]
pub struct RefineSettings {
    /// Output pixels per source pixel along each axis.
    pub factor: u32,
    /// Selects the noise. The same seed and source give the same output.
    pub seed: u32,
    /// Local rms of the added detail per metre of the source's finest-octave rms.
    pub amplitude: f32,
    /// Spectral exponent: each octave's amplitude is proportional to wavelength^H.
    pub hurst: f32,
    /// Strength of the patches that concentrate the detail (sigma of the log-normal field).
    pub patchiness: f32,
}

impl Default for RefineSettings {
    /// Calibrated on the west half of 2 m swissALTI3D around the Säntis, block-averaged to
    /// 8 m and 32 m, and checked on the east half (README). The same values
    /// serve both spacings; they are not yet checked on another site.
    fn default() -> Self {
        Self { factor: 4, seed: 1, amplitude: 0.7, hurst: 1.0, patchiness: 1.5 }
    }
}

/// A refined raster and what it was made from.
pub struct Refined {
    /// Output width and height: the source's times the factor.
    pub width: usize,
    /// See `width`.
    pub height: usize,
    /// Row-major heights in metres, north row first.
    pub heights: Vec<f32>,
    /// The interpolated source on the same grid, without detail.
    pub interpolated: Vec<f32>,
    /// Shortest and longest noise wavelength in metres.
    pub wavelengths_m: [f64; 2],
    /// Geometric-mean source spacing in metres at the raster centre.
    pub source_spacing_m: f64,
}

// Field order matches `Params` in refine.wesl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    origin_cell: [i32; 4],
    origin_frac: [f32; 4],
    frame: [f32; 4],
    offsets: [f32; 4],
    dims: [u32; 4],
    shape: [f32; 4],
    octaves: [i32; 4],
}

struct Gpu<'d> {
    device: &'d Device,
    layout: BindingLayout,
}

impl Gpu<'_> {
    fn buffer(&self, label: &str, count: usize, contents: Option<&[f32]>) -> Result<Buffer, Box<dyn Error>> {
        let desc = BufferDesc {
            label,
            size: (count * 4) as u64,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            pool: MemoryPool::BUFFERS,
        };
        Ok(match contents {
            Some(data) => self.device.create_buffer_init(&desc, bytemuck::cast_slice(data))?,
            None => self.device.create_buffer(&desc)?,
        })
    }

    fn run(&self, pipeline: &ComputePipeline, params: &Params, a: &Buffer, b: &Buffer, dst: &Buffer, size: (usize, usize)) -> Result<(), Box<dyn Error>> {
        let set = self.device.create_binding_set(&self.layout, &[Binding::Buffer(a), Binding::Buffer(b), Binding::Buffer(dst)])?;
        let mut encoder = self.device.encoder("terrain refine");
        {
            let mut pass = encoder.compute_pass("terrain refine", false);
            pass.set_pipeline(pipeline);
            pass.set_binding_set(1, &set);
            pass.set_immediates(0, bytes_of(params));
            pass.dispatch(size.0.div_ceil(16) as u32, size.1.div_ceil(16) as u32, 1);
        }
        self.device.submit(QueueKind::Compute, encoder);
        Ok(())
    }

    fn read(&self, buffer: &Buffer) -> Result<Vec<f32>, Box<dyn Error>> {
        let bytes = self.device.read_buffer(buffer, 0, buffer.size())?;
        Ok(bytemuck::pod_collect_to_vec(&bytes))
    }
}

fn rms(values: &[f32]) -> f32 {
    (values.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / values.len() as f64).sqrt() as f32
}

/// Refines `source` on the sphere of `radius_m`. Fails if the device cannot run compute
/// shaders, if the output would not fit one storage binding, or if the source spacing is
/// outside 1 m to 1 km.
pub fn refine(device: &Device, source: &RegionalHeightmap, radius_m: f64, settings: RefineSettings) -> Result<Refined, Box<dyn Error>> {
    let (width, height, samples) = source.grid();
    let n = settings.factor as usize;
    if n < 2 {
        return Err("refine: factor must be at least 2".into());
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err("refine: the source has missing samples".into());
    }
    let (out_w, out_h) = (width * n, height * n);
    let out_bytes = (out_w * out_h * 4) as u64;
    if out_bytes > device.caps().limits.max_storage_binding_size {
        return Err(format!("refine: {out_w} x {out_h} output exceeds one storage binding; refine a smaller crop").into());
    }

    let [west, south, east, north] = source.bounds_degrees();
    let (lon0, lat0) = (0.5 * (west + east), 0.5 * (south + north));
    let [dlon, dlat] = source.pixel_degrees();
    let spacing = (radius_m * lat0.to_radians().cos() * dlon.to_radians() * radius_m * dlat.to_radians()).sqrt();
    let j1 = (4.0 * spacing).log2().ceil() as i32;
    let j0 = ((2.0 * spacing / n as f64).log2().round() as i32).max(0);
    if !(1.0..=1024.0).contains(&spacing) || j0 > j1 {
        return Err(format!("refine: source spacing {spacing:.1} m is outside 1 m to 1 km").into());
    }

    let (sp, cp) = lat0.to_radians().sin_cos();
    let (sl, cl) = lon0.to_radians().sin_cos();
    let origin = [cp * cl, cp * sl, sp].map(|d| d * radius_m);
    let cell = origin.map(|p| (p / LATTICE_M).floor());
    let mut params = Params {
        origin_cell: [cell[0] as i32, cell[1] as i32, cell[2] as i32, 0],
        origin_frac: [
            (origin[0] - cell[0] * LATTICE_M) as f32,
            (origin[1] - cell[1] * LATTICE_M) as f32,
            (origin[2] - cell[2] * LATTICE_M) as f32,
            radius_m as f32,
        ],
        frame: [sp as f32, cp as f32, sl as f32, cl as f32],
        offsets: [
            (west - lon0).to_radians() as f32,
            (north - lat0).to_radians() as f32,
            (dlon / n as f64).to_radians() as f32,
            (dlat / n as f64).to_radians() as f32,
        ],
        dims: [width as u32, height as u32, settings.factor, settings.seed],
        shape: [settings.amplitude, settings.hurst, settings.patchiness, 1.0],
        octaves: [j0, j1, 0, 0],
    };

    let mut shaders = ShaderLibrary::new();
    material::add_modules(&mut shaders);
    shaders.add("lab::refine", include_str!("refine.wesl"));
    let shader = shaders.shader(device, "terrain refine", &Link::new("lab::refine"))?;
    let storage = |read_only| BindingKind::Storage { read_only };
    let layout = device.create_binding_layout(&BindingLayoutDesc {
        label: "terrain refine",
        entries: &[storage(true), storage(true), storage(false)],
    })?;
    let pipeline = |entry| {
        device.create_compute_pipeline(&ComputePipelineDesc { label: entry, shader: &shader, entry, sets: &[&layout], immediate_size: size_of::<Params>() as u32 })
    };
    let [highpass, window, block, patches, detail, remove, scale, compose, interpolate] = [
        "rough_highpass",
        "rough_window",
        "block_mean",
        "noise_patches",
        "noise_detail",
        "remove_resolved",
        "scale_detail",
        "compose",
        "interpolate",
    ]
    .map(pipeline);
    let gpu = Gpu { device, layout };

    let src_size = (width, height);
    let out_size = (out_w, out_h);
    let src = gpu.buffer("terrain refine source", width * height, Some(samples))?;
    let (src_a, src_b) = (gpu.buffer("terrain refine rho", width * height, None)?, gpu.buffer("terrain refine blocks", width * height, None)?);
    let (x, y) = (gpu.buffer("terrain refine x", out_w * out_h, None)?, gpu.buffer("terrain refine y", out_w * out_h, None)?);

    // rho on the source grid: src_b = high-pass, then src_a = its windowed rms.
    gpu.run(&highpass?, &params, &src, &src, &src_b, src_size)?;
    gpu.run(&window?, &params, &src_b, &src_b, &src_a, src_size)?;
    // g, normalised by its rms.
    gpu.run(&patches?, &params, &src, &src, &x, out_size)?;
    params.shape[3] = rms(&gpu.read(&x)?);
    gpu.run(&detail?, &params, &x, &x, &y, out_size)?;
    // P[N exp(sigma g)], normalised by its rms.
    let (block, remove) = (block?, remove?);
    gpu.run(&block, &params, &y, &y, &src_b, src_size)?;
    gpu.run(&remove, &params, &y, &src_b, &x, out_size)?;
    params.shape[3] = rms(&gpu.read(&x)?);
    gpu.run(&scale?, &params, &x, &src_a, &y, out_size)?;
    // D = P[C rho ...]. Catmull-Rom of block means does not return those means, so one
    // removal leaves part of each block's mean; repeating it converges (README).
    for _ in 0..PROJECTIONS {
        gpu.run(&block, &params, &y, &y, &src_b, src_size)?;
        gpu.run(&remove, &params, &y, &src_b, &x, out_size)?;
        let mut copy = gpu.device.encoder("terrain refine copy");
        copy.copy_buffer(&x, 0, &y, 0, x.size());
        gpu.device.submit(QueueKind::Compute, copy);
    }
    gpu.run(&compose?, &params, &x, &src, &y, out_size)?;
    let heights = gpu.read(&y)?;
    gpu.run(&interpolate?, &params, &x, &src, &y, out_size)?;
    let interpolated = gpu.read(&y)?;
    if let Some(error) = device.take_errors().into_iter().next() {
        return Err(format!("refine: {error}").into());
    }
    Ok(Refined {
        width: out_w,
        height: out_h,
        heights,
        interpolated,
        wavelengths_m: [f64::from(j0).exp2(), f64::from(j1).exp2()],
        source_spacing_m: spacing,
    })
}
