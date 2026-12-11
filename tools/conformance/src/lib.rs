//! GPU conformance for crates that may not depend on `gpu` themselves: level-0 crates such as
//! `precision` cannot, even through dev-dependencies (architecture §4, rule 1). Their GPU tests
//! and benches live here, beside the levels.
//!
//! Each test compares the GPU against the crate's CPU mirror: bit for bit where the crate
//! promises it on the backend under test, and against the documented error bound everywhere.
//! Only Metal (M3 Max) has run them so far.

use gpu::*;

/// A device for tests and benches.
pub fn device() -> Device {
    Device::new(&DeviceDesc { label: "conformance".into(), ..Default::default() }).expect("a GPU with bindless support")
}

/// `source` with the precision WGSL library appended, so line numbers in `source` stay its own.
pub fn with_precision(source: &str) -> String {
    format!("{source}\n{}", precision::WGSL)
}

/// One input of a compute run, bound at group 1 in order.
pub enum Input<'a> {
    Storage(&'a [u8]),
    Uniform(&'a [u8]),
}

/// Runs entry point `main` of `source` (precision library appended) as `workgroups`
/// workgroups of the size the shader declares. Inputs are bound at group 1, bindings 0.., and
/// a read-write storage array of `out_words` u32 follows them. Returns that array.
pub fn compute(device: &Device, source: &str, inputs: &[Input], out_words: usize, workgroups: u32) -> Result<Vec<u32>> {
    let mut entries: Vec<BindingKind> = inputs
        .iter()
        .map(|i| match i {
            Input::Storage(_) => BindingKind::Storage { read_only: true },
            Input::Uniform(_) => BindingKind::Uniform,
        })
        .collect();
    entries.push(BindingKind::Storage { read_only: false });
    let layout = device.create_binding_layout(&BindingLayoutDesc { label: "conformance", entries: &entries })?;
    let shader = device.create_shader(&ShaderDesc { label: "conformance", source: &with_precision(source) })?;
    let pipeline =
        device.create_compute_pipeline(&ComputePipelineDesc { label: "conformance", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 })?;
    let buffers: Vec<Buffer> = inputs
        .iter()
        .map(|i| {
            let (bytes, usage) = match i {
                Input::Storage(b) => (*b, BufferUsage::STORAGE),
                Input::Uniform(b) => (*b, BufferUsage::UNIFORM),
            };
            device.create_buffer_init(&BufferDesc { label: "conformance input", size: 0, usage, pool: MemoryPool::BUFFERS }, bytes)
        })
        .collect::<Result<_>>()?;
    let size = (out_words * 4) as u64;
    let out = device.create_buffer(&BufferDesc {
        label: "conformance output",
        size,
        usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        pool: MemoryPool::BUFFERS,
    })?;
    let mut bindings: Vec<Binding> = buffers.iter().map(Binding::Buffer).collect();
    bindings.push(Binding::Buffer(&out));
    let set = device.create_binding_set(&layout, &bindings)?;
    let mut enc = device.encoder("conformance");
    {
        let mut pass = enc.compute_pass("conformance", false);
        pass.set_pipeline(&pipeline);
        pass.set_binding_set(1, &set);
        pass.dispatch(workgroups, 1, 1);
    }
    device.submit(QueueKind::Compute, enc);
    let bytes = device.read_buffer(&out, 0, size)?;
    Ok(bytemuck::cast_slice(&bytes).to_vec())
}

/// Deterministic xorshift for test data.
pub struct Rng(pub u64);

impl Rng {
    pub fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn signed(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }
    pub fn vec(&mut self, scale: f64) -> glam::DVec3 {
        glam::DVec3::new(self.signed(), self.signed(), self.signed()) * scale
    }
    pub fn below(&mut self, n: u32) -> u32 {
        ((self.unit() * n as f64) as u32).min(n - 1)
    }
}

/// Spacing of f32 values at `v`.
pub fn ulp(v: f32) -> f64 {
    let a = v.abs();
    (f32::from_bits(a.to_bits() + 1) - a) as f64
}

/// A reversed-Z perspective projection with an infinite far plane (column-major, depth 1 at
/// `near`, falling toward 0 with distance), as the renderer uses (plan D4).
pub fn reversed_infinite_perspective(fov_y: f32, aspect: f32, near: f32) -> glam::Mat4 {
    let f = 1.0 / (fov_y / 2.0).tan();
    glam::Mat4::from_cols(
        glam::Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, f, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 0.0, -1.0),
        glam::Vec4::new(0.0, 0.0, near, 0.0),
    )
}
