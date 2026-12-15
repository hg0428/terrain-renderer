use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::memory::{MemoryPool, MemoryReport, SharedTracker};
use crate::tables::{TableLimits, TableStats, Tables};
use crate::timer::{MarkerBegin, PassTime, SubmissionTime, TimerMode, TimerPool, TimerStatus};

/// wgpu features the binding model cannot work without (decision 0003 §4).
pub(crate) const REQUIRED_WGPU: wgpu::Features = wgpu::Features::TEXTURE_BINDING_ARRAY
    .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING)
    .union(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY);

bitflags::bitflags! {
    /// Optional capabilities, in our terms. Features choose their path from these.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Features: u64 {
        /// Per-pass GPU timestamps will be taken: the backend's are trusted (not Metal's; see
        /// `TimerStatus`) and `DeviceDesc::timing` is `Auto`. Per-submission times don't depend
        /// on this.
        const TIMESTAMPS = 1 << 0;
        /// 64-bit integer atomics on storage textures. No `Format` uses it yet.
        const TEXTURE_INT64_ATOMIC = 1 << 1;
        /// `i64` and `u64` in shaders.
        const SHADER_INT64 = 1 << 2;
        /// `atomicMin` and `atomicMax` on 64-bit integers in storage buffers.
        const SHADER_INT64_ATOMIC_MIN_MAX = 1 << 3;
        /// Atomics on 32-bit integer storage textures.
        const TEXTURE_ATOMIC = 1 << 4;
        /// Subgroup (wave/SIMD-group) operations in shaders.
        const SUBGROUP = 1 << 5;
        /// Push constants, used for per-draw data (decision 0003 §3).
        const IMMEDIATES = 1 << 6;
        /// Indirect multi-draw with the draw count read from a GPU buffer.
        const MULTI_DRAW_INDIRECT_COUNT = 1 << 7;
        /// Non-zero `first_instance` in indirect draw arguments.
        const INDIRECT_FIRST_INSTANCE = 1 << 8;
        /// `f16` in shaders (`enable f16;`).
        const SHADER_F16 = 1 << 9;
        /// Linear filtering of 32-bit float textures (`R32Float`, `Rg32Float`, `Rgba32Float`).
        const FLOAT32_FILTERABLE = 1 << 10;
        /// BC compressed textures (desktop). No `Format` uses it yet.
        const TEXTURE_COMPRESSION_BC = 1 << 11;
        /// ASTC compressed textures (mobile, Apple). No `Format` uses it yet.
        const TEXTURE_COMPRESSION_ASTC = 1 << 12;
        /// Hardware ray query: `Blas` and `Tlas`, `BindingKind::AccelerationStructure`, and
        /// `enable wgpu_ray_query;` in compute and fragment shaders. wgpu marks it experimental;
        /// `Device::new` opts in when the adapter has it.
        const RAY_QUERY = 1 << 13;
        /// Up to eight user clip distances per vertex (`enable clip_distances;`,
        /// `@builtin(clip_distances)`): virtual shadow pages clip each draw to its page.
        const CLIP_DISTANCES = 1 << 14;
    }
}

impl Default for Features {
    fn default() -> Self {
        Features::empty()
    }
}

const FEATURE_MAP: [(Features, wgpu::Features); 14] = [
    (Features::TEXTURE_INT64_ATOMIC, wgpu::Features::TEXTURE_INT64_ATOMIC),
    (Features::SHADER_INT64, wgpu::Features::SHADER_INT64),
    (Features::SHADER_INT64_ATOMIC_MIN_MAX, wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX),
    (Features::TEXTURE_ATOMIC, wgpu::Features::TEXTURE_ATOMIC),
    (Features::SUBGROUP, wgpu::Features::SUBGROUP),
    (Features::IMMEDIATES, wgpu::Features::IMMEDIATES),
    (Features::MULTI_DRAW_INDIRECT_COUNT, wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
    (Features::INDIRECT_FIRST_INSTANCE, wgpu::Features::INDIRECT_FIRST_INSTANCE),
    (Features::SHADER_F16, wgpu::Features::SHADER_F16),
    (Features::FLOAT32_FILTERABLE, wgpu::Features::FLOAT32_FILTERABLE),
    (Features::TEXTURE_COMPRESSION_BC, wgpu::Features::TEXTURE_COMPRESSION_BC),
    (Features::TEXTURE_COMPRESSION_ASTC, wgpu::Features::TEXTURE_COMPRESSION_ASTC),
    (Features::RAY_QUERY, wgpu::Features::EXPERIMENTAL_RAY_QUERY),
    (Features::CLIP_DISTANCES, wgpu::Features::CLIP_DISTANCES),
];

fn optional_wgpu() -> wgpu::Features {
    FEATURE_MAP.iter().fold(wgpu::Features::TIMESTAMP_QUERY, |acc, (_, w)| acc | *w)
}

/// The graphics API wgpu runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
    /// Apple Metal.
    Metal,
    /// Vulkan.
    Vulkan,
    /// Direct3D 12.
    Dx12,
    /// OpenGL / OpenGL ES.
    Gl,
    /// The browser's WebGPU.
    BrowserWebGpu,
    /// Anything wgpu adds later (or its no-op backend).
    Other,
}

/// What kind of GPU the adapter is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceType {
    /// Shares memory with the CPU (Apple silicon, most laptops' iGPUs).
    Integrated,
    /// Has its own memory.
    Discrete,
    /// A virtualized GPU.
    Virtual,
    /// A software rasterizer.
    Cpu,
    /// Unknown.
    Other,
}

/// Identifies the adapter, for logs and reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterInfo {
    /// The adapter's name as the driver reports it (e.g. "Apple M3 Max").
    pub name: String,
    /// The graphics API in use.
    pub backend: Backend,
    /// What kind of GPU it is.
    pub device_type: DeviceType,
    /// Driver name and version, where the backend reports them (may be empty).
    pub driver: String,
}

/// The limits callers plan against (a subset of the adapter's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest buffer, in bytes.
    pub max_buffer_size: u64,
    /// Largest storage-buffer binding, in bytes (also bounds a `Pool`'s capacity).
    pub max_storage_binding_size: u64,
    /// Largest width or height of a 2D texture, in texels.
    pub max_texture_dimension_2d: u32,
    /// Most layers in an array texture.
    pub max_texture_array_layers: u32,
    /// Most immediate bytes the device allows. Pipelines are held to `MAX_IMMEDIATE_SIZE`
    /// regardless.
    pub max_immediate_size: u32,
    /// Largest workgroup size in x, in invocations.
    pub max_compute_workgroup_size_x: u32,
    /// Most invocations in one workgroup (x × y × z).
    pub max_compute_invocations_per_workgroup: u32,
    /// Most workgroups in each dimension of one dispatch.
    pub max_compute_workgroups_per_dimension: u32,
    /// Most vertex buffers a render pipeline may use.
    pub max_vertex_buffers: u32,
}

/// What the device can do (`Device::caps`). Fixed for the device's lifetime.
#[derive(Clone, Debug, PartialEq)]
pub struct Caps {
    /// The adapter the device was created on.
    pub adapter: AdapterInfo,
    /// Optional features enabled on the device. `Device::new` enables every one the adapter
    /// has; a host device (`interop`) has what the host enabled.
    pub features: Features,
    /// The limits callers plan against.
    pub limits: Limits,
    /// The bindless table capacities the device was created with.
    pub tables: TableLimits,
}

/// Which adapter `Device::new` asks for when there are several.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PowerPreference {
    /// The fastest GPU (a discrete one, if present).
    #[default]
    HighPerformance,
    /// The most power-efficient GPU (an integrated one, if present).
    LowPower,
}

/// What GPU timing a device does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Timing {
    /// Per-submission times wherever the backend allows, and per-pass times where timestamps
    /// are trusted.
    #[default]
    Auto,
    /// No timing work at all.
    Off,
}

/// Describes a device for `Device::new`. The default suits most callers.
#[derive(Clone, Debug, Default)]
pub struct DeviceDesc {
    /// Debug label for the wgpu device.
    pub label: String,
    /// Which adapter to prefer.
    pub power: PowerPreference,
    /// Bindless table capacities. Creation fails with `Error::Invalid` if they exceed the
    /// device's binding-array limits.
    pub tables: TableLimits,
    /// Optional features the caller cannot do without; creation fails if any is missing.
    pub required: Features,
    /// What GPU timing to do.
    pub timing: Timing,
}

/// Which hardware queue a submission is meant for. wgpu has one queue, so all three go to it
/// today; the tag keeps the information a native path would need (decision 0002 §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueKind {
    /// Render passes (and anything else).
    Graphics,
    /// Compute-only work.
    Compute,
    /// Copies and uploads only.
    Transfer,
}

/// A submission, numbered by `gpu` from 1.
#[derive(Clone)]
pub struct Submission {
    /// Position in submission order, from 1. Matches `SubmissionTime::number`.
    pub number: u64,
    pub(crate) raw: Option<wgpu::SubmissionIndex>,
}

impl std::fmt::Debug for Submission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Submission").field("number", &self.number).finish_non_exhaustive()
    }
}

pub(crate) struct Shared {
    pub(crate) instance: wgpu::Instance,
    pub(crate) adapter: wgpu::Adapter,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) caps: Caps,
    pub(crate) tables: Mutex<Tables>,
    pub(crate) memory: SharedTracker,
    pub(crate) submitted: AtomicU64,
    pub(crate) completed: Arc<AtomicU64>,
    pub(crate) errors: Arc<Mutex<Vec<String>>>,
    pub(crate) lost: Arc<Mutex<Option<String>>>,
    /// Mapped staging chunks ready for reuse (`staging`).
    pub(crate) staging: crate::staging::FreeChunks,
    /// Per-encoder belts, pooled so their vectors are reused.
    pub(crate) belts: Mutex<Vec<crate::staging::Belt>>,
    pub(crate) timers: Mutex<TimerPool>,
    /// Copy of the timer mode, readable without the lock.
    pub(crate) timer_mode: TimerMode,
}

/// The GPU device: creates every resource and submits work. Cheap to clone.
#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Arc<Shared>,
}

impl std::fmt::Debug for Device {
    // No locks here: a `{:?}` inside a locked section must not deadlock.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (submitted, completed) = self.submission_counts();
        f.debug_struct("Device")
            .field("adapter", &self.shared.caps.adapter.name)
            .field("backend", &self.shared.caps.adapter.backend)
            .field("submitted", &submitted)
            .field("completed", &completed)
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Creates an instance, adapter and device. Backends can be restricted with the
    /// `WGPU_BACKEND` environment variable.
    ///
    /// Fails with `Error::NoAdapter`, `Error::MissingFeatures` (the bindless features of
    /// decision 0003 §4, or `desc.required`), `Error::Invalid` (`desc.required` contains
    /// `TIMESTAMPS`, or table capacities over the device's limits), `Error::DeviceRequest`, or
    /// `Error::Creation` if the bindless tables can't be built.
    pub fn new(desc: &DeviceDesc) -> Result<Device> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: match desc.power {
                PowerPreference::HighPerformance => wgpu::PowerPreference::HighPerformance,
                PowerPreference::LowPower => wgpu::PowerPreference::LowPower,
            },
            ..Default::default()
        }))
        .map_err(|e| Error::NoAdapter(e.to_string()))?;
        check_required(adapter.features(), desc)?;
        let available = adapter.features();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some(&desc.label),
            required_features: REQUIRED_WGPU | (available & optional_wgpu()),
            required_limits: adapter.limits(),
            // SAFETY: wgpu requires this token for EXPERIMENTAL_RAY_QUERY, which it marks
            // experimental (possible driver bugs, API may change); it is not a memory-safety
            // contract on our side. Only given when the adapter reports the feature, so devices
            // without it are created exactly as before.
            experimental_features: if available.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            ..Default::default()
        }))
        .map_err(|e| Error::DeviceRequest(e.to_string()))?;
        Self::from_parts(instance, adapter, device, queue, desc)
    }

    pub(crate) fn from_parts(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        desc: &DeviceDesc,
    ) -> Result<Device> {
        let enabled = device.features();
        check_required(enabled, desc)?;
        let wl = device.limits();
        if desc.tables.textures_2d > wl.max_binding_array_elements_per_shader_stage
            || desc.tables.samplers > wl.max_binding_array_sampler_elements_per_shader_stage
        {
            return Err(Error::Invalid(format!(
                "table capacities {:?} exceed the device's binding-array limits ({} textures, {} samplers)",
                desc.tables, wl.max_binding_array_elements_per_shader_stage, wl.max_binding_array_sampler_elements_per_shader_stage
            )));
        }
        let info = adapter.get_info();
        let backend = match info.backend {
            wgpu::Backend::Metal => Backend::Metal,
            wgpu::Backend::Vulkan => Backend::Vulkan,
            wgpu::Backend::Dx12 => Backend::Dx12,
            wgpu::Backend::Gl => Backend::Gl,
            wgpu::Backend::BrowserWebGpu => Backend::BrowserWebGpu,
            _ => Backend::Other,
        };
        let mut features = FEATURE_MAP
            .iter()
            .filter(|(_, w)| enabled.contains(*w))
            .fold(Features::empty(), |acc, (ours, _)| acc | *ours);
        let timestamps_supported = enabled.contains(wgpu::Features::TIMESTAMP_QUERY);
        let timestamps_trusted = timestamps_supported && backend != Backend::Metal;
        // Set only when per-pass timestamps will actually be taken (see the flag's doc).
        if timestamps_trusted && desc.timing == Timing::Auto {
            features |= Features::TIMESTAMPS;
        }
        let caps = Caps {
            adapter: AdapterInfo {
                name: info.name.clone(),
                backend,
                device_type: match info.device_type {
                    wgpu::DeviceType::IntegratedGpu => DeviceType::Integrated,
                    wgpu::DeviceType::DiscreteGpu => DeviceType::Discrete,
                    wgpu::DeviceType::VirtualGpu => DeviceType::Virtual,
                    wgpu::DeviceType::Cpu => DeviceType::Cpu,
                    _ => DeviceType::Other,
                },
                driver: format!("{} {}", info.driver, info.driver_info).trim().to_string(),
            },
            features,
            limits: Limits {
                max_buffer_size: wl.max_buffer_size,
                max_storage_binding_size: wl.max_storage_buffer_binding_size,
                max_texture_dimension_2d: wl.max_texture_dimension_2d,
                max_texture_array_layers: wl.max_texture_array_layers,
                max_immediate_size: wl.max_immediate_size,
                max_compute_workgroup_size_x: wl.max_compute_workgroup_size_x,
                max_compute_invocations_per_workgroup: wl.max_compute_invocations_per_workgroup,
                max_compute_workgroups_per_dimension: wl.max_compute_workgroups_per_dimension,
                max_vertex_buffers: wl.max_vertex_buffers,
            },
            tables: desc.tables,
        };

        let errors: Arc<Mutex<Vec<String>>> = Default::default();
        {
            let errors = errors.clone();
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                log::error!("uncaptured GPU error: {e}");
                if let Ok(mut v) = errors.lock() {
                    v.push(e.to_string());
                }
            }));
        }
        let lost: Arc<Mutex<Option<String>>> = Default::default();
        {
            let lost = lost.clone();
            device.set_device_lost_callback(move |reason, message| {
                log::error!("GPU device lost ({reason:?}): {message}");
                if let Ok(mut l) = lost.lock() {
                    *l = Some(format!("{reason:?}: {message}"));
                }
            });
        }
        let tables = {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let tables = Tables::new(&device, &queue, desc.tables);
            if let Some(e) = pollster::block_on(scope.pop()) {
                return Err(Error::Creation { what: "bindless tables", label: desc.label.clone(), message: e.to_string() });
            }
            tables
        };
        let on = desc.timing == Timing::Auto;
        let mode = TimerMode { markers: on && backend == Backend::Metal, pass_timestamps: on && timestamps_trusted };
        let note = match (on, backend == Backend::Metal, timestamps_trusted) {
            (false, _, _) => "timing off (DeviceDesc::timing)",
            (true, true, _) => "per-submission times from Metal command-buffer markers; no per-pass times (pass timestamps are wrong on Metal, lab/timing-spike)",
            (true, false, true) => "per-pass timestamps and per-submission spans (unverified on this backend)",
            (true, false, false) => "no timing: the adapter has no timestamp queries",
        };
        let timers = TimerPool::new(mode, note, queue.get_timestamp_period() as f64);
        Ok(Device {
            shared: Arc::new(Shared {
                instance,
                adapter,
                device,
                queue,
                caps,
                tables: Mutex::new(tables),
                memory: Default::default(),
                submitted: AtomicU64::new(0),
                completed: Arc::new(AtomicU64::new(0)),
                errors,
                lost,
                staging: Default::default(),
                belts: Mutex::new(Vec::new()),
                timer_mode: timers.mode(),
                timers: Mutex::new(timers),
            }),
        })
    }

    /// What this device can do.
    pub fn caps(&self) -> &Caps {
        &self.shared.caps
    }

    pub(crate) fn raw(&self) -> &wgpu::Device {
        &self.shared.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.shared.queue
    }

    pub(crate) fn tables_layout(&self) -> wgpu::BindGroupLayout {
        crate::sync::lock(&self.shared.tables).layout.clone()
    }

    /// Submits an encoder's work and returns its number. Never fails: on a lost device the work
    /// is dropped but still numbered, and `wait` reports the loss.
    pub fn submit(&self, queue: QueueKind, encoder: crate::Encoder) -> Submission {
        let _ = queue; // one wgpu queue today (decision 0002 §5)
        let (cmd, belt, timing, label) = encoder.finish();
        let number = self.shared.submitted.fetch_add(1, Ordering::AcqRel) + 1;
        if self.alive().is_err() {
            // Nothing can run on a lost device; the caller learns of it from `wait` or `lost`.
            return Submission { number, raw: None };
        }
        let markers = self.shared.timer_mode.markers;
        let before = if markers { MarkerBegin::commit(&self.shared.queue) } else { None };
        let raw = self.shared.queue.submit([cmd]);
        let markers = before.and_then(|b| b.finish(&self.shared.queue));
        let completed = self.shared.completed.clone();
        self.shared.queue.on_submitted_work_done(move || {
            completed.fetch_max(number, Ordering::AcqRel);
        });
        if let Some(mut belt) = belt {
            belt.recall(&self.shared.staging);
            crate::sync::lock(&self.shared.belts).push(belt);
        }
        if markers.is_some() || timing.is_some() {
            crate::sync::lock(&self.shared.timers).submitted(number, label, markers, timing);
        }
        self.maintain();
        Submission { number, raw }
    }

    /// Non-blocking housekeeping: runs completion callbacks, collects timer results.
    pub fn maintain(&self) {
        let _ = self.poll(wgpu::PollType::Poll);
        crate::sync::lock(&self.shared.timers).collect();
    }

    /// Blocks until `submission` has finished on the GPU.
    pub fn wait(&self, submission: &Submission) -> Result<()> {
        self.alive()?;
        self.poll(wgpu::PollType::Wait { submission_index: submission.raw.clone(), timeout: None })?;
        self.maintain();
        Ok(())
    }

    /// Blocks until all submitted work has finished.
    pub fn wait_idle(&self) -> Result<()> {
        self.alive()?;
        self.poll(wgpu::PollType::wait_indefinitely())?;
        crate::sync::lock(&self.shared.timers).wait_for_markers();
        self.maintain();
        Ok(())
    }

    /// Submissions made so far, and how many of them the GPU has finished.
    pub fn submission_counts(&self) -> (u64, u64) {
        (self.shared.submitted.load(Ordering::Acquire), self.shared.completed.load(Ordering::Acquire))
    }

    /// Records a misuse of the API that was ignored instead of panicking. It comes back from
    /// `take_errors` like a GPU validation error.
    pub(crate) fn report_misuse(&self, message: String) {
        log::error!("{message}");
        crate::sync::lock(&self.shared.errors).push(message);
    }

    /// GPU errors nobody captured since the last call (normally programming errors).
    pub fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut *crate::sync::lock(&self.shared.errors))
    }

    /// Destroys the device: every resource becomes invalid and the device reports itself lost,
    /// exactly as after a driver reset. For shutdown, and for testing loss handling.
    pub fn destroy(&self) {
        self.shared.device.destroy();
        // wgpu reports the loss through its callback when the device is next polled.
        let _ = self.poll(wgpu::PollType::Poll);
    }

    /// Polls wgpu. wgpu's `Device::poll` panics on any device error other than a timeout
    /// (`handle_error_fatal` in wgpu 31's `backend/wgpu_core.rs`), which a driver reset during a
    /// wait can raise. That panic is caught and becomes `DeviceLost`, and the device is marked
    /// lost. wgpu-core has already returned its error when the panic is raised, so none of its
    /// state is mid-update. With `panic = "abort"` there is nothing to catch and the process
    /// ends (README, known gaps). `destroy` does not reach this path, so it is untested.
    pub(crate) fn poll(&self, ty: wgpu::PollType) -> Result<()> {
        let device = &self.shared.device;
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| device.poll(ty))) {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(e)) => Err(Error::DeviceLost(e.to_string())),
            Err(panic) => {
                let message = panic
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| panic.downcast_ref::<&str>().copied())
                    .unwrap_or("wgpu panicked while polling");
                let reason = format!("device error while polling: {message}");
                crate::sync::lock(&self.shared.lost).get_or_insert_with(|| reason.clone());
                Err(Error::DeviceLost(reason))
            }
        }
    }

    /// `Err(DeviceLost)` once the device has been lost. wgpu keeps handing out (dead) objects
    /// after a loss, so every creation, wait and readback checks this first.
    pub(crate) fn alive(&self) -> Result<()> {
        match crate::sync::lock(&self.shared.lost).as_ref() {
            Some(reason) => Err(Error::DeviceLost(reason.clone())),
            None => Ok(()),
        }
    }

    /// `Some(reason)` once the device has been lost.
    pub fn lost(&self) -> Option<String> {
        crate::sync::lock(&self.shared.lost).clone()
    }

    /// Releases mapped staging chunks beyond `keep_bytes`, returning how many bytes were freed.
    /// Staging grows to the largest upload burst seen; call this after a burst (a level load).
    pub fn trim_staging(&self, keep_bytes: u64) -> u64 {
        crate::staging::trim(&self.shared.staging, keep_bytes)
    }

    /// Bytes and object counts per memory pool, as requested (not the driver's real usage).
    pub fn memory_report(&self) -> MemoryReport {
        crate::sync::lock(&self.shared.memory).report()
    }

    /// Sets (or clears) a pool's budget. Creations that would exceed it fail with `OverBudget`.
    pub fn set_budget(&self, pool: MemoryPool, bytes: Option<u64>) {
        crate::sync::lock(&self.shared.memory).set_budget(pool, bytes);
    }

    /// Bindless table usage and rebuild cost.
    pub fn table_stats(&self) -> TableStats {
        crate::sync::lock(&self.shared.tables).stats()
    }

    /// What timing this device does, and why.
    pub fn timer_status(&self) -> TimerStatus {
        crate::sync::lock(&self.shared.timers).status()
    }

    /// GPU time of submission `number`, once it has come back. The latest 1024 completed
    /// submissions are kept.
    pub fn submission_time(&self, number: u64) -> Option<SubmissionTime> {
        crate::sync::lock(&self.shared.timers).submission_time(number)
    }

    /// The most recent submission whose time has come back.
    pub fn latest_submission_time(&self) -> Option<SubmissionTime> {
        crate::sync::lock(&self.shared.timers).latest_submission_time()
    }

    /// Fills `out` with the per-pass times of the latest submission that had timed passes, and
    /// returns that submission's number. Empty where pass timestamps aren't trusted.
    pub fn pass_times(&self, out: &mut Vec<PassTime>) -> Option<u64> {
        crate::sync::lock(&self.shared.timers).pass_times(out)
    }

    /// Runs `f` inside validation and out-of-memory error scopes and turns a captured error into
    /// `Error::Creation`.
    pub(crate) fn scoped<T>(&self, what: &'static str, label: &str, f: impl FnOnce() -> T) -> Result<T> {
        self.alive()?;
        let oom = self.shared.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.shared.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = f();
        let v = pollster::block_on(validation.pop());
        let o = pollster::block_on(oom.pop());
        match v.or(o) {
            Some(e) => Err(Error::Creation { what, label: label.to_string(), message: e.to_string() }),
            None => Ok(value),
        }
    }
}

fn check_required(available: wgpu::Features, desc: &DeviceDesc) -> Result<()> {
    let missing_wgpu = REQUIRED_WGPU - available;
    if !missing_wgpu.is_empty() {
        return Err(Error::MissingFeatures {
            missing: missing_wgpu.iter_names().map(|(n, _)| n.to_string()).collect(),
            why: "bindless tables (see crates/gpu/README.md); the no-bindless fallback is not built yet",
        });
    }
    let missing: Vec<String> = FEATURE_MAP
        .iter()
        .filter(|(ours, w)| desc.required.contains(*ours) && !available.contains(*w))
        .map(|(ours, _)| format!("{ours:?}"))
        .collect();
    if desc.required.contains(Features::TIMESTAMPS) {
        return Err(Error::Invalid("TIMESTAMPS cannot be required: it depends on whether the backend's timestamps are trusted".into()));
    }
    if !missing.is_empty() {
        return Err(Error::MissingFeatures { missing, why: "required by the caller (DeviceDesc::required)" });
    }
    Ok(())
}
