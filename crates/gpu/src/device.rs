use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{Error, Result};
use crate::memory::{MemoryPool, MemoryReport, SharedTracker};
use crate::tables::{TableLimits, TableStats, Tables};
use crate::timer::{TimerPool, TimerReport};

/// wgpu features the binding model cannot work without (decision 0003 §4).
pub(crate) const REQUIRED_WGPU: wgpu::Features = wgpu::Features::TEXTURE_BINDING_ARRAY
    .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING)
    .union(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY);

bitflags::bitflags! {
    /// Optional capabilities, in our terms. Features choose their path from these.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Features: u64 {
        /// GPU timestamps are enabled *and* trusted on this backend (not on Metal; see `timer`).
        const TIMESTAMPS = 1 << 0;
        const TEXTURE_INT64_ATOMIC = 1 << 1;
        const SHADER_INT64 = 1 << 2;
        const SHADER_INT64_ATOMIC_MIN_MAX = 1 << 3;
        const TEXTURE_ATOMIC = 1 << 4;
        const SUBGROUP = 1 << 5;
        /// Push constants, used for per-draw data (decision 0003 §3).
        const IMMEDIATES = 1 << 6;
        const MULTI_DRAW_INDIRECT_COUNT = 1 << 7;
        const INDIRECT_FIRST_INSTANCE = 1 << 8;
        const SHADER_F16 = 1 << 9;
        const FLOAT32_FILTERABLE = 1 << 10;
        const TEXTURE_COMPRESSION_BC = 1 << 11;
        const TEXTURE_COMPRESSION_ASTC = 1 << 12;
    }
}

impl Default for Features {
    fn default() -> Self {
        Features::empty()
    }
}

const FEATURE_MAP: [(Features, wgpu::Features); 12] = [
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
];

fn optional_wgpu() -> wgpu::Features {
    FEATURE_MAP.iter().fold(wgpu::Features::TIMESTAMP_QUERY, |acc, (_, w)| acc | *w)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
    Metal,
    Vulkan,
    Dx12,
    Gl,
    BrowserWebGpu,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceType {
    Integrated,
    Discrete,
    Virtual,
    Cpu,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterInfo {
    pub name: String,
    pub backend: Backend,
    pub device_type: DeviceType,
    pub driver: String,
}

/// The limits callers plan against (a subset of the adapter's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_buffer_size: u64,
    pub max_storage_binding_size: u64,
    pub max_texture_dimension_2d: u32,
    pub max_texture_array_layers: u32,
    pub max_immediate_size: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_vertex_buffers: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Caps {
    pub adapter: AdapterInfo,
    pub features: Features,
    pub limits: Limits,
    pub tables: TableLimits,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PowerPreference {
    #[default]
    HighPerformance,
    LowPower,
}

#[derive(Clone, Debug, Default)]
pub struct DeviceDesc {
    pub label: String,
    pub power: PowerPreference,
    pub tables: TableLimits,
    /// Optional features the caller cannot do without; creation fails if any is missing.
    pub required: Features,
}

/// Which hardware queue a submission is meant for. wgpu has one queue, so all three go to it
/// today; the tag keeps the information a native path would need (decision 0002 §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueKind {
    Graphics,
    Compute,
    Transfer,
}

/// A submission, numbered by `gpu` from 1.
#[derive(Clone, Debug)]
pub struct Submission {
    pub number: u64,
    pub(crate) raw: Option<wgpu::SubmissionIndex>,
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
    pub(crate) belts: Mutex<Vec<wgpu::util::StagingBelt>>,
    pub(crate) timers: Mutex<TimerPool>,
}

/// The GPU device: creates every resource and submits work. Cheap to clone.
#[derive(Clone)]
pub struct Device {
    pub(crate) shared: Arc<Shared>,
}

impl Device {
    /// Creates an instance, adapter and device. Backends can be restricted with the
    /// `WGPU_BACKEND` environment variable.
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
        if timestamps_trusted {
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
        let timers = TimerPool::new(
            timestamps_trusted,
            if timestamps_trusted {
                "timestamps enabled (render- and compute-pass begin/end)"
            } else if timestamps_supported {
                "disabled on Metal: pass timestamps measured out of order on the M3 Max (lab/first-light README)"
            } else {
                "the adapter has no timestamp queries"
            },
            queue.get_timestamp_period() as f64,
        );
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
                belts: Mutex::new(Vec::new()),
                timers: Mutex::new(timers),
            }),
        })
    }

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
        self.shared.tables.lock().expect("tables poisoned").layout.clone()
    }

    /// Submits an encoder's work.
    pub fn submit(&self, queue: QueueKind, encoder: crate::Encoder) -> Submission {
        let _ = queue; // one wgpu queue today (decision 0002 §5)
        let (cmd, belt, timing) = encoder.finish();
        let number = self.shared.submitted.fetch_add(1, Ordering::AcqRel) + 1;
        let raw = self.shared.queue.submit([cmd]);
        let completed = self.shared.completed.clone();
        self.shared.queue.on_submitted_work_done(move || {
            completed.fetch_max(number, Ordering::AcqRel);
        });
        if let Some(mut belt) = belt {
            belt.recall();
            self.shared.belts.lock().expect("belts poisoned").push(belt);
        }
        if let Some(t) = timing {
            self.shared.timers.lock().expect("timers poisoned").submitted(t, number);
        }
        self.maintain();
        Submission { number, raw }
    }

    /// Non-blocking housekeeping: runs completion callbacks, collects timer results.
    pub fn maintain(&self) {
        let _ = self.shared.device.poll(wgpu::PollType::Poll);
        self.shared.timers.lock().expect("timers poisoned").collect();
    }

    /// Blocks until `submission` has finished on the GPU.
    pub fn wait(&self, submission: &Submission) -> Result<()> {
        self.shared
            .device
            .poll(wgpu::PollType::Wait { submission_index: submission.raw.clone(), timeout: None })
            .map_err(|e| Error::DeviceLost(e.to_string()))?;
        self.maintain();
        Ok(())
    }

    /// Blocks until all submitted work has finished.
    pub fn wait_idle(&self) -> Result<()> {
        self.shared
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::DeviceLost(e.to_string()))?;
        self.maintain();
        Ok(())
    }

    /// Submissions made so far, and how many of them the GPU has finished.
    pub fn submission_counts(&self) -> (u64, u64) {
        (self.shared.submitted.load(Ordering::Acquire), self.shared.completed.load(Ordering::Acquire))
    }

    /// GPU errors nobody captured since the last call (normally programming errors).
    pub fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut *self.shared.errors.lock().expect("errors poisoned"))
    }

    /// `Some(reason)` once the device has been lost.
    pub fn lost(&self) -> Option<String> {
        self.shared.lost.lock().expect("lost poisoned").clone()
    }

    pub fn memory_report(&self) -> MemoryReport {
        self.shared.memory.lock().expect("memory poisoned").report()
    }

    /// Sets (or clears) a pool's budget. Creations that would exceed it fail with `OverBudget`.
    pub fn set_budget(&self, pool: MemoryPool, bytes: Option<u64>) {
        self.shared.memory.lock().expect("memory poisoned").set_budget(pool, bytes);
    }

    pub fn table_stats(&self) -> TableStats {
        self.shared.tables.lock().expect("tables poisoned").stats()
    }

    /// The latest GPU pass times that have come back (a few submissions old), or why there are none.
    pub fn timer_report(&self) -> TimerReport {
        self.shared.timers.lock().expect("timers poisoned").latest()
    }

    /// Runs `f` inside validation and out-of-memory error scopes and turns a captured error into
    /// `Error::Creation`.
    pub(crate) fn scoped<T>(&self, what: &'static str, label: &str, f: impl FnOnce() -> T) -> Result<T> {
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
            why: "bindless tables (decision 0003); the no-bindless fallback is not built yet",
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
