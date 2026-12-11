use std::fmt;

/// Everything `gpu` can report. Messages from wgpu are carried as text, so no wgpu type
/// leaks through the error (decision 0002).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// No adapter matched the request.
    NoAdapter(String),
    /// The adapter lacks features the binding model or the caller requires.
    MissingFeatures {
        /// Names of the missing features: wgpu flag names for the binding model's own needs,
        /// [`Features`](crate::Features) names for the caller's `DeviceDesc::required`.
        missing: Vec<String>,
        /// What needs them.
        why: &'static str,
    },
    /// The device request failed.
    DeviceRequest(String),
    /// A descriptor broke one of our rules before reaching wgpu.
    Invalid(String),
    /// Shader compilation failed. `messages` already has line numbers relative to the caller's
    /// source (the prelude's lines are subtracted).
    Shader {
        /// The shader's label.
        label: String,
        /// Compiler messages, one per line.
        messages: String,
    },
    /// wgpu rejected a creation call (validation or out of memory).
    Creation {
        /// Kind of object (`"buffer"`, `"texture"`, `"render pipeline"`, …).
        what: &'static str,
        /// The object's label.
        label: String,
        /// wgpu's error text.
        message: String,
    },
    /// A memory pool's budget would be exceeded.
    OverBudget {
        /// The pool's name (`MemoryPool.0`).
        pool: &'static str,
        /// Bytes the refused creation asked for.
        requested: u64,
        /// Bytes already in use in the pool.
        used: u64,
        /// The pool's budget in bytes.
        budget: u64,
    },
    /// A bindless table is full.
    TableFull {
        /// `"textures_2d"` or `"samplers"`.
        table: &'static str,
        /// The table's capacity in slots (`TableLimits`), placeholder included.
        capacity: u32,
    },
    /// Surface creation or configuration failed.
    Surface(String),
    /// Reading data back from the GPU failed.
    Readback(String),
    /// The device was lost. Every object from it is unusable.
    DeviceLost(String),
}

/// `std::result::Result` with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NoAdapter(m) => write!(f, "no GPU adapter: {m}"),
            Error::MissingFeatures { missing, why } => {
                write!(f, "GPU lacks required features {}: {why}", missing.join(", "))
            }
            Error::DeviceRequest(m) => write!(f, "device request failed: {m}"),
            Error::Invalid(m) => write!(f, "invalid request: {m}"),
            Error::Shader { label, messages } => write!(f, "shader '{label}' failed to compile:\n{messages}"),
            Error::Creation { what, label, message } => write!(f, "creating {what} '{label}' failed: {message}"),
            Error::OverBudget { pool, requested, used, budget } => write!(
                f,
                "memory pool '{pool}' over budget: {requested} bytes requested, {used} of {budget} in use"
            ),
            Error::TableFull { table, capacity } => write!(f, "bindless table '{table}' is full ({capacity} slots)"),
            Error::Surface(m) => write!(f, "surface: {m}"),
            Error::Readback(m) => write!(f, "readback: {m}"),
            Error::DeviceLost(m) => write!(f, "device lost: {m}"),
        }
    }
}

impl std::error::Error for Error {}
