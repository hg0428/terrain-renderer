//! Errors from building, compiling and executing a frame.

/// Why a frame could not be executed. Nothing was submitted; pooled and persistent resources
/// are kept.
#[derive(Debug)]
pub enum GraphError {
    /// The frame is malformed: a write to a read-only resource, a read before any write, an
    /// attachment of the wrong size, an access to an undeclared resource.
    Invalid(String),
    /// Creating a resource failed (over budget, device lost).
    Gpu(gpu::Error),
    /// A pass's runner failed.
    Pass {
        /// The pass's name.
        pass: &'static str,
        /// What the runner reported.
        message: String,
    },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::Invalid(m) => write!(f, "invalid frame graph: {m}"),
            GraphError::Gpu(e) => write!(f, "graph resource: {e}"),
            GraphError::Pass { pass, message } => write!(f, "pass '{pass}': {message}"),
        }
    }
}

impl std::error::Error for GraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GraphError::Gpu(e) => Some(e),
            _ => None,
        }
    }
}

impl From<gpu::Error> for GraphError {
    fn from(e: gpu::Error) -> Self {
        GraphError::Gpu(e)
    }
}

/// What a pass runner returns on failure: any error. The graph wraps it in
/// [`GraphError::Pass`] with the pass's name.
pub type PassError = Box<dyn std::error::Error + Send + Sync + 'static>;
