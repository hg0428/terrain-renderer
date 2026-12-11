//! The renderer's shader library: modules every feature can import, and compiled shaders cached
//! by link key.
//!
//! Modules, besides [`shaders::compose::Library::standard`]:
//! - `gpu`: the bindless tables and their accessors ([`gpu::PRELUDE`]): `import gpu::tex2d_sample_grad;`.
//! - `render_core::view`: the group-1 view and frame constants ([`crate::gpu_view::WGSL`]).
//!
//! Features add their own in `register` ([`ShaderLibrary::add`]) and compile with
//! [`ShaderLibrary::shader`]. Every name a module uses is imported, prelude included: linked
//! shaders are compiled standalone (wesl resolves names in every module but the root, so an
//! unimported prelude call in a library module would not link).
//! Linking runs on the calling thread for now; it takes 10–40 ms for a large shader (spike), so
//! a prewarm on the host's job system is planned with the pipeline manifest (F12).

use std::collections::HashMap;

use gpu::{Device, Reached, Shader, ShaderDesc, ShaderInfo};
use shaders::compose::{Library, Link, Linked, link};

/// See the module documentation.
#[derive(Debug)]
pub struct ShaderLibrary {
    library: Library,
    cache: HashMap<u64, (Shader, Linked)>,
}

/// Why a shader couldn't be made.
#[derive(Debug)]
#[non_exhaustive]
pub enum ShaderError {
    /// Linking failed (missing module or import, bad flag or constant).
    Link(shaders::compose::LinkError),
    /// The GPU compiler rejected the linked text. `message` names the declaration and module.
    Compile {
        /// The shader's label.
        label: String,
        /// Compiler messages with their source attribution.
        message: String,
    },
    /// A function that must not use lane operations reaches one (decision 0008 §3).
    LaneOps {
        /// The function, as `module::item`.
        function: String,
        /// Each use, with its call chain.
        uses: Vec<Reached>,
    },
    /// Anything else from the device (device lost).
    Gpu(gpu::Error),
}

impl std::fmt::Display for ShaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShaderError::Link(e) => write!(f, "shader link failed: {e}"),
            ShaderError::Compile { label, message } => write!(f, "shader '{label}' failed to compile:\n{message}"),
            ShaderError::LaneOps { function, uses } => {
                write!(f, "`{function}` must not use quad, subgroup or implicit-derivative operations, but:")?;
                for u in uses {
                    write!(f, "\n  {u}")?;
                }
                Ok(())
            }
            ShaderError::Gpu(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ShaderError {}

impl Default for ShaderLibrary {
    fn default() -> Self {
        ShaderLibrary::new()
    }
}

impl ShaderLibrary {
    /// The standard library plus `render_core::view`.
    pub fn new() -> Self {
        let mut library = Library::standard();
        library.add("gpu", gpu::PRELUDE);
        library.add("render_core::view", crate::gpu_view::WGSL);
        ShaderLibrary { library, cache: HashMap::new() }
    }

    /// Adds or replaces a module. Shaders already made from the old text stay cached under
    /// their old keys; new links see the new text.
    pub fn add(&mut self, path: &str, source: impl Into<std::borrow::Cow<'static, str>>) -> &mut Self {
        self.library.add(path, source);
        self
    }

    /// The modules.
    pub fn library(&self) -> &Library {
        &self.library
    }

    /// Links `link` and compiles it on `device`, or returns the cached shader for the same key.
    pub fn shader(&mut self, device: &Device, label: &str, link: &Link) -> Result<Shader, ShaderError> {
        Ok(self.linked(device, label, link)?.0.clone())
    }

    /// Like [`ShaderLibrary::shader`], and checks that none of `pure` (each `(module, item)`)
    /// can reach a lane operation: derivatives, implicit-level samples, quad or subgroup
    /// operations. Materials' `evaluate_surface` is checked this way (decision 0008 §3).
    pub fn shader_checked(&mut self, device: &Device, label: &str, link: &Link, pure: &[(&str, &str)]) -> Result<Shader, ShaderError> {
        let (shader, linked) = self.linked(device, label, link)?;
        let (shader, linked) = (shader.clone(), linked.clone());
        check_lane_free(label, &linked, pure)?;
        Ok(shader)
    }

    fn linked(&mut self, device: &Device, label: &str, l: &Link) -> Result<&(Shader, Linked), ShaderError> {
        let key = l.key(&self.library);
        if !self.cache.contains_key(&key) {
            let linked = link(&self.library, l).map_err(ShaderError::Link)?;
            let shader = match device.create_shader_standalone(&ShaderDesc { label, source: &linked.wgsl }) {
                Ok(s) => s,
                Err(gpu::Error::Shader { messages, .. }) => return Err(ShaderError::Compile { label: label.to_string(), message: linked.explain(&messages) }),
                Err(e) => return Err(ShaderError::Gpu(e)),
            };
            self.cache.insert(key, (shader, linked));
        }
        Ok(&self.cache[&key])
    }

    /// Forgets every compiled shader (they belong to a lost device). Modules are kept.
    pub(crate) fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Number of cached shaders.
    pub fn cached(&self) -> usize {
        self.cache.len()
    }
}

/// Checks linked text for lane operations reachable from each of `pure`.
pub fn check_lane_free(label: &str, linked: &Linked, pure: &[(&str, &str)]) -> Result<(), ShaderError> {
    let info = ShaderInfo::analyze_standalone(label, &linked.wgsl).map_err(|e| match e {
        gpu::Error::Shader { messages, .. } => ShaderError::Compile { label: label.to_string(), message: linked.explain(&messages) },
        e => ShaderError::Gpu(e),
    })?;
    for (module, item) in pure {
        let name = linked.name_of(module, item);
        let Some(f) = info.function(&name) else {
            return Err(ShaderError::Compile { label: label.to_string(), message: format!("`{module}::{item}` is not in the linked shader (is it reachable from an entry point?)") });
        };
        let mut uses = info.reachable(f);
        if !uses.is_empty() {
            for u in &mut uses {
                for name in &mut u.chain {
                    if let Some(o) = linked.origin_of(name) {
                        *name = o;
                    }
                }
            }
            return Err(ShaderError::LaneOps { function: format!("{module}::{item}"), uses });
        }
    }
    Ok(())
}
