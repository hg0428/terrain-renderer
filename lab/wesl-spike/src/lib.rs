//! The spike's composition layer: an in-memory module library, a resolver over it, link options
//! (features and constants), and shader validation through `gpu::Device` (and, behind the
//! `naga` cargo feature, through naga directly). See README.md for the findings.

use std::borrow::Cow;
use std::collections::BTreeMap;

use wesl::syntax::{ModulePath, PathOrigin};
use wgsl_parse::SyntaxNode;
use wesl::{
    CompileOptions, Compiler, Resolver,
    error::ResolveError,
    pass::Feature,
    sourcemap::{BasicSourceMap, SourceMap},
};

/// In-memory WESL modules, addressed by module path. Packages are registered by name and are
/// importable as `import name::item;` from any module; the root of a link is registered as
/// `package` (see [`Library::add_root`]).
#[derive(Default, Clone)]
pub struct Library {
    // BTreeMap only for deterministic iteration in diagnostics; resolution is by exact path.
    modules: BTreeMap<String, Cow<'static, str>>,
}

fn path_key(path: &ModulePath) -> String {
    path.to_string()
}

impl Library {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers the root module of an external package, `import pkg::item;`.
    pub fn add_package(&mut self, pkg: &str, source: impl Into<Cow<'static, str>>) -> &mut Self {
        self.modules.insert(pkg.to_string(), source.into());
        self
    }

    /// Registers a submodule of a package, `import pkg::sub::item;`. `path` is `pkg::sub`.
    pub fn add_module(&mut self, path: &str, source: impl Into<Cow<'static, str>>) -> &mut Self {
        self.modules.insert(path.to_string(), source.into());
        self
    }

    /// Registers (or replaces) the root module that a link starts from (`package`).
    pub fn add_root(&mut self, source: impl Into<Cow<'static, str>>) -> &mut Self {
        self.modules.insert("package".to_string(), source.into());
        self
    }

    /// Registers every `*.wesl` / `*.wgsl` file under `dir` as `prefix::<relative path>`
    /// (`prefix` is `package` for the root crate, or a package name). Returns the file count.
    pub fn add_dir(&mut self, prefix: &str, dir: &std::path::Path) -> std::io::Result<usize> {
        fn walk(lib: &mut Library, prefix: &str, base: &std::path::Path, dir: &std::path::Path, n: &mut usize) -> std::io::Result<()> {
            let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
            entries.sort_by_key(|e| e.path());
            for e in entries {
                let p = e.path();
                if p.is_dir() {
                    walk(lib, prefix, base, &p, n)?;
                } else if matches!(p.extension().and_then(|x| x.to_str()), Some("wesl" | "wgsl")) {
                    let rel = p.strip_prefix(base).unwrap_or(&p).with_extension("");
                    let comps: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                    let key = std::iter::once(prefix.to_string()).chain(comps).collect::<Vec<_>>().join("::");
                    lib.modules.insert(key, Cow::Owned(std::fs::read_to_string(&p)?));
                    *n += 1;
                }
            }
            Ok(())
        }
        let mut n = 0;
        walk(self, prefix, dir, dir, &mut n)?;
        Ok(n)
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }
}

/// The resolver the spike hands to `wesl`: library modules plus a generated `constants` module.
pub struct LibraryResolver<'a> {
    pub library: &'a Library,
    pub constants: &'a BTreeMap<String, String>,
}

impl LibraryResolver<'_> {
    fn constants_source(&self) -> String {
        // wesl's StandardResolver does the same; with a custom resolver it is our job.
        // BTreeMap iteration is sorted, so the module text (and the link) is deterministic.
        self.constants.iter().map(|(n, v)| format!("public const {n} = {v};")).collect::<Vec<_>>().join("\n")
    }
}

impl Resolver for LibraryResolver<'_> {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, ResolveError> {
        if let PathOrigin::Package(name) = &path.origin
            && name == "constants"
            && path.components.is_empty()
        {
            return Ok(Cow::Owned(self.constants_source()));
        }
        // `package::x` and `pkg::x` both print as their `::` form; the library keys on that.
        let key = path_key(&self.canonical_path(path));
        self.library
            .modules
            .get(&key)
            .map(|s| Cow::Borrowed(&**s))
            .ok_or_else(|| ResolveError::ModuleNotFound(path.clone(), "wesl-spike library".to_string()))
    }

    fn display_name(&self, path: &ModulePath) -> Option<String> {
        Some(path_key(&self.canonical_path(path)))
    }

    /// A package that imports another package is resolved by wesl under the synthetic origin
    /// `parent/child` (a documented hack in `ModulePath::join_path`). Bevy collapses it to the
    /// last component; so do we, which also makes two paths to the same package one module.
    fn canonical_path(&self, path: &ModulePath) -> ModulePath {
        match &path.origin {
            PathOrigin::Package(p) if p.contains('/') => ModulePath::new(
                PathOrigin::Package(p.rsplit('/').next().unwrap_or(p).to_string()),
                path.components.clone(),
            ),
            _ => path.clone(),
        }
    }
}

/// What a link is parameterised by. Everything here may differ per pipeline permutation.
#[derive(Clone, Debug, Default)]
pub struct LinkParams {
    /// `@if(name)` flags. Unlisted flags are disabled.
    pub features: Vec<(String, bool)>,
    /// If set, a flag used in an `@if` but not listed above is an error (default: disabled).
    /// Catches a typo in a feature name instead of silently compiling the wrong variant.
    pub strict_features: bool,
    /// Skip [`canonicalize`] and return wesl's own (run-to-run unstable) declaration order.
    pub raw_order: bool,
    /// Name mangling scheme (wesl's default is `Escape`).
    pub mangler: wesl::ManglerKind,
    /// Importable as `import constants::NAME;`.
    pub constants: BTreeMap<String, String>,
}

impl LinkParams {
    pub fn feature(mut self, name: &str, on: bool) -> Self {
        self.features.push((name.to_string(), on));
        self
    }
    pub fn strict(mut self) -> Self {
        self.strict_features = true;
        self
    }
    /// `value` is WGSL literal text, e.g. `"8u"` or `"0.5"` (abstract), so no wgsl-types dependency.
    pub fn constant(mut self, name: &str, value: &str) -> Self {
        self.constants.insert(name.to_string(), value.to_string());
        self
    }
}

/// A finished link: the WGSL text and the data to map errors back.
#[derive(Debug)]
pub struct Linked {
    pub wgsl: String,
    pub sourcemap: BasicSourceMap,
}

/// Links the module at `root` (`package`, or `package::name` for several roots in one library)
/// into one WGSL string.
/// Errors are rendered with module names and the original lines.
pub fn link(library: &Library, root: &str, params: &LinkParams) -> Result<Linked, String> {
    let mut options = CompileOptions { mangler: params.mangler, ..Default::default() };
    // Our WGSL libraries are plain WGSL (no `public` keywords); treat every declaration as public.
    options.visibility = false;
    if params.strict_features {
        options.features.default = Feature::Error;
    }
    for (name, on) in &params.features {
        options.features.set(name, if *on { Feature::Enable } else { Feature::Disable });
    }
    let resolver = LibraryResolver { library, constants: &params.constants };
    let compiler = Compiler::new_with_resolver(options, resolver);
    let root_path: ModulePath = root.parse().map_err(|e| format!("bad root path {root}: {e:?}"))?;
    match compiler.compile_module(&root_path) {
        Ok(mut res) => {
            if !params.raw_order {
                canonicalize(&mut res.syntax);
            }
            Ok(Linked { wgsl: res.syntax.to_string(), sourcemap: res.sourcemap.unwrap_or_default() })
        }
        Err(e) => Err(e.to_string()),
    }
}

/// wesl 0.6's output order depends on `HashMap` iteration, so the same link prints its modules
/// in a different order from run to run (measured: 24 distinct strings in 200 links). Module
/// scope is order-independent in WGSL, so sort declarations by their (mangled, unique) name and
/// directives by text, and drop repeated directives. Output is then byte-stable, which pipeline
/// caches keyed on the text need.
pub fn canonicalize(tu: &mut wesl::syntax::TranslationUnit) {
    // Declarations without a name (`const_assert`) fall back to their text so they sort stably too.
    tu.global_declarations.sort_by_cached_key(|d| d.ident().map(|i| i.name().to_string()).unwrap_or_else(|| format!("\u{10ffff}{d}")));
    tu.global_directives.sort_by_cached_key(|d| d.to_string());
    tu.global_directives.dedup();
}

/// Maps a mangled identifier in linked output back to its module and declaration.
pub fn origin_of(map: &BasicSourceMap, mangled: &str) -> Option<String> {
    map.item(mangled).map(|e| format!("{}::{}", e.path, e.name))
}

/// A shader compiler failure on linked output, with the best source attribution we can give.
#[derive(Debug)]
pub struct ShaderFailure {
    /// The compiler's own message(s), with line numbers against the linked text.
    pub rendered: String,
    /// 1-based line in the linked WGSL, if the compiler gave a span.
    pub linked_line: Option<u32>,
    /// The enclosing top-level declaration in the linked text (mangled name).
    pub decl: Option<String>,
    /// `module::decl` the declaration came from, if it was not in the root module.
    pub origin: Option<String>,
}

impl std::fmt::Display for ShaderFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.rendered)?;
        match (&self.decl, &self.origin) {
            (Some(d), Some(o)) => write!(f, "\n  = in linked declaration `{d}`, which is `{o}` in its source module"),
            (Some(d), None) => write!(f, "\n  = in declaration `{d}` of the root module"),
            _ => Ok(()),
        }
    }
}

/// The top-level declaration containing `line` (1-based) of printed WGSL: the nearest line at
/// column 0 that starts a declaration. wesl prints one declaration per block with attributes
/// on their own lines, so this is reliable for wesl's own output (not for arbitrary WGSL).
pub fn enclosing_decl(wgsl: &str, line: u32) -> Option<String> {
    let lines: Vec<&str> = wgsl.lines().collect();
    let upto = (line as usize).min(lines.len());
    for l in lines[..upto].iter().rev() {
        let t = *l;
        if t.starts_with(' ') || t.starts_with('}') || t.starts_with('@') || t.is_empty() {
            continue;
        }
        let rest = t.trim_start_matches("fn ").trim_start_matches("struct ").trim_start_matches("const ").trim_start_matches("alias ").trim_start_matches("override ");
        let rest = if let Some(r) = rest.strip_prefix("var") {
            r.trim_start_matches(|c| c != '>' && c != ' ').trim_start_matches('>').trim_start()
        } else {
            rest
        };
        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        if !name.is_empty() {
            return Some(name);
        }
    }
    None
}

/// Validates linked WGSL by creating a shader module on `device` (real wgpu/naga validation,
/// exactly what the renderer would hit). `Device::create_shader` prepends `gpu::PRELUDE` and
/// reports lines relative to the text it was given, so lines map straight onto `linked.wgsl`.
pub fn validate(device: &gpu::Device, linked: &Linked) -> Result<(), ShaderFailure> {
    match device.create_shader(&gpu::ShaderDesc { label: "wesl-spike", source: &linked.wgsl }) {
        Ok(_) => Ok(()),
        Err(gpu::Error::Shader { messages, .. }) => {
            // Messages look like `error at line 7:9: the type of ...`.
            let line = messages.split("at line ").nth(1).and_then(|r| r.split(':').next()).and_then(|n| n.trim().parse::<u32>().ok());
            let decl = line.and_then(|l| enclosing_decl(&linked.wgsl, l));
            let origin = decl.as_deref().and_then(|d| origin_of(&linked.sourcemap, d));
            Err(ShaderFailure { rendered: messages, linked_line: line, decl, origin })
        }
        Err(e) => Err(ShaderFailure { rendered: e.to_string(), linked_line: None, decl: None, origin: None }),
    }
}

/// Parses and validates WGSL with naga alone (no device), with every capability on so that
/// `enable wgpu_binding_array;` and binding arrays are accepted. Needs the `naga` feature,
/// which tools/check-layers does not allow outside `gpu`: for measurements only.
#[cfg(feature = "naga")]
pub fn naga_validate(wgsl: &str) -> Result<naga::Module, ShaderFailure> {
    let fail = |rendered: String, line: Option<u32>| ShaderFailure { rendered, linked_line: line, decl: line.and_then(|l| enclosing_decl(wgsl, l)), origin: None };
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| fail(e.emit_to_string(wgsl), e.location(wgsl).map(|l| l.line_number)))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| fail(e.emit_to_string(wgsl), e.spans().next().map(|(s, _)| s.location(wgsl).line_number)))?;
    Ok(module)
}

impl Library {
    /// All registered modules, sorted by path.
    pub fn sources(&self) -> impl Iterator<Item = (&str, &str)> {
        self.modules.iter().map(|(k, v)| (k.as_str(), &**v))
    }
}
