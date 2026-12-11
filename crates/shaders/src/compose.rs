//! Shader composition: WESL modules linked into one WGSL module (lab/wesl-spike, adopted).
//!
//! - A [`Library`] holds modules by path (`shaders::pbr::brdf`, `precision`, a feature's own
//!   `terrain::forward`). Modules import each other with `import path::item;`, and use
//!   `@if(flag)` for permutations.
//! - [`link`] starts from one root module and returns the WGSL that its entry points reach,
//!   byte-identical for the same inputs (wesl 0.6 alone is not: declarations are re-sorted), with a
//!   [`Link::key`] for caches.
//! - Every module imports what it uses. wesl lets unknown names through only in the root
//!   module, so library code can't rely on text prepended later. The gpu prelude (bindless
//!   tables, `tex2d_*`) is registered as module `gpu` by the level that can see it
//!   (`render_core::ShaderLibrary`), and linked shaders are compiled with
//!   `gpu::Device::create_shader_standalone` (the spike's "mode B").
//! - Errors from the GPU compiler name lines of the linked text; [`Linked::explain`] maps them
//!   back to the declaration and the module it came from. Comments don't survive linking, and
//!   wesl keeps no line map yet, so attribution is per declaration.
//!
//! Library code is plain WGSL plus imports: every declaration is importable (wesl's visibility
//! rules are off, as in Bevy).

use std::borrow::Cow;
use std::collections::BTreeMap;

use wesl::mangler::{EscapeMangler, Mangler};
use wesl::sourcemap::{BasicSourceMap, SourceMap};
use wesl::syntax::{ModulePath, PathOrigin};
use wesl::{CompileOptions, Compiler, Resolver, error::ResolveError, pass::Feature};
use wgsl_parse::SyntaxNode;

/// Modules by path. Cheap to clone (sources are usually `&'static str`).
#[derive(Clone, Debug, Default)]
pub struct Library {
    modules: BTreeMap<String, Cow<'static, str>>,
}

impl Library {
    /// No modules.
    pub fn new() -> Self {
        Library::default()
    }

    /// The renderer's own shader library and the level-0 packages it builds on:
    /// `precision`, `determinism`, `shaders::surface`, `shaders::color::tonemap`, `shaders::pbr::*`.
    pub fn standard() -> Self {
        let mut l = Library::new();
        l.add("precision", precision::WGSL);
        l.add("determinism", determinism::WGSL);
        l.add("shaders::surface", crate::SURFACE);
        l.add("shaders::atmosphere", crate::ATMOSPHERE);
        l.add("shaders::color::tonemap", crate::color::TONEMAP);
        l.add("shaders::pbr::brdf", crate::pbr::BRDF);
        l.add("shaders::pbr::microfacet", crate::pbr::MICROFACET);
        l.add("shaders::pbr::layered", crate::pbr::LAYERED);
        l
    }

    /// Adds or replaces the module at `path` (`name` or `name::sub::module`; identifiers only).
    pub fn add(&mut self, path: &str, source: impl Into<Cow<'static, str>>) -> &mut Self {
        assert!(
            !path.is_empty() && path.split("::").all(|c| !c.is_empty() && c.chars().all(|ch| ch.is_alphanumeric() || ch == '_')),
            "bad module path `{path}`"
        );
        assert!(path != "constants" && path != "package", "`{path}` is reserved");
        self.modules.insert(path.to_string(), source.into());
        self
    }

    /// The module at `path`.
    pub fn get(&self, path: &str) -> Option<&str> {
        self.modules.get(path).map(|s| &**s)
    }

    /// All modules, sorted by path.
    pub fn modules(&self) -> impl Iterator<Item = (&str, &str)> {
        self.modules.iter().map(|(k, v)| (k.as_str(), &**v))
    }

    /// Number of modules.
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// A stable 64-bit hash of every module's path and text (FNV-1a): the library part of a
    /// cache key. Stable across runs and builds, so it can key caches on disk.
    pub fn revision(&self) -> u64 {
        let mut h = Fnv::default();
        for (k, v) in &self.modules {
            h.write(k.as_bytes());
            h.write(&[0]);
            h.write(v.as_bytes());
            h.write(&[0]);
        }
        h.0
    }
}

/// What a link is parameterized by: one pipeline permutation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Link {
    /// The root module's path.
    pub root: String,
    /// `@if(name)` flags. Any flag not listed is an error (a misspelt flag would otherwise
    /// silently compile the wrong variant).
    pub features: BTreeMap<String, bool>,
    /// Importable as `import constants::NAME;`. Values are WGSL literal text (`"8u"`, `"0.5"`).
    pub constants: BTreeMap<String, String>,
}

impl Link {
    /// Links from `root` with no flags and no constants.
    pub fn new(root: &str) -> Self {
        Link { root: root.to_string(), ..Default::default() }
    }

    /// Sets a flag.
    pub fn feature(mut self, name: &str, on: bool) -> Self {
        self.features.insert(name.to_string(), on);
        self
    }

    /// Sets a constant.
    pub fn constant(mut self, name: &str, value: impl std::fmt::Display) -> Self {
        self.constants.insert(name.to_string(), value.to_string());
        self
    }

    /// A stable hash of this link against `library` (FNV-1a over the library revision, root,
    /// flags and constants): equal keys link to equal text.
    pub fn key(&self, library: &Library) -> u64 {
        let mut h = Fnv::default();
        h.write(&library.revision().to_le_bytes());
        h.write(self.root.as_bytes());
        for (k, v) in &self.features {
            h.write(&[1]);
            h.write(k.as_bytes());
            h.write(&[*v as u8]);
        }
        for (k, v) in &self.constants {
            h.write(&[2]);
            h.write(k.as_bytes());
            h.write(&[0]);
            h.write(v.as_bytes());
        }
        h.0
    }
}

/// A linked shader.
#[derive(Clone, Debug)]
pub struct Linked {
    /// The WGSL, ready for `gpu::Device::create_shader`.
    pub wgsl: String,
    /// [`Link::key`] of the link that made it.
    pub key: u64,
    root: ModulePath,
    sourcemap: BasicSourceMap,
}

impl Linked {
    /// The name `item` of module `path` has in [`Linked::wgsl`] (declarations of other modules
    /// are renamed so they can't collide).
    pub fn name_of(&self, path: &str, item: &str) -> String {
        match path.parse::<ModulePath>() {
            Ok(p) if p == self.root => item.to_string(),
            Ok(p) => EscapeMangler.mangle(&p, item),
            Err(_) => item.to_string(),
        }
    }

    /// `module::item` for a declaration name in [`Linked::wgsl`], if it came from a library
    /// module (`None` for the root's own declarations and unknown names).
    pub fn origin_of(&self, name: &str) -> Option<String> {
        self.sourcemap.item(name).map(|e| format!("{}::{}", e.path, e.name))
    }

    /// Adds, to a compiler message that names lines of [`Linked::wgsl`], the declaration each
    /// line is in and the module it came from.
    pub fn explain(&self, messages: &str) -> String {
        let mut out = String::with_capacity(messages.len() + 64);
        for line in messages.lines() {
            out.push_str(line);
            out.push('\n');
            let n = line.split("at line ").nth(1).and_then(|r| r.split(':').next()).and_then(|n| n.trim().parse::<u32>().ok());
            if let Some(decl) = n.and_then(|n| enclosing_decl(&self.wgsl, n)) {
                match self.origin_of(&decl) {
                    Some(o) => out.push_str(&format!("  = in `{o}`\n")),
                    None => out.push_str(&format!("  = in `{decl}` of the root module\n")),
                }
            }
        }
        out
    }
}

/// A failed link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkError {
    /// wesl's message, with module names and source lines where it gives them.
    pub message: String,
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LinkError {}

/// Links `link.root` and everything its entry points reach into one WGSL module.
pub fn link(library: &Library, link: &Link) -> Result<Linked, LinkError> {
    let mut options = CompileOptions { visibility: false, ..Default::default() };
    options.features.default = Feature::Error;
    for (name, on) in &link.features {
        options.features.set(name, if *on { Feature::Enable } else { Feature::Disable });
    }
    let root: ModulePath = to_module_path(&link.root).ok_or_else(|| LinkError { message: format!("bad root module path `{}`", link.root) })?;
    if library.get(&link.root).is_none() {
        return Err(LinkError { message: format!("no module `{}` in the library", link.root) });
    }
    let compiler = Compiler::new_with_resolver(options, LibraryResolver { library, constants: &link.constants });
    let mut res = compiler.compile_module(&root).map_err(|e| LinkError { message: e.to_string() })?;
    canonicalize(&mut res.syntax);
    Ok(Linked { wgsl: res.syntax.to_string(), key: link.key(library), root, sourcemap: res.sourcemap.unwrap_or_default() })
}

/// `a::b::c` as a package module path.
fn to_module_path(path: &str) -> Option<ModulePath> {
    let mut parts = path.split("::");
    let pkg = parts.next()?;
    Some(ModulePath::new(PathOrigin::Package(pkg.to_string()), parts.map(str::to_string).collect()))
}

fn path_key(path: &ModulePath) -> String {
    match &path.origin {
        PathOrigin::Package(p) => std::iter::once(p.as_str()).chain(path.components.iter().map(String::as_str)).collect::<Vec<_>>().join("::"),
        _ => path.to_string(),
    }
}

struct LibraryResolver<'a> {
    library: &'a Library,
    constants: &'a BTreeMap<String, String>,
}

impl Resolver for LibraryResolver<'_> {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, ResolveError> {
        if let PathOrigin::Package(name) = &path.origin
            && name == "constants"
            && path.components.is_empty()
        {
            // Sorted (BTreeMap), so the module text and the link are deterministic.
            return Ok(Cow::Owned(self.constants.iter().map(|(n, v)| format!("const {n} = {v};\n")).collect()));
        }
        let key = path_key(&self.canonical_path(path));
        self.library.get(&key).map(Cow::Borrowed).ok_or_else(|| ResolveError::ModuleNotFound(path.clone(), "the shader library".to_string()))
    }

    fn display_name(&self, path: &ModulePath) -> Option<String> {
        Some(path_key(&self.canonical_path(path)))
    }

    /// wesl resolves a package imported by a package under the origin `parent/child`; collapse
    /// it to `child`, so both paths name one module (Bevy does the same).
    fn canonical_path(&self, path: &ModulePath) -> ModulePath {
        match &path.origin {
            PathOrigin::Package(p) if p.contains('/') => {
                ModulePath::new(PathOrigin::Package(p.rsplit('/').next().unwrap_or(p).to_string()), path.components.clone())
            }
            _ => path.clone(),
        }
    }
}

/// wesl 0.6 prints modules in `HashMap` order, so one link gives different text from run to
/// run (24 distinct outputs in 200 links, measured in the spike). Module scope is
/// order-independent in WGSL, so declarations are sorted by their (unique, mangled) name and
/// directives by text, with duplicates dropped. Remove once wesl's output is deterministic.
fn canonicalize(tu: &mut wesl::syntax::TranslationUnit) {
    tu.global_declarations.sort_by_cached_key(|d| d.ident().map(|i| i.name().to_string()).unwrap_or_else(|| format!("\u{10ffff}{d}")));
    tu.global_directives.sort_by_cached_key(|d| d.to_string());
    tu.global_directives.dedup();
}

/// The top-level declaration containing `line` (1-based) of wesl's printed output, which puts
/// each declaration at column 0 with its attributes on their own lines.
fn enclosing_decl(wgsl: &str, line: u32) -> Option<String> {
    let lines: Vec<&str> = wgsl.lines().collect();
    let upto = (line as usize).min(lines.len());
    for t in lines[..upto].iter().rev() {
        if t.starts_with([' ', '}', '@', '\t']) || t.is_empty() {
            continue;
        }
        let mut rest = *t;
        for kw in ["fn ", "struct ", "const ", "alias ", "override "] {
            rest = rest.trim_start_matches(kw);
        }
        if let Some(r) = rest.strip_prefix("var") {
            rest = r.trim_start_matches(|c| c != '>' && c != ' ').trim_start_matches('>').trim_start();
        }
        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        if !name.is_empty() {
            return Some(name);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}
