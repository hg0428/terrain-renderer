# wesl-spike

Can the `wesl` crate be the shader composition layer of the renderer? This lab links our own WGSL libraries
(`gpu::PRELUDE`, `precision::WGSL`, `determinism::WGSL`) and user modules at runtime, checks the result in wgpu on
Metal, and runs Bevy's own `.wesl` files through it.

Status: a spike, not a library. `src/lib.rs` is about 300 lines and shows the API; `src/main.rs` runs every
experiment with pass/fail checks; `tests/compose.rs` has six GPU-optional tests.

```
cargo run  -p wesl-spike -- /path/to/bevy/crates     # all experiments (needs a GPU device; the Bevy path is optional)
cargo test -p wesl-spike                             # 6 tests; shader creation is skipped without a device
cargo clippy -p wesl-spike --all-targets -- -D warnings   # clean, also with --features naga
cargo run  -p wesl-spike --features naga -- ...      # adds naga-alone timings (see "Layering" below)
```

Versions: `wesl 0.6.0` (the newest on crates.io; Bevy 0.20.1 uses the same 0.6 line), `wgsl-parse 0.6.0`,
rustc 1.98.0, edition 2024, wgpu/naga 31.0.1. Everything below was run on this Mac (Apple GPU, Metal).

## Answers

| # | Question | Result |
|---|----------|--------|
| 1 | Runtime composition from in-memory sources | **Verified.** |
| 2 | `@if(feature)` set at link time | **Verified.** |
| 3 | `enable` kept; naga and wgpu accept it | **Verified**, with one gap: `enable subgroups` is rejected by naga 31, not by wesl. |
| 4 | Mangling and error mapping | **Verified, at declaration level only.** No line-level source map. |
| 5 | Time for about 2000 lines; deterministic? | **Fast. Not deterministic as shipped; fixed with a 5-line post-pass (verified).** |
| 6 | One library, compute and fragment roots | **Verified**, including a real GPU dispatch. |
| 7 | Link-time constants | **Verified** (as a `constants` module we generate ourselves). `override` was only checked to survive linking. |
| 8 | Blockers | **None found.** Several sharp edges, listed below. |

### 1. Runtime composition (verified)

`wesl` links against a `Resolver`. Ours is a map from module path to source text. A bare name is a package
(`import gpu::tex2d_sample;`), `package::x` is the root crate.

```rust
let mut lib = Library::new();
lib.add_package("gpu", gpu::PRELUDE);                 // plain WGSL strings, registered unchanged
lib.add_package("precision", precision::WGSL);
lib.add_package("determinism", determinism::WGSL);
lib.add_module("package::terrain_material", user_wesl_source);  // a user feature, at runtime
lib.add_root(r#"
    import gpu::tex2d_sample;
    import precision::{FrameView, frame_origin};
    import package::terrain_material::shade;
    import constants::MAX_VIEWS;
    @group(1) @binding(0) var<uniform> views: array<FrameView, MAX_VIEWS>;
    @fragment fn fs(...) -> ... { ... }
"#);
let linked = link(&lib, "package", &LinkParams::default().constant("MAX_VIEWS", "4u"))?;  // linked.wgsl
```

Underneath (`src/lib.rs::link`):

```rust
let mut options = wesl::CompileOptions { mangler, ..Default::default() };
options.visibility = false;                            // see "Sharp edges" 1
options.features.set("has_uv", wesl::pass::Feature::Enable);
let compiler = wesl::Compiler::new_with_resolver(options, LibraryResolver { library, constants });
let mut res = compiler.compile_module(&"package::cs".parse()?)?;   // any module can be the root
canonicalize(&mut res.syntax);                         // see question 5
let wgsl = res.syntax.to_string();
```

`impl wesl::Resolver for LibraryResolver` needs `resolve_source`, and in practice `canonical_path` (a package that
imports a package is resolved under the synthetic origin `a/b`; we collapse it to `b`, as Bevy does). A package
may import another package: `terrain_noise` imports `determinism` in the demo and the GPU result matches the CPU
mirror. The library, the resolver and `Compiler` are plain data (wesl asserts `Compiler: Send + Sync`); I did not
run parallel links.

### 2. Conditional compilation (verified)

Features are `options.features.set(name, bool | Feature)`; `LinkParams::feature(name, on)` in the lab. Verified on
struct members, whole declarations, `@if/@elif/@else` chains, statements and blocks, function parameters
(Bevy's `pbr.wesl`), and imports. The 16 combinations of four flags (profile, vertex layout x2, tier) all link
and compile in wgpu. Same flags and constants give byte-identical output; different ones give 12 distinct texts
(the rest are no-ops for unused flags).

- Unlisted flags default to disabled, which hides typos. `Features::default = Feature::Error` turns them into
  errors (`unexpected feature flag: deferred`); `LinkParams::strict()`. Use it.
- `Feature::Keep` leaves the `@if` in the output for a later link (incremental permutations). Not tested.
- Syntax: an `@if` before an import or a statement goes on its own line. `@if(a) import x::y;` on one line is a
  parse error.
- Bevy drives it the same way (`bevy_shader/src/shader_cache.rs`): bool shader defs become flags; int defs become
  both a flag and a constant.

### 3. `enable`, naga, wgpu (verified, with one gap)

- `enable wgpu_binding_array;` from the `gpu` package survives, ahead of all declarations. Directives from every
  linked module are collected in one block at the top.
- wesl only removes *adjacent* duplicate directives, so `enable f16; enable wgpu_binding_array; enable f16;`
  came out. naga accepted it. `canonicalize` sorts and dedups directives, which fixes this.
- Needs the crate feature `naga-ext` on `wesl` (it turns on `wgsl-parse/naga-ext`); without it
  `binding_array<...>` is "a reserved word".
- `Device::create_shader` (real wgpu 31 on Metal) accepted mode A output (below) and mode B output; a compute
  root ran on the GPU and matched the CPU mirror for 256 items (`pcg4d`, and `noise()` through two package hops).
- `enable subgroups;` parses and is kept by wesl. naga 31 itself says "the `subgroups` enable-extension is not
  yet supported". That message came from an earlier build of this lab that had naga as a direct dependency; the
  current lab does not repeat it. Through `Device::create_shader` the same case shows only
  `error in the gpu prelude (line 2):` with an empty message, because `gpu::assemble` hoists `enable` lines
  above the prelude and blames them on it. This is a naga/wgpu limit, not a wesl one. `enable f16;` passes naga; it also needs the device feature.

**Two ways to get our prelude in** (the integration question):

- **Mode A**, no gpu change: the root does not import `gpu::`. It calls `tex2d_sample(...)` and wesl leaves the
  unknown name alone (not a link error; only naga catches a typo). `Device::create_shader` prepends `PRELUDE`
  as today. Verified end to end.
- **Mode B**: `import gpu::tex2d_sample;`. The linked output holds `enable wgpu_binding_array;` and exactly the
  table declarations and helpers the root reaches (a root that touches no texture has no group 0 at all). It
  validates, but today's `create_shader` would prepend `PRELUDE` again, so it needs a "no prelude" option on
  `ShaderDesc`. Without it, wgpu still accepted a mode B shader (the two copies have different names and only
  one is reachable), but that is not a design to rely on.

### 4. Mangling and errors (verified at declaration level)

Default `Escape` mangler. Examples from the demo (`origin_of(&sourcemap, name)` inverts them):

```
gpu__1tex2d_sample            gpu::tex2d_sample
gpu__2gpu_textures_2d         gpu::gpu_textures_2d          (n underscores in the item or path -> "_n" prefix)
precision_FrameView           precision::FrameView
precision__1frame_origin      precision::frame_origin
_1terrain_noise_noise         terrain_noise::noise          (package name has one underscore)
package__1terrain_material_shade   package::terrain_material::shade
constants__1MAX_VIEWS         constants::MAX_VIEWS
```

The root module's own names are not mangled. Other manglers: `Hash` (`frame_origin_3207552060979076549`, based on
`DefaultHasher`, so stable only for a given Rust version) and `Unicode` (identifiers with look-alike characters).

Errors, with the real messages:

- Syntax error in a module (wesl): module name and original line, with a caret.
  `--> package::terrain_material:3:5` / `3 |     return vec3<f32>(x);` / `unexpected token \`return\`, expected ...`
- Unresolved import, or an import of a name that is not there: a good message but **no location**:
  `error: module not found: \`nothing\`` / `error: module \`determinism\` has no declaration \`not_a_function\`` /
  `= note: in unknown module`. In a big import tree you would not know which file.
- Visibility error: same, no location (see "Sharp edges" 1).
- A wgpu/naga error in the linked output refers to the **linked** text and mangled names. `SourceMap` holds one
  entry per mangled declaration (module path and name; the `span` field was `None` in every entry I looked at).
  There is no line mapping. wesl also reprints the code, so line numbers differ from the source anyway, and
  comments are dropped. What we can do (`validate()` in the lab): find the enclosing declaration of the error line
  and look it up:

```
error at line 39:9: ... the type of `n` is expected to be `u32`, but got `f32`
  = in linked declaration `package__1terrain_material_shade`, which is `package::terrain_material::shade` in its source module
```

  For a user material, that is "your `shade` function in this module"; to give a line inside the function we would
  have to search the module text for the offending statement, or build our own map. A root-module error maps to the
  root declaration, with the linked line (unmangled names there, so roughly readable).

### 5. Time and determinism

Measured here with the workspace's dev profile (dependencies at opt-level 3). Release gave the same link time.
Medians of 30 runs, single thread.

| Input | Output size | `link` | `Device::create_shader` | naga alone (`--features naga`) |
|---|---|---|---|---|
| Synthetic: 26 modules, chained structs and loops | 2451 lines, 80 KB | 38 ms | 6.1 ms | 6.7 ms |
| Bevy 0.20 forward PBR fragment (`package::render::pbr`, pulls in modules from several Bevy crates) | 1102 lines | 13 ms | 2.9 ms | 2.7 ms |

So linking costs about 15 microseconds per output line and is several times the compile-side validation. A
permutation set of 16 is about 0.2 to 0.6 s of link time: link on a worker thread, cache by hash of
(root, features, constants, library revision), and never on the frame thread. Pipeline creation by the driver is
not measured here.

**Determinism: wesl 0.6 is not deterministic.** Same input, same process: 24 distinct output strings in 200 links
(module blocks come out in `HashMap` order). The code is the same but any text-keyed cache would miss, and golden
tests would flap. Module scope in WGSL has no order, so `canonicalize()` sorts declarations by their unique mangled
name and sorts and dedups directives. After that: 1 distinct output in 200 links, and the same FNV hash across
separate process runs (checked twice for the synthetic, mode B and Bevy cases). Cost: negligible next to linking.
The sort changes declaration order only.

### 6. Compute and fragment roots from one library (verified)

Any module can be the root: `link(&lib, "package::cs", ...)` and `link(&lib, "package::fs", ...)` in one
`Library`. Each output contains only what its entry points reach (the compute output has no `@fragment`, no group
0 prelude; each has its own copy of `pcg4d`). Both validate, both compile in wgpu. Entry points of other roots in
the same library do not leak. Shared code is duplicated per output, as any single-module WGSL must be.

### 7. Constants (verified)

`import constants::MAX_VIEWS;` works, also as an array size, in expressions and inline
(`@group(constants::MATERIAL_BIND_GROUP)`, as Bevy does). With a custom `Resolver` the `constants` package is
*ours to provide*: `LibraryResolver` generates `public const NAME = value;` lines. Reading the wesl source,
`CompileOptions::constants` is only consulted by `StandardResolver`, so it does nothing with a custom resolver (I
did not test that claim). A missing constant is a link error. Values are WGSL literal text (`"4u"`, `"0.5"`),
which avoids a `wgsl-types` dependency; types are whatever the text says (`4u` is a `u32`, `3` is abstract).
Pipeline-overridable constants: an `override K: u32 = 4u;` in the root survives linking (test). Setting it at
pipeline creation through wgpu was not tried.

### 8. Blockers and sharp edges

No blocker for our plan. Things you will hit, in the order I hit them:

1. **Visibility.** wesl 0.6 has `public`/`private` and defaults to package-private, so importing a plain WGSL
   library from another package fails with "declared with `package` visibility". Set `options.visibility = false`
   (Bevy does too). Our libraries stay plain WGSL.
2. **`naga-ext`** feature for `binding_array` (above).
3. **Directive order:** an `@if import` after an `enable` directive was a parse error in my test; put imports first.
4. **Not deterministic** (above).
5. **Custom resolvers** must handle `constants`, the `a/b` sub-package origin (`canonical_path`), and
   `display_name` (for error text).
6. **No line map**, import errors without location, comments dropped (above).
7. **Unknown identifiers pass** the link (`tex2d_sample` in mode A, and an invented function in a test). The first
   check is naga.
8. **Dead-code stripping is on** and starts from entry points of the root (plus overrides and const_asserts). That is what we
   want, and it means modules are only loaded if reachable, so an import error in an unused branch is not seen.
9. **`SyntaxNode`** (for `decl.ident()` in `canonicalize`) is not re-exported by `wesl`; the lab depends on
   `wgsl-parse = 0.6.0` for it.

Bevy compatibility: all 163 `.wesl` files under `crates/*/src` (bevy_pbr, render, core_pipeline, solari,
sprite/ui render, post_process, ...) **parse** with wesl 0.6 (+ `naga-ext`). The forward PBR fragment
(`package::render::pbr`) **links and validates** with my guesses for Bevy's runtime constants
(`MATERIAL_BIND_GROUP=3`, light counts) and four vertex features. I did not link the other roots, run any Bevy
pass, or check that Bevy's *semantics* are preserved (the shaders are only checked to be valid). I found no
Bevy `.wesl` construct that wesl-rs rejects. The Bevy-specific work for a port is the bindings: Bevy's view, mesh
and material groups would have to be rewritten to our group 0/1/2 layout (architecture doc).

Licensing: wesl, wesl-core, wesl-macros, wgsl-parse, wgsl-types are `MIT OR Apache-2.0`; the transitive
additions are MIT/Apache-family too (derive_more is MIT, lalrpop-util Apache-2.0 OR MIT).
MSRV: wesl 0.6 declares `rust-version = 1.97.1`, a very recent toolchain. That is a real constraint: we are on 1.98 anyway, but a pinned older toolchain or a
distro toolchain would not build it.
Dependency weight: wesl's closure is 89 crates, of which **28 are new** to the workspace beyond what `gpu`
already pulls in, and that count includes wesl's own 5: `wesl`, `wesl-core`, `wesl-macros` (proc-macro),
`wgsl-parse`, `wgsl-types`; the rest are `logos` (+ derive, codegen), `lalrpop-util`, `lexical*` (6),
`derive_more` (+ impl), `itertools`, `either`, `toml` (+ writer, serde_spanned), `annotate-snippets`, `glob`,
`fnv`, `convert_case`, `unicode-xid`. Counted from `Cargo.lock`. I did not time a clean build of just these.

## Layering

`tools/check-layers` counts `naga` as part of wgpu (see [crates/gpu README](../../crates/gpu/README.md)). Only `gpu` and two listed spikes may reach it
(`WGPU_EXCEPTIONS`). `LEVEL0_GPU_ALLOWED = ["shaders"]` lifts only the separate "level 0 must not depend on the
GPU" rule; it is not in `WGPU_EXCEPTIONS`, and rule 1 still stops a level-0 crate depending on `gpu` (level 1).
So today `shaders` could link with wesl but could not validate with naga, nor with `gpu`, without a new exception
(checked by running `check-layers` on this lab with a direct naga dependency: it failed with
"wesl-spike reaches naga without going through gpu").

The lab therefore validates through `gpu::Device::create_shader` by default (its error lines are already relative
to the shader text we gave it). `naga` is an optional, off-by-default cargo feature of the lab, used only for the
naga-alone timings in the table above; `check-layers` passes in the default configuration. A device-free
validator for CI and offline bakes needs a decision: an entry for `shaders` in `WGPU_EXCEPTIONS`, or a
`validate_wgsl` in `gpu` that the level above calls.

## Recommendation

**`wesl` can be our composition layer; adopt it.** Link in the level-0 `shaders` crate and keep `gpu` free of
wesl.

1. **`shaders` (level 0) owns linking.** It contains the WESL source of our library (BSDF, noise, helpers), the
   `Library` and `link()` shown here (resolver, features, constants, `canonicalize`, error formatting) and returns
   `Linked { wgsl, sourcemap }`. Linking needs no GPU, so it can be tested and run offline (bake tools, CI, golden
   tests of the output text); validating the output still needs `gpu` or a layering exception (see Layering). It may depend on `precision` and `determinism` (same level) and register their
   `WGSL` strings as packages. The `gpu` prelude cannot be imported by level 0 (it lives one level up), but it does
   not have to be: the level that links (`pipeline` or `material`) calls
   `library.add_package("gpu", gpu::PRELUDE)` at runtime. No layering problem, and the prelude stays single-sourced
   in `gpu`.
2. **`gpu::create_shader` stays a text-to-module function.** It consumes WGSL. Add one field to `ShaderDesc`
   (for example `prelude: Prelude::{Builtin, None}`, default `Builtin`) so mode B is possible. Until then, use
   mode A: roots call `tex2d_sample` without importing it and `gpu` prepends the prelude, exactly as now, with no
   change to `gpu`. Prefer mode B in the long run: one linker, stripped group-0 declarations, and wesl sees (and
   mangles) every name. `Error::Shader` already reports lines relative to the text given, which is what the
   mapping below wants.
3. **Cache above `gpu`**, keyed by hash of (root module, sorted features, constants, library revision). Cache
   hits need the deterministic output (use `canonicalize`, or a wesl release that fixes the ordering). Link on a
   worker thread. Custom user materials: register the user's WESL as a module (`add_module`), and generate the
   root per (shading model, profile class) that imports the user's `shade` function (this is the
   `Library`/`terrain_material` pattern verified here). Check `strict` features for every link.
4. **Errors:** run `Linked` through `create_shader` (or a device-free validator in `shaders` if the layering
   exception is granted); on failure, use the line to find the enclosing declaration and
   the source map to name the module. Show wesl's own diagnostics (they have module names and lines) for
   syntax errors. If user-facing line accuracy matters later, the work is in `shaders` (our own per-declaration
   offset table built from the module text), not in `gpu`.
5. **Pin `wesl = 0.6.x` with `naga-ext`**, and plan an upstream issue or patch for output ordering and import-error
   locations. Keep `canonicalize` until the ordering is fixed.

## Not verified

- `enable subgroups` end to end (naga 31 does not support it); `f16` on a device with the feature.
- A pipeline created from mode B output, or from a Bevy-linked shader; MSL output.
- Pipeline-override constants set through wgpu; `Feature::Keep` incremental linking; wesl's `generics`/`eval`
  features (experimental, off).
- Parallel linking, memory use, async resolvers; any platform but this Mac.
- That the linked Bevy shaders compute the right images. Only structure and validation were checked.
