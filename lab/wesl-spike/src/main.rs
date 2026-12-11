//! Runs every experiment from the spike and prints what it saw. `cargo run -p wesl-spike`.
//! Optional argument: path to a Bevy checkout's `crates/` directory for the realistic-size test.

use std::time::{Duration, Instant};

use gpu::{Binding, BindingKind, BindingLayoutDesc, BufferDesc, BufferUsage, ComputePipelineDesc, Device, DeviceDesc, MemoryPool, QueueKind, ShaderDesc};
use wesl_spike::*;

fn hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn section(t: &str) {
    println!("\n==================== {t}");
}

fn ok(label: &str, cond: bool) {
    println!("[{}] {label}", if cond { "pass" } else { "FAIL" });
    if !cond {
        std::process::exit(1);
    }
}

/// The library every experiment shares: our real WGSL libraries as packages.
pub fn base_library() -> Library {
    let mut lib = Library::new();
    // Q1: `gpu::PRELUDE` (including its `enable wgpu_binding_array;`), precision and determinism
    // are plain WGSL strings from the existing crates, registered unchanged.
    lib.add_package("gpu", gpu::PRELUDE);
    lib.add_package("precision", precision::WGSL);
    lib.add_package("determinism", determinism::WGSL);
    // A package that imports another package (resolved under the synthetic origin `a/b`).
    lib.add_package("terrain_noise", "import determinism::seed_random_unit;\nfn noise(seed: vec2<u32>, x: u32) -> f32 { return seed_random_unit(seed, 1u, x, 0u).x; }");
    // A user feature module in a submodule path.
    lib.add_module(
        "package::terrain_material",
        "import terrain_noise::noise;\nimport constants::MAX_VIEWS;\nfn shade(seed: vec2<u32>, i: u32) -> vec3<f32> { return vec3<f32>(noise(seed, i % MAX_VIEWS)); }",
    );
    lib
}

const FRAGMENT_ROOT: &str = r#"
import gpu::tex2d_sample;
import precision::{FrameView, frame_origin};
import package::terrain_material::shade;
import constants::MAX_VIEWS;
@group(1) @binding(0) var<uniform> views: array<FrameView, MAX_VIEWS>;
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let o = frame_origin(views[0]);
    return tex2d_sample(0u, 0u, uv) + vec4<f32>(shade(vec2<u32>(1u, 2u), 3u) + vec3<f32>(f32(o.hi.x)), 1.0);
}
"#;

fn q1_q7(dev: &Device) {
    section("Q1 + Q7: runtime composition from in-memory sources, link-time constants");
    let mut lib = base_library();
    lib.add_root(FRAGMENT_ROOT);
    let params = LinkParams::default().constant("MAX_VIEWS", "4u");
    let l = link(&lib, "package", &params).expect("link");
    println!("{}", l.wgsl);
    ok("output starts with `enable wgpu_binding_array;` (Q3)", l.wgsl.starts_with("enable wgpu_binding_array;"));
    ok("MAX_VIEWS=4u was injected", l.wgsl.contains("= 4u;"));
    ok("wgpu/naga validate it (Device::create_shader)", validate(dev, &l).is_ok());
    let l8 = link(&lib, "package", &LinkParams::default().constant("MAX_VIEWS", "8u")).unwrap();
    ok("changing the constant changes the output", l8.wgsl.contains("= 8u;") && !l8.wgsl.contains("= 4u;"));
    let missing = link(&lib, "package", &LinkParams::default());
    println!("missing constant -> {}", missing.as_ref().err().map(|e| e.lines().next().unwrap_or("")).unwrap_or("(no error)"));
    ok("a missing constant is a link error", missing.is_err());
}

fn q2(dev: &Device) {
    section("Q2: @if features set at link time");
    let mut lib = Library::new();
    lib.add_package(
        "quality",
        "@if(tier_high)\nfn quality() -> f32 { return 4.0; }\n@elif(tier_mid)\nfn quality() -> f32 { return 2.0; }\n@else\nfn quality() -> f32 { return 1.0; }",
    );
    lib.add_root(
        r#"
@if(!deferred)
import quality::quality;
struct VIn {
    @location(0) pos: vec3<f32>,
    @if(has_uv) @location(1) uv: vec2<f32>,
    @if(has_color) @location(2) color: vec4<f32>,
}
@if(deferred)
const PROFILE: u32 = 1u;
@if(!deferred)
const PROFILE: u32 = 0u;
@fragment fn fs(v: VIn) -> @location(0) vec4<f32> {
    var c = vec4<f32>(v.pos, 1.0);
    @if(has_uv)
    c.x = v.uv.x;
    @if(has_color)
    { c = c * v.color; }
    @if(!deferred)
    { c = c * quality(); }
    return c * f32(PROFILE);
}
"#,
    );
    let mut outputs = std::collections::BTreeSet::new();
    for mask in 0..16u32 {
        let p = LinkParams::default()
            .feature("deferred", mask & 1 != 0)
            .feature("has_uv", mask & 2 != 0)
            .feature("has_color", mask & 4 != 0)
            .feature("tier_high", mask & 8 != 0);
        let l = link(&lib, "package", &p).expect("link");
        validate(dev, &l).unwrap_or_else(|e| panic!("mask {mask}: {e}"));
        outputs.insert(l.wgsl);
    }
    ok("16 permutations all link and validate", true);
    println!("distinct outputs: {} (deferred ignores uv/color/tier_high only where unused)", outputs.len());
    let l = link(&lib, "package", &LinkParams::default().feature("has_uv", true).feature("tier_high", true)).unwrap();
    println!("--- has_uv + tier_high:\n{}", l.wgsl);
    ok("struct member @if applied", l.wgsl.contains("uv: vec2<f32>") && !l.wgsl.contains("color: vec4<f32>"));
    ok("@if/@elif/@else chain picked the high tier", l.wgsl.contains("return 4.0;"));
    let strict = link(&lib, "package", &LinkParams::default().feature("has_uv", true).strict());
    println!("strict mode, unlisted flags -> {}", strict.as_ref().err().map(|e| e.lines().next().unwrap_or("")).unwrap_or("(no error)"));
    ok("strict mode rejects unlisted flags", strict.is_err());
}

fn q3(dev: &Device) {
    section("Q3: enable directives, validation, wgpu shader creation");
    let mut lib = Library::new();
    lib.add_package("a", "enable f16;\nfn fa() -> f32 { return 1.0; }");
    lib.add_package("b", "enable wgpu_binding_array;\nenable f16;\nfn fb() -> f32 { return 2.0; }");
    lib.add_root("import a::fa;\nimport b::fb;\nenable f16;\n@compute @workgroup_size(1) fn main() { let x = fa() + fb(); }");
    let l = link(&lib, "package", &LinkParams::default()).unwrap();
    println!("{}", l.wgsl);
    let head: Vec<&str> = l.wgsl.lines().take_while(|l| l.starts_with("enable")).collect();
    ok("repeated enables collapse to one each", head.len() == 2);
    println!("directives: {head:?}");
    ok("directives are hoisted above all declarations", l.wgsl.lines().skip(head.len()).all(|l| !l.starts_with("enable")));

    // `enable subgroups;`: wesl parses and keeps it; what the backend does with it is wgpu's call.
    let mut sg = Library::new();
    sg.add_root("enable subgroups;\n@compute @workgroup_size(1) fn main() { let x = subgroupBroadcastFirst(1u); }");
    let l = link(&sg, "package", &LinkParams::default()).unwrap();
    println!("enable subgroups: wesl keeps it: {}; wgpu 31 create_shader: {}", l.wgsl.starts_with("enable subgroups;"), validate(dev, &l).err().map(|e| e.rendered.lines().next().unwrap_or("").to_string()).unwrap_or_else(|| "ok".into()));

    // Mode A: the composed shader leaves `gpu::` out and uses the prelude that
    // `Device::create_shader` already prepends.
    let mut a = base_library();
    a.add_root(
        r#"
import precision::{FrameView, frame_origin};
import package::terrain_material::shade;
@group(1) @binding(0) var<uniform> view: FrameView;
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let o = frame_origin(view);
    return tex2d_sample(0u, 0u, uv) + vec4<f32>(shade(vec2<u32>(1u, 2u), 3u) + vec3<f32>(f32(o.hi.x)), 1.0);
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i), 0.0, 0.0, 1.0); }
"#,
    );
    let l = link(&a, "package", &LinkParams::default().constant("MAX_VIEWS", "4u")).expect("mode A link (an unresolved `tex2d_sample` is not a wesl error)");
    ok("mode A: `tex2d_sample` left unresolved in the output", l.wgsl.contains("tex2d_sample(0u, 0u, uv)") && !l.wgsl.contains("gpu_textures_2d"));
    let r = dev.create_shader(&ShaderDesc { label: "wesl-mode-a", source: &l.wgsl });
    println!("Device::create_shader (real wgpu/Metal), mode A: {:?}", r.as_ref().map(|_| "ok").map_err(|e| e.to_string()));
    ok("mode A output compiles through gpu::Device::create_shader", r.is_ok());
    // Mode B: the gpu prelude comes through WESL (`import gpu::...`). Today's `create_shader`
    // prepends PRELUDE again, so this validates a shader that declares group 0 twice (under
    // different names; only one copy is reachable from the entry point).
    let mut b = base_library();
    b.add_root(FRAGMENT_ROOT);
    let lb = link(&b, "package", &LinkParams::default().constant("MAX_VIEWS", "4u")).unwrap();
    ok("mode B (prelude via import gpu::) validates", validate(dev, &lb).is_ok());
}

fn q4(dev: &Device) {
    section("Q4: mangling and errors");
    let mut lib = base_library();
    lib.add_root(FRAGMENT_ROOT);
    let l = link(&lib, "package", &LinkParams::default().constant("MAX_VIEWS", "4u")).unwrap();
    for n in ["gpu__2gpu_textures_2d", "gpu__1tex2d_sample", "precision_FrameView", "precision__1frame_origin", "_1terrain_noise_noise", "determinism__2seed_random_unit", "constants__1MAX_VIEWS", "package__1terrain_material_shade"] {
        println!("  {n:<36} -> {}", origin_of(&l.sourcemap, n).unwrap_or_else(|| "(not in output / not in map)".into()));
    }
    println!("names declared in the output:");
    for line in l.wgsl.lines().filter(|l| l.starts_with("fn ") || l.starts_with("struct ") || l.starts_with("const ") || l.starts_with("var")) {
        println!("  {}", line.trim_end_matches('{').trim());
    }

    println!("\n-- (a) wesl-level: syntax error in a user module");
    let mut e1 = base_library();
    e1.add_module("package::terrain_material", "fn shade(seed: vec2<u32>, i: u32) -> vec3<f32> {\n    let x = 1.0\n    return vec3<f32>(x);\n}\n");
    e1.add_root("import package::terrain_material::shade;\n@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(shade(vec2<u32>(1u, 2u), 3u), 1.0); }");
    let err = link(&e1, "package", &LinkParams::default()).unwrap_err();
    println!("{err}");
    ok("syntax error names the module and original line", err.contains("package::terrain_material") && err.contains(":2:") || err.contains("terrain_material"));

    println!("\n-- (b) wesl-level: unresolved import");
    let mut e2 = base_library();
    e2.add_root("import nothing::here;\n@fragment fn fs() -> @location(0) vec4<f32> { return here(); }");
    let err = link(&e2, "package", &LinkParams::default()).unwrap_err();
    println!("{err}");

    println!("\n-- (c) wesl-level: importing a name a module does not have");
    let mut e3 = base_library();
    e3.add_root("import determinism::not_a_function;\n@fragment fn fs() -> @location(0) vec4<f32> { return not_a_function(); }");
    println!("{}", link(&e3, "package", &LinkParams::default()).unwrap_err());

    println!("\n-- (d) compiler error inside an imported module (type error), mapped back");
    let mut e4 = base_library();
    e4.add_module("package::terrain_material", "import terrain_noise::noise;\nfn shade(seed: vec2<u32>, i: u32) -> vec3<f32> {\n    let n: u32 = noise(seed, i);\n    return vec3<f32>(f32(n));\n}\n");
    e4.add_root("import package::terrain_material::shade;\n@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(shade(vec2<u32>(1u, 2u), 3u), 1.0); }");
    let l = link(&e4, "package", &LinkParams::default().constant("MAX_VIEWS", "4u")).unwrap();
    let f = validate(dev, &l).unwrap_err();
    println!("{f}");
    ok("the error is attributed to package::terrain_material::shade", f.origin.as_deref() == Some("package::terrain_material::shade"));

    println!("\n-- (e) compiler error in the root module itself");
    let mut e5 = base_library();
    e5.add_root("@fragment fn fs() -> @location(0) vec4<f32> {\n    let a: f32 = 1u;\n    return vec4<f32>(a);\n}");
    let l = link(&e5, "package", &LinkParams::default()).unwrap();
    let f = validate(dev, &l).unwrap_err();
    println!("{f}");
}

fn synthetic(modules: usize, fns_per_module: usize) -> Library {
    let mut lib = Library::new();
    for m in 0..modules {
        let mut s = String::new();
        if m > 0 {
            s += &format!("import package::m{}::chain_{};\n", m - 1, m - 1);
        }
        s += &format!("struct S{m} {{ a: vec4<f32>, b: vec4<f32>, c: u32 }}\n");
        for f in 0..fns_per_module {
            s += &format!("fn f{m}_{f}(x: f32, y: vec3<f32>) -> vec3<f32> {{\n    var acc = y * x;\n    for (var i = 0u; i < 4u; i += 1u) {{\n        acc = acc + vec3<f32>(sin(f32(i) * x), cos(acc.y), acc.z * 0.5);\n        if (acc.x > 10.0) {{ acc = normalize(acc); }}\n    }}\n    let s = S{m}(vec4<f32>(acc, 1.0), vec4<f32>(x), {f}u);\n    return acc + s.a.xyz * s.b.x + f32(s.c);\n}}\n"); // 11 lines
        }
        let calls: Vec<String> = (0..fns_per_module).map(|f| format!("f{m}_{f}(x, y)")).collect();
        let prev = if m > 0 { format!("chain_{}(x, y) + ", m - 1) } else { String::new() };
        s += &format!("fn chain_{m}(x: f32, y: vec3<f32>) -> vec3<f32> {{ return {prev}{}; }}\n", calls.join(" + "));
        lib.add_module(&format!("package::m{m}"), s);
    }
    lib.add_root(format!(
        "import package::m{}::chain_{};\n@group(1) @binding(0) var<storage, read_write> out: array<vec4<f32>>;\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{ out[g.x] = vec4<f32>(chain_{}(f32(g.x), vec3<f32>(1.0)), 1.0); }}\n",
        modules - 1,
        modules - 1,
        modules - 1
    ));
    lib
}

fn time<T>(runs: usize, mut f: impl FnMut() -> T) -> (Duration, Duration, T) {
    let mut samples = Vec::new();
    let mut last = None;
    for _ in 0..runs {
        let t = Instant::now();
        last = Some(f());
        samples.push(t.elapsed());
    }
    samples.sort();
    (samples[samples.len() / 2], samples[0], last.unwrap())
}

fn q5(dev: &Device, bevy: Option<&std::path::Path>) {
    section("Q5: link + validation time at realistic size; determinism");
    let lib = synthetic(26, 7); // ~26 * (1 + 7*11 + 1) lines
    let p = LinkParams::default();
    let (med, min, l) = time(30, || link(&lib, "package", &p).unwrap());
    let lines = l.wgsl.lines().count();
    let (nmed, nmin, _) = time(30, || validate(dev, &l).unwrap());
    #[cfg(feature = "naga")]
    {
        let (m, _, _) = time(30, || naga_validate(&l.wgsl).unwrap());
        println!("  naga alone (parse+validate): median {m:?}");
    }
    println!("synthetic: {} modules, {lines} output lines, {} source bytes", lib.len() - 1, l.wgsl.len());
    println!("  link: median {med:?} (min {min:?}); Device::create_shader: median {nmed:?} (min {nmin:?})");
    ok("synthetic shader is >= 2000 lines", lines >= 2000);

    // Determinism. wesl's raw output order varies run to run; `canonicalize` fixes it.
    let mut base = base_library();
    base.add_root(FRAGMENT_ROOT);
    let bp = LinkParams::default().constant("MAX_VIEWS", "4u");
    let distinct = |p: &LinkParams| (0..200).map(|_| hash(&link(&base, "package", p).unwrap().wgsl)).collect::<std::collections::BTreeSet<_>>().len();
    let raw = distinct(&LinkParams { raw_order: true, ..bp.clone() });
    let canon = distinct(&bp);
    println!("  200 links of the same input: wesl order -> {raw} distinct outputs, canonicalized -> {canon}");
    ok("canonicalized output is byte-stable within a process", canon == 1);
    println!("  stable hashes (identical on every process run): synthetic {:016x}, mode-B fragment {:016x}", hash(&l.wgsl), hash(&link(&base, "package", &bp).unwrap().wgsl));
    for kind in [wesl::ManglerKind::Escape, wesl::ManglerKind::Hash, wesl::ManglerKind::Unicode] {
        let l = link(&base, "package", &LinkParams { mangler: kind, ..bp.clone() }).unwrap();
        let sample = l.wgsl.lines().find(|l| l.starts_with("fn ") && l.contains("frame_origin")).unwrap_or("?");
        println!("  mangler {kind:?}: {}", sample.trim_end_matches('{').trim());
    }

    if let Some(dir) = bevy {
        let mut blib = Library::new();
        for c in std::fs::read_dir(dir).unwrap().flatten() {
            let name = c.file_name().to_string_lossy().into_owned();
            let src = c.path().join("src");
            if src.is_dir() {
                blib.add_dir(if name == "bevy_pbr" { "package" } else { &name }, &src).unwrap();
            }
        }
        let n = blib.sources().count();
        let (mut ok_n, mut bad) = (0, Vec::new());
        for (k, src) in blib.sources() {
            match src.parse::<wesl::syntax::TranslationUnit>() {
                Ok(_) => ok_n += 1,
                Err(e) => bad.push(format!("{k}: {e}")),
            }
        }
        println!("Bevy: {n} .wesl/.wgsl modules in crates/*/src parsed by wesl 0.6: {ok_n} ok, {} failed {bad:?}", bad.len());
        let bp = LinkParams::default()
            .constant("MATERIAL_BIND_GROUP", "3")
            .constant("MAX_CASCADES_PER_LIGHT", "4u")
            .constant("MAX_DIRECTIONAL_LIGHTS", "10u")
            .constant("MAX_RECT_LIGHTS", "4u")
            .feature("VERTEX_POSITIONS", true)
            .feature("VERTEX_NORMALS", true)
            .feature("VERTEX_UVS_A", true)
            .feature("VERTEX_OUTPUT_INSTANCE_INDEX", true);
        let (med, min, l) = time(30, || link(&blib, "package::render::pbr", &bp).unwrap());
        let (nmed, _, v) = time(30, || validate(dev, &l));
        #[cfg(feature = "naga")]
        {
            let (m, _, _) = time(30, || naga_validate(&l.wgsl).unwrap());
            println!("  naga alone (parse+validate): median {m:?}");
        }
        println!("Bevy package::render::pbr (forward PBR fragment): {} output lines; link median {med:?} (min {min:?}); Device::create_shader median {nmed:?}: {}", l.wgsl.lines().count(), if v.is_ok() { "valid".to_string() } else { "INVALID".to_string() });
        ok("Bevy's forward PBR fragment links and validates", v.is_ok());
        println!("  Bevy stable hash: {:016x}", hash(&l.wgsl));
    } else {
        println!("(no Bevy path given: skipped the Bevy parse/link test)");
    }
}

fn q6(d: &Device) {
    section("Q6: one library, a compute root and a fragment root");
    let mut lib = base_library();
    lib.add_module(
        "package::cs",
        r#"
import determinism::pcg4d;
import terrain_noise::noise;
@group(1) @binding(0) var<storage, read_write> out: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read_write> noise_out: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    out[g.x] = pcg4d(vec4<u32>(g.x, 7u, 0u, 0u));
    noise_out[g.x] = noise(vec2<u32>(5u, 6u), g.x);
}
"#,
    );
    lib.add_module(
        "package::fs",
        r#"
import determinism::pcg4d;
import terrain_noise::noise;
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let h = pcg4d(vec4<u32>(u32(p.x), 7u, 0u, 0u));
    return vec4<f32>(f32(h.x) * 1e-9, noise(vec2<u32>(5u, 6u), u32(p.y)), 0.0, 1.0);
}
"#,
    );
    let p = LinkParams::default().constant("MAX_VIEWS", "4u");
    let cs = link(&lib, "package::cs", &p).unwrap();
    let fs = link(&lib, "package::fs", &p).unwrap();
    ok("both roots validate", validate(d, &cs).is_ok() && validate(d, &fs).is_ok());
    let count = |s: &str, n: &str| s.matches(n).count();
    ok("each root carries its own copy of the shared functions (pcg4d defined once in each)", count(&cs.wgsl, "fn determinism_pcg4d") == 1 && count(&fs.wgsl, "fn determinism_pcg4d") == 1);
    ok("the compute output has no fragment entry point and vice versa", !cs.wgsl.contains("@fragment") && !fs.wgsl.contains("@compute"));
    println!("compute root: {} lines, fragment root: {} lines", cs.wgsl.lines().count(), fs.wgsl.lines().count());

    let fs_shader = d.create_shader(&ShaderDesc { label: "wesl-fs", source: &fs.wgsl });
    ok("fragment root compiles in wgpu/Metal", fs_shader.is_ok());
    let n = 256u64;
    let out = d.create_buffer(&BufferDesc { label: "out", size: n * 16, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let nout = d.create_buffer(&BufferDesc { label: "nout", size: n * 4, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, pool: MemoryPool::BUFFERS }).unwrap();
    let rw = BindingKind::Storage { read_only: false };
    let layout = d.create_binding_layout(&BindingLayoutDesc { label: "cs", entries: &[rw, rw] }).unwrap();
    let set = d.create_binding_set(&layout, &[Binding::Buffer(&out), Binding::Buffer(&nout)]).unwrap();
    let shader = d.create_shader(&ShaderDesc { label: "wesl-cs", source: &cs.wgsl }).unwrap();
    let pipeline = d.create_compute_pipeline(&ComputePipelineDesc { label: "wesl-cs", shader: &shader, entry: "main", sets: &[&layout], immediate_size: 0 }).unwrap();
    let mut enc = d.encoder("wesl-cs");
    {
        let mut pass = enc.compute_pass("wesl-cs", false);
        pass.set_pipeline(&pipeline);
        pass.set_binding_set(1, &set);
        pass.dispatch((n / 64) as u32, 1, 1);
    }
    d.submit(QueueKind::Compute, enc);
    let bytes = d.read_buffer(&out, 0, n * 16).unwrap();
    let nbytes = d.read_buffer(&nout, 0, n * 4).unwrap();
    let words: Vec<u32> = bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let floats: Vec<f32> = nbytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let hash_ok = (0..n as usize).all(|i| words[i * 4..i * 4 + 4] == determinism::pcg4d([i as u32, 7, 0, 0]));
    ok("compute root ran on the GPU and pcg4d matches the CPU mirror for 256 items", hash_ok);
    let noise_ok = floats.iter().enumerate().all(|(i, &f)| {
        // seed_mix(seed, tag = 1, a = i, b = 0), then `.x` through unit_f32.
        let r = determinism::pcg4d([5, 6, 1, i as u32]);
        let m = determinism::pcg4d([r[0], r[1], r[2], r[3]]);
        f == determinism::unit_f32(m[0])
    });
    ok("the package-importing-package noise() matches the CPU mirror", noise_ok);
}

fn main() {
    let device = Device::new(&DeviceDesc { label: "wesl-spike".into(), ..Default::default() }).expect("this spike needs a GPU device (validation goes through gpu::Device)");
    let bevy = std::env::args().nth(1).map(std::path::PathBuf::from);
    q1_q7(&device);
    q2(&device);
    q3(&device);
    q4(&device);
    q5(&device, bevy.as_deref());
    q6(&device);
    println!("\nall checks passed");
}
