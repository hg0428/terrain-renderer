//! Device-free shader analysis: parse and validate WGSL, and report what each function does.
//!
//! Layers above `gpu` must not reach naga directly (decision 0002), but some need facts only the
//! IR has. The material contract (decision 0008 §3) forbids implicit derivatives, quad and
//! subgroup operations anywhere a material entry can reach; [`ShaderInfo::reachable`] answers
//! that by walking the call graph. Parsing needs no device, so tools and CI can check shaders.

use crate::error::{Error, Result};
use crate::shader::assemble;

use wgpu::naga;

/// Operations whose result depends on neighbouring invocations (a pixel quad or a subgroup).
/// Code that may run on arbitrary lanes, such as a visibility-buffer resolve, can't use them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum LaneOp {
    /// `dpdx`, `dpdy`, `fwidth` and their coarse/fine forms.
    Derivative,
    /// A texture sample that picks its level from implicit derivatives: `textureSample`,
    /// `textureSampleBias`, `textureSampleCompare`.
    ImplicitLodSample,
    /// Quad broadcast or swap.
    Quad,
    /// Subgroup ballot, broadcast, shuffle or collective operation.
    Subgroup,
}

impl std::fmt::Display for LaneOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LaneOp::Derivative => "a screen-space derivative (dpdx/dpdy/fwidth)",
            LaneOp::ImplicitLodSample => "an implicit-level texture sample (textureSample/Bias/Compare)",
            LaneOp::Quad => "a quad operation",
            LaneOp::Subgroup => "a subgroup operation",
        })
    }
}

/// One function of a module.
#[derive(Clone, Debug)]
pub struct FunctionInfo {
    /// Its name in the WGSL text (`None` for an entry point's body, which is named by the entry).
    pub name: String,
    /// Indices (into [`ShaderInfo::functions`]) of the functions it calls directly.
    pub calls: Vec<usize>,
    /// Lane operations it uses directly, each once, sorted.
    pub lane_ops: Vec<LaneOp>,
}

/// One use of a lane operation reachable from a root, with the call chain that reaches it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reached {
    /// The operation.
    pub op: LaneOp,
    /// Function names from the root to the function that uses `op`, inclusive.
    pub chain: Vec<String>,
}

impl std::fmt::Display for Reached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} uses {}", self.chain.join(" → "), self.op)
    }
}

/// What a WGSL module contains, from its validated IR.
#[derive(Clone, Debug)]
pub struct ShaderInfo {
    /// Free functions, then one per entry point (named after the entry point).
    pub functions: Vec<FunctionInfo>,
    /// Entry point names with their index in `functions`.
    pub entry_points: Vec<(String, usize)>,
}

impl ShaderInfo {
    /// Parses and validates `source` as [`crate::Device::create_shader`] would (prelude
    /// included), without a device, with every capability allowed: a device may still refuse
    /// what this accepts. Errors are [`Error::Shader`] with lines relative to `source`.
    pub fn analyze(label: &str, source: &str) -> Result<ShaderInfo> {
        let (text, offset) = assemble(source);
        Self::analyze_text(label, text, offset)
    }

    /// Like [`ShaderInfo::analyze`] for a shader compiled with
    /// [`crate::Device::create_shader_standalone`] (no prelude prepended).
    pub fn analyze_standalone(label: &str, source: &str) -> Result<ShaderInfo> {
        Self::analyze_text(label, source.to_string(), 0)
    }

    fn analyze_text(label: &str, text: String, offset: usize) -> Result<ShaderInfo> {
        let fail = |message: String, line: Option<u32>| {
            let at = match line {
                Some(l) if l as usize > offset => format!("error at line {}: ", l as usize - offset),
                Some(l) => format!("error in the gpu prelude (line {l}): "),
                None => "error: ".to_string(),
            };
            Error::Shader { label: label.to_string(), messages: format!("{at}{message}") }
        };
        let module = naga::front::wgsl::parse_str(&text).map_err(|e| fail(e.message().to_string(), e.location(&text).map(|l| l.line_number)))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map_err(|e| fail(e.as_inner().to_string(), e.location(&text).map(|l| l.line_number)))?;
        Ok(Self::from_module(&module))
    }

    fn from_module(module: &naga::Module) -> ShaderInfo {
        let n_free = module.functions.len();
        let mut functions: Vec<FunctionInfo> = Vec::with_capacity(n_free + module.entry_points.len());
        let describe = |name: String, f: &naga::Function| {
            let mut calls = Vec::new();
            let mut ops = Vec::new();
            for (_, e) in f.expressions.iter() {
                match e {
                    naga::Expression::Derivative { .. } => ops.push(LaneOp::Derivative),
                    naga::Expression::ImageSample { level: naga::SampleLevel::Auto | naga::SampleLevel::Bias(_), .. } => ops.push(LaneOp::ImplicitLodSample),
                    _ => {}
                }
            }
            walk(&f.body, &mut calls, &mut ops);
            calls.sort_unstable();
            calls.dedup();
            ops.sort_unstable();
            ops.dedup();
            FunctionInfo { name, calls, lane_ops: ops }
        };
        for (_, f) in module.functions.iter() {
            functions.push(describe(f.name.clone().unwrap_or_default(), f));
        }
        let mut entry_points = Vec::with_capacity(module.entry_points.len());
        for ep in &module.entry_points {
            entry_points.push((ep.name.clone(), functions.len()));
            functions.push(describe(ep.name.clone(), &ep.function));
        }
        ShaderInfo { functions, entry_points }
    }

    /// The index of the free function or entry point called `name`.
    pub fn function(&self, name: &str) -> Option<usize> {
        self.functions.iter().position(|f| f.name == name)
    }

    /// Every lane operation reachable from function `root` (an index into `functions`), each
    /// with one shortest call chain, sorted by operation then chain.
    pub fn reachable(&self, root: usize) -> Vec<Reached> {
        // Breadth-first, so each function's recorded parent gives a shortest chain.
        let mut parent = vec![usize::MAX; self.functions.len()];
        let mut seen = vec![false; self.functions.len()];
        let mut queue = std::collections::VecDeque::from([root]);
        seen[root] = true;
        let mut out = Vec::new();
        while let Some(f) = queue.pop_front() {
            for &op in &self.functions[f].lane_ops {
                let mut chain = vec![self.functions[f].name.clone()];
                let mut at = f;
                while parent[at] != usize::MAX {
                    at = parent[at];
                    chain.push(self.functions[at].name.clone());
                }
                chain.reverse();
                out.push(Reached { op, chain });
            }
            for &c in &self.functions[f].calls {
                if !seen[c] {
                    seen[c] = true;
                    parent[c] = f;
                    queue.push_back(c);
                }
            }
        }
        out.sort_by(|a, b| (a.op, &a.chain).cmp(&(b.op, &b.chain)));
        out
    }
}

fn walk(block: &naga::Block, calls: &mut Vec<usize>, ops: &mut Vec<LaneOp>) {
    for s in block.iter() {
        match s {
            naga::Statement::Block(b) => walk(b, calls, ops),
            naga::Statement::If { accept, reject, .. } => {
                walk(accept, calls, ops);
                walk(reject, calls, ops);
            }
            naga::Statement::Switch { cases, .. } => cases.iter().for_each(|c| walk(&c.body, calls, ops)),
            naga::Statement::Loop { body, continuing, .. } => {
                walk(body, calls, ops);
                walk(continuing, calls, ops);
            }
            naga::Statement::Call { function, .. } => calls.push(function.index()),
            naga::Statement::SubgroupGather { mode, .. } => ops.push(match mode {
                naga::GatherMode::QuadBroadcast(_) | naga::GatherMode::QuadSwap(_) => LaneOp::Quad,
                _ => LaneOp::Subgroup,
            }),
            naga::Statement::SubgroupBallot { .. } | naga::Statement::SubgroupCollectiveOperation { .. } | naga::Statement::SubgroupBallotFindBit { .. } => {
                ops.push(LaneOp::Subgroup)
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = r#"
@group(1) @binding(0) var t: texture_2d<f32>;
@group(1) @binding(1) var s: sampler;
fn leaf_ok(uv: vec2<f32>) -> vec4<f32> { return textureSampleGrad(t, s, uv, vec2(0.0), vec2(0.0)); }
fn leaf_bad(uv: vec2<f32>) -> vec4<f32> { return textureSample(t, s, uv); }
fn middle(uv: vec2<f32>) -> vec4<f32> { if uv.x > 0.5 { return leaf_bad(uv); } return leaf_ok(uv); }
fn deriv(x: f32) -> f32 { return fwidth(x); }
fn material(uv: vec2<f32>) -> vec4<f32> { return middle(uv) + vec4(deriv(uv.x)); }
fn clean(uv: vec2<f32>) -> vec4<f32> { return leaf_ok(uv) + tex2d_sample_level(0u, 0u, uv, 0.0); }
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return material(uv) + clean(uv); }
"#;

    #[test]
    fn finds_lane_ops_through_calls_with_their_chains() {
        let info = ShaderInfo::analyze("test", SRC).unwrap();
        let r = info.reachable(info.function("material").unwrap());
        let text: Vec<String> = r.iter().map(|x| x.to_string()).collect();
        assert_eq!(r.len(), 2, "{text:?}");
        assert_eq!(r[0].op, LaneOp::Derivative);
        assert_eq!(r[0].chain, ["material", "deriv"]);
        assert_eq!(r[1].op, LaneOp::ImplicitLodSample);
        assert_eq!(r[1].chain, ["material", "middle", "leaf_bad"]);
        assert!(info.reachable(info.function("clean").unwrap()).is_empty(), "explicit levels and grads are allowed");
        // Prelude functions are visible too: tex2d_sample uses implicit derivatives.
        let p = ShaderInfo::analyze("prelude", "fn m(uv: vec2<f32>) -> vec4<f32> { return tex2d_sample(0u, 0u, uv); }").unwrap();
        assert_eq!(p.reachable(p.function("m").unwrap())[0].chain, ["m", "tex2d_sample"]);
        assert!(info.entry_points.iter().any(|(n, _)| n == "fs"));
    }

    #[test]
    fn errors_name_the_callers_line() {
        let Err(Error::Shader { messages, .. }) = ShaderInfo::analyze("bad", "fn a() {}\nfn b() -> f32 { return vec2(1.0); }") else { panic!() };
        assert!(messages.contains("line 2"), "{messages}");
        let Err(Error::Shader { messages, .. }) = ShaderInfo::analyze("bad", "fn a() {\n  let x = ;\n}") else { panic!() };
        assert!(messages.contains("line 2"), "{messages}");
    }
}
