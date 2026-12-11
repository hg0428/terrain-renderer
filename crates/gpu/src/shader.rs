//! Shaders, and the prelude that gives them the bindless tables.
//!
//! The prelude is a plain WGSL string for now. The `shaders` crate (WESL) replaces it later;
//! `gpu` deliberately has no shader composition of its own.

use crate::device::Device;
use crate::error::{Error, Result};

/// Group 0 declarations and the only sanctioned way to reach the tables (decision 0003 §1).
/// Indices are clamped to the bound length, so a stale or out-of-range index reads the
/// placeholder (magenta texture, linear sampler) instead of unbound memory.
pub const PRELUDE: &str = r#"enable wgpu_binding_array;

// ---- gpu prelude (decision 0003): bindless tables in group 0 ----
struct GpuTableLengths { textures_2d: u32, samplers: u32, reserved0: u32, reserved1: u32 };
@group(0) @binding(0) var gpu_textures_2d: binding_array<texture_2d<f32>>;
@group(0) @binding(1) var gpu_samplers: binding_array<sampler>;
@group(0) @binding(2) var<storage, read> gpu_table_lengths: GpuTableLengths;

fn gpu_tex2d_slot(id: u32) -> u32 { return select(0u, id, id < gpu_table_lengths.textures_2d); }
fn gpu_sampler_slot(id: u32) -> u32 { return select(0u, id, id < gpu_table_lengths.samplers); }

/// Fragment stage only (implicit derivatives).
fn tex2d_sample(tex: u32, smp: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureSample(gpu_textures_2d[gpu_tex2d_slot(tex)], gpu_samplers[gpu_sampler_slot(smp)], uv);
}
fn tex2d_sample_level(tex: u32, smp: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(gpu_textures_2d[gpu_tex2d_slot(tex)], gpu_samplers[gpu_sampler_slot(smp)], uv, lod);
}
fn tex2d_sample_grad(tex: u32, smp: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(gpu_textures_2d[gpu_tex2d_slot(tex)], gpu_samplers[gpu_sampler_slot(smp)], uv, ddx, ddy);
}
fn tex2d_load(tex: u32, texel: vec2<i32>, mip: i32) -> vec4<f32> {
    return textureLoad(gpu_textures_2d[gpu_tex2d_slot(tex)], texel, mip);
}
fn tex2d_size(tex: u32, mip: u32) -> vec2<u32> {
    return textureDimensions(gpu_textures_2d[gpu_tex2d_slot(tex)], mip);
}
// Textures bound in pass sets, read with a table sampler: the four depths around `uv`
// (textureGather order: (0,1), (1,1), (1,0), (0,0) texel offsets), for filtering in ALU.
fn depth_gather(t: texture_depth_2d, smp: u32, uv: vec2<f32>) -> vec4<f32> {
    return textureGather(t, gpu_samplers[gpu_sampler_slot(smp)], uv);
}
fn pass_tex2d_sample_level(t: texture_2d<f32>, smp: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(t, gpu_samplers[gpu_sampler_slot(smp)], uv, lod);
}
fn pass_tex2d_sample_grad(t: texture_2d<f32>, smp: u32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> vec4<f32> {
    return textureSampleGrad(t, gpu_samplers[gpu_sampler_slot(smp)], uv, ddx, ddy);
}
fn pass_tex2d_array_sample_level(t: texture_2d_array<f32>, smp: u32, uv: vec2<f32>, layer: u32, lod: f32) -> vec4<f32> {
    return textureSampleLevel(t, gpu_samplers[gpu_sampler_slot(smp)], uv, layer, lod);
}
fn pass_cube_sample_level(t: texture_cube<f32>, smp: u32, dir: vec3<f32>, lod: f32) -> vec4<f32> {
    return textureSampleLevel(t, gpu_samplers[gpu_sampler_slot(smp)], dir, lod);
}
fn pass_cube_array_sample_level(t: texture_cube_array<f32>, smp: u32, dir: vec3<f32>, cube: u32, lod: f32) -> vec4<f32> {
    return textureSampleLevel(t, gpu_samplers[gpu_sampler_slot(smp)], dir, cube, lod);
}
// ---- end of gpu prelude ----
"#;

/// Describes a shader for `Device::create_shader`.
#[derive(Clone, Debug)]
pub struct ShaderDesc<'a> {
    /// Debug label; also names the shader in `Error::Shader`.
    pub label: &'a str,
    /// WGSL. Leading `enable ...;` directives are moved above the prelude.
    pub source: &'a str,
}

/// A compiled WGSL module (prelude included). Cheap to clone.
#[derive(Clone)]
pub struct Shader {
    pub(crate) raw: wgpu::ShaderModule,
    pub(crate) label: String,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shader").field("label", &self.label).finish_non_exhaustive()
    }
}

impl Shader {
    /// The label it was created with.
    pub fn label(&self) -> &str {
        &self.label
    }
}

/// Joins prelude and source. Returns the text and how many lines precede the caller's source
/// line 1 (for error messages). Enable directives must come first in WGSL, so the caller's are
/// hoisted, and the prelude's own `enable` is not repeated.
pub(crate) fn assemble(source: &str) -> (String, usize) {
    let mut enables = vec!["enable wgpu_binding_array;".to_string()];
    let mut body_lines = Vec::new();
    let mut in_header = true;
    for line in source.lines() {
        let t = line.trim();
        if in_header && t.starts_with("enable ") {
            for directive in t.trim_end_matches(';').trim_start_matches("enable ").split(',') {
                let d = format!("enable {};", directive.trim());
                if !enables.contains(&d) {
                    enables.push(d);
                }
            }
            body_lines.push(String::new()); // keep the caller's line numbers
            continue;
        }
        if !(t.is_empty() || t.starts_with("//")) {
            in_header = false;
        }
        body_lines.push(line.to_string());
    }
    let prelude_body = PRELUDE.trim_start_matches("enable wgpu_binding_array;\n");
    let head = format!("{}\n{}", enables.join("\n"), prelude_body);
    let offset = head.lines().count();
    (format!("{head}{}", body_lines.join("\n")), offset)
}

impl Device {
    /// Compiles WGSL with the prelude prepended. Errors are reported against the caller's lines.
    /// Fails with `Error::Shader` (warnings alone are logged, not returned) or
    /// `Error::DeviceLost`.
    pub fn create_shader(&self, desc: &ShaderDesc) -> Result<Shader> {
        let (text, offset) = assemble(desc.source);
        self.compile(desc.label, text, offset)
    }

    /// Compiles WGSL as given, without prepending the prelude: for linked shaders that import
    /// what they use of it (`import gpu::tex2d_sample_grad;` in the shader library, where
    /// `gpu` is [`PRELUDE`]). Errors and failures as [`Device::create_shader`].
    pub fn create_shader_standalone(&self, desc: &ShaderDesc) -> Result<Shader> {
        self.compile(desc.label, desc.source.to_string(), 0)
    }

    fn compile(&self, label: &str, text: String, offset: usize) -> Result<Shader> {
        self.alive()?;
        let scope = self.raw().push_error_scope(wgpu::ErrorFilter::Validation);
        let raw = self.raw().create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(text.into()),
        });
        let info = pollster::block_on(raw.get_compilation_info());
        let failed = pollster::block_on(scope.pop());
        let mut messages = Vec::new();
        for m in &info.messages {
            let kind = match m.message_type {
                wgpu::CompilationMessageType::Error => "error",
                wgpu::CompilationMessageType::Warning => "warning",
                wgpu::CompilationMessageType::Info => "info",
            };
            match &m.location {
                Some(loc) if (loc.line_number as usize) > offset => {
                    messages.push(format!("{kind} at line {}:{}: {}", loc.line_number as usize - offset, loc.line_position, m.message))
                }
                Some(loc) => messages.push(format!("{kind} in the gpu prelude (line {}): {}", loc.line_number, m.message)),
                None => messages.push(format!("{kind}: {}", m.message)),
            }
        }
        if failed.is_some() || info.messages.iter().any(|m| m.message_type == wgpu::CompilationMessageType::Error) {
            if messages.is_empty() {
                messages.push(failed.map(|e| e.to_string()).unwrap_or_default());
            }
            return Err(Error::Shader { label: label.to_string(), messages: messages.join("\n") });
        }
        for m in messages {
            log::warn!("shader '{}': {m}", label);
        }
        Ok(Shader { raw, label: label.to_string() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enables_are_hoisted_and_line_numbers_kept() {
        let src = "enable f16;\n\nfn a() -> f32 { return 1.0; }\n";
        let (text, offset) = assemble(src);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "enable wgpu_binding_array;");
        assert_eq!(lines[1], "enable f16;");
        // Caller line 3 lands at offset + 3 (1-based).
        assert_eq!(lines[offset + 3 - 1], "fn a() -> f32 { return 1.0; }");
        assert_eq!(text.matches("enable wgpu_binding_array;").count(), 1);
    }

    #[test]
    fn source_without_enables_starts_right_after_the_prelude() {
        let (text, offset) = assemble("fn b() {}");
        assert_eq!(text.lines().nth(offset).unwrap(), "fn b() {}");
    }
}
