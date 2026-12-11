// Texture reads for material code: explicit gradients only (decision 0008 §3).
import gpu::{tex2d_sample_grad, tex2d_sample_level};
import shaders::surface::Dual2;

// No texture: callers test against this before sampling.
const NO_TEXTURE: u32 = 0xffffffffu;

// Samples with the gradients the coordinate carries, so the mip level follows the footprint
// whichever path produced the input (forward raster, visibility-buffer resolve, ray hit).
fn sample_2d(tex: u32, smp: u32, uv: Dual2) -> vec4f {
    return tex2d_sample_grad(tex, smp, uv.v, uv.dx, uv.dy);
}

// `fallback` when `tex` is NO_TEXTURE.
fn sample_2d_or(tex: u32, smp: u32, uv: Dual2, fallback: vec4f) -> vec4f {
    if tex == NO_TEXTURE { return fallback; }
    return sample_2d(tex, smp, uv);
}
