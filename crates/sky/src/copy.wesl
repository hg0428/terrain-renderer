// Copies the view's HDR colour and motion into the transient inputs of the atmosphere composite.
// The composite cannot sample and write the same texture, so it reads these copies instead.
// Texels are copied with textureLoad: no filtering, no colour conversion. Motion is Rg16Float;
// only xy are meaningful.

@group(3) @binding(0) var copy_colour: texture_2d<f32>;
@group(3) @binding(1) var copy_motion: texture_2d<f32>;

struct CopyVertex {
    @builtin(position) position: vec4f,
}

@vertex
fn copy_vs(@builtin(vertex_index) vertex: u32) -> CopyVertex {
    let xy = vec2f(f32((vertex << 1u) & 2u), f32(vertex & 2u)) * 2.0 - 1.0;
    var out: CopyVertex;
    out.position = vec4f(xy, 0.0, 1.0);
    return out;
}

struct CopyOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
}

@fragment
fn copy_fs(in: CopyVertex) -> CopyOut {
    let texel = vec2i(in.position.xy);
    var out: CopyOut;
    out.color = textureLoad(copy_colour, texel, 0);
    out.motion = textureLoad(copy_motion, texel, 0).xy;
    return out;
}
