// Storage layouts match mesh::VertexGpu and two tightly packed 12-byte streams.
struct Full { p: vec3f, u: f32, n: vec3f, v: f32, t: vec4f }
struct Position { x: f32, y: f32, z: f32 }
struct Frame { normal: u32, angle: u32, uv: u32 }
@group(1) @binding(0) var<storage, read> full: array<Full>;
@group(1) @binding(1) var<storage, read> positions: array<Position>;
@group(1) @binding(2) var<storage, read> global_indices: array<u32>;
@group(1) @binding(3) var<storage, read> local_indices: array<u32>;
@group(1) @binding(4) var<storage, read> remap: array<u32>;
@group(1) @binding(5) var<storage, read> frames: array<Frame>;

struct Params { angle: f32, aspect: f32, height: f32, columns: f32 }
var<immediate> params: Params;
fn position(i: u32) -> vec3f {
    let p = positions[i];
    return vec3f(p.x, p.y, p.z);
}
fn project(p: vec3f) -> vec4f {
    return vec4f(p.xy * vec2f(params.aspect, 1.0), 0.5 + p.z * params.height, 1.0);
}

struct Visibility {
    @builtin(position) @invariant clip: vec4f,
    @location(0) @interpolate(flat) id: u32,
}
@vertex fn full_vs(@builtin(vertex_index) i: u32) -> Visibility {
    return Visibility(project(full[i].p), i);
}
@vertex fn split_vs(@builtin(vertex_index) i: u32) -> Visibility {
    return Visibility(project(position(i)), i);
}
@vertex fn pulled_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) piece: u32) -> Visibility {
    let i = global_indices[384u * piece + v];
    return Visibility(project(position(i)), i);
}
@vertex fn packed_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) piece: u32) -> Visibility {
    let word = local_indices[96u * piece + v / 4u];
    let index = (word >> (8u * (v % 4u))) & 255u;
    let i = remap[81u * piece + index];
    return Visibility(project(position(i)), i);
}
@vertex fn shared_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) piece: u32) -> Visibility {
    let i = remap[81u * piece + v];
    return Visibility(project(position(i)), i);
}
@vertex fn grid_vs(@builtin(vertex_index) v: u32, @builtin(instance_index) piece: u32) -> Visibility {
    let cols = u32(params.columns);
    let x = (piece % cols) * 8u + v % 9u;
    let y = (piece / cols) * 8u + v / 9u;
    let i = y * (cols * 8u + 1u) + x;
    return Visibility(project(position(i)), i);
}
// Check the winning fragment depth separately so the timed shader stays small.
@fragment fn depth_bits(v: Visibility) -> @location(0) vec4f {
    return unpack4x8unorm(bitcast<u32>(v.clip.z));
}
// A tagged coverage target for parity testing. No material evaluation in this pass.
@fragment fn visibility(v: Visibility) -> @location(0) vec4f {
    let key = v.id * 2654435761u;
    return vec4f(vec3f(vec3u(key, key >> 8u, key >> 16u) & vec3u(255u)) / 255.0, 1.0);
}

struct Shading {
    @builtin(position) @invariant clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) tangent: vec4f,
    @location(2) uv: vec2f,
}
@vertex fn reference_vs(@builtin(vertex_index) i: u32) -> Shading {
    let v = full[i];
    return Shading(project(v.p), v.n, v.t, vec2f(v.u, v.v));
}
@vertex fn compact_vs(@builtin(vertex_index) i: u32) -> Shading {
    let f = frames[i];
    let a = unpack2x16snorm(f.normal);
    var n = vec3f(a, 1.0 - abs(a.x) - abs(a.y));
    let flip = clamp(-n.z, 0.0, 1.0);
    n = normalize(n + vec3f(select(vec2f(flip), vec2f(-flip), a >= vec2f(0.0)), 0.0));
    let axis = select(vec3f(0,0,1), vec3f(0,1,0), (f.angle & 65536u) != 0u);
    let t0 = normalize(cross(axis, n));
    let phase = f32(f.angle & 32767u) * (6.28318530718 / 32768.0);
    let t = t0 * cos(phase) + cross(n, t0) * sin(phase);
    let sign = select(1.0, -1.0, (f.angle & 32768u) != 0u);
    return Shading(project(position(i)), n, vec4f(t, sign), unpack2x16unorm(f.uv));
}
// Stress normal, tangent, handedness and texture coordinates separately from
// the visibility timing. The narrow anisotropic lobe sweeps across the surface.
@fragment fn stress(v: Shading) -> @location(0) vec4f {
    let n = normalize(v.normal);
    let t = normalize(v.tangent.xyz - n * dot(n, v.tangent.xyz));
    let b = cross(n, t) * v.tangent.w;
    let h = normalize(vec3f(cos(params.angle), sin(params.angle), 0.77 * sign(params.height)));
    let x = dot(t, h) * 58.0;
    let y = dot(b, h) * 5.0;
    let highlight = exp(-x*x - y*y) * max(dot(n,h), 0.0);
    let detail = sin(6.28318530718 * (64.0 * v.uv.x + 37.0 * v.uv.y));
    return vec4f(0.12 + 0.3 * abs(n.z) + 0.55 * highlight,
        0.5 + 0.45 * dot(b,h), 0.5 + 0.4 * detail, 1.0);
}
