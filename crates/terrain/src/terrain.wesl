import constants::{
    GRID_QUADS, HAS_STATE, TABLE_BASE, LOOKUP_BASE, LOOKUP_MASK, LOOKUP_LEN, CELL_BASE, SLOT_BASE,
};
import precision::{
    FrameView, Fixed3, GpuPos, gpu_pos, fixed3_sub, fixed3_add_local, frame_to_render,
    frame_dir_to_render, PRECISION_RESOLUTION,
};
import render_core::view::views;
import lighting::lights::{
    light_range, light_records, light_surface_with_indirect, EnclosureFill, ShadowReceiver,
};
import material::noise::material_hash3i;
import material::rock::{RockDescriptorGpu, rock_directional_micro_visibility};
import material::snow::SnowForm;
import shaders::surface::{SurfaceInput, dual2_const, dual3, dual3_footprint, lit_total, terminator_lifted, terminator_lift_interpolated};
import terrain::surface::{weight_snow, recover_surface};
import terrain::material::{evaluate_terrain_with_cavity, face_viewer};
import cull::cull::FrameEntry;

// Same bits as `GpuView::ids.y` and `FrameEntry::flags`.
const VIEW_HISTORY_VALID: u32 = 1u;
const VIEW_PREVIOUS_EQUALS_CURRENT: u32 = 2u;
const FRAME_PREVIOUS_EQUALS_CURRENT: u32 = 1u;

struct DrawParams {
    frame: FrameView,
    view: u32,
    _pad0: u32,
    _pad1: u32,
    diagnostic_level: u32,
    origin: GpuPos,
    radius_m: f32,
    pocket_depth_m: f32,
}
var<immediate> draw: DrawParams;

// Hardware indices address the resident grid. The base vertex directs both
// passes to the same immutable surface page, even as other slots stream in.
@group(3) @binding(0) var<storage, read> pages: array<u32>;
@group(3) @binding(1) var<storage, read> borders: array<u32>;
@group(3) @binding(2) var<storage, read> terrain_frames: array<FrameEntry>;
@group(3) @binding(3) var<storage, read> sky_occ: array<u32>;
@group(3) @binding(4) var<uniform> rock_desc: RockDescriptorGpu;
@group(3) @binding(5) var<uniform> snow_form: SnowForm;
@group(3) @binding(6) var indirect_occlusion: texture_2d<f32>;

const SIDE = GRID_QUADS + 1u;
const POINTS = SIDE * SIDE;
const RECORD = 4u * GRID_QUADS;
const WORDS = POINTS * select(1u, 3u, HAS_STATE);
const CELL_WORDS = 36u;

struct GridPoint {
    record: u32,
    page: u32,
    local: u32,
}

struct Axis {
    cell: u32,
    t: f32,
}

struct Owned {
    face: u32,
    x: Axis,
    y: Axis,
}

fn address(vertex: u32) -> GridPoint {
    let slot = vertex / POINTS;
    return GridPoint(slot * RECORD, slot * WORDS, vertex % POINTS);
}

fn displaced_height(page: u32, local: u32) -> f32 {
    let ground = bitcast<f32>(pages[page + local]);
    if HAS_STATE {
        return ground + bitcast<f32>(pages[page + POINTS + 2u * local]);
    }
    return ground;
}

// Same split as `placement::axis_of`. `s == 0` keeps a zero mask because `1 << 0` is 1.
fn axis_of(level: u32, tile: u32, local: u32) -> Axis {
    if level >= 13u {
        let s = level - 13u;
        let denom = GRID_QUADS << s;
        let mask = (1u << s) - 1u;
        var cell = tile >> s;
        var offset = (tile & mask) * GRID_QUADS + local;
        if offset >= denom {
            cell += 1u;
            offset -= denom;
        }
        if cell >= 8192u {
            return Axis(8191u, 1.0);
        }
        return Axis(cell, 2.0 * f32(offset) / f32(denom) - 1.0);
    }
    let s = 13u - level;
    let scaled = local << s;
    let cell_in = scaled / GRID_QUADS;
    let rem = scaled - cell_in * GRID_QUADS;
    let cell = tile * (1u << s) + cell_in;
    if cell >= 8192u {
        return Axis(8191u, 1.0);
    }
    return Axis(cell, 2.0 * f32(rem) / f32(GRID_QUADS) - 1.0);
}

fn consider(best: Owned, face: u32, edge: u32, along: Axis) -> Owned {
    let row = TABLE_BASE + (face * 4u + edge) * 2u;
    let other = pages[row];
    if other >= best.face {
        return best;
    }
    let shared_edge = pages[row + 1u];
    let neg = Axis(0u, -1.0);
    let pos = Axis(8191u, 1.0);
    if shared_edge == 0u { return Owned(other, neg, along); }
    if shared_edge == 1u { return Owned(other, pos, along); }
    if shared_edge == 2u { return Owned(other, along, neg); }
    return Owned(other, along, pos);
}

fn find_cell(key: u32) -> u32 {
    var i = key * 0x9E3779B1u;
    i = ((i ^ (i >> 16u)) * 0x85EBCA77u) & LOOKUP_MASK;
    for (var n = 0u; n < LOOKUP_LEN; n++) {
        let slot = LOOKUP_BASE + i * 2u;
        let found = pages[slot];
        if found == key { return pages[slot + 1u]; }
        if found == 0xFFFFFFFFu { return 0u; }
        i = (i + 1u) & LOOKUP_MASK;
    }
    return 0u;
}

fn cell_vec(cell: u32, word: u32) -> vec4f {
    let i = CELL_BASE + cell * CELL_WORDS + word;
    return vec4f(
        bitcast<f32>(pages[i]),
        bitcast<f32>(pages[i + 1u]),
        bitcast<f32>(pages[i + 2u]),
        bitcast<f32>(pages[i + 3u]),
    );
}

fn eval_cell(cell: u32, u: f32, v: f32, height: f32) -> Fixed3 {
    let i = CELL_BASE + cell * CELL_WORDS;
    let center = Fixed3(
        vec3i(bitcast<i32>(pages[i]), bitcast<i32>(pages[i + 1u]), bitcast<i32>(pages[i + 2u])),
        vec3u(pages[i + 3u], pages[i + 4u], pages[i + 5u]),
    );
    let radial = cell_vec(cell, 8u);
    let du = cell_vec(cell, 12u);
    let dv = cell_vec(cell, 16u);
    let duu = cell_vec(cell, 20u);
    let duv = cell_vec(cell, 24u);
    let dvv = cell_vec(cell, 28u);
    let b = i + 32u;
    let band_steps = vec3i(bitcast<i32>(pages[b]), bitcast<i32>(pages[b + 1u]), bitcast<i32>(pages[b + 2u]));
    let delta = u * (du.xyz + u * duu.xyz + v * duv.xyz) + v * (dv.xyz + v * dvv.xyz);
    let bands = round(height / 1024.0);
    let remainder = height - 1024.0 * bands;
    let small = delta + (remainder * radial.xyz + (height * radial.w) * delta);
    let local = i32(bands) * band_steps + vec3i(round(small / (4.0 * PRECISION_RESOLUTION)));
    return fixed3_add_local(center, local, 2u);
}

fn grid_position(page: u32, local: u32) -> Fixed3 {
    let slot = page / WORDS;
    let key = SLOT_BASE + slot * 4u;
    let face = pages[key];
    let level = pages[key + 1u];
    let tx = pages[key + 2u];
    let ty = pages[key + 3u];
    let x = local % SIDE;
    let y = local / SIDE;
    let ax = axis_of(level, tx, x);
    let ay = axis_of(level, ty, y);
    var owned = Owned(face, ax, ay);
    let last = (1u << level) - 1u;
    if tx == 0u && x == 0u { owned = consider(owned, face, 0u, ay); }
    if tx == last && x == GRID_QUADS { owned = consider(owned, face, 1u, ay); }
    if ty == 0u && y == 0u { owned = consider(owned, face, 2u, ax); }
    if ty == last && y == GRID_QUADS { owned = consider(owned, face, 3u, ax); }
    let cell = find_cell((owned.face << 26u) | (owned.x.cell << 13u) | owned.y.cell);
    return eval_cell(cell, owned.x.t, owned.y.t, displaced_height(page, local));
}

fn shape_normal(a: GridPoint, radial: vec3f) -> vec3f {
    let x = a.local % SIDE;
    let y = a.local / SIDE;
    if min(x,y) == 0u || max(x,y) == GRID_QUADS {
        // Same clockwise walk as borders::perimeter, with the origin first.
        var edge = x;
        if y != 0u {
            if x == GRID_QUADS { edge = GRID_QUADS + y; }
            else if y == GRID_QUADS { edge = 3u * GRID_QUADS - x; }
            else { edge = 4u * GRID_QUADS - y; }
        }
        let oct = unpack2x16snorm(borders[a.record + edge]);
        let z = 1.0 - abs(oct.x) - abs(oct.y);
        let t = max(-z, 0.0);
        return normalize(vec3f(oct + select(vec2f(t), vec2f(-t), oct >= vec2f(0.0)), z));
    }
    let u = fixed3_sub(grid_position(a.page, a.local+1u), grid_position(a.page, a.local-1u));
    let v = fixed3_sub(grid_position(a.page, a.local+SIDE), grid_position(a.page, a.local-SIDE));
    let n = cross(u, v);
    if dot(n,n) < 1e-20 { return radial; }
    return normalize(select(-n, n, dot(n, radial) >= 0.0));
}

struct Varying {
    @builtin(position) @invariant clip: vec4f,
    @location(0) position: vec3f,
    @location(1) radial: vec3f,
    @location(2) height: f32,
    @location(3) cur_clip: vec4f,
    @location(4) prev_clip: vec4f,
    @location(5) @interpolate(flat) zero_motion: u32,
    @location(6) weighted_snow: vec4f,
    @location(7) shape: vec3f,
    @location(8) region: vec4f, // body-fixed offset and covered fraction
    // Per-vertex terms of the shadow terminator lift (`terminator_lift_interpolated`).
    @location(10) lift_d: vec3f,
    @location(11) lift_nn_diag: vec3f,
    @location(12) lift_nn_off: vec3f,
}

// Everything the shaded surface needs from one resident grid point, in render space of `frame`.
// The raster vertex stage and the trace export both decode vertices here.
struct TerrainVertex {
    fixed: Fixed3,
    position: vec3f,
    radial: vec3f,
    height: f32,
    weighted_snow: vec4f,
    shape: vec3f,
    region: vec4f, // body-fixed offset and covered fraction
}

fn terrain_vertex(
    vertex: u32, frame: FrameView, origin: GpuPos, radius_m: f32, pocket_depth_m: f32,
) -> TerrainVertex {
    let a = address(vertex);
    let fixed = grid_position(a.page, a.local);
    let radial = normalize(fixed3_sub(fixed, Fixed3(vec3i(0), vec3u(0u))));
    let shape = shape_normal(a, radial);
    let height = bitcast<f32>(pages[a.page + a.local]);
    var weighted_snow = vec4f(0.0);
    if HAS_STATE {
        let i = a.page + POINTS + 2u * a.local;
        let depth_m = bitcast<f32>(pages[i]);
        let packed = unpack4x8unorm(pages[i + 1u]);
        let raw_snow = vec4f(
            depth_m,
            packed.x * 917.0,
            packed.y * packed.y * 0.01,
            packed.z,
        );
        weighted_snow = weight_snow(raw_snow);
    }
    var region = vec4f(0.0);
    if HAS_STATE {
        // Depth is radial. A unit horizontal cell covers more rock on a cliff.
        // Fill unresolved pockets before coating the whole cell. Interpolate
        // area separately from volume, including across bare vertices.
        var area = select(0.0, 1.0, weighted_snow.x > 0.0);
        if pocket_depth_m < 0.0 {
            area = 0.0;
        } else if pocket_depth_m > 0.0 {
            area = saturate(weighted_snow.x * max(dot(shape, radial), 0.0) / pocket_depth_m);
        }
        region.w = area;
    }
    if radius_m > 0.0 {
        region = vec4f(fixed3_sub(fixed, gpu_pos(origin)), region.w);
    }
    let position = frame_to_render(frame, fixed);
    return TerrainVertex(
        fixed, position, frame_dir_to_render(frame, radial), height, weighted_snow,
        frame_dir_to_render(frame, shape), region,
    );
}

@vertex fn terrain_vs(@builtin(vertex_index) vertex: u32) -> Varying {
    let entry = terrain_frames[draw.view];
    let v = terrain_vertex(vertex, entry.current, draw.origin, draw.radius_m, draw.pocket_depth_m);
    let position = v.position;
    let clip = views[draw.view].clip_from_render * vec4f(position, 1.0);
    // Terrain does not deform, so motion is only the camera and the body. Exact zero when there
    // is no history, or every input bit of the view and the body frame matches last frame.
    let no_history = (views[draw.view].ids.y & VIEW_HISTORY_VALID) == 0u;
    let unchanged = (entry.flags & FRAME_PREVIOUS_EQUALS_CURRENT) != 0u
        && (views[draw.view].ids.y & VIEW_PREVIOUS_EQUALS_CURRENT) != 0u;
    let zero = select(0u, 1u, no_history || unchanged);
    var prev_clip = clip;
    if zero == 0u {
        let previous = frame_to_render(entry.previous, v.fixed);
        prev_clip = views[draw.view].previous_clip_from_render * vec4f(previous, 1.0);
    }
    let n = normalize(v.shape);
    return Varying(
        clip, position, v.radial, v.height,
        clip, prev_clip, zero, v.weighted_snow, v.shape, v.region,
        dot(position, n) * n, n * n, vec3f(n.x * n.y, n.x * n.z, n.y * n.z),
    );
}

@vertex fn terrain_depth_vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) @invariant vec4f {
    let a = address(vertex);
    let entry = terrain_frames[draw.view];
    let position = frame_to_render(entry.current, grid_position(a.page, a.local));
    return views[draw.view].clip_from_render * vec4f(position, 1.0);
}

struct FsOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
}

fn pixel_position(clip: vec4f, render_size: vec2f) -> vec2f {
    let ndc = clip.xy / clip.w;
    return vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * render_size;
}

fn decode_octahedral(oct_unorm: vec2f) -> vec3f {
    let e = oct_unorm * 2.0 - 1.0;
    let z = 1.0 - abs(e.x) - abs(e.y);
    let t = max(-z, 0.0);
    return normalize(vec3f(e + select(vec2f(t), vec2f(-t), e >= vec2f(0.0)), z));
}

// Samples the preintegrated regional sky-visibility & bent-normal map (if active).
// Returns vec4f(bent_normal_render, sky_visibility), fading cleanly to (fallback, 1.0) at borders.
fn sample_sky_occlusion(
    offset_body: vec3f,
    anchor: vec3f,
    axes: mat3x3f,
    fallback_normal: vec3f,
) -> vec4f {
    let half_ext = bitcast<f32>(sky_occ[2]);
    if half_ext <= 0.0 || draw.radius_m <= 0.0 {
        return vec4f(fallback_normal, 1.0);
    }
    let up = normalize(anchor);
    let pole = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(up.z) > 0.999999);
    let east = normalize(cross(pole, up));
    let north = cross(up, east);
    let e_m = dot(offset_body, east);
    let n_m = dot(offset_body, north);
    let uv = vec2f(e_m, n_m) / (2.0 * half_ext) + 0.5;
    if any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) {
        return vec4f(fallback_normal, 1.0);
    }
    let w = sky_occ[0];
    let h = sky_occ[1];
    let fx = uv.x * f32(w - 1u);
    let fy = uv.y * f32(h - 1u);
    let x0 = min(u32(floor(fx)), w - 1u);
    let y0 = min(u32(floor(fy)), h - 1u);
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = unpack4x8unorm(sky_occ[4u + y0 * w + x0]);
    let c10 = unpack4x8unorm(sky_occ[4u + y0 * w + x1]);
    let c01 = unpack4x8unorm(sky_occ[4u + y1 * w + x0]);
    let c11 = unpack4x8unorm(sky_occ[4u + y1 * w + x1]);
    let c = mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);

    let bent_enu = decode_octahedral(c.xy);
    let bent_body = east * bent_enu.x + north * bent_enu.y + up * bent_enu.z;
    let bent_render = normalize(axes * bent_body);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let blend = smoothstep(0.0, 0.14, edge);
    let vis = mix(1.0, clamp(c.z, 0.18, 1.0), blend);
    let bent = normalize(mix(fallback_normal, bent_render, blend));
    return vec4f(bent, vis);
}

// Glints. Settled snow grains are rounded, and a sphere returns a highlight toward every
// viewer: at the point of the grain whose normal is the half vector. A pixel holding many grains
// therefore sees as many highlights as grains and no sparkle; the smooth specular is already
// their mean. Once single grains are resolved, each shows its own highlight. The grains are a
// jittered body-fixed lattice at the grain diameter d, nearest point wins; the highlight is the
// sphere of radius 0.3 d around the point displaced by r h from the grain's centre. A plane
// through points of density 1/d³ is covered by such spheres in the fraction (4/3)π(0.3)³, so
// inside one the specular is scaled by the reciprocal and outside by zero: mean one, less a
// few percent where neighbouring spheres overlap. The highlight's true size (the sun's image
// in a sphere of radius r, about r times the sun's angular radius) is far below a pixel even
// here, so the sphere stands for the pixel that contains it. Flat-faceted crystals, which
// sparkle at any distance, need grain shape from the cook and are not modelled.
fn snow_unit(cell: vec3i, seed: u32) -> f32 {
    return (f32(material_hash3i(cell.x, cell.y, cell.z, seed)) + 0.5) / 4294967296.0;
}

fn snow_grain_highlights(offset_body: vec3f, footprint_m: f32, h_body: vec3f, grain_radius_m: f32) -> f32 {
    let diameter = 2.0 * grain_radius_m;
    if diameter <= 0.0 || footprint_m <= 0.0 { return 1.0; }
    // Faded in over the octave below one grain diameter.
    let resolved = saturate(log2(diameter / footprint_m));
    if resolved <= 0.0 { return 1.0; }
    let p = offset_body / diameter;
    let base = vec3i(floor(p));
    let shift = 0.5 * h_body;
    var nearest = 1e9;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let c = base + vec3i(x, y, z);
                let jitter = vec3f(snow_unit(c, 0x3c6ef372u), snow_unit(c, 0xa54ff53au), snow_unit(c, 0x510e527fu));
                let r = p - (vec3f(c) + jitter + shift);
                nearest = min(nearest, dot(r, r));
            }
        }
    }
    let fraction = 4.18879 * 0.027;
    let highlight = select(0.0, 1.0 / fraction, nearest < 0.09);
    return mix(1.0, highlight, resolved);
}

@fragment fn terrain_fs(input: Varying) -> FsOut {
    var out: FsOut;
    out.motion = vec2f(0.0);
    if input.zero_motion == 0u {
        let size = views[draw.view].render_size.xy;
        out.motion = pixel_position(input.prev_clip, size) - pixel_position(input.cur_clip, size);
    }
    let p = dual3(input.position, dpdx(input.position), dpdy(input.position));
    let offset = dual3(input.region.xyz, dpdx(input.region.xyz), dpdy(input.region.xyz));
    if draw.diagnostic_level != 0xffffffffu {
        let t = f32(draw.diagnostic_level) * 2.4;
        out.color = vec4f(0.45 + 0.24 * cos(t + vec3f(0.0, 2.09, 4.19)), 1.0);
        return out;
    }
    let radial = normalize(input.radial);
    let normal = normalize(input.shape);
    let axis = select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), abs(normal.z) > 0.92);
    let tangent = vec4f(normalize(cross(axis, normal)), 1.0);
    let v = normalize(-p.v);
    let uv = dual2_const(vec2f(0.0));
    let surface = SurfaceInput(p, normal, tangent, uv, uv, vec4f(1.0), true, dual3_footprint(p), v, 0u, 0u, 0u);
    var terrain = recover_surface(input.height, input.weighted_snow);
    var covered = input.region.w;
    var authored = HAS_STATE;
    if draw.pocket_depth_m < 0.0 {
        terrain.snow.depth_m = 0.0;
        covered = 0.0;
        authored = true;
    }
    let f = draw.frame;
    let axes = mat3x3f(f.axis_x.xyz, f.axis_y.xyz, f.axis_z.xyz);
    let anchor = fixed3_sub(gpu_pos(draw.origin), Fixed3(vec3i(0), vec3u(0u)));
    let eval_t = evaluate_terrain_with_cavity(surface, radial, terrain, authored, offset, covered, axes, anchor, draw.radius_m, rock_desc, snow_form, views[draw.view].jitter.xy);
    var sample = eval_t.sample;
    // Shadows are looked up from the smooth surface the shape normals describe (the shared
    // terminator lift), against the plane of the flat facet the casters were drawn with.
    // Material relief never enters shadow lookups.
    var flat = normalize(cross(dpdx(input.position), dpdy(input.position)));
    if dot(flat, normal) < 0.0 { flat = -flat; }
    let lift = terminator_lift_interpolated(input.position, input.lift_d, input.lift_nn_diag, input.lift_nn_off);
    let receiver = ShadowReceiver(terminator_lifted(input.position, lift, flat), flat);
    sample = face_viewer(sample, v);
    let occ = sample_sky_occlusion(offset.v, anchor, axes, sample.geom.geometric_normal);
    // Snow relief reaches sky light through the shading normal of the irradiance lookup. Sky
    // visibility stays a property of the terrain around the pixel, so the terrain fill, which
    // scales with the hidden fraction, never copies the snow's micro-relief.
    let snow_opacity = sample.env0.coverage * (1.0 - 1.0 / (1.0 + sample.env0.scattering * sample.env0.thickness));
    // Macro hemisphere sky visibility (`occ.w`) and material micro-crevice cavity are separate
    // physical quantities: the first scales open-sky irradiance and drives the enclosure fill,
    // the second attenuates indirect light inside tight cracks and recessed bedding seams
    // (multi-bounce chromatic occlusion in `environment_surface_occluded`). `rock_cavity`
    // already fades to 1 where snow cover or distance hides the rock detail.
    let sky_vis = occ.w;
    let micro_cavity = eval_t.rock_cavity;
    let range0 = light_range(draw.view);
    // The fallback is a 1×1 white texture when no depth-helper pass published occlusion.
    let ao_max = vec2i(textureDimensions(indirect_occlusion)) - vec2i(1);
    let ao_texel = clamp(vec2i(floor(input.clip.xy)), vec2i(0), ao_max);
    let indirect_ao = textureLoad(indirect_occlusion, ao_texel, 0).r;
    // Directional micro-shadowing of stepped bed ledges and fracture crevices toward the
    // primary light: recessed seams and undercut lip undersides fall into crisp directional
    // shadow while proud treads stay lit. Replaces the isotropic cavity-darkening heuristic
    // with the shared material/light-response model the path tracer also uses.
    var rock_micro_vis = 1.0;
    if range0.y > 0u {
        var micro = eval_t.micro;
        micro.bed_h *= 1.0 - snow_opacity;
        micro.crevice *= 1.0 - snow_opacity;
        if micro.bed_h > 1e-4 || micro.crevice > 0.001 {
            let l0 = light_records[range0.x].toward;
            rock_micro_vis = rock_directional_micro_visibility(micro, l0, sample.geom.geometric_normal);
        }
    }
    // Occluding terrain reflects light into the hidden part of the sky; take its albedo from here.
    let fill_albedo = mix(sample.base.color, sample.env0.color, sample.env0.coverage);
    let fill = EnclosureFill(radial, fill_albedo, draw.radius_m > 0.0);
    var highlights = 1.0;
    if range0.y > 0u && sample.env0.coverage > 0.0 && terrain.snow.depth_m > 0.0 {
        let h_body = transpose(axes) * normalize(light_records[range0.x].toward + v);
        let g = snow_grain_highlights(offset.v, surface.footprint, h_body, terrain.snow.grain_radius_m);
        highlights = mix(1.0, g, sample.env0.coverage);
    }
    let lit = light_surface_with_indirect(sample, draw.view, v, receiver, sky_vis, occ.xyz, micro_cavity, indirect_ao, rock_micro_vis,
        draw.radius_m > 0.0 || sample.env0.coverage > 0.0, fill, highlights);
    out.color = vec4f(lit_total(lit.lit) * views[draw.view].exposure.x, 1.0);
    return out;
}
