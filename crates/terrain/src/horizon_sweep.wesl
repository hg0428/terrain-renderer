// One sun horizon level from its height raster. Along a row, away from the sun, the threshold at
// a texel is the higher of the threshold and the ground one texel sunward, lowered by one texel
// of the limb's slope. Unrolled, S(i) = i·d + max over j > i of (h(j) - j·d): a suffix maximum,
// which one workgroup per row computes as a parallel scan. Straight rays in a Cartesian frame, so
// the body's curvature is already in the heights. The sunward edge starts from the coarser level, which
// holds the terrain beyond this level's extent.
import terrain::horizon::{Horizon, HORIZON_NO_LEVEL};

@group(1) @binding(0) var<uniform> horizon: Horizon;
@group(1) @binding(1) var heights: texture_depth_2d;
@group(1) @binding(2) var<storage, read_write> thresholds: array<vec2f>;

fn ground(column: u32, row: u32) -> f32 {
    let d = textureLoad(heights, vec2u(column, row), 0);
    // Depth 0 is the clear value: nothing drawn there.
    return select(horizon.z_min, mix(horizon.z_min, horizon.z_max, d), d > 0.0);
}

// Bilinear thresholds of `level` at frame position `f`; z_min where it has none.
fn level_thresholds(level: u32, f: vec2f) -> vec2f {
    let n = horizon.size;
    let lv = horizon.levels[level];
    let half = f32(n) * 0.5;
    let uv = vec2f(f.x - lv.center.x, lv.center.y - f.y) / lv.texel + half - 0.5;
    if lv.valid == 0u || any(uv < vec2f(0.0)) || any(uv > vec2f(f32(n) - 1.001)) {
        return vec2f(horizon.z_min);
    }
    let i = vec2u(floor(uv));
    let w = uv - floor(uv);
    let base = level * n * n;
    let a = thresholds[base + i.y * n + i.x];
    let b = thresholds[base + i.y * n + i.x + 1u];
    let c = thresholds[base + (i.y + 1u) * n + i.x];
    let d = thresholds[base + (i.y + 1u) * n + i.x + 1u];
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

const THREADS: u32 = 256u;
var<workgroup> scan: array<vec2f, THREADS>;

@compute @workgroup_size(256)
fn horizon_sweep(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
    let n = horizon.size;
    let row = group.x;
    let level = horizon.raster_level;
    let lv = horizon.levels[level];
    let half = f32(n) * 0.5;
    let base = level * n * n + row * n;
    let y = lv.center.y + (half - (f32(row) + 0.5)) * lv.texel;
    let d = lv.texel * vec2f(horizon.tan_lo, horizon.tan_hi);
    let last = n - 1u;

    // The sunward texel sees only what lies beyond this level: the coarser level's threshold.
    var seed = vec2f(horizon.z_min);
    if horizon.seed_level != HORIZON_NO_LEVEL {
        let g = ground(last, row);
        let x = lv.center.x + (f32(last) + 0.5 - half) * lv.texel;
        let p = vec4f(x, y, g, 1.0);
        let q = vec3f(dot(horizon.seed_rows[0], p), dot(horizon.seed_rows[1], p), dot(horizon.seed_rows[2], p));
        // The frames' up axes are nearly parallel: carry the threshold's height above ground.
        seed = g + level_thresholds(horizon.seed_level, q.xy) - q.z;
    }

    // Tiles of THREADS texels from the sunward end, one texel per thread so neighbouring
    // threads touch neighbouring memory. Within a tile, a suffix maximum over threads (Hillis
    // and Steele) of g(j) = h(j) - j·d; across tiles, a carry. The terms stay within tens of
    // kilometres, well inside f32 precision. The size is a multiple of THREADS.
    var carry = seed - f32(last) * d;
    for (var tile = n / THREADS; tile > 0u; tile--) {
        let j = (tile - 1u) * THREADS + t;
        let g = vec2f(ground(j, row)) - f32(j) * d;
        scan[t] = g;
        workgroupBarrier();
        for (var offset = 1u; offset < THREADS; offset <<= 1u) {
            var v = scan[t];
            if t + offset < THREADS { v = max(v, scan[t + offset]); }
            workgroupBarrier();
            scan[t] = v;
            workgroupBarrier();
        }
        // Strictly sunward of j: the rest of this tile, then the tiles already done.
        var beyond = carry;
        if t + 1u < THREADS { beyond = max(beyond, scan[t + 1u]); }
        thresholds[base + j] = max(beyond + f32(j) * d, vec2f(horizon.z_min));
        carry = max(carry, scan[0]);
        workgroupBarrier();
    }
}
