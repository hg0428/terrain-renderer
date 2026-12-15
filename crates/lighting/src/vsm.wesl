// Virtual shadow maps: layouts and the page arithmetic every VSM pass shares (marking,
// allocation, page drawing and lookups). Mirrored in Rust by `lighting::vsm`. No bindings here:
// each user declares its own.
//
// A virtual map is one shadow projection of one light for one camera view: a descriptor
// (`VsmMap`) and a chain of levels (`VsmLevel`, in `vsm_levels` from the map's first level),
// each a grid of pages of 128² texels with its own run of page-table entries. Both live in
// runtime-sized storage arrays, so the number of maps is limited only by the page-table budget.
// A clipmap (`VSM_KIND_CLIPMAP`, a directional light) has `level_count` levels of 128 × 128
// pages centred on the camera, texels doubling per level. The light's axes and the page grid
// are fixed to an anchor at rest with the receivers, so a page keeps its place (and its
// contents) while the camera moves. A level's page-table entry is addressed by its page
// coordinates modulo the level's width (toroidally), so a window that slides by a page reuses
// every other entry; a level whose grid doesn't slide has origin 0 and the modulo does nothing.
// A perspective face (`VSM_KIND_FACE`, a local light) is a pinhole view from the light along
// one axis: a level is a fixed grid of (128 >> level)² pages covering the face's tangent range,
// texels doubling per level, depth stored reversed as near / z. Its levels' `cam` is the
// face's centre texel, `texel` the tangent of one texel (a texel is that times the distance
// along the axis wide) and `depth_range` the near distance. A light has up to six faces, which
// are consecutive maps; a receiver reads the one its dominant axis from the light selects.

const VSM_PAGE: u32 = 128u;            // texels per page side
const VSM_WINDOW: i32 = 128;           // pages per clipmap level's window side
const VSM_MAX_LEVELS: u32 = 16u;       // levels per map at most
const VSM_NO_CLIPMAP: u32 = 0xffffffffu; // a light record's map when it has no shadows
const VSM_KIND_CLIPMAP: u32 = 0u;      // orthographic levels whose windows slide with the camera
const VSM_KIND_FACE: u32 = 1u;         // a perspective face of a local light: fixed grids, nothing slides
// Texels around a lookup that its filter may read (marking asks for the pages under them).
const VSM_FILTER_REACH: f32 = 6.0;

// Page-table entry: x, y = page coordinates (i32) the entry holds; z = state; w = the page's
// depth base (i32): light-space z from the anchor, counted in the level's page widths like x
// and y, so it stays exact however far the anchor is (a planet's centre is 6,400 km away; an
// f32 base there moves in half-metre steps).
const VSM_ALLOCATED: u32 = 0x80000000u; // has a physical page
const VSM_RENDERED: u32 = 0x40000000u;  // its physical page holds drawn depth
const VSM_DIRTY: u32 = 0x20000000u;     // must be drawn (new, or its casters changed)
const VSM_REQUESTED: u32 = 0x10000000u; // a pixel asked for it this frame
const VSM_PHYSICAL: u32 = 0x00ffffffu;  // physical page index

// Header flags.
const VSM_CACHE: u32 = 1u;             // keep drawn pages across frames

struct VsmLevel {
    cam: vec2f,            // the camera in the window: texels from its first corner
    origin: vec2i,         // the window's first page, in this level's pages from the anchor
    texel: f32,            // metres per texel
    depth_range: f32,      // metres of light-space z spanned by depth 0..1
    z_page: i32,           // the camera's light-space z from the anchor: whole page widths...
    z_in_page: f32,        // ...plus metres, in [0, one page width)
    entry_base: u32,       // first page-table entry of this level
    pages: u32,            // page-grid width: pages × pages entries from `entry_base`
    map: u32,              // the map this level belongs to
    kind: u32,             // VSM_KIND_*, the map's
}

// Page widths below the camera's a new page's depth base is set: a pixel picks a level whose
// window is about 16 times its distance across, so its receivers lie well within a quarter
// window of the camera along the light.
const VSM_BASE_DROP: i32 = 32;

// A map's own parameters, loaded on their own: a shader reads this descriptor
// (`vsm_params.maps[m]`) and the one level it needs (`vsm_levels[map.first_level + l]`), never
// a copy of every level, which a dynamically indexed array would force into slow per-thread
// memory.
struct VsmMap {
    rows: array<vec4f, 3>, // render axes → light axes: x, y across the light, z toward it
    kind: u32,             // VSM_KIND_*
    view: u32,
    level_count: u32,
    first_level: u32,      // index of level 0 in `vsm_levels`
    lod_scale: f32,        // log2(distance × lod_scale) is the level whose texel matches a pixel
    filter_levels: u32,    // coarser levels each pixel also asks for (filtering, penumbrae)
    coarse_from: u32,      // levels from here up ask for the pages around the camera
    coarse_radius: u32,    // in pages
    record: u32,           // the light record it shadows
    reach: f32,            // face: metres from the light past which nothing is lit (no pixel asks for a page there)
    faces: u32,            // face: how many consecutive maps (this one first, when a record names it) belong to the light
    dominant: f32,         // face: a receiver belongs to it while |x|, |y| <= dominant × distance along its axis
}

struct VsmHeader {
    map_count: u32,
    level_count: u32,      // levels of every map; entry bases rise with the level index
    used_entries: u32,     // page-table entries the levels use (the end of the last map's run; runs may leave gaps)
    entries: u32,          // page-table entries the table holds; each entry's frame stamp follows them all
    pool_pages: u32,       // physical pages
    pool_row: u32,         // physical pages per pool row
    pool_texels: u32,      // the pool's side in texels
    frame: u32,            // stamps when a page was last asked for
    retain: u32,           // frames an unrequested page is kept
    max_draws: u32,        // pages drawn per frame at most (the rest wait)
    flags: u32,            // VSM_CACHE
    _pad0: u32,
}

struct VsmParams {
    header: VsmHeader,
    maps: array<VsmMap>,
}

// A page listed for drawing this frame (`vsm_info[k]` for the k-th rectangle of the list).
struct VsmDraw {
    physical: u32,         // the physical page
    level: u32,            // index into `vsm_levels`
    page: vec2i,           // the page's coordinates in the level's grid
    base: i32,             // its depth base
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// Counters in front of the free-page stack (u32 words).
const VSM_FREE: u32 = 0u;       // pages on the stack
const VSM_TAKEN: u32 = 1u;      // pages taken this frame
const VSM_OVERFLOW: u32 = 2u;   // requested pages left without one this frame
const VSM_DRAWN: u32 = 3u;      // pages listed for drawing this frame (may exceed max_draws)
const VSM_PENDING: u32 = 4u;    // dirty pages beyond max_draws, drawn in a later frame
const VSM_RESIDENT: u32 = 5u;   // pages holding a physical page after allocation
const VSM_REQUESTS: u32 = 6u;   // entries asked for this frame
const VSM_NEEDED: u32 = 7u;     // requested entries without a physical page before allocation
const VSM_CLEAR_ARGS: u32 = 8u; // DrawIndirect of the clear: 6 vertices × listed pages
const VSM_PEAK_DRAWN: u32 = 12u;   // most pages listed in one frame since the last reset
const VSM_PEAK_PENDING: u32 = 13u; // most pages left for later in one frame since the last reset
const VSM_BIAS_COPY: u32 = 14u;    // this frame's level bias (f32 bits), for statistics
const VSM_STACK: u32 = 16u;     // the stack

// A render-space position in the map's light axes: a clipmap's are a rotation, a face's also
// move the origin to the light (`rows[i].w`, zero for a clipmap).
fn vsm_light(c: VsmMap, p: vec3f) -> vec3f {
    return vec3f(dot(c.rows[0].xyz, p) + c.rows[0].w, dot(c.rows[1].xyz, p) + c.rows[1].w, dot(c.rows[2].xyz, p) + c.rows[2].w);
}

// A render-space direction in the map's light axes.
fn vsm_light_dir(c: VsmMap, v: vec3f) -> vec3f {
    return vec3f(dot(c.rows[0].xyz, v), dot(c.rows[1].xyz, v), dot(c.rows[2].xyz, v));
}

// The level (fractional) whose texel matches a pixel at `distance` metres from the camera.
fn vsm_level_f(c: VsmMap, distance: f32) -> f32 {
    return log2(max(distance * c.lod_scale, 1e-30));
}

// The same for a point at light-space `lp` of any map: a face's texel grows with the distance
// from the light and shrinks off its axis (see `vsm_texel_metres`), so the level falls as the
// receiver moves away from the light.
fn vsm_map_level_f(c: VsmMap, distance: f32, lp: vec3f) -> f32 {
    if c.kind == VSM_KIND_FACE {
        return log2(max(distance * c.lod_scale * length(lp) / max(lp.z * lp.z, 1e-30), 1e-30));
    }
    return vsm_level_f(c, distance);
}

// Where the page table keeps the level bias every pixel adds to its level (f32 bits, ≥ 0):
// after the entries and their frame stamps. Allocation raises it while the pool can't hold
// every requested page, so a full pool coarsens every pixel's shadow evenly instead of leaving
// holes in the finest level, and lowers it again once the pool has room.
fn vsm_bias_word(h: VsmHeader) -> u32 {
    return 5u * h.entries;
}

// Light-space xy (metres from the camera) → window texel coordinates at a clipmap level.
fn vsm_texel(lv: VsmLevel, lxy: vec2f) -> vec2f {
    return lxy / lv.texel + lv.cam;
}

// A light-space position (metres) → window texel coordinates at a level of any kind. A face
// needs the point in front of its apex (z < 0).
fn vsm_map_texel(lv: VsmLevel, lp: vec3f) -> vec2f {
    if lv.kind == VSM_KIND_FACE {
        return lp.xy / (-lp.z * lv.texel) + lv.cam;
    }
    return vsm_texel(lv, lp.xy);
}

// Metres across one texel of a level at light-space `lp`, across the ray from the light (the
// way a penumbra's width is measured). A face's texel is a step of one tangent unit: at angle θ
// off the axis it subtends texel × cos²θ, so it is texel × z × cosθ wide, z the distance along
// the axis and cosθ = z / |lp|.
fn vsm_texel_metres(lv: VsmLevel, lp: vec3f) -> f32 {
    return select(lv.texel, lv.texel * lp.z * lp.z / max(length(lp), 1e-30), lv.kind == VSM_KIND_FACE);
}

// The page-table entry of a level's page: its coordinates modulo the level's width.
fn vsm_entry(lv: VsmLevel, page: vec2i) -> u32 {
    let w = i32(lv.pages);
    let slot = ((page % w) + w) % w;
    return lv.entry_base + u32(slot.y) * lv.pages + u32(slot.x);
}

// The physical page's first texel in the pool.
fn vsm_physical_origin(h: VsmHeader, physical: u32) -> vec2u {
    return vec2u(physical % h.pool_row, physical / h.pool_row) * VSM_PAGE;
}

// Metres from a page's depth base (in page widths from the anchor) up to the camera. The page
// difference is a small integer, so every term is small and exact.
fn vsm_above_base(lv: VsmLevel, base: i32) -> f32 {
    return f32(lv.z_page - base) * (lv.texel * f32(VSM_PAGE)) + lv.z_in_page;
}

// Depth 0..1 of light-space z (metres from the camera) in a page whose depth base is `base`.
// Reversed: larger is nearer the light.
fn vsm_depth(lv: VsmLevel, z: f32, base: i32) -> f32 {
    return (vsm_above_base(lv, base) + z) / lv.depth_range;
}

// Light-space z (metres from the camera) of a stored depth in a page with depth base `base`.
fn vsm_depth_z(lv: VsmLevel, depth: f32, base: i32) -> f32 {
    if lv.kind == VSM_KIND_FACE {
        // Reversed projective depth near / z, back to z toward the light (−distance along the
        // axis). Nothing drawn (0) is infinitely far.
        return -lv.depth_range / max(depth, 1e-30);
    }
    return depth * lv.depth_range - vsm_above_base(lv, base);
}
