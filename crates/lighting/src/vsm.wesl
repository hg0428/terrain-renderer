// Virtual shadow maps: layouts and the page arithmetic every VSM pass shares (marking,
// allocation, page drawing and lookups). Mirrored in Rust by `lighting::vsm`. No bindings here:
// each user declares its own.
//
// A clipmap is one directional light's shadow for one camera view: `level_count` levels of
// 128 × 128 pages of 128² texels, centred on the camera, texels doubling per level. The light's
// axes and the page grid are fixed to an anchor at rest with the receivers, so a page keeps its
// place (and its contents) while the camera moves. A page-table entry is addressed by its page
// coordinates modulo 128 (toroidally), so a window that slides by a page reuses every other entry.

const VSM_PAGE: u32 = 128u;            // texels per page side
const VSM_WINDOW: i32 = 128;           // pages per level window side
const VSM_LEVEL_ENTRIES: u32 = 16384u; // page-table entries per level
const VSM_MAX_LEVELS: u32 = 16u;
const VSM_MAX_CLIPMAPS: u32 = 4u;
const VSM_NO_CLIPMAP: u32 = 0xffffffffu;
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
}

// Page widths below the camera's a new page's depth base is set: a pixel picks a level whose
// window is about 16 times its distance across, so its receivers lie well within a quarter
// window of the camera along the light.
const VSM_BASE_DROP: i32 = 32;

// A clipmap's own parameters, loaded on their own: a shader reads these and the one level it
// needs (`vsm_params.clipmaps[i].levels[l]`), never a copy of the whole clipmap, which a
// dynamically indexed level array would force into slow per-thread memory.
struct VsmClip {
    rows: array<vec4f, 3>, // render axes → light axes: x, y across the light, z toward it
    view: u32,
    level_count: u32,
    entry_base: u32,       // first page-table entry of level 0
    lod_scale: f32,        // log2(distance × lod_scale) is the level whose texel matches a pixel
    filter_levels: u32,    // coarser levels each pixel also asks for (filtering, penumbrae)
    coarse_from: u32,      // levels from here up ask for the pages around the camera
    coarse_radius: u32,    // in pages
    record: u32,           // the light record it shadows
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}

struct VsmClipmap {
    clip: VsmClip,
    levels: array<VsmLevel, 16>,
}

struct VsmHeader {
    clipmap_count: u32,
    pool_pages: u32,       // physical pages
    pool_row: u32,         // physical pages per pool row
    pool_texels: u32,      // the pool's side in texels
    frame: u32,            // stamps when a page was last asked for
    retain: u32,           // frames an unrequested page is kept
    max_draws: u32,        // pages drawn per frame at most (the rest wait)
    flags: u32,            // VSM_CACHE
    entries: u32,          // page-table entries; each entry's frame stamp follows them all
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct VsmParams {
    header: VsmHeader,
    clipmaps: array<VsmClipmap, 4>,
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

fn vsm_light(c: VsmClip, p: vec3f) -> vec3f {
    return vec3f(dot(c.rows[0].xyz, p), dot(c.rows[1].xyz, p), dot(c.rows[2].xyz, p));
}

// The level (fractional) whose texel matches a pixel at `distance` metres from the camera.
fn vsm_level_f(c: VsmClip, distance: f32) -> f32 {
    return log2(max(distance * c.lod_scale, 1e-30));
}

// Where the page table keeps the level bias every pixel adds to its level (f32 bits, ≥ 0):
// after the entries and their frame stamps. Allocation raises it while the pool can't hold
// every requested page, so a full pool coarsens every pixel's shadow evenly instead of leaving
// holes in the finest level, and lowers it again once the pool has room.
fn vsm_bias_word(h: VsmHeader) -> u32 {
    return 5u * h.entries;
}

// Light-space xy (metres from the camera) → window texel coordinates at a level.
fn vsm_texel(lv: VsmLevel, lxy: vec2f) -> vec2f {
    return lxy / lv.texel + lv.cam;
}

// Window texel → window page, or (-1, -1) outside the window.
fn vsm_window_page(texel: vec2f) -> vec2i {
    let p = vec2i(floor(texel / f32(VSM_PAGE)));
    if any(p < vec2i(0)) || any(p >= vec2i(VSM_WINDOW)) { return vec2i(-1); }
    return p;
}

fn vsm_entry(c: VsmClip, level: u32, page: vec2i) -> u32 {
    let slot = ((page % VSM_WINDOW) + VSM_WINDOW) % VSM_WINDOW;
    return c.entry_base + level * VSM_LEVEL_ENTRIES + u32(slot.y) * u32(VSM_WINDOW) + u32(slot.x);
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
    return depth * lv.depth_range - vsm_above_base(lv, base);
}
