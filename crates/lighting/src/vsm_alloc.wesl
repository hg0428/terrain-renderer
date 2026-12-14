// Virtual shadow maps: page allocation. One workgroup walks the page tables of every clipmap:
// it frees pages whose window slot now holds another page, gives requested pages a physical
// page (coarse levels first, so a full pool costs fine detail, never coverage), and lists the
// pages to draw this frame in `cull::bin`'s rectangle format, with what drawing needs.
import lighting::vsm::{
    VsmParams, VsmLevel, VSM_PAGE, VSM_WINDOW, VSM_LEVEL_ENTRIES, VSM_MAX_LEVELS,
    VSM_ALLOCATED, VSM_RENDERED, VSM_DIRTY, VSM_REQUESTED, VSM_PHYSICAL, VSM_CACHE, VSM_FREE,
    VSM_TAKEN, VSM_OVERFLOW, VSM_DRAWN, VSM_PENDING, VSM_RESIDENT, VSM_REQUESTS, VSM_NEEDED,
    VSM_CLEAR_ARGS, VSM_PEAK_DRAWN, VSM_PEAK_PENDING, VSM_BIAS_COPY, VSM_STACK, VSM_BASE_DROP,
    vsm_above_base, vsm_bias_word,
};
import cull::bin::{BinList, BinRect};

@group(1) @binding(0) var<storage, read> vsm_params: VsmParams;
@group(1) @binding(1) var<storage, read_write> vsm_table: array<u32>;
@group(1) @binding(2) var<storage, read_write> vsm_free: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> vsm_list: BinList;
@group(1) @binding(4) var<storage, read_write> vsm_info: array<vec4u>;

const THREADS: u32 = 1024u;

// The clipmap, level and slot of entry i, or level ≥ level_count when i is past every clipmap.
struct Slot {
    clipmap: u32,
    level: u32,
    slot: vec2i,
}

fn slot_of(i: u32) -> Slot {
    var base = 0u;
    for (var c = 0u; c < vsm_params.header.clipmap_count; c++) {
        let n = vsm_params.clipmaps[c].clip.level_count * VSM_LEVEL_ENTRIES;
        if i < base + n {
            let r = i - base;
            let s = r % VSM_LEVEL_ENTRIES;
            return Slot(c, r / VSM_LEVEL_ENTRIES, vec2i(i32(s % u32(VSM_WINDOW)), i32(s / u32(VSM_WINDOW))));
        }
        base += n;
    }
    return Slot(0u, VSM_MAX_LEVELS, vec2i(0));
}

// The page a slot holds in the level's current window.
fn expected(lv: VsmLevel, slot: vec2i) -> vec2i {
    return lv.origin + (((slot - lv.origin) % VSM_WINDOW) + VSM_WINDOW) % VSM_WINDOW;
}

fn push_free(physical: u32) {
    let k = atomicAdd(&vsm_free[VSM_FREE], 1u);
    atomicStore(&vsm_free[VSM_STACK + k], physical);
}

// Where entry i's frame stamp is (after every entry).
fn stamp(i: u32) -> u32 {
    return 4u * vsm_params.header.entries + i;
}

fn total_entries() -> u32 {
    var n = 0u;
    for (var c = 0u; c < vsm_params.header.clipmap_count; c++) {
        n += vsm_params.clipmaps[c].clip.level_count * VSM_LEVEL_ENTRIES;
    }
    return n;
}

fn barrier_all() {
    storageBarrier();
    workgroupBarrier();
}

// ---- reset: empty page tables, every physical page free ----
@compute @workgroup_size(256, 1, 1)
fn vsm_reset(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let h = vsm_params.header;
    if i < h.entries {
        vsm_table[4u * i + 0u] = 0u;
        vsm_table[4u * i + 1u] = 0u;
        vsm_table[4u * i + 2u] = 0u;
        vsm_table[4u * i + 3u] = 0u;
        vsm_table[stamp(i)] = 0u;
    }
    if i == 0u {
        vsm_table[vsm_bias_word(h)] = bitcast<u32>(0.0);
    }
    if i < h.pool_pages {
        atomicStore(&vsm_free[VSM_STACK + i], h.pool_pages - 1u - i);
    }
    if i < VSM_STACK {
        atomicStore(&vsm_free[i], select(0u, h.pool_pages, i == VSM_FREE));
    }
}

// ---- allocate ----
@compute @workgroup_size(1024, 1, 1)
fn vsm_allocate(@builtin(local_invocation_index) tid: u32) {
    let h = vsm_params.header;
    let total = total_entries();
    if tid == 0u {
        // This frame's counters; the clear arguments are written at the end, and the peaks
        // persist until a reset.
        for (var k = VSM_TAKEN; k <= VSM_NEEDED; k++) {
            atomicStore(&vsm_free[k], 0u);
        }
    }
    barrier_all();

    // Pass 1: take back pages whose slot moved on or that nobody asked for in `retain` frames,
    // add the pages around the camera of the coarse levels to the requests, and count the
    // requests that need a page.
    for (var i = tid; i < total; i += THREADS) {
        let s = slot_of(i);
        let c = vsm_params.clipmaps[s.clipmap].clip;
        let lv = vsm_params.clipmaps[s.clipmap].levels[s.level];
        let w = expected(lv, s.slot);
        var state = vsm_table[4u * i + 2u];
        var requested = (state & VSM_REQUESTED) != 0u;
        if s.level >= c.coarse_from {
            let from_camera = abs(w - lv.origin - vec2i(VSM_WINDOW / 2));
            requested = requested || all(from_camera <= vec2i(i32(c.coarse_radius)));
        }
        let held = vec2i(bitcast<i32>(vsm_table[4u * i]), bitcast<i32>(vsm_table[4u * i + 1u]));
        if any(held != w) {
            if (state & VSM_ALLOCATED) != 0u { push_free(state & VSM_PHYSICAL); }
            state = 0u;
            vsm_table[4u * i + 0u] = bitcast<u32>(w.x);
            vsm_table[4u * i + 1u] = bitcast<u32>(w.y);
        } else if (state & VSM_ALLOCATED) != 0u && !requested && h.frame - vsm_table[stamp(i)] > h.retain {
            push_free(state & VSM_PHYSICAL);
            state = 0u;
        }
        if requested {
            vsm_table[stamp(i)] = h.frame;
            atomicAdd(&vsm_free[VSM_REQUESTS], 1u);
            if (state & VSM_ALLOCATED) == 0u {
                atomicAdd(&vsm_free[VSM_NEEDED], 1u);
            } else if (h.flags & VSM_CACHE) == 0u {
                state |= VSM_DIRTY;
            }
        }
        vsm_table[4u * i + 2u] = (state & ~VSM_REQUESTED) | select(0u, VSM_REQUESTED, requested);
    }
    barrier_all();

    // Pass 2, only when the free pages can't cover the requests: drop every cached page nobody
    // asked for this frame.
    if atomicLoad(&vsm_free[VSM_NEEDED]) > atomicLoad(&vsm_free[VSM_FREE]) {
        for (var i = tid; i < total; i += THREADS) {
            let state = vsm_table[4u * i + 2u];
            if (state & VSM_ALLOCATED) != 0u && (state & VSM_REQUESTED) == 0u {
                push_free(state & VSM_PHYSICAL);
                vsm_table[4u * i + 2u] = 0u;
            }
        }
    }
    barrier_all();
    let available = atomicLoad(&vsm_free[VSM_FREE]);
    barrier_all();

    // Pass 3, coarsest level first: allocate, and list the dirty pages for drawing.
    for (var level = i32(VSM_MAX_LEVELS) - 1; level >= 0; level--) {
        var base = 0u;
        for (var ci = 0u; ci < h.clipmap_count; ci++) {
            let c = vsm_params.clipmaps[ci].clip;
            let first = base + u32(level) * VSM_LEVEL_ENTRIES;
            base += c.level_count * VSM_LEVEL_ENTRIES;
            if u32(level) >= c.level_count { continue; }
            let lv = vsm_params.clipmaps[ci].levels[level];
            for (var r = tid; r < VSM_LEVEL_ENTRIES; r += THREADS) {
                let i = first + r;
                var state = vsm_table[4u * i + 2u];
                if (state & VSM_REQUESTED) != 0u {
                    if (state & VSM_ALLOCATED) == 0u {
                        let t = atomicAdd(&vsm_free[VSM_TAKEN], 1u);
                        if t < available {
                            let physical = atomicLoad(&vsm_free[VSM_STACK + available - 1u - t]);
                            state = physical | VSM_ALLOCATED | VSM_DIRTY;
                            // Depth base: far enough below the camera for every receiver this
                            // level serves (`VSM_BASE_DROP`).
                            vsm_table[4u * i + 3u] = bitcast<u32>(lv.z_page - VSM_BASE_DROP);
                        } else {
                            atomicAdd(&vsm_free[VSM_OVERFLOW], 1u);
                        }
                    }
                    if (state & (VSM_ALLOCATED | VSM_DIRTY)) == (VSM_ALLOCATED | VSM_DIRTY) {
                        let k = atomicAdd(&vsm_free[VSM_DRAWN], 1u);
                        if k < h.max_draws {
                            let w = vec2i(bitcast<i32>(vsm_table[4u * i]), bitcast<i32>(vsm_table[4u * i + 1u]));
                            let base = bitcast<i32>(vsm_table[4u * i + 3u]);
                            let lo = (vec2f(w - lv.origin) * f32(VSM_PAGE) - lv.cam) * lv.texel;
                            let z_min = -vsm_above_base(lv, base);
                            vsm_list.rects[k] = BinRect(vec4f(lo, lo + f32(VSM_PAGE) * lv.texel), ci, z_min, 0u, 0u);
                            vsm_info[k] = vec4u((state & VSM_PHYSICAL) | (u32(level) << 24u) | (ci << 28u), bitcast<u32>(w.x), bitcast<u32>(w.y), bitcast<u32>(base));
                            state = (state & ~VSM_DIRTY) | VSM_RENDERED;
                        } else {
                            atomicAdd(&vsm_free[VSM_PENDING], 1u);
                        }
                    }
                }
                if (state & VSM_ALLOCATED) != 0u { atomicAdd(&vsm_free[VSM_RESIDENT], 1u); }
                vsm_table[4u * i + 2u] = state & ~VSM_REQUESTED;
            }
        }
        barrier_all();
    }

    if tid < h.clipmap_count {
        let c = vsm_params.clipmaps[tid].clip;
        vsm_list.spaces[tid].rows = c.rows;
        vsm_list.spaces[tid].view = c.view;
    }
    if tid == 0u {
        let taken = min(atomicLoad(&vsm_free[VSM_TAKEN]), available);
        atomicStore(&vsm_free[VSM_FREE], available - taken);
        let listed = min(atomicLoad(&vsm_free[VSM_DRAWN]), h.max_draws);
        atomicStore(&vsm_free[VSM_CLEAR_ARGS + 0u], 6u);
        atomicStore(&vsm_free[VSM_CLEAR_ARGS + 1u], listed);
        atomicStore(&vsm_free[VSM_CLEAR_ARGS + 2u], 0u);
        atomicStore(&vsm_free[VSM_CLEAR_ARGS + 3u], 0u);
        atomicMax(&vsm_free[VSM_PEAK_DRAWN], listed);
        atomicMax(&vsm_free[VSM_PEAK_PENDING], atomicLoad(&vsm_free[VSM_PENDING]));
        // Next frame's level bias: a quarter level coarser while requests overflow the pool, a
        // quarter finer once they would fit with room to spare (a quarter level finer asks for
        // up to about 1.4 times the pages).
        var bias = bitcast<f32>(vsm_table[vsm_bias_word(h)]);
        if atomicLoad(&vsm_free[VSM_OVERFLOW]) > 0u {
            bias = min(bias + 0.25, 4.0);
        } else if f32(atomicLoad(&vsm_free[VSM_REQUESTS])) * 1.5 < 0.9 * f32(h.pool_pages) {
            bias = max(bias - 0.25, 0.0);
        }
        vsm_table[vsm_bias_word(h)] = bitcast<u32>(bias);
        atomicStore(&vsm_free[VSM_BIAS_COPY], bitcast<u32>(bias));
        vsm_list.header.count = listed;
        vsm_list.header.capacity = h.max_draws;
        vsm_list.header.space_count = h.clipmap_count;
    }
}
