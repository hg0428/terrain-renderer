// Virtual shadow maps: page allocation. One workgroup walks the page tables of every map:
// it frees pages whose window slot now holds another page, gives requested pages a physical
// page (coarse levels first, so a full pool costs fine detail, never coverage), and lists the
// pages to draw this frame in `cull::bin`'s rectangle format, with what drawing needs.
import lighting::vsm::{
    VsmParams, VsmLevel, VsmDraw, VSM_PAGE, VSM_WINDOW, VSM_MAX_LEVELS,
    VSM_ALLOCATED, VSM_RENDERED, VSM_DIRTY, VSM_REQUESTED, VSM_PHYSICAL, VSM_CACHE, VSM_FREE,
    VSM_TAKEN, VSM_OVERFLOW, VSM_DRAWN, VSM_PENDING, VSM_RESIDENT, VSM_REQUESTS, VSM_NEEDED,
    VSM_CLEAR_ARGS, VSM_PEAK_DRAWN, VSM_PEAK_PENDING, VSM_BIAS_COPY, VSM_STACK, VSM_BASE_DROP, VSM_KIND_FACE,
    vsm_above_base, vsm_bias_word,
};
import cull::bin::{BinList, BinRect, BinSpace};

@group(1) @binding(0) var<storage, read> vsm_params: VsmParams;
@group(1) @binding(1) var<storage, read_write> vsm_table: array<u32>;
@group(1) @binding(2) var<storage, read_write> vsm_free: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> vsm_list: BinList;
@group(1) @binding(4) var<storage, read_write> vsm_info: array<VsmDraw>;
@group(1) @binding(5) var<storage, read> vsm_levels: array<VsmLevel>;
@group(1) @binding(6) var<storage, read_write> vsm_spaces: array<BinSpace>;
// Page-table ranges to release this frame (first entry, entry count), then the maps to
// redraw in place (map index, 0), from `REDRAWS_AT`.
@group(1) @binding(7) var<storage, read> vsm_releases: array<vec2u>;

const THREADS: u32 = 1024u;
// Maps whose pages drawn this frame are counted, in the words after the free-page stack; then
// the same maps' requested pages.
const COUNTED_MAPS: u32 = 256u;
const REDRAWS_AT: u32 = 1024u;

// The page a slot holds in the level's current window.
fn expected(lv: VsmLevel, slot: vec2i) -> vec2i {
    let w = i32(lv.pages);
    return lv.origin + (((slot - lv.origin) % w) + w) % w;
}

fn push_free(physical: u32) {
    let k = atomicAdd(&vsm_free[VSM_FREE], 1u);
    atomicStore(&vsm_free[VSM_STACK + k], physical);
}

// Where entry i's frame stamp is (after every entry).
fn stamp(i: u32) -> u32 {
    return 4u * vsm_params.header.entries + i;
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

// ---- release: a map's pages back to the free stack, its entries empty ----
// One workgroup per range. A map whose key changed, or that went away, loses its pages and
// nothing else does: the maps around it keep theirs.
@compute @workgroup_size(256, 1, 1)
fn vsm_release(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) tid: u32) {
    let range = vsm_releases[group.x];
    for (var r = tid; r < range.y; r += 256u) {
        let i = range.x + r;
        let state = vsm_table[4u * i + 2u];
        if (state & VSM_ALLOCATED) != 0u { push_free(state & VSM_PHYSICAL); }
        vsm_table[4u * i + 0u] = 0u;
        vsm_table[4u * i + 1u] = 0u;
        vsm_table[4u * i + 2u] = 0u;
        vsm_table[4u * i + 3u] = 0u;
        vsm_table[stamp(i)] = 0u;
    }
}

// ---- redraw: a moved or turned light's resident pages are drawn again, along its new geometry ----
// One workgroup per map. The pages stay where they are, so no frame has a missing page or a
// coarser stand-in. A page nobody asks for this frame is no longer readable (RENDERED cleared:
// its depth is the old geometry's, and a lookup falling back to a coarser level must not read
// it) and is drawn when next asked for. A clipmap's page also gets the depth base the allocator
// would give it now, since the base counts page widths along the light's axis and that axis
// turned; a face's depth (near / z) has no base.
@compute @workgroup_size(256, 1, 1)
fn vsm_redraw(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) tid: u32) {
    let c = vsm_params.maps[vsm_releases[REDRAWS_AT + group.x].x];
    for (var l = 0u; l < c.level_count; l++) {
        let lv = vsm_levels[c.first_level + l];
        for (var r = tid; r < lv.pages * lv.pages; r += 256u) {
            let i = lv.entry_base + r;
            let state = vsm_table[4u * i + 2u];
            if (state & VSM_ALLOCATED) != 0u {
                vsm_table[4u * i + 2u] = (state | VSM_DIRTY) & ~VSM_RENDERED;
                if lv.kind != VSM_KIND_FACE {
                    vsm_table[4u * i + 3u] = bitcast<u32>(lv.z_page - VSM_BASE_DROP);
                }
            }
        }
    }
}

// ---- allocate ----
@compute @workgroup_size(1024, 1, 1)
fn vsm_allocate(@builtin(local_invocation_index) tid: u32) {
    let h = vsm_params.header;
    if tid == 0u {
        // This frame's counters; the clear arguments are written at the end, and the peaks
        // persist until a reset.
        for (var k = VSM_TAKEN; k <= VSM_NEEDED; k++) {
            atomicStore(&vsm_free[k], 0u);
        }
    }
    for (var m = tid; m < 2u * COUNTED_MAPS; m += THREADS) {
        atomicStore(&vsm_free[VSM_STACK + h.pool_pages + m], 0u);
    }
    barrier_all();

    // Pass 1: take back pages whose slot moved on or that nobody asked for in `retain` frames,
    // add the pages around the camera of the coarse levels to the requests, and count the
    // requests that need a page. A level at a time: the level table gives every entry its
    // level, with no search.
    for (var g = 0u; g < h.level_count; g++) {
        let lv = vsm_levels[g];
        let c = vsm_params.maps[lv.map];
        let n = lv.pages * lv.pages;
        for (var r = tid; r < n; r += THREADS) {
            let i = lv.entry_base + r;
            let slot = vec2i(i32(r % lv.pages), i32(r / lv.pages));
            let w = expected(lv, slot);
            var state = vsm_table[4u * i + 2u];
            var requested = (state & VSM_REQUESTED) != 0u;
            if c.kind != VSM_KIND_FACE && g - c.first_level >= c.coarse_from {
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
    }
    barrier_all();

    // Pass 2, only when the free pages can't cover the requests: drop every cached page nobody
    // asked for this frame.
    if atomicLoad(&vsm_free[VSM_NEEDED]) > atomicLoad(&vsm_free[VSM_FREE]) {
        for (var i = tid; i < h.used_entries; i += THREADS) {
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

    // Pass 3, coarsest level first (the same rank in every map together): allocate, and list
    // the dirty pages for drawing.
    for (var rank = i32(VSM_MAX_LEVELS) - 1; rank >= 0; rank--) {
        for (var mi = 0u; mi < h.map_count; mi++) {
            let c = vsm_params.maps[mi];
            if u32(rank) >= c.level_count { continue; }
            let level = c.first_level + u32(rank);
            let lv = vsm_levels[level];
            for (var r = tid; r < lv.pages * lv.pages; r += THREADS) {
                let i = lv.entry_base + r;
                var state = vsm_table[4u * i + 2u];
                if (state & VSM_REQUESTED) != 0u {
                    if mi < COUNTED_MAPS { atomicAdd(&vsm_free[VSM_STACK + h.pool_pages + COUNTED_MAPS + mi], 1u); }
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
                            // A face's rectangle is the page's tangent range, bounded below by the
                            // near distance along its axis (`cull::bin`'s perspective test).
                            let z_min = select(-vsm_above_base(lv, base), lv.depth_range, lv.kind == VSM_KIND_FACE);
                            vsm_list.rects[k] = BinRect(vec4f(lo, lo + f32(VSM_PAGE) * lv.texel), mi, z_min, 0u, 0u);
                            if mi < COUNTED_MAPS { atomicAdd(&vsm_free[VSM_STACK + h.pool_pages + mi], 1u); }
                            vsm_info[k] = VsmDraw(state & VSM_PHYSICAL, level, w, base, 0u, 0u, 0u);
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

    // The spaces the binner places casters in: one per map.
    for (var m = tid; m < h.map_count; m += THREADS) {
        let c = vsm_params.maps[m];
        vsm_spaces[m] = BinSpace(c.rows, c.view, select(0u, 1u, c.kind == VSM_KIND_FACE), 0u, 0u);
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
        vsm_list.header.space_count = h.map_count;
    }
}
