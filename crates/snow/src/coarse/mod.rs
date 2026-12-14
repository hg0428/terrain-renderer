//! Coarse snow cook: one season of snow over a whole region from climate forcing.
//!
//! Snow sequence step C in docs/plans/snow-panorama.md. The cook runs daily on a lon/lat cell grid
//! built as exact aggregates of a regional elevation raster. Per day:
//!
//! 1. precipitation and its phase from forcing temperature at each cell's own elevation;
//! 2. wind redistribution of new snow along the day's wind with the Winstral upwind shelter index;
//! 3. gravity: snow landing on the sub-grid area steeper than the holding angle slides to the
//!    cell's gentle part or down the steepest-descent path;
//! 4. a surface energy balance (shortwave on the tilted cell with horizon shading, longwave,
//!    sensible heat, rain heat) that warms, melts, refreezes and cools the pack;
//! 5. compaction and grain growth with the fine simulator's law.
//!
//! Mass is tracked in f64 and closed in a ledger. Nothing reads hemisphere, Alpine elevations or
//! scene constants: every place-dependent number comes from the forcing or the terrain.

pub mod cook;
pub mod output;
pub mod terrain;

pub use cook::{CookOptions, CookReport, cook};
pub use output::{CoarseSnow, body_noise};
pub use terrain::{Raster, Terrain, TerrainOptions};

/// Runs `f(row, cells)` for every row of one row-major array of `width` cells on all cores.
pub(crate) fn parallel_cells<T, F>(data: &mut [T], width: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if data.is_empty() || width == 0 {
        return;
    }
    let height = data.len() / width;
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(height.max(1));
    let rows_per = height.div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, chunk) in data.chunks_mut(rows_per * width).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (r, row) in chunk.chunks_mut(width).enumerate() {
                    f(t * rows_per + r, row);
                }
            });
        }
    });
}

/// Runs `f(row, rows)` for every row of one or more row-major arrays on all cores. Each array's
/// row length is its length divided by `height`. Rows are independent, so the result does not
/// depend on the thread count.
pub(crate) fn parallel_rows<F>(height: usize, arrays: &mut [&mut [f32]], f: F)
where
    F: Fn(usize, &mut [&mut [f32]]) + Sync,
{
    if height == 0 {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(height);
    let rows_per = height.div_ceil(threads);
    let row_lens: Vec<usize> = arrays.iter().map(|a| a.len() / height).collect();
    let mut per_thread: Vec<Vec<&mut [f32]>> = (0..threads).map(|_| Vec::new()).collect();
    for (array, &len) in arrays.iter_mut().zip(&row_lens) {
        for (t, chunk) in array.chunks_mut(rows_per * len.max(1)).enumerate() {
            per_thread[t].push(chunk);
        }
    }
    std::thread::scope(|scope| {
        for (t, mut chunks) in per_thread.into_iter().enumerate() {
            if chunks.len() != row_lens.len() {
                continue;
            }
            let f = &f;
            let row_lens = &row_lens;
            scope.spawn(move || {
                let first = t * rows_per;
                let count = (height - first).min(rows_per);
                for r in 0..count {
                    let mut rows: Vec<&mut [f32]> = chunks
                        .iter_mut()
                        .zip(row_lens)
                        .map(|(c, &l)| &mut c[r * l..(r + 1) * l])
                        .collect();
                    f(first + r, &mut rows);
                }
            });
        }
    });
}
