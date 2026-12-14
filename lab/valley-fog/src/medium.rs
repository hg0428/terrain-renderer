//! World-space Rosengarten heightfield and inversion-fog density/lighting fields.
//!
//! The heightfield and noise are data, not camera state: every density evaluation is a function
//! of world position only. The GPU renderer samples the same arrays that this CPU reference
//! samples. Distances are metres, x east, y up and z north.

use glam::Vec3;

/// Heightmap texel counts. This is a deliberately downsampled static copy of the Rosengarten DEM;
/// it is experiment input, not the production terrain-page representation.
pub const HEIGHT_X: usize = 512;
pub const HEIGHT_Z: usize = 384;
/// Leaf cells per conservative terrain traversal block.
pub const TERRAIN_BLOCK_CELLS: usize = 8;
/// Traversal blocks across x.
pub const TERRAIN_BLOCK_X: usize = (HEIGHT_X - 1).div_ceil(TERRAIN_BLOCK_CELLS);
/// Traversal blocks across z.
pub const TERRAIN_BLOCK_Z: usize = (HEIGHT_Z - 1).div_ceil(TERRAIN_BLOCK_CELLS);
pub const WORLD_MIN_X: f32 = -19_200.0;
pub const WORLD_MIN_Z: f32 = -20_450.0;
pub const WORLD_SIZE_X: f32 = 38_400.0;
pub const WORLD_SIZE_Z: f32 = 40_900.0;

/// Tiled noise texture. One tile is 8192 m in every axis before the density function's
/// anisotropic scaling. Values are stored as f16 on the GPU; the CPU keeps the same quantized
/// values in f32 so both sides sample one density field.
pub const NOISE_N: usize = 128;
pub const NOISE_TILE: f32 = 8192.0;

/// Baked unit-strength fog-density texture dimensions. The texture covers `FOG_MIN..FOG_MAX`;
/// x/z horizontal texels are about 86/162 m and y texels about 14 m. Two f16 channels store the
/// two independent basins, so runtime valley strengths remain data rather than camera state.
pub const DENSITY_X: usize = 256;
pub const DENSITY_Y: usize = 96;
pub const DENSITY_Z: usize = 192;
/// Lower-resolution directional lighting/acceleration texture over the same fog box. Optical
/// depth is horizontally smoother than density because it is an integral upstream, so the lighting
/// grid can be coarser without changing the authored density input. Channels are documented on
/// [`LightingField`].
pub const LIGHT_X: usize = 256;
pub const LIGHT_Y: usize = 48;
pub const LIGHT_Z: usize = 256;
/// Valley inversion and aerosol constants. `FOG_EXTINCTION` is a peak extinction coefficient
/// (1/m), not a mass density. At 1.2e-3/m the meteorological visibility of dense fog is about
/// 3 km before the noise mask reduces it.
pub const INVERSION_TOP: f32 = 2100.0;
pub const FOG_EXTINCTION: f32 = 1.20e-3;
/// Maximum vertical distance traversed by one primary integration sample inside the fog box.
/// The inversion/noise structure is predominantly vertical. This is a numerical quadrature control:
/// shallow rays keep the economical longitudinal step while steep descent rays cannot skip through
/// the inversion in one 64 m sample. Because the box is only 1320 m tall, the control is bounded
/// at roughly 165 samples even for a vertical ray.
pub const FOG_VERTICAL_STEP: f32 = 8.0;
/// Weighted standard deviation of transmittance optical depth within a low-resolution
/// reconstruction neighborhood that triggers full-resolution refinement. This is an adaptive-resolution numerical control; the
/// refined pixel uses exactly the same physical integrator, not a different medium model.
pub const LOWRES_EDGE_OPTICAL_DEPTH: f32 = 0.50;
pub const FOG_SCATTERING_ALBEDO: f32 = 0.97;
pub const AEROSOL_EXTINCTION: f32 = 2.4e-5;
pub const AEROSOL_SCATTERING_ALBEDO: f32 = 0.82;
pub const AEROSOL_SCALE_HEIGHT: f32 = 750.0;

/// Fog droplet phase-function lobes. These are normalized Henyey-Greenstein lobes: a strong
/// forward lobe for cloud/fog droplets and a small backward lobe so backscattered light does not
/// go unnaturally dark. This is the same family of physically based phase approximation already
/// used for atmospheric Mie scattering, not an ad-hoc view-dependent brightening term.
pub const FOG_FORWARD_G: f32 = 0.82;
pub const FOG_BACKWARD_G: f32 = -0.15;
pub const FOG_FORWARD_WEIGHT: f32 = 0.86;
/// Isotropic multiple-scattering closure for the slab-like inversion cloud, expressed as an
/// additional phase-equivalent radiance per unit scattering coefficient. 0.13 is approximately
/// 0.65 * mu_sun / pi for the demo sun elevation: the bright top of an optically thick bank is a
/// substantial fraction of a Lambertian snow surface, while the exponential in the integrator
/// closes off the underside. This is a documented two-stream-style closure, not a free ambient
/// colour; it is driven by the transmitted sun and by vertical optical depth.
pub const FOG_MULTIPLE_SCATTERING: f32 = 0.13;
pub const FOG_MS_VERTICAL_ATTENUATION: f32 = 0.65;

/// Fog bounding box used for ray clipping. It includes the spill plume and the noisy
/// inversion-top displacement. The second, clear valley is inside it only so its independently
/// controlled density can be enabled without changing the bounds.
pub const FOG_MIN: Vec3 = Vec3::new(-16_000.0, 1_100.0, -12_000.0);
pub const FOG_MAX: Vec3 = Vec3::new(6_000.0, 2_420.0, 19_000.0);

pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn fract(x: f32) -> f32 {
    // WGSL `fract`: x - floor(x), in [0, 1) for positive and negative coordinates. Rust's
    // `f32::fract` keeps the sign of x, which would break negative world coordinates.
    x - x.floor()
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Deterministic integer lattice hash in [0, 1). This is used only when baking the noise texture;
/// runtime CPU/GPU samples then share exactly the same data.
fn lattice_hash(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6b343)
        ^ (y as u32).wrapping_mul(0xd8163841)
        ^ (z as u32).wrapping_mul(0xcb1ab31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^= h >> 16;
    (h >> 8) as f32 / 16_777_216.0
}

/// Periodic value noise used to bake a seamless texture. `period` is the integer lattice period
/// of this octave in noise-texel space.
fn value_noise3_periodic(p: Vec3, period: i32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let wrap = |v: i32| v.rem_euclid(period);
    let ix = wrap(i.x as i32);
    let iy = wrap(i.y as i32);
    let iz = wrap(i.z as i32);
    let ix1 = wrap(i.x as i32 + 1);
    let iy1 = wrap(i.y as i32 + 1);
    let iz1 = wrap(i.z as i32 + 1);
    let c000 = lattice_hash(ix, iy, iz);
    let c100 = lattice_hash(ix1, iy, iz);
    let c010 = lattice_hash(ix, iy1, iz);
    let c110 = lattice_hash(ix1, iy1, iz);
    let c001 = lattice_hash(ix, iy, iz1);
    let c101 = lattice_hash(ix1, iy, iz1);
    let c011 = lattice_hash(ix, iy1, iz1);
    let c111 = lattice_hash(ix1, iy1, iz1);
    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z)
}

/// Tileable fbm noise quantized exactly as it will be stored in the R16Float texture.
pub fn bake_noise() -> Vec<f32> {
    let mut out = vec![0.0; NOISE_N * NOISE_N * NOISE_N];
    for z in 0..NOISE_N {
        for y in 0..NOISE_N {
            for x in 0..NOISE_N {
                // Sample in lattice units. This field does not need to tile perfectly at the last
                // texel because the world-space uses are deliberately non-integer scalings and the
                // feature length is far below the tile length; seams are hidden by the shaping masks.
                let p = Vec3::new(x as f32 / 16.0, y as f32 / 16.0, z as f32 / 16.0);
                let mut v = 0.0;
                let mut amp = 0.54;
                let mut norm = 0.0;
                // 8 base lattice cells across the 128 texels, then exact powers of two. Every
                // octave is periodic in the texture, so hardware Repeat sampling has no seam.
                for octave in 0..4 {
                    let freq = (1 << octave) as f32;
                    let period = 8 << octave;
                    v += amp * value_noise3_periodic(p * freq, period);
                    norm += amp;
                    amp *= 0.52;
                }
                v /= norm;
                // Reshape toward a cloud-like distribution: enough high values to make wisps, but
                // no hard binary coverage. Quantize through f16 because that is the GPU input.
                v = smoothstep(0.18, 0.88, v);
                let q = half::f16::from_f32(v).to_f32();
                out[(z * NOISE_N + y) * NOISE_N + x] = q;
            }
        }
    }
    out
}

/// Trilinear periodic sample of the baked noise. `p` is in metres; `scale` stretches or compresses
/// each world axis before wrapping. This exactly mirrors the coordinate arithmetic of the shader.
pub fn sample_noise(data: &[f32], p: Vec3, scale: Vec3, offset: Vec3) -> f32 {
    let q0 = (p * scale) / Vec3::splat(NOISE_TILE) + offset;
    let q = Vec3::new(fract(q0.x), fract(q0.y), fract(q0.z));
    // Mirror `textureSampleLevel` exactly: normalized coordinate q addresses texel centres with
    // the half-texel shift, then Repeat wrapping selects the two neighbouring texels.
    let u = q * (NOISE_N as f32) - Vec3::splat(0.5);
    let i = u.floor();
    let f = u - i;
    let wrap = |v: i32| -> usize { v.rem_euclid(NOISE_N as i32) as usize };
    let (x0, y0, z0) = (wrap(i.x as i32), wrap(i.y as i32), wrap(i.z as i32));
    let (x1, y1, z1) = (
        wrap(i.x as i32 + 1),
        wrap(i.y as i32 + 1),
        wrap(i.z as i32 + 1),
    );
    let at = |x, y, z| data[(z * NOISE_N + y) * NOISE_N + x];
    let x00 = mix(at(x0, y0, z0), at(x1, y0, z0), f.x);
    let x10 = mix(at(x0, y1, z0), at(x1, y1, z0), f.x);
    let x01 = mix(at(x0, y0, z1), at(x1, y0, z1), f.x);
    let x11 = mix(at(x0, y1, z1), at(x1, y1, z1), f.x);
    mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z)
}

/// Regular-grid Rosengarten heightfield used by the isolated experiment. Production terrain
/// supplies depth/visibility through the interfaces in the integration document instead.
pub struct Heightfield {
    pub heights: Vec<f32>,
    /// Minimum vertex height, kept for conservative traversal termination.
    pub min_height: f32,
    /// Maximum vertex height, kept for conservative traversal termination.
    pub max_height: f32,
    /// `[min,max]` vertex-height bounds for each 8×8-leaf-cell block, row-major x fastest.
    /// Bilinear interpolation never leaves the convex hull of corner vertices, so these bounds
    /// make block skipping conservative rather than heuristic.
    pub block_minmax: Vec<[f32; 2]>,
}

impl Heightfield {
    fn from_heights(heights: Vec<f32>) -> Self {
        assert_eq!(heights.len(), HEIGHT_X * HEIGHT_Z);
        let min_height = heights.iter().copied().fold(f32::INFINITY, f32::min);
        let max_height = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut block_minmax =
            vec![[f32::INFINITY, f32::NEG_INFINITY]; TERRAIN_BLOCK_X * TERRAIN_BLOCK_Z];
        for bz in 0..TERRAIN_BLOCK_Z {
            for bx in 0..TERRAIN_BLOCK_X {
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                let z0 = bz * TERRAIN_BLOCK_CELLS;
                let z1 = ((bz + 1) * TERRAIN_BLOCK_CELLS).min(HEIGHT_Z - 1);
                let x0 = bx * TERRAIN_BLOCK_CELLS;
                let x1 = ((bx + 1) * TERRAIN_BLOCK_CELLS).min(HEIGHT_X - 1);
                // Include the inclusive vertex ring at x1/z1. Partial edge blocks are smaller.
                for z in z0..=z1 {
                    for x in x0..=x1 {
                        let h = heights[z * HEIGHT_X + x];
                        mn = mn.min(h);
                        mx = mx.max(h);
                    }
                }
                block_minmax[bz * TERRAIN_BLOCK_X + bx] = [mn, mx];
            }
        }
        Heightfield {
            heights,
            min_height,
            max_height,
            block_minmax,
        }
    }
}

impl Heightfield {
    /// Resampled TINITALY Rosengarten elevation input (see `assets/README.md`). The experiment
    /// uses real terrain because valley/inversion behaviour depends on the actual coupled shape
    /// of ridges, saddles and basins; the medium itself remains independently parameterised.
    pub fn rosengarten() -> Self {
        let bytes = include_bytes!("../assets/rosengarten-512x384.f32");
        assert_eq!(bytes.len(), HEIGHT_X * HEIGHT_Z * 4);
        let heights = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Self::from_heights(heights)
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        let gx = (x - WORLD_MIN_X) / WORLD_SIZE_X * (HEIGHT_X - 1) as f32;
        let gz = (z - WORLD_MIN_Z) / WORLD_SIZE_Z * (HEIGHT_Z - 1) as f32;
        if gx < 0.0 || gz < 0.0 || gx > (HEIGHT_X - 1) as f32 || gz > (HEIGHT_Z - 1) as f32 {
            return 900.0;
        }
        let x0 = (gx.floor() as usize).min(HEIGHT_X - 2);
        let z0 = (gz.floor() as usize).min(HEIGHT_Z - 2);
        let fx = gx - x0 as f32;
        let fz = gz - z0 as f32;
        let h00 = self.heights[z0 * HEIGHT_X + x0];
        let h10 = self.heights[z0 * HEIGHT_X + x0 + 1];
        let h01 = self.heights[(z0 + 1) * HEIGHT_X + x0];
        let h11 = self.heights[(z0 + 1) * HEIGHT_X + x0 + 1];
        mix(mix(h00, h10, fx), mix(h01, h11, fx), fz)
    }

    pub fn normal(&self, x: f32, z: f32) -> Vec3 {
        let e = 90.0;
        let dx = self.height(x + e, z) - self.height(x - e, z);
        let dz = self.height(x, z + e) - self.height(x, z - e);
        Vec3::new(-dx / (2.0 * e), 1.0, -dz / (2.0 * e)).normalize()
    }

    /// First intersection with the bilinear heightfield. This uses the same exact cell
    /// traversal as shadow validation: no fixed-step bracket can skip a one-vertex ridge.
    /// Production compositing should normally use opaque terrain depth rather than casting
    /// primary rays here, but exact heightfield geometry is the correct validation-harness truth.
    pub fn intersect(&self, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<f32> {
        self.trace_exact(origin, dir, 0.0, max_distance)
    }

    /// Exact boolean occlusion against the bilinear heightfield. The traversal parameterises the
    /// ray by horizontal distance, visits every horizontal grid cell crossed, and solves the
    /// quadratic ray/bilinear-patch intersection in that cell. Unlike the legacy fixed-count march
    /// below, a narrow ridge cannot be skipped between samples. This is the CPU truth oracle used
    /// for validation and for baking acceleration data; production should supply the same answer
    /// through the terrain visibility interface rather than repeating this scan per shaded sample.
    pub fn occluded_exact(
        &self,
        origin: Vec3,
        direction: Vec3,
        min_distance: f32,
        max_distance: f32,
    ) -> bool {
        if !origin.is_finite()
            || !direction.is_finite()
            || direction.length_squared() < 1e-12
            || !min_distance.is_finite()
            || max_distance.is_nan()
            || min_distance < 0.0
            || max_distance <= min_distance
        {
            return true;
        }
        self.trace_exact(origin, direction, min_distance, max_distance)
            .is_some()
    }

    /// Exact closest hit against the rectangular bilinear heightfield, returned as distance along
    /// the input unit-or-nonunit direction parameterisation. Horizontal projection is clipped to
    /// the heightfield domain; outside that domain the demo has no terrain surface.
    pub fn trace_exact(
        &self,
        origin: Vec3,
        direction: Vec3,
        min_distance: f32,
        max_distance: f32,
    ) -> Option<f32> {
        if !origin.is_finite()
            || !direction.is_finite()
            || direction.length_squared() < 1e-12
            || !min_distance.is_finite()
            || max_distance.is_nan()
            || min_distance < 0.0
            || max_distance <= min_distance
        {
            return None;
        }
        let d = direction.normalize().as_dvec3();
        let o = origin.as_dvec3();
        let horizontal_len = d.x.hypot(d.z);
        if horizontal_len < 1e-12 {
            let h = f64::from(self.height(origin.x, origin.z));
            if o.y <= h {
                return Some(min_distance);
            }
            if d.y >= 0.0 {
                return None;
            }
            let hit = ((o.y - h) / (-d.y)) as f32;
            return (hit >= min_distance && hit <= max_distance).then_some(hit);
        }
        let hx = d.x / horizontal_len;
        let hz = d.z / horizontal_len;
        let slope = d.y / horizontal_len;
        let ox = o.x - f64::from(WORLD_MIN_X);
        let oz = o.z - f64::from(WORLD_MIN_Z);
        let sx = f64::from(WORLD_SIZE_X) / (HEIGHT_X - 1) as f64;
        let sz = f64::from(WORLD_SIZE_Z) / (HEIGHT_Z - 1) as f64;
        let width = f64::from(WORLD_SIZE_X);
        let depth = f64::from(WORLD_SIZE_Z);

        let (mut enter, mut exit) = (0.0f64, f64::INFINITY);
        for (p, dir, bound) in [(ox, hx, width), (oz, hz, depth)] {
            if dir.abs() < 1e-15 {
                if p < 0.0 || p > bound {
                    return None;
                }
                continue;
            }
            let mut a = (0.0 - p) / dir;
            let mut b = (bound - p) / dir;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            enter = enter.max(a);
            exit = exit.min(b);
        }
        enter = enter.max(f64::from(min_distance) * horizontal_len);
        exit = exit.min(f64::from(max_distance) * horizontal_len);
        if enter >= exit {
            return None;
        }

        let vertical_at = |t: f64| o.y + slope * t;
        let height_at_local = |x: f64, z: f64| -> f64 {
            f64::from(self.height(
                (x + f64::from(WORLD_MIN_X)) as f32,
                (z + f64::from(WORLD_MIN_Z)) as f32,
            ))
        };
        if vertical_at(enter) < height_at_local(ox + hx * enter, oz + hz * enter) - 1e-5 {
            return Some((enter / horizontal_len) as f32);
        }

        let max_height = f64::from(self.max_height);
        let epsilon = sx.min(sz) * 1e-7;
        let block_sx = sx * TERRAIN_BLOCK_CELLS as f64;
        let block_sz = sz * TERRAIN_BLOCK_CELLS as f64;
        let mut cursor = enter;
        let mut outer_guard = 0usize;
        let mut iteration_exhausted = false;
        while cursor < exit {
            if outer_guard >= TERRAIN_BLOCK_X + TERRAIN_BLOCK_Z + 8 {
                iteration_exhausted = true;
                break;
            }
            outer_guard += 1;
            let x = ox + hx * cursor;
            let z = oz + hz * cursor;
            let bx = cell_index_rect(x, block_sx, hx, TERRAIN_BLOCK_X);
            let bz = cell_index_rect(z, block_sz, hz, TERRAIN_BLOCK_Z);
            let raw_block_exit =
                cursor + horizontal_cell_exit_rect(x, z, bx, bz, block_sx, block_sz, hx, hz);
            let block_exit = raw_block_exit.min(exit);
            let y0 = vertical_at(cursor);
            let y1 = vertical_at(block_exit);
            let [block_min, block_max] = self.block_minmax[bz * TERRAIN_BLOCK_X + bx];

            // Conservative empty-space skip: vertical ray position is linear in horizontal
            // distance, so its endpoints bound the whole block segment. Bilinear terrain within a
            // block is bounded by its vertex min/max. If the ray is entirely above that maximum,
            // no intersection can exist in the block.
            if y0.min(y1) > f64::from(block_max) + 1e-5 {
                cursor = raw_block_exit + epsilon.max(raw_block_exit * 1e-10);
                continue;
            }
            // For an upward ray, once it is above the highest input DEM vertex it can never be
            // occluded later. This is exact global empty-space skipping, not a step heuristic.
            if slope > 0.0 && y1 > max_height + 1e-5 {
                return None;
            }

            // The block may contain terrain. Traverse its leaf cells exactly; diagonal traversal
            // of an 8×8 block cannot exceed sixteen crossings, but use a larger guard for edge
            // roundoff. Any hit returned here is the first hit because blocks/cells are scanned in
            // order along the ray.
            let mut leaf_cursor = cursor;
            let mut leaf_guard = 0usize;
            while leaf_cursor < block_exit {
                if leaf_guard >= TERRAIN_BLOCK_CELLS * 4 {
                    iteration_exhausted = true;
                    cursor = leaf_cursor;
                    break;
                }
                leaf_guard += 1;
                let lx = ox + hx * leaf_cursor;
                let lz = oz + hz * leaf_cursor;
                let cx = cell_index_rect(lx, sx, hx, HEIGHT_X - 1);
                let cz = cell_index_rect(lz, sz, hz, HEIGHT_Z - 1);
                let raw_cell_exit =
                    leaf_cursor + horizontal_cell_exit_rect(lx, lz, cx, cz, sx, sz, hx, hz);
                let cell_exit = raw_cell_exit.min(block_exit);
                if let Some(hit_horizontal) = self.solve_leaf_hit(
                    lx,
                    lz,
                    vertical_at(leaf_cursor),
                    hx,
                    hz,
                    slope,
                    sx,
                    sz,
                    cx,
                    cz,
                    leaf_cursor,
                    cell_exit,
                ) {
                    return Some((hit_horizontal / horizontal_len) as f32);
                }
                leaf_cursor = raw_cell_exit + epsilon.max(raw_cell_exit * 1e-10);
            }
            if iteration_exhausted {
                break;
            }
            let _ = block_min;
            cursor = raw_block_exit + epsilon.max(raw_block_exit * 1e-10);
        }
        // Iteration exhaustion is conservatively occluded rather than a possible missed ridge;
        // normal completion means every non-skippable cell was solved exactly.
        iteration_exhausted.then_some((cursor / horizontal_len) as f32)
    }

    /// Solves the exact bilinear patch in one traversed cell. `ox/oz/oy` are the ray position at
    /// the cell entry, not the original ray origin; the quadratic is solved in local horizontal
    /// distance from that entry to avoid catastrophic cancellation in large world coordinates.
    /// The return value is the first hit in global horizontal-distance units within this cell.
    #[allow(clippy::too_many_arguments)]
    fn solve_leaf_hit(
        &self,
        ox: f64,
        oz: f64,
        oy: f64,
        hx: f64,
        hz: f64,
        slope: f64,
        sx: f64,
        sz: f64,
        cx: usize,
        cz: usize,
        t0: f64,
        t1: f64,
    ) -> Option<f64> {
        if cx >= HEIGHT_X - 1 || cz >= HEIGHT_Z - 1 || t1 <= t0 {
            return None;
        }
        let x0 = cx as f64 * sx;
        let z0 = cz as f64 * sz;
        let h00 = f64::from(self.heights[cz * HEIGHT_X + cx]);
        let h10 = f64::from(self.heights[cz * HEIGHT_X + cx + 1]);
        let h01 = f64::from(self.heights[(cz + 1) * HEIGHT_X + cx]);
        let h11 = f64::from(self.heights[(cz + 1) * HEIGHT_X + cx + 1]);
        let c0 = h00;
        let cu = h10 - h00;
        let cv = h01 - h00;
        let cuv = h11 - h10 - h01 + h00;
        let au = hx / sx;
        let bu = (ox - x0) / sx;
        let av = hz / sz;
        let bv = (oz - z0) / sz;
        let h2 = cuv * au * av;
        let h1 = cu * au + cv * av + cuv * (au * bv + av * bu);
        let h0 = c0 + cu * bu + cv * bv + cuv * bu * bv;

        // f(t) = ray vertical - surface vertical = a t² + b t + c.
        let a = -h2;
        let b = slope - h1;
        let c = oy - h0;
        let tolerance = sx.min(sz) * 1e-8;
        let lo = -tolerance;
        let hi = t1 - t0 + tolerance;
        let mut roots = [f64::NAN; 2];
        let mut count = 0usize;
        if a.abs() < 1e-18 {
            if b.abs() > 1e-18 {
                roots[0] = -c / b;
                count = 1;
            }
        } else {
            let disc = b * b - 4.0 * a * c;
            if disc >= -1e-9 {
                let disc = disc.max(0.0).sqrt();
                let q = -0.5 * (b + if b >= 0.0 { disc } else { -disc });
                if q.abs() > 1e-18 {
                    roots[0] = q / a;
                    roots[1] = c / q;
                } else {
                    roots[0] = (-b - disc) / (2.0 * a);
                    roots[1] = (-b + disc) / (2.0 * a);
                }
                count = 2;
            }
        }
        let mut best = f64::INFINITY;
        for root in roots.into_iter().take(count) {
            if root >= lo && root <= hi {
                best = best.min(root);
            }
        }
        if best.is_finite() {
            return Some(t0 + best.max(0.0));
        }
        // Conservative roundoff handling on shared edges: evaluate the quadratic surface at the
        // cell entry rather than reusing h0, which is its extrapolated value at horizontal t=0.
        (oy < h0 - tolerance).then_some(t0)
    }
}

fn capsule_distance(x: f32, z: f32, ax: f32, az: f32, bx: f32, bz: f32) -> (f32, f32) {
    let px = x - ax;
    let pz = z - az;
    let vx = bx - ax;
    let vz = bz - az;
    let t = ((px * vx + pz * vz) / (vx * vx + vz * vz)).clamp(0.0, 1.0);
    let dx = px - vx * t;
    let dz = pz - vz * t;
    ((dx * dx + dz * dz).sqrt(), t)
}

#[allow(clippy::too_many_arguments)]
fn capsule_mask(x: f32, z: f32, ax: f32, az: f32, bx: f32, bz: f32, width: f32, soft: f32) -> f32 {
    let (d, _) = capsule_distance(x, z, ax, az, bx, bz);
    smoothstep(width, width - soft, d)
}

/// Horizontal valley confinement. Returns (foggy basin, adjacent independently controlled basin,
/// low-saddle spill). All three are world-space masks independent of camera position.
pub fn valley_masks(x: f32, z: f32) -> Vec3 {
    // Main basin: the long west-side Rosengarten valley whose floor stays mostly between 700 and
    // 1500 m for 18 km. The width is broad enough to include its tributary slopes; the bake's
    // terrain-confinement term removes the air above ridges inside that envelope.
    let basin1 = capsule_mask(
        x, z, -12_000.0, 10_000.0, -10_000.0, -8_000.0, 5_200.0, 2_000.0,
    );
    // Adjacent northern valley. It is controlled separately and is clear in the canonical outside
    // frame, making the inversion confinement obvious instead of looking like a global fog plane.
    let basin2 = capsule_mask(
        x, z, -14_000.0, 12_000.0, -7_000.0, 18_000.0, 4_500.0, 1_700.0,
    );
    // A lower saddle/spill branch toward the high central ridge. It is deliberately weaker with
    // distance, so plumes form through the gap instead of the fog becoming a uniform rectangle.
    let (spill_d, spill_t) = capsule_distance(x, z, -9_000.0, 2_000.0, -4_000.0, 3_000.0);
    let spill = smoothstep(2_200.0, 700.0, spill_d) * (1.0 - 0.55 * spill_t);
    Vec3::new(basin1, basin2, spill)
}

/// Separate local-medium extinction coefficients in 1/m. Valley strengths are independent
/// multipliers (the demonstration uses 1.0 in basin one and 0.0 in the adjacent basin).
#[derive(Clone, Copy, Debug, Default)]
pub struct MediumDensity {
    /// Dense water-droplet fog extinction.
    pub fog: f32,
    /// Height-dependent valley aerosol extinction.
    pub aerosol: f32,
}

impl MediumDensity {
    /// Total extinction.
    pub fn total(self) -> f32 {
        self.fog + self.aerosol
    }

    /// Total scattering coefficient using the two albedos.
    pub fn scattering(self) -> f32 {
        self.fog * FOG_SCATTERING_ALBEDO + self.aerosol * AEROSOL_SCATTERING_ALBEDO
    }
}

/// Direction-aware cell index at a position that may sit exactly on a boundary.
fn cell_index_rect(p: f64, cell_size: f64, dir: f64, cells: usize) -> usize {
    let mut q = (p / cell_size).floor() as isize;
    let on_boundary = (p / cell_size - q as f64).abs() < 1e-10;
    if dir < 0.0 && on_boundary {
        q -= 1;
    }
    q.clamp(0, cells as isize - 1) as usize
}

/// Horizontal distance to the first x or z boundary of the current rectangular cell.
#[allow(clippy::too_many_arguments)]
fn horizontal_cell_exit_rect(
    x: f64,
    z: f64,
    cx: usize,
    cz: usize,
    sx: f64,
    sz: f64,
    hx: f64,
    hz: f64,
) -> f64 {
    let mut out = f64::INFINITY;
    if hx > 0.0 {
        out = out.min(((cx as f64 + 1.0) * sx - x) / hx);
    } else if hx < 0.0 {
        out = out.min((cx as f64 * sx - x) / hx);
    }
    if hz > 0.0 {
        out = out.min(((cz as f64 + 1.0) * sz - z) / hz);
    } else if hz < 0.0 {
        out = out.min((cz as f64 * sz - z) / hz);
    }
    out.max(sx.min(sz) * 1e-6)
}

/// Noisy but mostly level inversion-top height. This is world-space medium data shared by the
/// density bake and the numerical integrator's vertical error control.
pub fn inversion_top_at(noise: &[f32], x: f32, z: f32) -> f32 {
    let top_n = sample_noise(
        noise,
        Vec3::new(x, 0.0, z),
        Vec3::new(0.9, 0.0, 0.9),
        Vec3::new(0.19, 0.41, 0.73),
    );
    let top_detail = sample_noise(
        noise,
        Vec3::new(x, 0.0, z),
        Vec3::new(1.7, 0.0, 1.7),
        Vec3::new(0.67, 0.23, 0.39),
    );
    INVERSION_TOP + (top_n - 0.5) * 145.0 + (top_detail - 0.5) * 78.0
}

pub fn procedural_fog_shape(
    heightfield: &Heightfield,
    noise: &[f32],
    p: Vec3,
    horizontal: f32,
) -> f32 {
    if horizontal <= 0.0 {
        return 0.0;
    }
    let ground = heightfield.height(p.x, p.z);
    let top = inversion_top_at(noise, p.x, p.z);
    let above = p.y - top;
    // Nearly level inversion top: full strength slightly below it, a soft 15..85 m transition
    // above it. Two horizontal noise scales make the upper edge irregular without making it unlevel.
    let vertical = 1.0 - smoothstep(-15.0, 85.0, above);
    if vertical <= 0.0 {
        return 0.0;
    }
    let ground_fade = smoothstep(-20.0, 35.0, p.y - ground);
    if ground_fade <= 0.0 {
        return 0.0;
    }

    let detail = sample_noise(
        noise,
        p,
        Vec3::new(1.1, 2.4, 1.1),
        Vec3::new(0.31, 0.17, 0.47),
    );
    let large = sample_noise(
        noise,
        p,
        Vec3::new(0.45, 0.75, 0.45),
        Vec3::new(0.77, 0.53, 0.11),
    );
    let billow = smoothstep(0.24, 0.82, detail);
    // Keep the deep core continuous and put most of the erosion in the noisy inversion-top zone.
    // Otherwise holes extend through the whole bank and the result looks like floating foam rather
    // than a valley cloud with a dense core and irregular upper surface.
    let edge_factor = smoothstep(-180.0, -20.0, above);
    let top_texture = 0.15 + 1.75 * billow;
    let texture = mix(1.0, top_texture, edge_factor);
    let patchiness = 0.72 + 0.52 * large;
    (horizontal * vertical * ground_fade * patchiness * texture).min(1.65)
}

/// Continuously defined two-channel unit density before the finite density bake. Validation uses
/// the bake as the scene representation, but diagnostics can compare against this function to make
/// the authoring-resolution loss explicit rather than hidden.
pub fn procedural_unit_density_at(heightfield: &Heightfield, noise: &[f32], p: Vec3) -> [f32; 2] {
    let masks = valley_masks(p.x, p.z);
    let ground = heightfield.height(p.x, p.z);
    let confinement = smoothstep(1950.0, 1500.0, ground);
    let first_horizontal = (masks.x + 0.42 * masks.z).clamp(0.0, 1.35) * confinement;
    let second_horizontal = masks.y.clamp(0.0, 1.35) * confinement;
    [
        procedural_fog_shape(heightfield, noise, p, first_horizontal),
        procedural_fog_shape(heightfield, noise, p, second_horizontal),
    ]
}

/// Baked two-channel unit density field. `r` is basin one plus its saddle spill, `g` is basin
/// two; neither includes the small height-dependent aerosol, which stays analytic.
pub struct DensityField {
    /// Interleaved f16 `(basin1, basin2)`, x fastest, then y, then z.
    pub data: Vec<half::f16>,
}

impl DensityField {
    /// Bakes the world-space medium once. CPU and GPU then integrate the same finite-resolution
    /// input field; the CPU reference refines quadrature, not the input data.
    pub fn bake(heightfield: &Heightfield, noise: &[f32]) -> Self {
        use rayon::prelude::*;
        let texels = DENSITY_X * DENSITY_Y * DENSITY_Z;
        let values: Vec<half::f16> = (0..texels * 2)
            .into_par_iter()
            .map(|index| {
                let texel = index / 2;
                let channel = index % 2;
                let x = texel % DENSITY_X;
                let yz = texel / DENSITY_X;
                let y = yz % DENSITY_Y;
                let z = yz / DENSITY_Y;
                let p = Vec3::new(
                    FOG_MIN.x + (x as f32 + 0.5) / DENSITY_X as f32 * (FOG_MAX.x - FOG_MIN.x),
                    FOG_MIN.y + (y as f32 + 0.5) / DENSITY_Y as f32 * (FOG_MAX.y - FOG_MIN.y),
                    FOG_MIN.z + (z as f32 + 0.5) / DENSITY_Z as f32 * (FOG_MAX.z - FOG_MIN.z),
                );
                half::f16::from_f32(procedural_unit_density_at(heightfield, noise, p)[channel])
            })
            .collect();
        DensityField { data: values }
    }

    /// Hardware-exact trilinear ClampToEdge sample of the two unit-density channels.
    pub fn sample(&self, p: Vec3) -> [f32; 2] {
        let n = Vec3::new(DENSITY_X as f32, DENSITY_Y as f32, DENSITY_Z as f32);
        let normalized = (p - FOG_MIN) / (FOG_MAX - FOG_MIN);
        if normalized.x < 0.0
            || normalized.y < 0.0
            || normalized.z < 0.0
            || normalized.x > 1.0
            || normalized.y > 1.0
            || normalized.z > 1.0
        {
            return [0.0, 0.0];
        }
        let u = (normalized * n - Vec3::splat(0.5)).clamp(Vec3::ZERO, n - Vec3::ONE);
        let i = u.floor();
        let f = u - i;
        let dims = [DENSITY_X, DENSITY_Y, DENSITY_Z];
        let ii = [i.x as usize, i.y as usize, i.z as usize];
        let mut i1 = [0usize; 3];
        for a in 0..3 {
            i1[a] = (ii[a] + 1).min(dims[a] - 1);
        }
        let at = |x: usize, y: usize, z: usize, c: usize| {
            self.data[((z * DENSITY_Y + y) * DENSITY_X + x) * 2 + c].to_f32()
        };
        let mut out = [0.0f32; 2];
        for (c, out_c) in out.iter_mut().enumerate() {
            let x00 = mix(at(ii[0], ii[1], ii[2], c), at(i1[0], ii[1], ii[2], c), f.x);
            let x10 = mix(at(ii[0], i1[1], ii[2], c), at(i1[0], i1[1], ii[2], c), f.x);
            let x01 = mix(at(ii[0], ii[1], i1[2], c), at(i1[0], ii[1], i1[2], c), f.x);
            let x11 = mix(at(ii[0], i1[1], i1[2], c), at(i1[0], i1[1], i1[2], c), f.x);
            *out_c = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
        }
        out
    }
}

/// Height-dependent additional valley aerosol extinction in 1/m. This is intentionally global
/// rather than keyed to the fog masks: unlike water-droplet fog, haze does not start at a hard
/// catchment boundary, and a boundary discontinuity would be visible as an edge leak.
pub fn aerosol_extinction_at(y: f32) -> f32 {
    let aerosol_height = (y - 1250.0).max(0.0);
    AEROSOL_EXTINCTION * (-aerosol_height / AEROSOL_SCALE_HEIGHT).exp()
}

/// Exact optical depth of the exponential aerosol along a straight segment. `dir_y` is the y
/// component of the unit direction and `length` is metres. The closed form is used by both the
/// reference and real-time paths, so aerosol never depends on the shadow quadrature.
pub fn aerosol_optical_depth(y: f32, dir_y: f32, length: f32) -> f32 {
    if length <= 0.0 {
        return 0.0;
    }
    let density0 = aerosol_extinction_at(y);
    if dir_y.abs() < 1e-6 {
        return density0 * length;
    }
    density0
        * (AEROSOL_SCALE_HEIGHT / dir_y)
        * (1.0 - (-dir_y * length / AEROSOL_SCALE_HEIGHT).exp())
}

/// Orthographic sun-depth shadow map baked from the validation heightfield. This is the same
/// interface shape production fog should consume from the terrain shadow system: project a world
/// position into static sun light space and compare against opaque terrain depth. It is not used
/// for view termination; primary view termination remains the opaque camera depth buffer.
pub struct SunShadowMap {
    pub resolution: usize,
    pub depth: Vec<f32>,
    pub right: Vec3,
    pub up: Vec3,
    /// Direction from the sun toward the scene (opposite `scene.sun_direction`).
    pub forward: Vec3,
    pub min_u: f32,
    pub size_u: f32,
    pub min_v: f32,
    pub size_v: f32,
    pub min_depth: f32,
    /// Conservative depth bias in metres along the light direction.
    pub bias: f32,
}

impl SunShadowMap {
    pub fn bake(heightfield: &Heightfield, sun_direction: Vec3, resolution: usize) -> Self {
        use rayon::prelude::*;
        let forward = (-sun_direction).normalize();
        let mut right = forward.cross(Vec3::Y);
        if right.length_squared() < 1e-8 {
            right = Vec3::X;
        }
        right = right.normalize();
        let up = right.cross(forward).normalize();
        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut min_depth = f32::INFINITY;
        let mut max_depth = f32::NEG_INFINITY;
        for &x in &[WORLD_MIN_X, WORLD_MIN_X + WORLD_SIZE_X] {
            for &z in &[WORLD_MIN_Z, WORLD_MIN_Z + WORLD_SIZE_Z] {
                for &y in &[heightfield.min_height, heightfield.max_height] {
                    let p = Vec3::new(x, y, z);
                    let u = p.dot(right);
                    let v = p.dot(up);
                    let d = p.dot(forward);
                    min_u = min_u.min(u);
                    max_u = max_u.max(u);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                    min_depth = min_depth.min(d);
                    max_depth = max_depth.max(d);
                }
            }
        }
        let du = (max_u - min_u).max(1.0);
        let dv = (max_v - min_v).max(1.0);
        min_u -= 2.0 * du / resolution as f32;
        min_v -= 2.0 * dv / resolution as f32;
        max_u += 2.0 * du / resolution as f32;
        max_v += 2.0 * dv / resolution as f32;
        min_depth -= 4.0;
        max_depth += 4.0;
        let size_u = max_u - min_u;
        let size_v = max_v - min_v;
        let depth_len = (max_depth - min_depth).max(1.0);
        let mut depth = vec![f32::INFINITY; resolution * resolution];
        depth
            .par_chunks_mut(resolution)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, out) in row.iter_mut().enumerate() {
                    let u = min_u + (x as f32 + 0.5) / resolution as f32 * size_u;
                    let v = min_v + (y as f32 + 0.5) / resolution as f32 * size_v;
                    let origin = right * u + up * v + forward * min_depth;
                    if let Some(t) = heightfield.trace_exact(origin, forward, 0.0, depth_len) {
                        *out = min_depth + t;
                    }
                }
            });
        Self {
            resolution,
            depth,
            right,
            up,
            forward,
            min_u,
            size_u,
            min_v,
            size_v,
            min_depth,
            // At 2048² one texel is roughly 20 m laterally for this region. The exact bilinear
            // heightfield depth itself is precise; bias only avoids self-intersection acne.
            bias: 2.0,
        }
    }

    pub fn project(&self, p: Vec3) -> (f32, f32, f32) {
        (
            (p.dot(self.right) - self.min_u) / self.size_u,
            (p.dot(self.up) - self.min_v) / self.size_v,
            p.dot(self.forward),
        )
    }

    fn texel_visibility(&self, ix: isize, iy: isize, receiver_depth: f32) -> f32 {
        let ix = ix.clamp(0, self.resolution as isize - 1) as usize;
        let iy = iy.clamp(0, self.resolution as isize - 1) as usize;
        let terrain_depth = self.depth[iy * self.resolution + ix];
        if terrain_depth.is_finite() && terrain_depth < receiver_depth - self.bias {
            0.0
        } else {
            1.0
        }
    }

    /// Bilinear percentage-closer terrain visibility at a world position.
    ///
    /// Volumetric shadowing is a reconstruction input, not an opaque-surface visibility test.
    /// Filtering the binary depth comparisons over one shadow texel removes the infinite-frequency
    /// nearest-neighbour edge that otherwise makes primary quadrature fail to converge, while
    /// preserving the production depth-map interface and bias semantics.
    pub fn visibility_at(&self, p: Vec3) -> f32 {
        let (u, v, receiver_depth) = self.project(p);
        if u < 0.0 || v < 0.0 || u > 1.0 || v > 1.0 {
            return 1.0;
        }
        let x = u * self.resolution as f32 - 0.5;
        let y = v * self.resolution as f32 - 0.5;
        let x0 = x.floor() as isize;
        let y0 = y.floor() as isize;
        let fx = (x - x0 as f32).clamp(0.0, 1.0);
        let fy = (y - y0 as f32).clamp(0.0, 1.0);
        let v00 = self.texel_visibility(x0, y0, receiver_depth);
        let v10 = self.texel_visibility(x0 + 1, y0, receiver_depth);
        let v01 = self.texel_visibility(x0, y0 + 1, receiver_depth);
        let v11 = self.texel_visibility(x0 + 1, y0 + 1, receiver_depth);
        let a = v00 * (1.0 - fx) + v10 * fx;
        let b = v01 * (1.0 - fx) + v11 * fx;
        a * (1.0 - fy) + b * fy
    }
}

/// Baked unit-optical-depth field used by the real-time integrator.
///
/// Channels are `(sun basin1, sun basin2, vertical basin1, vertical basin2)` in dimensionless
/// optical-depth units for unit density multiplied by [`FOG_EXTINCTION`]. Because extinction is
/// linear in the two independent valley strengths, runtime strengths remain exact linear combinations
/// of these channels. The aerosol is deliberately not baked: its exponential height profile has the
/// closed-form integral in [`aerosol_optical_depth`]. Terrain occlusion is supplied separately by
/// the production-shaped sun shadow map, not by a coarse trilinear binary visibility grid.
///
/// This is an acceleration structure, not a change to the authored density field. The CPU reference
/// integrates density directly at fine steps; validation therefore measures the lighting grid and
/// quadrature approximation together instead of hiding it.
pub struct LightingField {
    /// Interleaved f16 RGBA optical depths, x fastest, then y, then z.
    pub data: Vec<half::f16>,
}

impl LightingField {
    /// Bakes directional and vertical unit fog optical depth. Both directions use 32 m
    /// quadrature, finer than the runtime grid spacing in the directions that matter. This bake
    /// is static experiment input; production must update the same
    /// acceleration structure asynchronously when sun or weather changes (see the integration doc).
    pub fn bake(density: &DensityField, sun_direction: Vec3) -> Self {
        use rayon::prelude::*;
        let texels = LIGHT_X * LIGHT_Y * LIGHT_Z;
        let mut data = vec![half::f16::from_f32(0.0); texels * 4];
        // Write one four-channel texel per parallel task. Unlike flat_map/collect this preserves
        // texel order by construction; the GPU upload depends on exact x-fastest ordering.
        data.par_chunks_mut(4).enumerate().for_each(|(texel, out)| {
            let x = texel % LIGHT_X;
            let yz = texel / LIGHT_X;
            let y = yz % LIGHT_Y;
            let z = yz / LIGHT_Y;
            let p = Vec3::new(
                FOG_MIN.x + (x as f32 + 0.5) / LIGHT_X as f32 * (FOG_MAX.x - FOG_MIN.x),
                FOG_MIN.y + (y as f32 + 0.5) / LIGHT_Y as f32 * (FOG_MAX.y - FOG_MIN.y),
                FOG_MIN.z + (z as f32 + 0.5) / LIGHT_Z as f32 * (FOG_MAX.z - FOG_MIN.z),
            );

            let mut sun_tau = [0.0f32; 2];
            if let Some((t0, t1)) = ray_box(p, sun_direction, FOG_MIN, FOG_MAX) {
                let start = t0.max(0.0);
                let end = t1.min(24_000.0);
                if end > start {
                    let len = end - start;
                    let steps = ((len / 32.0).ceil() as u32).clamp(1, 768);
                    let dt = len / steps as f32;
                    for i in 0..steps {
                        let q = p + sun_direction * (start + dt * (i as f32 + 0.5));
                        let unit = density.sample(q);
                        sun_tau[0] += unit[0] * FOG_EXTINCTION * dt;
                        sun_tau[1] += unit[1] * FOG_EXTINCTION * dt;
                    }
                }
            }

            let mut up_tau = [0.0f32; 2];
            let len = (FOG_MAX.y - p.y).clamp(0.0, 2_500.0);
            if len > 0.0 {
                let steps = ((len / 32.0).ceil() as u32).max(1);
                let dt = len / steps as f32;
                for i in 0..steps {
                    let q = p + Vec3::Y * (dt * (i as f32 + 0.5));
                    let unit = density.sample(q);
                    up_tau[0] += unit[0] * FOG_EXTINCTION * dt;
                    up_tau[1] += unit[1] * FOG_EXTINCTION * dt;
                }
            }

            // Store through the same quantizers used on GPU so CPU mirror sampling sees exactly
            // the data the shader samples.
            out[0] = half::f16::from_f32(sun_tau[0]);
            out[1] = half::f16::from_f32(sun_tau[1]);
            out[2] = half::f16::from_f32(up_tau[0]);
            out[3] = half::f16::from_f32(up_tau[1]);
        });

        LightingField { data }
    }

    fn sample_trilinear(data: &[half::f16], p: Vec3, channels: usize) -> [f32; 4] {
        let n = Vec3::new(LIGHT_X as f32, LIGHT_Y as f32, LIGHT_Z as f32);
        let normalized = (p - FOG_MIN) / (FOG_MAX - FOG_MIN);
        let u = (normalized * n - Vec3::splat(0.5)).clamp(Vec3::ZERO, n - Vec3::ONE);
        let i = u.floor();
        let f = u - i;
        let dims = [LIGHT_X, LIGHT_Y, LIGHT_Z];
        let ii = [i.x as usize, i.y as usize, i.z as usize];
        let mut i1 = [0usize; 3];
        for a in 0..3 {
            i1[a] = (ii[a] + 1).min(dims[a] - 1);
        }
        let at = |x: usize, y: usize, z: usize, c: usize| {
            data[((z * LIGHT_Y + y) * LIGHT_X + x) * channels + c].to_f32()
        };
        let mut out = [0.0f32; 4];
        for (c, out_c) in out.iter_mut().enumerate().take(channels.min(4)) {
            let x00 = mix(at(ii[0], ii[1], ii[2], c), at(i1[0], ii[1], ii[2], c), f.x);
            let x10 = mix(at(ii[0], i1[1], ii[2], c), at(i1[0], i1[1], ii[2], c), f.x);
            let x01 = mix(at(ii[0], ii[1], i1[2], c), at(i1[0], ii[1], i1[2], c), f.x);
            let x11 = mix(at(ii[0], i1[1], i1[2], c), at(i1[0], i1[1], i1[2], c), f.x);
            *out_c = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
        }
        out
    }

    /// Hardware-mirror trilinear sample of the four optical-depth channels.
    pub fn sample(&self, p: Vec3) -> [f32; 4] {
        Self::sample_trilinear(&self.data, p, 4)
    }
}

/// Local fog/aerosol density at a world position. The dense fog is read from the baked world-space
/// field; the small aerosol increment is analytic, exponential in height, and present everywhere.
pub fn medium_density_at(
    density: &DensityField,
    p: Vec3,
    valley_strengths: [f32; 2],
) -> MediumDensity {
    let aerosol = aerosol_extinction_at(p.y);
    let unit = density.sample(p);
    let fog = FOG_EXTINCTION * (unit[0] * valley_strengths[0] + unit[1] * valley_strengths[1]);
    MediumDensity { fog, aerosol }
}

/// Extinction coefficient of the local aerosol plus fog in 1/m.
pub fn fog_extinction_at(density: &DensityField, p: Vec3, valley_strengths: [f32; 2]) -> f32 {
    medium_density_at(density, p, valley_strengths).total()
}

/// Normalized Henyey-Greenstein phase (per steradian).
pub fn hg_phase(g: f32, cos_theta: f32) -> f32 {
    let denom = 1.0 + g * g - 2.0 * g * cos_theta;
    (1.0 / (4.0 * std::f32::consts::PI)) * (1.0 - g * g) / (denom * denom.sqrt())
}

pub fn fog_phase(cos_theta: f32) -> f32 {
    FOG_FORWARD_WEIGHT * hg_phase(FOG_FORWARD_G, cos_theta)
        + (1.0 - FOG_FORWARD_WEIGHT) * hg_phase(FOG_BACKWARD_G, cos_theta)
}

/// Ray/axis-aligned-box intersection. Returns the positive overlap interval.
pub fn ray_box(origin: Vec3, dir: Vec3, mn: Vec3, mx: Vec3) -> Option<(f32, f32)> {
    let mut t0 = 0.0f32;
    let mut t1 = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        if d.abs() < 1e-9 {
            if o < mn[axis] || o > mx[axis] {
                return None;
            }
        } else {
            let mut a = (mn[axis] - o) / d;
            let mut b = (mx[axis] - o) / d;
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
        }
    }
    (t1 > t0).then_some((t0, t1))
}

/// Albedo for the illustrative heightfield. This is not the production terrain material; it only
/// gives the medium realistic bright snow/dark forest occluders to act against.
pub fn surface_albedo(heightfield: &Heightfield, noise: &[f32], p: Vec3) -> Vec3 {
    let n = heightfield.normal(p.x, p.z);
    let slope = 1.0 - n.y;
    // Baked noise controls tree clumps and snow brightness at world-space scales large enough to
    // survive the heightfield resolution. This is still illustrative material data, but not a
    // uniform colour plastered over every mountain.
    let clump = sample_noise(
        noise,
        Vec3::new(p.x, 0.0, p.z),
        Vec3::new(3.1, 0.0, 3.1),
        Vec3::new(0.11, 0.83, 0.29),
    );
    let variation = sample_noise(
        noise,
        Vec3::new(p.x, 0.0, p.z),
        Vec3::new(7.0, 0.0, 7.0),
        Vec3::new(0.59, 0.07, 0.61),
    );
    let tree_line = 2050.0 + (clump - 0.5) * 260.0;
    let low_enough = 1.0 - smoothstep(tree_line, tree_line + 160.0, p.y);
    let flat_enough = 1.0 - smoothstep(0.10, 0.28, slope);
    let forest = (low_enough * flat_enough * smoothstep(0.30, 0.68, clump)).clamp(0.0, 0.92);
    let rock = (smoothstep(0.13, 0.30, slope) * (0.55 + 0.45 * variation)).clamp(0.0, 0.88);
    let snow_bright = 0.70 + 0.24 * variation;
    let snow = Vec3::new(0.82, 0.86, 0.90) * snow_bright;
    let tree = Vec3::new(0.018, 0.058, 0.027) * (0.75 + 0.5 * variation);
    let stone = Vec3::new(0.16, 0.115, 0.085) * (0.75 + 0.5 * clump);
    snow.lerp(tree, forest).lerp(stone, rock)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_x(ix: usize) -> f32 {
        WORLD_MIN_X + ix as f32 / (HEIGHT_X - 1) as f32 * WORLD_SIZE_X
    }

    fn grid_z(iz: usize) -> f32 {
        WORLD_MIN_Z + iz as f32 / (HEIGHT_Z - 1) as f32 * WORLD_SIZE_Z
    }

    #[test]
    fn exact_visibility_finds_a_one_vertex_ridge() {
        let mut heights = vec![1_000.0; HEIGHT_X * HEIGHT_Z];
        let ix = HEIGHT_X / 2;
        let iz = HEIGHT_Z / 2;
        heights[iz * HEIGHT_X + ix] = 2_000.0;
        let field = Heightfield::from_heights(heights);
        let x0 = grid_x(ix) - 300.0;
        let z0 = grid_z(iz);
        let origin = Vec3::new(x0, 1_500.0, z0);
        assert!(
            field.occluded_exact(origin, Vec3::X, 0.0, 1_000.0),
            "exact traversal must find the narrow bilinear ridge"
        );
        let above = Vec3::new(x0, 2_100.0, z0);
        assert!(
            !field.occluded_exact(above, Vec3::X, 0.0, 1_000.0),
            "ray above the ridge must remain visible"
        );
    }

    #[test]
    fn exact_visibility_handles_flat_terrain_and_vertical_rays() {
        let field = Heightfield::from_heights(vec![1_000.0; HEIGHT_X * HEIGHT_Z]);
        let p = Vec3::new(0.0, 1_500.0, 0.0);
        assert!(field.occluded_exact(p, Vec3::new(0.0, -1.0, 0.0), 0.0, 600.0));
        assert!(!field.occluded_exact(p, Vec3::Y, 0.0, 100.0));
        assert!(!field.occluded_exact(p, Vec3::new(1.0, 0.2, 0.0).normalize(), 0.0, 100.0));
    }
}
