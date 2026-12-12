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
pub const LIGHT_X: usize = 96;
pub const LIGHT_Y: usize = 48;
pub const LIGHT_Z: usize = 64;

/// Valley inversion and aerosol constants. `FOG_EXTINCTION` is a peak extinction coefficient
/// (1/m), not a mass density. At 1.2e-3/m the meteorological visibility of dense fog is about
/// 3 km before the noise mask reduces it.
pub const INVERSION_TOP: f32 = 2100.0;
pub const FOG_EXTINCTION: f32 = 1.20e-3;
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

/// Fog bounding box used for empty-space skipping. It includes the spill plume and the noisy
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
    let mut h = (x as u32).wrapping_mul(0x8da6b343) ^ (y as u32).wrapping_mul(0xd8163841) ^ (z as u32).wrapping_mul(0xcb1ab31f);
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
    let (x1, y1, z1) = (wrap(i.x as i32 + 1), wrap(i.y as i32 + 1), wrap(i.z as i32 + 1));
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
}

impl Heightfield {
    /// Resampled TINITALY Rosengarten elevation input (see `assets/README.md`). The experiment
    /// uses real terrain because valley/inversion behaviour depends on the actual coupled shape
    /// of ridges, saddles and basins; the medium itself remains independently parameterised.
    pub fn rosengarten() -> Self {
        let bytes = include_bytes!("../assets/rosengarten-512x384.f32");
        assert_eq!(bytes.len(), HEIGHT_X * HEIGHT_Z * 4);
        let heights = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Heightfield { heights }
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

    /// First intersection with the bilinear heightfield, using a 100 m bracket and bisection.
    /// The downsampled DEM's narrowest represented features are still broad compared with this
    /// bracket, and the height data itself is bilinear. This is a geometry lookup for the demo—not the proposed
    /// production terrain interface. Production compositing must instead use the rendered depth.
    pub fn intersect(&self, origin: Vec3, dir: Vec3, max_distance: f32) -> Option<f32> {
        // Clip to the horizontal heightfield rectangle. If the ray starts inside it, t0 is zero.
        let mut t0 = 0.0f32;
        let mut t1 = max_distance;
        for axis in 0..2 {
            let (o, d, mn, mx) = if axis == 0 {
                (origin.x, dir.x, WORLD_MIN_X, WORLD_MIN_X + WORLD_SIZE_X)
            } else {
                (origin.z, dir.z, WORLD_MIN_Z, WORLD_MIN_Z + WORLD_SIZE_Z)
            };
            if d.abs() < 1e-8 {
                if o < mn || o > mx {
                    return None;
                }
            } else {
                let mut a = (mn - o) / d;
                let mut b = (mx - o) / d;
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                t0 = t0.max(a);
                t1 = t1.min(b);
            }
        }
        if t1 <= t0 {
            return None;
        }
        let f = |t: f32| {
            let p = origin + dir * t;
            p.y - self.height(p.x, p.z)
        };
        let mut previous_t = t0;
        let mut previous_f = f(t0);
        if previous_f <= 0.0 {
            return Some(t0);
        }
        let step = 100.0;
        let mut t = t0 + step;
        while t <= t1 + 0.5 * step {
            let tc = t.min(t1);
            let fc = f(tc);
            if fc <= 0.0 {
                let mut lo = previous_t;
                let mut hi = tc;
                for _ in 0..22 {
                    let mid = 0.5 * (lo + hi);
                    if f(mid) <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Some(hi);
            }
            if tc >= t1 {
                break;
            }
            previous_t = tc;
            previous_f = fc;
            t += step;
        }
        let _ = previous_f;
        None
    }

    /// Binary visibility of the sun along `dir` (unit, toward the sun). The coarse demonstration
    /// march is intentionally supersampled by both the real-time and reference integrators; the
    /// production interface should replace it with the terrain visibility/height-pyramid service.
    pub fn sun_visibility(&self, origin: Vec3, dir: Vec3, max_distance: f32, steps: u32) -> f32 {
        if dir.y <= 0.0 {
            return 0.0;
        }
        // A point inside the terrain is shadowed. Otherwise coarse stepping is enough for this
        // broad heightfield and is deliberately identical on CPU and GPU.
        if origin.y < self.height(origin.x, origin.z) - 0.25 {
            return 0.0;
        }
        for i in 1..=steps {
            let t = max_distance * (i as f32 / steps as f32).powf(1.35);
            let p = origin + dir * t;
            if p.x < WORLD_MIN_X || p.x > WORLD_MIN_X + WORLD_SIZE_X || p.z < WORLD_MIN_Z || p.z > WORLD_MIN_Z + WORLD_SIZE_Z {
                break;
            }
            if p.y < self.height(p.x, p.z) - 0.2 {
                return 0.0;
            }
            if p.y > 5200.0 {
                break;
            }
        }
        1.0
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
    let basin1 = capsule_mask(x, z, -12_000.0, 10_000.0, -10_000.0, -8_000.0, 5_200.0, 2_000.0);
    // Adjacent northern valley. It is controlled separately and is clear in the canonical outside
    // frame, making the inversion confinement obvious instead of looking like a global fog plane.
    let basin2 = capsule_mask(x, z, -14_000.0, 12_000.0, -7_000.0, 18_000.0, 4_500.0, 1_700.0);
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

fn procedural_fog_shape(heightfield: &Heightfield, noise: &[f32], p: Vec3, horizontal: f32) -> f32 {
    if horizontal <= 0.0 {
        return 0.0;
    }
    let ground = heightfield.height(p.x, p.z);
    let top_n = sample_noise(noise, Vec3::new(p.x, 0.0, p.z), Vec3::new(1.8, 0.0, 1.8), Vec3::new(0.19, 0.41, 0.73));
    let top_detail = sample_noise(noise, Vec3::new(p.x, 0.0, p.z), Vec3::new(3.4, 0.0, 3.4), Vec3::new(0.67, 0.23, 0.39));
    let top = INVERSION_TOP + (top_n - 0.5) * 145.0 + (top_detail - 0.5) * 78.0;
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

    let detail = sample_noise(noise, p, Vec3::new(3.2, 5.2, 3.2), Vec3::new(0.31, 0.17, 0.47));
    let large = sample_noise(noise, p, Vec3::new(0.45, 0.75, 0.45), Vec3::new(0.77, 0.53, 0.11));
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
                let masks = valley_masks(p.x, p.z);
                let horizontal = if channel == 0 {
                    (masks.x + 0.42 * masks.z).clamp(0.0, 1.35)
                } else {
                    masks.y.clamp(0.0, 1.35)
                };
                let ground = heightfield.height(p.x, p.z);
                let confinement = smoothstep(1950.0, 1500.0, ground);
                half::f16::from_f32(procedural_fog_shape(heightfield, noise, p, horizontal * confinement))
            })
            .collect();
        DensityField { data: values }
    }

    /// Hardware-exact trilinear ClampToEdge sample of the two unit-density channels.
    pub fn sample(&self, p: Vec3) -> [f32; 2] {
        let n = Vec3::new(DENSITY_X as f32, DENSITY_Y as f32, DENSITY_Z as f32);
        let normalized = (p - FOG_MIN) / (FOG_MAX - FOG_MIN);
        if normalized.x < 0.0 || normalized.y < 0.0 || normalized.z < 0.0 || normalized.x > 1.0 || normalized.y > 1.0 || normalized.z > 1.0 {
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
        let at = |x: usize, y: usize, z: usize, c: usize| self.data[((z * DENSITY_Y + y) * DENSITY_X + x) * 2 + c].to_f32();
        let mut out = [0.0f32; 2];
        for c in 0..2 {
            let x00 = mix(at(ii[0], ii[1], ii[2], c), at(i1[0], ii[1], ii[2], c), f.x);
            let x10 = mix(at(ii[0], i1[1], ii[2], c), at(i1[0], i1[1], ii[2], c), f.x);
            let x01 = mix(at(ii[0], ii[1], i1[2], c), at(i1[0], ii[1], i1[2], c), f.x);
            let x11 = mix(at(ii[0], i1[1], i1[2], c), at(i1[0], i1[1], i1[2], c), f.x);
            out[c] = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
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
    density0 * (AEROSOL_SCALE_HEIGHT / dir_y) * (1.0 - (-dir_y * length / AEROSOL_SCALE_HEIGHT).exp())
}

/// Baked unit-optical-depth field used by the real-time integrator.
///
/// Channels are `(sun basin1, sun basin2, vertical basin1, vertical basin2)` in dimensionless
/// optical-depth units for unit density multiplied by [`FOG_EXTINCTION`]. Because extinction is
/// linear in the two independent valley strengths, runtime strengths remain exact linear combinations
/// of these channels. The aerosol is deliberately not baked: its exponential height profile has the
/// closed-form integral in [`aerosol_optical_depth`]. A separate R8 visibility texture stores the
/// heightfield sun occlusion at the same texel centres.
///
/// This is an acceleration structure, not a change to the authored density field. The CPU reference
/// integrates density directly at fine steps; validation therefore measures the lighting grid and
/// quadrature approximation together instead of hiding it.
pub struct LightingField {
    /// Interleaved f16 RGBA optical depths, x fastest, then y, then z.
    pub data: Vec<half::f16>,
    /// Quantized binary terrain visibility per texel (`0` or `255`).
    pub visibility: Vec<u8>,
}

impl LightingField {
    /// Bakes directional and vertical unit fog optical depth plus terrain visibility. The steps
    /// are finer than the runtime grid spacing in the direction that matters: 64 m upward and
    /// 96 m along the Sun. This bake is static experiment input; production must update the same
    /// acceleration structure asynchronously when sun or weather changes (see the integration doc).
    pub fn bake(heightfield: &Heightfield, density: &DensityField, sun_direction: Vec3) -> Self {
        use rayon::prelude::*;
        let texels = LIGHT_X * LIGHT_Y * LIGHT_Z;
        let mut visibility = vec![0u8; texels];
        let data: Vec<half::f16> = (0..texels)
            .into_par_iter()
            .flat_map(|texel| {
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
                        let steps = ((len / 96.0).ceil() as u32).clamp(1, 256);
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
                let len = (FOG_MAX.y - p.y).max(0.0).min(2_500.0);
                if len > 0.0 {
                    let steps = ((len / 64.0).ceil() as u32).max(1);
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
                [
                    half::f16::from_f32(sun_tau[0]),
                    half::f16::from_f32(sun_tau[1]),
                    half::f16::from_f32(up_tau[0]),
                    half::f16::from_f32(up_tau[1]),
                ]
            })
            .collect();

        // Visibility is binary but stored unorm so linear filtering produces a small penumbral
        // transition after texture reconstruction. Compute it in parallel after the optical-depth pass.
        visibility.par_iter_mut().enumerate().for_each(|(texel, out)| {
            let x = texel % LIGHT_X;
            let yz = texel / LIGHT_X;
            let y = yz % LIGHT_Y;
            let z = yz / LIGHT_Y;
            let p = Vec3::new(
                FOG_MIN.x + (x as f32 + 0.5) / LIGHT_X as f32 * (FOG_MAX.x - FOG_MIN.x),
                FOG_MIN.y + (y as f32 + 0.5) / LIGHT_Y as f32 * (FOG_MAX.y - FOG_MIN.y),
                FOG_MIN.z + (z as f32 + 0.5) / LIGHT_Z as f32 * (FOG_MAX.z - FOG_MIN.z),
            );
            let vis = heightfield.sun_visibility(p + Vec3::Y * 0.35, sun_direction, 22_000.0, 96);
            *out = (vis.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        });

        LightingField { data, visibility }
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
        let at = |x: usize, y: usize, z: usize, c: usize| data[((z * LIGHT_Y + y) * LIGHT_X + x) * channels + c].to_f32();
        let mut out = [0.0f32; 4];
        for c in 0..channels.min(4) {
            let x00 = mix(at(ii[0], ii[1], ii[2], c), at(i1[0], ii[1], ii[2], c), f.x);
            let x10 = mix(at(ii[0], i1[1], ii[2], c), at(i1[0], i1[1], ii[2], c), f.x);
            let x01 = mix(at(ii[0], ii[1], i1[2], c), at(i1[0], ii[1], i1[2], c), f.x);
            let x11 = mix(at(ii[0], i1[1], i1[2], c), at(i1[0], i1[1], i1[2], c), f.x);
            out[c] = mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
        }
        out
    }

    /// Hardware-mirror trilinear sample of the four optical-depth channels.
    pub fn sample(&self, p: Vec3) -> [f32; 4] {
        Self::sample_trilinear(&self.data, p, 4)
    }

    /// Hardware-mirror trilinear sample of quantized terrain visibility.
    pub fn visibility_at(&self, p: Vec3) -> f32 {
        // Reuse the same indexing arithmetic as the four-channel texture. Quantize inputs exactly
        // as R8Unorm does; linear filtering then intentionally creates the narrow penumbra.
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
        let at = |x: usize, y: usize, z: usize| self.visibility[(z * LIGHT_Y + y) * LIGHT_X + x] as f32 / 255.0;
        let x00 = mix(at(ii[0], ii[1], ii[2]), at(i1[0], ii[1], ii[2]), f.x);
        let x10 = mix(at(ii[0], i1[1], ii[2]), at(i1[0], i1[1], ii[2]), f.x);
        let x01 = mix(at(ii[0], ii[1], i1[2]), at(i1[0], ii[1], i1[2]), f.x);
        let x11 = mix(at(ii[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), f.x);
        mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z)
    }
}

/// Local fog/aerosol density at a world position. The dense fog is read from the baked world-space
/// field; the small aerosol increment is analytic, exponential in height, and present everywhere.
pub fn medium_density_at(density: &DensityField, p: Vec3, valley_strengths: [f32; 2]) -> MediumDensity {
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
    FOG_FORWARD_WEIGHT * hg_phase(FOG_FORWARD_G, cos_theta) + (1.0 - FOG_FORWARD_WEIGHT) * hg_phase(FOG_BACKWARD_G, cos_theta)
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
    let clump = sample_noise(noise, Vec3::new(p.x, 0.0, p.z), Vec3::new(3.1, 0.0, 3.1), Vec3::new(0.11, 0.83, 0.29));
    let variation = sample_noise(noise, Vec3::new(p.x, 0.0, p.z), Vec3::new(7.0, 0.0, 7.0), Vec3::new(0.59, 0.07, 0.61));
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

