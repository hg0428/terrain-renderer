//! World-space synthetic valley, heightfield and inversion-fog density field.
//!
//! The heightfield and noise are data, not camera state: every density evaluation is a function
//! of world position only. The GPU renderer samples the same arrays that this CPU reference
//! samples. Distances are metres, x east, y up and z north.

use glam::Vec3;

/// Heightmap texel counts. The spacing is deliberately broader than the smallest terrain
/// wavelength used by the synthetic generator, so the demo ray intersection cannot skip a ridge.
pub const HEIGHT_X: usize = 256;
pub const HEIGHT_Z: usize = 256;
pub const WORLD_MIN_X: f32 = -30_000.0;
pub const WORLD_MIN_Z: f32 = -28_000.0;
pub const WORLD_SIZE_X: f32 = 60_000.0;
pub const WORLD_SIZE_Z: f32 = 56_000.0;

/// Tiled noise texture. One tile is 8192 m in every axis before the density function's
/// anisotropic scaling. Values are stored as f16 on the GPU; the CPU keeps the same quantized
/// values in f32 so both sides sample one density field.
pub const NOISE_N: usize = 128;
pub const NOISE_TILE: f32 = 8192.0;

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

/// Fog bounding box used for empty-space skipping. It includes the spill plume and the noisy
/// inversion-top displacement. The second, clear valley is inside it only so its independently
/// controlled density can be enabled without changing the bounds.
pub const FOG_MIN: Vec3 = Vec3::new(-18_000.0, 1_100.0, -14_000.0);
pub const FOG_MAX: Vec3 = Vec3::new(19_000.0, 2_420.0, 8_000.0);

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

/// Synthetic Alpine heightfield stored as a regular grid. A real cooked elevation tile can fill
/// the same structure; the medium does not depend on the synthetic generator.
pub struct Heightfield {
    pub heights: Vec<f32>,
}

impl Heightfield {
    pub fn synthetic() -> Self {
        let mut heights = vec![0.0; HEIGHT_X * HEIGHT_Z];
        for iz in 0..HEIGHT_Z {
            for ix in 0..HEIGHT_X {
                let x = WORLD_MIN_X + WORLD_SIZE_X * ix as f32 / (HEIGHT_X - 1) as f32;
                let z = WORLD_MIN_Z + WORLD_SIZE_Z * iz as f32 / (HEIGHT_Z - 1) as f32;
                heights[iz * HEIGHT_X + ix] = synthetic_height(x, z);
            }
        }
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
    /// The synthetic terrain's narrowest large features are several hundred metres across and the
    /// height data itself is bilinear, so this is a geometry lookup for the demo—not the proposed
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

fn value_noise2(x: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = x - x.floor();
    let fz = z - z.floor();
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let h = |x, z| lattice_hash(x, z, 19_991);
    let a = h(ix, iz);
    let b = h(ix + 1, iz);
    let c = h(ix, iz + 1);
    let d = h(ix + 1, iz + 1);
    mix(mix(a, b, ux), mix(c, d, ux), uz)
}

fn fbm2(x: f32, z: f32) -> f32 {
    let mut v = 0.0;
    let mut amp = 0.54;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for _ in 0..4 {
        v += amp * value_noise2(x * freq, z * freq);
        norm += amp;
        amp *= 0.52;
        freq *= 2.0;
    }
    v / norm
}

fn ridge_noise(x: f32, z: f32) -> f32 {
    // Deterministic broad sine/cosine roughness for the static height data. It is baked once;
    // runtime terrain sampling reads only the grid.
    let a = (x * 0.00021 + z * 0.00013).sin();
    let b = (x * 0.00011 - z * 0.00019 + 1.7).cos();
    let c = ((x + z) * 0.000047 + 0.4).sin();
    0.45 * a + 0.35 * b + 0.2 * c
}

fn gaussian(delta: f32, width: f32) -> f32 {
    (-(delta * delta) / (width * width)).exp()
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

fn synthetic_height(x: f32, z: f32) -> f32 {
    let rough = ridge_noise(x, z);
    // Two static detail octaves are baked into the height data. Their shortest useful wavelength
    // stays above two heightfield texels (~470 m), so both the bilinear surface and the 100 m ray
    // bracket represent the same terrain rather than hiding detail the intersection cannot resolve.
    let detail = fbm2(x / 2_700.0, z / 2_700.0) - 0.5;
    let detail2 = fbm2(x / 1_050.0 + 31.7, z / 1_050.0 - 8.2) - 0.5;
    let mut h = 1360.0 + 240.0 * rough + 190.0 * detail + 82.0 * detail2;

    // Foreground ridge (the occluder), then an emergent broken ridge in the fog basin, then the
    // farther ridge and a high distant range. The z values are north-positive; the demo camera
    // is south of them looking north.
    let fg_mod = 0.82 + 0.18 * (x * 0.00013).sin() + 0.08 * (x * 0.00041 + 0.6).cos();
    h += 1180.0 * gaussian(z - 8_200.0, 1_950.0) * fg_mod;

    let emergent_mod = 0.62 + 0.38 * (x * 0.00019 + 1.1).sin();
    h += 1780.0 * gaussian(z - 100.0, 1_250.0) * gaussian(x + 2_500.0, 8_500.0) * emergent_mod;

    let far_mod = 0.80 + 0.20 * (x * 0.00009 - 0.3).sin() + 0.10 * (x * 0.00031).cos();
    h += 1450.0 * gaussian(z + 6_800.0, 3_400.0) * far_mod;
    h += 2600.0 * gaussian(z + 18_500.0, 6_500.0) * (0.72 + 0.28 * (x * 0.00007 + 0.8).cos());

    // Carve two independent elongated basins. Basin one is the foggy left/central valley in the
    // demo. Basin two is adjacent and normally clear. Carving after adding the ridges makes the
    // inversion confinement visible rather than painted onto flat ground.
    let (d1, _) = capsule_distance(x, z, -14_000.0, 5_000.0, 2_000.0, -3_000.0);
    let (d2, _) = capsule_distance(x, z, 7_000.0, 6_000.0, 17_000.0, -5_000.0);
    let v1 = smoothstep(6_800.0, 2_600.0, d1);
    let v2 = smoothstep(6_000.0, 2_400.0, d2);
    h -= 720.0 * v1 + 620.0 * v2;
    h.max(850.0)
}

fn capsule_mask(x: f32, z: f32, ax: f32, az: f32, bx: f32, bz: f32, width: f32, soft: f32) -> f32 {
    let (d, _) = capsule_distance(x, z, ax, az, bx, bz);
    smoothstep(width, width - soft, d)
}

/// Horizontal valley confinement. Returns (foggy basin, adjacent independently controlled basin,
/// low-saddle spill). All three are world-space masks independent of camera position.
pub fn valley_masks(x: f32, z: f32) -> Vec3 {
    let basin1 = capsule_mask(x, z, -14_000.0, 5_000.0, 2_000.0, -3_000.0, 6_800.0, 2_000.0);
    let basin2 = capsule_mask(x, z, 7_000.0, 6_000.0, 17_000.0, -5_000.0, 6_000.0, 1_700.0);
    let (spill_d, spill_t) = capsule_distance(x, z, -2_000.0, -2_500.0, -7_000.0, -12_000.0);
    let spill = smoothstep(2_100.0, 700.0, spill_d) * (1.0 - 0.55 * spill_t);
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

/// Local fog/aerosol density at a world position. This is the one CPU-side density function whose
/// arithmetic is mirrored statement-for-statement in `fog.wesl`.
pub fn medium_density_at(heightfield: &Heightfield, noise: &[f32], p: Vec3, valley_strengths: [f32; 2]) -> MediumDensity {
    let masks = valley_masks(p.x, p.z);
    let mut horizontal = valley_strengths[0] * masks.x + valley_strengths[1] * masks.y + 0.42 * valley_strengths[0] * masks.z;
    horizontal = horizontal.clamp(0.0, 1.35);

    // Height-dependent background aerosol. This is intentionally small compared with both the
    // atmosphere's standard Mie term and the fog bank; it represents the local humid valley
    // aerosol increment and falls off with altitude.
    let aerosol_height = (p.y - 1250.0).max(0.0);
    let aerosol = AEROSOL_EXTINCTION * (-aerosol_height / AEROSOL_SCALE_HEIGHT).exp() * (0.35 + 0.65 * horizontal.min(1.0));

    if horizontal <= 0.0 {
        return MediumDensity { fog: 0.0, aerosol };
    }

    let ground = heightfield.height(p.x, p.z);
    let top_n = sample_noise(noise, Vec3::new(p.x, 0.0, p.z), Vec3::new(0.62, 0.0, 0.62), Vec3::new(0.19, 0.41, 0.73));
    let top = INVERSION_TOP + (top_n - 0.5) * 170.0;
    let above = p.y - top;
    // Nearly level inversion top: full strength slightly below it, a soft 25..110 m transition
    // above it. The noise displacement makes the upper edge irregular without making it unlevel.
    let vertical = 1.0 - smoothstep(-25.0, 110.0, above);
    if vertical <= 0.0 {
        return MediumDensity { fog: 0.0, aerosol };
    }
    let ground_fade = smoothstep(-20.0, 35.0, p.y - ground);
    if ground_fade <= 0.0 {
        return MediumDensity { fog: 0.0, aerosol };
    }

    let detail = sample_noise(noise, p, Vec3::new(1.0, 2.4, 1.0), Vec3::new(0.31, 0.17, 0.47));
    let large = sample_noise(noise, p, Vec3::new(0.31, 0.55, 0.31), Vec3::new(0.77, 0.53, 0.11));
    let billow = smoothstep(0.24, 0.82, detail);
    let patchiness = 0.58 + 0.68 * large;
    let shape = horizontal * vertical * ground_fade * (0.48 + 1.05 * billow) * patchiness;
    MediumDensity { fog: FOG_EXTINCTION * shape.min(1.65), aerosol }
}

/// Extinction coefficient of the local aerosol plus fog in 1/m.
pub fn fog_extinction_at(heightfield: &Heightfield, noise: &[f32], p: Vec3, valley_strengths: [f32; 2]) -> f32 {
    medium_density_at(heightfield, noise, p, valley_strengths).total()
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
pub fn surface_albedo(heightfield: &Heightfield, p: Vec3) -> Vec3 {
    let n = heightfield.normal(p.x, p.z);
    let slope = 1.0 - n.y;
    let forest = smoothstep(0.18, 0.08, slope) * smoothstep(2350.0, 1750.0, p.y);
    let rock = smoothstep(0.18, 0.34, slope);
    let snow = Vec3::new(0.82, 0.86, 0.90);
    let tree = Vec3::new(0.025, 0.075, 0.035);
    let stone = Vec3::new(0.20, 0.16, 0.12);
    snow.lerp(tree, forest.clamp(0.0, 0.85)).lerp(stone, rock.clamp(0.0, 0.75))
}

