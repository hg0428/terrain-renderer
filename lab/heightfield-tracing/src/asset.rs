//! Direct reader for the cooked Rosengarten elevation pages used by the validation harness.
//!
//! The runtime terrain crate owns the production cache. This lab reads the same immutable cooked
//! artifacts so measurements cannot be confused with streaming readiness. Every page length and
//! CRC is checked on load; unsupported catalog versions are errors rather than silent fallback.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use glam::DVec3;
use lod::{CubeFace, TileKey};
use serde::Deserialize;

use crate::heightfield::HeightGrid;

const VERSION_ELEVATION: u32 = 1;
const VERSION_SURFACE: u32 = 2;

#[derive(Debug, Deserialize)]
struct DiskCatalog {
    version: u32,
    radius: f64,
    quads: u32,
    roots_crc: u32,
    tiles: Vec<DiskTile>,
}

#[derive(Debug, Deserialize)]
struct DiskTile {
    face: u8,
    level: u8,
    x: u32,
    y: u32,
    center: [f64; 3],
    radius: f64,
    error_metres: f64,
    children_crc: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
struct TileMeta {
    children_crc: Option<u32>,
}

#[derive(Debug)]
struct Page {
    /// Row-major ground heights, one patch per sibling in child order.
    ground: Vec<Vec<f32>>,
    /// Row-major snow depth in metres when the catalog is a surface cook.
    snow_depth: Option<Vec<Vec<f32>>>,
}

impl Page {
    fn bytes(&self) -> usize {
        let ground: usize = self.ground.iter().map(Vec::len).sum::<usize>() * size_of::<f32>();
        let snow: usize = self
            .snow_depth
            .as_ref()
            .map(|columns| columns.iter().map(Vec::len).sum::<usize>() * size_of::<f32>())
            .unwrap_or(0);
        ground + snow
    }
}

/// One cooked terrain asset and a small single-threaded page cache.
pub struct CookedTerrain {
    directory: PathBuf,
    radius: f64,
    quads: u32,
    patch_len: usize,
    surface: bool,
    roots: Page,
    tiles: HashMap<TileKey, TileMeta>,
    pages: RefCell<HashMap<TileKey, Rc<Page>>>,
}

impl CookedTerrain {
    /// Loads the catalog and permanent root page. Detail pages are checked when first sampled.
    pub fn load(directory: impl AsRef<Path>) -> io::Result<Self> {
        let directory = directory.as_ref().to_path_buf();
        let catalog_path = directory.join("catalog.json");
        let catalog_bytes = fs::read(&catalog_path).map_err(|e| {
            io::Error::new(e.kind(), format!("reading {}: {e}", catalog_path.display()))
        })?;
        let disk: DiskCatalog = serde_json::from_slice(&catalog_bytes)
            .map_err(|e| invalid(format!("decoding {}: {e}", catalog_path.display())))?;
        if !matches!(disk.version, VERSION_ELEVATION | VERSION_SURFACE) {
            return Err(invalid(format!(
                "unsupported elevation catalog version {}",
                disk.version
            )));
        }
        if !disk.radius.is_finite()
            || disk.radius <= 0.0
            || !(2..=256).contains(&disk.quads)
            || !disk.quads.is_power_of_two()
        {
            return Err(invalid("invalid catalog radius or quad count"));
        }
        let patch_len = ((disk.quads + 1) * (disk.quads + 1)) as usize;
        let mut tiles = HashMap::with_capacity(disk.tiles.len());
        for tile in &disk.tiles {
            let face = *CubeFace::ALL
                .get(usize::from(tile.face))
                .ok_or_else(|| invalid(format!("invalid cube face {}", tile.face)))?;
            let key = TileKey::new(face, tile.level, tile.x, tile.y).ok_or_else(|| {
                invalid(format!(
                    "invalid tile address {}:{}:{},{}",
                    tile.face, tile.level, tile.x, tile.y
                ))
            })?;
            if !tile.center.iter().all(|v| v.is_finite())
                || !tile.radius.is_finite()
                || tile.radius < 0.0
                || tile.error_metres < 0.0
            {
                return Err(invalid(format!("invalid metadata for {key:?}")));
            }
            if tiles
                .insert(
                    key,
                    TileMeta {
                        children_crc: tile.children_crc,
                    },
                )
                .is_some()
            {
                return Err(invalid(format!("duplicate tile {key:?}")));
            }
        }
        for face in CubeFace::ALL {
            if !tiles.contains_key(&TileKey::root(face)) {
                return Err(invalid(format!("missing root tile for {face:?}")));
            }
        }
        for (&key, meta) in &tiles {
            if let Some(parent) = key.parent()
                && !tiles.get(&parent).is_some_and(|p| p.children_crc.is_some())
            {
                return Err(invalid(format!("tile {key:?} has no parent page")));
            }
            if meta.children_crc.is_some()
                && !key
                    .children()
                    .is_some_and(|children| children.iter().all(|child| tiles.contains_key(child)))
            {
                return Err(invalid(format!("incomplete child page for {key:?}")));
            }
        }

        let surface = disk.version == VERSION_SURFACE;
        let root_bytes = fs::read(directory.join("roots.bin"))
            .map_err(|e| io::Error::new(e.kind(), format!("reading roots.bin: {e}")))?;
        let roots = decode_page(
            &root_bytes,
            6,
            patch_len,
            surface,
            disk.roots_crc,
            "roots.bin",
        )?;
        Ok(Self {
            directory,
            radius: disk.radius,
            quads: disk.quads,
            patch_len,
            surface,
            roots,
            tiles,
            pages: RefCell::new(HashMap::new()),
        })
    }

    pub fn radius(&self) -> f64 {
        self.radius
    }

    pub fn quads(&self) -> u32 {
        self.quads
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    pub fn cached_page_count(&self) -> usize {
        self.pages.borrow().len()
    }

    pub fn cached_page_bytes(&self) -> usize {
        self.pages.borrow().values().map(|p| p.bytes()).sum()
    }

    /// Samples the deepest available cooked patch at a unit body direction. The returned height
    /// is radial metres above the catalog reference radius and includes snow depth when present.
    pub fn sample(&self, direction: DVec3) -> io::Result<TerrainSample> {
        let (face, u, v) = inverse_cube(direction);
        let mut key = TileKey::root(face);
        loop {
            let Some(meta) = self.tiles.get(&key) else {
                return Err(invalid(format!("catalog misses {key:?}")));
            };
            if meta.children_crc.is_none() {
                break;
            }
            let level = key.level() + 1;
            let side = 1u32 << level;
            let tx = (((u + 1.0) * 0.5 * f64::from(side)).floor() as u32).min(side - 1);
            let ty = (((v + 1.0) * 0.5 * f64::from(side)).floor() as u32).min(side - 1);
            let child = TileKey::new(face, level, tx, ty)
                .ok_or_else(|| invalid("child tile address overflow"))?;
            if !self.tiles.contains_key(&child) {
                return Err(invalid(format!("catalog chain misses {child:?}")));
            }
            key = child;
        }

        let level_side = 1u64 << key.level();
        let (tx, ty) = key.xy();
        let gu = (u + 1.0) * 0.5 * level_side as f64;
        let gv = (v + 1.0) * 0.5 * level_side as f64;
        let fu = ((gu - f64::from(tx)) * f64::from(self.quads)).clamp(0.0, f64::from(self.quads));
        let fv = ((gv - f64::from(ty)) * f64::from(self.quads)).clamp(0.0, f64::from(self.quads));
        let x0 = (fu.floor() as u32).min(self.quads - 1);
        let y0 = (fv.floor() as u32).min(self.quads - 1);
        let du = fu - f64::from(x0);
        let dv = fv - f64::from(y0);
        let sample = |x, y| self.patch_value(key, x, y);
        let h00 = sample(x0, y0)?;
        let h10 = sample(x0 + 1, y0)?;
        let h01 = sample(x0, y0 + 1)?;
        let h11 = sample(x0 + 1, y0 + 1)?;
        let bilinear = |f: fn(&PatchValue) -> f32| {
            f64::from(f(&h00)) * (1.0 - du) * (1.0 - dv)
                + f64::from(f(&h10)) * du * (1.0 - dv)
                + f64::from(f(&h01)) * (1.0 - du) * dv
                + f64::from(f(&h11)) * du * dv
        };
        Ok(TerrainSample {
            ground_m: bilinear(|p| p.ground_m),
            snow_depth_m: bilinear(|p| p.snow_depth_m),
            level: key.level(),
        })
    }

    fn patch_value(&self, key: TileKey, x: u32, y: u32) -> io::Result<PatchValue> {
        let index = (y * (self.quads + 1) + x) as usize;
        if key.level() == 0 {
            let patch = self
                .roots
                .ground
                .get(key.face() as usize)
                .ok_or_else(|| invalid("root page is incomplete"))?;
            let ground_m = *patch
                .get(index)
                .ok_or_else(|| invalid("root patch index out of range"))?;
            let snow_depth_m = self
                .roots
                .snow_depth
                .as_ref()
                .map(|snow| snow[key.face() as usize][index])
                .unwrap_or(0.0);
            return Ok(PatchValue {
                ground_m,
                snow_depth_m,
            });
        }
        let parent = key
            .parent()
            .ok_or_else(|| invalid("detail tile without parent"))?;
        let page = self.page(parent)?;
        let (tx, ty) = key.xy();
        let slot = (tx % 2 + 2 * (ty % 2)) as usize;
        let ground_m = *page
            .ground
            .get(slot)
            .and_then(|patch| patch.get(index))
            .ok_or_else(|| invalid(format!("detail patch index out of range for {key:?}")))?;
        let snow_depth_m = page
            .snow_depth
            .as_ref()
            .map(|snow| snow[slot][index])
            .unwrap_or(0.0);
        Ok(PatchValue {
            ground_m,
            snow_depth_m,
        })
    }

    fn page(&self, parent: TileKey) -> io::Result<Rc<Page>> {
        if let Some(page) = self.pages.borrow().get(&parent) {
            return Ok(Rc::clone(page));
        }
        let crc = self
            .tiles
            .get(&parent)
            .and_then(|meta| meta.children_crc)
            .ok_or_else(|| invalid(format!("{parent:?} has no child page")))?;
        let (x, y) = parent.xy();
        let path = self
            .directory
            .join("tiles")
            .join((parent.face() as u8).to_string())
            .join(parent.level().to_string())
            .join(format!("{x}_{y}.bin"));
        let bytes = fs::read(&path)
            .map_err(|e| io::Error::new(e.kind(), format!("reading {}: {e}", path.display())))?;
        let page = Rc::new(decode_page(
            &bytes,
            4,
            self.patch_len,
            self.surface,
            crc,
            &path.display().to_string(),
        )?);
        self.pages.borrow_mut().insert(parent, Rc::clone(&page));
        Ok(page)
    }

    /// Samples a square local tangent grid. x is east, y is north and z is height in the tangent
    /// frame through the reference sphere at `center`. The inverse orthographic projection keeps
    /// Earth curvature in the z coordinate rather than flattening tens-of-kilometre horizon rays.
    pub fn bake_local_grid(
        &self,
        center_lat_degrees: f64,
        center_lon_degrees: f64,
        cells: usize,
        spacing: f64,
    ) -> io::Result<GridBake> {
        if cells == 0 || !cells.is_power_of_two() || !spacing.is_finite() || spacing <= 0.0 {
            return Err(invalid(
                "grid cells must be a non-zero power of two with positive spacing",
            ));
        }
        let width = cells + 1;
        let (slat, clat) = center_lat_degrees.to_radians().sin_cos();
        let (slon, clon) = center_lon_degrees.to_radians().sin_cos();
        let up = DVec3::new(clat * clon, clat * slon, slat);
        let east = DVec3::new(-slon, clon, 0.0);
        let north = up.cross(east).normalize();
        let centre = -(cells as f64 * 0.5) * spacing;
        let radius = self.radius;
        let mut heights = Vec::with_capacity(width * width);
        let mut level_histogram = [0usize; 32];
        let mut missing_snow = 0usize;
        for iy in 0..width {
            let y = centre + iy as f64 * spacing;
            for ix in 0..width {
                let x = centre + ix as f64 * spacing;
                let xr = x / radius;
                let yr = y / radius;
                let rr = xr * xr + yr * yr;
                let central = (1.0 - rr).max(0.0).sqrt();
                let direction = (up * central + east * xr + north * yr).normalize();
                let sample = self.sample(direction)?;
                level_histogram[usize::from(sample.level.min(31))] += 1;
                if sample.snow_depth_m == 0.0 {
                    missing_snow += 1;
                }
                let terrain_radius = radius + sample.height_m();
                // Orthographic tangent coordinates: at zero elevation the horizontal coordinates
                // are exactly x/y; curvature lowers z by R(1-central) independent of terrain height.
                heights.push((terrain_radius * central - radius) as f32);
            }
        }
        let min = heights.iter().copied().fold(f32::INFINITY, f32::min);
        let max = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let grid = HeightGrid::new(width, spacing, heights)
            .map_err(|e| invalid(format!("building local height grid: {e}")))?;
        Ok(GridBake {
            grid,
            center_lat_degrees,
            center_lon_degrees,
            level_histogram,
            bare_samples: missing_snow,
            min_height_m: min,
            max_height_m: max,
        })
    }
}

fn decode_page(
    bytes: &[u8],
    count: usize,
    patch_len: usize,
    surface: bool,
    crc: u32,
    label: &str,
) -> io::Result<Page> {
    let patch_bytes =
        patch_len * (size_of::<f32>() + if surface { 4 * size_of::<f32>() } else { 0 });
    if bytes.len() != patch_bytes * count {
        return Err(invalid(format!(
            "{label}: got {} bytes, expected {}",
            bytes.len(),
            patch_bytes * count
        )));
    }
    if crc32fast::hash(bytes) != crc {
        return Err(invalid(format!("{label}: checksum mismatch")));
    }
    let mut ground = Vec::with_capacity(count);
    let mut snow_depth = surface.then(|| Vec::with_capacity(count));
    for patch in bytes.chunks_exact(patch_bytes) {
        let (ground_bytes, state_bytes) = patch.split_at(patch_len * size_of::<f32>());
        let mut heights = Vec::with_capacity(patch_len);
        for word in ground_bytes.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*word);
            if !value.is_finite() {
                return Err(invalid(format!("{label}: non-finite ground height")));
            }
            heights.push(value);
        }
        if let Some(columns) = &mut snow_depth {
            let mut depths = Vec::with_capacity(patch_len);
            for state in state_bytes.as_chunks::<16>().0 {
                let depth =
                    f32::from_le_bytes(state[0..4].try_into().expect("checked snow depth width"));
                if !depth.is_finite() || depth < 0.0 {
                    return Err(invalid(format!("{label}: invalid snow depth")));
                }
                depths.push(depth);
            }
            columns.push(depths);
        }
        ground.push(heights);
    }
    Ok(Page { ground, snow_depth })
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Inverse of `CubeFace::direction` for the tangent-warped cube sphere.
pub fn inverse_cube(direction: DVec3) -> (CubeFace, f64, f64) {
    let mut best = (
        CubeFace::PosX,
        f64::NEG_INFINITY,
        DVec3::ZERO,
        DVec3::ZERO,
        DVec3::ZERO,
    );
    for face in CubeFace::ALL {
        let (normal, u, v) = cube_basis(face);
        let score = direction.dot(normal);
        if score > best.1 {
            best = (face, score, normal, u, v);
        }
    }
    let (face, score, _, uaxis, vaxis) = best;
    let uw = direction.dot(uaxis) / score;
    let vw = direction.dot(vaxis) / score;
    (
        face,
        uw.atan() / std::f64::consts::FRAC_PI_4,
        vw.atan() / std::f64::consts::FRAC_PI_4,
    )
}

fn cube_basis(face: CubeFace) -> (DVec3, DVec3, DVec3) {
    use DVec3 as V;
    match face {
        CubeFace::PosX => (V::X, V::Y, V::Z),
        CubeFace::NegX => (V::NEG_X, V::Z, V::Y),
        CubeFace::PosY => (V::Y, V::Z, V::X),
        CubeFace::NegY => (V::NEG_Y, V::X, V::Z),
        CubeFace::PosZ => (V::Z, V::X, V::Y),
        CubeFace::NegZ => (V::NEG_Z, V::Y, V::X),
    }
}

/// Height and provenance of one cooked terrain sample.
#[derive(Clone, Copy, Debug)]
pub struct TerrainSample {
    pub ground_m: f64,
    pub snow_depth_m: f64,
    pub level: u8,
}

impl TerrainSample {
    pub fn height_m(self) -> f64 {
        self.ground_m + self.snow_depth_m
    }
}

#[derive(Clone, Copy, Debug)]
struct PatchValue {
    ground_m: f32,
    snow_depth_m: f32,
}

/// Result of resampling the cooked cube-sphere asset into the experiment's tangent grid.
pub struct GridBake {
    pub grid: HeightGrid,
    pub center_lat_degrees: f64,
    pub center_lon_degrees: f64,
    pub level_histogram: [usize; 32],
    pub bare_samples: usize,
    pub min_height_m: f32,
    pub max_height_m: f32,
}

const GRID_MAGIC: &[u8; 8] = b"HFTG001\0";

/// Writes a deterministic local-grid cache. The pyramid is rebuilt on load rather than trusted
/// from disk, so the cached artifact carries only source heights and interpretation metadata.
pub fn save_grid_cache(path: impl AsRef<Path>, bake: &GridBake) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(8 + 5 * size_of::<u64>() + bake.grid.heights().len() * 4);
    bytes.extend_from_slice(GRID_MAGIC);
    bytes.extend_from_slice(&(bake.grid.cells() as u64).to_le_bytes());
    bytes.extend_from_slice(&bake.grid.spacing().to_bits().to_le_bytes());
    bytes.extend_from_slice(&bake.center_lat_degrees.to_bits().to_le_bytes());
    bytes.extend_from_slice(&bake.center_lon_degrees.to_bits().to_le_bytes());
    bytes.extend_from_slice(&(bake.min_height_m.to_bits() as u64).to_le_bytes());
    bytes.extend_from_slice(&(bake.max_height_m.to_bits() as u64).to_le_bytes());
    for height in bake.grid.heights() {
        bytes.extend_from_slice(&height.to_le_bytes());
    }
    if let Some(parent) = path.as_ref().parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)
}

/// Loads a grid written by `save_grid_cache`, validating every structural length before use.
pub fn load_grid_cache(path: impl AsRef<Path>) -> io::Result<GridBake> {
    let bytes = fs::read(path.as_ref()).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("reading {}: {e}", path.as_ref().display()),
        )
    })?;
    let header = 8 + 6 * size_of::<u64>();
    if bytes.len() < header || &bytes[..8] != GRID_MAGIC {
        return Err(invalid(format!(
            "{}: not a heightfield-tracing grid cache",
            path.as_ref().display()
        )));
    }
    let number = |index: usize| -> u64 {
        let start = 8 + index * 8;
        u64::from_le_bytes(
            bytes[start..start + 8]
                .try_into()
                .expect("checked header width"),
        )
    };
    let cells = usize::try_from(number(0)).map_err(|_| invalid("grid cell count overflow"))?;
    let spacing = f64::from_bits(number(1));
    let center_lat_degrees = f64::from_bits(number(2));
    let center_lon_degrees = f64::from_bits(number(3));
    let min_height_m = f32::from_bits(number(4) as u32);
    let max_height_m = f32::from_bits(number(5) as u32);
    if cells == 0 || !cells.is_power_of_two() {
        return Err(invalid("cached grid cell count is not a power of two"));
    }
    let width = cells + 1;
    let expected = header + width * width * size_of::<f32>();
    if bytes.len() != expected {
        return Err(invalid(format!(
            "cached grid has {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    let mut heights = Vec::with_capacity(width * width);
    for word in bytes[header..].as_chunks::<4>().0 {
        heights.push(f32::from_le_bytes(*word));
    }
    let grid = HeightGrid::new(width, spacing, heights).map_err(invalid)?;
    Ok(GridBake {
        grid,
        center_lat_degrees,
        center_lon_degrees,
        level_histogram: [0; 32],
        bare_samples: 0,
        min_height_m,
        max_height_m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_cube_round_trips_representative_directions() {
        for face in CubeFace::ALL {
            for (u, v) in [(-0.9, -0.8), (0.0, 0.0), (0.37, 0.82), (0.99, -0.99)] {
                let d = face.direction(u, v);
                let (got_face, got_u, got_v) = inverse_cube(d);
                assert_eq!(face, got_face);
                assert!((got_u - u).abs() < 1e-12, "u {got_u} != {u}");
                assert!((got_v - v).abs() < 1e-12, "v {got_v} != {v}");
            }
        }
    }
}
