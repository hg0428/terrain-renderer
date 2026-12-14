//! Offline construction of a stitched sample hierarchy from a deterministic elevation source.

use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use glam::DVec3;
use lod::{CubeFace, Sphere, TileKey};

use crate::asset::{
    CATALOG_FILE, DiskCatalog, DiskTile, ROOT_FILE, SURFACE_VERSION, VERSION, child_path, invalid,
};
use crate::{Layout, SnowState, TerrainSurface, TileInfo};

/// Output summary from a successful cook.
#[derive(Clone, Copy, Debug)]
pub struct CookReport {
    /// Number of patches described by the catalog.
    pub tiles: usize,
    /// Number of root and detail files.
    pub pages: usize,
    /// Length of all ground and optional snow payloads, without the metadata catalog.
    pub height_bytes: u64,
}

/// Writes a new asset directory. The height function must be deterministic for a unit
/// direction and returns elevation in metres. `refine` receives each tile below `max_level`
/// and chooses where the cooker should create a complete child page.
///
/// Writes the catalog last. An interrupted cook is never mounted as a complete asset, and
/// the cooker refuses to overwrite an existing directory.
pub fn bake(
    directory: &Path,
    layout: Layout,
    max_level: u8,
    height: impl Fn(DVec3) -> f64,
    refine: impl Fn(TileKey) -> bool,
) -> io::Result<CookReport> {
    bake_impl(
        directory,
        layout,
        max_level,
        |d| TerrainSurface::bare(height(d) as f32),
        refine,
        false,
    )
}

/// Cook a static surface with co-resident ground and snow. Supply one deterministic
/// physical sample per body-local direction, including on shared edges and ancestor grids.
/// Bounds and LOD errors include the snow displacement.
pub fn bake_surface(
    directory: &Path,
    layout: Layout,
    max_level: u8,
    sample: impl Fn(DVec3) -> TerrainSurface,
    refine: impl Fn(TileKey) -> bool,
) -> io::Result<CookReport> {
    bake_impl(directory, layout, max_level, sample, refine, true)
}

fn bake_impl(
    directory: &Path,
    mut layout: Layout,
    max_level: u8,
    sample: impl Fn(DVec3) -> TerrainSurface,
    refine: impl Fn(TileKey) -> bool,
    snow: bool,
) -> io::Result<CookReport> {
    layout.snow = snow;
    if max_level > TileKey::MAX_LEVEL {
        return Err(invalid(
            "maximum elevation level exceeds the cube-sphere address range",
        ));
    }
    fs::create_dir(directory)?;
    let mut baker = Baker {
        directory,
        layout,
        max_level,
        sample,
        refine,
        manifest: DiskCatalog {
            version: if snow { SURFACE_VERSION } else { VERSION },
            radius: layout.radius(),
            quads: layout.quads(),
            roots_crc: 0,
            tiles: Vec::new(),
        },
        report: CookReport {
            tiles: 0,
            pages: 0,
            height_bytes: 0,
        },
    };
    let mut root_bytes = Vec::with_capacity(layout.page_bytes(6));
    for face in CubeFace::ALL {
        let root = baker.bake_tile(TileKey::root(face))?;
        root_bytes.extend_from_slice(&root.payload);
    }
    baker.write_page(&directory.join(ROOT_FILE), &root_bytes)?;
    baker.manifest.roots_crc = crc32fast::hash(&root_bytes);

    let mut file = BufWriter::new(fs::File::create(directory.join("catalog.json.tmp"))?);
    serde_json::to_writer(&mut file, &baker.manifest).map_err(io::Error::other)?;
    file.flush()?;
    drop(file);
    fs::rename(
        directory.join("catalog.json.tmp"),
        directory.join(CATALOG_FILE),
    )?;
    baker.report.tiles = baker.manifest.tiles.len();
    Ok(baker.report)
}

struct Baker<'a, H, R> {
    directory: &'a Path,
    layout: Layout,
    max_level: u8,
    sample: H,
    refine: R,
    manifest: DiskCatalog,
    report: CookReport,
}

struct BakedTile {
    payload: Vec<u8>,
    positions: Vec<DVec3>,
    bounds: Bounds,
    error: f64,
}

#[derive(Clone, Copy)]
struct Bounds {
    min: DVec3,
    max: DVec3,
}

impl Bounds {
    fn point(p: DVec3) -> Self {
        Self { min: p, max: p }
    }

    fn extend(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    fn sphere(self) -> Option<Sphere> {
        let half = self.max * 0.5 - self.min * 0.5;
        let center = self.max * 0.5 + self.min * 0.5;
        // Preserve containment after serialization and rounding of the center.
        let pad = self.max.abs().max(self.min.abs()).max_element() * (8.0 * f64::EPSILON);
        Sphere::new(center, half.length() + pad)
    }
}

impl<H: Fn(DVec3) -> TerrainSurface, R: Fn(TileKey) -> bool> Baker<'_, H, R> {
    fn bake_tile(&mut self, key: TileKey) -> io::Result<BakedTile> {
        let quads = self.layout.quads();
        let mut payload = vec![0; self.layout.page_bytes(1)];
        let (ground, state) = payload.split_at_mut(self.layout.patch_len() * size_of::<f32>());
        let mut positions = Vec::with_capacity(self.layout.patch_len());
        for y in 0..=quads {
            for x in 0..=quads {
                let dir = key
                    .sample(x, y, quads)
                    .ok_or_else(|| invalid("elevation sampling exceeded the tile grid"))?;
                let surface = (self.sample)(dir);
                if !surface.is_valid(self.layout) {
                    return Err(invalid(format!(
                        "invalid surface at {key:?}, grid ({x}, {y})"
                    )));
                }
                let i = positions.len();
                ground[4 * i..4 * i + 4].copy_from_slice(&surface.ground_m.to_le_bytes());
                if self.layout.snow {
                    let offset = i * size_of::<SnowState>();
                    let snow = surface.snow;
                    for (dst, value) in state[offset..].chunks_exact_mut(4).zip([
                        snow.depth_m,
                        snow.density_kg_m3,
                        snow.grain_radius_m,
                        snow.crust,
                    ]) {
                        dst.copy_from_slice(&value.to_le_bytes());
                    }
                }
                positions.push(surface.position(self.layout, dir));
            }
        }

        let mut bounds = Bounds::point(positions[0]);
        for &position in &positions[1..] {
            bounds.extend(Bounds::point(position));
        }
        let mut error = 0.0f64;
        let mut children_crc = None;
        if key.level() < self.max_level && (self.refine)(key) {
            let children = key
                .children()
                .expect("a tile below the maximum address level has children");
            let mut bytes = Vec::with_capacity(self.layout.page_bytes(4));
            for (slot, child) in children.into_iter().enumerate() {
                let cooked = self.bake_tile(child)?;
                bounds.extend(cooked.bounds);
                // The parent/child triangles share the same diagonal, so the vector
                // difference is affine on each child triangle. Its largest norm is bounded
                // by the maximum at the child vertices. Add the child's own remaining error.
                let edge = mismatch(quads, slot, &positions, &cooked.positions);
                error = error.max(edge + cooked.error);
                bytes.extend_from_slice(&cooked.payload);
            }
            let path = child_path(self.directory, key);
            fs::create_dir_all(path.parent().expect("tile pages have a parent directory"))?;
            self.write_page(&path, &bytes)?;
            children_crc = Some(crc32fast::hash(&bytes));
            error += self.layout.radius() * (16.0 * f64::EPSILON);
        }

        let sphere = bounds
            .sphere()
            .ok_or_else(|| invalid(format!("elevation bounds overflow at {key:?}")))?;
        if !error.is_finite() {
            return Err(invalid(format!("elevation error overflow at {key:?}")));
        }
        self.manifest.tiles.push(DiskTile::new(
            key,
            TileInfo {
                bounds: sphere,
                error_metres: error,
                children_crc,
            },
        ));
        Ok(BakedTile {
            payload,
            positions,
            bounds,
            error,
        })
    }

    fn write_page(&mut self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        fs::write(path, bytes)?;
        self.report.pages += 1;
        self.report.height_bytes += bytes.len() as u64;
        Ok(())
    }
}

fn mismatch(quads: u32, slot: usize, parent: &[DVec3], child: &[DVec3]) -> f64 {
    let origin_x = (slot % 2) as u32 * quads;
    let origin_y = (slot / 2) as u32 * quads;
    let index = |x, y| (y * (quads + 1) + x) as usize;
    let mut error = 0.0f64;
    for y in 0..=quads {
        for x in 0..=quads {
            let gx = origin_x + x;
            let gy = origin_y + y;
            let a = parent[index(gx / 2, gy / 2)];
            let b = parent[index(gx.div_ceil(2), gy.div_ceil(2))];
            let estimate = a * 0.5 + b * 0.5;
            error = error.max((child[index(x, y)] - estimate).length());
        }
    }
    error
}
