use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::{SnowState, TerrainSurface};
use foldhash::{HashMap, HashMapExt};
use glam::DVec3;
use host::Io;
use lod::{CubeFace, Sphere, TileKey};
use serde::{Deserialize, Serialize};

pub(crate) const CATALOG_FILE: &str = "catalog.json";
pub(crate) const ROOT_FILE: &str = "roots.bin";
pub(crate) const VERSION: u32 = 1;
pub(crate) const SURFACE_VERSION: u32 = 2;

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}

/// Uniform patch layout. Heights and the body radius are expressed in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    radius: f64,
    quads: u32,
    pub(crate) snow: bool,
}

impl Layout {
    /// Constructs a layout with a positive finite radius and a power-of-two grid of 2–256
    /// quads per edge. Regular dyadic grids preserve shared samples during refinement.
    pub fn new(radius: f64, quads: u32) -> io::Result<Self> {
        if !radius.is_finite()
            || radius <= 0.0
            || !(2..=256).contains(&quads)
            || !quads.is_power_of_two()
        {
            return Err(invalid(
                "expected a positive finite radius and a power-of-two grid of 2–256 quads",
            ));
        }
        Ok(Self {
            radius,
            quads,
            snow: false,
        })
    }

    /// Reference sea-level radius, in metres.
    pub fn radius(self) -> f64 {
        self.radius
    }

    /// Quads along each tile edge.
    pub fn quads(self) -> u32 {
        self.quads
    }

    /// Total height samples in a row-major patch, including its edges.
    pub fn patch_len(self) -> usize {
        ((self.quads + 1) * (self.quads + 1)) as usize
    }

    /// Whether this asset supplies explicit physical snow state, including bare samples.
    pub fn has_snow_state(self) -> bool {
        self.snow
    }

    pub(crate) fn page_bytes(self, count: usize) -> usize {
        self.patch_len()
            * count
            * (size_of::<f32>() + if self.snow { size_of::<SnowState>() } else { 0 })
    }
}

/// A tile's metadata, available before its height payload arrives.
#[derive(Debug, Clone, Copy)]
pub struct TileInfo {
    /// Encloses the complete subtree in planet-local metres.
    pub bounds: Sphere,
    /// Conservative geometric deviation from the finest cooked piecewise-linear mesh.
    pub error_metres: f64,
    pub(crate) children_crc: Option<u32>,
}

impl TileInfo {
    /// Whether this tile has a child page.
    pub fn has_children(self) -> bool {
        self.children_crc.is_some()
    }
}

/// Borrowed height data for one ready patch.
#[derive(Debug, Clone, Copy)]
pub struct Patch<'a> {
    key: TileKey,
    layout: Layout,
    heights: &'a [f32],
    snow: Option<&'a [SnowState]>,
}

impl<'a> Patch<'a> {
    /// Address of this patch.
    pub fn key(self) -> TileKey {
        self.key
    }

    /// Shared mesh layout for this asset.
    pub fn layout(self) -> Layout {
        self.layout
    }

    /// Bare elevations in metres, row-major, with both endpoints on each axis.
    pub fn heights(self) -> &'a [f32] {
        self.heights
    }

    pub(crate) fn snow_columns(self) -> Option<&'a [SnowState]> {
        self.snow
    }

    /// Ground and snow from the same resident patch, including both grid edges.
    pub fn surface(self, x: u32, y: u32) -> Option<TerrainSurface> {
        if x > self.layout.quads || y > self.layout.quads {
            return None;
        }
        let i = (y * (self.layout.quads + 1) + x) as usize;
        Some(TerrainSurface {
            ground_m: self.heights[i],
            snow: self.snow.map_or(SnowState::BARE, |columns| columns[i]),
        })
    }

    /// Cartesian position including all physical displacement, in body-local metres.
    pub fn position(self, x: u32, y: u32) -> Option<DVec3> {
        let dir = self.key.sample(x, y, self.layout.quads)?;
        Some(self.surface(x, y)?.position(self.layout, dir))
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct DiskCatalog {
    pub(crate) version: u32,
    pub(crate) radius: f64,
    pub(crate) quads: u32,
    pub(crate) roots_crc: u32,
    pub(crate) tiles: Vec<DiskTile>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct DiskTile {
    pub(crate) face: u8,
    pub(crate) level: u8,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) center: [f64; 3],
    pub(crate) radius: f64,
    pub(crate) error_metres: f64,
    pub(crate) children_crc: Option<u32>,
}

impl DiskTile {
    pub(crate) fn new(key: TileKey, info: TileInfo) -> Self {
        let (x, y) = key.xy();
        Self {
            face: key.face() as u8,
            level: key.level(),
            x,
            y,
            center: info.bounds.center().to_array(),
            radius: info.bounds.radius(),
            error_metres: info.error_metres,
            children_crc: info.children_crc,
        }
    }
}

#[derive(Debug)]
struct Catalog {
    layout: Layout,
    metadata: HashMap<TileKey, TileInfo>,
    roots_crc: u32,
}

impl Catalog {
    fn decode(bytes: &[u8]) -> io::Result<Self> {
        let disk: DiskCatalog = serde_json::from_slice(bytes)
            .map_err(|err| invalid(format!("elevation catalog: {err}")))?;
        if !matches!(disk.version, VERSION | SURFACE_VERSION) {
            return Err(invalid(format!(
                "unsupported elevation catalog version {}",
                disk.version
            )));
        }
        let mut layout = Layout::new(disk.radius, disk.quads)?;
        layout.snow = disk.version == SURFACE_VERSION;
        let mut metadata = HashMap::with_capacity(disk.tiles.len());
        for tile in disk.tiles {
            let key = CubeFace::ALL
                .get(usize::from(tile.face))
                .and_then(|&face| TileKey::new(face, tile.level, tile.x, tile.y))
                .ok_or_else(|| invalid("invalid elevation tile address"))?;
            let bounds = Sphere::new(DVec3::from(tile.center), tile.radius)
                .ok_or_else(|| invalid(format!("invalid elevation bounds for {key:?}")))?;
            if !tile.error_metres.is_finite() || tile.error_metres < 0.0 {
                return Err(invalid(format!("invalid elevation error for {key:?}")));
            }
            let info = TileInfo {
                bounds,
                error_metres: tile.error_metres,
                children_crc: tile.children_crc,
            };
            if metadata.insert(key, info).is_some() {
                return Err(invalid(format!("duplicate elevation tile {key:?}")));
            }
        }
        for face in CubeFace::ALL {
            if !metadata.contains_key(&TileKey::root(face)) {
                return Err(invalid(format!("missing elevation root {face:?}")));
            }
        }
        for (&key, &info) in &metadata {
            if let Some(parent) = key.parent()
                && !metadata
                    .get(&parent)
                    .is_some_and(|tile| tile.has_children())
            {
                return Err(invalid(format!(
                    "elevation tile {key:?} has no parent page"
                )));
            }
            if info.has_children()
                && !key.children().is_some_and(|children| {
                    children.iter().all(|child| metadata.contains_key(child))
                })
            {
                return Err(invalid(format!("incomplete elevation page for {key:?}")));
            }
        }
        Ok(Self {
            layout,
            metadata,
            roots_crc: disk.roots_crc,
        })
    }
}

/// One decoded page, with all siblings residing together.
#[derive(Debug)]
pub(crate) struct Page {
    samples: Box<[f32]>,
    snow: Option<Box<[SnowState]>>,
}

impl Page {
    pub(crate) fn decode(
        bytes: Vec<u8>,
        layout: Layout,
        count: usize,
        crc: u32,
    ) -> io::Result<Self> {
        if bytes.len() != layout.page_bytes(count) {
            return Err(invalid(format!(
                "invalid elevation page length {}",
                bytes.len()
            )));
        }
        if crc32fast::hash(&bytes) != crc {
            return Err(invalid("elevation page checksum mismatch"));
        }
        let len = layout.patch_len() * count;
        let mut samples = Vec::with_capacity(len);
        let mut snow = layout.snow.then(|| Vec::with_capacity(len));
        for patch in bytes.chunks_exact(layout.page_bytes(1)) {
            let (ground, state) = patch.split_at(layout.patch_len() * size_of::<f32>());
            let mut words = state
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes(*w));
            for word in ground.as_chunks::<4>().0 {
                let ground_m = f32::from_le_bytes(*word);
                let column = if let Some(columns) = &mut snow {
                    // The checked patch length reserves four words per ground sample.
                    let [depth_m, density_kg_m3, grain_radius_m, crust] =
                        std::array::from_fn(|_| words.next().expect("checked surface page size"));
                    let value = SnowState {
                        depth_m,
                        density_kg_m3,
                        grain_radius_m,
                        crust,
                    };
                    columns.push(value);
                    value
                } else {
                    SnowState::BARE
                };
                if !(TerrainSurface {
                    ground_m,
                    snow: column,
                })
                .is_valid(layout)
                {
                    return Err(invalid("invalid ground or snow in terrain page"));
                }
                samples.push(ground_m);
            }
        }
        Ok(Self {
            samples: samples.into_boxed_slice(),
            snow: snow.map(Vec::into_boxed_slice),
        })
    }

    pub(crate) fn patch(&self, key: TileKey, slot: usize, layout: Layout) -> Patch<'_> {
        let start = slot * layout.patch_len();
        let range = start..start + layout.patch_len();
        Patch {
            key,
            layout,
            heights: &self.samples[range.clone()],
            snow: self.snow.as_ref().map(|columns| &columns[range]),
        }
    }
}

pub(crate) fn child_path(directory: &Path, parent: TileKey) -> PathBuf {
    let (x, y) = parent.xy();
    directory.join(format!(
        "tiles/{}/{}/{x}_{y}.bin",
        parent.face() as u8,
        parent.level()
    ))
}

/// Immutable elevation catalog and its six permanently available coarse patches.
#[derive(Debug)]
pub struct ElevationAsset {
    pub(crate) directory: PathBuf,
    catalog: Catalog,
    pub(crate) root_tiles: [TileKey; 6],
    roots: Page,
}

impl ElevationAsset {
    /// Loads and validates metadata and coarse root samples through host I/O. Call before
    /// attaching the asset to a world. The callback may run inline or on the host's I/O thread.
    pub fn load(
        io: Arc<dyn Io>,
        directory: PathBuf,
        done: impl FnOnce(io::Result<Self>) + Send + 'static,
    ) {
        let catalog_path = directory.join(CATALOG_FILE);
        let root_io = Arc::clone(&io);
        io.read(
            &catalog_path,
            Box::new(move |result| {
                let catalog = match result.and_then(|bytes| Catalog::decode(&bytes)) {
                    Ok(catalog) => catalog,
                    Err(err) => return done(Err(err)),
                };
                root_io.read(
                    &directory.join(ROOT_FILE),
                    Box::new(move |result| {
                        done(result.and_then(|bytes| {
                            let roots = Page::decode(bytes, catalog.layout, 6, catalog.roots_crc)?;
                            Ok(Self {
                                directory,
                                catalog,
                                root_tiles: CubeFace::ALL.map(TileKey::root),
                                roots,
                            })
                        }));
                    }),
                );
            }),
        );
    }

    /// Geometry and sample layout shared by the whole asset.
    pub fn layout(&self) -> Layout {
        self.catalog.layout
    }

    // Every ancestor sample also occurs on a leaf of the nested grid. Leaf
    // spheres give a tighter conservative storage range than the six roots.
    pub(crate) fn fits_cube(&self, extent: f64) -> bool {
        self.catalog.metadata.values().all(|tile| {
            tile.has_children()
                || tile.bounds.center().abs().max_element() + tile.bounds.radius() < extent
        })
    }

    /// The six permanently available root addresses.
    pub fn roots(&self) -> &[TileKey; 6] {
        &self.root_tiles
    }

    /// Static metadata for this tile, whether or not its heights are resident.
    pub fn info(&self, key: TileKey) -> Option<TileInfo> {
        self.catalog.metadata.get(&key).copied()
    }

    /// Height samples for one of the permanent coarse patches.
    pub fn root(&self, face: CubeFace) -> Patch<'_> {
        self.roots
            .patch(TileKey::root(face), face as usize, self.layout())
    }

    /// Number of tiles described by this catalog, including roots.
    pub fn tile_count(&self) -> usize {
        self.catalog.metadata.len()
    }

    /// Altitude above the body radius of the finest stored surface (ground plus snow) along
    /// `direction`, interpolated on the same two triangles per quad the mesh draws. Reads each
    /// page on the way down through `io` and waits for it, so call it from setup code, not
    /// from a frame. Used to place a camera at a height above the ground.
    pub fn surface_altitude(&self, io: &dyn Io, direction: DVec3) -> io::Result<f64> {
        let d = direction.normalize();
        if !d.is_finite() {
            return Err(invalid("surface altitude needs a finite direction"));
        }
        // Invert `CubeFace::direction`: pick the face whose normal is nearest, then undo the
        // tangent warp on each axis.
        let (face, u, v) = CubeFace::ALL
            .into_iter()
            .map(|face| {
                let n = face.direction(0.0, 0.0);
                let (a, b) = (face.direction(1.0, 0.0) - n * 2f64.sqrt().recip(), face.direction(0.0, 1.0) - n * 2f64.sqrt().recip());
                (face, n, a.normalize(), b.normalize())
            })
            .max_by(|x, y| d.dot(x.1).total_cmp(&d.dot(y.1)))
            .map(|(face, n, axis_u, axis_v)| {
                let along = d.dot(n);
                let unwarp = |t: f64| (t / along).atan() / std::f64::consts::FRAC_PI_4;
                (face, unwarp(d.dot(axis_u)), unwarp(d.dot(axis_v)))
            })
            .expect("six faces");
        let layout = self.layout();
        let mut key = TileKey::root(face);
        let mut page: Option<Page> = None;
        loop {
            let Some(info) = self.info(key) else {
                return Err(invalid(format!("missing tile {key:?}")));
            };
            let Some(crc) = info.children_crc else { break };
            let level = key.level() + 1;
            let cells = f64::from(1u32 << level);
            let cell = |t: f64| (((t + 1.0) * 0.5 * cells).floor() as u32).min((1u32 << level) - 1);
            let child = TileKey::new(face, level, cell(u), cell(v))
                .ok_or_else(|| invalid("surface altitude descended past the tile range"))?;
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            io.read(&child_path(&self.directory, key), Box::new(move |bytes| {
                let _ = tx.send(bytes);
            }));
            let bytes = rx.recv().map_err(|_| invalid("terrain page read was dropped"))??;
            page = Some(Page::decode(bytes, layout, 4, crc)?);
            key = child;
        }
        let patch = match &page {
            Some(page) => {
                let (x, y) = key.xy();
                page.patch(key, (x % 2 + 2 * (y % 2)) as usize, layout)
            }
            None => self.root(face),
        };
        let quads = layout.quads();
        let scale = f64::from(quads) * f64::from(1u32 << key.level());
        let (tx, ty) = key.xy();
        let gx = ((u + 1.0) * 0.5 * scale - f64::from(tx * quads)).clamp(0.0, f64::from(quads));
        let gy = ((v + 1.0) * 0.5 * scale - f64::from(ty * quads)).clamp(0.0, f64::from(quads));
        let (x0, y0) = ((gx.floor() as u32).min(quads - 1), (gy.floor() as u32).min(quads - 1));
        let (fx, fy) = (gx - f64::from(x0), gy - f64::from(y0));
        let corner = |x: u32, y: u32| -> io::Result<f64> {
            patch.position(x, y).map(DVec3::length).ok_or_else(|| invalid("surface sample outside the patch"))
        };
        // Same diamond triangulation as `stitch::emit_triangles`: quads with even x + y split
        // along (0,0)-(1,1), odd ones along (1,0)-(0,1).
        let (r00, r10, r01, r11) = (corner(x0, y0)?, corner(x0 + 1, y0)?, corner(x0, y0 + 1)?, corner(x0 + 1, y0 + 1)?);
        let radius = if (x0 + y0) & 1 == 0 {
            if fx >= fy {
                r00 + (r10 - r00) * (fx - fy) + (r11 - r00) * fy
            } else {
                r00 + (r01 - r00) * (fy - fx) + (r11 - r00) * fx
            }
        } else if fx + fy <= 1.0 {
            r00 + (r10 - r00) * fx + (r01 - r00) * fy
        } else {
            r11 + (r01 - r11) * (1.0 - fx) + (r10 - r11) * (1.0 - fy)
        };
        Ok(radius - layout.radius())
    }
}
