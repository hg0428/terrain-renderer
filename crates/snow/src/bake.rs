//! Baking simulated connected-grid snow into the shared terrain surface format.
//!
//! The transport simulation is complete before this module is involved. Inside the connected crop,
//! sampling is a pure lookup: every cube-sphere direction maps through the grid's metric projection
//! to one bilinear physical state, independent of which face, tile or level requested it. Because a
//! finite regional snow field has no lower-resolution planetary snow field to blend into yet, the
//! bake optionally applies an explicit smooth snow-to-bare compositing feather at the crop edge.
//! That feather is asset assembly, not a simulation process, and its width is recorded in the bake
//! report.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, PI, SQRT_2};
use std::io;
use std::path::{Path, PathBuf};

use lod::{CubeFace, Edge, TileKey};
use serde::{Deserialize, Serialize};
use terrain::heightmap::Heightmap;
use terrain::regional::RegionalHeightmap;
use terrain::{ElevationAsset, Layout, SnowState, TerrainSurface, cook};

use crate::coarse::CoarseSnow;
use crate::grid::{GeoCrop, GeoProjection};
use crate::state::SnowGrid;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Inputs and refinement policy for a surface cook.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnowBakeOptions {
    /// Base equirectangular planetary elevation PNG. `None` uses the terrain crate's deterministic
    /// synthetic planet, which is useful only for tests.
    pub base_heightmap: Option<PathBuf>,
    /// Regional elevation rasters composited exactly as in the terrain cooker, lowest priority
    /// first and highest priority last.
    pub regional_inputs: Vec<PathBuf>,
    /// Optional per-region refinement level matching `regional_inputs`. Missing entries use `region_level`.
    #[serde(default)]
    pub regional_levels: Vec<u8>,
    /// Planet radius in metres.
    pub radius_m: f64,
    /// Quads per cooked patch edge; must match the runtime asset layout expectations.
    pub quads: u32,
    /// Minimum whole-planet refinement level.
    pub base_level: u8,
    /// Level reached inside the regional elevation inputs.
    pub region_level: u8,
    /// Level reached inside the snow simulation crop.
    pub detail_level: u8,
    /// Regional feather width in metres, matching the terrain cooker semantics.
    pub blend_width_m: f64,
    /// Conservative angular margin around the snow crop in degrees.
    pub detail_margin_deg: f64,
    /// Width of the smooth snow-to-bare transition at the connected simulation crop boundary,
    /// metres. This is an asset-compositing feather, not a physical process inside the simulation:
    /// the central crop remains exact, while finite regional snow does not end in a vertical wall
    /// where the connected transport domain stops. Zero disables the feather.
    pub snow_edge_blend_width_m: f64,
    /// Coarse cook output directory (snow sequence C). Outside the fine grid the bake samples it,
    /// and the fine grid's edge feather blends into it instead of to bare ground.
    #[serde(default)]
    pub coarse_snow: Option<PathBuf>,
    /// Maximum number of detail tiles semantically audited against the pure direction callback.
    /// Shared-edge pairs adjacent to those tiles are audited as well. Zero disables the deep audit;
    /// catalog/root mounting validation still runs.
    pub semantic_audit_tiles: usize,
}

/// Summary of a completed snow surface bake.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnowBakeReport {
    /// Tiles in the cooked catalog.
    pub tiles: usize,
    /// Root/detail files written.
    pub pages: usize,
    /// Ground plus snow payload bytes.
    pub payload_bytes: u64,
    /// Maximum cook level.
    pub max_level: u8,
    /// Quads per patch.
    pub quads: u32,
    /// Maximum absolute difference between the simulation grid ground and the composited planetary
    /// ground at cell centres, in metres.
    pub ground_max_abs_difference_m: f64,
    /// RMS ground difference at cell centres, in metres.
    pub ground_rms_difference_m: f64,
    /// Whether the written catalog and root page were re-mounted through the terrain asset validator.
    pub mount_validated: bool,
    /// Deep representative audit of detail-page payload ordering, checksums, snow presence and
    /// shared-edge continuity.
    pub detail_audit: DetailAuditReport,
    /// Effective compositing/refinement options used for this bake.
    pub options: SnowBakeOptions,
    /// Maximum snow depth sampled exactly on the connected-crop boundary after edge compositing.
    /// A nonzero large value here warns that finite-domain snow ends as a visible wall.
    pub max_boundary_snow_depth_m: f64,
    /// Cooked against baked snow cover over the coarse cook's domain, by elevation band.
    #[serde(default)]
    pub coarse_cover: Vec<CoverBand>,
}

/// One elevation band of the coarse cover check: the cook's mean covered fraction against the
/// share of regenerated vertices that carry snow, on a regular lattice of baked points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverBand {
    /// Lower edge of the band, metres.
    pub elevation_m: f64,
    /// Lattice points in the band.
    pub points: usize,
    /// Mean of the cook's covered fraction at those points.
    pub cooked_covered: f64,
    /// Share of points the bake gives any snow.
    pub baked_covered: f64,
    /// Share of points with at least 8 cm of snow (the explorer's pocket depth reads deeper
    /// snow as full cover).
    pub baked_covered_8cm: f64,
}

/// Measurements from the post-write detail-page audit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetailAuditReport {
    /// Maximum-level tiles overlapping the detail crop.
    pub detail_tiles_in_crop: usize,
    /// Tiles whose every sample was compared bitwise with a fresh deterministic-callback sample.
    pub semantic_tiles_audited: usize,
    /// Sibling pages read and checksum-validated for the audited tiles.
    pub pages_checked: usize,
    /// Samples in audited tiles with positive snow depth.
    pub snowy_samples: usize,
    /// Exact callback/payload mismatches. Nonzero values fail the bake.
    pub exact_sample_mismatches: usize,
    /// Same-face east/west shared-edge tile pairs compared.
    pub east_edge_pairs: usize,
    /// Same-face north/south shared-edge tile pairs compared.
    pub north_edge_pairs: usize,
    /// Cross-face shared-edge tile pairs compared. These are zero for the canonical Rosengarten
    /// crop because it lies inside one cube face, but the audit supports general crops.
    pub cross_face_edge_pairs: usize,
    /// Total unique same-level shared-edge pairs compared.
    pub total_edge_pairs: usize,
    /// Maximum absolute ground difference across audited shared edges, metres.
    pub max_shared_edge_ground_difference_m: f64,
    /// Maximum absolute snow-depth difference across audited shared edges, metres.
    pub max_shared_edge_depth_difference_m: f64,
}

/// Bakes one immutable snow grid through `terrain::cook::bake_surface`.
#[allow(clippy::needless_borrows_for_generic_args)]
pub fn bake_snow_surface(
    snow: &SnowGrid,
    output: &Path,
    options: &SnowBakeOptions,
) -> io::Result<SnowBakeReport> {
    let Some(frame) = snow.terrain().geo() else {
        return Err(invalid(
            "snow baking requires a georeferenced simulation grid",
        ));
    };
    if !options.radius_m.is_finite()
        || options.radius_m <= 0.0
        || !options.blend_width_m.is_finite()
        || options.blend_width_m <= 0.0
        || !options.snow_edge_blend_width_m.is_finite()
        || options.snow_edge_blend_width_m < 0.0
        || options.detail_margin_deg < 0.0
    {
        return Err(invalid(
            "invalid snow bake radius, blend width or detail margin",
        ));
    }
    if options.regional_levels.len() > options.regional_inputs.len() {
        return Err(invalid(
            "regional refinement levels without corresponding regional inputs",
        ));
    }
    if [
        options.base_level,
        options.region_level,
        options.detail_level,
    ]
    .into_iter()
    .chain(options.regional_levels.iter().copied())
    .any(|level| level > TileKey::MAX_LEVEL)
    {
        return Err(invalid(format!(
            "snow bake refinement level exceeds {}",
            TileKey::MAX_LEVEL
        )));
    }
    let heightmap = if let Some(path) = &options.base_heightmap {
        Heightmap::load(path).map_err(io::Error::other)?
    } else {
        Heightmap::synthetic(2048)
    };
    let mut regions = Vec::new();
    for path in &options.regional_inputs {
        regions.push(RegionalHeightmap::load(path)?);
    }
    let layout = Layout::new(options.radius_m, options.quads)?;
    let max_level = options
        .base_level
        .max(options.region_level)
        .max(options.detail_level)
        .max(options.regional_levels.iter().copied().max().unwrap_or(0));
    let detail_crop = frame.crop.expanded(options.detail_margin_deg);

    let ground_at = |direction: glam::DVec3| {
        regions
            .iter()
            .fold(heightmap.sample(direction), |base, region| {
                region.composite(direction, base, options.radius_m, options.blend_width_m)
            })
    };
    let comparison = compare_ground(snow, &ground_at);
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let coarse = match &options.coarse_snow {
        Some(path) => Some(CoarseSnow::load(path)?),
        None => None,
    };
    // The coarse cook regenerates each vertex from its own ground slope, measured on the same
    // composite ground the bake writes. The slope scale is the cook's, or the pixel of the finest
    // raster with survey data at the vertex when that is coarser: a centred difference cannot
    // resolve slopes below the raster's pixel, so that share of the variance stays in the noise.
    let region_pixels: Vec<f64> = regions
        .iter()
        .map(|r| r.pixel_degrees()[1].to_radians() * options.radius_m)
        .collect();
    let coarse_at = |direction: glam::DVec3| match &coarse {
        Some(c) => {
            let (lon, lat) = GeoProjection::lon_lat(direction);
            if !c.contains(lon, lat) {
                return SnowState::BARE;
            }
            let pixel = regions
                .iter()
                .zip(&region_pixels)
                .filter(|(r, _)| r.survey_height_lon_lat(lon, lat).is_some())
                .map(|(_, &p)| p)
                .fold(f64::INFINITY, f64::min);
            let h = c.regeneration.slope_scale_m.max(if pixel.is_finite() { pixel } else { c.regeneration.cell_m });
            let dlat = (h / options.radius_m).to_degrees();
            let dlon = dlat / lat.to_radians().cos().max(1e-6);
            let z = |lo: f64, la: f64| ground_at(GeoProjection::direction(lo, la));
            let gx = (z(lon + dlon, lat) - z(lon - dlon, lat)) / (2.0 * h);
            let gy = (z(lon, lat + dlat) - z(lon, lat - dlat)) / (2.0 * h);
            c.sample_at(lon, lat, [gx, gy], h, direction * options.radius_m)
        }
        None => SnowState::BARE,
    };
    let feather_seed = coarse.as_ref().map_or(0, |c| c.regeneration.seed) ^ 0xfea7;
    let surface_at = |direction: glam::DVec3| TerrainSurface {
        ground_m: ground_at(direction) as f32,
        snow: composite_snow_at_direction(
            snow,
            direction,
            options.snow_edge_blend_width_m,
            coarse_at(direction),
            (feather_seed, options.radius_m),
        ),
    };
    let report = cook::bake_surface(output, layout, max_level, &surface_at, |key| {
        key.level() < options.base_level
            || regions.iter().enumerate().any(|(i, region)| {
                let target = options
                    .regional_levels
                    .get(i)
                    .copied()
                    .unwrap_or(options.region_level);
                key.level() < target && region.intersects(key)
            })
            || (key.level() < options.detail_level && tile_intersects_crop(key, detail_crop))
    })?;
    if !options.regional_inputs.is_empty() {
        let sources: Vec<_> = regions.iter().map(RegionalHeightmap::source).collect();
        std::fs::write(
            output.join("regional-sources.json"),
            serde_json::to_vec_pretty(&sources).map_err(io::Error::other)?,
        )?;
    }
    let detail_audit = audit_detail_pages(
        snow,
        output,
        layout,
        max_level,
        detail_crop,
        options.semantic_audit_tiles,
        &surface_at,
    )?;
    validate_mountable(output)?;
    let max_boundary_snow_depth_m = measure_boundary_snow_depth(snow, &surface_at, &coarse_at);
    let coarse_cover = match &coarse {
        Some(c) => coarse_cover_check(c, &regions, &ground_at, &coarse_at),
        None => Vec::new(),
    };
    Ok(SnowBakeReport {
        tiles: report.tiles,
        pages: report.pages,
        payload_bytes: report.height_bytes,
        max_level,
        quads: options.quads,
        ground_max_abs_difference_m: comparison.0,
        ground_rms_difference_m: comparison.1,
        mount_validated: true,
        detail_audit,
        options: options.clone(),
        max_boundary_snow_depth_m,
        coarse_cover,
    })
}

/// Cooked against baked cover on a 400 × 400 lattice over the part of the coarse domain the
/// first regional raster covers, in 250 m bands. With presence decided per vertex, the baked
/// share should follow the cooked mean; area-mean depth would put it near 1 wherever snow lies.
fn coarse_cover_check(
    coarse: &CoarseSnow,
    regions: &[RegionalHeightmap],
    ground_at: &impl Fn(glam::DVec3) -> f64,
    coarse_at: &impl Fn(glam::DVec3) -> SnowState,
) -> Vec<CoverBand> {
    const N: usize = 400;
    const BAND_M: f64 = 250.0;
    let g = &coarse.grid;
    let (mut west, mut south) = (g.west, g.south);
    let (mut east, mut north) =
        (g.west + g.step_lon * g.width as f64, g.south + g.step_lat * g.height as f64);
    if let Some(r) = regions.first() {
        let [w, s, e, n] = r.bounds_degrees();
        (west, south, east, north) = (west.max(w), south.max(s), east.min(e), north.min(n));
    }
    let mut bands: std::collections::BTreeMap<i64, [f64; 4]> = Default::default();
    for j in 0..N {
        for i in 0..N {
            let lon = west + (east - west) * (i as f64 + 0.5) / N as f64;
            let lat = south + (north - south) * (j as f64 + 0.5) / N as f64;
            let direction = GeoProjection::direction(lon, lat);
            let z = ground_at(direction);
            let snow = coarse_at(direction);
            let b = bands.entry((z / BAND_M).floor() as i64).or_default();
            b[0] += 1.0;
            b[1] += coarse.covered_at(lon, lat);
            b[2] += f64::from(u8::from(snow.depth_m > 0.0));
            b[3] += f64::from(u8::from(snow.depth_m >= 0.08));
        }
    }
    bands
        .into_iter()
        .filter(|(_, b)| b[0] >= 50.0)
        .map(|(k, b)| CoverBand {
            elevation_m: k as f64 * BAND_M,
            points: b[0] as usize,
            cooked_covered: b[1] / b[0],
            baked_covered: b[2] / b[0],
            baked_covered_8cm: b[3] / b[0],
        })
        .collect()
}

#[derive(Deserialize)]
struct AuditCatalog {
    tiles: Vec<AuditTile>,
}

#[derive(Deserialize)]
struct AuditTile {
    face: u8,
    level: u8,
    x: u32,
    y: u32,
    children_crc: Option<u32>,
}

fn audit_detail_pages(
    snow_grid: &SnowGrid,
    output: &Path,
    layout: Layout,
    max_level: u8,
    detail_crop: GeoCrop,
    semantic_limit: usize,
    surface_at: &impl Fn(glam::DVec3) -> TerrainSurface,
) -> io::Result<DetailAuditReport> {
    let catalog: AuditCatalog =
        serde_json::from_slice(&std::fs::read(output.join("catalog.json"))?)
            .map_err(io::Error::other)?;
    let mut entries = BTreeMap::new();
    let mut child_crc = BTreeMap::new();
    for tile in catalog.tiles {
        let face = *CubeFace::ALL
            .get(usize::from(tile.face))
            .ok_or_else(|| invalid("audit catalog contains an invalid cube face"))?;
        let key = TileKey::new(face, tile.level, tile.x, tile.y)
            .ok_or_else(|| invalid("audit catalog contains an invalid tile key"))?;
        child_crc.insert(key, tile.children_crc);
        entries.insert(key, tile.level);
    }
    let leaf_keys = entries
        .keys()
        .copied()
        .filter(|key| key.level() == max_level)
        .collect::<Vec<_>>();
    let leaf_set = leaf_keys.iter().copied().collect::<BTreeSet<_>>();
    let crop_keys = leaf_keys
        .iter()
        .copied()
        .filter(|key| tile_intersects_crop(*key, detail_crop))
        .collect::<Vec<_>>();
    if crop_keys.is_empty() {
        return Err(invalid(
            "snow detail crop produced no maximum-level cooked tiles",
        ));
    }

    let mut audit_keys = BTreeSet::new();
    let mut semantic_keys = BTreeSet::new();
    let semantic_count = crop_keys.len().min(semantic_limit.max(1));
    if semantic_limit > 0 {
        for slot in 0..semantic_count {
            let index = if semantic_count == 1 {
                crop_keys.len() / 2
            } else {
                slot * (crop_keys.len() - 1) / (semantic_count - 1)
            };
            semantic_keys.insert(crop_keys[index]);
        }
    }
    audit_keys.extend(semantic_keys.iter().copied());

    // Edge continuity is cheap compared with writing the asset and is central to the contract:
    // a physical surface must not acquire seams merely because the cooker partitioned it. Audit
    // every unique same-level leaf adjacency touching the crop, including neighbours just outside
    // the conservative overlap test. `TileKey::neighbour` owns the cube-face axis permutation and
    // guarantees that samples along the two shared edges are in the same order.
    let mut adjacency_roles = BTreeMap::new();
    let mut east_pair_count = 0usize;
    let mut north_pair_count = 0usize;
    let mut cross_face_pair_count = 0usize;
    for &key in &crop_keys {
        for edge in Edge::ALL {
            let (neighbour, neighbour_edge) = key.neighbor(edge);
            if !leaf_set.contains(&neighbour) {
                continue;
            }
            let undirected = if key <= neighbour {
                (key, neighbour)
            } else {
                (neighbour, key)
            };
            if adjacency_roles
                .insert(undirected, (key, edge, neighbour, neighbour_edge))
                .is_none()
            {
                audit_keys.insert(key);
                audit_keys.insert(neighbour);
                match edge {
                    Edge::MinU | Edge::MaxU => east_pair_count += 1,
                    Edge::MinV | Edge::MaxV => north_pair_count += 1,
                }
                if key.face() != neighbour.face() {
                    cross_face_pair_count += 1;
                }
            }
        }
    }
    let edge_pairs = adjacency_roles.into_values().collect::<Vec<_>>();

    // Read each needed sibling page once and validate both its length and catalog checksum. This
    // exercises the same byte layout and CRC contract that streaming elevation validates later.
    let mut pages = BTreeMap::new();
    for &key in &audit_keys {
        let Some(parent) = key.parent() else { continue };
        if pages.contains_key(&parent) {
            continue;
        }
        let (px, py) = parent.xy();
        let path = output.join(format!(
            "tiles/{}/{}/{}_{}.bin",
            parent.face() as u8,
            parent.level(),
            px,
            py
        ));
        let bytes = std::fs::read(&path)?;
        if bytes.len() != audit_page_bytes(layout, 4) {
            return Err(invalid(format!(
                "detail page {} has {} bytes, expected {}",
                path.display(),
                bytes.len(),
                audit_page_bytes(layout, 4)
            )));
        }
        let expected_crc = child_crc
            .get(&parent)
            .and_then(|crc| *crc)
            .ok_or_else(|| invalid(format!("catalog has no child checksum for {parent:?}")))?;
        if crc32fast::hash(&bytes) != expected_crc {
            return Err(invalid(format!(
                "detail page checksum mismatch for {parent:?}"
            )));
        }
        pages.insert(parent, bytes);
    }

    let mut decoded = BTreeMap::new();
    for &key in &audit_keys {
        let Some(parent) = key.parent() else { continue };
        let page = pages
            .get(&parent)
            .ok_or_else(|| invalid(format!("missing audited parent page for {key:?}")))?;
        decoded.insert(key, decode_audit_tile(page, key, layout)?);
    }

    let quads = layout.quads();
    let mut exact_mismatches = 0usize;
    let mut first_mismatch = None;
    let mut snowy_samples = 0usize;
    for (&key, (ground, snow)) in &decoded {
        if !semantic_keys.contains(&key) {
            continue;
        }
        for y in 0..=quads {
            for x in 0..=quads {
                let sample_index = (y * (quads + 1) + x) as usize;
                let direction = key
                    .sample(x, y, quads)
                    .ok_or_else(|| invalid("audit sample outside tile grid"))?;
                let expected = surface_at(direction);
                let actual = TerrainSurface {
                    ground_m: ground[sample_index],
                    snow: snow[sample_index],
                };
                snowy_samples += usize::from(actual.snow.depth_m > 0.0);
                if actual != expected {
                    exact_mismatches += 1;
                    if first_mismatch.is_none() {
                        first_mismatch = Some(format!(
                            "{key:?} grid ({x}, {y}): payload {actual:?}, callback {expected:?}"
                        ));
                    }
                }
            }
        }
    }
    if exact_mismatches != 0 {
        return Err(invalid(format!(
            "detail payload differs from deterministic bake callback at {exact_mismatches} samples; first {}",
            first_mismatch.unwrap_or_else(|| "unknown".into())
        )));
    }

    let mut max_edge_ground = 0.0f64;
    let mut max_edge_depth = 0.0f64;
    for &(a, edge_a, b, edge_b) in &edge_pairs {
        let (ground_a, snow_a) = &decoded[&a];
        let (ground_b, snow_b) = &decoded[&b];
        for along in 0..=quads {
            let ia = edge_sample_index(edge_a, along, quads);
            let ib = edge_sample_index(edge_b, along, quads);
            max_edge_ground =
                max_edge_ground.max((f64::from(ground_a[ia]) - f64::from(ground_b[ib])).abs());
            max_edge_depth = max_edge_depth
                .max((f64::from(snow_a[ia].depth_m) - f64::from(snow_b[ib].depth_m)).abs());
        }
    }
    if !max_edge_ground.is_finite()
        || !max_edge_depth.is_finite()
        || max_edge_ground > 0.001
        || max_edge_depth > 0.001
    {
        return Err(invalid(format!(
            "shared-edge discontinuity: ground {max_edge_ground} m, snow depth {max_edge_depth} m"
        )));
    }
    // A tiny crop can legitimately fall between samples of a very coarse test bake. Once leaf
    // spacing is finer than a quarter of the connected crop, though, a complete absence of snow
    // in the audited crop tiles means the detail payload did not carry the simulated surface.
    let leaf_width_m = layout.radius() * FRAC_PI_2 / f64::from(1u32 << max_level);
    let crop_width_m = (snow_grid.terrain().x1() - snow_grid.terrain().x0())
        .min(snow_grid.terrain().y1() - snow_grid.terrain().y0());
    if snowy_samples == 0 && leaf_width_m < crop_width_m * 0.25 {
        return Err(invalid(format!(
            "audited detail tiles contain no positive snow depth despite {leaf_width_m:.1} m leaves over a {crop_width_m:.1} m crop"
        )));
    }

    Ok(DetailAuditReport {
        detail_tiles_in_crop: crop_keys.len(),
        semantic_tiles_audited: if semantic_limit > 0 {
            semantic_count
        } else {
            0
        },
        pages_checked: pages.len(),
        snowy_samples,
        exact_sample_mismatches: exact_mismatches,
        east_edge_pairs: east_pair_count,
        north_edge_pairs: north_pair_count,
        cross_face_edge_pairs: cross_face_pair_count,
        total_edge_pairs: edge_pairs.len(),
        max_shared_edge_ground_difference_m: max_edge_ground,
        max_shared_edge_depth_difference_m: max_edge_depth,
    })
}

fn edge_sample_index(edge: Edge, along: u32, quads: u32) -> usize {
    let stride = quads + 1;
    let (x, y) = match edge {
        Edge::MinU => (0, along),
        Edge::MaxU => (quads, along),
        Edge::MinV => (along, 0),
        Edge::MaxV => (along, quads),
    };
    (y * stride + x) as usize
}

fn audit_page_bytes(layout: Layout, count: usize) -> usize {
    layout.patch_len() * count * (size_of::<f32>() + size_of::<SnowState>())
}

fn decode_audit_tile(
    page: &[u8],
    key: TileKey,
    layout: Layout,
) -> io::Result<(Vec<f32>, Vec<SnowState>)> {
    let patch_len = layout.patch_len();
    let ground_bytes = patch_len * size_of::<f32>();
    let snow_bytes = patch_len * size_of::<SnowState>();
    let tile_bytes = ground_bytes + snow_bytes;
    let (x, y) = key.xy();
    let slot = (x % 2 + 2 * (y % 2)) as usize;
    let start = slot * tile_bytes;
    let patch = page
        .get(start..start + tile_bytes)
        .ok_or_else(|| invalid("audited tile range outside detail page"))?;
    let (ground_bytes, snow_bytes) = patch.split_at(ground_bytes);
    let ground = ground_bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().expect("checked ground word")))
        .collect::<Vec<_>>();
    let snow = snow_bytes
        .chunks_exact(16)
        .map(|words| SnowState {
            depth_m: f32::from_le_bytes(words[0..4].try_into().expect("checked depth word")),
            density_kg_m3: f32::from_le_bytes(
                words[4..8].try_into().expect("checked density word"),
            ),
            grain_radius_m: f32::from_le_bytes(
                words[8..12].try_into().expect("checked grain word"),
            ),
            crust: f32::from_le_bytes(words[12..16].try_into().expect("checked crust word")),
        })
        .collect::<Vec<_>>();
    if ground.len() != patch_len || snow.len() != patch_len {
        return Err(invalid("audited tile payload length mismatch"));
    }
    Ok((ground, snow))
}

fn validate_mountable(output: &Path) -> io::Result<()> {
    let (sender, receiver) = std::sync::mpsc::channel();
    ElevationAsset::load(
        std::sync::Arc::new(host::StdIo),
        output.to_path_buf(),
        move |result| {
            let _ = sender.send(result);
        },
    );
    let asset = receiver
        .recv()
        .map_err(|_| invalid("terrain asset validation channel closed"))??;
    if !asset.layout().has_snow_state() {
        return Err(invalid("mounted terrain asset does not expose snow state"));
    }
    Ok(())
}

/// Measures the post-compositing snow depth exactly on the finite simulation-crop boundary.
/// Dense deterministic samples avoid relying on whether cooked tile vertices happen to land on the
/// crop edge. Floating-point projection roundoff can create minute nonzero values; those are fine,
/// while decimetre-scale values indicate a visible boundary wall.
/// With a coarse cook under the fine grid, the measured value is the step between the composite
/// and the coarse snow it blends into.
fn measure_boundary_snow_depth(
    snow: &SnowGrid,
    surface_at: &impl Fn(glam::DVec3) -> TerrainSurface,
    coarse_at: &impl Fn(glam::DVec3) -> SnowState,
) -> f64 {
    let terrain = snow.terrain();
    let step = (terrain.dx().min(terrain.dy()) * 0.25).max(0.25);
    let mut maximum = 0.0f64;
    let mut sample = |x: f64, y: f64| {
        if let Some(direction) = terrain.direction_at(x, y) {
            let step = surface_at(direction).snow.depth_m - coarse_at(direction).depth_m;
            maximum = maximum.max(f64::from(step.abs()));
        }
    };
    let mut x = terrain.x0();
    while x <= terrain.x1() {
        sample(x, terrain.y0());
        sample(x, terrain.y1());
        x += step;
    }
    sample(terrain.x1(), terrain.y0());
    sample(terrain.x1(), terrain.y1());
    let mut y = terrain.y0();
    while y <= terrain.y1() {
        sample(terrain.x0(), y);
        sample(terrain.x1(), y);
        y += step;
    }
    sample(terrain.x0(), terrain.y1());
    sample(terrain.x1(), terrain.y1());
    maximum
}

/// Fine snow inside the fine grid, feathered into `outside` (the coarse cook's snow, or bare)
/// toward the grid edge; `outside` beyond it. Each point takes one side whole, never a depth
/// mix: the explorer reads any depth above its pocket depth as full cover, so mixed depths turn
/// bare fine rock white. The side is chosen by comparing the smoothstep weight with a uniform
/// body-fixed noise field whose lattice is a tenth of the feather width, so the share of fine
/// snow follows the weight. `noise` is (seed, body radius in metres).
fn composite_snow_at_direction(
    snow: &SnowGrid,
    direction: glam::DVec3,
    blend_width_m: f64,
    outside: SnowState,
    noise: (u64, f64),
) -> SnowState {
    let terrain = snow.terrain();
    let Some((x, y)) = terrain.project_direction(direction) else {
        return outside;
    };
    if !terrain.contains(x, y) {
        return outside;
    }
    let fine = snow.sample(x, y);
    let t = if blend_width_m == 0.0 {
        1.0
    } else {
        let inside = (x - terrain.x0())
            .min(terrain.x1() - x)
            .min(y - terrain.y0())
            .min(terrain.y1() - y)
            .max(0.0);
        let t = (inside / blend_width_m).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    if t >= 1.0 {
        return fine;
    }
    if t <= 0.0 {
        return outside;
    }
    let z = crate::coarse::body_noise(noise.0, direction * noise.1, blend_width_m / 10.0);
    let u = 0.5 * crate::coarse::cook::erfc(-z / std::f64::consts::SQRT_2);
    if u < t { fine } else { outside }
}

fn compare_ground(snow: &SnowGrid, ground_at: &impl Fn(glam::DVec3) -> f64) -> (f64, f64) {
    let mut maximum = 0.0f64;
    let mut sumsq = 0.0;
    let mut count = 0usize;
    for y in 0..snow.terrain().height() {
        for x in 0..snow.terrain().width() {
            let index = snow.terrain().index(x, y);
            let (px, py) = snow.terrain().cell_position(x, y);
            let Some(direction) = snow.terrain().direction_at(px, py) else {
                continue;
            };
            let error = f64::from(snow.terrain().height_at_index(index)) - ground_at(direction);
            maximum = maximum.max(error.abs());
            sumsq += error * error;
            count += 1;
        }
    }
    (
        maximum,
        if count > 0 {
            (sumsq / count as f64).sqrt()
        } else {
            0.0
        },
    )
}

/// Conservative longitude/latitude overlap test matching `terrain::regional` semantics.
fn tile_intersects_crop(key: TileKey, crop: GeoCrop) -> bool {
    let west = crop.west.to_radians();
    let south = crop.south.to_radians();
    let east = crop.east.to_radians();
    let north = crop.north.to_radians();
    let center = key
        .sample(1, 1, 2)
        .expect("tile center fits the sample grid");
    let (lon_deg, lat_deg) = GeoProjection::lon_lat(center);
    let lon = lon_deg.to_radians();
    let lat = lat_deg.to_radians();
    let angle = (FRAC_PI_2 * SQRT_2 / f64::from(1u32 << key.level())).min(PI);
    let azimuth = if (west..=east).contains(&lon) {
        1.0
    } else {
        (lon - west).cos().max((lon - east).cos())
    };
    let (sin_lat, cos_lat) = lat.sin_cos();
    let b = cos_lat * azimuth;
    let dot = |phi: f64| sin_lat * phi.sin() + b * phi.cos();
    let best = dot(south)
        .max(dot(north))
        .max(dot(sin_lat.atan2(b).clamp(south, north)));
    best + 8.0 * f64::EPSILON >= angle.cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_edge_blend_is_zero_at_boundary_and_exact_in_the_interior() {
        let projection = GeoProjection::new(crate::grid::DEFAULT_RADIUS_M, 11.65, 46.45).unwrap();
        let spacing = 100.0;
        let x0 = -400.0;
        let y0 = -400.0;
        let (west, south) = projection.inverse(x0, y0);
        let (east, north) = projection.inverse(-x0, -y0);
        let terrain = std::sync::Arc::new(
            crate::grid::TerrainGrid::new(
                8,
                8,
                spacing,
                spacing,
                x0,
                y0,
                vec![2_000.0; 64],
                Some(crate::grid::GeoFrame {
                    projection,
                    crop: GeoCrop {
                        west,
                        south,
                        east,
                        north,
                    }
                    .validate()
                    .unwrap(),
                }),
            )
            .unwrap(),
        );
        let mut columns = crate::state::SnowColumns::empty(terrain.len());
        for index in 0..terrain.len() {
            columns.add_mass(index, 80.0, 160.0, 0.0002, 0.2);
        }
        let snow = crate::state::SnowGrid::from_columns(terrain.clone(), &columns).unwrap();
        let sample = |x, y| {
            let direction = terrain.direction_at(x, y).unwrap();
            composite_snow_at_direction(&snow, direction, 400.0, SnowState::BARE, (7, 6.371e6))
                .depth_m
        };
        assert!(sample(terrain.x0(), 0.0).abs() < 1e-12);
        assert!(sample(0.0, terrain.y0()).abs() < 1e-12);
        // Guards the v6 white-cliff bug: in the feather each point is fine or outside whole,
        // and the share of fine points follows the smoothstep weight.
        let (mut fine_share, mut weight, mut n) = (0.0, 0.0, 0.0);
        let mut y = terrain.y0() + 2.5;
        while y < terrain.y1() {
            let mut x = terrain.x0() + 2.5;
            while x < terrain.x1() {
                let d = sample(x, y);
                let f = snow.sample(x, y).depth_m;
                assert!(d.abs() < 1e-12 || (d - f).abs() < 1e-6, "mixed depth {d} against fine {f}");
                let inside = (x - terrain.x0())
                    .min(terrain.x1() - x)
                    .min(y - terrain.y0())
                    .min(terrain.y1() - y);
                let t = (inside / 400.0).clamp(0.0, 1.0);
                fine_share += f64::from(u8::from(d > 0.0));
                weight += t * t * (3.0 - 2.0 * t);
                n += 1.0;
                x += 5.0;
            }
            y += 5.0;
        }
        let (fine_share, weight) = (fine_share / n, weight / n);
        assert!((fine_share - weight).abs() < 0.06, "fine share {fine_share} against weight {weight}");
    }

    #[test]
    fn crop_overlap_covers_tile_containing_crop_centre() {
        let crop = GeoCrop {
            west: 11.6,
            south: 46.4,
            east: 11.7,
            north: 46.5,
        };
        let direction = crate::grid::GeoProjection::direction(11.65, 46.45);
        let (face, u, v) = crate::partition::inverse_cube(direction);
        for level in 0..12 {
            let side = 1_u64 << level;
            let tx = (((u + 1.0) * 0.5 * side as f64).floor() as u64).min(side - 1) as u32;
            let ty = (((v + 1.0) * 0.5 * side as f64).floor() as u64).min(side - 1) as u32;
            let key = TileKey::new(face, level, tx, ty).expect("valid containing tile");
            assert!(tile_intersects_crop(key, crop), "level {level} key {key:?}");
        }
    }
}
