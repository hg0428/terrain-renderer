//! Deterministic `.snowgrid` artifact I/O.
//!
//! The format is deliberately small and explicit: one header, little-endian f32 arrays in terrain
//! contract order, and a CRC32 over every preceding byte. It is an offline exchange artifact, not a
//! proposed streaming/page format.

use std::fs;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use std::sync::Arc;

use crate::grid::{GeoCrop, GeoFrame, GeoProjection, TerrainGrid};
use crate::state::SnowGrid;

const MAGIC: &[u8; 8] = b"SNOWGRD\0";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 116;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Writes a snow grid byte-for-byte deterministically. Existing files are replaced only after the
/// complete payload has been written to a temporary sibling and renamed.
pub fn write_snow_grid(path: &Path, grid: &SnowGrid) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("snowgrid")
    ));
    let mut file = BufWriter::new(fs::File::create(&tmp)?);
    let mut hasher = crc32fast::Hasher::new();
    write_all(&mut file, &mut hasher, MAGIC)?;
    write_all(&mut file, &mut hasher, &VERSION.to_le_bytes())?;
    write_all(
        &mut file,
        &mut hasher,
        &(grid.terrain().width() as u32).to_le_bytes(),
    )?;
    write_all(
        &mut file,
        &mut hasher,
        &(grid.terrain().height() as u32).to_le_bytes(),
    )?;
    for value in [
        grid.terrain().dx(),
        grid.terrain().dy(),
        grid.terrain().x0(),
        grid.terrain().y0(),
    ] {
        write_all(&mut file, &mut hasher, &value.to_le_bytes())?;
    }
    let geo = grid.terrain().geo();
    write_all(
        &mut file,
        &mut hasher,
        &(geo.is_some() as u32).to_le_bytes(),
    )?;
    write_all(&mut file, &mut hasher, &0_u32.to_le_bytes())?;
    let geo_values = if let Some(frame) = geo {
        [
            frame.projection.radius_m,
            frame.projection.origin_lon_deg,
            frame.projection.origin_lat_deg,
            frame.crop.west,
            frame.crop.south,
            frame.crop.east,
            frame.crop.north,
        ]
    } else {
        [0.0; 7]
    };
    for value in geo_values {
        write_all(&mut file, &mut hasher, &value.to_le_bytes())?;
    }
    for array in [
        grid.terrain().heights(),
        grid.mass_kg_m2(),
        grid.density_kg_m3(),
        grid.grain_radius_m(),
        grid.crust(),
    ] {
        for &value in array {
            write_all(&mut file, &mut hasher, &value.to_le_bytes())?;
        }
    }
    let crc = hasher.finalize();
    file.write_all(&crc.to_le_bytes())?;
    file.flush()?;
    drop(file);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn write_all(
    file: &mut impl Write,
    hasher: &mut crc32fast::Hasher,
    bytes: &[u8],
) -> io::Result<()> {
    file.write_all(bytes)?;
    hasher.update(bytes);
    Ok(())
}

/// Reads and validates a `.snowgrid` artifact.
pub fn read_snow_grid(path: &Path) -> io::Result<SnowGrid> {
    let mut file = fs::File::open(path)?;
    let length = file.metadata()?.len() as usize;
    if length < HEADER_BYTES + 4 {
        return Err(invalid(format!(
            "{}: truncated snow grid header",
            path.display()
        )));
    }
    let mut bytes = Vec::with_capacity(length);
    file.read_to_end(&mut bytes)?;
    if bytes.len() != length {
        return Err(invalid(format!("{}: short read", path.display())));
    }
    let (payload, crc_bytes) = bytes.split_at(bytes.len() - 4);
    let expected_crc = u32::from_le_bytes(crc_bytes.try_into().expect("checked crc width"));
    if crc32fast::hash(payload) != expected_crc {
        return Err(invalid(format!(
            "{}: snow grid checksum mismatch",
            path.display()
        )));
    }
    if payload.len() < HEADER_BYTES || &payload[..8] != MAGIC {
        return Err(invalid(format!(
            "{}: not a versioned snow grid",
            path.display()
        )));
    }
    let mut cursor = 8usize;
    let u32_at = |cursor: &mut usize| {
        let value = u32::from_le_bytes(
            payload[*cursor..*cursor + 4]
                .try_into()
                .expect("checked u32"),
        );
        *cursor += 4;
        value
    };
    let f64_at = |cursor: &mut usize| {
        let value = f64::from_le_bytes(
            payload[*cursor..*cursor + 8]
                .try_into()
                .expect("checked f64"),
        );
        *cursor += 8;
        value
    };
    let version = u32_at(&mut cursor);
    if version != VERSION {
        return Err(invalid(format!(
            "{}: unsupported snow grid version {version}",
            path.display()
        )));
    }
    let width = u32_at(&mut cursor) as usize;
    let height = u32_at(&mut cursor) as usize;
    let dx = f64_at(&mut cursor);
    let dy = f64_at(&mut cursor);
    let x0 = f64_at(&mut cursor);
    let y0 = f64_at(&mut cursor);
    let has_geo = u32_at(&mut cursor) != 0;
    let _reserved = u32_at(&mut cursor);
    let radius = f64_at(&mut cursor);
    let origin_lon = f64_at(&mut cursor);
    let origin_lat = f64_at(&mut cursor);
    let west = f64_at(&mut cursor);
    let south = f64_at(&mut cursor);
    let east = f64_at(&mut cursor);
    let north = f64_at(&mut cursor);
    if cursor != HEADER_BYTES {
        return Err(invalid("snow grid header layout mismatch"));
    }
    let count = width
        .checked_mul(height)
        .ok_or_else(|| invalid("snow grid dimensions overflow"))?;
    let expected = HEADER_BYTES + count * 5 * size_of::<f32>() + 4;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "{}: snow grid payload is {} bytes, expected {expected}",
            path.display(),
            bytes.len()
        )));
    }
    let mut arrays = Vec::with_capacity(5);
    for _ in 0..5 {
        let mut values = Vec::with_capacity(count);
        for _ in 0..count {
            values.push(f32::from_le_bytes(
                payload[cursor..cursor + 4].try_into().expect("checked f32"),
            ));
            cursor += 4;
        }
        arrays.push(values);
    }
    let geo = if has_geo {
        Some(GeoFrame {
            projection: GeoProjection::new(radius, origin_lon, origin_lat)?,
            crop: GeoCrop {
                west,
                south,
                east,
                north,
            }
            .validate()?,
        })
    } else {
        None
    };
    let terrain = TerrainGrid::new(width, height, dx, dy, x0, y0, arrays.remove(0), geo)?;
    SnowGrid::from_quantised_parts(
        Arc::new(terrain),
        arrays.remove(0),
        arrays.remove(0),
        arrays.remove(0),
        arrays.remove(0),
    )
    .map_err(io::Error::other)
}

/// Non-cryptographic deterministic fingerprint of a file. For `.snowgrid` files the trailing
/// self-checksum is excluded; hashing it back in would produce the constant CRC residue rather
/// than a useful content fingerprint.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct FileFingerprint {
    /// File length in bytes.
    pub length_bytes: u64,
    /// CRC32 of the effective content bytes.
    pub crc32: u32,
    /// FNV-1a-64 of the effective content bytes. The pair makes accidental collisions much less
    /// likely while remaining simple to audit; exact byte comparison remains the hard gate.
    pub fnv1a64: u64,
}

/// Computes a deterministic file fingerprint. This is evidence for comparison workflows, not a
/// cryptographic authenticity hash.
pub fn file_fingerprint(path: &Path) -> io::Result<FileFingerprint> {
    let bytes = fs::read(path)?;
    let effective = if bytes.len() >= 12 && &bytes[..8] == MAGIC {
        &bytes[..bytes.len() - 4]
    } else {
        &bytes[..]
    };
    let mut fnv = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in effective {
        fnv ^= u64::from(byte);
        fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok(FileFingerprint {
        length_bytes: bytes.len() as u64,
        crc32: crc32fast::hash(effective),
        fnv1a64: fnv,
    })
}
