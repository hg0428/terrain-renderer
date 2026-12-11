use std::collections::HashMap;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use lod::{Edge, TileKey};
use render_core::FeatureError;
use render_core::gpu::{
    Buffer, BufferDesc, BufferUsage, Device, Encoder, MemoryPool, StepMode, VertexAttribute,
    VertexFormat, VertexLayout,
};
use render_core::precision::{FrameView, GpuPos};

use crate::{EdgeMask, ElevationAsset, Patch, patch_indices};

pub(crate) const POOL: MemoryPool = MemoryPool("terrain_mesh");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    position: GpuPos,
    radial: [f32; 3],
    elevation: f32,
}

const ATTRS: [VertexAttribute; 4] = [
    VertexAttribute {
        location: 0,
        format: VertexFormat::Sint32x3,
        offset: 0,
    },
    VertexAttribute {
        location: 1,
        format: VertexFormat::Uint32x3,
        offset: 12,
    },
    VertexAttribute {
        location: 2,
        format: VertexFormat::Float32x3,
        offset: 24,
    },
    VertexAttribute {
        location: 3,
        format: VertexFormat::Float32,
        offset: 36,
    },
];
pub(crate) const VERTEX_LAYOUT: [VertexLayout<'static>; 1] = [VertexLayout {
    stride: size_of::<Vertex>() as u64,
    step: StepMode::Vertex,
    attributes: &ATTRS,
}];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct DrawParams {
    pub(crate) frame: FrameView,
    pub(crate) view: u32,
    pub(crate) light: u32,
    pub(crate) cascade: u32,
    pub(crate) diagnostic_level: u32,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    index: u32,
    last_use: u64,
}

pub(crate) struct Meshes {
    pub(crate) vertices: Buffer,
    pub(crate) indices: Buffer,
    variants: [Range<u32>; 16],
    /// Updated in submitted(), so an abandoned encode cannot publish an unwritten slot.
    resident: HashMap<TileKey, Slot>,
    free: Vec<u32>,
    pending: Vec<(TileKey, Slot)>,
    staging: Vec<Vertex>,
    vertices_per_tile: usize,
}

impl Meshes {
    pub(crate) fn new(
        device: &Device,
        asset: &ElevationAsset,
        budget: u64,
    ) -> Result<Self, FeatureError> {
        let layout = asset.layout();
        let vertices_per_tile = layout.patch_len();
        let tile_bytes = (vertices_per_tile * size_of::<Vertex>()) as u64;

        let mut all_indices = Vec::new();
        let variants = std::array::from_fn(|bits| {
            let mask =
                Edge::ALL
                    .into_iter()
                    .enumerate()
                    .fold(EdgeMask::default(), |mask, (i, edge)| {
                        if bits & (1 << i) == 0 {
                            mask
                        } else {
                            mask.with(edge)
                        }
                    });
            let start = all_indices.len() as u32;
            all_indices.extend(patch_indices(layout, mask));
            start..all_indices.len() as u32
        });
        let index_bytes = (all_indices.len() * size_of::<u32>()) as u64;
        let max_buffer = device.caps().limits.max_buffer_size;
        let capacity = (budget.saturating_sub(index_bytes).min(max_buffer) / tile_bytes)
            .min(i32::MAX as u64 / vertices_per_tile as u64)
            .min(asset.tile_count() as u64) as u32;
        if capacity < asset.roots().len() as u32 {
            return Err(format!("terrain_mesh budget must hold the six coarse patches and {index_bytes} bytes of edge indices").into());
        }
        let vertices = device.create_buffer(&BufferDesc {
            label: "terrain vertex slots",
            size: u64::from(capacity) * tile_bytes,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            pool: POOL,
        })?;
        let indices = device.create_buffer_init(
            &BufferDesc {
                label: "terrain edge indices",
                size: index_bytes,
                usage: BufferUsage::INDEX,
                pool: POOL,
            },
            bytemuck::cast_slice(&all_indices),
        )?;
        let mut resident = HashMap::with_capacity(capacity as usize);
        let mut staging = Vec::with_capacity(vertices_per_tile);
        for (i, &key) in asset.roots().iter().enumerate() {
            staging.clear();
            encode_patch(asset.root(key.face()), &mut staging)?;
            device.write_buffer(
                &vertices,
                i as u64 * tile_bytes,
                bytemuck::cast_slice(&staging),
            );
            resident.insert(
                key,
                Slot {
                    index: i as u32,
                    last_use: 0,
                },
            );
        }
        staging.clear();
        Ok(Self {
            vertices,
            indices,
            variants,
            resident,
            free: ((asset.roots().len() as u32)..capacity).rev().collect(),
            pending: Vec::new(),
            staging,
            vertices_per_tile,
        })
    }

    pub(crate) fn contains(&self, key: TileKey) -> bool {
        self.resident.contains_key(&key)
    }

    pub(crate) fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub(crate) fn buffers_bytes(&self) -> u64 {
        self.vertices.size() + self.indices.size()
    }

    pub(crate) fn tile_bytes(&self) -> u64 {
        (self.vertices_per_tile * size_of::<Vertex>()) as u64
    }

    pub(crate) fn index_range(&self, mask: EdgeMask) -> Range<u32> {
        self.variants[mask.variant()].clone()
    }

    pub(crate) fn base_vertex(&self, key: TileKey) -> Option<i32> {
        self.resident
            .get(&key)
            .map(|s| (s.index as usize * self.vertices_per_tile) as i32)
    }

    pub(crate) fn touch_path(&mut self, mut key: TileKey, frame: u64) {
        loop {
            if let Some(slot) = self.resident.get_mut(&key) {
                slot.last_use = frame;
            }
            let Some(parent) = key.parent() else { break };
            key = parent;
        }
    }

    pub(crate) fn abandon_unsubmitted(&mut self) {
        for (_, slot) in self.pending.drain(..) {
            self.free.push(slot.index);
        }
        self.staging.clear();
    }

    pub(crate) fn stage(&mut self, patch: Patch<'_>, frame: u64) -> Result<bool, FeatureError> {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None => {
                let candidate = self
                    .resident
                    .iter()
                    .filter(|(key, slot)| key.level() != 0 && slot.last_use < frame)
                    .min_by_key(|(key, slot)| (slot.last_use, **key))
                    .map(|(&key, _)| key);
                let Some(candidate) = candidate else {
                    return Ok(false);
                };
                self.resident
                    .remove(&candidate)
                    .expect("selected an existing terrain slot")
                    .index
            }
        };
        let mark = self.staging.len();
        if let Err(err) = encode_patch(patch, &mut self.staging) {
            self.staging.truncate(mark);
            self.free.push(slot);
            return Err(err);
        }
        self.pending.push((
            patch.key(),
            Slot {
                index: slot,
                last_use: frame,
            },
        ));
        Ok(true)
    }

    pub(crate) fn upload(&self, encoder: &mut Encoder) -> Result<(), FeatureError> {
        for ((_, slot), vertices) in self
            .pending
            .iter()
            .zip(self.staging.chunks_exact(self.vertices_per_tile))
        {
            encoder.upload(
                &self.vertices,
                u64::from(slot.index) * self.tile_bytes(),
                bytemuck::cast_slice(vertices),
            )?;
        }
        Ok(())
    }

    pub(crate) fn commit(&mut self) {
        self.resident.extend(self.pending.drain(..));
        self.staging.clear();
    }
}

fn encode_patch(patch: Patch<'_>, target: &mut Vec<Vertex>) -> Result<(), FeatureError> {
    let layout = patch.layout();
    let side = layout.quads() + 1;
    for (i, &elevation) in patch.heights().iter().enumerate() {
        let i = i as u32;
        let radial = patch
            .key()
            .sample(i % side, i / side, layout.quads())
            .ok_or("invalid cooked vertex coordinates")?;
        let position = GpuPos::from_f64(radial * (layout.radius() + f64::from(elevation)))?;
        target.push(Vertex {
            position,
            radial: radial.as_vec3().to_array(),
            elevation,
        });
    }
    Ok(())
}
