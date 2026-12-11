# Design: core model

Status: **draft 1, for review.** Nothing is built. The type sketches below are illustrative Rust, meant to show shape and ownership. They are not final APIs.

- Context: [plan.md](../plan.md), [architecture.md](../architecture.md), [0001](../decisions/0001-wgpu-only.md), [0002](../decisions/0002-gpu-seam.md).
- Materials and lighting: [materials.md](materials.md). LOD and progressive detail: [lod-and-detail.md](lod-and-detail.md).
- Usage, frame lifecycle and guarantees: [system.md](system.md).

## 1. Rules the model follows

These come straight from the use cases:

1. **Retained scene, updated by deltas.**
   - The host queues changes from any thread, and they are applied at the start of a frame.
   - Per-frame cost scales with what changed, not with scene size. That matters for 1,000 RL worlds and for whole planets.
2. **Typed, generational handles** for everything. A stale handle is detected, never silently reused.
3. **Assets are shared; instances belong to a world.** Meshes, textures and materials live once per renderer and are used by any number of worlds. That is how batched RL stays cheap.
4. **Many views per frame is the normal case.** View data lives in one GPU array indexed by view id, never one binding per view. Culling and drawing work over the whole batch.
5. **Double precision in, camera-relative out.**
   - The API uses f64 world positions.
   - The GPU stores positions in a split form and subtracts the camera per view on the GPU.
   - There is no per-instance, per-view CPU work.
6. **No globals.** Several renderers can coexist in one process.
7. **Explicit time and seeds.** Nothing reads a wall clock or an unseeded random source.

## 2. Coordinate spaces

| Space | Definition | Where it's used |
|---|---|---|
| **World space** | A world's inertial frame, f64 metres. Axes follow the simulator's convention: +z north at the reference epoch, +x through lon 0°. | Public API: camera poses, body centres, instance positions |
| **Body-fixed space** | Rotates with a body. Terrain, ocean and surface-anchored instances live here. Each frame the body's rotation at that time gives body-fixed → world. | Terrain, surface instances |
| **Render space** | World-aligned axes, **camera at the origin**, f32. Every position in every shader is in render space: vertices, lights, cascades, planet centres, fog. | All shaders |
| **Local space** | A mesh's or patch's own frame, f32, small values. | Vertex data |

Rules for shader code:
- **"Up" is radial,** computed per position from the body centre. No shader may assume +Y is up. This is a porting rule for everything taken from Bevy.
- Rotations stay f32 quaternions or matrices; only translations need the split form.

### The exact position on the GPU (decided: [0004](../decisions/0004-precision.md))

The sector-plus-f32-offset proposal that stood here was replaced after measurement by a 64-bit fixed-point position, split into words a shader can use:

```rust
/// Exact position: 64-bit fixed point per axis, 2^-19 m (≈1.9 µm) steps.
#[repr(C)]
pub struct GpuPos {
    pub hi: [i32; 3], // ⌊x / 8192 m⌋
    pub lo: [u32; 3], // the fraction of that 8192 m unit, × 2^32
}
```

- **Converting to render space**, on the GPU per view: a 64-bit subtraction with borrow in 32-bit words, then one conversion to f32. Within 4096 m of the camera the result is the correctly rounded f32 of the exact difference; beyond, within about 2 ulp.
- **Frames:** each view carries a `FrameView` per frame it sees (the camera in that frame, plus f32 axes), so a rotating body's terrain stays in body-fixed coordinates.
- **Mesh data:** i32 offsets from a chunk origin, added exactly on the GPU, so neighbouring chunks agree on shared vertices bit for bit.
- **Range:** ±2^30 units, about ±59 AU from the world origin. Travel between systems rebases the world origin.
- **Not for storage:** `GpuPos` is a GPU format; saved data uses f64 or the frame-relative form.
- Why not sectors or hi/lo floats, with measurements: 0004 and `lab/precision-spike`. Code: `crates/precision`; GPU checks: `tools/conformance`.

## 3. Crates and what they own

Owned by [architecture.md §4](../architecture.md#4-levels-of-modularity) (levels of modularity, crate by crate).

## 4. The renderer and a frame

```rust
pub struct Renderer { /* device, asset stores, worlds, residency, features, pipeline cache */ }

impl Renderer {
    pub fn new(desc: RendererDesc, host: HostServices) -> Result<Self, RenderError>;

    /// Cloneable and Send. Queue changes from any thread; they apply at the next frame.
    pub fn updates(&self) -> UpdateQueue;

    /// Renders one frame: a batch of views at an explicit time.
    pub fn render(&mut self, frame: &FrameDesc) -> Result<FrameReport, RenderError>;
}

pub struct FrameDesc<'a> {
    pub time: SimTime,          // f64 seconds in the world's timeline; never wall-clock
    pub seed: u64,              // per-(world, view, frame) seeds derive from this
    pub views: &'a [ViewDesc],
}

pub struct FrameReport {
    pub gpu_ms: PassTimings,
    pub cpu_ms: SystemTimings,
    pub memory: PoolUsage,
    pub streaming: StreamingStats,
    pub degraded: Vec<Degradation>, // what was dropped to stay in budget, and why
}
```

**Threading.**
- `Renderer` is `Send` but not `Sync`. `render` runs on one thread and fans work out through the host's `Jobs`.
- `UpdateQueue` is `Send + Clone`.

## 5. Views, cameras and outputs

```rust
pub struct ViewDesc {
    pub world: WorldId,
    pub camera: Camera,
    pub outputs: OutputSet,
    pub layers: LayerMask,            // which instance layers this view sees
    pub quality: Option<QualityOverride>,
}

pub struct Camera {
    pub position: DVec3,              // world space, f64 (but see the note below)
    pub orientation: DQuat,
    pub model: CameraModel,
    pub exposure: Exposure,           // physical: EV100 or aperture / shutter / ISO
    pub temporal: TemporalMode,       // Jittered (TAA/upscaling) or Off (deterministic mode)
}

// Note (decision 0004): f64 alone limits cameras far from the world origin. Its spacing is
// 30 µm at 1 AU and 1 mm at 30 AU, which a camera centimetres from the ground can see. So
// `Camera` (and instance placement) also needs a frame-relative form: a position in a
// body's frame, which the renderer turns into a `FrameView` without going through world f64.
// The exact shape is open until F3.

pub enum CameraModel {
    Perspective { fov_y: f32, aspect: f32, near: f32 },  // reversed-Z, infinite far
    Orthographic { height: f32, near: f32, far: f32 },
    Ray(RayCameraId),  // fisheye, distortion, rolling shutter: a ray-generation model (later)
}

pub struct OutputSet {
    pub color: Option<Target>,        // HDR or tonemapped
    pub depth: Option<(Target, DepthKind)>,  // linear or metric
    pub normals: Option<Target>,
    pub motion: Option<Target>,
    pub ids: Option<(Target, IdKinds)>,      // instance / semantic / material
    pub albedo: Option<Target>,
    pub bands: Vec<(Target, BandId)>,        // extra channels, e.g. spectral bands later
}

pub enum Target {
    Surface(SurfaceId),     // a host window surface
    Texture(TextureId),     // a renderer-owned texture
    External(ExternalId),   // a buffer the host owns, for zero-copy hand-off
}
```

## 6. Scene model

### Shared assets (per renderer)

| Type | Contents |
|---|---|
| `Mesh` | Vertex streams (local f32 positions, normals, tangents, UVs, colours, skin weights), indices, bounds, LODs (meshopt), optional meshlets. Stored in shared mega-buffers, suballocated with `offset-allocator`, so GPU-driven drawing can reach any mesh. |
| `Texture` | Format, size, mips, usage. Lives in the bindless texture table. Streamed by mip later. |
| `Material` | See [materials.md](materials.md). |
| `MaterialPalette` | A set of terrain layers for a body ([materials.md §6](materials.md#6-terrain-materials)). |

### World-owned objects

```rust
pub struct WorldDesc { pub name: String, pub origin: DVec3 /* for rebasing */ }

pub struct Body {                     // a planet, moon or asteroid
    pub center: DVec3,                // world space
    pub rotation: BodyRotation,       // body-fixed → world as a function of time
    pub radius: f64,
    pub terrain: Option<TerrainSource>,     // providers (coarse + detail)
    pub ocean: Option<OceanParams>,
    pub atmosphere: Option<AtmosphereParams>,
    pub palette: Option<PaletteId>,
}

pub struct Instance {
    pub mesh: MeshId,
    pub material: MaterialId,
    pub anchor: Anchor,               // World, or Body(BodyId): moves with the body's rotation
    pub transform: Transform64,       // DVec3 translation + f32 rotation and scale
    pub layers: LayerMask,
    pub semantic: u16,                // the host's class id, written to ID outputs
    pub user_id: u32,                 // the host's object id, written to ID outputs
    pub flags: InstanceFlags,         // cast shadows, visible in reflections, ...
}

pub struct InstanceBatch { /* many instances of one mesh: GPU buffers for foliage, rocks, debris */ }

pub enum Light {
    Star(StarLight),                  // sunlight on a body, derived from flux and spectrum
    Directional(DirectionalLight),
    Point(PointLight),
    Spot(SpotLight),
    Rect(RectLight),
}
```

**Light units are physical.**
- Lux for directional light; lumens or candela for punctual lights; exposure in EV100, as in Bevy.
- Starlight comes from the simulator's `stellar_flux_w_m2` × the star's luminous efficacy.
- Sanity check: Earth's 1361 W/m² × about 93 lm/W ≈ 127,000 lux above the atmosphere.

### Updates

```rust
pub enum Update {
    CreateInstance(InstanceId, Instance), SetTransform(InstanceId, Transform64), Remove(Handle),
    CreateMesh(MeshId, MeshData), CreateMaterial(MaterialId, MaterialData), /* ... */
}
```

- IDs are reserved on the calling thread, so a host can refer to an object before it exists.
- Updates apply in queue order.
- GPU scene buffers change only in dirty ranges.

## 7. The GPU scene and the frame graph

**Persistent GPU buffers:**
- instances (`GpuPos` + rotation and scale + mesh, material and flag indices);
- mesh table;
- material parameter buffers;
- lights;
- the **view array** (one entry per view in the batch);
- body table.

**Frame order:** owned by [system.md §3.2](system.md#32-the-frame-lifecycle). Each stage is a graph pass or group contributed by features.

**Extension point:**

```rust
pub trait RenderFeature: Send {
    fn name(&self) -> &'static str;
    /// Declare shaders, pipeline permutations (for the prewarm manifest), and buffers.
    fn register(&mut self, reg: &mut FeatureRegistry) -> Result<(), RenderError>;
    /// CPU work before graph building: read world state, request data, update GPU buffers.
    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), RenderError>;
    /// Add passes to this frame's graph, for the whole view batch.
    fn build(&self, graph: &mut GraphBuilder, batch: &ViewBatch);
}
```

Terrain, atmosphere, lighting, post, upscale, sensors and field visualization are all `RenderFeature`s. A user adds their own the same way. That is how the renderer stays modular.

## 8. Providers

```rust
pub trait Provider<K: Key, V>: Send + Sync {
    fn info(&self) -> ProviderInfo;   // name, deterministic?, coverage, resolution, provenance label
    fn request(&self, req: Request<K>, done: Completion<V>);  // async; run via host Jobs
    fn cancel(&self, key: &K);
}

pub struct Request<K> { pub key: K, pub priority: f32, pub generation: u64 }

/// Refinement on the GPU: a WESL function that turns a parent tile into a child tile.
/// Runs inside the frame's generation budget; no upload, no CPU round trip.
pub struct GpuRefiner { pub module: WeslModule, pub entry: &'static str, pub channels: ChannelSet }
```

- The terrain feature defines concrete keys (cube face, level, x, y) and values (heights, layer weights, aggregates, surface-state fields).
- **Refinement, not regeneration:** a provider may take the parent tile's data as input and add detail on top ([lod-and-detail §5.1](lod-and-detail.md#51-provide-supply-data-at-any-level)).
- **CPU and GPU providers are both first-class,** with the same keys, priorities and budgets.
- Providers stack: a coarse source, then detail providers, then game-specific ones, each labelled with its provenance ([plan.md D5](../plan.md#5-technical-decisions-proposed)).
- **Determinism:** providers are functions of (seed, tile, level), so tiles can be evicted and regenerated identically.

## 8a. Detail selection and the observe channel

**One error metric, one budget** ([lod-and-detail §6](lod-and-detail.md#6-lod-selection-and-budgets)):
- Terrain tiles, content layers and virtual-geometry clusters are all selected by projected error in pixels, against one shared per-frame budget (triangles and clusters, generation, upload bytes, memory pools).
- The **coarse levels of every layer for every body are always resident**, inside their own memory budget.

**The observe channel.** Each frame publishes, for the host:

```rust
pub struct Observations {
    pub frame: FrameIndex,                  // which frame this describes (1–2 frames old)
    pub instances: ObservedSlice<InstanceObs>,  // visible?, screen size in px, LOD level
    pub characters: ObservedSlice<CharacterObs>,
    pub tiles: ObservedSlice<TileObs>,      // requested vs resident level
    pub degraded: Vec<Degradation>,
}
impl Renderer { pub fn observations(&self) -> &Observations; }
```

- Uses: animation tick rates, game-side simulation detail, procedural controllers spending effort where visible, RL metadata.
- Picking and ray queries are a separate request/response API (not designed yet).

## 9. Host services

```rust
pub struct HostServices {
    pub jobs: Arc<dyn Jobs>,          // run tasks on host threads; inline fallback
    pub memory: Arc<dyn MemoryBudget>,// CPU budgets and allocation
    pub io: Arc<dyn Io>,              // async reads (assets, caches)
    // logging and profiling go through the `log` and `profiling` facades
}
```

## 10. Determinism

- Seeds per (world, view, frame) come from `FrameDesc::seed`. Every shader that uses noise takes that seed. **Ported Bevy code that seeds from `frame_count` must be changed.**
- Deterministic mode:
  - no temporal history;
  - synchronous residency (wait for requested data instead of falling back);
  - sorted rather than atomic compaction.

## 11. Open questions

- **Sector size and split form:** sectors at 4096 m vs hi/lo pairs. Settled in the lab.
- **Opaque path: one connected decision.** Forward+ (Bevy's default), deferred, or a visibility buffer with material resolve. Layered OpenPBR materials make a G-buffer fat. Subsurface needs the diffuse/specular split. Virtual geometry already produces a visibility buffer. All three point toward a visibility buffer. Decided with measurements as foundation F10 ([plan §4.1](../plan.md#41-foundations-first-in-order)), before the virtual-geometry raster freezes.
- **Instance count targets per tier.** Set with the first budgets (foundations).
- **Shadows at planet scale:** cascade layout for views from orbit to ground. Settled in the priority-1 look work. Virtual shadow maps are a later option.
