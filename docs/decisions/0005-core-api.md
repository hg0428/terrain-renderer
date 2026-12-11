# 0005 — Core API: a retained renderer driven by deltas, spaces as a tree, features as the only extension point

- **Status:** accepted (2026-12-10). Foundation F3 ([plan §4.1](../plan.md#41-foundations-first-in-order)).
- **Crates:**
  - `host` (level 0): service traits;
  - `render-core` (level 3). Architecture §4 calls it `core`, but a crate named `core` shadows Rust's own `core` library in every dependent's paths.
- **Implements:** core-model §4–§9 and system.md §2.1, §3.1, §3.2 and §3.6, where they are sketches. Uses 0004 (precision), 0006 (graph) and 0007 (time and seeds).

## Context

F3 is the API a game codes against. Most of its shape was drafted in core-model and system.md.
This record settles the parts that would force rewrites if wrong. Those are the parts every
feature and every host touches:

- identity;
- how changes arrive;
- where things are in space;
- how a frame is described and reported;
- how features plug in;
- what happens on device loss.

## Decision

### 1. Handles: typed, generational, reservable from any thread

- `Id<T>` is `(index: u32, generation: u32)` with a type marker. A stale handle is detected
  (generation mismatch), never silently reused (core-model rule 2).
- **Reservation** happens on the calling thread, from an `UpdateQueue` clone, with no lock held
  across threads: an atomic cursor into the free list. This is the scheme Bevy's
  `Entities::reserve_entity` uses (believed; the advisor's pointer, not re-read).
  - Indices freed by applied removals are pushed at the frame boundary.
  - Reservers pop by decrementing the cursor; past the end of the free list, they take new
    indices.
  - The renderer *flushes* at the start of `render`, which needs exclusive access.
- So a host can create an object and refer to it in the same batch of updates, before the
  renderer has seen either.

### 2. Changes arrive as ordered deltas

- `UpdateQueue` is `Send + Sync + Clone`. Updates from all clones apply at the start of the next
  `render`, in the order they were pushed (core-model §6).
- **Hot updates stay small and allocation-free:** a transform update is a fixed-size value. A
  bulk call (`set_transforms(&[(id, transform)])`) costs one lock for many objects.
- **Large payloads** (mesh data, material parameters) move into the queue by value. They are
  load-time traffic.
- **The retained CPU scene is the source of truth.** GPU buffers mirror it in dirty ranges. This
  is what makes device-loss recovery possible (§7).

### 3. Spaces: a tree of reference frames

- Every world has a **root space**. A space has a parent space and a motion relative to it:
  - `Fixed(Pose)`;
  - `Spin { pole, rate, phase }`, for bodies: a function of time evaluated in f64;
  - `Driven`: set each frame by the host with an update (ships, vehicles, stations, elevators).
- A planet is a space with a body attached. A ship is a space. A camera inside a ship cabin is
  placed in the ship's space.
- **Placement:** `Placement { space, position: DVec3, rotation: DQuat }`, with f64 relative to the
  space's origin. This is 0004's open "frame-relative form", settled.
  - Positions stay small inside the space they live in.
  - The camera is brought into each visible space by walking the tree through the lowest common
    ancestor of the two spaces, never through the root unless that is the common ancestor.
  - So a camera 2 m from a rock on a planet 30 AU from the origin never touches a 30 AU f64.
- **On the GPU:**
  - each space a view sees gets one `FrameView` (0004);
  - instances store `GpuPos` in their own space's coordinates;
  - the per-view, per-space table is built once per frame.

### 4. Views have identity; a frame is a batch of view descriptions

- **`ViewId`** is a handle. It carries what must persist between frames:
  - history resources (keyed by view in the graph, 0006 §2);
  - the temporal index (0007 §2);
  - the previous frame's camera, for motion vectors;
  - exposure adaptation.
- **`FrameDesc<'a>`** is `{ time: SimTime, seed: Seed, views: &'a [ViewDesc<'a>] }`. It is the
  frame's only inputs besides the update queue.
- **`ViewDesc<'a>`** is `{ view, world, camera, target, layers }`.
  - `camera` is `{ placement, projection, exposure, temporal }`, with reversed-Z infinite
    perspective (0004).
  - `target` is a `gpu::Texture` the host owns or a `gpu::SurfaceFrame` it acquired.
  - **The host presents.** The renderer draws into the frame and returns, so the host controls
    pacing and window ownership (system.md §1, property 5).
- **Typed sensor outputs** (depth, normals, IDs, bands) are an `Outputs` set on the view. Today
  it holds colour only. Its fields are added as features produce them, without changing what
  exists.

### 5. Features are the extension point

```rust
pub trait RenderFeature: Send + Sync + 'static {
    fn name(&self) -> &'static str;
    /// Create pipelines, buffers and persistent state. Called when added, and again with a new
    /// device after device loss: a feature keeps nothing it can't rebuild here.
    fn register(&mut self, ctx: &mut RegisterContext) -> Result<(), FeatureError>;
    /// CPU work for this frame: read the scene and the views, update GPU buffers.
    fn prepare(&mut self, ctx: &mut PrepareContext) -> Result<(), FeatureError>;
    /// Declare this frame's passes for the whole view batch. Sequential, so `&mut self`: a
    /// feature may keep the handles it declares for its own `execute`.
    fn build(&mut self, graph: &mut FrameGraph, ctx: &BuildContext) -> Result<(), FeatureError>;
    /// Record one declared pass (0006 §1). `&self`: passes may be recorded in parallel later.
    fn execute(&self, pass: u32, ctx: &mut PassContext) -> Result<(), FeatureError>;
}
```

- **Order:** features prepare and build in registration order, which is deterministic. They
  exchange this frame's resources through the graph's blackboard (0006 §8), never by reference
  to each other.
- **Handles reach `execute` two ways:** a feature stores what it declared in `build` (which is
  `&mut self`), or reads the blackboard from the pass context (`PassContext::board`). `execute`
  stays `&self` so recording can later be split across threads (amended 2026-12-10, while
  building the graph: an `&self` build left a feature no way to find its own handles).
- **Same interface for everyone:** terrain, atmosphere, post, sensors and a game's own effects
  all use it (core-model §7). Built-in features get no private access.
- **Pipelines** are created in `register`, never in `prepare`, `build` or `execute`
  (system.md §4). The F12 manifest will list what `register` creates.

### 6. Every frame reports, and says what it dropped

- `render` returns `Result<FrameReport, RenderError>`.
- `FrameReport` holds:
  - the frame number;
  - CPU time per stage (updates, prepare, build, compile, record, submit);
  - GPU time, from the newest finished frame, with that frame's number (0006 §6);
  - per-pass times in profiling mode;
  - memory per pool;
  - `degraded`, a list of what was reduced to stay in budget, and why.
- **Observations** (core-model §8a) are published with the frame number they describe. They
  start empty, and visibility and screen sizes arrive with F6.
- **Frames in flight:** 2 by default, 1–3 configurable. Before reusing a per-frame resource,
  `render` waits for the frame that last used it. That is the only wait in realtime mode, and it
  is reported as CPU time.

### 7. Errors and device loss

- **No panics in the core path.** Every fallible call returns a value. A feature's error names
  the feature.
- **Device loss:**
  - `render` returns `RenderError::DeviceLost`.
  - `recover(new_device)` re-registers every feature on the new device, rebuilds GPU mirrors of
    the retained scene, and clears graph pools and history.
  - Data a feature can't rebuild alone (GPU-side poses written by the host) is re-requested
    through the feature's own API.

### 8. Host services

- `HostServices` carries trait objects for `Jobs`, `Io` and `MemoryBudget` (core-model §9), plus
  an inline default for each.
- **`Jobs`** has two entry points:
  - `parallel_for(count, &dyn Fn(usize) + Sync)`, scoped and blocking, for frame work;
  - `spawn(Box<dyn FnOnce() + Send>)` for asynchronous providers.
- The renderer creates no threads (system.md §3.1).
- Logging goes through `log`; profiling scopes through the `profiling` facade.

### 9. Modes

- `Mode::Realtime` and `Mode::Deterministic` (core-model §10) are set at creation.
- In deterministic mode:
  - jitter is off;
  - history is not read;
  - residency is synchronous (when F7/F8 exist).

### Settled while building it (2026-12-11)

- **No `world` field on a view.** A world is a tree of spaces. The camera's placement already names a space, and that space's root is the world drawn. One fewer way to be inconsistent.
- **Render axes are the world frame** (0004's "world-aligned"): the frame a root space's pose is expressed in. A root's rotation counts (a spinning root planet turns in render space); a root's position is refused (`SpaceError::RootPosition`), because a root is its world's origin. Rotations compose in f64 down the tree; only translations go through the lowest common ancestor.
- **Views have viewports, and views sharing a target share its graph resource.** `ViewInfo::size` is the viewport's size (aspect and per-view textures); `viewport`, `target_size` and `target` say where it lands. A target is imported once per frame however many views draw into it, so a later view's `Keep` keeps an earlier view's pixels (tested). Render scale (dynamic resolution) will be a separate `render_size`, so `size` keeps its meaning.
- **One source of truth for per-view history.** Graph persistent and history resources carry a `Scope` (`Shared(n)` or `View(slot)`). The renderer invalidates a view's scope whenever the view has no history (first frame, cut, skipped frame, deterministic mode) and frees it when the view is removed, so `History::prev_valid` and `ViewInfo::temporal_index` always agree (tested across cuts, deterministic mode and slot reuse). Features use `ViewInfo::scope()`.
- **Frame views are computed for every space of the view's world**, once per view per frame. This costs O(views × spaces × depth) and is fine at tens to thousands of spaces. They are kept for one frame as "previous" for motion vectors. A per-view visible-space list can replace "every space" when F6 knows visibility.
- **`temporal_index == 0` means "no history"** (first frame, after a cut, after the view's slot is reused, always in deterministic mode). History keyed by view must be ignored then. This is how a feature's graph history avoids reading a removed view's contents.
- **Rejected updates don't fail the frame.** A bad handle, removing a space with children, or posing a non-driven space is logged, counted in `FrameReport::update_errors`, and kept for `take_update_errors`. GPU validation errors go the same way, to `take_gpu_errors`.
- **Reservation and release share one lock.** A reservation made between a separate flush and release would be lost; a test races them.
- **Features build per phase** (0008 §6): `register` declares the phases (`RegisterContext::build_in`; none is an error), and `build` is called per phase in frame order, features in insertion order inside a phase. `prepare` has a default no-op; `register` stays required because it is where GPU objects are rebuilt after device loss.
- **Standard view targets** (0008 §5): `BuildContext::view_targets` gives each view an HDR colour, depth and motion texture at its `render_size`; only `Output`-phase features write host targets.
- **Cameras expose in EV100**; `ViewInfo::pre_exposure` and `previous_pre_exposure` follow from it.
- **Reprojection is origin-corrected.** `ViewInfo::previous_clip_from_render` maps this frame's render space to last frame's clip space for points at rest in the root, including the camera's movement and the root's rotation (built in f64; tested with a moving camera). A plain "previous view-projection" would be wrong whenever the camera moves, because render space moves with it.
- **The frame loop allocates nothing of its own:** a steady frame through `Renderer::render` makes exactly as many allocations as the same passes through the graph directly (41 = 41 with one view, 79 = 79 with four; `tests/allocations.rs`).

## Consequences

- **What a game writes** is system.md §2.1, with three details:
  - it passes a `gpu::Device` (created by `gpu` or wrapped from its own wgpu device);
  - it presents its own surface frames;
  - it places cameras and objects in spaces.
- **Not in F3:**
  - the GPU scene (F6: instance buffers, culling);
  - meshes and materials as assets (F9, F11, F12);
  - quality presets and prewarm (F12);
  - external zero-copy outputs (priority 2).
  F3 adds their slots in `Renderer`, not their content.
- **First user:** `lab/first-light`, ported to a `RenderFeature`. It is held to its goldens, as
  the F1 port was.

## Alternatives rejected

- **`World | Body` as the only frames:** a camera in a moving ship needs its own frame for the
  same reason a camera on a planet does.
- **`&mut self` execute and one shared encoder:** simpler today. But undoing it later changes
  every feature (0006 §1).
- **Renderer-owned surfaces and presentation:** takes frame pacing and the window from the host.
- **An ECS as the scene model:** imposes a world structure on the game. A game's own logic ports
  as-is only if the renderer takes deltas (plan §4.4).
