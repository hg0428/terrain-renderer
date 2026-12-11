# render-core

The renderer a game codes against. It keeps a CPU copy of the scene (spaces and views), takes changes through a queue, runs registered features once per frame through the render graph (`graph` crate), and reports what the frame cost. The host owns the device, the targets and presenting.

## How it works now

- **Handles** (`Id<T>`) are an index plus a generation, so a stale handle is detected rather than reused. They are reserved on the calling thread from an atomic cursor over the free list, so any thread can create an object and refer to it before the renderer has seen it. Freed indices return at the frame boundary.
- **Update queue.** `UpdateQueue` is cloneable and `Send + Sync`. Updates apply at the start of the next `Renderer::render`, in push order. They are: create, remove or move spaces, create or remove views, reset a view's history. `set_space_poses` takes many poses under one lock. A rejected update (bad handle, removing a space with children, posing a non-driven space) does not fail the frame. It is counted in `FrameReport::update_errors` and read with `take_update_errors`. GPU validation errors go to `take_gpu_errors`.
- **Spaces** are a tree of reference frames. Motion is `Fixed`, `Spin` (a body turning about its z axis, angle reduced in f64) or `Driven` (the host sets the pose each frame). A `Placement` is a space plus an f64 position and rotation in it. Positions are carried between spaces through their lowest common ancestor, so a camera near a rock never handles a number the size of an orbit. A root space is its world's origin: its rotation counts, a position is refused. Each view gets a `FrameView` for every space in its world, every frame.
- **Views** persist between frames. A view keeps its previous camera, a temporal index and its graph history under `ViewInfo::scope()`. `temporal_index == 0` means no history (first frame, after `reset_view_history`, after a skipped frame, always in `Mode::Deterministic`). Views may share a target and have viewports. Views sharing a target share one graph resource, so a later view's `Keep` keeps an earlier view's pixels. There is no `world` field: the camera's space names the world. `ViewInfo` carries two previous-frame matrices. `reproject_clip_from_render` is the one for screen-space reprojection of static geometry, because render space moves with the camera. Cameras take exposure as EV100, and `pre_exposure = 1 / (1.2 * 2^EV100)`.
- **Features** implement `RenderFeature`: `register` (pipelines and persistent state, and which phases it builds in; again after device loss), `prepare` (CPU work), `build` (declare passes, once per registered phase), `execute` (record one pass, `&self`) and `submitted`. Phases run in this fixed order: Upload, Cull, Shadows, Opaque, Resolve, Lighting, Subsurface, Sky, Transparent, Post, Output, Overlay. Inside a phase, features run in the order they were added. A feature with no phase is an error. Features hand each other resources through the graph blackboard, or keep their own handles from `build`.
- **View targets.** Each view gets transient `color` (Rgba16Float, radiance times pre-exposure), `depth` (Depth32Float, reversed-Z, infinite far plane) and `motion` (Rg16Float, pixels toward last frame's position). Only Output-phase features should write the host target. View and frame constants are in a uniform buffer at bind group 1, uploaded by a pass the renderer declares first.
- **Frame loop.** `render` waits for the frame `frames_in_flight` back (default 2, clamped to 1-3), applies updates, poses spaces, builds `ViewInfo`, runs `prepare`, builds the graph, executes it, and submits once. Nothing is submitted if it fails. The host presents. `FrameReport` has CPU time per stage, the newest finished GPU time with its frame number, pass, culled and submission counts, and the two error counts. Per-pass times (`set_profiling`, `pass_times`) and memory by pool (`memory_report`) are separate calls, not report fields.
- **Shader library.** `ShaderLibrary` holds shader modules and caches linked shaders. Features add modules in `register`. Linking runs on the calling thread (10-40 ms for a large shader, measured in a spike).
- **Device loss.** `render` returns `DeviceLost`. `recover(new_device)` re-registers every feature on it, clears graph pools and history, and zeroes each view's temporal index. Spaces and views survive. A feature must rebuild its own GPU state in `register`.

## Measured

Apple M3 Max, Metal, 2026-12-10, by a test since removed: a steady `render` frame made as many heap allocations as the same passes run through the graph directly (41 and 41 with one view, 79 and 79 with four), all of them inside wgpu. The explorer's capture report now gives allocations per quiet frame for the whole renderer.

## Not built / known limits

- Perspective projection only (`Projection` is non-exhaustive).
- Jitter is always zero: the field exists in `GpuView`, but nothing writes it, so there is no temporal anti-aliasing.
- Render size equals output size. There is no dynamic resolution.
- N views means every feature loops over N views. Passes are not shared across views.
- Spaces cannot be re-parented. To move one, remove it (children first) and create it again.
- Features should create pipelines in `register`, but nothing checks it. There is no pipeline manifest and no prewarm.
- Single-threaded: `render` is called from one thread, and recording is serial. `HostServices` is passed to `register`, but the renderer itself uses no job system.
- Frame views are computed for every space in a view's world, so cost grows with views times spaces times depth.
- No observations (visibility, screen sizes) and no extra typed outputs. A view's output is its target.

Plan (docs/plan.md) intends to change the fixed phase list and the per-feature instance data ([foundations §2, §3 and §9](../../docs/foundations.md#2-the-frame)). This README describes today's code, not a commitment.
