# 0001 — wgpu is the GPU layer; we maintain no backends

- **Status:** accepted (2026-12-10).
- **Supersedes:** D1 in plan.md drafts 1 and 2:
  - draft 1: our own `rhi` with native backends, Metal first;
  - draft 2: our own `rhi`, wgpu first, then native backends.

## Context

- You do not want to maintain several GPU backends.
- You want a first render this week, built on a base that doesn't start from scratch.
- Consoles are not our work at all (updated 2026-12-10): the game developer ports and tests them himself, and sends engine changes as pull requests.

Earlier drafts had our own GPU interface (`rhi`) with native backends behind it. That means maintaining three or more backends ourselves. With wgpu as the only implementation, the interface would protect nothing.

## Decision

**wgpu is the renderer's GPU layer.** We maintain zero GPU backends.

- **The wgpu project maintains the backends:** Metal, Vulkan, D3D12, OpenGL, WebGPU.
- **Shaders are WGSL**, composed with WESL. naga translates them for every backend.
  - Slang is dropped for now.
  - Bevy's shaders are WESL, so porting them is close. It is not drop-in: their imports and bindings must be rewritten to our layouts.
- **Plug-in point:**
  - The renderer can be created from a host-supplied wgpu `Instance`, `Adapter`, `Device` and `Queue`.
  - Our crates depend only on a released `wgpu` from crates.io, never a git or vendored copy. A game can therefore substitute a private wgpu fork with `[patch.crates-io]`.
  - A platform port (not our work) would bring its own wgpu build or a `from_custom` backend through the same host-supplied handles.
  - We believe this is workable, but it isn't publicly verified. The friend should confirm that a private wgpu fork is acceptable to him.
- **Containing churn:**
  - We pin wgpu (31) and upgrade when we choose.
  - Raw wgpu calls live in one thin helpers crate, `gpu`: device setup from host handles, pipeline prewarming, bindless helpers, timers, budgets.
  - Everything else uses those helpers, so a wgpu upgrade touches one crate, not the whole renderer. Bevy touches wgpu in 53 of 71 render files; we avoid that.

## Consequences

**Production gaps under wgpu on Metal, and how we handle each:**

| Gap | What we do | Effect |
|---|---|---|
| No persistent pipeline cache | **Prewarm** every pipeline from a manifest at load time, so nothing compiles mid-frame | Stutter becomes load time |
| One queue (no async compute) | Streaming still never blocks a frame on the CPU side | A performance ceiling, not a correctness problem |
| Interop (MetalFX, DLSS, CUDA, DLPack sharing) | Narrow `as_hal` escape paths only | |
| Mesh shaders and ray query are experimental | Used only on the high tier, always with fallbacks | |

**Escalation order when wgpu blocks us:**
1. Work around it inside the `gpu` crate.
2. Contribute the feature upstream to wgpu. We don't plan around any date for it landing.
3. Add a narrow `as_hal` path for that one feature.
4. Only as a last resort, discuss a native backend, as a new decision record.

**Risk to measure early:** wgpu issue #11158 reports `CommandEncoder::finish` dominating CPU time while another thread streams data. Streaming is our core case, so we measure it as soon as streaming exists.

**Bevy comparison.** This removes the console argument against Bevy, since Bevy would reach consoles the same way. The reasons we still don't adopt Bevy:
- batched views at scale;
- camera-relative precision per view;
- imposing its app framework on every host;
- release churn.

## Revisit when

- measurements show a wgpu limitation costs us a production requirement and steps 1–3 can't fix it; or
