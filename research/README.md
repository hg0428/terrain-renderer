# Renderer research

Working reference library for the renderer. Start with the [integration tracker](integration.md) to see which ideas affect the engine's foundations and what evidence would justify adopting them.

| Category | What it covers |
|---|---|
| [Grass, trees, and procedural vegetation](vegetation.md) | Realistic grass, patch placement, wind and interaction, subpixel coverage, and forest LOD |
| [Terrain and planetary scale](terrain.md) | Cube-sphere seams, clipmaps, terrain data, and orbit-to-ground precision |
| [Geometry, culling, and transparency](geometry.md) | Virtual geometry, meshlet cooking, GPU visibility, displacement, and translucent content |
| [Materials and visual realism](materials.md) | Surface models, texture filtering, lighting validation, asset interchange, and reference assets |
| [Lighting, atmosphere, and water](lighting-and-water.md) | Sky, fog, shadows, indirect light, reflective water, and flowing streams |
| [Streaming and GPU performance](performance.md) | Pipeline readiness, cache budgets, platform limits, frame pacing, and reconstruction |
| [Engine history and API design](engine-design.md) | Documented engine limitations, practical API lessons, and modular reference implementations |
| [Tools, benchmarks, and reference scenes](validation.md) | Profiling, motion and image comparisons, performance reporting, and a starting set of lab exercises |

Each entry connects a source to an implementation question or experiment. A **production report** describes a shipped engine or game. A **paper or prototype** provides an algorithm to evaluate. A **discussion** supplies leads and failure reports to reproduce. Local results, proposed experiments, and decisions are tracked separately in the [integration tracker](integration.md).

When adding a reference, record the technique or failure, why it matters to a specific scene or subsystem, and any stated hardware or workload. Link to the original talk, paper, documentation, or source where available. Add a tracker entry when an idea changes a foundation or needs a decision across multiple features. Keep local measurements with the relevant lab and link them back here.

The [existing architecture survey](../docs/research/2026-12-survey.md) and [framework survey](../docs/research/2026-12-frameworks.md) retain their role as detailed project context. The [reference images](../reference-images/) and [stretch challenge](../docs/plan.md#reference-scene-stretch-challenges) define what the scene work should ultimately demonstrate.
