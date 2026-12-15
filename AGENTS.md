# Agents

Every coding agent and subagent working in `renderer/` follows these rules together with the full working rules in [CLAUDE.md](CLAUDE.md). Read [CLAUDE.md](CLAUDE.md), [docs/philosophy.md](docs/philosophy.md), [docs/plan.md](docs/plan.md) §1 & §4, and [docs/foundations.md](docs/foundations.md) before making changes.

## Build the general engine — do not bolt shaders on top

As far as is possible, **all changes must be general engine improvements** that work for any planet, biome, climate, material, camera, or lighting condition. We are building a production rendering library, not a single-scene demo.

- **Fix the root cause in the core architecture (`docs/plan.md` §4), not the symptom on top.** If a visual or performance problem exists because a planned foundation is missing (GPU scene, visibility/surface buffer, GPU terrain pages & morphing, unified tracing, named frame inputs, general media/materials), build or advance that foundation instead of stacking another pass or corrective shader onto the forward path.
- **No scene-specific shaders, heuristics, or tuning.** Never hardcode regional elevation bands, treelines, snowlines, prevailing wind vectors, biome colours, global altitude fog slabs, or scene-keyed branches (e.g. `if alpine`) in shaders or engine crates. World- and biome-specific variation belongs in **paged world data, cooked assets, or general material/medium descriptors**, never in shader code.
- **No corrective overlays or masking hacks.** Do not hide radiance, shadow, or material bugs behind display-grade saturation/contrast/sharpen boosts, arbitrary sky/light multipliers, post-pass darkening over already-lit direct sunlight, or clamping physical model outputs to scene-tuned floors.
- **Keep core boundaries general.** Do not leak terrain-, snow-, or scene-specific structs, parameters, or ad-hoc bindings into `lighting`, `sky`, `post`, `render-core`, or `gpu`. Core crates consume general scene/frame inputs and shared material/medium interfaces.
- **Replace, do not accumulate.** Never leave parallel overlapping systems patching each other (e.g. stacking screen-space shadows on top of shadow maps and horizon maps, or keeping a private preview/fixture renderer alongside `mesh` + `material`). When a general mechanism lands, wire it into `apps/explorer` and delete the workaround in the same change.
- **Share physics with the reference path tracer (`crates/trace`).** Surface, material, lighting, and medium transport should use shared shader code so the path tracer validates the real-time path. Do not invent raster-only visual stand-ins that bypass physical validation.
- **No temporary solutions.** Do not build throwaway paths, test-only Rust copies of shader math, or unwired crates. If you cannot build it the right way on the shared path, put a focused experiment in `lab/` with a written question and answer — or stop and raise the design constraint with the owner.

## Gate before adding a pass/shader or calling work done

Before adding any new render pass, shader module, or binding, you must be able to answer all four cleanly (if not, fix the underlying system instead):

1. What **general** engine capability does this provide across arbitrary worlds and scenes?
2. Why does this belong as a new pass/module rather than inside the planned shared foundation (`docs/foundations.md`, `docs/plan.md` §4)?
3. How is it shared with or validated against the reference path tracer (`crates/trace`)?
4. Does it work under path tracing too? Full path tracing draws from the same description without raster passes, so what this shows must appear there, or the gap gets a row in `docs/plan.md` §7 ([plan §2](docs/plan.md) item 7).

A step is **not complete** until:

- All changes are general (zero scene-specific shader branches or hardcoded regional constants).
- Any workaround or duplicate path it supersedes has been removed.
- Absolute frame time, per-pass times, allocations, memory, and visual comparisons against a reference are measured in `apps/explorer` and logged, with `./check.sh` passing.
- No dead code, test-only Rust shader twins, unauthorized documents, or uncommented `unsafe` blocks were left behind.

See [CLAUDE.md](CLAUDE.md) for the complete rules on progress measurement, documentation, testing, and the shared checkout.
