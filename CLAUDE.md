# Working rules for the renderer

Every session and every subagent working in `renderer/` follows these (see also [AGENTS.md](AGENTS.md)). They come from [docs/philosophy.md](docs/philosophy.md); read it once, then [docs/plan.md](docs/plan.md) §1 & §4, [docs/foundations.md](docs/foundations.md), and the current slice plan in `docs/plans/`.

## Keep all changes general — improve the engine itself

As far as is possible, **every change must be a general engine improvement**, never a scene-specific patch or an extra shader bolted on top of the old path to hide a defect.

- **Build the core architecture (`docs/plan.md` §4), not workarounds on top of it.** When a defect or cost comes from a missing foundation (GPU scene, visibility/surface buffer, GPU terrain pages & morphing, unified tracing, named frame inputs, general media/materials), advance that foundation instead of stacking another pass onto the forward path.
- **No scene-specific shaders or constants.** Never put regional elevation bands, treelines, snowlines, prevailing wind directions, biome tints, global altitude fog slabs, or scene-keyed branches (e.g. `if alpine`) in shaders or engine crates. Put world variation in paged world data, cooked assets, or general material/medium descriptors.
- **No masking hacks.** Do not cover up lighting, shadow, or material errors with display saturation/contrast boosts, arbitrary radiance multipliers, post-passes darkening direct sunlight, or scene-tuned clamps overriding physical model outputs.
- **Keep core crate interfaces general.** Do not leak terrain-, snow-, or scene-specific structs, parameters, or ad-hoc bindings into `lighting`, `sky`, `post`, `render-core`, or `gpu`.
- **Replace instead of stacking.** Do not leave parallel overlapping passes patching each other or private preview paths beside shared crates (`mesh`, `material`). When a general mechanism lands, remove the workaround in the same change.
- **Share transport with `crates/trace`.** Keep surface, lighting, and medium evaluation shared with the reference path tracer rather than adding unvalidated raster-only stand-ins.
- **Pass/shader gate:** Before adding any new pass, shader module, or binding, confirm (1) what general capability it provides across arbitrary worlds, (2) why it belongs outside the existing shared foundation, (3) how `crates/trace` shares or validates it, and (4) does it work under path tracing too? Full path tracing draws from the same description without raster passes, so what this shows must appear there, or the gap gets a row in `docs/plan.md` §7 ([plan §2](docs/plan.md) item 7). If any answer is weak, fix the underlying system instead.

## What counts as progress

- The picture in `apps/explorer`, its frame time, and its comparison with a reference. Nothing else is status.
- Before you start a step, look at the current capture and the per-pass times. Before you call it done, run `./check.sh` and add a row to the slice's capture log.
- Report absolute numbers measured in the running app (milliseconds, bytes, draw calls, allocations). "No worse than X" is not a result.
- A step is not done if it introduces scene-specific shader logic, stacks a workaround without removing the old one, leaves unexplained frame-time/allocation regressions, or leaves dead code / test-only Rust shader twins / uncommented `unsafe`.

## Do

- Build each new piece with its first user in the explorer, in the same change. An experiment with no user goes in `lab/` with a question and a written answer.
- Follow the design in [docs/foundations.md](docs/foundations.md). If a measurement shows a part of it is wrong, say so and change the design; don't build around it.
- Check a claim against the current source before you state it. Other sessions change this tree; yesterday's fact may be stale.
- Update the register in `docs/plan.md` §7 the day a status changes.
- Say plainly what failed, what you skipped, and what you didn't measure. Say what each number was measured on.
- Give every `unsafe` block a comment that says why it is sound.

## Don't

- Don't write a test unless you can say in one comment line which shipped bug it catches, which decision it measures, or which reference image it guards.
- Don't write a second copy of shader maths in Rust unless CPU code needs the function at run time.
- Don't add a document. The set is fixed: `README.md`, `CLAUDE.md`, `docs/philosophy.md`, `docs/plan.md`, `docs/foundations.md`, `docs/architecture.md`, one file per active slice in `docs/plans/`, crate READMEs, the sketches in `docs/design/`, and rare decision records. Anything else needs the owner's approval first.
- Don't write a decision record before a measurement or a finished slice supports it.
- Don't describe an interface as a contract, frozen, final or promoted.
- Don't add a constraint for a platform, hardware tier or mode nobody is using (WebGPU limits, an unchosen low tier, bit-exact output).
- Don't leave code that nothing calls. Wire it in, move it to `lab/`, or delete it.

## Shared checkout

- Other sessions edit this checkout at the same time. Make small exact edits, and never revert or overwrite work you didn't write.
- Never run `git stash`, `git checkout -- <path>`, `git reset` or `git restore`. Commit or push only when the owner asks.
- Touch only `renderer/`. Ask before running a formatter over it.
- If a failure comes from someone else's in-progress change, name it; don't hide it or work around it.
