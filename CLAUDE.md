# Working rules for the renderer

Every session and every subagent working in `renderer/` follows these. They come from [docs/philosophy.md](docs/philosophy.md); read it once, then [docs/plan.md](docs/plan.md) §1 and the current slice plan in `docs/plans/`.

## What counts as progress

- The picture in `apps/explorer`, its frame time, and its comparison with a reference. Nothing else is status.
- Before you start a step, look at the current capture and the per-pass times. Before you call it done, run `./check.sh` and add a row to the slice's capture log.
- Report absolute numbers measured in the running app (milliseconds, bytes, draw calls, allocations). "No worse than X" is not a result.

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
