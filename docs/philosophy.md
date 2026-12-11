# Renderer — Philosophy

Status: **reset, 2026-12-11.** This replaces draft 2. Where another document in this repository disagrees with this one, this one wins, and the other document gets fixed or deleted.

## 1. The goal

Real-time images of planet-scale worlds that are hard to tell from photographs, at a playable frame rate, in a library other people can ship games on.

Everything below serves that goal. Anything that doesn't is cut.

## 2. The image is the evidence

- Progress is what `apps/explorer` shows: in motion, at a measured frame time, next to a reference.
- There are two references, and they do different jobs:
  - **The photographs in `reference-images/`** show what real looks like. We don't reproduce them. Each slice builds a scene of the same kind, and the test is whether someone who has seen neither can tell our image from photographs. The photograph is where we look to name what ours is missing.
  - **A path tracer that runs the same shader code** as the real-time path shows what our own scene should look like with no shortcuts. That comparison is like for like: same view, pixel against pixel.
- The loop is: put our image beside the photograph, name what gives ours away, fix the largest thing, look again.
- A feature is done when it is in a reference scene, inside its frame budget, and no longer one of the things that gives the image away. What still does is written down.
- Work that changes neither the image, the frame time, nor how fast we can change the engine needs a specific reason to exist.

## 3. Foundations come from needs and are proven by use

- The foundations are how the scene, world data, frame, lighting, shaders and streaming are structured. They are too costly to stumble into, so they are designed deliberately, in one place: [foundations.md](foundations.md).
- Every part of that design names the reference scenes that need it and the measurement that decides it. A part no scene needs is cut. A part whose measurement fails is redesigned, not defended.
- A design is not a contract. An interface becomes fixed by carrying real consumers through a slice. Until then it is a draft and we change it freely. Nothing is "frozen", and no plan promises "zero retrofits".
- Each part is built with its first user, in the explorer, in the same change. Nothing is built ahead and left unused.
- We build one vertical slice at a time. The current one is the snow panorama ([plans/snow-panorama.md](plans/snow-panorama.md)). Every step of a slice moves the picture or a measured number. A step that moves neither is not a step.

## 4. Design for the best path, then fall back

- Core contracts are designed for the techniques that define top-tier graphics now: ray tracing, temporal accumulation and upscaling, GPU-driven geometry, world data in GPU textures.
- Lower hardware tiers get fallbacks that fit those contracts. A low tier we haven't chosen, a platform we don't test, or WebGPU's minimum limits never shape a core contract.
- **The real-time game is the design driver.** Batched sensor rendering and bit-reproducible output are modes on the same core. They are worth having, and they don't get to limit how the main path reaches its quality.
- wgpu stays the GPU layer ([0001](decisions/0001-wgpu-only.md)). The `gpu` seam grows whenever a technique needs it, and a narrow native escape path is acceptable when wgpu lacks something we need.

## 5. What stays non-negotiable

These are properties of a shipped product. Each is checked in the running app once the system it concerns exists, not promised in a document beforehand.

- Frame time holds: we judge the 99th-percentile frame and the worst hitch.
- No shader or pipeline compiles during play.
- Streaming never blocks a frame. Missing data shows coarser, not later.
- Memory stays inside budgets the host sets.
- No panics in shipping paths. Errors are values.
- Physical units and linear colour everywhere.
- Exact positions at planet scale.
- The host owns the window, loop, threads, memory and I/O. The renderer is a library with no global state.

## 6. Tests earn their place

A test stays if it does one of these:

1. It catches a bug we would otherwise ship without noticing: cracks from lost precision, culling that drops something visible, a BSDF that creates energy, a data format read wrongly.
2. It is the measurement behind a decision: a cost, or an error against a reference.
3. It guards a reference image against regression.

These are not reasons to write or keep a test:

- symmetry ("every crate has tests, a benchmark and an example");
- proving that two hand-written copies of the same maths agree;
- mutation checks as a completion gate;
- bit-exactness where nothing depends on it.

Shader maths is written once. A Rust twin exists only where CPU code really needs the function (terrain queries, asset cooking). The other twins are removed as the path tracer replaces what they were for.

A test that costs more to maintain than the bug it would catch is deleted.

## 7. Documents earn their place

- The code and the running app are the truth. Documents describe what is built, briefly.
- There is one status page. A document that says "nothing is built" about something that is built is wrong, and is fixed or deleted the day it's noticed.
- A decision record is written only for a choice that is costly to reverse, and only once a measurement or a slice supports it. One page at most.
- A design for something unbuilt is a sketch: one page, labelled as a sketch. We write no contracts for systems that don't exist.
- Research notes are kept apart from plans and are never cited as commitments.

## 8. Rules that carry over

- **The lab.** `lab/` is for experiments with no quality bar. Each starts with a question and ends with a short written result.
- **No simulator dependency.** Data enters through renderer-defined interfaces. A separate adapter crate maps `planet-core` onto them.
- **Dependencies** are permissively licensed (MIT, Apache-2.0, BSD, zlib or similar; no GPL or LGPL) and justify themselves.
- **Consoles are not our work.** The renderer accepts host-supplied wgpu handles. Whoever ports it does that work.
- **Unpublished until ready,** so breaking changes cost nothing for now.

## 9. Honest status

We say plainly what is on screen, what is broken and what hasn't been started. Passing tests and written decisions are not status. The picture and the frame time are.

## 10. The patterns we fell into, and what stops each one

Before the reset this project had twelve decision records, about 15,000 lines of tests and four plan drafts. Its reference view was a green and tan ramp seen from the wrong place. These are the habits that produced that, each with the mechanism that now stops it. A rule with no mechanism is a wish.

| Pattern | What it looked like here | What stops it |
|---|---|---|
| Proof in place of pictures | 320 passing tests and "built and tested" in every status line, while nobody compared the frame with the photograph | Status is claimed only with a row in the slice's capture log. `./check.sh` renders the reference views every time it runs |
| Building ahead of use | A lit-mesh path the planet view never used; an occlusion culler written, untested and called by nothing | Code lands with its first user in the explorer, in the same change. Otherwise it goes in `lab/` or it is deleted |
| Contracts before consumers | Nine decision records fixing interfaces that nothing had yet used | One design document, labelled a design. Decision records only after a measurement or a finished slice |
| Relative measures that hide absolutes | "No more allocations than raw wgpu" hid 385 allocations a frame. "Matches its Rust twin" hid that there was no ground truth | Absolute numbers, measured in the running app, against a budget |
| Reviewing documents instead of the frame | Two gap audits of the plan. Nobody had profiled the frame: streaming frames cost up to 64 ms against 2.5 ms settled, and two fifths of the calling thread went on hashing tile keys | Each step starts from the capture and the per-pass times, not from a document |
| Documents multiplying | Plans, gap audits of plans, proposals answering the audits | The document set is fixed ([CLAUDE.md](../CLAUDE.md)). A new document needs the owner's approval |
| Sessions under different rules | Several sessions editing one checkout, each prompted separately | [CLAUDE.md](../CLAUDE.md) is loaded by every session and subagent |
| Treating a reference as a target to copy | A slice plan that said "match the photograph: same viewpoint, field of view and exposure", and a question to the owner about where the photograph was taken | The photograph is a checklist of what real looks like. The test is whether a stranger can tell our image from photographs (§2) |
| Stale and unchecked claims | A review that criticised code another session had already replaced. A 9 ms "recording cost" quoted in a plan, taken from frames that were still streaming | Check the source before stating a fact. Say what a number was measured on, and date it |
| Lowest-common-denominator limits | WebGPU's limits, an unchosen low tier and bit-exact output shaping the core | §4. A limit needs a user |
| Planning as progress | This reset has so far produced documents and deletions, and no better picture | After [foundations.md](foundations.md) there are no more planning documents. The next deliverables are captures |
