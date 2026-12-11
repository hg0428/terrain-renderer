# Realism and engine-lessons catalog

Started 2026-12-10. This catalog adds new material to the existing research. It does not repeat it. Before you add an entry, check these docs first: [system.md §5](../../design/system.md#5-mistakes-other-engines-made-and-what-stops-us-repeating-them) (mistakes we avoid), [2026-12-survey.md](../2026-12-survey.md), [2026-12-frameworks.md](../2026-12-frameworks.md), and the root [`research/`](../../../research/README.md) library, where the integration tracker lives. Each entry here either brings a new source or adds a new angle to a topic those docs already cover.

**Primary lens:** posts on X that people called stunningly realistic or technically impressive. For each one we traced how it was done: the author's own thread, a paper, a blog, or code. We kept only approaches that apply to a wgpu-only planetary renderer.

## Files

| File | What it holds |
|---|---|
| [must-integrate.md](must-integrate.md) | The big ideas we should build in. Each has the reason, its sources, and the doc or subsystem it affects. |
| [x-showcase.md](x-showcase.md) | X posts cataloged: link, what it shows, how it's done, code or paper, how it applies to us, verdict. |
| [engine-mistakes.md](engine-mistakes.md) | Engine histories, architectural mistakes and current limitations not yet in system.md §5. |
| [techniques.md](techniques.md) | Cutting-edge techniques by area, with wgpu support notes. |
| [accounts.md](accounts.md) | X accounts to follow: focus, how useful their feed is, and best links. |

## Entry conventions

- **Evidence labels.** These follow the survey's convention.
  - **Verified:** checked against a primary source this session (paper, official docs, the author's own code or thread).
  - **Claimed:** the number or result comes from the author's own X post or video and has not been reproduced. Most X numbers are claimed.
  - **Believed:** background knowledge or inference, not checked.
- **Likes** are the post's like count when we read it on 2026-12-10. They're a rough signal of community reaction, not of quality. X's search API has no engagement filter, so we searched by topic and by known graphics accounts, then sorted by likes ourselves.
- **Verdicts** (x-showcase.md):
  - **Adopt:** build in, or port the idea.
  - **Prototype:** worth a lab experiment.
  - **Reference:** useful to compare against, or a source of parameters.
  - **Watch:** promising, but not yet usable by us.
  - **Skip:** reviewed and rejected, with a reason.
- **wgpu notes** say what wgpu v31 supports for the technique. The baseline is the survey's capability table (no async compute or multiple queues, experimental mesh shaders and ray query, no sparse textures, no GPU-counted indirect draws on Metal). New findings are marked **new**.
- **Licenses** are noted where code is involved. MPL-2.0 and other copyleft code is reference-only until we decide otherwise.

## Method and limits (2026-12-10 pass)

- We ran about 30 X searches: topic queries (grass, terrain, clouds, water, GI, splats, virtual geometry, stutter, neural rendering, impostors, wind) plus author-scoped queries over well-known graphics programmers and tech artists. We read the top posts by likes in full.
- **We could not watch videos.** Where a post's claim rests on its video, we say so.
- About 25 web sources were opened to verify the "how". Links in these files come from the tool results of this session.
- Not reached: Bluesky and Mastodon (much of the graphics community has moved there), YouTube transcripts beyond search snippets, and GDC Vault videos.

## Changes in round 2 (2026-12-10, evening)

- **Added [accounts.md](accounts.md).** It covers all 18 accounts Hudson suggested, plus 10 new accounts found by following their quotes and replies.
- **[x-showcase.md](x-showcase.md):** added entries **#26–#40** under "Round 2":
  - **Water and fluids:** Directed Ocean, computed flow maps, VRCFluid, the GPU grid-fluid article, planet-wide water.
  - **Terrain and geometry:** terrain–object blending, SDF bricks, Nanite tessellation.
  - **Lighting:** Lumen Lite.
  - **Compression and neural:** neural→BC transcoding, AF-NTC.
  - **Impostors and practical tricks:** impostor shape debates, a cheap-tricks thread, NMS generation time, Video Rater.
- **[techniques.md](techniques.md):** new section "Round 2 additions", covering:
  - water tricks (cascaded FFT, Jacobian foam, choppy height query, shoreline foam, flow maps, caustics, shallows);
  - efficient fluids (grid, multigrid, wavelet turbulence, SPH, MLS-MPM, FLIP/APIC);
  - snow, sand and mud deformation;
  - terrain texturing, rocks and cliffs (hex-tiling, blending, cliff meshes);
  - rain and wetness (Lagarde);
  - cheap tricks;
  - more GI and pipeline references.
- **[must-integrate.md](must-integrate.md):**
  - **New items #15–#18:** GPU BC compression of generated textures, a deformation heightmap, hex-tiling with object blending, and the wetness model.
  - **Amended #8, #10, #13 and #14:** a Lumen Lite baseline for GI; Directed Ocean, flow maps and shoreline foam for water; Video Rater for the shimmer metric; the choppy-water inverse and CPU/GPU-identical noise for terrain queries.
  - **Three Watch items.**
- **Round 2 method:**
  - **Account reads:** the latest 25 original posts per account (X timeline reads return at most 25). Rendering posts were filtered by keyword and t.co links were resolved with curl.
  - **Topic searches:** 22 on X. Snow, sand, terrain and rocks searches were dominated by AI-prompt spam, so those topics are sourced from primary papers and talks found by web search.
  - **Not covered:** videos still not watched, Bluesky still not searched.
