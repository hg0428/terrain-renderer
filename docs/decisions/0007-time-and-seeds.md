# 0007 — Time and seeds: f64 time that never reaches a shader, two kinds of seed, one frozen hash

- **Status:** accepted (2026-12-10). Built in `crates/determinism`. One part changed with the 2026-12-11 reset: reproducible output no longer bans temporal history ([foundations §7](../foundations.md#7-temporal-core)).
- **Implements:** the rule that time and seeds are explicit inputs to every frame.
- **Code:** `crates/determinism` (level 0); GPU checks in `tools/conformance`.

## Context

Two things are cheap to decide now and expensive to retrofit:

1. **Time.** The API takes time as f64 seconds. A shader that receives absolute time as f32 breaks
   once a game has run for a while. The f32 spacing is 1 ms at 2.3 hours, 7.8 ms at 18 hours and
   0.06 s at 11.6 days. Waves, wind and flicker then step instead of moving. This is the same
   problem as positions (0004), only along the time axis.
2. **Seeds.** Procedural detail is regenerated rather than stored . A tile evicted
   today and regenerated next week, or after a save and reload, or on another GPU, must come back
   bit for bit. So the hash that turns (world, tile, level) into a seed is a stored format, and
   changing it changes every saved world. Per-frame randomness (TAA jitter, stochastic effects)
   has the opposite need: it must change every frame, and in deterministic mode it must depend
   only on the frame's inputs.

## Decision

### 1. Time is f64 on the CPU; shaders get only small values

- `SimTime` is f64 seconds on the world's timeline. The renderer never reads a clock.
  `FrameDesc::time` is the only source of time.
- **No shader receives absolute time.** What a shader gets:
  - `dt`: f32 seconds since this view's previous frame. It is 0 on a view's first frame and after
    a history reset.
  - **Phases**, computed in f64 on the CPU as `fract(t / period)` and passed as f32 in [0, 1).
    A feature declares the periods it needs. A phase is exact at any t and wraps without a step.
  - **Offsets**, for motion with no period (clouds drifting with the wind, flowing water),
    computed on the CPU in f64. They are passed either wrapped to the tiling period of the
    texture or noise they drive, or as a `GpuPos`-style exact offset (0004).
  - `time_local`: t − t₀ as f32, where t₀ is t rounded down to a multiple of 4096 s. This is
    only for effects that last seconds, such as a fade or a decal's age. It jumps every 68
    minutes. An effect that can't tolerate the jump must use a phase or an offset instead.
- **Rule for ported code:** Bevy's `globals.time` (f32 seconds since startup) becomes a phase,
  an offset or `time_local`. A port review checks every use.

### 2. Two kinds of seed

| Kind | Derived from | Must survive | Used by |
|---|---|---|---|
| **Stable seed** | the world seed and a domain key: (tile face, level, x, y), an instance's user id, a layer name | eviction, regeneration, save and reload, other GPUs and backends, renderer versions (until the hash version changes) | providers, procedural placement, per-instance variation |
| **Frame seed** | `FrameDesc::seed`, then (world, view, purpose) | nothing: new every frame | stochastic transparency, dither, noise that should vary per frame |

- **Temporal sequences** (TAA jitter, temporal sample patterns) need consecutive indices, not
  hashes. They use the view's **temporal index**. The renderer counts it per `ViewId`, starting
  at 0 when the view is created and again after a history reset. The same sequence of `render`
  calls gives the same indices. Deterministic mode turns jitter off today; the plan replaces that with fixed seeds and accumulated frames.
- **Domains are tagged.** Each use derives with its own 32-bit tag, a hash of a fixed name such
  as `"terrain.height"`, so two uses never share a stream by accident.

### 3. One frozen, versioned hash: pcg4d

- **The function** is Jarzynski & Olano's **pcg4d** (JCGT 9(3), 2020, p. 32). Verified from the
  paper's own listing: `v = v * 1664525u + 1013904223u`, two rounds of
  `v.x += v.y*v.w; v.y += v.z*v.x; v.z += v.x*v.y; v.w += v.y*v.z` around `v ^= v >> 16u`.
- **Why pcg4d:**
  - The paper places it on the quality/speed Pareto frontier and recommends it for every N→1
    and N→N case, with 4 inputs.
  - It uses 32-bit integer operations only, which WGSL has. WGSL has no 64-bit integers.
  - Integer arithmetic is exact, so the CPU and every GPU agree bit for bit. Fast math (0004)
    can't touch it.
- **Seeds are 64-bit** on the CPU (`Seed(u64)`) and two u32 words on the GPU.
- **Derivation, version 1:**
  - `derive(seed, tag, a, b)`: `r = pcg4d(seed.lo, seed.hi, tag, a)`, then
    `s = pcg4d(r.x, r.y, r.z ^ b, r.w)`. The new seed is `(s.x, s.y)`.
  - Every input enters exactly once, in its own word. pcg4d is a bijection on 128 bits, so the
    first round is injective in (seed, tag, a). `b` is mixed into a word that is already fully
    mixed.
  - Longer keys chain: `derive(derive(s, tag, a, b), tag, c, d)`.
  - **Values for a shader:** `random(seed, tag, a, b)` returns all four words of `s` for
    sampling, so one call gives four u32 or four f32 in [0, 1) (top 24 bits × 2⁻²⁴).
- **Frozen by tests:**
  - **Golden vectors:** fixed inputs and expected outputs, checked in.
  - **A WGSL twin**, checked bit-exact against the CPU in `tools/conformance` on every backend
    we run.
- **Versioned:** `HASH_VERSION = 1` is stored with anything persisted that depends on it. A
  change is a new version beside the old one, never an edit.

## Consequences

- Effects ported from Bevy need a time review. It is listed in the port checklist.
- Features declare their phases at registration, so a phase is computed once per frame, not
  once per shader.
- Long-running sessions (servers, persistent worlds, a game left running for days) animate the
  same at hour 200 as at minute 1.
- Saved worlds name the hash version they were generated with.

## Alternatives rejected

- **f32 absolute time with a periodic wrap** (common in engines): every period that doesn't
  divide the wrap jumps at the wrap.
- **XOR-combining key words before hashing** (common shorthand): distinct keys collide before
  any mixing, for example (tag 1, a 2) and (tag 2, a 1).
- **hi/lo f32 time pairs:** they fix precision, but each shader then needs care with
  cancellation, and fast math can break the pair's arithmetic (0004's finding).
- **A 64-bit hash (xxh64, splitmix64):** WGSL has no u64, so the GPU twin would need emulated
  64-bit multiplies. Two 32-bit pcg4d rounds produce 64 seed bits natively.
- **Seeding from a frame counter** (Bevy's `frame_count`): a counter isn't an input the host
  controls, and it breaks determinism across runs that render different numbers of frames.
