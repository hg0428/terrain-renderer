# timing-spike

**Question:** can wgpu's timestamp queries on Metal give trustworthy GPU times? If not, what can?

Background: first-light's GPU timer was turned off on Metal because render-pass timestamps came back with end before begin. That left every later measurement on wall-clock time, which needs a stall (F2's vertex-shader cost went unresolved for this reason).

```bash
cargo run --release -p timing-spike
```

The spike uses wgpu directly (allowed for this crate by `tools/check-layers`). It runs work whose cost it controls (an ALU loop of N iterations over 1024² compute threads or fullscreen pixels) and compares three clocks: pass timestamps, Metal command-buffer times, and wall time around submit + wait.

## Results (Apple M3 Max, Metal, wgpu 31.0.1, 2026-12-10)

| Question | Answer |
|---|---|
| Is wgpu's assumed tick (1 ns) right? | **Yes.** Calibrated with `MTLDevice.sampleTimestamps` over 200 and 500 ms: exactly 1.0000 ns per GPU tick, in the same domain as `mach_absolute_time`. |
| Compute pass, alone in a submission | **Trustworthy.** Always ordered; linear in work (2048 → 4096 iterations: 5.08 → 10.14 ms); 0.3–0.5 ms below wall time. |
| Render pass, alone | **Wrong.** End before begin in 15 of 15 runs at every workload. wgpu samples Metal's start-of-vertex and end-of-fragment stage boundaries; on this tile-based GPU those don't bracket the pass. |
| Several passes in one encoder | **Not a timeline.** A compute pass recorded *after* a render pass reports times ~1 ms *before* the first pass began; the first compute pass's end equals the render pass's end. Four passes worth 25.5 ms report a first-begin-to-last-end span of 14.6 ms. Passes on this GPU overlap and reorder, and the samples don't describe that in a usable way. |
| Command-buffer marker times | **Trustworthy.** An empty `MTLCommandBuffer` committed just before wgpu's submission and another just after, on the same queue: the gap between them (`B.GPUStartTime − A.GPUEndTime`) matches wall time within 0.06 ms for every workload, including mixed render/compute and 8 render passes. |

**Consequences** (built into `gpu`'s timer):
- On Metal, `gpu` times each **submission** with marker command buffers. Their times are read by polling buffer status: no stall, no callback.
- Per-pass GPU times on Metal come from putting passes in separate submissions in a profiling mode (F4's render graph offers it). That removes overlap between those passes, so the sum can exceed the normal frame time; it is a profiling view, not the frame.
- On Vulkan and DX12, pass timestamps stay in use; they are standard there but unverified on our hardware.
- Not explained: why the stage-boundary samples behave this way, and whether the reordering in mixed encoders is real execution order or only sampling. Worth an upstream wgpu issue once we have a minimal case outside this spike.
