# bindless-spike

**Question (F1):** does wgpu 31 bindless work on the M3 Max: texture, sampler and storage-buffer binding arrays read with per-thread indices, with tables partially bound? And what does rebuilding a table cost?

```bash
cargo run --release -p bindless-spike                  # default shader checks
SPIKE_BOUNDS=off cargo run --release -p bindless-spike  # also tries the buffer binding array, bounds checks off
```

## Result (2026-12-10, Apple M3 Max, macOS 27.2, wgpu 31.0.1)

| Test | Result |
|---|---|
| Texture and sampler binding arrays, non-uniform index per thread, `textureSampleLevel` and `textureLoad` | Correct (1024/1024 threads) |
| Partially bound: capacity 4,096 (textures) / 256 (samplers), only 64 / 2 bound | Works |
| Storage-buffer binding array (`binding_array<struct { data: array<u32> }>`), default shader checks | **Fails to compile.** naga's MSL backend: `Could not find binding_array index for buffer size`. wgpu turns on bounds checks by default, and a bounds check on a runtime-sized array inside a binding-array element needs that element's size. naga's own source carries `TODO: support bounds checks on binding arrays`. `arrayLength()` on such an element fails the same way. |
| Same buffer binding array, bounds checks off (`create_shader_module_trusted`, unsafe) | Correct (1024/1024). The feature works, but only without bounds checking. |
| Buffers as one pool plus an (offset, length) table, textures and samplers still bindless, default checks | Correct (1024/1024) |

**Bind-group creation (CPU) when every slot up to n is bound.** wgpu bind groups are immutable, so every table change means a rebuild.

| n bound | textures + buffers | textures only |
|---|---|---|
| 1,024 | 0.14 ms | 0.07 ms |
| 4,096 | 0.50 ms | 0.28 ms |
| 16,384 | 1.75 ms | 0.92 ms |
| 65,536 | 7.3 ms | 3.7 ms |
| 262,144 | 30 ms | 16 ms |
| 64 bound, capacity 262,144 | 0.08 ms | |

Cost is linear in the number of **bound** entries (about 57 ns per texture), not in the declared capacity.

## Conclusions → [decision 0003](../../docs/decisions/0003-binding-model.md)

- Textures and samplers go in bindless tables. Buffers do not: they are pools with offsets, which keep default bounds checks.
- Capacity is cheap; bound entries are not. Rebuild at most once per submission when something changed, and keep fast-changing data (streamed pages) out of the tables.
- These are CPU timings of `create_bind_group` only. Any GPU-side cost of Metal argument buffers is not measured here.
