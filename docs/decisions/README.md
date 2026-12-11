# Decisions

A record is written only for a choice that is costly to reverse, and only after there is evidence for it ([philosophy §7](../philosophy.md#7-documents-earn-their-place)). How a crate works today belongs in that crate's README, not here.

| Record | Choice |
|---|---|
| [0001](0001-wgpu-only.md) | wgpu is the only GPU layer; no backends of our own |
| [0004](0004-precision.md) | Positions are 64-bit fixed point on the GPU and camera-relative per view |
| [0007](0007-time-and-seeds.md) | Time and seeds are explicit inputs to every frame |

Records 0002, 0003, 0005, 0006 and 0008 to 0012 were retired on 2026-12-11. They described code as fixed contracts before anything had used it. What was still true moved into the READMEs of `gpu`, `graph`, `render-core`, `shaders`, `material`, `lighting` and `cull`. Comments in the code that still cite those numbers refer to the retired records.
