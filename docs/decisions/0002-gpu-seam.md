# 0002 — The `gpu` crate is a seam that could later bypass wgpu

- **Status:** accepted (2026-12-10, when F1 started building it). Binding model detailed in [0003](0003-binding-model.md).
- **Amends:** [0001](0001-wgpu-only.md). wgpu remains our only GPU layer, and we still maintain no backends.

## Context

You want the option to bypass wgpu in the future without paying for multiple backends now.

0001 already confines wgpu calls to the `gpu` crate. But if wgpu types leaked through `gpu`'s public API, every crate above it would still be written in wgpu's terms. Replacing wgpu would then mean rewriting the renderer.

## Decision

**`gpu` exposes our own concrete types and keeps wgpu as an implementation detail.**

1. **No traits, no generics, one implementation.**
   - `gpu::Buffer`, `gpu::Texture`, `gpu::Pipeline`, `gpu::Encoder` and the rest are plain structs wrapping wgpu objects.
   - Bypassing wgpu later means reimplementing these types, not changing their users.
   - If that day comes, the types can become enums or traits then, behind the same names.
2. **No wgpu type appears in any public signature,** except in a feature-gated `gpu::interop` module. That module:
   - creates a `gpu::Device` from host-supplied wgpu handles (Bevy or another engine sharing its device; a platform port's own wgpu build);
   - exposes raw handles for narrow interop paths (MetalFX, DLSS, CUDA and DLPack sharing).
3. **The rule is checked:** `cargo run -p check-layers` (`tools/check-layers`) fails when:
   - any workspace crate other than `gpu` reaches wgpu, directly or through a third-party crate (dev-dependencies of the crate itself count);
   - a crate outside `integrations/` enables `gpu`'s `interop` feature.

   The lab is covered too. The one exception, `lab/bindless-spike`, measures wgpu itself. No CI runs the check yet: it is a command run by hand.
4. **We wrap only what we use.** Each wrapper is added when the first caller needs it. No speculative API surface.
5. **We keep the information a native path would need, even though wgpu ignores it today:**
   - **Resource access:** the render graph records every pass's reads and writes (wgpu tracks this itself; a native path would need it for barriers).
   - **Binding model:** `gpu` exposes binding at *our* level. That means bindless tables indexed from shaders plus a few fixed per-pass sets, not wgpu's bind-group-layout model. [0003](0003-binding-model.md) details it: textures and samplers are tables, while buffers became typed pools, because naga's Metal backend can't bounds-check buffer binding arrays. This is where wgpu-specific concepts would otherwise leak most.
   - **Queues:** submissions are tagged with an intended queue (graphics, compute, transfer). With wgpu they all go to the one queue.
6. **Shaders are already independent of wgpu.** WGSL/WESL goes through naga, which runs on its own and emits MSL, SPIR-V and HLSL.

## Cost

- A thin wrapping layer, written as needed. Most wrappers are newtypes.
- The binding model at our level is the one real design job. It is also the design GPU-driven rendering needs anyway, so the work isn't wasted.

## What it doesn't do

- It doesn't promise a native backend will ever exist.
- It doesn't let callers mix our types with raw wgpu calls, except through `gpu::interop`.
