# Reference LOD selection

`lod` provides cube-sphere addressing, perspective projection to pixel error, and a CPU reference for cutting a forest of representations under shared draw, traversal, and request budgets. It has no renderer, disk, or GPU dependency.

Provide a stable snapshot of topology, metadata, and residency through `Source`. Feed the draw set to the renderer and send its detail requests to the provider. A child group replaces its parent only when the full group is ready and its visible cost fits. Keep the roots pinned and include their cost when setting the budget. A failed tile can return to `Missing` after the provider's retry policy allows it. The same projection works for terrain and layered cover. Cluster DAG traversal still needs its own topology rules.

```sh
cargo test -p lod
cargo run --release -p lod --example planetary_cut
```

The example measures CPU selection over an analytic sphere with an orbit-to-ground path, a second orbital view, and simulated tile delays. The convergence and budget assertions exercise selection policy. The timing measures only the selector, including this example's metadata and projection calculations.

First Light consumes the shared cube face projection. The reference selector is ready for testing a real terrain provider. GPU-driven traversal, mixed-resolution stitching, and actual provider I/O are separate pieces of the terrain path.
