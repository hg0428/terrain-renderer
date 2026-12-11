# Explorer material sandbox

Explore a white floor under a procedural sky, with a directional light and material spheres for comparing roughness, metallic response, and shadows.

Run from the renderer workspace.

```sh
cargo run -p explorer
```

| Control | Action |
|---|---|
| Hold right mouse | Look around |
| W, A, S, D | Fly horizontally |
| Space, Ctrl | Move up or down |
| Shift | Fly faster |
| R | Reset the camera, lighting angle, and exposure |
| Tab | Switch between the empty floor and material fixtures |
| L | Toggle shadows |
| Left, Right arrows | Rotate the light |
| Brackets | Adjust exposure in half-stop steps |
| F5 | Reload the current file when started with `--scene`, keeping the current camera |
| P | Save the current view to `target/explorer-captures/` |
| Esc | Close the window |

## Repeatable captures

```sh
cargo run -p explorer -- --shot target/explorer-captures/baseline.png --width 1920 --height 1080
cargo run -p explorer -- --shot target/explorer-captures/empty.png --empty
cargo run -p explorer -- --shot target/explorer-captures/shadows-off.png --no-shadows
```

The capture command uses the fixed camera and lighting in the scene and renders without a window. Interactive captures record the current camera and settings in the image. Run `cargo run -p explorer -- --frames 60` for a window and presentation smoke test.

## Add or change a fixture

Use [material-sandbox.json](scenes/material-sandbox.json) as a starting point and open your file with `cargo run -p explorer -- --scene path/to/scene.json`. Press F5 after editing it. A failed reload leaves the current scene available and reports the error in the terminal. The scene uses metres, a Y-up local coordinate system, and linear RGB colors. Meshes are a unit plane spanning −1 to 1 in X and Z or a sphere of radius 1, scaled and placed per object. Base color, roughness, and metallic values are in the 0–1 range. For diagnostic pairs, keep separate scene files with a shared camera and reference lighting.

Explorer hosts the shared `render-core` renderer for both the window and PNG captures. The floor and spheres are a diagnostic feature that writes the engine's HDR color and depth, with the shared tone mapping feature handling display output. Its diagnostic lighting uses GGX direct lighting, an analytic sky and reflections, and a single directional shadow map. Scene reload replaces fixture data in the existing renderer, preserving the live camera and reusing the compiled pipelines.

```sh
cargo test -p explorer
cargo run -p check-layers
```

## Streamed terrain

Open a [cooked elevation asset](../../crates/terrain/README.md) with the same window and capture tools.

```sh
cargo run -p explorer -- --terrain target/elevation/earth
cargo run -p explorer -- --terrain target/elevation/earth --altitude-m 9000000 --pitch -90 \
  --width 1920 --height 1080 --shot target/explorer-captures/earth-orbit.png
cargo run -p explorer -- --terrain target/elevation/earth --terrain-flight 180 \
  --width 1920 --height 1080 --lod-colors --shot target/explorer-captures/terrain-lod.png
```

`--latitude`, `--longitude`, `--altitude-m`, and `--pitch` set the starting view and the flight endpoint. In the window, F2 colors patches by LOD. The headless flight reports CPU and GPU frame-time percentiles. Those timings describe the current terrain, material, and shadow passes for the selected resolution and asset.

## Compare a terrain reference

Use `--terrain-view` with a JSON preset to save the camera and lighting together. Camera heading and sun azimuth are degrees clockwise from geographic north. Pitch and sun elevation are positive above the local horizon. Altitude is in metres above the body's reference radius. The preset also sets vertical field of view, sun illuminance in lux, linear RGB tint, and exposure in EV100. Use either a saved preset or the individual terrain position flags.

The [Rosengarten study](scenes/rosengarten-reference.json) is a provisional camera for the sunlit alpine cliffs reference. Cook the [regional terrain](../../crates/terrain/README.md#regional-elevation) first. Render at 1620 × 1080 for a composition close to the photo's aspect ratio, or at 1920 × 1080 for the render budget comparison.

```sh
cargo run --release -p explorer -- \
  --terrain target/regional-elevation/rosengarten-terrain \
  --terrain-view apps/explorer/scenes/rosengarten-reference.json \
  --width 1620 --height 1080 --shot target/regional-elevation/rosengarten-study.png
```
