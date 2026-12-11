# Integration tracker

**In plan** means the existing renderer plan already calls for it. **Recommended** means the research supports integrating the behavior or interface. **Experiment** means the technique needs measurements before selection. Evidence to close each entry is listed below. The foundation numbers refer to the [renderer plan](../docs/plan.md#41-foundations-first-in-order).

## Ideas to carry into the renderer

| Idea | Status | Touches | Evidence that closes the entry |
|---|---|---|---|
| **Keep a usable representation resident from orbit down** | In plan | F7, F8 | Inject delayed and failed child requests during a cold flythrough. The parent still shows biome and land cover, and a ready child preserves the ridge silhouette, stand placement, and broad color. [Terrain](terrain.md) · [Vegetation](vegetation.md) |
| **Separate resident data from drawable content readiness** | Recommended | F3, F7, F12 | Deliver a fine page while its pipeline is unavailable, then finish compiling it. The prior representation draws until the replacement is ready. Record pipeline misses and skipped refinements separately. [Performance](performance.md) |
| **Use one shared wind input, with independent visual and shadow detail** | Recommended | F8, F11 | One moving gust reads coherently through blades, crowns, and the distant canopy. Capture shadow and overdraw costs independently, with close detail preserved in backlight. [Vegetation](vegetation.md) · [Lighting](lighting-and-water.md) |
| **Expose fallback reasons without complicating the default API** | Recommended | F3, F6, F11 | Run the same external scene on the fast path and a forced fallback. A report explains the affected feature, reason, and cost where measurable. A scene author can keep the same world and material inputs. [Engine design](engine-design.md) |
| **Prove the portable indirect submission path first** | In plan | F6, F9 | The M3 lab reports that GPU-counted multi-draw is unavailable. Demonstrate bounded submission, culling, and predictable encode cost on the actual adapter before using a native fast path as the comparison. [Performance](performance.md) · [First-light findings](../lab/first-light/README.md) |
| **Make precision a shader and procedural-data contract** | In plan | F2, F8, F11 | Equivalent views across sector and cube-face boundaries preserve seams, texture mapping, placement, wind phase, and motion. A two-view test exercises distinct origins in the same frame. [Terrain](terrain.md) |
| **Decouple gameplay identity from streamed render representations** | Recommended | F7, F9, F12, F13 | A distant aggregate or missing fine render page leaves terrain queries and persistent object identity coherent. A cook report exposes dependencies that force multiple regions to load together. [Engine design](engine-design.md) |
| **Measure first-use hitches, streaming, frame pacing, and visual motion** | In plan | F1, F3, F4, F12 | A fixed camera replay reports cold and warm end-to-end p99 and worst frames, plus clocks and provenance for separate CPU and GPU timings. Frame captures expose silhouette, shimmer, and history errors. [Validation](validation.md) |
| **Agree on transparent and volumetric inputs before the opaque path freezes** | In plan | F4, F10, F11 | Sketch and exercise fog in front of a mountain, water sampling opaque color and depth, and an off-screen mountain in a reflection. Identify the pass and view dependencies. [Lighting and water](lighting-and-water.md) |

## Experiments that could change a design choice

| Candidate | Compare | Decision evidence |
|---|---|---|
| **Grass that holds up while walking through it** | Curved opaque blades, crossed or alpha-tested cards, and far material coverage | Compare temporal stability, transmission and shadow appearance, and GPU cost across one path through the alpine meadow. [Vegetation](vegetation.md) |
| **Canopy representation between full trees and terrain color** | Simplified crowns, depth-aware impostors, and small aggregate volumes | Compare coverage and silhouette against a high-detail capture in backlight, in gusts, and at oblique angles. [Vegetation](vegetation.md) |
| **Authored virtual geometry** | Conventional mesh LOD versus cooked meshlet hierarchy, then optional small-triangle raster | Use the same rock and building, verify seams and ancestor fallback, and measure traversal, vertex/raster cost, decode bandwidth, and memory. [Geometry](geometry.md) |
| **Indirect light for the first vistas** | Skylight and horizon visibility, local probes, then a richer cache if the scene needs it | Compare forest backlighting, valley shadow, sudden sun changes, and recovery after a camera cut. [Lighting](lighting-and-water.md) |
| **Reflection for one dominant water surface** | Screen-space plus sky/probes versus a lower-resolution mirrored view | Track whether distant peaks stay reflected when they leave the main view and the incremental cost of the extra camera. [Water](lighting-and-water.md) |
| **Temporal reconstruction under foliage motion** | Native-resolution baseline versus upscaling with motion and reactive inputs | Inspect silhouette, grass shimmer, ghost trails, and disocclusion. Log internal and output resolutions, timings, and the exact preset. [Performance](performance.md) |

Neural cloud relighting, neural texture compression, tetrahedral ray-traced deformation, and generalized order-independent transparency are tracked in their categories. Promote one when it solves a measured limitation in a reference scene and has a delivery path on the target hardware.
