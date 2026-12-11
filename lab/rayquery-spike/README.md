# rayquery-spike

Does hardware ray query work through wgpu 31 on this machine, how fast is it, and what are the adapter's real limits? This is a measurement spike, not renderer code. It uses wgpu directly (allowed by `WGPU_EXCEPTIONS` in `tools/check-layers`).

- Date: 2026-12-11
- Machine: Apple M3 Max, macOS (Darwin 27.2.0), Metal backend, wgpu 31.0.1 (pinned), Rust release build
- Command: `cargo run --release -p rayquery-spike` (from `renderer/`)
- Exit code: 0. `cargo run -q -p check-layers` also passes.
- Optional narrowing for investigation: `RQ_TRIS=1M`, `RQ_KS=1,1000`, `RQ_PROBE=1`.

## What the program does

1. Prints the adapter report (features, limits, full `Debug` dumps).
2. Opens a device with `EXPERIMENTAL_RAY_QUERY` plus `experimental_features: unsafe { ExperimentalFeatures::enabled() }`. Builds a heightfield BLAS (100,352 and 999,698 triangles, `Float32x3` vertices, `Uint32` indices, `OPAQUE` geometry, `PREFER_FAST_TRACE`) and a TLAS with K = 1, 1,000, 10,000, 100,000 instances of it on a square grid (100 x 100 unit tiles, identical BLAS in every instance, translation-only transforms).
3. Compute shader (`enable wgpu_ray_query;`), one primary ray per pixel at 1920x1080, writes hit distance, instance index and primitive index to a storage buffer. A second dispatch shoots a shadow ray from each hit toward a fixed sun direction with `RAY_FLAG_TERMINATE_ON_FIRST_HIT`. A third variant uses a non-opaque BLAS and the candidate path (`rayQueryGetCandidateIntersection` then `rayQueryConfirmIntersection` only for even primitive indices).
4. Verification. K = 1: 2,000 sampled pixels compared against a CPU f64 Moller-Trumbore reference for primary distance, primitive index, shadow occlusion and the candidate path. All K: every hit pixel is checked for a valid instance index and for the hit point lying inside the reported instance's tile.
5. Format probes: 16-bit indices (traced and compared pixel-for-pixel with 32-bit), 16-bit and 2-component vertex formats, acceleration-structure binding arrays.

All timings are WALL-CLOCK: command-encoder creation through the return of `device.poll(wait)`, median of 11 runs after 2 discarded warm-ups. They include wgpu's CPU recording and validation and the submit/wait round trip, not just GPU execution. GPU timestamps were not used (not measured).

## Full printed report (final run)

```text
== 1. Adapter report ==
name:    Apple M3 Max
backend: Metal
type:    IntegratedGpu
driver:  "" / ""
wgpu:    31.0.1 (pinned)

Features supported by the adapter:
  EXPERIMENTAL_RAY_QUERY                                     yes
  EXPERIMENTAL_RAY_HIT_VERTEX_RETURN                         no
  EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS             no
  ACCELERATION_STRUCTURE_BINDING_ARRAY                       no
  EXPERIMENTAL_RAY_TRACING_PIPELINES                         no
  EXPERIMENTAL_MESH_SHADER                                   yes
  TEXTURE_COMPRESSION_BC                                     yes
  TEXTURE_COMPRESSION_ASTC                                   yes
  TEXTURE_COMPRESSION_ASTC_HDR                               yes
  TEXTURE_COMPRESSION_BC_SLICED_3D                           yes
  TEXTURE_BINDING_ARRAY                                      yes
  BUFFER_BINDING_ARRAY                                       yes
  STORAGE_RESOURCE_BINDING_ARRAY                             yes
  STORAGE_TEXTURE_ARRAY_NON_UNIFORM_INDEXING                 yes
  SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING yes
  PARTIALLY_BOUND_BINDING_ARRAY                              yes
  MULTI_DRAW_INDIRECT_COUNT                                  no
  INDIRECT_FIRST_INSTANCE                                    yes
  TIMESTAMP_QUERY                                            yes
  TIMESTAMP_QUERY_INSIDE_PASSES                              no
  TIMESTAMP_QUERY_INSIDE_ENCODERS                            no
  PIPELINE_CACHE                                             no
  DUAL_SOURCE_BLENDING                                       yes
  FLOAT32_FILTERABLE                                         yes
  RG11B10UFLOAT_RENDERABLE                                   yes
  TEXTURE_FORMAT_16BIT_NORM                                  yes
  DEPTH_CLIP_CONTROL                                         yes
  CONSERVATIVE_RASTERIZATION                                 no
  SHADER_F16                                                 yes
  PRIMITIVE_INDEX                                            yes
  SHADER_BARYCENTRICS                                        yes
  SUBGROUP                                                   yes
  MULTIVIEW                                                  yes
  IMMEDIATES                                                 yes

Limits reported by the adapter:
  max_bind_groups                                                  8
  max_bindings_per_bind_group                                      4294967295
  max_sampled_textures_per_shader_stage                            96
  max_samplers_per_shader_stage                                    16
  max_storage_buffers_per_shader_stage                             29
  max_storage_textures_per_shader_stage                            32
  max_uniform_buffers_per_shader_stage                             29
  max_binding_array_elements_per_shader_stage                      1000000
  max_binding_array_sampler_elements_per_shader_stage              500000
  max_binding_array_acceleration_structure_elements_per_shader_stage 0
  max_acceleration_structures_per_shader_stage                     29
  max_buffers_and_acceleration_structures_per_shader_stage         29
  max_blas_primitive_count                                         268435456
  max_blas_geometry_count                                          16777216
  max_tlas_instance_count                                          16777216
  max_texture_dimension_2d                                         16384
  max_texture_dimension_3d                                         2048
  max_texture_array_layers                                         2048
  max_buffer_size                                                  4294967295
  max_storage_buffer_binding_size                                  4294967292
  max_uniform_buffer_binding_size                                  4294967295
  max_compute_workgroup_storage_size                               32768
  max_compute_invocations_per_workgroup                            1024
  max_compute_workgroup_size_x                                     1024
  max_compute_workgroups_per_dimension                             65535
  max_color_attachments                                            8
  max_color_attachment_bytes_per_sample                            64
  max_immediate_size                                               256
  max_mesh_invocations_per_workgroup                               1024
  max_mesh_output_vertices                                         256
  max_mesh_output_primitives                                       256
  max_mesh_workgroup_total_count                                   1048576
  max_task_workgroup_total_count                                   4294967295
  max_task_payload_size                                            16352
  max_multiview_view_count                                         8

Full adapter limits (Debug):
Limits {
    max_texture_dimension_1d: 16384,
    max_texture_dimension_2d: 16384,
    max_texture_dimension_3d: 2048,
    max_texture_array_layers: 2048,
    max_bind_groups: 8,
    max_bind_groups_plus_vertex_buffers: 24,
    max_bindings_per_bind_group: 4294967295,
    max_dynamic_uniform_buffers_per_pipeline_layout: 29,
    max_dynamic_storage_buffers_per_pipeline_layout: 29,
    max_sampled_textures_per_shader_stage: 96,
    max_samplers_per_shader_stage: 16,
    max_storage_buffers_per_shader_stage: 29,
    max_storage_buffers_in_vertex_stage: 29,
    max_storage_buffers_in_fragment_stage: 29,
    max_storage_textures_per_shader_stage: 32,
    max_storage_textures_in_vertex_stage: 32,
    max_storage_textures_in_fragment_stage: 32,
    max_uniform_buffers_per_shader_stage: 29,
    max_binding_array_elements_per_shader_stage: 1000000,
    max_binding_array_acceleration_structure_elements_per_shader_stage: 0,
    max_binding_array_sampler_elements_per_shader_stage: 500000,
    max_uniform_buffer_binding_size: 4294967295,
    max_storage_buffer_binding_size: 4294967292,
    max_vertex_buffers: 16,
    max_buffer_size: 4294967295,
    max_vertex_attributes: 31,
    max_vertex_buffer_array_stride: 2048,
    max_inter_stage_shader_variables: 31,
    min_uniform_buffer_offset_alignment: 256,
    min_storage_buffer_offset_alignment: 32,
    max_color_attachments: 8,
    max_color_attachment_bytes_per_sample: 64,
    max_compute_workgroup_storage_size: 32768,
    max_compute_invocations_per_workgroup: 1024,
    max_compute_workgroup_size_x: 1024,
    max_compute_workgroup_size_y: 1024,
    max_compute_workgroup_size_z: 1024,
    max_compute_workgroups_per_dimension: 65535,
    max_immediate_size: 256,
    max_non_sampler_bindings: 4294967295,
    max_task_workgroup_total_count: 4294967295,
    max_task_workgroups_per_dimension: 4294967295,
    max_mesh_workgroup_total_count: 1048576,
    max_mesh_workgroups_per_dimension: 1048576,
    max_task_invocations_per_workgroup: 1024,
    max_task_invocations_per_dimension: 1024,
    max_mesh_invocations_per_workgroup: 1024,
    max_mesh_invocations_per_dimension: 1024,
    max_task_payload_size: 16352,
    max_mesh_output_vertices: 256,
    max_mesh_output_primitives: 256,
    max_mesh_output_layers: 2048,
    max_mesh_multiview_view_count: 0,
    max_blas_primitive_count: 268435456,
    max_blas_geometry_count: 16777216,
    max_tlas_instance_count: 16777216,
    max_acceleration_structures_per_shader_stage: 29,
    max_buffers_and_acceleration_structures_per_shader_stage: 29,
    max_multiview_view_count: 8,
    max_ray_dispatch_count: 0,
    max_ray_recursion_depth: 0,
}

Full adapter features (Debug):
Features {
    features_wgpu: FeaturesWGPU(
        SHADER_FLOAT32_ATOMIC | TEXTURE_FORMAT_16BIT_NORM | TEXTURE_COMPRESSION_ASTC_HDR | TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES | MAPPABLE_PRIMARY_BUFFERS | TEXTURE_BINDING_ARRAY | BUFFER_BINDING_ARRAY | STORAGE_RESOURCE_BINDING_ARRAY | SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING | STORAGE_TEXTURE_ARRAY_NON_UNIFORM_INDEXING | PARTIALLY_BOUND_BINDING_ARRAY | DEBUG_PRINTF | ADDRESS_MODE_CLAMP_TO_ZERO | ADDRESS_MODE_CLAMP_TO_BORDER | POLYGON_MODE_LINE | VERTEX_WRITABLE_STORAGE | CLEAR_TEXTURE | MULTIVIEW | TEXTURE_ATOMIC | TEXTURE_FORMAT_NV12 | TEXTURE_FORMAT_P010 | EXTERNAL_TEXTURE | EXPERIMENTAL_RAY_QUERY | SHADER_I16 | SHADER_EARLY_DEPTH_TEST | SHADER_INT64 | SUBGROUP | SUBGROUP_BARRIER | SHADER_INT64_ATOMIC_MIN_MAX | COMPUTE_PIPELINE_SUBGROUP_SIZE | TEXTURE_INT64_ATOMIC | EXPERIMENTAL_MESH_SHADER | EXPERIMENTAL_MESH_SHADER_MULTIVIEW | PASSTHROUGH_SHADERS | SHADER_BARYCENTRICS | EXPERIMENTAL_MESH_SHADER_POINTS | MULTISAMPLE_ARRAY | EXPERIMENTAL_COOPERATIVE_MATRIX | MEMORY_DECORATION_COHERENT | UNRESTRICTED_BYTES_PER_ROW,
    ),
    features_webgpu: FeaturesWebGPU(
        CORE_FEATURES_AND_LIMITS | DEPTH_CLIP_CONTROL | DEPTH32FLOAT_STENCIL8 | TEXTURE_COMPRESSION_BC | TEXTURE_COMPRESSION_BC_SLICED_3D | TEXTURE_COMPRESSION_ETC2 | TEXTURE_COMPRESSION_ASTC | TEXTURE_COMPRESSION_ASTC_SLICED_3D | TIMESTAMP_QUERY | INDIRECT_FIRST_INSTANCE | SHADER_F16 | RG11B10UFLOAT_RENDERABLE | BGRA8UNORM_STORAGE | FLOAT32_FILTERABLE | FLOAT32_BLENDABLE | DUAL_SOURCE_BLENDING | CLIP_DISTANCES | IMMEDIATES | PRIMITIVE_INDEX | TEXTURE_COMPONENT_SWIZZLE,
    ),
}

Vertex formats wgpu allows for BLAS given the adapter's features: [Float32x3]

== 2. Ray query ==
device created with EXPERIMENTAL_RAY_QUERY and the adapter's full limits
Timing method: WALL-CLOCK. Each number is the median of 11 runs (2 warm-up runs discarded), measured from
command-encoder creation to the return of device.poll(wait). It includes wgpu CPU-side recording and validation.
Image: 1920x1080, 2073600 rays per primary dispatch. Tile: 100 x 100 units, instances on a row-major square grid.
MTLDevice.currentAllocatedSize at start: 80.9 MiB

---- BLAS 100k: 224x224 cells = 100352 triangles, 50625 vertices (Float32x3, Uint32 indices) ----
memory: create_blas (opaque) raised MTLDevice.currentAllocatedSize by 7.92 MiB; non-opaque by 7.92 MiB (device-wide counter, includes allocator rounding)
memory: after first build, counter moved -0.84 MiB (scratch is allocated per build and may already be freed)
BLAS build (opaque, PREFER_FAST_TRACE): first build 11.92 ms; median 3.00 ms (min 2.46, max 3.44) [wall-clock]
BLAS build (non-opaque geometry): median 2.15 ms [wall-clock]

  -- 100k triangles x K = 1 instances (1x1 grid, extent 100 units) --
  memory: create_tlas x2 raised counter 0.00 MiB; after first builds +0.00 MiB more
  TLAS build: first 3.31 ms; median 0.33 ms; refill 1 instances on CPU (0.00 ms once) + build median 0.35 ms [wall-clock]
  primary dispatch: median 1.66 ms [wall-clock]  (1247.3 Mrays/s)
  primary image: hit 87.4% of 2073600 px, t in [128.2, 191.9], 1 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  CPU check (primary, opaque BLAS): 2000 samples: CPU hit 1773, both hit 1773, hit/miss mismatches 0, max |dt| 5.168e-5, primitive index mismatches (among both hit) 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 1.98 ms [wall-clock]; occluded 1056846, lit 755460
  CPU check (shadow): 1773 samples with a primary hit: CPU says occluded 1039, GPU/CPU shadow disagreements 0
  candidate-path dispatch (accept even triangles, reject odd): median 2.06 ms [wall-clock]
  candidate image: hit 43.7% of 2073600 px, t in [128.2, 191.9], 1 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)
  CPU check (candidate, even triangles only): 2000 samples: CPU hit 869, both hit 869, hit/miss mismatches 0, max |dt| 4.948e-5, primitive index mismatches (among both hit) 0

  -- 100k triangles x K = 1000 instances (32x32 grid, extent 3200 units) --
  memory: create_tlas x2 raised counter 0.59 MiB; after first builds +0.00 MiB more
  TLAS build: first 1.73 ms; median 0.84 ms; refill 1000 instances on CPU (0.00 ms once) + build median 0.66 ms [wall-clock]
  primary dispatch: median 1.50 ms [wall-clock]  (1378.9 Mrays/s)
  primary image: hit 98.5% of 2073600 px, t in [2859.3, 4217.0], 502 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 1.91 ms [wall-clock]; occluded 1261427, lit 780802
  candidate-path dispatch (accept even triangles, reject odd): median 2.27 ms [wall-clock]
  candidate image: hit 49.6% of 2073600 px, t in [2859.6, 4216.6], 502 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)

  -- 100k triangles x K = 10000 instances (100x100 grid, extent 10000 units) --
  memory: create_tlas x2 raised counter 5.72 MiB; after first builds +0.00 MiB more
  TLAS build: first 2.06 ms; median 1.09 ms; refill 10000 instances on CPU (0.04 ms once) + build median 1.13 ms [wall-clock]
  primary dispatch: median 1.59 ms [wall-clock]  (1307.8 Mrays/s)
  primary image: hit 98.5% of 2073600 px, t in [8857.3, 13034.9], 4420 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 2.02 ms [wall-clock]; occluded 1263683, lit 779715
  candidate-path dispatch (accept even triangles, reject odd): median 2.38 ms [wall-clock]
  candidate image: hit 49.6% of 2073600 px, t in [8857.3, 13034.9], 4419 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)

  -- 100k triangles x K = 100000 instances (317x317 grid, extent 31700 units) --
  memory: create_tlas x2 raised counter 56.97 MiB; after first builds +0.00 MiB more
  TLAS build: first 7.26 ms; median 6.01 ms; refill 100000 instances on CPU (0.40 ms once) + build median 6.23 ms [wall-clock]
  primary dispatch: median 2.24 ms [wall-clock]  (925.3 Mrays/s)
  primary image: hit 98.5% of 2073600 px, t in [27991.9, 41164.6], 43000 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 2.11 ms [wall-clock]; occluded 1271170, lit 770533
  candidate-path dispatch (accept even triangles, reject odd): median 2.58 ms [wall-clock]
  candidate image: hit 49.6% of 2073600 px, t in [27991.9, 41154.8], 42988 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)

---- BLAS 1M: 707x707 cells = 999698 triangles, 501264 vertices (Float32x3, Uint32 indices) ----
memory: create_blas (opaque) raised MTLDevice.currentAllocatedSize by 78.80 MiB; non-opaque by 78.80 MiB (device-wide counter, includes allocator rounding)
memory: after first build, counter moved -17.20 MiB (scratch is allocated per build and may already be freed)
BLAS build (opaque, PREFER_FAST_TRACE): first build 18.77 ms; median 9.86 ms (min 9.72, max 9.98) [wall-clock]
BLAS build (non-opaque geometry): median 9.98 ms [wall-clock]

  -- 1M triangles x K = 1 instances (1x1 grid, extent 100 units) --
  memory: create_tlas x2 raised counter 0.00 MiB; after first builds +0.00 MiB more
  TLAS build: first 0.71 ms; median 0.32 ms; refill 1 instances on CPU (0.00 ms once) + build median 0.32 ms [wall-clock]
  primary dispatch: median 1.42 ms [wall-clock]  (1463.3 Mrays/s)
  primary image: hit 87.4% of 2073600 px, t in [128.2, 191.9], 1 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  CPU check (primary, opaque BLAS): 2000 samples: CPU hit 1773, both hit 1773, hit/miss mismatches 0, max |dt| 5.374e-5, primitive index mismatches (among both hit) 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 1.61 ms [wall-clock]; occluded 1056966, lit 755340
  CPU check (shadow): 1773 samples with a primary hit: CPU says occluded 1043, GPU/CPU shadow disagreements 1
  candidate-path dispatch (accept even triangles, reject odd): median 1.87 ms [wall-clock]
  candidate image: hit 43.7% of 2073600 px, t in [128.2, 191.9], 1 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)
  CPU check (candidate, even triangles only): 2000 samples: CPU hit 882, both hit 882, hit/miss mismatches 0, max |dt| 4.540e-5, primitive index mismatches (among both hit) 0

  -- 1M triangles x K = 1000 instances (32x32 grid, extent 3200 units) --
  memory: create_tlas x2 raised counter 0.59 MiB; after first builds +0.00 MiB more
  TLAS build: first 2.18 ms; median 0.69 ms; refill 1000 instances on CPU (0.00 ms once) + build median 0.68 ms [wall-clock]
  primary dispatch: median 1.76 ms [wall-clock]  (1180.0 Mrays/s)
  primary image: hit 98.5% of 2073600 px, t in [2859.3, 4217.0], 502 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 2.69 ms [wall-clock]; occluded 1261365, lit 780860
  candidate-path dispatch (accept even triangles, reject odd): median 2.57 ms [wall-clock]
  candidate image: hit 49.6% of 2073600 px, t in [2859.6, 4217.0], 502 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)

  -- 1M triangles x K = 10000 instances (100x100 grid, extent 10000 units) --
  memory: create_tlas x2 raised counter 5.72 MiB; after first builds +0.00 MiB more
  TLAS build: first 1.82 ms; median 1.18 ms; refill 10000 instances on CPU (0.04 ms once) + build median 1.21 ms [wall-clock]
  primary dispatch: median 1.93 ms [wall-clock]  (1075.9 Mrays/s)
  primary image: hit 98.5% of 2073600 px, t in [8857.3, 13034.9], 4420 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 2.87 ms [wall-clock]; occluded 1263402, lit 779989
  candidate-path dispatch (accept even triangles, reject odd): median 2.67 ms [wall-clock]
  candidate image: hit 49.6% of 2073600 px, t in [8857.3, 13032.9], 4418 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)

  -- 1M triangles x K = 100000 instances (317x317 grid, extent 31700 units) --
  memory: create_tlas x2 raised counter 56.97 MiB; after first builds +0.00 MiB more
  TLAS build: first 6.91 ms; median 6.54 ms; refill 100000 instances on CPU (0.44 ms once) + build median 6.94 ms [wall-clock]
  primary dispatch: median 2.08 ms [wall-clock]  (997.4 Mrays/s)
  primary image: hit 98.5% of 2073600 px, t in [27991.9, 41164.6], 43000 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  shadow dispatch (TERMINATE_ON_FIRST_HIT): median 2.85 ms [wall-clock]; occluded 1270740, lit 770952
  candidate-path dispatch (accept even triangles, reject odd): median 2.98 ms [wall-clock]
  candidate image: hit 49.5% of 2073600 px, t in [27992.0, 41149.4], 42981 distinct instances, instance index >= K: 0, hit point outside its instance tile: 0
  candidate image: hits reporting an odd primitive index: 0 (expected 0)

== 3. Format probes ==
Vertex formats allowed for BLAS on this device: [Float32x3]
Uint32 indices, 20000 triangles, 10201 vertices: validation error: None; first build 2.02 ms
Uint16 indices, same geometry: validation error: None; first build 1.33 ms
Uint16 vs Uint32 traced images identical (hit, t bits, primitive) in 2073600 of 2073600 pixels; hit pixels 1812326
create_blas with vertex_format Float16x4: Validation Error

Caused by:
  In Device::create_blas, label = 'heightfield'
    Provided format was not within allowed formats. Provided format: Float16x4. Allowed formats: [Float32x3]

create_blas with vertex_format Snorm16x4: Validation Error

Caused by:
  In Device::create_blas, label = 'heightfield'
    Provided format was not within allowed formats. Provided format: Snorm16x4. Allowed formats: [Float32x3]

create_blas with vertex_format Float32x2: Validation Error

Caused by:
  In Device::create_blas, label = 'heightfield'
    Provided format was not within allowed formats. Provided format: Float32x2. Allowed formats: [Float32x3]

ACCELERATION_STRUCTURE_BINDING_ARRAY supported by adapter: false; creating a bind group layout with a 4-element acceleration structure array: Validation Error

Caused by:
  In Device::create_bind_group_layout, label = 'tlas array'
    Binding 0 entry is invalid
      Features Features { features_wgpu: FeaturesWGPU(ACCELERATION_STRUCTURE_BINDING_ARRAY), features_webgpu: FeaturesWebGPU(0x0) } are required but not enabled on the device


== Summary (all wall-clock medians) ==
configurations whose first opaque primary image was all-miss (invalid until the TLAS was rebuilt): 0
BLAS 100k build            median      3.00 ms
100k tris K=1      TLAS build     0.33 ms | +refill     0.35 ms | primary     1.66 ms | shadow     1.98 ms | candidate     2.06 ms
100k tris K=1000   TLAS build     0.84 ms | +refill     0.66 ms | primary     1.50 ms | shadow     1.91 ms | candidate     2.27 ms
100k tris K=10000  TLAS build     1.09 ms | +refill     1.13 ms | primary     1.59 ms | shadow     2.02 ms | candidate     2.38 ms
100k tris K=100000 TLAS build     6.01 ms | +refill     6.23 ms | primary     2.24 ms | shadow     2.11 ms | candidate     2.58 ms
BLAS   1M build            median      9.86 ms
  1M tris K=1      TLAS build     0.32 ms | +refill     0.32 ms | primary     1.42 ms | shadow     1.61 ms | candidate     1.87 ms
  1M tris K=1000   TLAS build     0.69 ms | +refill     0.68 ms | primary     1.76 ms | shadow     2.69 ms | candidate     2.57 ms
  1M tris K=10000  TLAS build     1.18 ms | +refill     1.21 ms | primary     1.93 ms | shadow     2.87 ms | candidate     2.67 ms
  1M tris K=100000 TLAS build     6.54 ms | +refill     6.94 ms | primary     2.08 ms | shadow     2.85 ms | candidate     2.98 ms

MTLDevice.currentAllocatedSize at end: 87.1 MiB (start 80.9 MiB)
```

## Anomaly: a silent all-miss image (intermittent)

For 1M triangles x K = 1000 the opaque primary dispatch sometimes returns an image in which every ray missed, with no wgpu validation error and exit code 0. The run embedded above happened not to show it (its summary line reports 0 such configurations).

Measured rate: the final default-command run above was clean; 12 further default-command runs, taken afterwards, showed it in 6 (so 6 of 13 runs with the finished program). Earlier in development, 7 of 8 default-order full runs showed it and every `RQ_KS=1,1000` run showed it (order: 100k K=1, 100k K=1000, 1M K=1, 1M K=1000). Runs that skipped the 100k stage did not (`RQ_TRIS=1M RQ_KS=1000,500,2000,1000,1`, `RQ_TRIS=1M RQ_KS=1,1000`, and a run with `RQ_KS=1000` only). Only this one configuration was ever affected, and only in the opaque-TLAS primary pass. 100k-triangle configurations never showed it. The program detects an all-miss opaque image, prints a diagnosis, rebuilds, and re-times, so the timing table is from valid images; the all-miss dispatch itself took about 1.6 ms and is excluded.

What the diagnosis shows (output of one affected run below, then `RQ_PROBE=1`):

- Every trace of that TLAS missed (all 13 timing dispatches and the re-dispatch in (a)) until a TLAS build was submitted after a trace had been issued; after that build it traced correctly (b), and it stayed correct for 40 build+dispatch cycles, with or without refilling the instances (f).
- Building the TLAS many times before the first trace did not prevent it (normal runs do 26 builds first). Building 1 to 50 times in a row with no trace between them, after recovery, never re-triggered it (g). So the count of builds is not what matters; the trace-then-build order appears to be.
- The BLAS was not the problem: rebuilding the TLAS alone (b) fixed it, and the same BLAS traced correctly in K = 1 and in K = 1000 after the rebuild. The candidate-path shader on the same TLAS also returned hits after the rebuild (e).
- I did not find the cause. From reading `wgpu-hal-31.0.1/src/metal/command.rs` only: wgpu creates a fresh Metal residency set containing the BLASes for each submission (`set_acceleration_structure_dependencies`). That is a lead, not a verified explanation. Whether a new bind group alone recovers it was not tested in isolation.

```text
  -- 1M triangles x K = 1000 instances (32x32 grid, extent 3200 units) --
  memory: create_tlas x2 raised counter 0.59 MiB; after first builds +0.00 MiB more
  TLAS build: first 1.84 ms; median 0.47 ms; refill 1000 instances on CPU (0.00 ms once) + build median 0.43 ms [wall-clock]
  primary dispatch (INVALID, every ray missed): median 1.64 ms [wall-clock]
  ANOMALY: the opaque-TLAS primary image has zero hits. Diagnosing:
    (a) dispatch again, same TLAS and bind group: 0 hits
    (b) rebuild the TLAS, dispatch again: 2042225 hits
    (c) new bind group on the same TLAS: 2042225 hits
    (d) rebuild the BLAS, then the TLAS, dispatch again: 2042225 hits
    (e) candidate-path shader on the same (opaque) TLAS: 2042225 hits
    (g) 1 consecutive TLAS builds with no trace in between, then dispatch: 2042225 hits
    (g) 2 consecutive TLAS builds with no trace in between, then dispatch: 2042225 hits
    (g) 5 consecutive TLAS builds with no trace in between, then dispatch: 2042225 hits
    (g) 10 consecutive TLAS builds with no trace in between, then dispatch: 2042225 hits
    (g) 26 consecutive TLAS builds with no trace in between, then dispatch: 2042225 hits
    (g) 50 consecutive TLAS builds with no trace in between, then dispatch: 2042225 hits
    (f) 40 x [build TLAS, dispatch], 1 = image has hits: 1111111111111111111111111111111111111111
    (f) 40 x [refill instances, build TLAS, dispatch], 1 = image has hits: 1111111111111111111111111111111111111111
  re-timed after recovery:
```

`RQ_PROBE=1 RQ_KS=1,1000` (a trace after each TLAS stage; 1M triangles only shown):

```text
    probe after first build: 1812306 hits
    probe after warm-up builds: 1812306 hits
    probe after timed builds: 1812306 hits
    probe after refill+build loop: 1812306 hits
  -- 1M triangles x K = 1000 instances (32x32 grid, extent 3200 units) --
    probe after first build: 0 hits
    probe after warm-up builds: 2042225 hits
    probe after timed builds: 2042225 hits
    probe after refill+build loop: 2042225 hits
```

## What this means (restricted to what was measured)

- Hardware ray query works through wgpu 31 on this machine: `EXPERIMENTAL_RAY_QUERY` is supported, the device opens with it, and traced results match a CPU reference (K = 1: 0 hit/miss mismatches in 2,000 samples at both triangle counts, max |dt| about 5e-5, 0 primitive-index mismatches).
- It is not reliable out of the box: one configuration (1M triangles, K = 1000) returned an all-miss image with no error in 6 of 13 runs of the finished program, until the TLAS was rebuilt after a trace. Any use must validate or tolerate this. Cause not found.
- Timings (wall-clock medians, this scene only: coherent camera, identical instances, simple heightfield): BLAS build about 2-3 ms at 100k triangles and about 10 ms at 1M; TLAS build 0.3 ms (K=1) to about 6 ms (K=100,000); a 1920x1080 primary dispatch 1.4-2.4 ms in all configurations; shadow dispatch 1.6-2.9 ms. A dispatch that was entirely misses took about the same time as hitting dispatches (1.6 ms), so a fixed overhead is a large part of these small numbers. Do not extrapolate to incoherent rays or heavier shading: not measured.
- TLAS rebuild cost for moving scenes scales roughly linearly past K = 10,000 (1.1 ms to about 6 ms at 100,000); CPU refill of 100,000 instances took about 0.4 ms of that.
- The candidate path exists and works: shader-side accept/reject of triangle candidates matched the CPU reference (0 mismatches, 0 odd-primitive hits in every configuration). Costs about 0.3-1.0 ms more than the opaque path here.
- BLAS vertex format is `Float32x3` only on this adapter; `EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS` is unsupported on Metal and `create_blas` rejects 16-bit formats with a validation error. `Uint16` and `Uint32` index formats both work (identical images).
- Acceleration-structure binding arrays are not available on this adapter (`ACCELERATION_STRUCTURE_BINDING_ARRAY` unsupported; `max_binding_array_acceleration_structure_elements_per_shader_stage` = 0). The source documents that feature as Vulkan and DX12 only.
- Buffer slots are shared: `max_buffers_and_acceleration_structures_per_shader_stage` = 29 and `max_acceleration_structures_per_shader_stage` = 29 (not 1), equal to the storage and uniform buffer limits. Per the wgpu source, this is Metal's single buffer table.
- Limits that matter for bindless: `max_bind_groups` 8, `max_binding_array_elements_per_shader_stage` 1,000,000, sampler arrays 500,000, `max_storage_textures_per_shader_stage` 32, `max_sampled_textures_per_shader_stage` 96, `max_samplers_per_shader_stage` 16.
- Memory (indirect, not an API value): wgpu 31 exposes no acceleration-structure size query. `MTLDevice.currentAllocatedSize` rose by 7.92 MiB for a 100k-triangle BLAS and 78.80 MiB for 1M (about 79 bytes per triangle, unoptimised and uncompacted, device-wide counter) and by about 28 MiB per 100,000-instance TLAS. Treat as rough. The counter fell by 0.84 and 17.20 MiB after the first build, which I did not explain.

## Not measured

- GPU-side execution time (no timestamps), incoherent rays (diffuse GI, AO), heavier shading, moving geometry with BLAS refit (wgpu documents update as unimplemented), BLAS compaction, many distinct BLASes, skinned or deforming meshes, `EXPERIMENTAL_RAY_HIT_VERTEX_RETURN` (unsupported here), ray tracing pipelines (unsupported here), AABB/procedural geometry, memory pressure, long-running stability, and any backend other than Metal on this one machine.
- The shadow check at 1M triangles showed 1 disagreement in 1,773 samples with the CPU (f32 GPU against f64 CPU on a borderline ray); not investigated further.
- The wgpu feature is named experimental and its own documentation warns of bugs and breaking changes.

## Source facts (wgpu 31.0.1 / naga 31.0.1 as pinned)

- WGSL enable directive: `enable wgpu_ray_query;` (`wgpu_ray_query_vertex_return` is separate). Functions present in naga's WGSL front end: `rayQueryInitialize`, `rayQueryProceed`, `rayQueryGetCommittedIntersection`, `rayQueryGetCandidateIntersection`, `rayQueryConfirmIntersection`, `rayQueryGenerateIntersection` (for AABB candidates), `rayQueryTerminate`. Ray flags include `RAY_FLAG_TERMINATE_ON_FIRST_HIT`, `RAY_FLAG_FORCE_OPAQUE`, `RAY_FLAG_FORCE_NO_OPAQUE`, culling flags.
- Device opt-in: `DeviceDescriptor { experimental_features: unsafe { ExperimentalFeatures::enabled() }, .. }`.
- API: `Device::create_blas`, `Device::create_tlas`, `CommandEncoder::build_acceleration_structures`, `Tlas` indexed by instance, `TlasInstance::new(blas, transform_3x4, custom_data_24bit, mask, intersection_index, flags)`, `BindingType::AccelerationStructure`, buffers need `BufferUsages::BLAS_INPUT`.
