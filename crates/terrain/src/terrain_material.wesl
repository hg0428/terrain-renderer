// Elevation and slope are the first procedural material inputs for the terrain.
import terrain::surface::TerrainSurface;
import material::noise::{material_filter_weight, material_noise3};
import material::rock::{RockDescriptorGpu, RockMicroRelief, evaluate_rock_surface};
import material::snow::{SnowState, SnowCover, SnowForm, SnowSurfaceDetail, snow_apply_detail, snow_surface_relief, snow_optics, snow_default_optics_params};
import shaders::surface::{Dual3, dual3, PROFILE_COAT, PROFILE_FUZZ, SurfaceInput, SurfaceSample, surface_default};

fn regional(input: SurfaceInput, radial: vec3f, terrain: TerrainSurface, authored: bool) -> SurfaceSample {
    let height = terrain.ground_m;
    let slope = 1.0 - clamp(dot(input.normal, radial), 0.0, 1.0);
    let high_rock = max(smoothstep(1500.0, 3200.0, height), smoothstep(0.04, 0.27, slope));
    let legacy_snow = smoothstep(2800.0, 4100.0, height) * (1.0 - smoothstep(0.10, 0.32, slope));
    // Only elevation-only assets infer snow from slope. Authored zero is bare.
    let snow = select(legacy_snow, 0.0, authored);
    let grass = vec3f(0.078, 0.115, 0.048);
    let rock = vec3f(0.16, 0.14, 0.115);
    let land = mix(mix(grass, rock, high_rock), vec3f(0.78, 0.83, 0.89), snow);
    let ocean_basin = mix(vec3f(0.009, 0.019, 0.045), vec3f(0.025, 0.055, 0.074), smoothstep(-5000.0, 0.0, height));
    var surface = surface_default(input.position.v, input.normal, input.tangent.xyz);
    surface.base.color = mix(ocean_basin, land, smoothstep(-5.0, 5.0, height));
    surface.base.diffuse_roughness = 0.65;
    surface.base.specular_roughness = 0.75;
    return surface;
}

fn limestone_bedding() -> vec3f {
    return normalize(vec3f(0.09, -0.14, 1.0));
}

// Resolve mixed snow and exposed rock below the simulation grid. Each band
// transfers at most min(area, 1-area) between the two sides of a symmetric
// noise field. Independent seeds preserve the expected covered fraction at
// each scale. A pixel integrates the crossing using the local noise gradient.
fn snow_pockets(point: Dual3, mean: f32, weight: f32, bedding_in: vec3f) -> f32 {
    if weight <= 0.001 || mean <= 0.001 || mean >= 0.999 {
        return mean;
    }
    var area = mean;
    // Flatten pockets along bedding planes. Use the same local frame and dip
    // as the rock below, including when the substrate shader is skipped.
    let bedding = select(vec3f(0.0, 0.0, 1.0), normalize(bedding_in), dot(bedding_in, bedding_in) > 1e-12);
    let stretch = mat3x3f(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1)) +
        mat3x3f(bedding * bedding.x, bedding * bedding.y, bedding * bedding.z) * 3.0;
    let p = stretch * point.v;
    let dx = stretch * point.dx;
    let dy = stretch * point.dy;
    let pixel = max(length(dx), length(dy));
    var spacing = 4.0;
    for (var band = 0u; band < 3u; band++) {
        let resolved = weight * material_filter_weight(spacing, pixel);
        if resolved <= 0.0 || area <= 0.0 || area >= 1.0 { break; }
        let field = material_noise3(p / spacing, 0x708abc13u + band * 0x291cf543u);
        let gradient = field.gradient / spacing;
        let width = abs(dot(gradient, dx)) + abs(dot(gradient, dy));
        // Crisp snow pillow edges on limestone shelves: pixel-footprint antialiased up close,
        // avoiding blurry grey airbrush transitions where snow meets bare rock.
        let half_width = max(0.028 + 0.016 * f32(band), 0.55 * width);
        let side = 2.0 * smoothstep(-half_width, half_width, field.value - 0.5) - 1.0;
        area += min(area, 1.0 - area) * side * resolved;
        spacing *= 0.4;
    }
    return saturate(area);
}

// Far-field alpine conifer forest and treeline coverage (snow-panorama element #7).
// Uses domain-warped contour-aligned noise and slope/aspect modulation to avoid round noise blobs.
// Returns (forest_cover, canopy_variation) in [0, 1].
fn alpine_conifer_cover(point: Dual3, height_m: f32, cos_slope: f32, normal_local: vec3f, pixel: f32) -> vec2f {
    // Fast early-out above treeline or on steep cliffs (saves 4 3D noise calls on all high peaks).
    if height_m > 1920.0 || height_m < 380.0 || cos_slope < 0.62 {
        return vec2f(0.0, 0.5);
    }
    // Valley floor scale cues (element #8): subtle scattered dark hedgerows/tree clumps on flat valley floors.
    if cos_slope > 0.965 && height_m < 1150.0 {
        let speck_w = material_filter_weight(20.0, pixel);
        if speck_w <= 0.01 {
            return vec2f(0.0, 0.5);
        }
        let s1 = material_noise3(point.v / 62.0, 0x7f4a7c15u).value;
        let s2 = material_noise3(point.v / 16.0, 0x9e3779b9u).value;
        let hedgerow = smoothstep(0.75, 0.85, s1 * 0.52 + s2 * 0.48) * speck_w;
        return vec2f(hedgerow * 0.78, s2);
    }
    // Domain-warp along contours and drainage lines so forest stands follow topography, not round blobs.
    let warp_n = material_noise3(point.v / 480.0, 0x3b71a249u);
    let warped = vec3f(
        point.v.x + (warp_n.value - 0.5) * 260.0 + warp_n.gradient.y * 140.0,
        point.v.y - (warp_n.value - 0.5) * 260.0 + warp_n.gradient.x * 140.0,
        height_m * 2.6,
    );
    let stand_macro = material_noise3(warped / 340.0, 0x61c88647u).value;
    let mid_w = material_filter_weight(58.0, pixel);
    let stand_mid = select(0.5, material_noise3(warped / 72.0, 0x51a7c31du).value, mid_w > 0.01);
    let edge_w = material_filter_weight(18.0, pixel);
    let edge_n = select(0.5, material_noise3(point.v / 20.0, 0x9e3779b9u).value, edge_w > 0.01);
    let crown_w = material_filter_weight(6.5, pixel);
    let crown_n = select(0.5, material_noise3(point.v / 6.5, 0x27d4eb2du).value, crown_w > 0.01);

    // North-facing / shaded flanks carry slightly higher treeline and denser spruce stands.
    let northness = clamp(normal_local.y, -1.0, 1.0);
    let treeline = 1660.0 + (warp_n.value - 0.5) * 260.0 + (stand_macro - 0.5) * 140.0 + northness * 75.0;
    let alt_mask = (1.0 - smoothstep(treeline - 110.0, treeline + 45.0, height_m))
        * smoothstep(420.0, 560.0, height_m);
    // Conifers cling to moderate mountain flanks, avoiding vertical cliffs and flat valley meadows.
    let slope_mask = smoothstep(0.67, 0.80, cos_slope) * (1.0 - smoothstep(0.955, 0.985, cos_slope));
    // Feathery fractal treeline edge: pixel-antialiased transition avoids chunky dark blobs at distance.
    let density_field = stand_macro * 0.40
        + mix(0.5, stand_mid, mid_w) * 0.25
        + mix(0.5, edge_n, edge_w) * 0.20
        + mix(0.5, crown_n, crown_w) * 0.15
        + northness * 0.06;
    let half_band = clamp(0.036 + pixel * 0.0026, 0.036, 0.095);
    let clearing = smoothstep(0.51 - half_band, 0.51 + half_band, density_field);
    let cover = saturate(alt_mask * slope_mask * clearing);
    // Pack high-frequency crown variation in y for snow-dusted tips & 3D canopy shading.
    return vec2f(cover, mix(edge_n, crown_n, crown_w));
}

// Synthesized winter snow coverage & depth for wide-area alpine regions without an offline bake.
// Preserves snow on horizontal limestone bedding ledges while shedding off steep cliff faces.
fn alpine_winter_snow(point: Dual3, height_m: f32, cos_slope: f32, pixel: f32, bedding_in: vec3f) -> vec2f {
    // Winter snowline reaches down into alpine valleys (~420 m).
    let alt_snow = smoothstep(400.0, 650.0, height_m);
    if alt_snow <= 0.001 {
        return vec2f(0.0, 0.0);
    }
    // Flat snowfields are always fully covered: skip cliff/ledge noise.
    if cos_slope > 0.93 {
        let depth_m = alt_snow * mix(0.6, 2.2, smoothstep(650.0, 2400.0, height_m));
        return vec2f(alt_snow, depth_m);
    }
    let bedding = select(vec3f(0.0, 0.0, 1.0), normalize(bedding_in), dot(bedding_in, bedding_in) > 1e-12);
    let strata_phase = dot(point.v, bedding) / 14.0;
    let ledge_n = material_noise3(vec3f(point.v.xy / 82.0, strata_phase), 0x41c64e6du).value;
    let fine_ledge_w = material_filter_weight(18.0, pixel);
    let fine_ledge = select(
        0.5,
        material_noise3(vec3f(point.v.xy / 22.0, dot(point.v, bedding) / 4.8), 0x85ebca6bu).value,
        fine_ledge_w > 0.01,
    );
    let micro_ledge_w = material_filter_weight(7.0, pixel);
    let micro_ledge = select(
        0.5,
        material_noise3(vec3f(point.v.xy / 9.5, dot(point.v, bedding) / 2.4), 0x27d4eb2du).value,
        micro_ledge_w > 0.01,
    );
    let drift_n = material_noise3(point.v / 320.0, 0x517cc1b7u).value;
    // Steep alpine cliffs shed snow above ~36-40 deg, while horizontal limestone ledges hold crisp
    // bands of snow. Pixel-aware transition width keeps distant rock/snow boundaries razor-crisp.
    let ledge_boost = (ledge_n - 0.5) * 0.19
        + (mix(0.5, fine_ledge, fine_ledge_w) - 0.5) * 0.15
        + (mix(0.5, micro_ledge, micro_ledge_w) - 0.5) * 0.10;
    let cliff_threshold = 0.790 + (drift_n - 0.5) * 0.075 - ledge_boost;
    let edge_w = clamp(0.018 + pixel * 0.00055, 0.018, 0.048);
    let slope_snow = smoothstep(cliff_threshold - edge_w, cliff_threshold + edge_w, cos_slope);
    let coverage = saturate(slope_snow * alt_snow);
    let depth_m = coverage * mix(0.5, 2.4, smoothstep(650.0, 2400.0, height_m)) * (0.7 + 0.6 * drift_n);
    return vec2f(coverage, depth_m);
}

// Multi-scale non-uniform tactile snow relief from 5 cm underfoot to 35 km distant peaks:
// - Patchy snow-type variation (wind-scoured satin slab vs soft matte powder pillows)
// - Macro alpine drift/couloir structure (50-160 m) so distant snowfields never look uniform
// - Ridged/faceted eroded sastrugi scoops (2.5-7 m) without periodic sine stripes
// - Local strength for the shared filtered powder model
struct TerrainEval {
    sample: SurfaceSample,
    rock_cavity: f32,
    // Stepped-bed/fracture micro-relief in render space for directional micro-shadowing in the
    // terrain light response; zeroed where no near rock detail is evaluated.
    micro: RockMicroRelief,
}

fn micro_relief_none() -> RockMicroRelief {
    return RockMicroRelief(0.0, 1.0, 0.5, 0.0, vec3f(0.0, 0.0, 1.0));
}

fn evaluate_terrain_with_cavity(
    input: SurfaceInput, radial: vec3f, terrain: TerrainSurface, authored: bool,
    offset: Dual3, covered: f32, axes: mat3x3f, anchor: vec3f, radius_m: f32,
    rock_desc: RockDescriptorGpu, snow_form: SnowForm, sample_offset_px: vec2f,
) -> TerrainEval {
    var sample = regional(input, radial, terrain, authored);
    if !authored && radius_m <= 0.0 { return TerrainEval(sample, 1.0, micro_relief_none()); }

    // Even without a local detail frame, authored columns use the same optics.
    let up = normalize(select(vec3f(0,0,1), anchor, radius_m > 0.0));
    let pole = select(vec3f(0,0,1), vec3f(1,0,0), abs(up.z) > 0.999999);
    let east = normalize(cross(pole, up));
    let basis = mat3x3f(east, cross(up, east), up);
    let render = axes * basis;
    let local = transpose(basis);
    let point = dual3(local * offset.v, local * offset.dx, local * offset.dy);
    let pixel = max(length(point.dx), length(point.dy));
    var weight = 0.0;
    if radius_m > 0.0 {
        weight = 1.0 - smoothstep(0.8 * radius_m, radius_m, length(point.v));
    }
    if !authored && weight <= 0.0 { return TerrainEval(sample, 1.0, micro_relief_none()); }

    var shape = input;
    shape.normal = transpose(render) * input.normal;
    shape.tangent = vec4f(transpose(render) * input.tangent.xyz, input.tangent.w);
    shape.view_dir = transpose(render) * input.view_dir;

    let cos_slope = max(dot(input.normal, radial), 0.0);
    // Far-field conifer forest on middle slopes below treeline (active in alpine regions).
    var forest_cover = 0.0;
    if radius_m > 0.0 && weight > 0.0 {
        let fc = alpine_conifer_cover(point, terrain.ground_m, cos_slope, shape.normal, pixel);
        forest_cover = fc.x * weight;
        if forest_cover > 0.01 {
            // Deep alpine spruce needles with subtle winter snow-dusting on upper canopy crowns
            // and 3D crown-cluster normal relief so forests never read as flat dark ink patches.
            let spruce_dark = vec3f(0.010, 0.020, 0.015);
            let spruce_mid = vec3f(0.028, 0.044, 0.028);
            let snow_dust = smoothstep(0.64, 0.92, fc.y) * smoothstep(1050.0, 1550.0, terrain.ground_m) * 0.32;
            let tree_col = mix(mix(spruce_dark, spruce_mid, fc.y), vec3f(0.68, 0.74, 0.80), snow_dust);
            sample.base.color = mix(sample.base.color, tree_col, forest_cover);
            sample.base.diffuse_roughness = mix(sample.base.diffuse_roughness, 0.96, forest_cover);
            sample.base.specular_roughness = mix(sample.base.specular_roughness, 0.95, forest_cover);
            sample.base.specular_weight = mix(sample.base.specular_weight, 0.08, forest_cover);
            // Multi-scale conifer canopy bump (cluster + individual spruce crowns).
            let canopy_w = forest_cover * material_filter_weight(10.0, pixel);
            if canopy_w > 0.01 {
                let cn1 = material_noise3(point.v / 14.0, 0x3c6ef372u);
                let cn2 = material_noise3(point.v / 5.5, 0x85ebca6bu);
                let g = (cn1.gradient * 0.34 + cn2.gradient * 0.24 * material_filter_weight(5.5, pixel)) * canopy_w;
                let n = normalize(shape.normal - (g - shape.normal * dot(g, shape.normal)));
                sample.geom.normal = normalize(mix(sample.geom.normal, render * n, canopy_w));
            }
        }
    }

    // Depth is an area mean. Preserve volume across mixed triangles without
    // diluting grain radius or extending an opaque film to the last bare vertex.
    // Authored assets carry cooked snow wherever they have terrain: the fine cook near the camera
    // and the coarse climate cook (snow sequence C) across the regional rasters, so cooked bare
    // ground stays bare. Only unauthored terrain still uses the shader estimate (deleted in D).
    var s = terrain.snow;
    var mean = clamp(covered, 0.0, 1.0);
    if !authored {
        if forest_cover < 0.96 {
            let ws = alpine_winter_snow(point, terrain.ground_m, cos_slope, pixel, rock_desc.bedding_normal);
            let synth_mean = saturate(ws.x * (1.0 - forest_cover * 0.94)) * weight;
            let synth_depth = ws.y * (1.0 - forest_cover * 0.88);
            mean = synth_mean;
            s.depth_m = synth_depth;
            s.density_kg_m3 = 320.0;
            s.grain_radius_m = 0.00022;
            s.crust = 0.22;
        } else {
            mean = 0.0;
            s.depth_m = 0.0;
        }
    } else {
        // Canopy hides the ground snow beneath it; the crowns carry their own dusting above.
        mean *= 1.0 - forest_cover * 0.94;
    }
    let detail_weight = weight * (1.0 - smoothstep(18.0, 60.0, pixel));
    let area = snow_pockets(point, mean, detail_weight, rock_desc.bedding_normal);
    if area > 0.0 && s.depth_m > 0.0 {
        let state = SnowState(s.depth_m, s.density_kg_m3, s.grain_radius_m, s.crust);
        let safe_mean = max(mean, 1e-4);
        let cover = SnowCover(area, s.depth_m * cos_slope / safe_mean);
        // The material point is only metre-accurate inside the regional frame; relief fades
        // out with it at the region's edge.
        let optics = snow_optics(state, snow_default_optics_params());
        var detail = SnowSurfaceDetail(shape.normal, shape.normal, 0.0, 0.0, array<vec4f, 4>(), vec4f(0.0));
        if weight > 0.0 {
            detail = snow_surface_relief(point, shape.normal, state, snow_form, cover.covered_depth_m * weight, optics.scattering, sample_offset_px);
        }
        detail.normal = render * detail.normal;
        detail.volume_normal = render * detail.volume_normal;
        for (var i = 0u; i < 4u; i++) {
            detail.facet[i] = vec4f(render * detail.facet[i].xyz, detail.facet[i].w);
        }
        sample = snow_apply_detail(sample, optics, cover, detail, 0u);
    }

    // A conservative upper bound on substrate transmission from the
    // nonabsorbing slab limit. Fade costly rock detail when snow is optically thick
    // so deep snow never leaks rock fracture cavities into skylight.
    let e = sample.env0;
    let through = (1.0 - e.coverage) + e.coverage / (1.0 + e.scattering * e.thickness);
    let bare_rock_mask = 1.0 - forest_cover;
    let rock_weight = weight * bare_rock_mask * smoothstep(0.025, 0.09, through);
    var rock_cavity = 1.0;
    var micro = micro_relief_none();
    if rock_weight > 0.0 {
        let rock_detail_fade = 1.0 - smoothstep(45.0, 140.0, pixel);
        if rock_detail_fade > 0.01 {
            var desc = rock_desc;
            desc.grain_octaves = min(desc.grain_octaves, select(2u, 1u, pixel > 8.0));
            let eval_r = evaluate_rock_surface(shape, point, desc);
            let rock = eval_r.sample;
            let rw = rock_weight * rock_detail_fade;
            let rn = vec3f(rock.geom.normal.x, rock.geom.normal.y, rock.geom.normal.z);
            let n = normalize(mix(input.normal, render * rn, rw));
            let t = input.tangent.xyz;
            sample.geom.normal = n;
            sample.geom.tangent = normalize(t - n * dot(t, n));
            sample.base.color = mix(sample.base.color, rock.base.color, rw);
            sample.base.diffuse_roughness = mix(sample.base.diffuse_roughness, rock.base.diffuse_roughness, rw);
            sample.base.specular_roughness = mix(sample.base.specular_roughness, rock.base.specular_roughness, rw);
            sample.base.specular_ior = mix(sample.base.specular_ior, rock.base.specular_ior, rw);
            sample.base.specular_anisotropy = mix(sample.base.specular_anisotropy, rock.base.specular_anisotropy, rw);
            sample.base.porosity = mix(sample.base.porosity, rock.base.porosity, rw);
            if (rock.profile & PROFILE_COAT) != 0u {
                let rcn = vec3f(rock.geom.coat_normal.x, rock.geom.coat_normal.y, rock.geom.coat_normal.z);
                sample.profile |= PROFILE_COAT;
                sample.coat.weight = mix(sample.coat.weight, rock.coat.weight, rw);
                sample.coat.color = rock.coat.color;
                sample.coat.roughness = rock.coat.roughness;
                sample.coat.ior = rock.coat.ior;
                sample.coat.darkening = rock.coat.darkening;
                sample.coat.anisotropy = 0.0;
                sample.geom.coat_normal = normalize(mix(input.normal, render * rcn, rw));
            }
            if (rock.profile & PROFILE_FUZZ) != 0u {
                sample.profile |= PROFILE_FUZZ;
                sample.fuzz.weight = mix(sample.fuzz.weight, rock.fuzz.weight, rw);
                sample.fuzz.color = rock.fuzz.color;
                sample.fuzz.roughness = rock.fuzz.roughness;
            }
            rock_cavity = mix(1.0, eval_r.cavity, rw);
            // Relief parameters rotate into render space exactly like the shading normal and
            // fade with the rock weight so distant or snow-buried rock loses directional
            // micro-shadowing smoothly rather than popping.
            micro = eval_r.micro;
            micro.bn = render * micro.bn;
            micro.bed_h *= rw;
            micro.crevice *= rw;
        } else {
            // Far-field rock base response without high-frequency noise cost.
            var far_col = rock_desc.base_color;
            var far_rough = clamp(rock_desc.roughness + 0.12, 0.0, 1.0);
            if rock_desc.moss > 0.001 {
                let far_moss = saturate(rock_desc.moss * smoothstep(0.28, 0.78, cos_slope) * 0.75);
                far_col = mix(far_col, vec3f(0.085, 0.120, 0.035), far_moss);
                far_rough = mix(far_rough, 0.94, far_moss);
            }
            if rock_desc.wetness > 0.001 {
                let damp = saturate(rock_desc.wetness * 1.35);
                far_col *= vec3f(mix(1.0, mix(1.0, 0.22, rock_desc.porosity), damp));
                far_rough = mix(far_rough, clamp(far_rough * 0.65, 0.12, 0.75), damp * 0.5);
                sample.profile |= PROFILE_COAT;
                sample.coat.weight = mix(sample.coat.weight, smoothstep(0.08, 0.75, rock_desc.wetness), rock_weight);
                sample.coat.color = vec3f(1.0);
                sample.coat.roughness = 0.24;
                sample.coat.ior = 1.333;
                sample.coat.darkening = 0.55;
                sample.coat.anisotropy = 0.0;
                sample.geom.coat_normal = input.normal;
            }
            sample.base.color = mix(sample.base.color, far_col, rock_weight);
            sample.base.diffuse_roughness = mix(sample.base.diffuse_roughness, rock_desc.diffuse_roughness, rock_weight);
            sample.base.specular_roughness = mix(sample.base.specular_roughness, far_rough, rock_weight);
            sample.base.specular_ior = mix(sample.base.specular_ior, rock_desc.specular_ior, rock_weight);
            sample.base.porosity = mix(sample.base.porosity, rock_desc.porosity, rock_weight);
        }
    }
    return TerrainEval(sample, rock_cavity, micro);
}

fn evaluate_terrain(
    input: SurfaceInput, radial: vec3f, terrain: TerrainSurface, authored: bool,
    offset: Dual3, covered: f32, axes: mat3x3f, anchor: vec3f, radius_m: f32,
    rock_desc: RockDescriptorGpu, snow_form: SnowForm,
) -> SurfaceSample {
    return evaluate_terrain_with_cavity(
        input, radial, terrain, authored, offset, covered, axes, anchor, radius_m, rock_desc, snow_form, vec2f(0.0),
    ).sample;
}

// At a silhouette the smooth normal can turn away before the actual triangle does. Keeps the
// one-sided BRDF in the visible hemisphere of `v` without changing slope-based coverage or
// flipping the lighting. The raster fragment shader and the path tracer's hit both apply it.
fn face_viewer(sample_in: SurfaceSample, v: vec3f) -> SurfaceSample {
    var sample = sample_in;
    let n = sample.geom.normal;
    let facing = dot(n, v);
    if facing < 1e-4 {
        let corrected = normalize(n + v * (1e-4 - facing));
        let t = sample.geom.tangent;
        sample.geom.normal = corrected;
        // Rotate the tangent with the normal. At the antipode the rotation
        // axis is ambiguous, but projecting the old tangent remains stable.
        let denom = 1.0 + dot(n, corrected);
        if denom < 1e-4 {
            sample.geom.tangent = normalize(t - corrected * dot(t, corrected));
        } else {
            sample.geom.tangent = normalize(t - (n + corrected) * (dot(t, corrected) / denom));
        }
    }
    if sample.env0.coverage > 0.0 {
        let ns = sample.env0.normal;
        sample.env0.normal = normalize(ns + v * max(0.0, 1e-4 - dot(ns, v)));
    }
    return sample;
}
