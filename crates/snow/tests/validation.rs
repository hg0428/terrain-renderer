//! Integration evidence for the snow producer contract. These are quantitative gate tests, not
//! visual assertions; rendered reference captures are produced separately by the lab viewer.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use snow::bake::{SnowBakeOptions, bake_snow_surface};
use snow::grid::{DEFAULT_RADIUS_M, GeoCrop, GeoFrame, GeoProjection, TerrainGrid};
use snow::io::{read_snow_grid, write_snow_grid};
use snow::partition::regular_partitions;
use snow::simulator::simulate;
use snow::state::{SnowColumns, SnowGrid};
use snow::synthetic::{piste_validation_grid, ridge_test_grid};
use snow::weather::{
    GravityEvent, RippleEvent, SettleEvent, SnowfallEvent, TracksEvent, WeatherEvent,
    WeatherScenario, WindEvent,
};

fn flat_grid(width: usize, height: usize, spacing: f64) -> TerrainGrid {
    flat_grid_at(width, height, spacing, 11.65, 46.45)
}

fn flat_grid_at(
    width: usize,
    height: usize,
    spacing: f64,
    centre_lon: f64,
    centre_lat: f64,
) -> TerrainGrid {
    let projection = GeoProjection::new(DEFAULT_RADIUS_M, centre_lon, centre_lat).unwrap();
    let x0 = -0.5 * width as f64 * spacing;
    let y0 = -0.5 * height as f64 * spacing;
    let (west, south) = projection.inverse(x0, y0);
    let (east, north) = projection.inverse(-x0, -y0);
    TerrainGrid::new(
        width,
        height,
        spacing,
        spacing,
        x0,
        y0,
        vec![2_000.0; width * height],
        Some(GeoFrame {
            projection,
            crop: GeoCrop {
                west,
                south,
                east,
                north,
            }
            .validate()
            .unwrap(),
        }),
    )
    .unwrap()
}

fn uniform_scenario(events: Vec<WeatherEvent>) -> WeatherScenario {
    let mut all = vec![WeatherEvent::Snowfall(SnowfallEvent {
        water_equivalent_kg_m2: 60.0,
        fresh_density_kg_m3: 100.0,
        fresh_grain_radius_m: 0.000_1,
        wind_direction_deg: 0.0,
        orographic_strength: 0.0,
        spatial_noise: 0.0,
        slope_stickiness: 0.0,
    })];
    all.extend(events);
    WeatherScenario {
        version: 1,
        seed: 9,
        events: all,
    }
}

fn depth_variance(columns: &SnowColumns) -> f64 {
    let depths: Vec<f64> = (0..columns.len()).map(|i| columns.depth(i)).collect();
    let mean = depths.iter().sum::<f64>() / depths.len() as f64;
    depths.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / depths.len() as f64
}

#[test]
fn snow_state_contract_and_boundary_interpolation() {
    let terrain = Arc::new(flat_grid(4, 4, 10.0));
    let mut columns = SnowColumns::empty(16);
    columns.add_mass(5, 100.0, 100.0, 0.0001, 0.0);
    let snow = SnowGrid::from_columns(terrain.clone(), &columns).unwrap();
    let state = snow.state_at_index(5);
    assert!(state.is_valid());
    assert!(state.depth_m > 0.99 && state.depth_m < 1.01);
    assert_eq!(snow.state_at_index(6), terrain::SnowState::BARE);

    let (cx, cy) = terrain.cell_position(1, 1);
    let (nx, _) = terrain.cell_position(2, 1);
    let halfway = snow.sample((cx + nx) * 0.5, cy);
    assert!(halfway.is_valid());
    assert!(halfway.depth_m > 0.49 && halfway.depth_m < 0.51);
    assert!(halfway.density_kg_m3 > 99.0 && halfway.density_kg_m3 < 101.0);
    assert!(halfway.grain_radius_m > 0.0);
    assert_eq!(
        snow.sample(terrain.x0() - 1.0, cy),
        terrain::SnowState::BARE
    );

    let mut toggled = columns.clone();
    let removed = toggled.remove_mass(5, 100.0);
    assert_eq!(removed, 100.0);
    let bare = SnowGrid::from_columns(terrain, &toggled).unwrap();
    assert_eq!(bare.state_at_index(5), terrain::SnowState::BARE);
}

#[test]
fn artifact_round_trip_is_byte_exact_and_rejects_nothing_valid() {
    let terrain = Arc::new(flat_grid(8, 6, 3.0));
    let mut columns = SnowColumns::empty(terrain.len());
    for index in 0..terrain.len() {
        if index % 3 != 0 {
            columns.add_mass(index, 20.0 + index as f64, 140.0, 0.0002, 0.1);
        }
    }
    let snow = SnowGrid::from_columns(terrain, &columns).unwrap();
    let unique = format!("snow-test-{}-artifact", std::process::id());
    let path = std::env::temp_dir().join(unique).join("roundtrip.snowgrid");
    write_snow_grid(&path, &snow).unwrap();
    let read = read_snow_grid(&path).unwrap();
    assert_eq!(read.mass_kg_m2(), snow.mass_kg_m2());
    assert_eq!(read.density_kg_m3(), snow.density_kg_m3());
    assert_eq!(read.grain_radius_m(), snow.grain_radius_m());
    assert_eq!(read.crust(), snow.crust());
    let first = fs::read(&path).unwrap();
    write_snow_grid(&path, &read).unwrap();
    assert_eq!(fs::read(&path).unwrap(), first);
    let _ = fs::remove_dir_all(path.parent().unwrap());
}

fn reversal_scenario(direction: f64) -> WeatherScenario {
    uniform_scenario(vec![WeatherEvent::Wind(WindEvent {
        direction_deg: direction,
        speed_m_s: 20.0,
        duration_hours: 6.0,
        erosion_strength: 0.9,
        max_transport_m: 450.0,
        wind_packing_density_kg_m3: 300.0,
    })])
}

fn centroid_x(grid: &TerrainGrid, columns: &SnowColumns) -> f64 {
    let mut weighted = 0.0;
    let mut total = 0.0;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let (px, _) = grid.cell_position(x, y);
            weighted += columns.mass_kg_m2[index] * px;
            total += columns.mass_kg_m2[index];
        }
    }
    weighted / total
}

#[test]
fn wind_reversal_is_deterministic_conservative_and_moves_mass_to_the_other_side() {
    let grid = ridge_test_grid(96, 96, 5.0).unwrap();
    let partitions = regular_partitions(&grid, 24).unwrap();
    let east = simulate(&grid, &reversal_scenario(90.0), &partitions).unwrap();
    let west = simulate(&grid, &reversal_scenario(270.0), &partitions).unwrap();
    let repeat = simulate(&grid, &reversal_scenario(90.0), &partitions).unwrap();
    assert_eq!(east.columns.mass_kg_m2, repeat.columns.mass_kg_m2);
    assert_eq!(east.columns.density_kg_m3, repeat.columns.density_kg_m3);
    assert!(east.mass_budget.closure_error_relative < 1e-12);
    assert!(west.mass_budget.closure_error_relative < 1e-12);
    assert!(east.mass_budget.worst_partition_closure_error_kg < 1e-6);
    assert!(west.mass_budget.worst_partition_closure_error_kg < 1e-6);
    let ce = centroid_x(&grid, &east.columns);
    let cw = centroid_x(&grid, &west.columns);
    assert!(ce > 5.0, "east centroid {ce}");
    assert!(cw < -5.0, "west centroid {cw}");
}

#[test]
fn ripples_are_real_conservative_depth_modulation() {
    let grid = flat_grid(96, 96, 0.5);
    let partitions = regular_partitions(&grid, 24).unwrap();
    let smooth = simulate(&grid, &uniform_scenario(vec![]), &partitions).unwrap();
    let rippled = simulate(
        &grid,
        &uniform_scenario(vec![WeatherEvent::Ripples(RippleEvent {
            direction_deg: 90.0,
            wavelength_m: 4.0,
            amplitude_m: 0.025,
            irregularity: 0.3,
        })]),
        &partitions,
    )
    .unwrap();
    assert!(rippled.mass_budget.closure_error_relative < 1e-12);
    let smooth_var = depth_variance(&smooth.columns);
    let ripple_var = depth_variance(&rippled.columns);
    assert!(
        ripple_var > smooth_var + 1e-6,
        "smooth variance {smooth_var}, ripple variance {ripple_var}"
    );

    // The controlled flat case is exactly twelve 4 m wavelengths across 48 m. Measure the
    // fundamental Fourier amplitude rather than accepting arbitrary high-frequency noise as a
    // pass. This checks that the conserved mass displacement forms the requested directional form.
    let width = grid.width();
    let height = grid.height();
    let mut row_mean = vec![0.0; width];
    for (x, row_depth) in row_mean.iter_mut().enumerate() {
        for y in 0..height {
            *row_depth += rippled.columns.depth(grid.index(x, y));
        }
        *row_depth /= height as f64;
    }
    let mean = row_mean.iter().sum::<f64>() / width as f64;
    let harmonic = 12.0;
    let mut cosine = 0.0;
    let mut sine = 0.0;
    for (x, &depth) in row_mean.iter().enumerate() {
        let phase = harmonic * std::f64::consts::TAU * x as f64 / width as f64;
        cosine += (depth - mean) * phase.cos();
        sine += (depth - mean) * phase.sin();
    }
    let fundamental_amplitude = 2.0 * cosine.hypot(sine) / width as f64;
    assert!(
        fundamental_amplitude > 0.010,
        "4 m fundamental amplitude only {fundamental_amplitude} m"
    );
}

#[test]
fn tracks_are_conservative_compacted_elongated_depressions() {
    let grid = piste_validation_grid(192, 192, 0.5, 77).unwrap();
    let partitions = regular_partitions(&grid, 24).unwrap();
    let scenario = uniform_scenario(vec![WeatherEvent::Tracks(TracksEvent {
        count: 4,
        width_m: 0.9,
        depth_m: 0.14,
        length_m: 70.0,
        sharpness: 0.8,
        berm_fraction: 0.25,
        preferred_slope_tan: 0.22,
        slope_tolerance_tan: 0.17,
        valley_bias: 0.45,
        min_start_depth_m: 0.30,
    })]);
    let smooth = simulate(&grid, &uniform_scenario(vec![]), &partitions).unwrap();
    let tracked = simulate(&grid, &scenario, &partitions).unwrap();
    let repeat = simulate(&grid, &scenario, &partitions).unwrap();
    assert_eq!(tracked.columns.mass_kg_m2, repeat.columns.mass_kg_m2);
    assert!(tracked.mass_budget.closure_error_relative < 1e-12);

    let mut depressed = 0usize;
    let mut raised = 0usize;
    let mut compacted = 0usize;
    let mut total_depth_drop = 0.0;
    for index in 0..grid.len() {
        let dd = tracked.columns.depth(index) - smooth.columns.depth(index);
        if dd < -0.025 {
            depressed += 1;
            total_depth_drop += -dd;
            if tracked.columns.density_kg_m3[index] > smooth.columns.density_kg_m3[index] + 5.0 {
                compacted += 1;
            }
        } else if dd > 0.008 {
            raised += 1;
        }
    }
    assert!(depressed > 80, "only {depressed} strongly depressed cells");
    assert!(raised > 20, "only {raised} berm-raised cells");
    assert!(
        compacted * 3 >= depressed,
        "compaction detected in {compacted} of {depressed} depressed cells"
    );
    assert!(
        total_depth_drop / depressed as f64 > 0.035,
        "mean strong depression too shallow"
    );
}

#[test]
fn burial_and_wind_age_tracks_more_than_fresh_impressions() {
    let grid = piste_validation_grid(160, 160, 0.75, 78).unwrap();
    let partitions = regular_partitions(&grid, 20).unwrap();
    let track = |sharpness| {
        WeatherEvent::Tracks(TracksEvent {
            count: 5,
            width_m: 0.9,
            depth_m: 0.15,
            length_m: 65.0,
            sharpness,
            berm_fraction: 0.22,
            preferred_slope_tan: 0.22,
            slope_tolerance_tan: 0.17,
            valley_bias: 0.45,
            min_start_depth_m: 0.30,
        })
    };
    let snowfall = WeatherEvent::Snowfall(SnowfallEvent {
        water_equivalent_kg_m2: 18.0,
        fresh_density_kg_m3: 78.0,
        fresh_grain_radius_m: 0.0001,
        wind_direction_deg: 235.0,
        orographic_strength: 0.0,
        spatial_noise: 0.0,
        slope_stickiness: 0.0,
    });
    let wind = WeatherEvent::Wind(WindEvent {
        direction_deg: 235.0,
        speed_m_s: 13.0,
        duration_hours: 5.0,
        erosion_strength: 0.45,
        max_transport_m: 180.0,
        wind_packing_density_kg_m3: 270.0,
    });
    let settle = WeatherEvent::Settle(SettleEvent {
        days: 10.0,
        temperature_c: -5.0,
    });
    // `uniform_scenario` supplies the base snow as event zero in both histories.
    let old = simulate(
        &grid,
        &uniform_scenario(vec![
            track(0.85),
            snowfall.clone(),
            wind.clone(),
            settle.clone(),
        ]),
        &partitions,
    )
    .unwrap();
    let fresh = simulate(
        &grid,
        &uniform_scenario(vec![snowfall, wind, settle, track(0.85)]),
        &partitions,
    )
    .unwrap();

    // Compare local surface roughness rather than absolute depth: broad wind drift is allowed to
    // differ statistically because the events occur at different chronological positions.
    let roughness = |columns: &SnowColumns| {
        let mut values = Vec::new();
        for y in 1..grid.height() - 1 {
            for x in 1..grid.width() - 1 {
                let index = grid.index(x, y);
                let mut mean = 0.0;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        mean += columns.depth(
                            grid.index((x as isize + dx) as usize, (y as isize + dy) as usize),
                        );
                    }
                }
                mean /= 9.0;
                values.push((columns.depth(index) - mean).abs());
            }
        }
        values.iter().sum::<f64>() / values.len() as f64
    };
    let old_roughness = roughness(&old.columns);
    let fresh_roughness = roughness(&fresh.columns);
    assert!(
        old_roughness < fresh_roughness * 0.72,
        "old roughness {old_roughness}, fresh roughness {fresh_roughness}"
    );
}

#[test]
fn gravity_redistributes_mass_downhill_without_creating_mass() {
    let width = 48;
    let height = 24;
    let spacing = 2.0;
    let projection = GeoProjection::new(DEFAULT_RADIUS_M, 11.65, 46.45).unwrap();
    let x0 = -0.5 * width as f64 * spacing;
    let y0 = -0.5 * height as f64 * spacing;
    let mut heights = Vec::new();
    for _y in 0..height {
        for x in 0..width {
            // 42-degree planar slope descending east. It is above fresh-snow stability but below
            // a heightfield cliff, so the measured centroid must move east conservatively.
            heights.push(2_000.0 - x as f32 * spacing as f32 * 0.9);
        }
    }
    let (west, south) = projection.inverse(x0, y0);
    let (east, north) = projection.inverse(-x0, -y0);
    let grid = TerrainGrid::new(
        width,
        height,
        spacing,
        spacing,
        x0,
        y0,
        heights,
        Some(GeoFrame {
            projection,
            crop: GeoCrop {
                west,
                south,
                east,
                north,
            }
            .validate()
            .unwrap(),
        }),
    )
    .unwrap();
    let partitions = regular_partitions(&grid, 12).unwrap();
    let before = simulate(&grid, &uniform_scenario(vec![]), &partitions).unwrap();
    let after = simulate(
        &grid,
        &uniform_scenario(vec![WeatherEvent::Gravity(GravityEvent {
            iterations: 12,
            mobility: 0.4,
            steep_bare_angle_deg: 55.0,
        })]),
        &partitions,
    )
    .unwrap();
    assert!(after.mass_budget.closure_error_relative < 1e-12);
    let b = centroid_x(&grid, &before.columns);
    let a = centroid_x(&grid, &after.columns);
    assert!(a > b + 1.0, "centroid before {b}, after {a}");
}

fn write_test_region(root: &std::path::Path, name: &str) -> PathBuf {
    write_test_region_with_size(root, name, 2, 2)
}

fn write_test_region_with_size(
    root: &std::path::Path,
    name: &str,
    width: usize,
    height: usize,
) -> PathBuf {
    fs::create_dir_all(root).unwrap();
    let path = root.join(format!("{name}.f32"));
    let samples: Vec<f32> = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let x = x as f32;
                let y = y as f32;
                2_000.0 + 10.0 * x - 3.0 * y + x * y + 0.7 * x * x - 0.4 * y * y
            })
        })
        .collect();
    let bytes: Vec<u8> = samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    fs::write(&path, bytes).unwrap();
    fs::write(
        path.with_extension("json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "version": 1,
            "coordinate_system": "EPSG:4326",
            "units": "m",
            "width": width,
            "height": height,
            "bounds": [11.60, 46.40, 11.70, 46.50],
            "source": "snow integration test raster",
        }))
        .unwrap(),
    )
    .unwrap();
    path
}

#[test]
fn regional_simulation_and_bake_share_terrain_reconstruction() {
    let root = std::env::temp_dir().join(format!("snow-test-{}-shared-dem", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let region = write_test_region_with_size(&root, "regional-6", 6, 6);
    let crop = GeoCrop {
        west: 11.625,
        south: 46.425,
        east: 11.675,
        north: 46.475,
    }
    .validate()
    .unwrap();
    let terrain =
        Arc::new(TerrainGrid::load_regional(&region, crop, 50.0, DEFAULT_RADIUS_M).unwrap());
    let mut columns = SnowColumns::empty(terrain.len());
    for index in 0..terrain.len() {
        columns.add_mass(index, 30.0, 150.0, 0.0002, 0.0);
    }
    let snow = SnowGrid::from_columns(terrain, &columns).unwrap();
    let report = bake_snow_surface(
        &snow,
        &root.join("asset"),
        &SnowBakeOptions {
            base_heightmap: None,
            regional_inputs: vec![region],
            regional_levels: vec![],
            radius_m: DEFAULT_RADIUS_M,
            quads: 4,
            base_level: 1,
            region_level: 2,
            detail_level: 3,
            blend_width_m: 100.0,
            detail_margin_deg: 0.001,
            snow_edge_blend_width_m: 50.0,
            semantic_audit_tiles: 32,
            coarse_snow: None,
        },
    )
    .unwrap();
    assert!(
        report.ground_max_abs_difference_m < 5e-4,
        "simulation and cooked ground reconstructions drifted: {} m",
        report.ground_max_abs_difference_m
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn surface_bake_per_region_levels_drive_actual_refinement() {
    let terrain = Arc::new(flat_grid(8, 8, 40.0));
    let mut columns = SnowColumns::empty(terrain.len());
    for index in 0..terrain.len() {
        columns.add_mass(index, 40.0, 160.0, 0.0002, 0.0);
    }
    let snow = SnowGrid::from_columns(terrain, &columns).unwrap();
    let root = std::env::temp_dir().join(format!("snow-test-{}-region-level", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let region = write_test_region(&root, "regional");
    let report = bake_snow_surface(
        &snow,
        &root.join("asset"),
        &SnowBakeOptions {
            base_heightmap: None,
            regional_inputs: vec![region],
            regional_levels: vec![5],
            radius_m: DEFAULT_RADIUS_M,
            quads: 4,
            base_level: 1,
            region_level: 2,
            detail_level: 3,
            blend_width_m: 1_000.0,
            detail_margin_deg: 0.001,
            snow_edge_blend_width_m: 40.0,
            semantic_audit_tiles: 32,
            coarse_snow: None,
        },
    )
    .unwrap();
    assert_eq!(report.max_level, 5);
    let catalog: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("asset/catalog.json")).unwrap()).unwrap();
    let actual_max = catalog["tiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tile| tile["level"].as_u64().unwrap())
        .max()
        .unwrap();
    assert_eq!(
        actual_max, 5,
        "the override was reflected in max_level but not in the cooked hierarchy"
    );

    let orphan_error = bake_snow_surface(
        &snow,
        &root.join("bad-asset"),
        &SnowBakeOptions {
            regional_levels: vec![5, 5],
            ..report.options.clone()
        },
    )
    .unwrap_err();
    assert!(
        orphan_error
            .to_string()
            .contains("without corresponding regional inputs")
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn surface_bake_audits_cross_face_shared_edges() {
    // lon 0, lat 45 lies exactly on the PosX/PosZ cube-face boundary. A small north-south crop
    // therefore forces detail leaves on both faces even though the physical snow callback is one
    // continuous metric grid.
    let terrain = Arc::new(flat_grid_at(12, 12, 100.0, 0.0, 45.0));
    let mut columns = SnowColumns::empty(terrain.len());
    for index in 0..terrain.len() {
        columns.add_mass(index, 80.0, 160.0, 0.0002, 0.0);
    }
    let snow = SnowGrid::from_columns(terrain, &columns).unwrap();
    let root = std::env::temp_dir().join(format!("snow-test-{}-cross-face", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let report = bake_snow_surface(
        &snow,
        &root.join("asset"),
        &SnowBakeOptions {
            base_heightmap: None,
            regional_inputs: vec![],
            regional_levels: vec![],
            radius_m: DEFAULT_RADIUS_M,
            quads: 4,
            base_level: 1,
            region_level: 1,
            detail_level: 4,
            blend_width_m: 1_000.0,
            detail_margin_deg: 0.001,
            snow_edge_blend_width_m: 100.0,
            semantic_audit_tiles: 128,
            coarse_snow: None,
        },
    )
    .unwrap();
    assert!(
        report.detail_audit.cross_face_edge_pairs > 0,
        "cross-face audit did not encounter a face pair: {:?}",
        report.detail_audit
    );
    assert_eq!(report.detail_audit.max_shared_edge_depth_difference_m, 0.0);
    let _ = fs::remove_dir_all(root);
}

#[test]
fn surface_bake_smoke_writes_versioned_snow_payload() {
    let terrain = Arc::new(flat_grid(16, 16, 80.0));
    let mut columns = SnowColumns::empty(terrain.len());
    for index in 0..terrain.len() {
        columns.add_mass(index, 80.0, 160.0, 0.0002, 0.0);
    }
    let snow = SnowGrid::from_columns(terrain, &columns).unwrap();
    let root = std::env::temp_dir().join(format!("snow-test-{}-bake", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let out: PathBuf = root.join("asset");
    let report = bake_snow_surface(
        &snow,
        &out,
        &SnowBakeOptions {
            base_heightmap: None,
            regional_inputs: vec![],
            regional_levels: vec![],
            radius_m: DEFAULT_RADIUS_M,
            quads: 4,
            base_level: 2,
            region_level: 2,
            detail_level: 3,
            blend_width_m: 1_000.0,
            detail_margin_deg: 0.001,
            snow_edge_blend_width_m: 160.0,
            semantic_audit_tiles: 32,
            coarse_snow: None,
        },
    )
    .unwrap();
    assert!(report.tiles >= 6);
    assert!(report.pages >= 1);
    assert!(
        report.max_boundary_snow_depth_m < 1e-8,
        "boundary snow depth {}",
        report.max_boundary_snow_depth_m
    );
    let catalog: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("catalog.json")).unwrap()).unwrap();
    assert_eq!(catalog["version"], 2);
    assert!(out.join("roots.bin").metadata().unwrap().len() > 0);

    // Mount through the real terrain asset validator, not merely through the writer's own
    // assumptions. The inline host executes the two reads synchronously.
    let (sender, receiver) = std::sync::mpsc::channel();
    terrain::ElevationAsset::load(Arc::new(host::StdIo), out.clone(), move |result| {
        sender.send(result).expect("test receiver remains alive")
    });
    let asset = receiver.recv().unwrap().unwrap();
    assert!(asset.layout().has_snow_state());
    assert!(asset.tile_count() >= 6);
    for face in lod::CubeFace::ALL {
        let patch = asset.root(face);
        for y in 0..=patch.layout().quads() {
            for x in 0..=patch.layout().quads() {
                assert!(patch.surface(x, y).unwrap().is_valid(patch.layout()));
            }
        }
    }
    let _ = fs::remove_dir_all(root);
}
