//! Regression tests for watershed pipeline
//!
//! These tests ensure that refactoring doesn't change the output metrics of the pipeline.
//! Each test runs the full watershed pipeline and validates key metrics against known values.

use std::{path::PathBuf, process::Command};

/// Metrics extracted from watershed pipeline output
#[derive(Debug, Default)]
struct WatershedMetrics {
    triangles_loaded: u32,
    grid_dimensions: (u32, u32, u32),
    total_voxels: u32,
    distance_min: f64,
    distance_max: f64,
    initial_basins: u32,
    merges_performed: u32,
    basins_after_distance_merge: u32,
    small_regions_merged: u32,
    final_basins: u32,
}

impl WatershedMetrics {
    fn parse_from_output(output: &str) -> Self {
        let mut metrics = WatershedMetrics::default();

        for line in output.lines() {
            let line = line.trim();

            // Parse triangles loaded - handle both "✓ Loaded" and "Loaded" patterns
            if line.contains("Loaded") && line.contains("triangles") {
                // Extract number from patterns like "✓ Loaded 2308 triangles" or "Loaded 2308 triangles"
                for word in line.split_whitespace() {
                    if let Ok(num) = word.parse::<u32>() {
                        metrics.triangles_loaded = num;
                        break;
                    }
                }
            }

            // Parse grid dimensions: "✓ Grid created: 50x34x34 voxels"
            if line.contains("Grid created:") && line.contains("voxels") {
                if let Some(dims_str) = line.split(':').nth(1) {
                    let dims_str = dims_str.trim().split_whitespace().next().unwrap_or("");
                    let parts: Vec<&str> = dims_str.split('x').collect();
                    if parts.len() == 3 {
                        metrics.grid_dimensions = (
                            parts[0].parse().unwrap_or(0),
                            parts[1].parse().unwrap_or(0),
                            parts[2].parse().unwrap_or(0),
                        );
                    }
                }
            }

            // Parse total voxels
            if line.starts_with("Total voxels:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok())
                {
                    metrics.total_voxels = num;
                }
            }

            // Parse distance field statistics
            if line.starts_with("Min distance:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<f64>().ok())
                {
                    metrics.distance_min = num;
                }
            }
            if line.starts_with("Max distance:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<f64>().ok())
                {
                    metrics.distance_max = num;
                }
            }

            // Parse initial basins: "Number of basins: 140"
            if line.starts_with("Number of basins:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok())
                {
                    metrics.initial_basins = num;
                }
            }

            // Parse distance merge stats
            if line.starts_with("Merges performed:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok())
                {
                    metrics.merges_performed = num;
                }
            }

            // Parse small region merge stats
            if line.starts_with("Regions merged:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok())
                {
                    metrics.small_regions_merged = num;
                }
            }
        }

        // Parse final basins from summary section
        for line in output.lines() {
            let line = line.trim();
            if line.starts_with("Watershed basins:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok())
                {
                    metrics.final_basins = num;
                }
            }
        }

        // Parse basins after distance merge by looking at context
        let mut in_distance_merge_section = false;
        for line in output.lines() {
            let line = line.trim();
            if line.contains("Region Merging (by distance field)") {
                in_distance_merge_section = true;
            }
            if line.contains("Small Region Merging") {
                in_distance_merge_section = false;
            }
            if in_distance_merge_section && line.starts_with("Final number of basins:") {
                if let Some(num) = line
                    .split(':')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<u32>().ok())
                {
                    metrics.basins_after_distance_merge = num;
                }
            }
        }

        metrics
    }
}

fn run_watershed_command(args: &[&str]) -> String {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");

    // Build the binary path directly instead of using cargo run
    let binary_path = PathBuf::from(manifest_dir)
        .join("target")
        .join("release")
        .join("segmentation");

    // Ensure binary exists (tests should be run with --release)
    if !binary_path.exists() {
        panic!(
            "Release binary not found at {:?}. Run `cargo build --release` first.",
            binary_path
        );
    }

    let mut cmd = Command::new(&binary_path);
    cmd.arg("watershed").args(args).current_dir(manifest_dir);

    let output = cmd.output().expect("Failed to execute watershed command");

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    // Combine stdout and stderr for parsing (some output may go to stderr)
    format!("{}\n{}", stdout, stderr)
}

fn get_stl_path(filename: &str) -> PathBuf {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    PathBuf::from(manifest_dir).join("stl_repo").join(filename)
}

/// Regression test for sphere_cube_hole_10p0pct.stl
/// Command: cargo run --release -- watershed -i stl_repo/sphere_cube_hole_10p0pct.stl --min-feature-size 0.6 -s 10
///
/// Expected metrics (captured 2026-01-21):
/// - Triangles: 2308
/// - Grid: 50x34x34 (57800 voxels)
/// - Distance range: [0.000, 0.823]
/// - Initial basins: 140
/// - Merges performed: 136
/// - Basins after distance merge: 4
/// - Final basins: 4
#[test]
fn test_regression_sphere_cube_hole_10pct() {
    let stl_path = get_stl_path("sphere_cube_hole_10p0pct.stl");
    if !stl_path.exists() {
        eprintln!("Skipping test: {} not found", stl_path.display());
        return;
    }

    let output = run_watershed_command(&[
        "-i",
        stl_path.to_str().unwrap(),
        "--min-feature-size",
        "0.6",
        "-s",
        "10",
    ]);

    let metrics = WatershedMetrics::parse_from_output(&output);

    // === Deterministic metrics (must match exactly) ===
    assert_eq!(metrics.triangles_loaded, 2308, "Triangle count changed");
    assert_eq!(
        metrics.grid_dimensions,
        (50, 34, 34),
        "Grid dimensions changed"
    );
    assert_eq!(metrics.total_voxels, 57800, "Total voxels changed");

    // Distance field bounds (allow small floating point tolerance)
    assert!(
        (metrics.distance_min - 0.0).abs() < 0.01,
        "Min distance changed: {}",
        metrics.distance_min
    );
    assert!(
        (metrics.distance_max - 0.823).abs() < 0.01,
        "Max distance changed: {}",
        metrics.distance_max
    );

    // Watershed metrics - these should be deterministic for this small model
    assert_eq!(metrics.initial_basins, 140, "Initial basins changed");
    assert_eq!(metrics.merges_performed, 136, "Merges performed changed");
    assert_eq!(
        metrics.basins_after_distance_merge, 4,
        "Basins after distance merge changed"
    );

    // Final result (most important metric)
    assert_eq!(metrics.final_basins, 4, "Final basins changed");
}

/// Regression test for out1.stl
/// Command: cargo run --release -- watershed -i stl_repo/out1.stl --min-feature-size 5 -s 100
///
/// Expected metrics (captured 2026-01-21):
/// - Triangles: 255600
/// - Grid: 104x77x68 (544544 voxels)
/// - Distance range: [0.000, 16.915]
/// - Initial basins: 3220
/// - Merges performed: 815
/// - Basins after distance merge: 2405
/// - Final basins: 6
#[test]
fn test_regression_out1() {
    let stl_path = get_stl_path("out1.stl");
    if !stl_path.exists() {
        eprintln!("Skipping test: {} not found", stl_path.display());
        return;
    }

    let output = run_watershed_command(&[
        "-i",
        stl_path.to_str().unwrap(),
        "--min-feature-size",
        "5",
        "-s",
        "100",
    ]);

    let metrics = WatershedMetrics::parse_from_output(&output);

    // === Deterministic metrics (must match exactly) ===
    assert_eq!(metrics.triangles_loaded, 255600, "Triangle count changed");
    assert_eq!(
        metrics.grid_dimensions,
        (104, 77, 68),
        "Grid dimensions changed"
    );
    assert_eq!(metrics.total_voxels, 544544, "Total voxels changed");

    // Distance field bounds
    assert!(
        (metrics.distance_min - 0.0).abs() < 0.01,
        "Min distance changed: {}",
        metrics.distance_min
    );
    assert!(
        (metrics.distance_max - 16.915).abs() < 0.1,
        "Max distance changed: {}",
        metrics.distance_max
    );

    // Watershed metrics
    assert_eq!(metrics.initial_basins, 3220, "Initial basins changed");
    assert_eq!(metrics.merges_performed, 815, "Merges performed changed");
    assert_eq!(
        metrics.basins_after_distance_merge, 2405,
        "Basins after distance merge changed"
    );

    // Final result (most important metric - must be exact)
    assert_eq!(metrics.final_basins, 6, "Final basins changed");
}

/// Regression test for nray.stl
/// Command: cargo run --release -- watershed -i stl_repo/nray.stl --min-feature-size 1 -s 100
///
/// Expected metrics (captured 2026-01-21):
/// - Triangles: 5272
/// - Grid: 100x97x95 (921500 voxels)
/// - Distance range: [0.000, 2.273]
/// - Initial basins: 12364
/// - Merges performed: 11652
/// - Basins after distance merge: 712
/// - Final basins: 16
#[test]
fn test_regression_nray() {
    let stl_path = get_stl_path("nray.stl");
    if !stl_path.exists() {
        eprintln!("Skipping test: {} not found", stl_path.display());
        return;
    }

    let output = run_watershed_command(&[
        "-i",
        stl_path.to_str().unwrap(),
        "--min-feature-size",
        "1",
        "-s",
        "100",
    ]);

    let metrics = WatershedMetrics::parse_from_output(&output);

    // === Deterministic metrics (must match exactly) ===
    assert_eq!(metrics.triangles_loaded, 5272, "Triangle count changed");
    assert_eq!(
        metrics.grid_dimensions,
        (100, 97, 95),
        "Grid dimensions changed"
    );
    assert_eq!(metrics.total_voxels, 921500, "Total voxels changed");

    // Distance field bounds
    assert!(
        (metrics.distance_min - 0.0).abs() < 0.01,
        "Min distance changed: {}",
        metrics.distance_min
    );
    assert!(
        (metrics.distance_max - 2.273).abs() < 0.01,
        "Max distance changed: {}",
        metrics.distance_max
    );

    // Watershed metrics
    assert_eq!(metrics.initial_basins, 12364, "Initial basins changed");
    assert_eq!(metrics.merges_performed, 11652, "Merges performed changed");
    assert_eq!(
        metrics.basins_after_distance_merge, 712,
        "Basins after distance merge changed"
    );

    // Final result (most important metric - must be exact)
    assert_eq!(metrics.final_basins, 16, "Final basins changed");
}
