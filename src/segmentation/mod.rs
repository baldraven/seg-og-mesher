//! Segmentation library for voxelization and watershed segmentation
//!
//! This module provides tools for:
//! - 2D pixel grid and 3D voxel grid creation and manipulation
//! - Distance field computation
//! - Watershed segmentation

pub mod bvh;
pub mod geometry;
pub mod grid;
pub mod watershed;

use std::{fs, path::Path};

use anyhow::Result;

use crate::cli::SegmentationArgs;
use crate::io::Mesh3D;
use crate::overlay_grid::SegmentationData;

// Re-export commonly used types
pub use grid::{PixelGrid, VoxelGrid};

pub enum Segmentation2DMode<'a> {
    WriteOutputs { stem: &'a str },
    InMemory,
}

pub fn run_segmentation_2d(
    input: &Path,
    args: &SegmentationArgs,
    mode: Segmentation2DMode<'_>,
) -> Result<Option<SegmentationData>> {
    let verbose_logging = matches!(mode, Segmentation2DMode::WriteOutputs { .. });

    if verbose_logging {
        println!("2D Line Segmentation");
        println!("====================\n");
    }

    println!("Loading 2D OBJ file: {}", input.display());
    let mesh = grid::Mesh2D::from_obj_file(input)?;

    let bbox = mesh
        .bounding_box()
        .ok_or_else(|| anyhow::anyhow!("Mesh has no vertices"))?;
    let max_dim = bbox.width().max(bbox.height());

    let feature_size = args.min_feature.unwrap_or(0.04) * max_dim;
    let pixel_size = feature_size / 10.0;
    let density = 10.0 / feature_size;
    let base_thresh = (2.0_f32).sqrt() / 2.0 * pixel_size;
    let merge_threshold = base_thresh + base_thresh * 0.5;

    println!("  Feature size: {:.3}", feature_size);
    println!("  Pixel density: {:.3} px/unit", density);
    println!("  Merge threshold: {:.6}", merge_threshold);

    if verbose_logging && args.verbose {
        println!(
            "  Bounding box: [{:.3}, {:.3}] → [{:.3}, {:.3}]",
            bbox.min.x, bbox.min.y, bbox.max.x, bbox.max.y
        );
    }

    let mut grid = PixelGrid::from_mesh(&mesh, density)?;
    println!("  Grid: {}x{} pixels", grid.dimensions.0, grid.dimensions.1);
    grid.fill_all();

    println!("\nComputing distance field...");
    if args.rasterisation {
        println!("  Mode: rasterisation-based");
        grid.compute_distance_field_rasterized(&mesh)?;
    } else {
        println!("  Mode: exact");
        grid.compute_distance_field(&mesh)?;
    }

    let distances = grid
        .distance_field()
        .ok_or_else(|| anyhow::anyhow!("Distance field not computed"))?;

    println!("\nRunning 2D watershed...");
    let connectivity = args.connectivity_8;
    let mut ws = watershed::priority_flood_watershed_2d(distances, grid.dimensions, connectivity);
    println!("  Basins (initial): {}", ws.num_basins);

    if merge_threshold > 0.0 {
        let mr = watershed::merge_by_distance_field_2d(
            &mut ws.labels,
            distances,
            grid.dimensions,
            merge_threshold,
        );
        ws.num_basins = mr.final_num_basins;
        println!(
            "  Merges: {}, basins remaining: {}",
            mr.merges_performed, mr.final_num_basins
        );
    }

    if args.small > 0 {
        println!("\nMerging small regions (< {} px)...", args.small);
        let sr = watershed::merge_small_regions_2d(&mut ws.labels, grid.dimensions, args.small);
        ws.num_basins = sr.final_num_basins;
        println!(
            "  Merged: {}, basins remaining: {}",
            sr.regions_merged, sr.final_num_basins
        );
    }

    match mode {
        Segmentation2DMode::WriteOutputs { stem } => {
            let seg_dir = args.output_dir.join("segmentation");

            if !args.dry_run {
                fs::create_dir_all(&seg_dir)?;

                let geogram_path = seg_dir.join(format!("{}.geogram", stem));
                println!("\nSaving segmentation geogram → {}", geogram_path.display());
                grid.save_geogram_2d_with_watershed(&geogram_path, &ws.labels, &ws.seed_labels)?;

                let npy_path = seg_dir.join(format!("{}.npy", stem));
                println!("Saving segmentation npy");
                grid.save_npy_segmentation_2d(&npy_path, &ws.labels)?;
            } else {
                println!("\nDry-run: no files written.");
            }

            Ok(None)
        }
        Segmentation2DMode::InMemory => {
            let bounds = [
                bbox.min.x as f64,
                bbox.min.y as f64,
                bbox.max.x as f64,
                bbox.max.y as f64,
            ];

            Ok(Some(SegmentationData::from_raw(
                grid.dimensions.0,
                grid.dimensions.1,
                &ws.labels,
                bounds,
            )))
        }
    }
}

pub fn run_segmentation_3d(input: &Path, stem: &str, args: &SegmentationArgs) -> Result<()> {
    println!("3D Surface Segmentation");
    println!("=======================\n");

    let seg_dir = args.output_dir.join("segmentation");
    let anim_dir = args.output_dir.join("animation");

    println!("Loading STL file: {}", input.display());
    let mut mesh = Mesh3D::from_stl_file(input)?;
    println!("Loaded {} triangles", mesh.triangles.len());
    mesh.bvh = bvh::build_bvh(&mesh.triangles);

    let bbox = mesh
        .bounding_box()
        .ok_or_else(|| anyhow::anyhow!("Mesh has no triangles"))?;
    let size = bbox.size();
    let max_dim = size.x.max(size.y).max(size.z);

    let feature_size = args.min_feature.unwrap_or(0.05) * max_dim;
    let voxel_size = feature_size / 10.0;
    let density = 10.0 / feature_size;
    let base_thresh = (3.0_f32).sqrt() / 2.0 * voxel_size;
    let merge_threshold = base_thresh + base_thresh * 0.5;

    println!("  Feature size: {:.3}", feature_size);
    println!("  Voxel density: {:.3} vox/unit", density);
    println!("  Merge threshold: {:.6}", merge_threshold);

    if args.verbose {
        println!(
            "  Bounding box: [{:.3},{:.3},{:.3}] → [{:.3},{:.3},{:.3}]",
            bbox.min.x, bbox.min.y, bbox.min.z, bbox.max.x, bbox.max.y, bbox.max.z
        );
    }

    let mut grid = VoxelGrid::from_mesh(&mesh, density)?;
    println!(
        "  Grid: {}x{}x{} voxels",
        grid.dimensions.0, grid.dimensions.1, grid.dimensions.2
    );
    grid.fill_all();

    println!("\nComputing distance field...");
    grid.compute_distance_field(&mesh)?;
    let distances = grid
        .distance_field()
        .ok_or_else(|| anyhow::anyhow!("Distance field not computed"))?;

    let animation_dir = if args.animation.is_some() && !args.dry_run {
        let d = anim_dir.clone();
        fs::create_dir_all(&d)?;
        Some(d)
    } else {
        None
    };

    println!("\nRunning 3D watershed...");
    let use_26_connectivity = args.connectivity_8;
    let mut ws = watershed::priority_flood_watershed(
        distances,
        grid.dimensions,
        use_26_connectivity,
        args.animation,
        animation_dir.as_deref(),
        &grid,
    );
    println!("  Basins (initial): {}", ws.num_basins);

    if merge_threshold > 0.0 {
        let mr = watershed::merge_by_distance_field(
            &mut ws.labels,
            distances,
            grid.dimensions,
            merge_threshold,
        );
        ws.num_basins = mr.final_num_basins;
        println!(
            "  Merges: {}, basins remaining: {}",
            mr.merges_performed, mr.final_num_basins
        );
    }

    if args.small > 0 {
        println!("\nMerging small regions (< {} vox)...", args.small);
        let sr = watershed::merge_small_regions(&mut ws.labels, grid.dimensions, args.small);
        ws.num_basins = sr.final_num_basins;
        println!(
            "  Merged: {}, basins remaining: {}",
            sr.regions_merged, sr.final_num_basins
        );
    }

    if !args.dry_run {
        fs::create_dir_all(&seg_dir)?;

        let geogram_path = seg_dir.join(format!("{}.geogram", stem));
        println!("\nSaving segmentation geogram → {}", geogram_path.display());
        grid.save_geogram_hex_with_watershed(&geogram_path, &ws.labels, &ws.seed_labels)?;

        let npy_path = seg_dir.join(format!("{}.npy", stem));
        println!("Saving segmentation npy");
        grid.save_npy_segmentation(&npy_path, &ws.labels)?;
    } else {
        println!("\nDry-run: no files written.");
    }

    Ok(())
}
#[cfg(test)]
mod tests;
