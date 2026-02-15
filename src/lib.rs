//! seg-mesher: Unified segmentation and meshing library
//!
//! This crate provides both the binary and library interfaces for
//! segmentation and overlay-grid meshing.

use std::path::Path;

use anyhow::Result;

use crate::cli::{
    collect_input_files, collect_npy_files, ConvertArgs, GeometryKind, OverlayGridArgs,
    PipelineArgs, SegmentationArgs,
};
use crate::io::MshFile;

pub mod cli;
pub mod io;
pub mod overlay_grid;
pub mod segmentation;

// ===========================================================================
// Command runners
// ===========================================================================

pub fn run_segmentation(args: SegmentationArgs) -> Result<()> {
    let files = collect_input_files(&args.input);
    if files.is_empty() {
        anyhow::bail!(
            "No compatible input files found at '{}'.\nSupported extensions: .obj (2D), .stl (3D)",
            args.input.display()
        );
    }

    for file in &files {
        println!("\n{}", "=".repeat(60));
        println!("Processing: {}", file.display());
        println!("{}", "=".repeat(60));
        run_segmentation_single(file, &args)?;
    }
    Ok(())
}

fn run_segmentation_single(input: &Path, args: &SegmentationArgs) -> Result<()> {
    let kind = GeometryKind::from_path(input).ok_or_else(|| {
        anyhow::anyhow!(
            "Cannot determine geometry kind from extension: {}",
            input.display()
        )
    })?;

    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    match kind {
        GeometryKind::TwoD => {
            segmentation::run_segmentation_2d(
                input,
                args,
                segmentation::Segmentation2DMode::WriteOutputs { stem },
            )?;
            Ok(())
        }
        GeometryKind::ThreeD => segmentation::run_segmentation_3d(input, stem, args),
    }
}

pub fn run_overlay_grid(args: OverlayGridArgs) -> Result<()> {
    let files = collect_npy_files(&args.input);
    if files.is_empty() {
        anyhow::bail!("No .npy files found at '{}'.", args.input.display());
    }

    for file in &files {
        println!("\n{}", "=".repeat(60));
        println!("Overlay-grid: {}", file.display());
        println!("{}", "=".repeat(60));

        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let mesh_dir = args.output_dir.join("mesh");
        let out_path = mesh_dir.join(format!("{}.geogram", stem));

        overlay_grid::run_overlay_grid(
            file.as_path().into(),
            &out_path,
            args.max_depth,
            args.smoothing,
            args.dry_run,
        )?;
    }
    Ok(())
}

pub fn run_pipeline(args: PipelineArgs) -> Result<()> {
    let files = collect_input_files(&args.input);
    if files.is_empty() {
        anyhow::bail!(
            "No compatible input files found at '{}'.\nSupported extensions: .obj (2D), .stl (3D)",
            args.input.display()
        );
    }

    for file in &files {
        println!("\n{}", "=".repeat(60));
        println!("Pipeline: {}", file.display());
        println!("{}", "=".repeat(60));

        let seg_args = SegmentationArgs {
            input: file.clone(),
            output_dir: args.output_dir.clone(),
            min_feature: args.min_feature,
            small: args.small,
            connectivity_8: args.connectivity_8,
            rasterisation: args.rasterisation,
            animation: args.animation,
            verbose: args.verbose,
            dry_run: args.dry_run,
        };

        run_segmentation_single(file, &seg_args)?;

        let kind = GeometryKind::from_path(file);
        if kind == Some(GeometryKind::TwoD) {
            let stem = file
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("output");

            let seg_data = if !args.dry_run {
                let npy_path = args
                    .output_dir
                    .join("segmentation")
                    .join(format!("{}.npy", stem));
                overlay_grid::SegmentationData::from_npy(&npy_path)?
            } else {
                segmentation::run_segmentation_2d(
                    file,
                    &seg_args,
                    segmentation::Segmentation2DMode::InMemory,
                )?
                .ok_or_else(|| anyhow::anyhow!("2D segmentation did not produce in-memory data"))?
            };

            let mesh_dir = args.output_dir.join("mesh");
            let out_path = mesh_dir.join(format!("{}.geogram", stem));

            println!("\n--- Overlay-grid phase ---");
            overlay_grid::run_overlay_grid(
                seg_data.into(),
                &out_path,
                args.max_depth,
                args.smoothing,
                args.dry_run,
            )?;
        } else {
            println!(
                "\nNote: overlay-grid is currently 2D-only; skipping mesh generation for 3D input."
            );
        }
    }
    Ok(())
}

pub fn run_convert(args: ConvertArgs) -> Result<()> {
    println!("File Format Conversion");
    println!("======================\n");

    let ext = args
        .input
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "msh" | "geo" => {
            let output = args
                .output
                .unwrap_or_else(|| args.input.with_extension("obj"));
            println!("Input:  {}", args.input.display());
            println!("Output: {}", output.display());

            let msh = MshFile::parse(&args.input)?;
            println!("  Nodes: {}", msh.nodes.len());
            println!("  Lines: {}", msh.lines.len());

            msh.to_obj(&output)?;
            println!("\n✓ Conversion complete!");
        }
        _ => {
            anyhow::bail!("Unsupported input format: .{}\nSupported: .msh, .geo", ext);
        }
    }
    Ok(())
}
