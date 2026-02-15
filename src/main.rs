//! seg-mesher: Unified segmentation and meshing pipeline
//!
//! Subcommands:
//! - `segmentation`: Compute distance field + watershed segmentation (2D or 3D, auto-detected)
//! - `overlay-grid`: Build an adaptive overlay grid from a segmentation .npy file
//! - `pipeline`: Run segmentation → overlay-grid in a single pass

use anyhow::Result;
use clap::Parser;
use seg_mesher::cli::{Cli, Commands};

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Segmentation(args) => seg_mesher::run_segmentation(args),
        Commands::OverlayGrid(args) => seg_mesher::run_overlay_grid(args),
        Commands::Pipeline(args) => seg_mesher::run_pipeline(args),
        Commands::Convert(args) => seg_mesher::run_convert(args),
    }
}
