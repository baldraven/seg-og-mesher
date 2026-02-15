//! Overlay-grid module
//!
//! The public entry point is [`run_overlay_grid`] with [`OverlayGridInput`]
//! supporting either file-based or in-memory segmentation input.

mod adaptive_grid;
mod dualization;
mod helpers;
pub(crate) mod model;
mod regularisation;
pub mod segmentation;
mod smoothing;

use std::{path::Path, time::Instant};

pub use segmentation::SegmentationData;

use crate::io::overlay_output;

/// Input source for [`run_overlay_grid`].
pub enum OverlayGridInput<'a> {
    /// Load segmentation from a `.npy` file.
    NpyPath(&'a Path),
    /// Use in-memory segmentation data.
    Segmentation(SegmentationData),
}

impl<'a> From<&'a Path> for OverlayGridInput<'a> {
    fn from(path: &'a Path) -> Self {
        Self::NpyPath(path)
    }
}

impl From<SegmentationData> for OverlayGridInput<'_> {
    fn from(seg: SegmentationData) -> Self {
        Self::Segmentation(seg)
    }
}

/// Run overlay-grid from either a `.npy` file or in-memory segmentation data.
///
/// Returns `Ok(())` on success. If `dry_run` is true, everything is computed
/// but no output file is written.
pub fn run_overlay_grid(
    input: OverlayGridInput<'_>,
    output_path: &Path,
    max_depth: u32,
    smoothing_iters: u32,
    dry_run: bool,
) -> anyhow::Result<()> {
    let seg = match input {
        OverlayGridInput::NpyPath(path) => SegmentationData::from_npy(path)?,
        OverlayGridInput::Segmentation(seg) => seg,
    };

    println!(
        "Loaded segmentation: {}x{} ({} pixels)",
        seg.width,
        seg.height,
        seg.width * seg.height
    );

    let t0 = Instant::now();
    let mut map = adaptive_grid::overlay_grid_segmentation::<f64>(&seg, max_depth);
    println!("refinement took {:.3} s", t0.elapsed().as_secs_f64());

    // Regularisation
    let t1 = Instant::now();
    regularisation::regularize_map(&mut map);
    println!("regularize_map took {:.3} s", t1.elapsed().as_secs_f64());

    // Dualization
    let t2 = Instant::now();
    let map = dualization::dualize_map(&map);
    println!("dualize_map took {:.3} s", t2.elapsed().as_secs_f64());

    if smoothing_iters > 0 {
        let ts = Instant::now();
        smoothing::laplacian_smoothing(&map, smoothing_iters, 0.5f64);
        println!("smoothing took {:.3} s", ts.elapsed().as_secs_f64());
    }

    if !dry_run {
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        overlay_output::save_geogram_with_attributes(&map, output_path)?;
    } else {
        println!("Dry-run: skipping output file write");
    }

    Ok(())
}

#[cfg(test)]
mod tests;
