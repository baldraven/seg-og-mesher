//! CLI argument definitions for seg-mesher

use std::path::PathBuf;

use clap::{Parser, Subcommand};

/// seg-mesher: Unified segmentation and meshing tool
///
/// Computes watershed segmentation on 2D/3D geometry and generates
/// adaptive overlay grids for meshing.
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Distance field generation and watershed segmentation (2D or 3D, auto-detected from input)
    Segmentation(SegmentationArgs),

    /// Build an adaptive overlay grid from a segmentation .npy file
    #[command(name = "overlay-grid")]
    OverlayGrid(OverlayGridArgs),

    /// Run the full pipeline: segmentation → overlay-grid
    Pipeline(PipelineArgs),

    /// File format conversions (e.g., .msh/.geo to .obj)
    Convert(ConvertArgs),
}

// ---------------------------------------------------------------------------
// Segmentation
// ---------------------------------------------------------------------------

/// Arguments for the segmentation subcommand.
///
/// The program automatically selects 2D or 3D mode based on the input file
/// extension:
///   - `.obj` → 2D line-based segmentation
///   - `.stl` → 3D surface-based segmentation
#[derive(Parser, Debug, Clone)]
pub struct SegmentationArgs {
    /// Input file or folder.
    ///
    /// If a folder is given, all compatible files (.obj, .stl) inside it are
    /// processed. If a single file is given, only that file is processed.
    #[arg(short, long)]
    pub input: PathBuf,

    /// Output directory (defaults to "output").
    ///
    /// Results are written into subfolders:
    ///   segmentation/  — .npy + .geogram of the segmentation
    ///   animation/     — optional animation frames
    #[arg(short, long, default_value = "output")]
    pub output_dir: PathBuf,

    /// Minimum feature size as a percentage of the geometry's max dimension.
    ///
    /// Specifies the feature size coefficient (as a percentage, where 100 = 100% of max dimension).
    /// The actual feature size is calculated as: feature_size = (min_feature_size / 100) × max_dimension
    ///
    /// This controls the resolution and merge threshold:
    ///   - Cell edge size = feature_size / 10
    ///   - Density = 10 / feature_size
    ///   - 2D merge threshold = √2/2 × cell_size + 50 % ε
    ///   - 3D merge threshold = √3/2 × cell_size + 50 % ε
    ///
    /// If not provided, defaults to 1 % for 2D geometries and 8 % for 3D geometries.
    #[arg(long)]
    pub min_feature: Option<f32>,

    /// Minimum region size (in pixels/voxels).
    ///
    /// Regions smaller than this are merged into the neighbour with which they
    /// share the largest boundary. 0 = disabled.
    #[arg(short = 's', long, default_value = "0")]
    pub small: usize,

    /// Use higher-connectivity neighborhood for watershed.
    ///
    /// This affects both local-maxima detection and region propagation:
    /// - 2D: enabled = 8-connectivity, disabled = 4-connectivity
    /// - 3D: enabled = 26-connectivity, disabled = 6-connectivity
    #[arg(long)]
    pub connectivity_8: bool,

    /// Use rasterisation-based distance field instead of exact distance (2D only).
    ///
    /// Faster but less accurate.
    /// 3D support is planned for future work.
    #[arg(long)]
    pub rasterisation: bool,

    /// Generate animation frames during watershed flooding.
    ///
    /// Value = number of frames to output. Frames are saved as Geogram files
    /// inside <output_dir>/animation/.
    #[arg(short = 'a', long)]
    pub animation: Option<usize>,

    /// Enable verbose output.
    #[arg(short, long)]
    pub verbose: bool,

    /// Dry-run: compute everything but write no files.
    #[arg(long)]
    pub dry_run: bool,
}

// ---------------------------------------------------------------------------
// Overlay-grid
// ---------------------------------------------------------------------------

/// Arguments for the overlay-grid subcommand.
///
/// Reads a .npy segmentation file (+ optional .npy.json sidecar with
/// bounding-box metadata) and builds an adaptive quad mesh.
#[derive(Parser, Debug, Clone)]
pub struct OverlayGridArgs {
    /// Input .npy file or folder containing .npy files.
    #[arg(short, long)]
    pub input: PathBuf,

    /// Output directory (defaults to "output").
    ///
    /// Mesh results go into <output_dir>/mesh/.
    #[arg(short, long, default_value = "output")]
    pub output_dir: PathBuf,

    /// Maximum adaptive-refinement depth.
    #[arg(short = 'd', long, default_value = "8")]
    pub max_depth: u32,

    /// Number of Laplacian-smoothing iterations.
    #[arg(short = 'S', long, default_value = "0")]
    pub smoothing: u32,

    /// Enable verbose output.
    #[arg(short, long)]
    pub verbose: bool,

    /// Dry-run: compute everything but write no files.
    #[arg(long)]
    pub dry_run: bool,
}

// ---------------------------------------------------------------------------
// Pipeline  (segmentation → overlay-grid)
// ---------------------------------------------------------------------------

/// Arguments for the pipeline subcommand.
///
/// Runs segmentation then overlay-grid in a single process, passing the
/// segmentation data directly in memory (no intermediate .npy needed on disk,
/// though the .npy is still written unless --dry-run is set).
#[derive(Parser, Debug)]
pub struct PipelineArgs {
    /// Input file or folder (same rules as `segmentation`).
    #[arg(short, long)]
    pub input: PathBuf,

    /// Output directory (defaults to "output").
    ///
    /// Subfolders: segmentation/, mesh/, animation/.
    #[arg(short, long, default_value = "output")]
    pub output_dir: PathBuf,

    // -- segmentation options -----------------------------------------------
    /// Minimum feature size in percent of max dimension (see `segmentation --help`).
    #[arg(long)]
    pub min_feature: Option<f32>,

    /// Minimum region size (see `segmentation --help`).
    #[arg(short = 's', long, default_value = "0")]
    pub small: usize,

    /// Use 8/26-connectivity (see `segmentation --help`).
    #[arg(long)]
    pub connectivity_8: bool,

    /// Use rasterisation-based distance field (2D, see `segmentation --help`).
    #[arg(long)]
    pub rasterisation: bool,

    /// Generate animation frames (see `segmentation --help`).
    #[arg(short = 'a', long)]
    pub animation: Option<usize>,

    // -- overlay-grid options -----------------------------------------------
    /// Maximum adaptive-refinement depth (see `overlay-grid --help`).
    #[arg(short = 'd', long, default_value = "8")]
    pub max_depth: u32,

    /// Number of Laplacian-smoothing iterations (see `overlay-grid --help`).
    #[arg(short = 'S', long, default_value = "0")]
    pub smoothing: u32,

    /// Enable verbose output.
    #[arg(short, long)]
    pub verbose: bool,

    /// Dry-run: compute everything but write no files.
    #[arg(long)]
    pub dry_run: bool,
}

// ---------------------------------------------------------------------------
// Convert
// ---------------------------------------------------------------------------

/// File-format conversion (e.g. .msh / .geo → .obj).
#[derive(Parser, Debug)]
pub struct ConvertArgs {
    /// Path to the input file (.msh or .geo).
    #[arg(short, long)]
    pub input: PathBuf,

    /// Path to the output file (.obj). Defaults to same name with .obj extension.
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Determine whether a file is a 2D input (.obj) or 3D input (.stl).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryKind {
    TwoD,
    ThreeD,
}

impl GeometryKind {
    /// Infer from file extension.
    pub fn from_path(path: &std::path::Path) -> Option<Self> {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_lowercase())
            .as_deref()
        {
            Some("obj") => Some(Self::TwoD),
            Some("stl") => Some(Self::ThreeD),
            _ => None,
        }
    }
}

/// Collect all compatible input files from a path (file or directory).
pub fn collect_input_files(path: &std::path::Path) -> Vec<PathBuf> {
    if path.is_file() {
        vec![path.to_path_buf()]
    } else if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| matches!(e.to_lowercase().as_str(), "obj" | "stl"))
                    .unwrap_or(false)
            })
            .collect();
        files.sort();
        files
    } else {
        vec![]
    }
}

/// Collect all .npy files from a path (file or directory).
pub fn collect_npy_files(path: &std::path::Path) -> Vec<PathBuf> {
    if path.is_file() {
        vec![path.to_path_buf()]
    } else if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_lowercase() == "npy")
                    .unwrap_or(false)
            })
            .collect();
        files.sort();
        files
    } else {
        vec![]
    }
}
