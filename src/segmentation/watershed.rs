//! Watershed segmentation algorithms for 2D pixel grids and 3D voxel grids
//!
//! Implements Priority-Flood based watershed labeling algorithms adapted from
//! Barnes et al. (2014) "Priority-Flood: An Optimal Depression-Filling and
//! Watershed-Labeling Algorithm for Digital Elevation Models".
//!
//! The key insight: treating a distance field as "elevation" allows us to
//! segment the volume into basins that drain toward local maxima (centers
//! of maximal inscribed spheres/circles).

use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet},
    io::Write,
    path::Path,
};

use rayon::prelude::*;

use crate::segmentation::grid::VoxelGrid;

// ============================================================================
// Shared types
// ============================================================================

/// A cell in the priority queue with its coordinates and distance value
#[derive(Debug, Clone, Copy)]
struct PriorityCell {
    /// Flat index into the grid
    index: usize,
    /// Distance value (used for priority ordering)
    distance: f32,
}

impl PartialEq for PriorityCell {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}

impl Eq for PriorityCell {}

impl PartialOrd for PriorityCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PriorityCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: higher distance values have higher priority
        // We want to process from high distance (local maxima) toward low distance (surface)
        self.distance
            .partial_cmp(&other.distance)
            .unwrap_or(Ordering::Equal)
    }
}

/// Union-Find (Disjoint Set Union) data structure for efficient region merging
struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u32>,
}

impl UnionFind {
    fn new(size: u32) -> Self {
        let parent: Vec<u32> = (0..size).collect();
        let rank = vec![0; size as usize];
        UnionFind { parent, rank }
    }

    /// Find the root of the set containing x, with path compression
    fn find(&mut self, x: u32) -> u32 {
        if self.parent[x as usize] != x {
            self.parent[x as usize] = self.find(self.parent[x as usize]);
        }
        self.parent[x as usize]
    }

    /// Union the sets containing x and y, using rank to keep tree balanced
    fn union(&mut self, x: u32, y: u32) -> bool {
        let root_x = self.find(x);
        let root_y = self.find(y);

        if root_x == root_y {
            return false;
        }

        match self.rank[root_x as usize].cmp(&self.rank[root_y as usize]) {
            Ordering::Less => {
                self.parent[root_x as usize] = root_y;
            }
            Ordering::Greater => {
                self.parent[root_y as usize] = root_x;
            }
            Ordering::Equal => {
                self.parent[root_y as usize] = root_x;
                self.rank[root_x as usize] += 1;
            }
        }
        true
    }
}

/// Relabel all voxels/pixels according to union-find results, returning the
/// number of distinct non-zero labels after relabeling.
fn relabel_with_union_find(labels: &mut [u32], uf: &mut UnionFind) -> u32 {
    let mut root_to_new_label: HashMap<u32, u32> = HashMap::new();
    let mut next_label = 1u32;

    for label in labels.iter_mut() {
        if *label == 0 {
            continue;
        }
        let root = uf.find(*label);
        let new_label = *root_to_new_label.entry(root).or_insert_with(|| {
            let l = next_label;
            next_label += 1;
            l
        });
        *label = new_label;
    }

    next_label - 1
}

// ============================================================================
// 3D watershed
// ============================================================================

/// Result of watershed segmentation
#[derive(Debug, Clone)]
pub struct WatershedResult {
    /// Label for each voxel (0 = unlabeled/boundary, 1+ = basin label)
    pub labels: Vec<u32>,
    /// Seed labels: only the seed voxels have non-zero labels (before flooding)
    pub seed_labels: Vec<u32>,
    /// Number of basins found
    pub num_basins: u32,
}

/// Result of region merging
#[derive(Debug, Clone)]
pub struct MergeResult {
    /// Number of merges performed
    pub merges_performed: usize,
    /// Final number of distinct basins
    pub final_num_basins: u32,
}

/// Result of small region merging
#[derive(Debug, Clone)]
pub struct SmallRegionMergeResult {
    /// Number of regions merged
    pub regions_merged: usize,
    /// Final number of distinct basins
    pub final_num_basins: u32,
}

/// 3D neighbor offsets for 6-connectivity (face neighbors only)
const NEIGHBORS_6: [(i32, i32, i32); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

/// 3D neighbor offsets for 26-connectivity (face, edge, and corner neighbors)
const NEIGHBORS_26: [(i32, i32, i32); 26] = [
    // Face neighbors (6)
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    // Edge neighbors (12)
    (1, 1, 0),
    (1, -1, 0),
    (-1, 1, 0),
    (-1, -1, 0),
    (1, 0, 1),
    (1, 0, -1),
    (-1, 0, 1),
    (-1, 0, -1),
    (0, 1, 1),
    (0, 1, -1),
    (0, -1, 1),
    (0, -1, -1),
    // Corner neighbors (8)
    (1, 1, 1),
    (1, 1, -1),
    (1, -1, 1),
    (1, -1, -1),
    (-1, 1, 1),
    (-1, 1, -1),
    (-1, -1, 1),
    (-1, -1, -1),
];

/// Convert 3D coordinates to flat index
#[inline]
pub fn coords_to_index(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + j * nx + k * nx * ny
}

/// Convert flat index to 3D coordinates
#[inline]
pub fn index_to_coords(idx: usize, nx: usize, ny: usize) -> (usize, usize, usize) {
    let k = idx / (nx * ny);
    let remainder = idx % (nx * ny);
    let j = remainder / nx;
    let i = remainder % nx;
    (i, j, k)
}

/// Check if coordinates are within bounds
#[inline]
fn in_bounds(i: i32, j: i32, k: i32, nx: usize, ny: usize, nz: usize) -> bool {
    i >= 0 && j >= 0 && k >= 0 && (i as usize) < nx && (j as usize) < ny && (k as usize) < nz
}

/// Find local maxima in the distance field
///
/// A voxel is a local maximum if its distance value is greater than or equal to
/// all of its neighbors (using the specified connectivity).
///
/// # Arguments
/// * `distance_field` - The distance values for each voxel
/// * `dimensions` - Grid dimensions (nx, ny, nz)
/// * `use_26_connectivity` - If true, use 26-connectivity; otherwise use 6-connectivity
///
/// # Returns
/// Vector of flat indices of local maxima
pub fn find_local_maxima(
    distance_field: &[f32],
    dimensions: (usize, usize, usize),
    use_26_connectivity: bool,
) -> Vec<usize> {
    let (nx, ny, nz) = dimensions;
    let total = nx * ny * nz;
    let neighbors: &[(i32, i32, i32)] = if use_26_connectivity {
        &NEIGHBORS_26
    } else {
        &NEIGHBORS_6
    };

    // Parallel search for local maxima
    (0..total)
        .into_par_iter()
        .filter_map(|idx| {
            let (i, j, k) = index_to_coords(idx, nx, ny);
            let value = distance_field[idx];

            let is_maximum = neighbors.iter().all(|&(di, dj, dk)| {
                let ni = i as i32 + di;
                let nj = j as i32 + dj;
                let nk = k as i32 + dk;

                if in_bounds(ni, nj, nk, nx, ny, nz) {
                    let neighbor_idx =
                        coords_to_index(ni as usize, nj as usize, nk as usize, nx, ny);
                    distance_field[neighbor_idx] <= value
                } else {
                    true // Out of bounds neighbors don't disqualify
                }
            });

            if is_maximum {
                Some(idx)
            } else {
                None
            }
        })
        .collect()
}

/// Original Priority-Flood with Watershed Labels (Barnes et al. 2014, Algorithm 5)
///
/// This is the simple, reference implementation. It seeds watersheds from local
/// maxima of the distance field and propagates labels downhill toward the surface.
///
/// The algorithm processes voxels in order of decreasing distance (from interior
/// toward surface), assigning each voxel to the same watershed as its highest
/// already-processed neighbor.
///
/// # Arguments
/// * `distance_field` - The distance values for each voxel
/// * `dimensions` - Grid dimensions (nx, ny, nz)
/// * `use_26_connectivity` - If true, use 26-connectivity; otherwise use 6-connectivity
/// * `animation_frames` - Optional number of animation frames to generate
/// * `animation_dir` - Optional directory to save animation frames
/// * `grid` - Reference to VoxelGrid for saving animation frames
///
/// # Returns
/// WatershedResult containing labels for each voxel
pub fn priority_flood_watershed(
    distance_field: &[f32],
    dimensions: (usize, usize, usize),
    use_26_connectivity: bool,
    animation_frames: Option<usize>,
    animation_dir: Option<&Path>,
    grid: &VoxelGrid,
) -> WatershedResult {
    let (nx, ny, nz) = dimensions;
    let total = nx * ny * nz;

    let neighbors: &[(i32, i32, i32)] = if use_26_connectivity {
        &NEIGHBORS_26
    } else {
        &NEIGHBORS_6
    };

    // Initialize labels (0 = unprocessed)
    let mut labels = vec![0u32; total];

    // Track which cells have been processed
    let mut closed = vec![false; total];

    // Priority queue (max-heap by distance)
    let mut open: BinaryHeap<PriorityCell> = BinaryHeap::new();

    // Find local maxima to seed the watersheds
    println!("Finding local maxima in distance field...");
    let local_maxima = find_local_maxima(distance_field, dimensions, use_26_connectivity);
    println!("  Found {} local maxima", local_maxima.len());

    let filtered_maxima = local_maxima;

    // Seed each local maximum with a unique label
    let mut current_label = 1u32;
    for &idx in &filtered_maxima {
        labels[idx] = current_label;
        closed[idx] = true;
        open.push(PriorityCell {
            index: idx,
            distance: distance_field[idx],
        });
        current_label += 1;
    }

    let num_basins = current_label - 1;
    println!("  Seeded {} watershed basins", num_basins);

    // Store seed labels before flooding (only seeds have non-zero labels at this point)
    let seed_labels = labels.clone();

    // Animation setup
    let (frame_interval, num_frames) = if let Some(frames) = animation_frames {
        let total_to_process = total - filtered_maxima.len();
        let interval = if total_to_process > 0 && frames > 0 {
            (total_to_process / frames).max(1)
        } else {
            usize::MAX
        };
        println!(
            "  Animation: {} frames (interval: {} voxels)",
            frames, interval
        );
        (interval, frames)
    } else {
        (usize::MAX, 0)
    };
    let mut frame_count = 0usize;
    let mut next_frame_at = frame_interval;

    // Save initial frame (just the seeds)
    if let (Some(_), Some(dir)) = (animation_frames, animation_dir) {
        save_animation_frame(grid, &labels, &seed_labels, dir, frame_count);
        frame_count += 1;
    }

    // Process cells in order of decreasing distance (Priority-Flood)
    println!("Running Priority-Flood watershed labeling...");
    let mut processed = filtered_maxima.len();

    while let Some(cell) = open.pop() {
        let (ci, cj, ck) = index_to_coords(cell.index, nx, ny);

        // If this cell doesn't have a label yet, find the best labeled neighbor
        // (the one with the highest distance value)
        if labels[cell.index] == 0 {
            let mut best_label = 0u32;
            let mut best_distance = f32::NEG_INFINITY;

            for &(di, dj, dk) in neighbors {
                let ni = ci as i32 + di;
                let nj = cj as i32 + dj;
                let nk = ck as i32 + dk;

                if !in_bounds(ni, nj, nk, nx, ny, nz) {
                    continue;
                }

                let neighbor_idx = coords_to_index(ni as usize, nj as usize, nk as usize, nx, ny);
                let neighbor_label = labels[neighbor_idx];

                if neighbor_label != 0 && distance_field[neighbor_idx] > best_distance {
                    best_distance = distance_field[neighbor_idx];
                    best_label = neighbor_label;
                }
            }

            labels[cell.index] = best_label;
        }

        // Add unlabeled, unqueued neighbors to the priority queue
        for &(di, dj, dk) in neighbors {
            let ni = ci as i32 + di;
            let nj = cj as i32 + dj;
            let nk = ck as i32 + dk;

            if !in_bounds(ni, nj, nk, nx, ny, nz) {
                continue;
            }

            let neighbor_idx = coords_to_index(ni as usize, nj as usize, nk as usize, nx, ny);

            if closed[neighbor_idx] {
                continue;
            }

            closed[neighbor_idx] = true;
            open.push(PriorityCell {
                index: neighbor_idx,
                distance: distance_field[neighbor_idx],
            });

            processed += 1;

            // Animation: save frame at regular intervals
            if let (Some(_), Some(dir)) = (animation_frames, animation_dir) {
                if processed >= next_frame_at && frame_count < num_frames {
                    save_animation_frame(grid, &labels, &seed_labels, dir, frame_count);
                    frame_count += 1;
                    next_frame_at += frame_interval;
                }
            }

            if processed.is_multiple_of(50000) {
                print!(
                    "\rProgress: {:.1}%",
                    (processed as f32 / total as f32) * 100.0
                );
                std::io::stdout().flush().ok();
            }
        }
    }

    // Save final frame
    if let (Some(_), Some(dir)) = (animation_frames, animation_dir) {
        save_animation_frame(grid, &labels, &seed_labels, dir, frame_count);
        frame_count += 1;
        println!("\n  Animation: saved {} frames to {:?}", frame_count, dir);
    }

    println!("\rProgress: 100.0%");
    println!("Watershed labeling complete!");

    WatershedResult {
        labels,
        seed_labels,
        num_basins,
    }
}

/// Merge regions based on distance field values at interface voxels
///
/// Looks at the distance field value at each interface voxel between regions.
/// If the distance is above the threshold, the regions are merged.
///
/// # Arguments
/// * `labels` - Mutable slice of labels to be modified in place
/// * `distance_field` - The distance values for each voxel
/// * `dimensions` - Grid dimensions (nx, ny, nz)
/// * `distance_threshold` - Distance threshold; interfaces with distance > threshold are merged
///
/// # Returns
/// MergeResult with statistics about the merging operation
pub fn merge_by_distance_field(
    labels: &mut [u32],
    distance_field: &[f32],
    dimensions: (usize, usize, usize),
    distance_threshold: f32,
) -> MergeResult {
    // threshold == 0 means merging is disabled
    if distance_threshold <= 0.0 {
        let max_label = labels.iter().max().copied().unwrap_or(0);
        return MergeResult {
            merges_performed: 0,
            final_num_basins: max_label,
        };
    }

    let (nx, ny, nz) = dimensions;
    let total = nx * ny * nz;

    // Find all boundary voxel pairs where distance > threshold (parallel)
    let mergeable_pairs: HashSet<(u32, u32)> = (0..total)
        .into_par_iter()
        .fold(HashSet::new, |mut local_pairs, idx| {
            let (i, j, k) = index_to_coords(idx, nx, ny);
            let label_a = labels[idx];

            if label_a == 0 {
                return local_pairs;
            }

            for &(di, dj, dk) in &NEIGHBORS_6 {
                let ni = i as i32 + di;
                let nj = j as i32 + dj;
                let nk = k as i32 + dk;

                if !in_bounds(ni, nj, nk, nx, ny, nz) {
                    continue;
                }

                let neighbor_idx = coords_to_index(ni as usize, nj as usize, nk as usize, nx, ny);
                let label_b = labels[neighbor_idx];

                if label_b == 0 || label_b == label_a {
                    continue;
                }

                let distance_at_interface = distance_field[idx];

                if distance_at_interface > distance_threshold {
                    let key = if label_a < label_b {
                        (label_a, label_b)
                    } else {
                        (label_b, label_a)
                    };
                    local_pairs.insert(key);
                }
            }

            local_pairs
        })
        .reduce(HashSet::new, |mut a, b| {
            a.extend(b);
            a
        });

    let max_label = labels.iter().max().copied().unwrap_or(0);

    let mut uf = UnionFind::new(max_label + 1);
    let mut merges_performed = 0;

    for (label_a, label_b) in mergeable_pairs {
        if uf.union(label_a, label_b) {
            merges_performed += 1;
        }
    }

    let final_num_basins = relabel_with_union_find(labels, &mut uf);

    MergeResult {
        merges_performed,
        final_num_basins,
    }
}

/// Merge small regions into their largest neighboring region
///
/// Regions with fewer voxels than `min_size` are merged into the neighboring
/// region with which they share the largest cumulative boundary (most adjacent voxels).
///
/// This process is repeated until no small regions remain, since merging
/// a small region might create another small region.
///
/// # Arguments
/// * `labels` - Mutable slice of labels to be modified in place
/// * `dimensions` - Grid dimensions (nx, ny, nz)
/// * `min_size` - Minimum region size in voxels; smaller regions will be merged
///
/// # Returns
/// SmallRegionMergeResult with statistics about the merging process
pub fn merge_small_regions(
    labels: &mut [u32],
    dimensions: (usize, usize, usize),
    min_size: usize,
) -> SmallRegionMergeResult {
    // min_size == 0 means merging is disabled
    if min_size == 0 {
        let max_label = labels.iter().max().copied().unwrap_or(0);
        return SmallRegionMergeResult {
            regions_merged: 0,
            final_num_basins: max_label,
        };
    }

    let (nx, ny, nz) = dimensions;
    let total = nx * ny * nz;
    let mut total_merged = 0usize;

    // Repeat until no small regions remain
    loop {
        let max_label = labels.iter().max().copied().unwrap_or(0);
        if max_label == 0 {
            break;
        }

        // Count region sizes
        let mut region_sizes: Vec<usize> = vec![0; (max_label + 1) as usize];
        for &label in labels.iter() {
            if label > 0 {
                region_sizes[label as usize] += 1;
            }
        }

        // Find small regions
        let small_regions: Vec<u32> = (1..=max_label)
            .filter(|&label| {
                let size = region_sizes[label as usize];
                size > 0 && size < min_size
            })
            .collect();

        if small_regions.is_empty() {
            break;
        }

        // Compute boundary sizes between all pairs of adjacent regions (parallel)
        let boundary_counts: HashMap<(u32, u32), usize> = (0..total)
            .into_par_iter()
            .fold(HashMap::new, |mut local_counts, idx| {
                let (i, j, k) = index_to_coords(idx, nx, ny);
                let label_a = labels[idx];

                if label_a == 0 {
                    return local_counts;
                }

                for &(di, dj, dk) in &NEIGHBORS_6 {
                    let ni = i as i32 + di;
                    let nj = j as i32 + dj;
                    let nk = k as i32 + dk;

                    if !in_bounds(ni, nj, nk, nx, ny, nz) {
                        continue;
                    }

                    let neighbor_idx =
                        coords_to_index(ni as usize, nj as usize, nk as usize, nx, ny);
                    let label_b = labels[neighbor_idx];

                    if label_b == 0 || label_b == label_a {
                        continue;
                    }

                    let key = if label_a < label_b {
                        (label_a, label_b)
                    } else {
                        (label_b, label_a)
                    };

                    *local_counts.entry(key).or_insert(0) += 1;
                }

                local_counts
            })
            .reduce(HashMap::new, |mut a, b| {
                for (key, count) in b {
                    *a.entry(key).or_insert(0) += count;
                }
                a
            });

        // Build a map from small region -> best neighbor to merge into
        let merge_map = build_merge_map(&small_regions, &boundary_counts, &region_sizes);

        if merge_map.is_empty() {
            break;
        }

        // Use Union-Find to resolve merge chains
        let mut uf = UnionFind::new(max_label + 1);

        for (&small_label, &target_label) in &merge_map {
            uf.union(small_label, target_label);
        }

        relabel_with_union_find(labels, &mut uf);
        total_merged += merge_map.len();
    }

    let final_num_basins = labels
        .iter()
        .filter(|&&l| l > 0)
        .collect::<HashSet<_>>()
        .len() as u32;

    SmallRegionMergeResult {
        regions_merged: total_merged,
        final_num_basins,
    }
}

/// Save an animation frame of the watershed progress
///
/// Saves the current state of watershed labels as a Geogram hex grid file.
/// Frame files are named frame_NNNN.geogram where NNNN is zero-padded frame number.
fn save_animation_frame(
    grid: &VoxelGrid,
    labels: &[u32],
    seed_labels: &[u32],
    output_dir: &Path,
    frame_number: usize,
) {
    let frame_path = output_dir.join(format!("frame_{:04}.geogram", frame_number));

    // Use the grid's save method - labels with 0 indicate unprocessed voxels
    // Note: we use the quiet version to avoid spam during animation
    if let Err(e) = grid.save_geogram_hex_with_watershed_quiet(&frame_path, labels, seed_labels) {
        eprintln!(
            "Warning: Failed to save animation frame {}: {}",
            frame_number, e
        );
    }
}

// ============================================================================
// 2D watershed
// ============================================================================

/// Result of 2D watershed segmentation
#[derive(Debug, Clone)]
pub struct Watershed2DResult {
    /// Label for each pixel (0 = unlabeled/boundary, 1+ = basin label)
    pub labels: Vec<u32>,
    /// Seed labels: only the seed pixels have non-zero labels (before flooding)
    pub seed_labels: Vec<u32>,
    /// Number of basins found
    pub num_basins: u32,
}

/// Result of 2D region merging
#[derive(Debug, Clone)]
pub struct Merge2DResult {
    /// Number of merges performed
    pub merges_performed: usize,
    /// Final number of distinct basins
    pub final_num_basins: u32,
}

/// Result of 2D small region merging
#[derive(Debug, Clone)]
pub struct SmallRegionMerge2DResult {
    /// Number of regions merged
    pub regions_merged: usize,
    /// Final number of distinct basins
    pub final_num_basins: u32,
}

/// 2D neighbor offsets for 4-connectivity (cardinal directions only)
const NEIGHBORS_4: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// 2D neighbor offsets for 8-connectivity (cardinal and diagonal)
const NEIGHBORS_8: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

/// Convert 2D coordinates to flat index
#[inline]
pub fn coords_to_index_2d(i: usize, j: usize, nx: usize) -> usize {
    i + j * nx
}

/// Convert flat index to 2D coordinates
#[inline]
pub fn index_to_coords_2d(idx: usize, nx: usize) -> (usize, usize) {
    let j = idx / nx;
    let i = idx % nx;
    (i, j)
}

/// Check if 2D coordinates are within bounds
#[inline]
fn in_bounds_2d(i: i32, j: i32, nx: usize, ny: usize) -> bool {
    i >= 0 && j >= 0 && (i as usize) < nx && (j as usize) < ny
}

/// Find local maxima in the 2D distance field
///
/// A pixel is a local maximum if its distance value is greater than or equal to
/// all of its neighbors (using the specified connectivity).
pub fn find_local_maxima_2d(
    distance_field: &[f32],
    dimensions: (usize, usize),
    use_8_connectivity: bool,
) -> Vec<usize> {
    let (nx, ny) = dimensions;
    let total = nx * ny;
    let neighbors: &[(i32, i32)] = if use_8_connectivity {
        &NEIGHBORS_8
    } else {
        &NEIGHBORS_4
    };

    (0..total)
        .into_par_iter()
        .filter_map(|idx| {
            let (i, j) = index_to_coords_2d(idx, nx);
            let value = distance_field[idx];

            let is_maximum = neighbors.iter().all(|&(di, dj)| {
                let ni = i as i32 + di;
                let nj = j as i32 + dj;

                if in_bounds_2d(ni, nj, nx, ny) {
                    let neighbor_idx = coords_to_index_2d(ni as usize, nj as usize, nx);
                    distance_field[neighbor_idx] <= value
                } else {
                    true
                }
            });

            if is_maximum {
                Some(idx)
            } else {
                None
            }
        })
        .collect()
}

/// 2D Priority-Flood Watershed Labeling
///
/// Seeds watersheds from local maxima of the distance field and propagates
/// labels toward the boundary (low distance values).
pub fn priority_flood_watershed_2d(
    distance_field: &[f32],
    dimensions: (usize, usize),
    use_8_connectivity: bool,
) -> Watershed2DResult {
    let (nx, ny) = dimensions;
    let total = nx * ny;

    let neighbors: &[(i32, i32)] = if use_8_connectivity {
        &NEIGHBORS_8
    } else {
        &NEIGHBORS_4
    };

    let mut labels = vec![0u32; total];
    let mut closed = vec![false; total];
    let mut open: BinaryHeap<PriorityCell> = BinaryHeap::new();

    // Find local maxima to seed the watersheds
    println!("Finding local maxima in 2D distance field...");
    let local_maxima = find_local_maxima_2d(distance_field, dimensions, use_8_connectivity);
    println!("  Found {} local maxima", local_maxima.len());

    let filtered_maxima = local_maxima;

    // Seed each local maximum with a unique label
    let mut current_label = 1u32;
    for &idx in &filtered_maxima {
        labels[idx] = current_label;
        closed[idx] = true;
        open.push(PriorityCell {
            index: idx,
            distance: distance_field[idx],
        });
        current_label += 1;
    }

    let num_basins = current_label - 1;
    println!("  Seeded {} watershed basins", num_basins);

    let seed_labels = labels.clone();

    // Process cells in order of decreasing distance (Priority-Flood)
    println!("Running 2D Priority-Flood watershed labeling...");
    let mut processed = filtered_maxima.len();

    while let Some(cell) = open.pop() {
        let (ci, cj) = index_to_coords_2d(cell.index, nx);

        if labels[cell.index] == 0 {
            let mut best_label = 0u32;
            let mut best_distance = f32::NEG_INFINITY;

            for &(di, dj) in neighbors {
                let ni = ci as i32 + di;
                let nj = cj as i32 + dj;

                if !in_bounds_2d(ni, nj, nx, ny) {
                    continue;
                }

                let neighbor_idx = coords_to_index_2d(ni as usize, nj as usize, nx);
                let neighbor_label = labels[neighbor_idx];

                if neighbor_label != 0 && distance_field[neighbor_idx] > best_distance {
                    best_distance = distance_field[neighbor_idx];
                    best_label = neighbor_label;
                }
            }

            labels[cell.index] = best_label;
        }

        for &(di, dj) in neighbors {
            let ni = ci as i32 + di;
            let nj = cj as i32 + dj;

            if !in_bounds_2d(ni, nj, nx, ny) {
                continue;
            }

            let neighbor_idx = coords_to_index_2d(ni as usize, nj as usize, nx);

            if closed[neighbor_idx] {
                continue;
            }

            closed[neighbor_idx] = true;
            open.push(PriorityCell {
                index: neighbor_idx,
                distance: distance_field[neighbor_idx],
            });

            processed += 1;

            if processed.is_multiple_of(10000) {
                print!(
                    "\rProgress: {:.1}%",
                    (processed as f32 / total as f32) * 100.0
                );
                std::io::stdout().flush().ok();
            }
        }
    }

    println!("\rProgress: 100.0%");
    println!("2D Watershed labeling complete!");

    Watershed2DResult {
        labels,
        seed_labels,
        num_basins,
    }
}

/// Merge 2D regions based on distance field values at interface pixels
pub fn merge_by_distance_field_2d(
    labels: &mut [u32],
    distance_field: &[f32],
    dimensions: (usize, usize),
    distance_threshold: f32,
) -> Merge2DResult {
    if distance_threshold <= 0.0 {
        let max_label = labels.iter().max().copied().unwrap_or(0);
        return Merge2DResult {
            merges_performed: 0,
            final_num_basins: max_label,
        };
    }

    let (nx, ny) = dimensions;
    let total = nx * ny;

    let mergeable_pairs: HashSet<(u32, u32)> = (0..total)
        .into_par_iter()
        .fold(HashSet::new, |mut local_pairs, idx| {
            let (i, j) = index_to_coords_2d(idx, nx);
            let label_a = labels[idx];

            if label_a == 0 {
                return local_pairs;
            }

            for &(di, dj) in &NEIGHBORS_4 {
                let ni = i as i32 + di;
                let nj = j as i32 + dj;

                if !in_bounds_2d(ni, nj, nx, ny) {
                    continue;
                }

                let neighbor_idx = coords_to_index_2d(ni as usize, nj as usize, nx);
                let label_b = labels[neighbor_idx];

                if label_b == 0 || label_b == label_a {
                    continue;
                }

                let distance_at_interface = distance_field[idx];

                if distance_at_interface > distance_threshold {
                    let key = if label_a < label_b {
                        (label_a, label_b)
                    } else {
                        (label_b, label_a)
                    };
                    local_pairs.insert(key);
                }
            }

            local_pairs
        })
        .reduce(HashSet::new, |mut a, b| {
            a.extend(b);
            a
        });

    let max_label = labels.iter().max().copied().unwrap_or(0);

    let mut uf = UnionFind::new(max_label + 1);
    let mut merges_performed = 0;

    for (label_a, label_b) in mergeable_pairs {
        if uf.union(label_a, label_b) {
            merges_performed += 1;
        }
    }

    let final_num_basins = relabel_with_union_find(labels, &mut uf);

    Merge2DResult {
        merges_performed,
        final_num_basins,
    }
}

/// Merge small 2D regions into their largest neighboring region
pub fn merge_small_regions_2d(
    labels: &mut [u32],
    dimensions: (usize, usize),
    min_size: usize,
) -> SmallRegionMerge2DResult {
    if min_size == 0 {
        let max_label = labels.iter().max().copied().unwrap_or(0);
        return SmallRegionMerge2DResult {
            regions_merged: 0,
            final_num_basins: max_label,
        };
    }

    let (nx, ny) = dimensions;
    let total = nx * ny;
    let mut total_merged = 0usize;

    loop {
        let max_label = labels.iter().max().copied().unwrap_or(0);
        if max_label == 0 {
            break;
        }

        let mut region_sizes: Vec<usize> = vec![0; (max_label + 1) as usize];
        for &label in labels.iter() {
            if label > 0 {
                region_sizes[label as usize] += 1;
            }
        }

        let small_regions: Vec<u32> = (1..=max_label)
            .filter(|&label| {
                let size = region_sizes[label as usize];
                size > 0 && size < min_size
            })
            .collect();

        if small_regions.is_empty() {
            break;
        }

        // Compute boundary sizes between adjacent regions
        let boundary_counts: HashMap<(u32, u32), usize> = (0..total)
            .into_par_iter()
            .fold(HashMap::new, |mut local_counts, idx| {
                let (i, j) = index_to_coords_2d(idx, nx);
                let label_a = labels[idx];

                if label_a == 0 {
                    return local_counts;
                }

                for &(di, dj) in &NEIGHBORS_4 {
                    let ni = i as i32 + di;
                    let nj = j as i32 + dj;

                    if !in_bounds_2d(ni, nj, nx, ny) {
                        continue;
                    }

                    let neighbor_idx = coords_to_index_2d(ni as usize, nj as usize, nx);
                    let label_b = labels[neighbor_idx];

                    if label_b == 0 || label_b == label_a {
                        continue;
                    }

                    let key = if label_a < label_b {
                        (label_a, label_b)
                    } else {
                        (label_b, label_a)
                    };

                    *local_counts.entry(key).or_insert(0) += 1;
                }

                local_counts
            })
            .reduce(HashMap::new, |mut a, b| {
                for (key, count) in b {
                    *a.entry(key).or_insert(0) += count;
                }
                a
            });

        let merge_map = build_merge_map(&small_regions, &boundary_counts, &region_sizes);

        if merge_map.is_empty() {
            break;
        }

        let mut uf = UnionFind::new(max_label + 1);

        for (&small_label, &target_label) in &merge_map {
            uf.union(small_label, target_label);
        }

        relabel_with_union_find(labels, &mut uf);
        total_merged += merge_map.len();
    }

    let final_num_basins = labels
        .iter()
        .filter(|&&l| l > 0)
        .collect::<HashSet<_>>()
        .len() as u32;

    SmallRegionMerge2DResult {
        regions_merged: total_merged,
        final_num_basins,
    }
}

// ============================================================================
// Shared helpers
// ============================================================================

/// Build a merge map from small regions to their best (largest boundary) neighbor
fn build_merge_map(
    small_regions: &[u32],
    boundary_counts: &HashMap<(u32, u32), usize>,
    region_sizes: &[usize],
) -> HashMap<u32, u32> {
    let mut merge_map: HashMap<u32, u32> = HashMap::new();

    for &small_label in small_regions {
        let mut best_neighbor: Option<u32> = None;
        let mut best_boundary_size = 0usize;

        for (&(label_a, label_b), &count) in boundary_counts {
            let neighbor_label = if label_a == small_label {
                label_b
            } else if label_b == small_label {
                label_a
            } else {
                continue;
            };

            let neighbor_size = region_sizes[neighbor_label as usize];
            if neighbor_size == 0 {
                continue;
            }

            if count > best_boundary_size {
                best_boundary_size = count;
                best_neighbor = Some(neighbor_label);
            }
        }

        if let Some(neighbor) = best_neighbor {
            merge_map.insert(small_label, neighbor);
        }
    }

    merge_map
}
