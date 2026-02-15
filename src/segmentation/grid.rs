//! Grid data structures for 2D pixel and 3D voxel representations
//!
//! Provides:
//! - `PixelGrid` — 2D binary image with distance field computation
//! - `VoxelGrid` — 3D binary volume with distance field computation
//! - 2D geometry types: `Point2`, `LineSegment`, `BoundingBox2D`, `Mesh2D`

use std::{
    collections::VecDeque,
    io::Write,
    sync::atomic::{AtomicUsize, Ordering},
};

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::{
    io::Mesh3D,
    segmentation::geometry::{BoundingBox, Point3},
};

// ============================================================================
// 2D geometry types
// ============================================================================

/// A 2D point (for geometry operations)
#[derive(Debug, Clone, Copy)]
pub struct Point2 {
    pub x: f32,
    pub y: f32,
}

impl Point2 {
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// A 2D line segment
#[derive(Debug, Clone, Copy)]
pub struct LineSegment {
    pub p0: Point2,
    pub p1: Point2,
}

impl LineSegment {
    pub fn new(p0: Point2, p1: Point2) -> Self {
        Self { p0, p1 }
    }

    /// Compute the closest point on this segment to a given point
    pub fn closest_point(&self, p: Point2) -> Point2 {
        let dx = self.p1.x - self.p0.x;
        let dy = self.p1.y - self.p0.y;
        let len_sq = dx * dx + dy * dy;

        if len_sq < 1e-12 {
            return self.p0;
        }

        let t = ((p.x - self.p0.x) * dx + (p.y - self.p0.y) * dy) / len_sq;
        let t = t.clamp(0.0, 1.0);

        Point2::new(self.p0.x + t * dx, self.p0.y + t * dy)
    }

    /// Compute distance from point to this segment
    pub fn distance_to_point(&self, p: Point2) -> f32 {
        let closest = self.closest_point(p);
        let dx = p.x - closest.x;
        let dy = p.y - closest.y;
        (dx * dx + dy * dy).sqrt()
    }
}

/// A 2D bounding box
#[derive(Debug, Clone, Copy)]
pub struct BoundingBox2D {
    pub min: Point2,
    pub max: Point2,
}

impl BoundingBox2D {
    pub fn new(min: Point2, max: Point2) -> Self {
        Self { min, max }
    }

    pub fn width(&self) -> f32 {
        self.max.x - self.min.x
    }

    pub fn height(&self) -> f32 {
        self.max.y - self.min.y
    }
}

/// A 2D mesh consisting of line segments
#[derive(Debug, Clone)]
pub struct Mesh2D {
    pub vertices: Vec<Point2>,
    pub segments: Vec<(usize, usize)>,
}

impl Mesh2D {
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            segments: Vec::new(),
        }
    }

    /// Iterate over all line segments
    pub fn iter_segments(&self) -> impl Iterator<Item = LineSegment> + '_ {
        self.segments.iter().filter_map(|&(i0, i1)| {
            if i0 < self.vertices.len() && i1 < self.vertices.len() {
                Some(LineSegment::new(self.vertices[i0], self.vertices[i1]))
            } else {
                None
            }
        })
    }

    /// Compute the bounding box of all vertices
    pub fn bounding_box(&self) -> Option<BoundingBox2D> {
        if self.vertices.is_empty() {
            return None;
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for v in &self.vertices {
            min_x = min_x.min(v.x);
            min_y = min_y.min(v.y);
            max_x = max_x.max(v.x);
            max_y = max_y.max(v.y);
        }

        Some(BoundingBox2D::new(
            Point2::new(min_x, min_y),
            Point2::new(max_x, max_y),
        ))
    }

    /// Number of line segments
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }
}

impl Default for Mesh2D {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// PixelGrid (2D)
// ============================================================================

/// A 2D pixel grid for binary image representation
#[derive(Debug, Clone)]
pub struct PixelGrid {
    /// Grid dimensions (nx, ny)
    pub dimensions: (usize, usize),
    /// Pixel size (assumed square)
    pub pixel_size: f32,
    /// Origin point (minimum corner)
    pub origin: Point2,
    /// Flattened pixel data (true = black/occupied, false = white/empty)
    data: Vec<bool>,
    /// Optional distance field: unsigned distance from each pixel center to nearest segment
    distance_field: Option<Vec<f32>>,
}

impl PixelGrid {
    /// Creates a new pixel grid from a bounding box and pixel density
    pub fn new(bbox: BoundingBox2D, pixels_per_unit: f32) -> Result<Self> {
        if pixels_per_unit <= 0.0 {
            anyhow::bail!("Pixels per unit must be positive");
        }

        let pixel_size = 1.0 / pixels_per_unit;

        let nx = (bbox.width() / pixel_size).ceil() as usize;
        let ny = (bbox.height() / pixel_size).ceil() as usize;

        let total_pixels = nx * ny;
        if total_pixels == 0 {
            anyhow::bail!("Grid dimensions cannot be zero");
        }

        Ok(Self {
            dimensions: (nx, ny),
            pixel_size,
            origin: bbox.min,
            data: vec![false; total_pixels],
            distance_field: None,
        })
    }

    /// Creates a pixel grid from a 2D mesh
    pub fn from_mesh(mesh: &Mesh2D, pixels_per_unit: f32) -> Result<Self> {
        let bbox = mesh
            .bounding_box()
            .ok_or_else(|| anyhow::anyhow!("Cannot create grid from empty mesh"))?;
        Self::new(bbox, pixels_per_unit)
    }

    /// Converts 2D indices to a flat array index
    #[inline]
    fn index(&self, i: usize, j: usize) -> usize {
        let (nx, _ny) = self.dimensions;
        i + j * nx
    }

    /// Checks if indices are within bounds
    #[inline]
    fn in_bounds(&self, i: usize, j: usize) -> bool {
        let (nx, ny) = self.dimensions;
        i < nx && j < ny
    }

    /// Gets the value at a pixel position
    pub fn get(&self, i: usize, j: usize) -> Option<bool> {
        if self.in_bounds(i, j) {
            Some(self.data[self.index(i, j)])
        } else {
            None
        }
    }

    /// Sets the value at a pixel position
    pub fn set(&mut self, i: usize, j: usize, value: bool) -> Result<()> {
        if !self.in_bounds(i, j) {
            anyhow::bail!("Pixel indices ({}, {}) out of bounds", i, j);
        }
        let idx = self.index(i, j);
        self.data[idx] = value;
        Ok(())
    }

    /// Fills all pixels in the grid (sets all to true)
    pub fn fill_all(&mut self) {
        for pixel in &mut self.data {
            *pixel = true;
        }
    }

    /// Returns the total number of pixels
    pub fn total_pixels(&self) -> usize {
        let (nx, ny) = self.dimensions;
        nx * ny
    }

    /// Returns the number of occupied (black) pixels
    pub fn occupied_count(&self) -> usize {
        self.data.iter().filter(|&&v| v).count()
    }

    /// Get pixel center coordinates
    pub fn pixel_center(&self, i: usize, j: usize) -> Point2 {
        Point2::new(
            self.origin.x + (i as f32 + 0.5) * self.pixel_size,
            self.origin.y + (j as f32 + 0.5) * self.pixel_size,
        )
    }

    /// Compute the unsigned distance field from all pixel centers to the nearest segment
    pub fn compute_distance_field(&mut self, mesh: &Mesh2D) -> Result<()> {
        let (nx, ny) = self.dimensions;
        let total = nx * ny;

        println!(
            "Computing 2D distance field for {}x{} grid ({} pixels)...",
            nx, ny, total
        );

        let segments: Vec<LineSegment> = mesh.iter_segments().collect();
        if segments.is_empty() {
            anyhow::bail!("Mesh has no segments for distance computation");
        }

        let mut distances = vec![0.0f32; total];
        let mut processed = 0;

        for j in 0..ny {
            for i in 0..nx {
                let center = self.pixel_center(i, j);

                let min_dist = segments
                    .iter()
                    .map(|seg| seg.distance_to_point(center))
                    .fold(f32::INFINITY, f32::min);

                let idx = self.index(i, j);
                distances[idx] = min_dist;

                processed += 1;
                if processed % 10000 == 0 {
                    print!(
                        "\rProgress: {:.1}%",
                        (processed as f32 / total as f32) * 100.0
                    );
                    std::io::stdout().flush().ok();
                }
            }
        }

        println!("\rProgress: 100.0%");
        self.distance_field = Some(distances);
        println!("Distance field computation complete!");
        Ok(())
    }

    /// Returns a reference to the distance field (if computed)
    pub fn distance_field(&self) -> Option<&[f32]> {
        self.distance_field.as_deref()
    }

    /// Rasterizes a line segment onto the pixel grid using Bresenham's algorithm
    /// Returns a vector of pixel coordinates (i, j) that the segment passes through
    fn rasterize_segment(&self, segment: &LineSegment) -> Vec<(usize, usize)> {
        let mut pixels = Vec::new();

        let x0 = ((segment.p0.x - self.origin.x) / self.pixel_size).floor() as i32;
        let y0 = ((segment.p0.y - self.origin.y) / self.pixel_size).floor() as i32;
        let x1 = ((segment.p1.x - self.origin.x) / self.pixel_size).floor() as i32;
        let y1 = ((segment.p1.y - self.origin.y) / self.pixel_size).floor() as i32;

        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;

        let mut x = x0;
        let mut y = y0;

        let (nx, ny) = self.dimensions;

        loop {
            if x >= 0 && y >= 0 && (x as usize) < nx && (y as usize) < ny {
                pixels.push((x as usize, y as usize));
            }

            if x == x1 && y == y1 {
                break;
            }

            let e2 = 2 * err;
            if e2 >= dy {
                if x == x1 {
                    break;
                }
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                if y == y1 {
                    break;
                }
                err += dx;
                y += sy;
            }
        }

        pixels
    }

    /// Compute distance field using rasterization and propagation
    ///
    /// This is an alternative to compute_distance_field that:
    /// 1. Rasterizes all segments onto the pixel grid (marking boundary pixels)
    /// 2. Propagates distances outward from boundary pixels using BFS
    ///
    /// This is faster than exact distance computation for large grids
    /// but may be less accurate near segment corners.
    pub fn compute_distance_field_rasterized(&mut self, mesh: &Mesh2D) -> Result<()> {
        let (nx, ny) = self.dimensions;
        let total = nx * ny;

        println!(
            "Computing rasterized 2D distance field for {}x{} grid ({} pixels)...",
            nx, ny, total
        );

        let segments: Vec<LineSegment> = mesh.iter_segments().collect();
        if segments.is_empty() {
            anyhow::bail!("Mesh has no segments for distance computation");
        }

        let mut distances = vec![f32::INFINITY; total];

        // Step 1: Rasterize all segments and mark boundary pixels (distance = 0)
        println!("  Rasterizing {} segments...", segments.len());
        let mut boundary_pixels: Vec<(usize, usize)> = Vec::new();

        for segment in &segments {
            let rasterized = self.rasterize_segment(segment);
            for (i, j) in rasterized {
                let idx = self.index(i, j);
                if distances[idx] == f32::INFINITY {
                    distances[idx] = 0.0;
                    boundary_pixels.push((i, j));
                }
            }
        }
        println!("  Boundary pixels marked: {}", boundary_pixels.len());

        // Step 2: Propagate distances using BFS (Chamfer distance-like approach)
        println!("  Propagating distance field...");

        let mut queue: VecDeque<(usize, usize)> = boundary_pixels.into_iter().collect();

        let cardinal_dist = self.pixel_size;
        let diagonal_dist = self.pixel_size * std::f32::consts::SQRT_2;

        let neighbors: [(i32, i32, f32); 8] = [
            (-1, 0, cardinal_dist),
            (1, 0, cardinal_dist),
            (0, -1, cardinal_dist),
            (0, 1, cardinal_dist),
            (-1, -1, diagonal_dist),
            (1, -1, diagonal_dist),
            (-1, 1, diagonal_dist),
            (1, 1, diagonal_dist),
        ];

        let mut processed = 0;
        let report_interval = total / 20;

        while let Some((i, j)) = queue.pop_front() {
            let current_idx = self.index(i, j);
            let current_dist = distances[current_idx];

            for (di, dj, step_dist) in &neighbors {
                let ni = i as i32 + di;
                let nj = j as i32 + dj;

                if ni >= 0 && nj >= 0 && (ni as usize) < nx && (nj as usize) < ny {
                    let neighbor_idx = self.index(ni as usize, nj as usize);
                    let new_dist = current_dist + step_dist;

                    if new_dist < distances[neighbor_idx] {
                        distances[neighbor_idx] = new_dist;
                        queue.push_back((ni as usize, nj as usize));
                    }
                }
            }

            processed += 1;
            if report_interval > 0 && processed % report_interval == 0 {
                print!(
                    "\rProgress: {:.1}%",
                    (processed as f32 / total as f32) * 100.0
                );
                std::io::stdout().flush().ok();
            }
        }

        println!("\rProgress: 100.0%");
        self.distance_field = Some(distances);
        println!("Rasterized distance field computation complete!");
        Ok(())
    }
}

// ============================================================================
// VoxelGrid (3D)
// ============================================================================

/// A 3D voxel grid for binary voxelization
#[derive(Debug, Clone)]
pub struct VoxelGrid {
    /// Grid dimensions (nx, ny, nz)
    pub dimensions: (usize, usize, usize),
    /// Voxel size (assumed cubic)
    pub voxel_size: f32,
    /// Origin point (minimum corner)
    pub origin: Point3,
    /// Flattened voxel data (true = black/occupied, false = white/empty)
    data: Vec<bool>,
    /// Optional distance field: unsigned distance from each voxel center to nearest surface
    distance_field: Option<Vec<f32>>,
}

impl VoxelGrid {
    /// Creates a new voxel grid from a bounding box and voxel density
    ///
    /// # Arguments
    /// * `bbox` - The bounding box to voxelize
    /// * `voxels_per_unit` - Number of voxels per unit length (pixel density)
    ///
    /// # Returns
    /// A new empty voxel grid
    pub fn new(bbox: BoundingBox, voxels_per_unit: f32) -> Result<Self> {
        if voxels_per_unit <= 0.0 {
            anyhow::bail!("Voxels per unit must be positive");
        }

        let voxel_size = 1.0 / voxels_per_unit;
        let size = bbox.size();

        let nx = (size.x / voxel_size).ceil() as usize;
        let ny = (size.y / voxel_size).ceil() as usize;
        let nz = (size.z / voxel_size).ceil() as usize;

        let total_voxels = nx * ny * nz;
        if total_voxels == 0 {
            anyhow::bail!("Grid dimensions cannot be zero");
        }

        Ok(Self {
            dimensions: (nx, ny, nz),
            voxel_size,
            origin: bbox.min,
            data: vec![false; total_voxels],
            distance_field: None,
        })
    }

    /// Creates a voxel grid from a mesh
    ///
    /// # Arguments
    /// * `mesh` - The mesh to voxelize
    /// * `voxels_per_unit` - Number of voxels per unit length (pixel density)
    ///
    /// # Returns
    /// A new empty voxel grid sized to fit the mesh
    pub fn from_mesh(mesh: &Mesh3D, voxels_per_unit: f32) -> Result<Self> {
        let bbox = mesh
            .bounding_box()
            .context("Cannot create grid from empty mesh")?;

        Self::new(bbox, voxels_per_unit)
    }

    /// Converts 3D indices to a flat array index
    #[inline]
    fn index(&self, i: usize, j: usize, k: usize) -> usize {
        let (nx, ny, _nz) = self.dimensions;
        i + j * nx + k * nx * ny
    }

    /// Checks if indices are within bounds
    #[inline]
    fn in_bounds(&self, i: usize, j: usize, k: usize) -> bool {
        let (nx, ny, nz) = self.dimensions;
        i < nx && j < ny && k < nz
    }

    /// Gets the value at a voxel position
    pub fn get(&self, i: usize, j: usize, k: usize) -> Option<bool> {
        if self.in_bounds(i, j, k) {
            Some(self.data[self.index(i, j, k)])
        } else {
            None
        }
    }

    /// Sets the value at a voxel position
    pub fn set(&mut self, i: usize, j: usize, k: usize, value: bool) -> Result<()> {
        if !self.in_bounds(i, j, k) {
            anyhow::bail!("Voxel indices ({}, {}, {}) out of bounds", i, j, k);
        }
        let idx = self.index(i, j, k);
        self.data[idx] = value;
        Ok(())
    }

    /// Fills all voxels in the grid (sets all to true)
    /// Used for distance field computation where we want distances for all voxels
    pub fn fill_all(&mut self) {
        for voxel in &mut self.data {
            *voxel = true;
        }
    }

    /// Returns the total number of voxels
    pub fn total_voxels(&self) -> usize {
        let (nx, ny, nz) = self.dimensions;
        nx * ny * nz
    }

    /// Computes an unsigned distance field for all voxels
    ///
    /// For each voxel center, this finds the nearest point on the mesh surface
    /// and computes the Euclidean distance. Requires the mesh to have a BVH.
    ///
    /// # Arguments
    /// * `mesh` - The mesh to compute distances to (must have BVH built)
    ///
    /// # Returns
    /// Ok(()) if successful, Err if the mesh has no BVH
    pub fn compute_distance_field(&mut self, mesh: &Mesh3D) -> Result<()> {
        let bvh = mesh
            .bvh
            .as_ref()
            .context("Mesh must have BVH for distance field computation")?;

        let (nx, ny, nz) = self.dimensions;
        let total = nx * ny * nz;

        println!(
            "Computing unsigned distance field for {}x{}x{} grid ({} voxels)...",
            nx, ny, nz, total
        );

        let processed = AtomicUsize::new(0);
        let origin = self.origin;
        let voxel_size = self.voxel_size;

        let distances: Vec<f32> = (0..total)
            .into_par_iter()
            .map(|idx| {
                let k = idx / (nx * ny);
                let remainder = idx % (nx * ny);
                let j = remainder / nx;
                let i = remainder % nx;

                let voxel_center = Point3::new(
                    origin.x + (i as f32 + 0.5) * voxel_size,
                    origin.y + (j as f32 + 0.5) * voxel_size,
                    origin.z + (k as f32 + 0.5) * voxel_size,
                );

                let (nearest_point, _tri_idx) = bvh.nearest_point(voxel_center, &mesh.triangles);
                let distance = (voxel_center - nearest_point).norm();

                let count = processed.fetch_add(1, Ordering::Relaxed);
                if count.is_multiple_of(50000) {
                    print!("\rProgress: {:.1}%", (count as f32 / total as f32) * 100.0);
                    std::io::stdout().flush().ok();
                }

                distance
            })
            .collect();

        println!("\rProgress: 100.0%");
        self.distance_field = Some(distances);
        println!("Distance field computation complete!");
        Ok(())
    }

    /// Returns a reference to the distance field (if computed)
    pub fn distance_field(&self) -> Option<&[f32]> {
        self.distance_field.as_deref()
    }
}
