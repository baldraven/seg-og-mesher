//! Output functions for saving segmentation grids to various file formats
//!
//! This module provides functions for saving grid data (both 2D and 3D) to:
//! - Geogram mesh files (.geogram) with various attributes
//! - NumPy .npy files for segmentation data

use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result};
use flate2::{write::GzEncoder, Compression};

use crate::{
    io::geogram,
    segmentation::grid::{PixelGrid, VoxelGrid},
};

// ---------------------------------------------------------------------------
// 3D Geogram point cloud builder (vertices only, no hex cells)
// ---------------------------------------------------------------------------

/// Builder for 3D Geogram point cloud files
///
/// Instead of writing a full hex mesh (which is very large and slow to open),
/// this writes one vertex per active voxel at its center, with attributes
/// stored on the vertices.
struct GeogramPointCloudBuilder {
    vertices: Vec<[f32; 3]>,
}

impl GeogramPointCloudBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
        }
    }

    /// Add a vertex at the center of voxel (i, j, k)
    fn add_voxel_center(&mut self, grid: &VoxelGrid, i: usize, j: usize, k: usize) {
        let x = grid.origin.x + (i as f32 + 0.5) * grid.voxel_size;
        let y = grid.origin.y + (j as f32 + 0.5) * grid.voxel_size;
        let z = grid.origin.z + (k as f32 + 0.5) * grid.voxel_size;
        self.vertices.push([x, y, z]);
    }

    /// Write the Geogram file with attributes on vertices (no cells)
    fn write<W: Write>(
        &self,
        writer: &mut W,
        vertex_attributes: &[(&str, &[f64])],
    ) -> Result<()> {
        let vertex_place = "GEO::Mesh::vertices";
        let double_type = "double";
        let double_size = std::mem::size_of::<f64>() as u32;

        // 1. File header chunk: HEAD
        geogram::write_head(writer)?;

        // 2. Vertices size declaration: ATTS
        geogram::write_atts(writer, vertex_place, self.vertices.len() as u32)?;

        // 3. Vertices point attribute: ATTR
        geogram::write_attr_header(
            writer,
            vertex_place,
            "point",
            double_type,
            double_size,
            3,
            self.vertices.len(),
        )?;
        for v in &self.vertices {
            writer.write_all(&(v[0] as f64).to_le_bytes())?;
            writer.write_all(&(v[1] as f64).to_le_bytes())?;
            writer.write_all(&(v[2] as f64).to_le_bytes())?;
        }

        // 4. Write all vertex attributes
        for (attr_name, values) in vertex_attributes {
            geogram::write_attr_header(
                writer,
                vertex_place,
                attr_name,
                double_type,
                double_size,
                1,
                self.vertices.len(),
            )?;
            for &val in *values {
                writer.write_all(&val.to_le_bytes())?;
            }
        }

        writer.flush()?;
        Ok(())
    }

    fn num_vertices(&self) -> usize {
        self.vertices.len()
    }
}

// ---------------------------------------------------------------------------
// 2D Geogram quad mesh builder
// ---------------------------------------------------------------------------

/// Builder for 2D Geogram quad mesh files
///
/// This struct collects vertices and cells (quads), then writes them in the Geogram format.
/// In 2D, we create quad cells (4 vertices each) with z=0.
struct GeogramQuadMeshBuilder {
    vertices: Vec<[f32; 3]>,
    cells: Vec<[usize; 4]>,
    vertex_map: HashMap<(usize, usize), usize>,
}

impl GeogramQuadMeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            cells: Vec::new(),
            vertex_map: HashMap::new(),
        }
    }

    /// Get or create a vertex at grid position (i, j)
    fn get_or_create_vertex(&mut self, grid: &PixelGrid, i: usize, j: usize) -> usize {
        if let Some(&idx) = self.vertex_map.get(&(i, j)) {
            return idx;
        }
        let idx = self.vertices.len();
        let x = grid.origin.x + i as f32 * grid.pixel_size;
        let y = grid.origin.y + j as f32 * grid.pixel_size;
        let z = 0.0; // 2D, so z=0
        self.vertices.push([x, y, z]);
        self.vertex_map.insert((i, j), idx);
        idx
    }

    /// Add a quad cell at grid position (i, j)
    fn add_quad_cell(&mut self, grid: &PixelGrid, i: usize, j: usize) {
        // Geogram quad vertex convention for 2D:
        // v0: (x0,y0), v1: (x1,y0), v2: (x1,y1), v3: (x0,y1)
        let v0 = self.get_or_create_vertex(grid, i, j);
        let v1 = self.get_or_create_vertex(grid, i + 1, j);
        let v2 = self.get_or_create_vertex(grid, i + 1, j + 1);
        let v3 = self.get_or_create_vertex(grid, i, j + 1);
        self.cells.push([v0, v1, v2, v3]);
    }

    /// Write the complete Geogram file with the given cell attributes
    fn write<W: Write>(&self, writer: &mut W, cell_attributes: &[(&str, &[f64])]) -> Result<()> {
        // 1. File header chunk: HEAD
        geogram::write_head(writer)?;

        // 2. Vertices size declaration: ATTS
        geogram::write_atts(writer, "GEO::Mesh::vertices", self.vertices.len() as u32)?;

        // 3. Vertices point attribute: ATTR
        let vertex_place = "GEO::Mesh::vertices";
        let point_attr_name = "point";
        let double_type = "double";
        let double_size = std::mem::size_of::<f64>() as u32;
        geogram::write_attr_header(
            writer,
            vertex_place,
            point_attr_name,
            double_type,
            double_size,
            3,
            self.vertices.len(),
        )?;
        for v in &self.vertices {
            writer.write_all(&(v[0] as f64).to_le_bytes())?;
            writer.write_all(&(v[1] as f64).to_le_bytes())?;
            writer.write_all(&(v[2] as f64).to_le_bytes())?;
        }

        // 4. Facets size declaration: ATTS (using facets for 2D quads)
        geogram::write_atts(writer, "GEO::Mesh::facets", self.cells.len() as u32)?;

        // 5. Facet pointer attribute: ATTR (each facet starts at vertex index * 4)
        let facet_place = "GEO::Mesh::facets";
        let facet_ptr_name = "GEO::Mesh::facets::facet_ptr";
        let index_type = "index_t";
        let index_size = std::mem::size_of::<u32>() as u32;
        geogram::write_attr_header(
            writer,
            facet_place,
            facet_ptr_name,
            index_type,
            index_size,
            1,
            self.cells.len(),
        )?;
        for i in 0..self.cells.len() {
            writer.write_all(&((i * 4) as u32).to_le_bytes())?;
        }

        // 6. Write all facet attributes
        for (attr_name, values) in cell_attributes {
            geogram::write_attr_header(
                writer,
                facet_place,
                attr_name,
                double_type,
                double_size,
                1,
                self.cells.len(),
            )?;
            for &val in *values {
                writer.write_all(&val.to_le_bytes())?;
            }
        }

        // 7. Facet corners size declaration: ATTS
        let ncorners = self.cells.len() * 4;
        geogram::write_atts(writer, "GEO::Mesh::facet_corners", ncorners as u32)?;

        // 8. Corner vertex attribute: ATTR
        let corner_place = "GEO::Mesh::facet_corners";
        let corner_vertex_name = "GEO::Mesh::facet_corners::corner_vertex";
        geogram::write_attr_header(
            writer,
            corner_place,
            corner_vertex_name,
            index_type,
            index_size,
            1,
            ncorners,
        )?;
        for cell in &self.cells {
            for &v in cell {
                writer.write_all(&(v as u32).to_le_bytes())?;
            }
        }

        writer.flush()?;
        Ok(())
    }

    fn num_vertices(&self) -> usize {
        self.vertices.len()
    }

    fn num_cells(&self) -> usize {
        self.cells.len()
    }
}

// ---------------------------------------------------------------------------
// 3D VoxelGrid output methods
// ---------------------------------------------------------------------------

impl VoxelGrid {
    /// Saves the voxel grid as a Geogram hex mesh with both distance field and watershed labels
    pub fn save_geogram_hex_with_watershed<P: AsRef<Path>>(
        &self,
        path: P,
        labels: &[u32],
        seed_labels: &[u32],
    ) -> Result<()> {
        self.save_geogram_hex_with_watershed_impl(path, labels, seed_labels, true)
    }

    /// Quiet version of save_geogram_hex_with_watershed (no progress or summary output)
    pub fn save_geogram_hex_with_watershed_quiet<P: AsRef<Path>>(
        &self,
        path: P,
        labels: &[u32],
        seed_labels: &[u32],
    ) -> Result<()> {
        self.save_geogram_hex_with_watershed_impl(path, labels, seed_labels, false)
    }

    /// Internal implementation for saving Geogram point cloud with watershed labels
    fn save_geogram_hex_with_watershed_impl<P: AsRef<Path>>(
        &self,
        path: P,
        labels: &[u32],
        seed_labels: &[u32],
        verbose: bool,
    ) -> Result<()> {
        let distance_field = self
            .distance_field()
            .context("Distance field must be computed before exporting")?;

        let file = File::create(&path).with_context(|| {
            format!("Failed to create Geogram file: {}", path.as_ref().display())
        })?;
        let mut writer = GzEncoder::new(BufWriter::new(file), Compression::default());

        let (nx, ny, nz) = self.dimensions;
        if verbose {
            println!("Generating Geogram point cloud with distance and watershed attributes...");
        }

        let mut builder = GeogramPointCloudBuilder::new();
        let mut distances: Vec<f64> = Vec::new();
        let mut vert_labels: Vec<f64> = Vec::new();
        let mut vert_seed_labels: Vec<f64> = Vec::new();

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if !self.get(i, j, k).unwrap_or(false) {
                        continue;
                    }
                    builder.add_voxel_center(self, i, j, k);
                    let voxel_idx = i + j * nx + k * nx * ny;
                    distances.push(distance_field[voxel_idx] as f64);
                    vert_labels.push(labels[voxel_idx] as f64);
                    vert_seed_labels.push(seed_labels[voxel_idx] as f64);
                }
            }
            if verbose && (k + 1) % 10 == 0 {
                print!("\rProgress: {:.1}%", ((k + 1) as f32 / nz as f32) * 100.0);
                std::io::stdout().flush().ok();
            }
        }
        if verbose {
            println!("\rProgress: 100.0%");
        }

        let min_dist = distances.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_dist = distances.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let max_label = vert_labels.iter().cloned().fold(0.0f64, f64::max);

        builder.write(
            &mut writer,
            &[
                ("distance", &distances),
                ("label", &vert_labels),
                ("seed", &vert_seed_labels),
            ],
        )?;

        if verbose {
            println!("Saved Geogram point cloud to: {}", path.as_ref().display());
            println!("  Vertices: {}", builder.num_vertices());
            println!("  Distance range: [{}, {}]", min_dist, max_dist);
            println!("  Label range: [0, {}]", max_label as u32);
            println!("  Attributes: vertices.distance, vertices.label, vertices.seed (all float64)");
        }

        Ok(())
    }

    /// Saves metadata about the 3D grid to a JSON file
    pub fn save_npy_metadata_3d<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let (nx, ny, nz) = self.dimensions;

        let min_x = self.origin.x;
        let min_y = self.origin.y;
        let min_z = self.origin.z;
        let max_x = self.origin.x + (nx as f32) * self.voxel_size;
        let max_y = self.origin.y + (ny as f32) * self.voxel_size;
        let max_z = self.origin.z + (nz as f32) * self.voxel_size;

        let metadata = serde_json::json!({
            "dimensions": [nx, ny, nz],
            "voxel_size": self.voxel_size,
            "origin": [min_x, min_y, min_z],
            "bounding_box": {
                "min": [min_x, min_y, min_z],
                "max": [max_x, max_y, max_z]
            },
            "format": "npy_segmentation_3d",
            "version": "1.0"
        });

        let file = File::create(&path).with_context(|| {
            format!(
                "Failed to create metadata file: {}",
                path.as_ref().display()
            )
        })?;
        serde_json::to_writer_pretty(BufWriter::new(file), &metadata)?;

        Ok(())
    }

    /// Saves the 3D segmentation as a NumPy .npy file
    pub fn save_npy_segmentation<P: AsRef<Path>>(&self, path: P, labels: &[u32]) -> Result<()> {
        let (nx, ny, nz) = self.dimensions;

        if labels.len() != nx * ny * nz {
            anyhow::bail!(
                "Labels array size ({}) doesn't match grid size ({})",
                labels.len(),
                nx * ny * nz
            );
        }

        let file = File::create(&path)
            .with_context(|| format!("Failed to create NPY file: {}", path.as_ref().display()))?;
        let mut writer = BufWriter::new(file);

        write_npy_header(
            &mut writer,
            &format!(
                "{{'descr': '|u1', 'fortran_order': False, 'shape': ({}, {}, {}), }}",
                nz, ny, nx
            ),
        )?;

        // Write data in C order (row-major): iterate z, then y, then x
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = i + j * nx + k * nx * ny;
                    writer.write_all(&[labels[idx] as u8])?;
                }
            }
        }

        writer.flush()?;

        println!("Saved NPY segmentation to: {}", path.as_ref().display());
        println!("  Shape: ({}, {}, {})", nz, ny, nx);
        println!("  Dtype: uint8");
        println!("  Label range: [0, {}]", labels.iter().max().unwrap_or(&0));

        let metadata_path = path.as_ref().with_extension("npy.json");
        self.save_npy_metadata_3d(&metadata_path)?;
        println!("  Metadata: {}", metadata_path.display());

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 2D PixelGrid output methods
// ---------------------------------------------------------------------------

impl PixelGrid {
    /// Saves the pixel grid as a 2D Geogram quad mesh with watershed labels
    pub fn save_geogram_2d_with_watershed<P: AsRef<Path>>(
        &self,
        path: P,
        labels: &[u32],
        seed_labels: &[u32],
    ) -> Result<()> {
        let distance_field = self
            .distance_field()
            .context("Distance field must be computed before exporting")?;

        let file = File::create(&path).with_context(|| {
            format!("Failed to create Geogram file: {}", path.as_ref().display())
        })?;
        let mut writer = GzEncoder::new(BufWriter::new(file), Compression::default());

        let (nx, ny) = self.dimensions;
        println!("Generating 2D Geogram quad grid with watershed attributes...");

        let mut builder = GeogramQuadMeshBuilder::new();
        let mut distances: Vec<f64> = Vec::new();
        let mut cell_labels: Vec<f64> = Vec::new();
        let mut cell_seed_labels: Vec<f64> = Vec::new();

        for j in 0..ny {
            for i in 0..nx {
                builder.add_quad_cell(self, i, j);
                let pixel_idx = i + j * nx;
                distances.push(distance_field[pixel_idx] as f64);
                cell_labels.push(labels[pixel_idx] as f64);
                cell_seed_labels.push(seed_labels[pixel_idx] as f64);
            }
            if (j + 1) % 100 == 0 {
                print!("\rProgress: {:.1}%", ((j + 1) as f32 / ny as f32) * 100.0);
                std::io::stdout().flush().ok();
            }
        }
        println!("\rProgress: 100.0%");

        let min_dist = distances.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_dist = distances.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let max_label = cell_labels.iter().cloned().fold(0.0f64, f64::max);

        builder.write(
            &mut writer,
            &[
                ("distance", &distances),
                ("label", &cell_labels),
                ("seed", &cell_seed_labels),
            ],
        )?;

        println!("Saved 2D Geogram quad mesh to: {}", path.as_ref().display());
        println!("  Vertices: {}", builder.num_vertices());
        println!("  Facets (quads): {}", builder.num_cells());
        println!("  Distance range: [{:.3}, {:.3}]", min_dist, max_dist);
        println!("  Label range: [0, {}]", max_label as u32);
        println!("  Attributes: facets.distance, facets.label, facets.seed (all float64)");

        Ok(())
    }

    /// Saves metadata about the 2D grid to a JSON file
    pub fn save_npy_metadata_2d<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let (nx, ny) = self.dimensions;

        let min_x = self.origin.x;
        let min_y = self.origin.y;
        let max_x = self.origin.x + (nx as f32) * self.pixel_size;
        let max_y = self.origin.y + (ny as f32) * self.pixel_size;

        let metadata = serde_json::json!({
            "dimensions": [nx, ny],
            "pixel_size": self.pixel_size,
            "origin": [min_x, min_y],
            "bounding_box": {
                "min": [min_x, min_y],
                "max": [max_x, max_y]
            },
            "format": "npy_segmentation_2d",
            "version": "1.0"
        });

        let file = File::create(&path).with_context(|| {
            format!(
                "Failed to create metadata file: {}",
                path.as_ref().display()
            )
        })?;
        serde_json::to_writer_pretty(BufWriter::new(file), &metadata)?;

        Ok(())
    }

    /// Saves the 2D segmentation as a NumPy .npy file
    pub fn save_npy_segmentation_2d<P: AsRef<Path>>(&self, path: P, labels: &[u32]) -> Result<()> {
        let (nx, ny) = self.dimensions;

        if labels.len() != nx * ny {
            anyhow::bail!(
                "Labels array size ({}) doesn't match grid size ({})",
                labels.len(),
                nx * ny
            );
        }

        let file = File::create(&path)
            .with_context(|| format!("Failed to create NPY file: {}", path.as_ref().display()))?;
        let mut writer = BufWriter::new(file);

        write_npy_header(
            &mut writer,
            &format!(
                "{{'descr': '|u1', 'fortran_order': False, 'shape': ({}, {}), }}",
                ny, nx
            ),
        )?;

        // Write data in C order (row-major): iterate y, then x
        for j in 0..ny {
            for i in 0..nx {
                let idx = i + j * nx;
                writer.write_all(&[labels[idx] as u8])?;
            }
        }

        writer.flush()?;

        println!("  Shape: ({}, {})", ny, nx);
        println!("  Dtype: uint8");
        println!("  Label range: [0, {}]", labels.iter().max().unwrap_or(&0));

        let metadata_path = path.as_ref().with_extension("npy.json");
        self.save_npy_metadata_2d(&metadata_path)?;
        println!("  Metadata: {}", metadata_path.display());

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Writes a NumPy .npy format version 1.0 header
fn write_npy_header<W: Write>(writer: &mut W, header: &str) -> Result<()> {
    // Magic number: \x93NUMPY
    writer.write_all(&[0x93])?;
    writer.write_all(b"NUMPY")?;

    // Version 1.0
    writer.write_all(&[0x01, 0x00])?;

    let header_bytes = header.as_bytes();
    let preamble_len = 10;
    let total_len = preamble_len + header_bytes.len() + 1; // +1 for newline
    let padding_needed = (64 - (total_len % 64)) % 64;
    let padded_header_len = header_bytes.len() + 1 + padding_needed;

    // Write header length (2 bytes, little-endian)
    writer.write_all(&(padded_header_len as u16).to_le_bytes())?;

    // Write header string
    writer.write_all(header_bytes)?;

    // Write padding spaces and final newline
    for _ in 0..padding_needed {
        writer.write_all(b" ")?;
    }
    writer.write_all(b"\n")?;

    Ok(())
}
