//! Mesh file parsers for STL and OBJ formats
//!
//! Supports:
//! - STL files (binary and ASCII) — 3D triangle meshes
//! - OBJ files — 2D line-segment meshes

use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

use anyhow::{Context, Result};

use crate::segmentation::{
    bvh::BVHNode,
    geometry::{Point3, Triangle},
    grid::{Mesh2D, Point2},
};

/// Represents a triangle mesh loaded from a file
#[derive(Debug, Clone)]
pub struct Mesh3D {
    pub triangles: Vec<Triangle>,
    pub bvh: Option<BVHNode>,
}

impl Mesh3D {
    /// Loads a mesh from an STL file (supports both ASCII and binary formats)
    pub fn from_stl_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("Failed to open STL file: {}", path_ref.display()))?;

        let mut reader = BufReader::new(file);

        let stl_mesh = stl_io::read_stl(&mut reader)
            .with_context(|| format!("Failed to parse STL file: {}", path_ref.display()))?;

        let triangles = stl_mesh
            .faces
            .iter()
            .map(|face| {
                let v0_idx = face.vertices[0];
                let v1_idx = face.vertices[1];
                let v2_idx = face.vertices[2];
                Triangle::new(
                    Point3::new(
                        stl_mesh.vertices[v0_idx][0],
                        stl_mesh.vertices[v0_idx][1],
                        stl_mesh.vertices[v0_idx][2],
                    ),
                    Point3::new(
                        stl_mesh.vertices[v1_idx][0],
                        stl_mesh.vertices[v1_idx][1],
                        stl_mesh.vertices[v1_idx][2],
                    ),
                    Point3::new(
                        stl_mesh.vertices[v2_idx][0],
                        stl_mesh.vertices[v2_idx][1],
                        stl_mesh.vertices[v2_idx][2],
                    ),
                )
            })
            .collect();

        Ok(Self {
            triangles,
            bvh: None,
        })
    }

    /// Loads a mesh from a file, auto-detecting format by extension
    ///
    /// Supported extension: `.stl`
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        match path_ref
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_lowercase())
            .as_deref()
        {
            Some("stl") => Self::from_stl_file(path_ref),
            Some(ext) => anyhow::bail!("Unsupported mesh format: .{}", ext),
            None => anyhow::bail!("Cannot determine file format (no extension)"),
        }
    }

    /// Computes the bounding box of the entire mesh
    pub fn bounding_box(&self) -> Option<crate::segmentation::geometry::BoundingBox> {
        if self.triangles.is_empty() {
            return None;
        }

        let mut bbox = self.triangles[0].bounding_box();
        for triangle in &self.triangles[1..] {
            bbox.merge(&triangle.bounding_box());
        }

        Some(bbox)
    }
}

impl Mesh2D {
    /// Parse a 2D OBJ file containing vertices and line segments.
    ///
    /// Expected format:
    /// - `v x y z` (z is ignored, typically 0)
    /// - `l v1 v2` (line from vertex v1 to v2, 1-indexed)
    pub fn from_obj_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("Failed to open OBJ file: {}", path.as_ref().display()))?;
        let reader = BufReader::new(file);

        let mut mesh = Mesh2D::new();

        for (line_no, line) in reader.lines().enumerate() {
            let line = line.with_context(|| {
                format!(
                    "Failed to read line {} of {}",
                    line_no + 1,
                    path.as_ref().display()
                )
            })?;
            let line = line.trim();

            if line.starts_with("v ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    let x: f32 = parts[1]
                        .parse()
                        .with_context(|| format!("Bad x coordinate at line {}", line_no + 1))?;
                    let y: f32 = parts[2]
                        .parse()
                        .with_context(|| format!("Bad y coordinate at line {}", line_no + 1))?;
                    mesh.vertices.push(Point2::new(x, y));
                }
            } else if line.starts_with("l ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    let v1: usize = parts[1].parse().with_context(|| {
                        format!("Bad first line-vertex index at line {}", line_no + 1)
                    })?;
                    let v2: usize = parts[2].parse().with_context(|| {
                        format!("Bad second line-vertex index at line {}", line_no + 1)
                    })?;
                    mesh.segments.push((v1 - 1, v2 - 1));
                }
            }
        }

        println!("Loaded {} line segments", mesh.segments.len());
        Ok(mesh)
    }
}
