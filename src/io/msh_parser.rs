/// Parser for Gmsh .msh mesh files (version 4.x)
///
/// Extracts 1D line elements and exports them to OBJ format.
use std::collections::HashMap;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result};

#[derive(Debug, Clone, Copy)]
pub struct Point3D {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Point3D {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

#[derive(Debug)]
pub struct MshFile {
    /// Map from node ID to 3D point
    pub nodes: HashMap<usize, Point3D>,
    /// Line elements (pairs of node IDs)
    pub lines: Vec<(usize, usize)>,
}

impl MshFile {
    /// Parse a .msh file
    pub fn parse<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(&path)
            .with_context(|| format!("Failed to open .msh file: {}", path.as_ref().display()))?;
        let reader = BufReader::new(file);

        let mut nodes = HashMap::new();
        let mut lines = Vec::new();
        let mut lines_iter = reader.lines();

        // Parse the file section by section
        while let Some(Ok(line)) = lines_iter.next() {
            let line = line.trim();

            if line == "$Nodes" {
                Self::parse_nodes(&mut lines_iter, &mut nodes)?;
            } else if line == "$Elements" {
                Self::parse_elements(&mut lines_iter, &mut lines)?;
            }
        }

        Ok(Self { nodes, lines })
    }

    /// Parse the $Nodes section
    fn parse_nodes<I>(lines: &mut I, nodes: &mut HashMap<usize, Point3D>) -> Result<()>
    where
        I: Iterator<Item = std::io::Result<String>>,
    {
        // First line: numEntityBlocks numNodes minNodeTag maxNodeTag
        let header = lines
            .next()
            .context("Expected nodes header")?
            .context("Failed to read nodes header")?;

        let parts: Vec<&str> = header.split_whitespace().collect();
        if parts.len() < 2 {
            anyhow::bail!("Invalid nodes header: {}", header);
        }

        let num_entity_blocks: usize = parts[0]
            .parse()
            .context("Failed to parse numEntityBlocks")?;

        // Parse each entity block
        for _ in 0..num_entity_blocks {
            // Entity block header: entityDim entityTag parametric numNodesInBlock
            let block_header = lines
                .next()
                .context("Expected entity block header")?
                .context("Failed to read entity block header")?;

            let block_parts: Vec<&str> = block_header.split_whitespace().collect();
            if block_parts.len() < 4 {
                continue; // Skip malformed blocks
            }

            let num_nodes_in_block: usize = block_parts[3].parse().unwrap_or(0);

            // Read node tags
            let mut node_tags = Vec::new();
            for _ in 0..num_nodes_in_block {
                if let Some(Ok(tag_line)) = lines.next() {
                    if let Ok(tag) = tag_line.trim().parse::<usize>() {
                        node_tags.push(tag);
                    }
                }
            }

            // Read node coordinates
            for tag in node_tags {
                if let Some(Ok(coord_line)) = lines.next() {
                    let coords: Vec<&str> = coord_line.split_whitespace().collect();
                    if coords.len() >= 3 {
                        if let (Ok(x), Ok(y), Ok(z)) = (
                            coords[0].parse::<f32>(),
                            coords[1].parse::<f32>(),
                            coords[2].parse::<f32>(),
                        ) {
                            nodes.insert(tag, Point3D::new(x, y, z));
                        }
                    }
                }
            }
        }

        // Read until $EndNodes
        while let Some(Ok(line)) = lines.next() {
            if line.trim() == "$EndNodes" {
                break;
            }
        }

        Ok(())
    }

    /// Parse the $Elements section
    fn parse_elements<I>(lines: &mut I, line_elements: &mut Vec<(usize, usize)>) -> Result<()>
    where
        I: Iterator<Item = std::io::Result<String>>,
    {
        // First line: numEntityBlocks numElements minElementTag maxElementTag
        let header = lines
            .next()
            .context("Expected elements header")?
            .context("Failed to read elements header")?;

        let parts: Vec<&str> = header.split_whitespace().collect();
        if parts.len() < 2 {
            anyhow::bail!("Invalid elements header: {}", header);
        }

        let num_entity_blocks: usize = parts[0]
            .parse()
            .context("Failed to parse numEntityBlocks")?;

        // Parse each entity block
        for _ in 0..num_entity_blocks {
            // Entity block header: entityDim entityTag elementType numElementsInBlock
            let block_header = lines
                .next()
                .context("Expected entity block header")?
                .context("Failed to read entity block header")?;

            let block_parts: Vec<&str> = block_header.split_whitespace().collect();
            if block_parts.len() < 4 {
                continue;
            }

            let element_type: usize = block_parts[2].parse().unwrap_or(0);
            let num_elements_in_block: usize = block_parts[3].parse().unwrap_or(0);

            // Element type 1 = 2-node line
            // Element type 15 = 1-node point (skip)
            // Element type 2 = 3-node triangle (skip for now)

            for _ in 0..num_elements_in_block {
                if let Some(Ok(elem_line)) = lines.next() {
                    let elem_parts: Vec<&str> = elem_line.split_whitespace().collect();

                    if element_type == 1 && elem_parts.len() >= 3 {
                        // Line element: elementTag node1 node2
                        if let (Ok(n1), Ok(n2)) = (
                            elem_parts[1].parse::<usize>(),
                            elem_parts[2].parse::<usize>(),
                        ) {
                            line_elements.push((n1, n2));
                        }
                    }
                    // Ignore other element types
                }
            }
        }

        // Read until $EndElements
        while let Some(Ok(line)) = lines.next() {
            if line.trim() == "$EndElements" {
                break;
            }
        }

        Ok(())
    }

    /// Export to OBJ format
    pub fn to_obj<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let file = File::create(&path)
            .with_context(|| format!("Failed to create OBJ file: {}", path.as_ref().display()))?;
        let mut writer = BufWriter::new(file);

        writeln!(writer, "# Converted from .msh file")?;
        writeln!(writer, "# Vertices")?;

        // Build a mapping from node IDs to sequential vertex indices
        let mut node_id_to_vertex_idx = HashMap::new();
        let mut sorted_nodes: Vec<_> = self.nodes.iter().collect();
        sorted_nodes.sort_by_key(|(id, _)| *id);

        // Write vertices
        for (vertex_idx, (node_id, point)) in sorted_nodes.iter().enumerate() {
            writeln!(writer, "v {} {} {}", point.x, point.y, point.z)?;
            node_id_to_vertex_idx.insert(**node_id, vertex_idx + 1); // OBJ is 1-indexed
        }

        writeln!(writer, "# Line segments")?;

        // Write line segments
        for (n1, n2) in &self.lines {
            if let (Some(&v1), Some(&v2)) =
                (node_id_to_vertex_idx.get(n1), node_id_to_vertex_idx.get(n2))
            {
                writeln!(writer, "l {} {}", v1, v2)?;
            }
        }

        println!("Converted to OBJ: {}", path.as_ref().display());
        println!("  Vertices: {}", self.nodes.len());
        println!("  Line segments: {}", self.lines.len());

        Ok(())
    }
}
