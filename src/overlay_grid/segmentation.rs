//! In-memory segmentation data and NPY parsing.

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use honeycomb_core::geometry::{CoordsFloat, Vertex2};

/// In-memory segmentation data that can come either from a .npy file or from
/// the segmentation pipeline directly.
#[derive(Clone)]
pub struct SegmentationData {
    pub width: usize,
    pub height: usize,
    pub labels: Vec<u8>,
    pub bounds: [f64; 4], // [min_x, min_y, max_x, max_y]
}

impl SegmentationData {
    /// Load from a .npy file (uint8, 2-D). Looks for a `.npy.json` sidecar
    /// with bounding-box metadata.
    pub fn from_npy(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);

        let mut magic = [0u8; 6];
        reader.read_exact(&mut magic)?;
        if magic[0] != 0x93 || &magic[1..6] != b"NUMPY" {
            anyhow::bail!("Invalid NPY magic number");
        }

        let mut version = [0u8; 2];
        reader.read_exact(&mut version)?;
        let major = version[0];

        let header_len = if major == 1 {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            u16::from_le_bytes(b) as usize
        } else if major == 2 || major == 3 {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        } else {
            anyhow::bail!("Unsupported NPY version {}", major);
        };

        let mut hdr = vec![0u8; header_len];
        reader.read_exact(&mut hdr)?;
        let header = String::from_utf8_lossy(&hdr);

        let (width, height) = parse_shape(&header)?;
        let descr = parse_descr(&header)?;
        if !matches!(descr.as_str(), "|u1" | "<u1" | ">u1" | "u1") {
            anyhow::bail!("Only uint8 dtype is supported, got '{}'", descr);
        }

        let mut labels = vec![0u8; width * height];
        reader.read_exact(&mut labels)?;

        let bounds = if let Some(meta) = load_json_sidecar(path) {
            println!(
                "Loaded metadata from JSON: bounds [{:.4}, {:.4}] to [{:.4}, {:.4}]",
                meta.0[0], meta.0[1], meta.1[0], meta.1[1]
            );
            [meta.0[0], meta.0[1], meta.1[0], meta.1[1]]
        } else {
            [0.0, 0.0, width as f64, height as f64]
        };

        Ok(Self {
            width,
            height,
            labels,
            bounds,
        })
    }

    /// Build from raw segmentation results produced by the segmentation crate.
    pub fn from_raw(width: usize, height: usize, labels_u32: &[u32], bounds: [f64; 4]) -> Self {
        let labels: Vec<u8> = labels_u32.iter().map(|&l| l.min(255) as u8).collect();
        Self {
            width,
            height,
            labels,
            bounds,
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> Option<u8> {
        if x < self.width && y < self.height {
            Some(self.labels[y * self.width + x])
        } else {
            None
        }
    }

    pub fn has_multiple_labels_in_cell<T: CoordsFloat>(
        &self,
        cell_min: &Vertex2<T>,
        cell_max: &Vertex2<T>,
    ) -> bool {
        let [min_x, min_y, max_x, max_y] = self.bounds;
        let ww = max_x - min_x;
        let wh = max_y - min_y;

        let px_min = ((cell_min.x().to_f64().unwrap() - min_x) / ww * self.width as f64)
            .floor()
            .max(0.0) as usize;
        let py_min = ((cell_min.y().to_f64().unwrap() - min_y) / wh * self.height as f64)
            .floor()
            .max(0.0) as usize;
        let px_max = ((cell_max.x().to_f64().unwrap() - min_x) / ww * self.width as f64)
            .ceil()
            .min(self.width as f64) as usize;
        let py_max = ((cell_max.y().to_f64().unwrap() - min_y) / wh * self.height as f64)
            .ceil()
            .min(self.height as f64) as usize;

        if px_min >= px_max || py_min >= py_max {
            return false;
        }

        let mut first: Option<u8> = None;
        for py in py_min..py_max {
            for px in px_min..px_max {
                if let Some(label) = self.get(px, py) {
                    match first {
                        None => first = Some(label),
                        Some(f) if f != label => return true,
                        _ => {}
                    }
                }
            }
        }
        false
    }

    pub fn has_multiple_labels_in_dual_cells<T: CoordsFloat>(
        &self,
        cell_min: &Vertex2<T>,
        cell_max: &Vertex2<T>,
    ) -> bool {
        let corners = [
            *cell_min,
            Vertex2(cell_max.x(), cell_min.y()),
            *cell_max,
            Vertex2(cell_min.x(), cell_max.y()),
        ];
        let half_w = (cell_max.x() - cell_min.x()) / T::from(2.0).unwrap();
        let half_h = (cell_max.y() - cell_min.y()) / T::from(2.0).unwrap();

        for corner in &corners {
            let dual_min = Vertex2(corner.x() - half_w, corner.y() - half_h);
            let dual_max = Vertex2(corner.x() + half_w, corner.y() + half_h);
            if self.has_multiple_labels_in_cell(&dual_min, &dual_max) {
                return true;
            }
        }
        false
    }
}

// ---- NPY helpers ----------------------------------------------------------

fn parse_shape(header: &str) -> anyhow::Result<(usize, usize)> {
    let s = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| anyhow::anyhow!("missing shape"))?;
    let ps = header[s..]
        .find('(')
        .ok_or_else(|| anyhow::anyhow!("bad shape"))?;
    let pe = header[s..]
        .find(')')
        .ok_or_else(|| anyhow::anyhow!("bad shape"))?;
    let inner = &header[s + ps + 1..s + pe];
    let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
    if parts.len() < 2 {
        anyhow::bail!("expected 2D shape");
    }
    let ny: usize = parts[0].parse()?;
    let nx: usize = parts[1].parse()?;
    Ok((nx, ny))
}

fn parse_descr(header: &str) -> anyhow::Result<String> {
    let s = header
        .find("'descr'")
        .or_else(|| header.find("\"descr\""))
        .ok_or_else(|| anyhow::anyhow!("missing descr"))?;
    let after = &header[s..];
    let c = after
        .find(':')
        .ok_or_else(|| anyhow::anyhow!("bad descr"))?;
    let val = after[c + 1..].trim_start();
    let qc = if val.starts_with('\'') {
        '\''
    } else if val.starts_with('"') {
        '"'
    } else {
        anyhow::bail!("bad descr value");
    };
    let end = val[1..]
        .find(qc)
        .ok_or_else(|| anyhow::anyhow!("bad descr value"))?;
    Ok(val[1..1 + end].to_string())
}

fn load_json_sidecar(npy_path: &Path) -> Option<([f64; 2], [f64; 2])> {
    let json_path = npy_path.with_extension("npy.json");
    let mut content = String::new();
    BufReader::new(File::open(&json_path).ok()?)
        .read_to_string(&mut content)
        .ok()?;
    let min = parse_json_array(&content, "\"min\"")?;
    let max = parse_json_array(&content, "\"max\"")?;
    if min.len() >= 2 && max.len() >= 2 {
        Some(([min[0], min[1]], [max[0], max[1]]))
    } else {
        None
    }
}

fn parse_json_array(json: &str, key: &str) -> Option<Vec<f64>> {
    let kp = json.find(key)?;
    let after = &json[kp + key.len()..];
    let bs = after.find('[')?;
    let be = after.find(']')?;
    Some(
        after[bs + 1..be]
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect(),
    )
}
