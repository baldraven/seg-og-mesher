//! Geogram binary output with refinement reason attribute.
//!
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use flate2::{write::GzEncoder, Compression};
use honeycomb_core::{
    cmap::{CMap2, DartIdType, FaceIdType, OrbitPolicy, VertexIdType},
    geometry::CoordsFloat,
};

use crate::{io::geogram, overlay_grid::model::RefinementReason};

pub fn save_geogram_with_attributes<T: CoordsFloat + 'static>(
    map: &CMap2<T>,
    path: &Path,
) -> anyhow::Result<()> {
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut gz = GzEncoder::new(writer, Compression::default());
    write_geogram(map, &mut gz)?;
    gz.finish()?;
    println!("Saved Geogram file to: {}", path.display());
    Ok(())
}

fn write_geogram<T: CoordsFloat + 'static, W: Write>(
    map: &CMap2<T>,
    w: &mut W,
) -> std::io::Result<()> {
    let vids: Vec<VertexIdType> = map.iter_vertices().collect();
    let mut id_map: BTreeMap<VertexIdType, usize> = BTreeMap::new();
    vids.iter().enumerate().for_each(|(i, v)| {
        id_map.insert(*v, i);
    });

    let vertices: Vec<[f64; 3]> = vids
        .iter()
        .map(|v| {
            let vt = map.force_read_vertex(*v).unwrap();
            [vt.x().to_f64().unwrap(), vt.y().to_f64().unwrap(), 0.0]
        })
        .collect();

    let fids: Vec<FaceIdType> = map.iter_faces().collect();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut reasons: Vec<f64> = Vec::new();
    for id in &fids {
        let fv: Vec<u32> = map
            .orbit(OrbitPolicy::Custom(&[1]), *id as DartIdType)
            .map(|d| id_map[&map.vertex_id(d)] as u32)
            .collect();
        if fv.len() >= 3 {
            faces.push(fv);
            reasons.push(
                map.force_read_attribute::<RefinementReason>(*id)
                    .map_or(0.0, |r| r.0 as f64),
            );
        }
    }

    let nv = vertices.len();
    let nf = faces.len();
    let nc: usize = faces.iter().map(|f| f.len()).sum();
    let ds = std::mem::size_of::<f64>() as u32;
    let is = std::mem::size_of::<u32>() as u32;

    // HEAD
    geogram::write_head(w)?;

    // Vertices ATTS
    let vp = "GEO::Mesh::vertices";
    geogram::write_atts(w, vp, nv as u32)?;

    // Vertices point ATTR
    let pn = "point";
    let dt = "double";
    geogram::write_attr_header(w, vp, pn, dt, ds, 3, nv)?;
    for v in &vertices {
        w.write_all(&v[0].to_le_bytes())?;
        w.write_all(&v[1].to_le_bytes())?;
        w.write_all(&v[2].to_le_bytes())?;
    }

    // Facets ATTS
    let fp = "GEO::Mesh::facets";
    geogram::write_atts(w, fp, nf as u32)?;

    // Facet pointer ATTR
    let fpn = "GEO::Mesh::facets::facet_ptr";
    let it = "index_t";
    geogram::write_attr_header(w, fp, fpn, it, is, 1, nf)?;
    let mut off = 0u32;
    for f in &faces {
        w.write_all(&off.to_le_bytes())?;
        off += f.len() as u32;
    }

    // Refinement reason ATTR
    let rn = "refinement_reason";
    geogram::write_attr_header(w, fp, rn, dt, ds, 1, nf)?;
    for &r in &reasons {
        w.write_all(&r.to_le_bytes())?;
    }

    // Corners ATTS
    let cp = "GEO::Mesh::facet_corners";
    geogram::write_atts(w, cp, nc as u32)?;

    // Corner vertex ATTR
    let cvn = "GEO::Mesh::facet_corners::corner_vertex";
    geogram::write_attr_header(w, cp, cvn, it, is, 1, nc)?;
    for f in &faces {
        for &v in f {
            w.write_all(&v.to_le_bytes())?;
        }
    }

    let dc = reasons.iter().filter(|&&r| r == 1.0).count();
    let bc = reasons.iter().filter(|&&r| r == 0.0).count();
    println!("  Vertices: {}", nv);
    println!("  Facets: {}", nf);
    println!("  Refinement reasons: {} detected, {} balanced", dc, bc);

    w.flush()
}
