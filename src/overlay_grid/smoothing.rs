//! Laplacian smoothing for quad meshes.

use honeycomb_core::{
    cmap::{CMap2, OrbitPolicy},
    geometry::{CoordsFloat, Vertex2},
};
use rustc_hash::FxHashSet as HashSet;

/// Apply Laplacian smoothing to a 2D quad mesh.
///
/// Each interior vertex is moved towards the centroid of its neighbours.
/// Boundary vertices are kept fixed.
pub fn laplacian_smoothing<T: CoordsFloat>(map: &CMap2<T>, iterations: u32, lambda: T) {
    if iterations == 0 {
        return;
    }
    let verts: Vec<u32> = map.iter_vertices().collect();
    let boundary: HashSet<u32> = verts
        .iter()
        .filter(|&&v| {
            map.orbit(OrbitPolicy::VertexLinear, v).any(|d| {
                let b = map.beta::<2>(d);
                b == 0 || b == d
            })
        })
        .copied()
        .collect();

    println!(
        "Smoothing: {} vertices ({} interior, {} boundary)",
        verts.len(),
        verts.len() - boundary.len(),
        boundary.len()
    );

    for iter in 0..iterations {
        let mut moves = Vec::with_capacity(verts.len());
        for &vid in &verts {
            if boundary.contains(&vid) {
                continue;
            }
            if let Some(cur) = map.force_read_vertex(vid) {
                let mut sx = T::zero();
                let mut sy = T::zero();
                let mut c = 0;
                let mut seen = HashSet::default();
                for d in map.orbit(OrbitPolicy::VertexLinear, vid) {
                    let nd = map.beta::<1>(d);
                    let nv = map.vertex_id(nd);
                    if nv != 0 && nv != vid && !seen.contains(&nv) {
                        seen.insert(nv);
                        if let Some(p) = map.force_read_vertex(nv) {
                            sx += p.0;
                            sy += p.1;
                            c += 1;
                        }
                    }
                }
                if c > 0 {
                    let ct = T::from(c).unwrap();
                    let nx = cur.0 + lambda * (sx / ct - cur.0);
                    let ny = cur.1 + lambda * (sy / ct - cur.1);
                    moves.push((vid, Vertex2(nx, ny)));
                }
            }
        }
        for (vid, np) in moves {
            map.force_write_vertex(vid, np);
        }
        if (iter + 1) % 10 == 0 || iter == iterations - 1 {
            println!("  Smoothing iteration {}/{}", iter + 1, iterations);
        }
    }
}
