//! Dualization — build the dual map from a primal quad-tree map.

use honeycomb_core::{
    cmap::{CMap2, CMapBuilder, OrbitPolicy},
    geometry::{CoordsFloat, Vertex2},
};
use rayon::prelude::*;

use super::{
    helpers::dart_origin,
    model::{B2Mapping, RefinementReason},
};

/// Build the dual map from the primal overlay grid.
pub fn dualize_map<T: CoordsFloat>(map: &CMap2<T>) -> CMap2<T> {
    let vertex_data: Vec<(u32, Vec<u32>)> = map
        .par_iter_vertices()
        .map(|vid| {
            let adj: Vec<u32> = map
                .orbit(OrbitPolicy::VertexLinear, vid)
                .map(|d| map.beta::<2>(d))
                .collect();
            (vid, adj)
        })
        .filter(|(_, adj)| adj.len() >= 3usize)
        .collect();

    let dual_dart_count = vertex_data.len() * 4usize;
    let dual: CMap2<T> = CMapBuilder::<2>::from_n_darts(dual_dart_count)
        .add_attribute::<RefinementReason>()
        .build()
        .unwrap();

    let zipped: Vec<(u32, Vec<u32>, u32)> = vertex_data
        .into_iter()
        .scan(0u32, |s, (vid, adj)| {
            let c = *s;
            *s += 4u32;
            Some((vid, adj, c + 1u32))
        })
        .collect();

    zipped
        .into_par_iter()
        .for_each(|(vid, adj, nd): (u32, Vec<u32>, u32)| {
            let adj_darts: Vec<Vec<u32>> =
                adj.iter().map(|&v| map.i_cell::<0>(v).collect()).collect();

            let has_detected = map.orbit(OrbitPolicy::VertexLinear, vid).any(|d| {
                map.force_read_attribute::<RefinementReason>(d)
                    .map(|r| r.0 == RefinementReason::DETECTED)
                    .unwrap_or(false)
            });
            let reason = if has_detected {
                RefinementReason::DETECTED
            } else {
                RefinementReason::BALANCING
            };

            for (i, darts) in adj_darts.iter().enumerate().take(adj.len()) {
                let dart: u32 = *darts
                    .iter()
                    .find(|&&d| map.vertex_id(map.beta::<2>(d)) == vid)
                    .unwrap();
                let cnd = nd + i as u32;
                let centroid: Vertex2<T> = face_centroid(map, dart);
                dual.force_write_vertex(cnd, centroid);
                let opp = map.beta::<2>(dart);
                map.force_write_attribute::<B2Mapping>(opp, B2Mapping(cnd));
                if let Some(attr) = map.force_read_attribute::<B2Mapping>(dart) {
                    let _ = dual.force_link::<2>(cnd, attr.0);
                }
            }

            dual.force_write_attribute::<RefinementReason>(nd, RefinementReason(reason));
            dual.force_link::<1>(nd, nd + 3).unwrap();
            dual.force_link::<1>(nd + 3, nd + 2).unwrap();
            dual.force_link::<1>(nd + 2, nd + 1).unwrap();
            dual.force_link::<1>(nd + 1, nd).unwrap();
        });

    dual
}

fn face_centroid<T: CoordsFloat>(map: &CMap2<T>, vid: u32) -> Vertex2<T> {
    let darts: Vec<u32> = map.orbit(OrbitPolicy::Face, vid).collect();
    let mut sx = T::zero();
    let mut sy = T::zero();
    let mut c = 0;
    for d in darts {
        let v = dart_origin(map, d);
        sx += v.x();
        sy += v.y();
        c += 1;
    }
    if c > 0 {
        let ct = T::from(c).unwrap();
        Vertex2(sx / ct, sy / ct)
    } else {
        Vertex2(T::zero(), T::zero())
    }
}
