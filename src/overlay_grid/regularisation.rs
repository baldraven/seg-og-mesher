//! Map regularisation — resolve irregular (T-junction) darts.

use honeycomb_core::{
    cmap::{CMap2, NULL_DART_ID},
    geometry::{CoordsFloat, Vertex2},
};
use rayon::prelude::*;
use rustc_hash::FxHashSet as HashSet;

use super::{
    helpers::{dart_origin, is_regular},
    model::{IsIrregular, RefinementLevel},
};

pub fn regularize_map<T: CoordsFloat>(map: &mut CMap2<T>) {
    let irregular_darts: Vec<u32> = map
        .par_iter_faces()
        .flat_map(|face| {
            map.i_cell::<1>(face)
                .filter(|&d| !is_regular(map, d))
                .collect::<Vec<u32>>()
        })
        .collect();

    let start = map.allocate_used_darts(irregular_darts.len() * 3);
    let chains = find_irregular_chains(map, &irregular_darts);
    let cwid: Vec<(Vec<u32>, u32)> = chains
        .into_iter()
        .scan(start as usize, |off, chain| {
            let cur = *off;
            *off += (chain.len() / 2) * 6;
            Some((chain, cur as u32))
        })
        .collect();

    cwid.into_par_iter().for_each(|(chain, dc)| {
        assert_eq!(chain.len() % 2, 0);
        regularize_chain(map, &chain, dc);
    });
}

fn regularize_edge<T: CoordsFloat>(map: &CMap2<T>, edge_dart: u32, dart1: u32) -> u32 {
    let next = map.beta::<1>(edge_dart);
    let next_next = map.beta::<1>(next);
    let prev = map.beta::<0>(edge_dart);
    let next_opp = map.beta::<2>(next);
    let prev2 = map.beta::<1>(next_opp);
    let edge_dart2 = map.beta::<1>(prev2);

    assert_ne!(next_opp, NULL_DART_ID);
    map.force_remove_attribute::<IsIrregular>(edge_dart);
    map.force_remove_attribute::<IsIrregular>(edge_dart2);

    let d2 = dart1 + 1;
    let t1 = dart1 + 2;
    let t2 = dart1 + 3;
    let t1o = dart1 + 4;
    let t2o = dart1 + 5;

    let v = Vertex2::<T>::average(&dart_origin(map, next_opp), &dart_origin(map, next));
    map.force_write_vertex(dart1, v);

    map.force_unlink::<1>(prev).unwrap();
    map.force_unlink::<1>(next).unwrap();
    map.force_unlink::<1>(next_opp).unwrap();
    map.force_unlink::<1>(prev2).unwrap();
    map.force_unlink::<2>(next).unwrap();

    map.force_link::<1>(prev, t1o).unwrap();
    map.force_link::<1>(t1o, dart1).unwrap();
    map.force_link::<1>(dart1, next_next).unwrap();
    map.force_link::<1>(next, t1).unwrap();
    map.force_link::<1>(t1, edge_dart).unwrap();
    map.force_link::<2>(t1, t1o).unwrap();

    map.force_link::<1>(t2, d2).unwrap();
    map.force_link::<1>(d2, prev2).unwrap();
    map.force_link::<1>(prev2, t2).unwrap();
    map.force_link::<1>(next_opp, t2o).unwrap();
    map.force_link::<1>(t2o, edge_dart2).unwrap();
    map.force_link::<2>(t2, t2o).unwrap();

    map.force_link::<2>(next, d2).unwrap();
    map.force_link::<2>(next_opp, dart1).unwrap();

    dart1 + 6
}

fn find_irregular_chains<T: CoordsFloat>(map: &CMap2<T>, irregular: &[u32]) -> Vec<Vec<u32>> {
    let mut processed = HashSet::default();
    let mut chains = Vec::new();
    for &dart in irregular {
        if processed.contains(&dart) {
            continue;
        }
        let mut chain = vec![dart];
        processed.insert(dart);
        let mut cur = dart;
        loop {
            let n = map.beta::<1>(cur);
            let o = map.beta::<2>(n);
            if o == NULL_DART_ID {
                break;
            }
            let nn = map.beta::<1>(map.beta::<1>(o));
            if irregular.contains(&nn) && !processed.contains(&nn) {
                chain.push(nn);
                processed.insert(nn);
                cur = nn;
            } else {
                break;
            }
        }
        cur = dart;
        let mut back = Vec::new();
        loop {
            let p = map.beta::<0>(cur);
            let pp = map.beta::<0>(p);
            let o = map.beta::<2>(pp);
            if o == NULL_DART_ID {
                break;
            }
            let op = map.beta::<0>(o);
            if irregular.contains(&op) && !processed.contains(&op) {
                back.push(op);
                processed.insert(op);
                cur = op;
            } else {
                break;
            }
        }
        back.reverse();
        back.extend(chain);
        chains.push(back);
    }
    chains
}

fn regularize_chain<T: CoordsFloat>(map: &CMap2<T>, chain: &[u32], mut dc: u32) {
    for chunk in chain.chunks(2) {
        if chunk.len() == 2 {
            let l1 = map.force_read_attribute::<RefinementLevel>(map.face_id(chunk[0]));
            let l2 = map.force_read_attribute::<RefinementLevel>(map.face_id(chunk[1]));
            if l1 == l2 {
                dc = regularize_edge(map, chunk[0], dc);
            }
        }
        assert_ne!(chunk.len(), 1);
    }
}
