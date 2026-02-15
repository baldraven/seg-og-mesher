//! Helper functions for CMap2 dart traversal and transactional operations.

use honeycomb_core::{
    cmap::{CMap2, OrbitPolicy, NULL_DART_ID},
    geometry::{CoordsFloat, Vertex2},
    stm::{StmError, Transaction},
};
use rayon::prelude::*;

use super::model::IsIrregular;

pub fn dart_origin<T: CoordsFloat>(map: &CMap2<T>, dart: u32) -> Vertex2<T> {
    assert_ne!(dart, NULL_DART_ID);
    map.force_read_vertex(map.vertex_id(dart)).unwrap()
}

pub fn is_regular<T: CoordsFloat>(map: &CMap2<T>, dart: u32) -> bool {
    assert_ne!(dart, NULL_DART_ID);
    map.force_read_attribute::<IsIrregular>(dart).is_none()
}

pub fn get_quadrant<T: CoordsFloat>(vertex: &Vertex2<T>, midpoint: &Vertex2<T>) -> usize {
    let x_right = vertex.x() >= midpoint.x();
    let y_top = vertex.y() >= midpoint.y();
    match (x_right, y_top) {
        (false, false) => 0,
        (true, false) => 1,
        (true, true) => 2,
        (false, true) => 3,
    }
}

pub fn remove_dangling_darts<T: CoordsFloat>(map: &mut CMap2<T>) {
    map.par_iter_vertices().for_each(|vertex_id| {
        let vertex = map.force_read_vertex(map.vertex_id(vertex_id));
        if vertex.is_none() {
            map.i_cell::<0>(vertex_id).for_each(|d| {
                let v = map.force_read_vertex(d);
                if let Some(vertex) = v {
                    map.force_write_vertex(vertex_id, vertex);
                }
            });
        }
    });
}

// ---- Transactional helpers ------------------------------------------------

pub fn is_regular_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    dart: u32,
) -> Result<bool, StmError> {
    Ok(!map
        .read_attribute::<IsIrregular>(trans, dart)?
        .unwrap_or(IsIrregular(false))
        .0)
}

pub fn dart_origin_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    dart: u32,
) -> Result<Vertex2<T>, StmError> {
    let v_id = map.vertex_id_tx(trans, dart)?;
    match map.read_vertex(trans, v_id)? {
        Some(v) => Ok(v),
        None => {
            let mut found = Vertex2::<T>::from((T::zero(), T::zero()));
            let orbit: Vec<u32> = map
                .orbit_tx(trans, OrbitPolicy::Vertex, dart)
                .filter_map(|r| r.ok())
                .collect();
            for ve in orbit {
                if let Ok(Some(v)) = map.read_vertex(trans, ve) {
                    found = v;
                    break;
                }
            }
            Ok(found)
        }
    }
}

pub fn canonical_beta1_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    dart: u32,
) -> Result<(u32, u32), StmError> {
    let mut steps = 1;
    let mut cur = map.beta_tx::<1>(trans, dart)?;
    while cur != NULL_DART_ID && !is_regular_tx(trans, map, cur)? {
        cur = map.beta_tx::<1>(trans, cur)?;
        steps += 1;
    }
    Ok((steps, cur))
}

pub fn collect_face_darts_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    start: u32,
) -> Result<Vec<u32>, StmError> {
    let mut face_darts = Vec::new();
    let mut cur = start;
    while !is_regular_tx(trans, map, cur)? {
        cur = map.beta_tx::<1>(trans, cur)?;
    }
    let ns = cur;
    face_darts.push(ns);
    cur = map.beta_tx::<1>(trans, cur)?;
    while cur != ns {
        if is_regular_tx(trans, map, cur)? {
            face_darts.push(cur);
        }
        cur = map.beta_tx::<1>(trans, cur)?;
    }
    assert_eq!(face_darts.len(), 4);

    let pos0 = dart_origin_tx(trans, map, face_darts[0])?;
    let pos2 = dart_origin_tx(trans, map, face_darts[2])?;
    let mid = Vertex2::<T>::average(&pos0, &pos2);
    let mut ordered = vec![0u32; 4];
    for &d in &face_darts {
        let pos = dart_origin_tx(trans, map, d)?;
        ordered[get_quadrant(&pos, &mid)] = d;
    }
    Ok(ordered)
}
