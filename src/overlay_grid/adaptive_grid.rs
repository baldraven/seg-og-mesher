//! Adaptive grid refinement (segmentation-based, dual mode).

use honeycomb_core::{
    cmap::{CMap2, CMapBuilder, LinkError, OrbitPolicy, NULL_DART_ID},
    geometry::{CoordsFloat, Vertex2},
    stm::{atomically, StmError, Transaction, TransactionClosureResult},
};
use rayon::prelude::*;
use rustc_hash::FxHashSet as HashSet;

use super::{helpers::*, model::*, segmentation::SegmentationData};

// ---- Grid initialisation --------------------------------------------------

pub fn segmentation_grid<T: CoordsFloat>(seg: &SegmentationData) -> CMap2<T> {
    let [min_x, min_y, max_x, max_y] = seg.bounds;
    let w = max_x - min_x;
    let h = max_y - min_y;
    let max_dim = w.max(h);
    let cx = (min_x + max_x) / 2.0;
    let cy = (min_y + max_y) / 2.0;
    let half = max_dim / 2.0;

    let gmin_x = T::from(cx - half).unwrap();
    let gmax_x = T::from(cx + half).unwrap();
    let gmin_y = T::from(cy - half).unwrap();
    let gmax_y = T::from(cy + half).unwrap();

    let map: CMap2<T> = CMapBuilder::<2>::from_n_darts(4)
        .add_attribute::<IsIrregular>()
        .add_attribute::<GeoVertices>()
        .add_attribute::<SiblingDartId>()
        .add_attribute::<RefinementLevel>()
        .add_attribute::<B2Mapping>()
        .add_attribute::<RefinementReason>()
        .build()
        .unwrap();

    map.force_link::<1>(1, 2).unwrap();
    map.force_link::<1>(2, 3).unwrap();
    map.force_link::<1>(3, 4).unwrap();
    map.force_link::<1>(4, 1).unwrap();

    map.force_write_vertex(1, Vertex2(gmin_x, gmin_y));
    map.force_write_vertex(2, Vertex2(gmax_x, gmin_y));
    map.force_write_vertex(3, Vertex2(gmax_x, gmax_y));
    map.force_write_vertex(4, Vertex2(gmin_x, gmax_y));

    map.force_write_attribute::<GeoVertices>(1, GeoVertices((0, 1)));
    map.force_write_attribute::<RefinementLevel>(1, RefinementLevel(0));

    map
}

// ---- Cell bounds & refinement check ---------------------------------------

fn get_cell_bounds<T: CoordsFloat>(
    map: &CMap2<T>,
    face_dart: u32,
) -> Option<(Vertex2<T>, Vertex2<T>)> {
    let face_darts: Vec<u32> = map
        .orbit(OrbitPolicy::Face, face_dart)
        .filter(|&d| {
            map.force_read_attribute::<IsIrregular>(d)
                .is_none_or(|a| !a.0)
        })
        .collect();
    if face_darts.len() < 4 {
        return None;
    }
    let positions: Vec<Vertex2<T>> = face_darts
        .iter()
        .filter_map(|&d| map.force_read_vertex(map.vertex_id(d)))
        .collect();
    if positions.len() < 2 {
        return None;
    }

    let mut min_x = positions[0].x();
    let mut min_y = positions[0].y();
    let mut max_x = positions[0].x();
    let mut max_y = positions[0].y();
    for p in &positions {
        min_x = min_x.min(p.x());
        min_y = min_y.min(p.y());
        max_x = max_x.max(p.x());
        max_y = max_y.max(p.y());
    }
    Some((Vertex2(min_x, min_y), Vertex2(max_x, max_y)))
}

pub fn cell_needs_refinement<T: CoordsFloat>(
    map: &CMap2<T>,
    face_dart: u32,
    seg: &SegmentationData,
) -> bool {
    let (cmin, cmax) = match get_cell_bounds(map, face_dart) {
        Some(b) => b,
        None => return false,
    };
    seg.has_multiple_labels_in_dual_cells(&cmin, &cmax)
}

// ---- Transactional cell refinement ----------------------------------------

struct SegRefResult {
    children: Vec<u32>,
    balance_pile: Vec<u32>,
}

fn refine_cell_seg_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    working_dart: u32,
    _seg: &SegmentationData,
    start_dart: u32,
    reason: u8,
) -> TransactionClosureResult<SegRefResult, LinkError> {
    let face_id = working_dart;
    let face_darts = collect_face_darts_tx(trans, map, working_dart)?;
    assert_eq!(face_darts.len(), 4);

    map.remove_attribute::<GeoVertices>(trans, face_id)?;
    perform_subdivision_tx(trans, map, &face_darts, start_dart)?;

    let parent_level = map
        .read_attribute::<RefinementLevel>(trans, face_id)?
        .unwrap()
        .0;
    let mut children = Vec::with_capacity(4);
    for (i, &dart) in face_darts.iter().enumerate() {
        let child = map.face_id_tx(trans, dart)?;
        let next_sib = map.face_id_tx(trans, face_darts[(i + 1) % 4])?;
        map.write_attribute::<SiblingDartId>(trans, child, SiblingDartId(next_sib))?;
        map.write_attribute::<RefinementLevel>(trans, child, RefinementLevel(parent_level + 1))?;
        map.write_attribute::<RefinementReason>(trans, child, RefinementReason(reason))?;
        children.push(child);
    }
    Ok(SegRefResult {
        children,
        balance_pile: Vec::new(),
    })
}

// ---- Subdivision primitives -----------------------------------------------

struct SubdivState {
    to_center_prev: u32,
    from_center_first: u32,
    dart1_prev: u32,
}
impl SubdivState {
    fn new() -> Self {
        Self {
            to_center_prev: 0,
            from_center_first: 0,
            dart1_prev: 0,
        }
    }
}

fn perform_subdivision_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    face_darts: &[u32],
    start_dart: u32,
) -> TransactionClosureResult<(), LinkError> {
    let cmin = dart_origin_tx(trans, map, face_darts[0])?;
    let cmax = dart_origin_tx(trans, map, face_darts[2])?;
    let mid = Vertex2::<T>::average(&cmin, &cmax);
    let mut state = SubdivState::new();
    for (i, &edge_dart) in face_darts.iter().enumerate() {
        let dart1 = split_boundary_tx(trans, map, edge_dart, start_dart + (i as u32 * 4))?;
        let (to_c, from_c) =
            create_inner_darts_tx(trans, map, edge_dart, start_dart + (i as u32 * 4) + 2)?;
        connect_subdiv_tx(trans, map, i, to_c, from_c, &mut state, dart1, &mid)?;
    }
    Ok(())
}

fn split_boundary_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    edge_dart: u32,
    start_dart: u32,
) -> TransactionClosureResult<u32, LinkError> {
    let (n_irr, next) = canonical_beta1_tx(trans, map, edge_dart)?;
    let dart1 = match n_irr {
        4 => {
            let sd = map.beta_tx::<1>(trans, edge_dart)?;
            let d1 = map.beta_tx::<1>(trans, sd)?;
            map.remove_attribute::<IsIrregular>(trans, d1)?;
            map.unlink::<1>(trans, sd)?;
            d1
        }
        2 => {
            let d1 = map.beta_tx::<1>(trans, edge_dart)?;
            map.remove_attribute::<IsIrregular>(trans, d1)?;
            map.unlink::<1>(trans, edge_dart)?;
            d1
        }
        1 => {
            let opposite = map.beta_tx::<2>(trans, edge_dart)?;
            let d1 = if opposite != NULL_DART_ID {
                map.claim_dart_tx(trans, start_dart)?;
                map.claim_dart_tx(trans, start_dart + 1)?;
                let d1 = start_dart;
                let d2 = d1 + 1;
                map.write_attribute::<IsIrregular>(trans, d2, IsIrregular(true))?;
                let opp_next = map.beta_tx::<1>(trans, opposite)?;
                map.unlink::<2>(trans, edge_dart)?;
                map.unlink::<1>(trans, opposite)?;
                map.link::<2>(trans, d1, opposite)?;
                map.link::<2>(trans, edge_dart, d2)?;
                map.link::<1>(trans, opposite, d2)?;
                map.link::<1>(trans, d2, opp_next)?;
                d1
            } else {
                map.claim_dart_tx(trans, start_dart)?;
                start_dart
            };
            map.unlink::<1>(trans, edge_dart)?;
            map.link::<1>(trans, d1, next)?;
            let sp = Vertex2::<T>::average(
                &dart_origin_tx(trans, map, edge_dart)?,
                &dart_origin_tx(trans, map, next)?,
            );
            map.write_vertex(trans, d1, sp)?;
            d1
        }
        _ => panic!("E: weirdly irregular"),
    };
    assert_ne!(dart1, NULL_DART_ID);
    Ok(dart1)
}

fn create_inner_darts_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    edge_dart: u32,
    start_dart: u32,
) -> TransactionClosureResult<(u32, u32), LinkError> {
    map.claim_dart_tx(trans, start_dart)?;
    map.claim_dart_tx(trans, start_dart + 1)?;
    let to_c = start_dart;
    let from_c = to_c + 1;
    let nxt = map.beta_tx::<1>(trans, edge_dart)?;
    if nxt != NULL_DART_ID && !is_regular_tx(trans, map, nxt)? {
        map.link::<1>(trans, nxt, to_c)?;
    } else {
        map.link::<1>(trans, edge_dart, to_c)?;
    }
    map.link::<1>(trans, to_c, from_c)?;
    Ok((to_c, from_c))
}

#[allow(clippy::too_many_arguments)]
fn connect_subdiv_tx<T: CoordsFloat>(
    trans: &mut Transaction,
    map: &CMap2<T>,
    i: usize,
    to_c: u32,
    from_c: u32,
    state: &mut SubdivState,
    dart1: u32,
    mid: &Vertex2<T>,
) -> TransactionClosureResult<(), LinkError> {
    match i {
        0 => {
            state.from_center_first = from_c;
            map.write_vertex(trans, from_c, *mid)?;
        }
        3 => {
            map.link::<2>(trans, from_c, state.to_center_prev)?;
            map.link::<1>(trans, from_c, state.dart1_prev)?;
            map.link::<2>(trans, to_c, state.from_center_first)?;
            map.link::<1>(trans, state.from_center_first, dart1)?;
        }
        _ => {
            map.link::<2>(trans, from_c, state.to_center_prev)?;
            map.link::<1>(trans, from_c, state.dart1_prev)?;
        }
    }
    state.to_center_prev = to_c;
    state.dart1_prev = dart1;
    Ok(())
}

// ---- Sibling-aware refinement & balancing ---------------------------------

fn update_balance_pile_for_neighbors<T: CoordsFloat>(
    f1: u32,
    f2: u32,
    f3: u32,
    f4: u32,
    map: &CMap2<T>,
) -> Vec<u32> {
    let depth = map.force_read_attribute::<RefinementLevel>(f1).unwrap().0;
    let mut pile = Vec::new();
    for face in [f1, f2, f3, f4] {
        for dart in map.orbit(OrbitPolicy::Face, face).collect::<Vec<u32>>() {
            let opp = map.beta::<2>(dart);
            if opp == NULL_DART_ID {
                continue;
            }
            let of = map.face_id(opp);
            let od = map.force_read_attribute::<RefinementLevel>(of).unwrap().0;
            if depth > od {
                pile.push(of);
            }
        }
    }
    pile.sort();
    pile.dedup();
    pile
}

fn refine_with_pairing_seg<T: CoordsFloat>(
    map: &CMap2<T>,
    working_dart: u32,
    start_dart: u32,
    seg: &SegmentationData,
    reason: u8,
) -> SegRefResult {
    let f1 = map.face_id(working_dart);
    let f2 = map.force_read_attribute::<SiblingDartId>(f1).unwrap().0;
    let f3 = map.force_read_attribute::<SiblingDartId>(f2).unwrap().0;
    let f4 = map.force_read_attribute::<SiblingDartId>(f3).unwrap().0;
    let balance_pile = update_balance_pile_for_neighbors(f1, f2, f3, f4, map);

    let mut children = Vec::new();
    for (idx, face) in [f1, f2, f3, f4].iter().enumerate() {
        let res = atomically(|trans| {
            refine_cell_seg_tx(
                trans,
                map,
                *face,
                seg,
                start_dart + (idx as u32 * 16),
                reason,
            )
            .map_err(|_| StmError::Retry)
        });
        for &child in &res.children {
            if child != NULL_DART_ID && cell_needs_refinement(map, child, seg) {
                children.push(child);
                break;
            }
        }
    }
    SegRefResult {
        children,
        balance_pile,
    }
}

fn sanitize_balance_pile<T: CoordsFloat>(map: &CMap2<T>, pile: &[u32]) -> Vec<u32> {
    let mut processed = HashSet::default();
    let mut sanitized = Vec::new();
    for &fd in pile {
        if processed.contains(&fd) {
            continue;
        }
        let mut sibs = vec![fd];
        let mut cur = fd;
        for _ in 1..4 {
            if let Some(s) = map.force_read_attribute::<SiblingDartId>(cur) {
                if !sibs.contains(&s.0) {
                    sibs.push(s.0);
                    cur = s.0;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        for &s in &sibs {
            processed.insert(s);
        }
        sanitized.push(fd);
    }
    sanitized
}

// ---- Main pipeline --------------------------------------------------------

/// Main segmentation-based overlay-grid refinement pipeline.
///
/// Returns the **dual** map after refinement, regularisation and dualisation.
pub fn overlay_grid_segmentation<T: CoordsFloat + 'static>(
    seg: &SegmentationData,
    max_depth: u32,
) -> CMap2<T> {
    let mut map = segmentation_grid::<T>(seg);
    let mut balance_pile = Vec::new();
    let mut darts_to_refine = Vec::new();

    let initial = 1u32;
    if cell_needs_refinement(&map, initial, seg) {
        let dart = map.allocate_unused_darts(16);
        let res = atomically(|trans| {
            refine_cell_seg_tx(trans, &map, initial, seg, dart, RefinementReason::DETECTED)
                .map_err(|_| StmError::Retry)
        });
        for &child in &res.children {
            if child != NULL_DART_ID && cell_needs_refinement(&map, child, seg) {
                darts_to_refine.push(child);
                break;
            }
        }
    }

    for depth in 0..max_depth {
        if darts_to_refine.is_empty() {
            println!("No more cells to refine at depth {}", depth);
            break;
        }
        let nb = 64 * darts_to_refine.len();
        let new_dart = map.allocate_unused_darts(nb);
        let chunks = (0..darts_to_refine.len()).map(|i| new_dart + (i as u32 * 64));
        println!(
            "Processing refinement level {} with {} pack of cells to refine",
            depth,
            darts_to_refine.len()
        );
        let zipped: Vec<(u32, u32)> = darts_to_refine.into_iter().zip(chunks).collect();

        let results: Vec<(Vec<u32>, Vec<u32>)> = zipped
            .into_par_iter()
            .map(|(wd, sd)| {
                let r = refine_with_pairing_seg(&map, wd, sd, seg, RefinementReason::DETECTED);
                (
                    r.children
                        .into_iter()
                        .filter(|&c| c != NULL_DART_ID)
                        .collect(),
                    r.balance_pile,
                )
            })
            .collect();

        let mut next = Vec::new();
        for (ch, bp) in results {
            next.extend(ch);
            balance_pile.extend(bp);
        }

        // Balancing
        while !balance_pile.is_empty() {
            let san = sanitize_balance_pile(&map, &balance_pile);
            let nb2 = 64 * san.len();
            let nd2 = map.allocate_unused_darts(nb2);
            let chunks2 = (0..san.len()).map(|i| nd2 + (i as u32 * 64));
            let zipped2: Vec<(u32, u32)> = san.into_iter().zip(chunks2).collect();
            let res2: Vec<Vec<u32>> = zipped2
                .into_par_iter()
                .map(|(fd, sd)| {
                    refine_with_pairing_seg(&map, fd, sd, seg, RefinementReason::BALANCING)
                        .balance_pile
                })
                .collect();
            balance_pile.clear();
            for bp in res2 {
                balance_pile.extend(bp);
            }
        }

        darts_to_refine = next;
    }

    remove_dangling_darts(&mut map);

    map
}
