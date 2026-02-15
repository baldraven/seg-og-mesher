use std::collections::HashSet;

use super::{
    bvh::bboxes_overlap,
    geometry::{BoundingBox, Point3, Voxel},
    grid::{BoundingBox2D, LineSegment, PixelGrid, Point2, VoxelGrid},
    watershed::{
        coords_to_index, coords_to_index_2d, find_local_maxima, find_local_maxima_2d,
        index_to_coords, index_to_coords_2d, merge_small_regions, priority_flood_watershed,
    },
};

#[test]
fn test_bbox_overlap() {
    let a = BoundingBox::new(Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0));
    let b = BoundingBox::new(Point3::new(0.5, 0.5, 0.5), Point3::new(1.5, 1.5, 1.5));
    let c = BoundingBox::new(Point3::new(2.0, 2.0, 2.0), Point3::new(3.0, 3.0, 3.0));

    assert!(bboxes_overlap(&a, &b));
    assert!(!bboxes_overlap(&a, &c));
}

#[test]
fn test_bounding_box_expansion() {
    let mut bbox = BoundingBox::from_point(Point3::new(0.0, 0.0, 0.0));
    bbox.expand(Point3::new(1.0, 1.0, 1.0));
    bbox.expand(Point3::new(-1.0, 2.0, 0.5));

    assert_eq!(bbox.min, Point3::new(-1.0, 0.0, 0.0));
    assert_eq!(bbox.max, Point3::new(1.0, 2.0, 1.0));
}

#[test]
fn test_voxel_contains() {
    let voxel = Voxel::new(Point3::new(0.0, 0.0, 0.0), 1.0);

    assert!(voxel.contains(Point3::new(0.5, 0.5, 0.5)));
    assert!(voxel.contains(Point3::new(0.0, 0.0, 0.0)));
    assert!(voxel.contains(Point3::new(1.0, 1.0, 1.0)));
    assert!(!voxel.contains(Point3::new(1.1, 0.5, 0.5)));
}

#[test]
fn test_pixel_grid_creation() {
    let bbox = BoundingBox2D::new(Point2::new(0.0, 0.0), Point2::new(10.0, 10.0));
    let grid = PixelGrid::new(bbox, 1.0).unwrap();

    assert_eq!(grid.dimensions, (10, 10));
    assert_eq!(grid.total_pixels(), 100);
}

#[test]
fn test_pixel_grid_set_get() {
    let bbox = BoundingBox2D::new(Point2::new(0.0, 0.0), Point2::new(5.0, 5.0));
    let mut grid = PixelGrid::new(bbox, 1.0).unwrap();

    assert_eq!(grid.get(0, 0), Some(false));
    grid.set(0, 0, true).unwrap();
    assert_eq!(grid.get(0, 0), Some(true));
}

#[test]
fn test_line_segment_distance() {
    let seg = LineSegment::new(Point2::new(0.0, 0.0), Point2::new(10.0, 0.0));

    assert!((seg.distance_to_point(Point2::new(5.0, 0.0)) - 0.0).abs() < 1e-6);
    assert!((seg.distance_to_point(Point2::new(5.0, 3.0)) - 3.0).abs() < 1e-6);
    assert!((seg.distance_to_point(Point2::new(15.0, 0.0)) - 5.0).abs() < 1e-6);
}

#[test]
fn test_voxel_grid_creation() {
    let bbox = BoundingBox::new(Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 10.0, 10.0));
    let grid = VoxelGrid::new(bbox, 1.0).unwrap();

    assert_eq!(grid.dimensions, (10, 10, 10));
    assert_eq!(grid.total_voxels(), 1000);
}

#[test]
fn test_voxel_grid_set_get() {
    let bbox = BoundingBox::new(Point3::new(0.0, 0.0, 0.0), Point3::new(5.0, 5.0, 5.0));
    let mut grid = VoxelGrid::new(bbox, 1.0).unwrap();

    assert_eq!(grid.get(0, 0, 0), Some(false));
    grid.set(0, 0, 0, true).unwrap();
    assert_eq!(grid.get(0, 0, 0), Some(true));
}

#[test]
fn test_voxel_grid_bounds() {
    let bbox = BoundingBox::new(Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 2.0, 2.0));
    let grid = VoxelGrid::new(bbox, 1.0).unwrap();

    assert!(grid.get(0, 0, 0).is_some());
    assert!(grid.get(1, 1, 1).is_some());
    assert!(grid.get(2, 2, 2).is_none());
}

#[test]
fn test_coords_conversion() {
    let nx = 10;
    let ny = 20;

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..5 {
                let idx = coords_to_index(i, j, k, nx, ny);
                let (ri, rj, rk) = index_to_coords(idx, nx, ny);
                assert_eq!((i, j, k), (ri, rj, rk));
            }
        }
    }
}

#[test]
fn test_find_local_maxima_simple() {
    let distance_field = vec![1.0, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0];
    let dimensions = (3, 3, 1);

    let maxima = find_local_maxima(&distance_field, dimensions, false);
    assert!(maxima.contains(&4));
}

#[test]
fn test_watershed_simple() {
    let mut distance_field = vec![0.0; 25];
    distance_field[1 + 1 * 5] = 5.0;
    distance_field[0 + 1 * 5] = 3.0;
    distance_field[2 + 1 * 5] = 3.0;
    distance_field[1] = 3.0;
    distance_field[1 + 2 * 5] = 3.0;

    distance_field[3 + 3 * 5] = 5.0;
    distance_field[2 + 3 * 5] = 3.0;
    distance_field[4 + 3 * 5] = 3.0;
    distance_field[3 + 2 * 5] = 3.0;
    distance_field[3 + 4 * 5] = 3.0;

    let bbox = BoundingBox::new(Point3::new(0.0, 0.0, 0.0), Point3::new(5.0, 5.0, 1.0));
    let grid = VoxelGrid::new(bbox, 1.0).unwrap();

    let result = priority_flood_watershed(&distance_field, (5, 5, 1), false, None, None, &grid);

    assert!(result.num_basins >= 2);
    let label1 = result.labels[1 + 1 * 5];
    let label2 = result.labels[3 + 3 * 5];
    assert_ne!(label1, label2);
}

#[test]
fn test_merge_small_regions() {
    let mut labels: Vec<u32> = vec![
        1, 1, 1, 2, 3, 1, 1, 1, 2, 3, 1, 1, 1, 2, 3, 1, 1, 1, 2, 3, 1, 1, 1, 3, 3,
    ];
    let dimensions = (5, 5, 1);

    let initial_region_1_count = labels.iter().filter(|&&l| l == 1).count();
    let initial_region_2_count = labels.iter().filter(|&&l| l == 2).count();
    let initial_region_3_count = labels.iter().filter(|&&l| l == 3).count();

    assert_eq!(initial_region_1_count, 15);
    assert_eq!(initial_region_2_count, 4);
    assert_eq!(initial_region_3_count, 6);

    let result = merge_small_regions(&mut labels, dimensions, 5);

    assert_eq!(result.regions_merged, 1);
    assert_eq!(result.final_num_basins, 2);

    let unique_labels: HashSet<u32> = labels.iter().copied().collect();
    assert_eq!(unique_labels.len(), 2);
}

#[test]
fn test_merge_small_regions_disabled() {
    let mut labels: Vec<u32> = vec![1, 1, 2, 3, 3];
    let dimensions = (5, 1, 1);

    let result = merge_small_regions(&mut labels, dimensions, 0);

    assert_eq!(result.regions_merged, 0);
    assert_eq!(labels, vec![1, 1, 2, 3, 3]);
}

#[test]
fn test_coords_conversion_2d() {
    let nx = 10;
    let idx = coords_to_index_2d(3, 5, nx);
    let (i, j) = index_to_coords_2d(idx, nx);
    assert_eq!((i, j), (3, 5));
}

#[test]
fn test_find_local_maxima_2d() {
    let distances = vec![1.0, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0];
    let maxima = find_local_maxima_2d(&distances, (3, 3), false);
    assert!(maxima.contains(&4));
}
