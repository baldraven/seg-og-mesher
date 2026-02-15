//! Integration tests for the voxel grid module

use seg_mesher::segmentation::{
    geometry::{BoundingBox, Point3},
    grid::VoxelGrid,
};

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
    assert!(grid.get(2, 2, 2).is_none()); // Out of bounds
}
