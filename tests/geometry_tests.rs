//! Integration tests for the geometry module

use seg_mesher::segmentation::geometry::{BoundingBox, Point3, Voxel};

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
