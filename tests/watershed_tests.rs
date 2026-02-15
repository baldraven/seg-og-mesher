//! Integration tests for the watershed module

use seg_mesher::segmentation::{
    geometry::{BoundingBox, Point3},
    grid::VoxelGrid,
    watershed::{coords_to_index, find_local_maxima, index_to_coords, priority_flood_watershed},
};

#[test]
fn test_coords_conversion() {
    let nx = 10;
    let ny = 20;

    // Test round-trip conversion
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
    // 3x3x1 grid with center being the global maximum
    let distance_field = vec![1.0, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0];
    let dimensions = (3, 3, 1);

    let maxima = find_local_maxima(&distance_field, dimensions, false);

    // Center cell (1,1,0) with value 5.0 should be among the local maxima
    // Note: corner cells may also be local maxima in flat regions
    assert!(maxima.contains(&4)); // Index of (1,1,0)
}

#[test]
fn test_watershed_simple() {
    // 5x5x1 grid with two peaks
    let mut distance_field = vec![0.0; 25];
    // Peak 1 at (1, 1)
    distance_field[1 + 1 * 5] = 5.0;
    distance_field[0 + 1 * 5] = 3.0;
    distance_field[2 + 1 * 5] = 3.0;
    distance_field[1 + 0 * 5] = 3.0;
    distance_field[1 + 2 * 5] = 3.0;

    // Peak 2 at (3, 3)
    distance_field[3 + 3 * 5] = 5.0;
    distance_field[2 + 3 * 5] = 3.0;
    distance_field[4 + 3 * 5] = 3.0;
    distance_field[3 + 2 * 5] = 3.0;
    distance_field[3 + 4 * 5] = 3.0;

    // Create a dummy grid for the test
    let bbox = BoundingBox::new(Point3::new(0.0, 0.0, 0.0), Point3::new(5.0, 5.0, 1.0));
    let grid = VoxelGrid::new(bbox, 1.0).unwrap();

    let result = priority_flood_watershed(&distance_field, (5, 5, 1), false, None, None, &grid);

    // Should have 2 basins (might have more due to flat regions at corners)
    assert!(result.num_basins >= 2);

    // The two peaks should have different labels
    let label1 = result.labels[1 + 1 * 5];
    let label2 = result.labels[3 + 3 * 5];
    assert_ne!(label1, label2);
}
