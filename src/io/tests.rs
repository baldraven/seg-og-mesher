use std::{fs::File, io::Write};

use super::input_parser::Mesh3D;
use crate::segmentation::{
    geometry::{Point3, Triangle},
    grid::Mesh2D,
};

#[test]
fn test_mesh_bounding_box() {
    let triangles = vec![
        Triangle::new(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ),
        Triangle::new(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
            Point3::new(1.0, 0.0, 1.0),
        ),
    ];

    let mesh = Mesh3D {
        triangles,
        bvh: None,
    };
    let bbox = mesh.bounding_box().unwrap();

    assert_eq!(bbox.min, Point3::new(0.0, 0.0, 0.0));
    assert_eq!(bbox.max, Point3::new(1.0, 1.0, 1.0));
}

#[test]
fn test_obj_2d_line_parsing() {
    let dir = std::env::temp_dir();
    let path = dir.join("test_line_mesh.obj");
    {
        let mut f = File::create(&path).unwrap();
        writeln!(f, "v 0 0 0").unwrap();
        writeln!(f, "v 1 0 0").unwrap();
        writeln!(f, "v 1 1 0").unwrap();
        writeln!(f, "l 1 2").unwrap();
        writeln!(f, "l 2 3").unwrap();
    }

    let mesh = Mesh2D::from_obj_file(&path).unwrap();
    assert_eq!(mesh.vertices.len(), 3);
    assert_eq!(mesh.segment_count(), 2);

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_triangle_count_via_public_field() {
    let dir = std::env::temp_dir();
    let path = dir.join("test_triangle_count.stl");
    {
        let mut f = File::create(&path).unwrap();
        writeln!(f, "solid s").unwrap();
        writeln!(f, "facet normal 0 0 1").unwrap();
        writeln!(f, "outer loop").unwrap();
        writeln!(f, "vertex 0 0 0").unwrap();
        writeln!(f, "vertex 1 0 0").unwrap();
        writeln!(f, "vertex 0 1 0").unwrap();
        writeln!(f, "endloop").unwrap();
        writeln!(f, "endfacet").unwrap();
        writeln!(f, "endsolid s").unwrap();
    }

    let mesh = Mesh3D::from_stl_file(&path).unwrap();
    assert_eq!(mesh.triangles.len(), 1);

    std::fs::remove_file(&path).ok();
}

#[test]
fn test_from_file_dispatch() {
    // Test that from_file correctly errors on unsupported extensions
    let result = Mesh3D::from_file("test.xyz");
    assert!(result.is_err());

    let result = Mesh3D::from_file("noextension");
    assert!(result.is_err());
}
