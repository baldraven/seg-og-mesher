//! Geometry primitives for 3D space operations

use nalgebra::Vector3;

/// A 3D point represented as a vector
pub type Point3 = Vector3<f32>;

/// A 3D axis-aligned bounding box
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingBox {
    pub min: Point3,
    pub max: Point3,
}

impl BoundingBox {
    /// Creates a new bounding box from min and max points
    pub fn new(min: Point3, max: Point3) -> Self {
        Self { min, max }
    }

    /// Creates a bounding box from a single point
    pub fn from_point(point: Point3) -> Self {
        Self {
            min: point,
            max: point,
        }
    }

    /// Expands the bounding box to include a point
    pub fn expand(&mut self, point: Point3) {
        self.min.x = self.min.x.min(point.x);
        self.min.y = self.min.y.min(point.y);
        self.min.z = self.min.z.min(point.z);
        self.max.x = self.max.x.max(point.x);
        self.max.y = self.max.y.max(point.y);
        self.max.z = self.max.z.max(point.z);
    }

    /// Merges another bounding box into this one
    pub fn merge(&mut self, other: &BoundingBox) {
        self.expand(other.min);
        self.expand(other.max);
    }

    /// Returns the size of the bounding box in each dimension
    pub fn size(&self) -> Vector3<f32> {
        self.max - self.min
    }

    /// Returns the center of the bounding box
    pub fn center(&self) -> Point3 {
        (self.min + self.max) / 2.0
    }
}

/// A 3D triangle defined by three vertices
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    pub v0: Point3,
    pub v1: Point3,
    pub v2: Point3,
}

impl Triangle {
    /// Creates a new triangle from three vertices
    pub fn new(v0: Point3, v1: Point3, v2: Point3) -> Self {
        Self { v0, v1, v2 }
    }

    /// Returns the bounding box of the triangle
    pub fn bounding_box(&self) -> BoundingBox {
        let mut bbox = BoundingBox::from_point(self.v0);
        bbox.expand(self.v1);
        bbox.expand(self.v2);
        bbox
    }

    /// Returns the center (centroid) of the triangle
    pub fn center(&self) -> Point3 {
        (self.v0 + self.v1 + self.v2) / 3.0
    }

    /// Finds the nearest point on the triangle to a given query point
    ///
    /// This method divides 3D space around the triangle into 7 Voronoi regions:
    /// - 3 vertex regions (nearest to vertices v0, v1, v2)
    /// - 3 edge regions (nearest to edges v0-v1, v1-v2, v2-v0)
    /// - 1 interior region (projects onto the triangle's plane inside the triangle)
    ///
    /// # Arguments
    /// * `p` - The query point
    ///
    /// # Returns
    /// The closest point on the triangle surface to `p`
    pub fn nearest_point(&self, p: Point3) -> Point3 {
        let ab = self.v1 - self.v0;
        let ac = self.v2 - self.v0;
        let ap = p - self.v0;

        let d1 = ab.dot(&ap);
        let d2 = ac.dot(&ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return self.v0; // Region 1: vertex a
        }

        let bp = p - self.v1;
        let d3 = ab.dot(&bp);
        let d4 = ac.dot(&bp);
        if d3 >= 0.0 && d4 <= d3 {
            return self.v1; // Region 2: vertex b
        }

        let cp = p - self.v2;
        let d5 = ab.dot(&cp);
        let d6 = ac.dot(&cp);
        if d6 >= 0.0 && d5 <= d6 {
            return self.v2; // Region 3: vertex c
        }

        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            return self.v0 + ab * v; // Region 4: edge ab
        }

        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            return self.v0 + ac * w; // Region 5: edge ac
        }

        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return self.v1 + (self.v2 - self.v1) * w; // Region 6: edge bc
        }

        // Region 0: interior of triangle
        let denom = 1.0 / (va + vb + vc);
        let v = vb * denom;
        let w = vc * denom;
        self.v0 + ab * v + ac * w
    }
}

/// An axis-aligned voxel represented by its minimum corner and size
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Voxel {
    pub min: Point3,
    pub size: f32,
}

impl Voxel {
    /// Creates a new voxel
    pub fn new(min: Point3, size: f32) -> Self {
        Self { min, size }
    }

    /// Returns the maximum corner of the voxel
    pub fn max(&self) -> Point3 {
        self.min + Vector3::new(self.size, self.size, self.size)
    }

    /// Returns the center of the voxel
    pub fn center(&self) -> Point3 {
        self.min + Vector3::new(self.size / 2.0, self.size / 2.0, self.size / 2.0)
    }

    /// Returns the bounding box of the voxel
    pub fn bounding_box(&self) -> BoundingBox {
        BoundingBox::new(self.min, self.max())
    }

    /// Checks if a point is inside the voxel
    pub fn contains(&self, point: Point3) -> bool {
        let max = self.max();
        point.x >= self.min.x
            && point.x <= max.x
            && point.y >= self.min.y
            && point.y <= max.y
            && point.z >= self.min.z
            && point.z <= max.z
    }
}
