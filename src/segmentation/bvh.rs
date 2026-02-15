//! Bounding Volume Hierarchy (BVH) for accelerated spatial queries
//!
//! This module implements a binary BVH tree using axis-aligned bounding boxes.
//! The BVH dramatically speeds up voxelization by avoiding unnecessary triangle tests.

use std::{cmp::Ordering, collections::BinaryHeap};

use crate::segmentation::geometry::{BoundingBox, Point3, Triangle, Voxel};

/// A node in the BVH tree
#[derive(Debug, Clone)]
pub enum BVHNode {
    /// Internal node with bounding box and two children
    Internal {
        bbox: BoundingBox,
        left: Box<BVHNode>,
        right: Box<BVHNode>,
    },
    /// Leaf node with bounding box and triangle indices
    Leaf {
        bbox: BoundingBox,
        triangle_indices: Vec<usize>,
    },
}

impl BVHNode {
    /// Returns the bounding box of this node
    pub fn bbox(&self) -> &BoundingBox {
        match self {
            BVHNode::Internal { bbox, .. } => bbox,
            BVHNode::Leaf { bbox, .. } => bbox,
        }
    }

    /// Checks if a voxel intersects this node's bounding box
    pub fn intersects_voxel(&self, voxel: &Voxel) -> bool {
        let voxel_bbox = voxel.bounding_box();
        bboxes_overlap(self.bbox(), &voxel_bbox)
    }

    /// Collects all triangle indices from leaf nodes that intersect the given voxel
    pub fn collect_candidates(&self, voxel: &Voxel, candidates: &mut Vec<usize>) {
        if !self.intersects_voxel(voxel) {
            return;
        }

        match self {
            BVHNode::Leaf {
                triangle_indices, ..
            } => {
                candidates.extend_from_slice(triangle_indices);
            }
            BVHNode::Internal { left, right, .. } => {
                left.collect_candidates(voxel, candidates);
                right.collect_candidates(voxel, candidates);
            }
        }
    }

    /// Counts the total number of nodes in the tree (for statistics)
    pub fn node_count(&self) -> usize {
        match self {
            BVHNode::Leaf { .. } => 1,
            BVHNode::Internal { left, right, .. } => 1 + left.node_count() + right.node_count(),
        }
    }

    /// Counts the number of leaf nodes in the tree
    pub fn leaf_count(&self) -> usize {
        match self {
            BVHNode::Leaf { .. } => 1,
            BVHNode::Internal { left, right, .. } => left.leaf_count() + right.leaf_count(),
        }
    }

    /// Returns the maximum depth of the tree
    pub fn max_depth(&self) -> usize {
        match self {
            BVHNode::Leaf { .. } => 1,
            BVHNode::Internal { left, right, .. } => 1 + left.max_depth().max(right.max_depth()),
        }
    }

    /// Finds the nearest point on the mesh surface to a query point
    ///
    /// Uses a best-first search strategy with a priority queue to efficiently
    /// traverse the BVH tree and find the closest triangle and point on it.
    ///
    /// # Arguments
    /// * `query` - The query point in 3D space
    /// * `triangles` - Slice of all triangles in the mesh
    ///
    /// # Returns
    /// A tuple containing:
    /// - The closest point on the mesh surface
    /// - The index of the triangle containing that point
    pub fn nearest_point(&self, query: Point3, triangles: &[Triangle]) -> (Point3, usize) {
        // Priority queue entry: (negative distance squared, node reference)
        // We use negative distance because BinaryHeap is a max-heap
        #[derive(Clone)]
        struct QueueEntry<'a> {
            neg_dist2: f32,
            node: &'a BVHNode,
        }

        impl<'a> Eq for QueueEntry<'a> {}

        impl<'a> PartialEq for QueueEntry<'a> {
            fn eq(&self, other: &Self) -> bool {
                self.neg_dist2 == other.neg_dist2
            }
        }

        impl<'a> Ord for QueueEntry<'a> {
            fn cmp(&self, other: &Self) -> Ordering {
                // Compare by negative distance (closer is better)
                self.neg_dist2
                    .partial_cmp(&other.neg_dist2)
                    .unwrap_or(Ordering::Equal)
            }
        }

        impl<'a> PartialOrd for QueueEntry<'a> {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut best_dist2 = f32::MAX;
        let mut best_point = query;
        let mut best_triangle_idx = 0;

        let mut queue = BinaryHeap::new();
        queue.push(QueueEntry {
            neg_dist2: -dist2_to_bbox(query, self.bbox()),
            node: self,
        });

        while let Some(entry) = queue.pop() {
            // If this node's bounding box is farther than our best result, we're done
            if -entry.neg_dist2 > best_dist2 {
                break;
            }

            match entry.node {
                BVHNode::Internal { left, right, .. } => {
                    // Add children to queue with their bounding box distances
                    queue.push(QueueEntry {
                        neg_dist2: -dist2_to_bbox(query, left.bbox()),
                        node: left,
                    });
                    queue.push(QueueEntry {
                        neg_dist2: -dist2_to_bbox(query, right.bbox()),
                        node: right,
                    });
                }
                BVHNode::Leaf {
                    triangle_indices, ..
                } => {
                    // Test all triangles in this leaf
                    for &tri_idx in triangle_indices {
                        let triangle = &triangles[tri_idx];
                        let nearest = triangle.nearest_point(query);
                        let dist2 = (query - nearest).norm_squared();

                        if dist2 < best_dist2 {
                            best_dist2 = dist2;
                            best_point = nearest;
                            best_triangle_idx = tri_idx;
                        }
                    }
                }
            }
        }

        (best_point, best_triangle_idx)
    }
}

/// BVH builder configuration
#[derive(Debug, Clone)]
pub struct BVHConfig {
    /// Maximum number of triangles per leaf node
    pub max_leaf_size: usize,
    /// Maximum depth of the tree (prevents infinite recursion)
    pub max_depth: usize,
    /// Number of SAH buckets to use for splits
    pub sah_buckets: usize,
}

impl Default for BVHConfig {
    fn default() -> Self {
        Self {
            max_leaf_size: 8,
            max_depth: 64,
            sah_buckets: 16,
        }
    }
}

/// Primitive info used during BVH construction
#[derive(Debug, Clone)]
struct PrimitiveInfo {
    index: usize,
    bbox: BoundingBox,
    centroid: Point3,
}

/// Builds a BVH from a list of triangles with the given configuration.
///
/// Returns `None` if the triangle list is empty. Otherwise, constructs a
/// binary BVH tree and logs build statistics (node count, leaf count, max depth).
pub fn build_bvh(triangles: &[Triangle]) -> Option<BVHNode> {
    if triangles.is_empty() {
        return None;
    }

    // Create primitive info for each triangle
    let mut primitives: Vec<PrimitiveInfo> = triangles
        .iter()
        .enumerate()
        .map(|(i, tri)| {
            let bbox = tri.bounding_box();
            let centroid = tri.center();
            PrimitiveInfo {
                index: i,
                bbox,
                centroid,
            }
        })
        .collect();

    println!("Building BVH for {} triangles...", triangles.len());
    let bvh = build_recursive(&mut primitives, 0, &self::BVHConfig::default());
    println!(
        "BVH complete: {} nodes, {} leaves, max depth {}",
        bvh.node_count(),
        bvh.leaf_count(),
        bvh.max_depth()
    );
    Some(bvh)
}

/// Recursively builds the BVH tree
fn build_recursive(primitives: &mut [PrimitiveInfo], depth: usize, config: &BVHConfig) -> BVHNode {
    // Compute bounding box of all primitives
    let bbox = compute_bbox(primitives);

    // Create leaf node if we've reached stopping criteria
    if primitives.len() <= config.max_leaf_size || depth >= config.max_depth {
        let triangle_indices = primitives.iter().map(|p| p.index).collect();
        return BVHNode::Leaf {
            bbox,
            triangle_indices,
        };
    }

    // Compute bounding box of centroids
    let centroid_bbox = compute_centroid_bbox(primitives);

    // Choose split axis (longest axis of centroid bounding box)
    let size = centroid_bbox.size();
    let split_axis = if size.x > size.y && size.x > size.z {
        0
    } else if size.y > size.z {
        1
    } else {
        2
    };

    // If all centroids are at the same point, create a leaf
    if centroid_bbox.max[split_axis] == centroid_bbox.min[split_axis] {
        let triangle_indices = primitives.iter().map(|p| p.index).collect();
        return BVHNode::Leaf {
            bbox,
            triangle_indices,
        };
    }

    // Find split using Surface Area Heuristic (SAH)
    let split_index = find_sah_split(primitives, split_axis, &bbox, config);

    // Partition primitives
    let mid = if split_index > 0 && split_index < primitives.len() {
        split_index
    } else {
        // Fallback to median split if SAH fails
        primitives.len() / 2
    };

    // Ensure we actually partition
    if mid == 0 || mid == primitives.len() {
        let triangle_indices = primitives.iter().map(|p| p.index).collect();
        return BVHNode::Leaf {
            bbox,
            triangle_indices,
        };
    }

    // Partition by split axis
    primitives.select_nth_unstable_by(mid, |a, b| {
        a.centroid[split_axis]
            .partial_cmp(&b.centroid[split_axis])
            .unwrap_or(Ordering::Equal)
    });

    let (left_prims, right_prims) = primitives.split_at_mut(mid);

    // Recursively build children
    let left = Box::new(build_recursive(left_prims, depth + 1, config));
    let right = Box::new(build_recursive(right_prims, depth + 1, config));

    BVHNode::Internal { bbox, left, right }
}

/// Finds the best split position using Surface Area Heuristic
fn find_sah_split(
    primitives: &[PrimitiveInfo],
    axis: usize,
    parent_bbox: &BoundingBox,
    config: &BVHConfig,
) -> usize {
    // For small numbers of primitives, use median split
    if primitives.len() <= 4 {
        return primitives.len() / 2;
    }

    let num_buckets = config.sah_buckets.min(primitives.len());
    let mut buckets = vec![Bucket::default(); num_buckets];

    // Compute centroid bounds
    let centroid_bbox = compute_centroid_bbox(primitives);
    let min = centroid_bbox.min[axis];
    let max = centroid_bbox.max[axis];

    // Avoid division by zero
    if (max - min).abs() < 1e-10 {
        return primitives.len() / 2;
    }

    // Place primitives into buckets
    for prim in primitives {
        let centroid = prim.centroid[axis];
        let mut bucket_idx = ((centroid - min) / (max - min) * num_buckets as f32) as usize;
        bucket_idx = bucket_idx.min(num_buckets - 1);

        buckets[bucket_idx].count += 1;
        if buckets[bucket_idx].count == 1 {
            buckets[bucket_idx].bbox = prim.bbox;
        } else {
            buckets[bucket_idx].bbox.merge(&prim.bbox);
        }
    }

    // Compute costs for each split candidate
    let parent_surface_area = surface_area(parent_bbox);
    let mut best_cost = f32::INFINITY;
    let mut best_split = 0;

    for i in 1..num_buckets {
        // Left side: buckets [0..i)
        let mut left_bbox: Option<BoundingBox> = None;
        let mut left_count = 0;
        for bucket in &buckets[..i] {
            if bucket.count > 0 {
                left_count += bucket.count;
                if let Some(ref mut lb) = left_bbox {
                    lb.merge(&bucket.bbox);
                } else {
                    left_bbox = Some(bucket.bbox);
                }
            }
        }

        // Right side: buckets [i..num_buckets)
        let mut right_bbox: Option<BoundingBox> = None;
        let mut right_count = 0;
        for bucket in &buckets[i..] {
            if bucket.count > 0 {
                right_count += bucket.count;
                if let Some(ref mut rb) = right_bbox {
                    rb.merge(&bucket.bbox);
                } else {
                    right_bbox = Some(bucket.bbox);
                }
            }
        }

        // Compute SAH cost
        if let (Some(left_bbox), Some(right_bbox)) = (left_bbox, right_bbox) {
            let left_sa = surface_area(&left_bbox);
            let right_sa = surface_area(&right_bbox);

            let cost = 0.125
                + (left_count as f32 * left_sa + right_count as f32 * right_sa)
                    / parent_surface_area;

            if cost < best_cost {
                best_cost = cost;
                best_split = i;
            }
        }
    }

    // Convert bucket index to primitive index
    let mut count = 0;
    for bucket in buckets.iter().take(best_split) {
        count += bucket.count;
    }

    count.max(1).min(primitives.len() - 1)
}

/// A bucket used for SAH splitting
#[derive(Debug, Clone)]
struct Bucket {
    count: usize,
    bbox: BoundingBox,
}

impl Default for Bucket {
    fn default() -> Self {
        Self {
            count: 0,
            bbox: BoundingBox::new(Point3::zeros(), Point3::zeros()),
        }
    }
}

/// Computes the bounding box of all primitives
fn compute_bbox(primitives: &[PrimitiveInfo]) -> BoundingBox {
    let mut bbox = primitives[0].bbox;
    for prim in &primitives[1..] {
        bbox.merge(&prim.bbox);
    }
    bbox
}

/// Computes the bounding box of all primitive centroids
fn compute_centroid_bbox(primitives: &[PrimitiveInfo]) -> BoundingBox {
    let mut bbox = BoundingBox::from_point(primitives[0].centroid);
    for prim in &primitives[1..] {
        bbox.expand(prim.centroid);
    }
    bbox
}

/// Computes the surface area of a bounding box
fn surface_area(bbox: &BoundingBox) -> f32 {
    let size = bbox.size();
    2.0 * (size.x * size.y + size.y * size.z + size.z * size.x)
}

/// Checks if two axis-aligned bounding boxes overlap
pub fn bboxes_overlap(a: &BoundingBox, b: &BoundingBox) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

/// Computes the squared distance from a point to an axis-aligned bounding box
///
/// Returns 0 if the point is inside the box.
fn dist2_to_bbox(point: Point3, bbox: &BoundingBox) -> f32 {
    let dx = if point.x < bbox.min.x {
        bbox.min.x - point.x
    } else if point.x > bbox.max.x {
        point.x - bbox.max.x
    } else {
        0.0
    };

    let dy = if point.y < bbox.min.y {
        bbox.min.y - point.y
    } else if point.y > bbox.max.y {
        point.y - bbox.max.y
    } else {
        0.0
    };

    let dz = if point.z < bbox.min.z {
        bbox.min.z - point.z
    } else if point.z > bbox.max.z {
        point.z - bbox.max.z
    } else {
        0.0
    };

    dx * dx + dy * dy + dz * dz
}
