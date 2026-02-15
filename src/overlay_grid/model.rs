//! Custom CMap2 attribute types for the overlay-grid.

use honeycomb_core::{
    attributes::{AttrSparseVec, AttributeBind, AttributeError, AttributeUpdate},
    cmap::{DartIdType, FaceIdType, OrbitPolicy},
};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct IsIrregular(pub bool);
impl AttributeUpdate for IsIrregular {
    fn merge(attr1: Self, _attr2: Self) -> Result<Self, AttributeError> {
        Ok(attr1)
    }
    fn split(attr: Self) -> Result<(Self, Self), AttributeError> {
        Ok((attr, attr))
    }
}
impl AttributeBind for IsIrregular {
    type StorageType = AttrSparseVec<Self>;
    type IdentifierType = DartIdType;
    const BIND_POLICY: OrbitPolicy = OrbitPolicy::Edge;
}

#[derive(Debug, Clone, Default, Copy, PartialEq)]
pub struct GeoVertices(pub (u32, u32));
impl AttributeUpdate for GeoVertices {
    fn merge(attr1: Self, _attr2: Self) -> Result<Self, AttributeError> {
        Ok(attr1)
    }
    fn split(attr: Self) -> Result<(Self, Self), AttributeError> {
        Ok((attr, attr))
    }
}
impl AttributeBind for GeoVertices {
    type StorageType = AttrSparseVec<Self>;
    type IdentifierType = FaceIdType;
    const BIND_POLICY: OrbitPolicy = OrbitPolicy::Face;
}

#[derive(Debug, Clone, Default, Copy, PartialEq)]
pub struct SiblingDartId(pub u32);
impl AttributeUpdate for SiblingDartId {
    fn merge(attr1: Self, _attr2: Self) -> Result<Self, AttributeError> {
        Ok(attr1)
    }
    fn split(attr: Self) -> Result<(Self, Self), AttributeError> {
        Ok((attr, attr))
    }
}
impl AttributeBind for SiblingDartId {
    type StorageType = AttrSparseVec<Self>;
    type IdentifierType = FaceIdType;
    const BIND_POLICY: OrbitPolicy = OrbitPolicy::Face;
}

#[derive(Debug, Clone, Default, Copy, PartialEq)]
pub struct RefinementLevel(pub u16);
impl AttributeUpdate for RefinementLevel {
    fn merge(attr1: Self, _attr2: Self) -> Result<Self, AttributeError> {
        Ok(attr1)
    }
    fn split(attr: Self) -> Result<(Self, Self), AttributeError> {
        Ok((attr, attr))
    }
}
impl AttributeBind for RefinementLevel {
    type StorageType = AttrSparseVec<Self>;
    type IdentifierType = FaceIdType;
    const BIND_POLICY: OrbitPolicy = OrbitPolicy::Face;
}

#[derive(Debug, Clone, Default, Copy, PartialEq)]
pub struct B2Mapping(pub u32);
impl AttributeUpdate for B2Mapping {
    fn merge(attr1: Self, _attr2: Self) -> Result<Self, AttributeError> {
        Ok(attr1)
    }
    fn split(attr: Self) -> Result<(Self, Self), AttributeError> {
        Ok((attr, attr))
    }
}
impl AttributeBind for B2Mapping {
    type StorageType = AttrSparseVec<Self>;
    type IdentifierType = DartIdType;
    const BIND_POLICY: OrbitPolicy = OrbitPolicy::Edge;
}

/// Tracks why a cell was refined:
/// - 0: Refined due to balancing/pairing (neighboring cells required it)
/// - 1: Refined due to detection (multiple regions detected in cell)
#[derive(Debug, Clone, Default, Copy, PartialEq)]
pub struct RefinementReason(pub u8);
impl RefinementReason {
    pub const BALANCING: u8 = 0;
    pub const DETECTED: u8 = 1;
}
impl AttributeUpdate for RefinementReason {
    fn merge(attr1: Self, _attr2: Self) -> Result<Self, AttributeError> {
        Ok(attr1)
    }
    fn split(attr: Self) -> Result<(Self, Self), AttributeError> {
        Ok((attr, attr))
    }
}
impl AttributeBind for RefinementReason {
    type StorageType = AttrSparseVec<Self>;
    type IdentifierType = FaceIdType;
    const BIND_POLICY: OrbitPolicy = OrbitPolicy::Face;
}
