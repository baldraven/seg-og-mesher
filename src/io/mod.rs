//! Centralized I/O module.
//!
//! This module factors input/output related code out of feature modules
//! (`segmentation` and `overlay_grid`) into a single top-level location.

pub mod geogram;
pub mod input_parser;
pub mod msh_parser;
pub mod overlay_output;
pub mod segmentation_output;

pub use input_parser::Mesh3D;
pub use msh_parser::MshFile;

#[cfg(test)]
mod tests;
