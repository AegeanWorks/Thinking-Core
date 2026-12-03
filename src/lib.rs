//! Pure weight-level, infinitely expandable, 128K-context recursive thinking core.

pub mod backend;
#[cfg(feature = "rocm")]
pub mod backend_rocm;
pub mod data;
pub mod engine;
pub mod eval;
pub mod model;
pub mod shell;
pub mod types;
pub mod verify;
