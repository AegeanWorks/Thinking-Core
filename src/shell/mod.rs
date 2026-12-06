//! Imperative Shell: all filesystem, process, and IPC I/O lives strictly at the edges.

pub mod actions;
pub mod daemon;
pub mod eval_runner;
pub mod expert_store;
#[cfg(feature = "rocm")]
pub mod gpu_lora_train;
#[cfg(feature = "rocm")]
pub mod gpu_train;
pub mod io;
pub mod model_loader;
pub mod self_play;
pub mod store;
pub mod worktree;
