//! Imperative Shell: all filesystem, process, and IPC I/O lives strictly at the edges.

pub mod actions;
pub mod daemon;
pub mod io;
pub mod store;
pub mod worktree;
