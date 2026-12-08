# Vendored: heck

Pinned snapshot used by benchmark-v2 repo-patch tasks.

- Upstream: https://github.com/withoutboats/heck
- Commit: see `PIN`
- License: MIT OR Apache-2.0 (both license texts vendored here)
- Files: `Cargo.toml`, `src/*.rs` (unmodified copies of the pinned commit)
- Integrity: `SHA256SUMS` lists the SHA-256 of every vendored file; regenerate with
  `sha256sum src/*.rs Cargo.toml LICENSE-MIT LICENSE-APACHE > SHA256SUMS`.
- Use: `src/verify/repo_patch_tasks.rs` embeds these files with `include_str!`, injects one
  single-line regression per task, and the verifier compiles the patched crate plus a hidden
  test with `rustc --test`.

Do not edit vendored files by hand; re-vendor from the pinned commit instead.
