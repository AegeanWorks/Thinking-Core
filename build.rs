//! Build script for optional `--features rocm` linking against `/opt/rocm/lib`.
//!
//! Zero-cost no-op when the `rocm` feature is not enabled (default Windows/CPU builds).

fn main() {
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        let rocm_path = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
        let lib_dir = format!("{rocm_path}/lib");
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        println!("cargo:rustc-link-lib=dylib=rocblas");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    }
}
