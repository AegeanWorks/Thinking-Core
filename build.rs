//! Build script for optional `--features rocm` linking against `/opt/rocm/lib`
//! and compiling `kernels/thinking_kernels.hip` for RDNA 4 (`gfx1200`).
//!
//! Zero-cost no-op when the `rocm` feature is not enabled (default Windows/CPU builds).

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_OFFLOAD_ARCH");
    println!("cargo:rerun-if-changed=kernels/thinking_kernels.hip");

    if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        let rocm_path = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
        let offload_arch =
            std::env::var("ROCM_OFFLOAD_ARCH").unwrap_or_else(|_| "gfx1200".to_string());
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR missing"));
        let obj_path = out_dir.join("thinking_kernels.o");
        let lib_path = out_dir.join("libthinking_kernels.a");

        let hipcc = if PathBuf::from(format!("{rocm_path}/bin/hipcc")).exists() {
            format!("{rocm_path}/bin/hipcc")
        } else {
            "hipcc".to_string()
        };

        let status = Command::new(&hipcc)
            .args([
                "-O3",
                "-fPIC",
                &format!("--offload-arch={offload_arch}"),
                "-c",
                "kernels/thinking_kernels.hip",
                "-o",
            ])
            .arg(&obj_path)
            .status()
            .unwrap_or_else(|e| panic!("Failed to invoke {hipcc}: {e}"));
        assert!(
            status.success(),
            "hipcc failed to compile kernels/thinking_kernels.hip for {offload_arch}"
        );

        let ar_status = Command::new("ar")
            .args(["rcs"])
            .arg(&lib_path)
            .arg(&obj_path)
            .status()
            .expect("Failed to invoke ar");
        assert!(ar_status.success(), "ar failed to archive libthinking_kernels.a");

        let lib_dir = format!("{rocm_path}/lib");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=thinking_kernels");
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        println!("cargo:rustc-link-lib=dylib=rocblas");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    }
}
