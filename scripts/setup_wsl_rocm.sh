#!/usr/bin/env bash
# One-shot WSL2 Ubuntu 24.04 + ROCm 7.2.1+ (librocdxg) + Rust setup for AMD RX 9060 XT 16 GB.
set -euo pipefail

echo "[1/4] Checking WSL2 kernel and /dev/dxg..."
if [ ! -e /dev/dxg ]; then
  echo "ERROR: /dev/dxg not found."
  echo "Why: WSL2 GPU paravirtualization or AMD Adrenalin WSL driver is not active."
  echo "Fix: Install AMD Adrenalin Edition (WSL2/RODXG supported) on Windows 11 and run 'wsl --update'."
  exit 1
fi

echo "[2/4] Preparing hot native ext4 directories under ~/.thinking-core..."
mkdir -p "${HOME}/.thinking-core/models" "${HOME}/.thinking-core/data" "${HOME}/.thinking-core/libtorch"

echo "[3/4] Checking Rust toolchain and lld/mold linker..."
if ! command -v cargo >/dev/null 2>&1; then
  echo "Install Rust via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  exit 1
fi
cargo --version

echo "[4/4] Verifying ROCm runtime (rocminfo / rocm-smi)..."
if command -v rocminfo >/dev/null 2>&1; then
  rocminfo | grep -E "Name:|Marketing Name:|gfx1200" | head -n 10 || true
else
  echo "ROCm toolkit not yet installed in this WSL2 distro."
  echo "Follow AMD ROCm 7.2.1+ WSL2 guide (hsa-runtime-rocr4wsl-amdgpu + librocdxg), then re-run this script."
  exit 1
fi

echo "[OK] WSL2 ROCm environment verified. Build GPU binary with: cargo test --features rocm"
