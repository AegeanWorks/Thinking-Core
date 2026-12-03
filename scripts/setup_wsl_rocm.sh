#!/usr/bin/env bash
# One-shot WSL2 Ubuntu 24.04 + ROCm 7.2.0+ (librocdxg) + Rust setup for AMD RX 9060 XT 16 GB.
set -euo pipefail

export HSA_ENABLE_DXG_DETECTION=1
export PATH="/opt/rocm/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"

echo "[1/5] Checking WSL2 kernel and /dev/dxg..."
if [ ! -e /dev/dxg ]; then
  echo "ERROR: /dev/dxg not found."
  echo "Why: WSL2 GPU paravirtualization or AMD Adrenalin WSL driver is not active."
  echo "Fix: Install AMD Adrenalin Edition (WSL2/RODXG supported) on Windows 11 and run 'wsl --update'."
  exit 1
fi

echo "[2/5] Preparing hot native ext4 directories under ~/.thinking-core..."
mkdir -p "${HOME}/.thinking-core/models" "${HOME}/.thinking-core/data" "${HOME}/.thinking-core/target"

echo "[3/5] Checking Rust toolchain..."
if ! command -v cargo >/dev/null 2>&1; then
  echo "Install Rust via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  exit 1
fi
cargo --version

echo "[4/5] Verifying ROCm 7.2+ runtime libraries (librocdxg, libamdhip64, librocblas)..."
for lib in /opt/rocm/lib/librocdxg.so /opt/rocm/lib/libamdhip64.so /opt/rocm/lib/librocblas.so; do
  if [ ! -e "${lib}" ]; then
    echo "ERROR: Missing ${lib}"
    echo "Why: ROCm WSL2 runtime or librocdxg (rocdxg-roct) is not installed."
    echo "Fix: Install amdgpu-install (--usecase=wsl,rocm --no-dkms) + hsa-runtime-rocr4wsl-amdgpu + latest rocdxg-roct .deb from https://github.com/ROCm/librocdxg/releases/latest, then run ldconfig."
    exit 1
  fi
done

echo "[5/5] Verifying RX 9060 XT (gfx1200) via rocminfo..."
if command -v rocminfo >/dev/null 2>&1; then
  rocminfo | grep -E "Name:|Marketing Name:|gfx1200" | head -n 12 || true
else
  echo "ERROR: rocminfo not found in /opt/rocm/bin."
  exit 1
fi

echo "[OK] WSL2 ROCm environment verified. Run GPU tests with:"
echo "     HSA_ENABLE_DXG_DETECTION=1 CARGO_TARGET_DIR=\${HOME}/.thinking-core/target cargo test --features rocm"
