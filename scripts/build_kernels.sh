#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export MAX_JOBS="${MAX_JOBS:-1}"

echo "Building Spatial-Mamba selective scan kernel..."
cd "${ROOT}/models/spatial_mamba/kernels/selective_scan"
python setup.py install

echo "Building optional depthwise conv kernel..."
cd "${ROOT}/models/spatial_mamba/kernels/dwconv2d"
python setup.py install || echo "Dwconv build failed; ChessMamba will fall back to grouped conv."

echo "Kernel build finished."
