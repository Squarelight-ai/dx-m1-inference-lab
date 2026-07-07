#!/usr/bin/env bash
# =============================================================================
# DX-M1 M.2 Module — end-to-end compile + reference-inference pipeline
#
# Reproduces the experiment in this repository. Runs entirely in software:
# the DEEPX DX-COM compiler produces DX-M1 (.dxnn) binaries from ONNX models,
# and ONNX Runtime provides the CPU reference inference (no NPU hardware
# required). Designed to run inside a linux/amd64 Ubuntu 22.04 container.
#
# Requirements:
#   - x86_64 Linux (DX-COM ships as manylinux x86_64 wheels only)
#   - >= 16 GB RAM available to the process (DX-COM enforces a 15 GB floor)
#   - Python 3.8-3.12
#
# Usage (from a clean Ubuntu 22.04 amd64 container):
#   apt-get update && apt-get install -y python3-venv git curl \
#       libgl1-mesa-glx libglib2.0-0
#   ./scripts/run_pipeline.sh
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${ROOT}/build"
RESULTS="${ROOT}/results"
LOGS="${ROOT}/logs"
MODELS=("MobileNetV2-1" "YOLOV5S-1" "YOLOV5S_Face-1")

mkdir -p "${BUILD}" "${RESULTS}/dxnn" "${LOGS}"

# ---------------------------------------------------------------------------
# 1. Fetch the official DEEPX compiler platform and install DX-COM 2.3.0
# ---------------------------------------------------------------------------
cd "${BUILD}"
[ -d dx-compiler ] || git clone --depth 1 https://github.com/DEEPX-AI/dx-compiler.git
python3 -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip
pip install "https://sdk.deepx.ai/release/dxcom/v2.3.0/dx_com-2.3.0-cp310-cp310-manylinux_2_31_x86_64.whl"
dxcom -v

# ---------------------------------------------------------------------------
# 2. Download sample ONNX models + INT8 calibration dataset (DX ModelZoo)
# ---------------------------------------------------------------------------
cd "${BUILD}/dx-compiler/example"
chmod +x ./*.sh
./1-download_sample_models.sh
./2-download_sample_calibration_dataset.sh

# ---------------------------------------------------------------------------
# 3. Compile each ONNX model to a DX-M1 .dxnn binary
# ---------------------------------------------------------------------------
SM="${BUILD}/dx-compiler/dx_com/sample_models"
for M in "${MODELS[@]}"; do
  echo "### Compiling ${M} -> DX-M1"
  S=$(date +%s)
  dxcom -m "${SM}/onnx/${M}.onnx" -c "${SM}/json/${M}.json" \
        -o "${RESULTS}/dxnn/${M}" --gen_log
  echo "### ${M} done in $(( $(date +%s) - S ))s"
done

# ---------------------------------------------------------------------------
# 4. CPU reference inference (functional/latency baseline; NPU absent)
# ---------------------------------------------------------------------------
python3 "${ROOT}/scripts/reference_inference.py" \
  --onnx-dir "${SM}/onnx" \
  --runs 30 --warmup 5 \
  --out "${RESULTS}/cpu_reference_inference.json"

echo "Pipeline complete. Outputs in ${RESULTS}/"
