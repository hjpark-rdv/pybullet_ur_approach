#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3.10}"
ISAAC_PYTHON="${ISAAC_PYTHON:-/root/isaaclab_env/bin/python}"

echo "[1/3] Python geometry validation"
"${PYTHON_BIN}" isaac_b_pose/validate_b_pose_geometry.py \
  --angles-deg 0 10 20 30 90 -90 180 \
  --pregrasp-distance 0.10

echo "[2/3] Randomized per-stem geometry validation"
"${PYTHON_BIN}" isaac_b_pose/validate_b_pose_geometry.py \
  --angles-deg 0 90 -90 180 \
  --randomize-individual-stem-spin \
  --random-seeds 1 2 3 \
  --pregrasp-distance 0.10

echo "[3/3] CUDA batch B-pose validation"
"${ISAAC_PYTHON}" isaac_b_pose/gpu_batch_b_pose.py \
  --num-envs 8192 \
  --seed 17 \
  --device cuda \
  --dtype float64 \
  --pregrasp-distance 0.10

