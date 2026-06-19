#!/usr/bin/env bash
set -euo pipefail

START_FILE="${1:-/tmp/isaac_ur5_b_pose_start}"
mkdir -p "$(dirname "${START_FILE}")"
touch "${START_FILE}"
echo "[start_isaac_ur5_b_pose_rl_smoke] start_file=${START_FILE}"
