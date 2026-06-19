#!/usr/bin/env bash
set -euo pipefail

COMMAND_FILE="${ISAAC_UR5_B_POSE_TARGET_FILE:-/tmp/isaac_ur5_b_pose_target.json}"
TARGET_TOMATO_INDEX="${1:-0}"
STEM_SPIN_DEG="${2:-0}"
PREGRASP_DISTANCE="${3:-0.05}"
STEPS="${4:-240}"

mkdir -p "$(dirname "${COMMAND_FILE}")"
tmp_file="${COMMAND_FILE}.$$"
cat >"${tmp_file}" <<JSON
{
  "target_tomato_index": ${TARGET_TOMATO_INDEX},
  "stem_spin_deg": ${STEM_SPIN_DEG},
  "pregrasp_distance": ${PREGRASP_DISTANCE},
  "steps": ${STEPS}
}
JSON
mv "${tmp_file}" "${COMMAND_FILE}"
echo "[set_isaac_ur5_b_pose_target] command_file=${COMMAND_FILE} target=${TARGET_TOMATO_INDEX} stem_spin=${STEM_SPIN_DEG} pregrasp=${PREGRASP_DISTANCE} steps=${STEPS}"
