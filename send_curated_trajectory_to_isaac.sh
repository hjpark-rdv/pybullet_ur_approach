#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

library="${CURATED_TRAJECTORY_LIBRARY:-trajectory_dataset/curated_execution_library/latest/top1_per_object.jsonl}"
object_id="${1:-other_tomato_1}"
rank="${2:-1}"
speed="${3:-2.5}"
hold="${4:-0.5}"
command_file="${ISAAC_UR5_B_POSE_TARGET_FILE:-/tmp/isaac_ur5_b_pose_target.json}"

exec ./send_curated_trajectory_to_isaac.py \
  --library "${library}" \
  --object-id "${object_id}" \
  --rank "${rank}" \
  --replay-speed "${speed}" \
  --hold-seconds "${hold}" \
  --command-file "${command_file}"
