#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

command_file="${ISAAC_UR5_B_POSE_TARGET_FILE:-/tmp/isaac_ur5_b_pose_target.json}"
rm -f "${command_file}"

DISPLAY="${DISPLAY:-:0}" ./run_isaac_ur5_b_pose_rl_smoke_quiet.sh \
  --num-envs "${NUM_ENVS:-1}" \
  --steps "${STEPS:-240}" \
  --policy zero \
  --control-mode joint_delta \
  --target-command-file "${command_file}" \
  --clear-target-command-file \
  --no-reset-on-success \
  --no-reset-on-collision \
  --print-final-state
