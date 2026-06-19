#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CHECKPOINT="${1:-${CHECKPOINT:-}}"
if [[ -z "${CHECKPOINT}" ]]; then
  echo "Usage: $0 /path/to/model_final.zip [stem_spin_deg]" >&2
  echo "Example: $0 /root/works/IsaacLab/logs/isaac_ur5_b_pose_all8/20260619_010203/model_final.zip 0" >&2
  exit 2
fi

STEM_SPIN_DEG="${2:-${STEM_SPIN_DEG:-0}}"
STEPS="${STEPS:-240}"
PREGRASP_DISTANCE="${PREGRASP_DISTANCE:-0.05}"
CONTROL_MODE="${CONTROL_MODE:-joint_delta}"
POLICY_DEVICE="${POLICY_DEVICE:-cpu}"

for target_index in 0 1 2 3 4 5 6 7; do
  echo
  echo "[eval_isaac_ur5_b_pose_all8] target=${target_index} stem_spin=${STEM_SPIN_DEG}"
  ./run_isaac_ur5_b_pose_rl_smoke_quiet.sh \
    --headless \
    --num-envs 1 \
    --steps "${STEPS}" \
    --policy ppo \
    --policy-device "${POLICY_DEVICE}" \
    --checkpoint "${CHECKPOINT}" \
    --control-mode "${CONTROL_MODE}" \
    --target-tomato-index "${target_index}" \
    --stem-spin-deg "${STEM_SPIN_DEG}" \
    --pregrasp-distance "${PREGRASP_DISTANCE}" \
    --no-reset-on-success \
    --stop-on-success \
    --print-final-state
done
