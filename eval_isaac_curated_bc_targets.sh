#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CHECKPOINT="${1:-${CHECKPOINT:-}}"
if [[ -z "${CHECKPOINT}" ]]; then
  echo "Usage: $0 /path/to/model_final.zip [target_indices_csv] [stem_spin_deg]" >&2
  echo "Example: $0 /root/works/IsaacLab/logs/isaac_ur5_b_pose_curated_bc/20260619_010203/model_final.zip 1,5,6 0" >&2
  exit 2
fi

TARGET_INDICES="${2:-${TARGET_INDICES:-1,5,6}}"
STEM_SPIN_DEG="${3:-${STEM_SPIN_DEG:-0}}"
STEPS="${STEPS:-240}"
PREGRASP_DISTANCE="${PREGRASP_DISTANCE:-0.05}"
CONTROL_MODE="${CONTROL_MODE:-joint_delta}"
POLICY_DEVICE="${POLICY_DEVICE:-cpu}"

IFS=',' read -ra TARGET_ARRAY <<< "${TARGET_INDICES}"
for target_index in "${TARGET_ARRAY[@]}"; do
  target_index="$(echo "${target_index}" | tr -d '[:space:]')"
  [[ -z "${target_index}" ]] && continue
  echo
  echo "[eval_isaac_curated_bc_targets] target=${target_index} stem_spin=${STEM_SPIN_DEG}"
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
