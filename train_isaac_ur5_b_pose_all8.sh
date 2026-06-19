#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

NUM_ENVS="${NUM_ENVS:-512}"
N_STEPS="${N_STEPS:-64}"
TIMESTEPS="${TIMESTEPS:-1048576}"
BC_EPOCHS="${BC_EPOCHS:-80}"
BC_COLLECT_STEPS="${BC_COLLECT_STEPS:-320}"
VALIDATE_STEPS="${VALIDATE_STEPS:-320}"
PREGRASP_DISTANCE="${PREGRASP_DISTANCE:-0.05}"
CONTROL_MODE="${CONTROL_MODE:-joint_delta}"
LOG_DIR="${LOG_DIR:-/root/works/IsaacLab/logs/isaac_ur5_b_pose_all8}"
CHECKPOINT="${CHECKPOINT:-}"
STEM_SPIN_DEG="${STEM_SPIN_DEG:-0}"

cmd=(
  ./run_isaac_ur5_b_pose_rl_train.sh
  --headless
  --control-mode "${CONTROL_MODE}"
  --num-envs "${NUM_ENVS}"
  --n-steps "${N_STEPS}"
  --timesteps "${TIMESTEPS}"
  --bc-epochs "${BC_EPOCHS}"
  --bc-collect-steps "${BC_COLLECT_STEPS}"
  --validate-steps "${VALIDATE_STEPS}"
  --target-tomato-index -1
  --pregrasp-distance "${PREGRASP_DISTANCE}"
  --log-dir "${LOG_DIR}"
)

if [[ "${STEM_SPIN_DEG}" != "random" ]]; then
  cmd+=(--stem-spin-deg "${STEM_SPIN_DEG}")
fi
if [[ -n "${CHECKPOINT}" ]]; then
  cmd+=(--checkpoint "${CHECKPOINT}")
fi

printf '[train_isaac_ur5_b_pose_all8] command:'
printf ' %q' "${cmd[@]}"
printf '\n'
"${cmd[@]}"
