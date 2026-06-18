#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

TARGET_TOMATO_INDEX="${TARGET_TOMATO_INDEX:-0}"
STEM_SPIN_DEG="${STEM_SPIN_DEG:-0}"
PREGRASP_DISTANCE="${PREGRASP_DISTANCE:-0.05}"
CONTROL_MODE="${CONTROL_MODE:-joint_delta}"
MAX_ROUNDS="${MAX_ROUNDS:-5}"
NUM_ENVS="${NUM_ENVS:-256}"
N_STEPS="${N_STEPS:-32}"
TIMESTEPS="${TIMESTEPS:-0}"
BC_EPOCHS="${BC_EPOCHS:-30}"
BC_COLLECT_STEPS="${BC_COLLECT_STEPS:-260}"
VALIDATE_STEPS="${VALIDATE_STEPS:-240}"
SMOKE_STEPS="${SMOKE_STEPS:-240}"
LOG_DIR="${LOG_DIR:-logs/isaac_ur5_b_pose_autocycle}"
CHECKPOINT="${CHECKPOINT:-}"

echo "[autocycle] target=${TARGET_TOMATO_INDEX} stem_spin=${STEM_SPIN_DEG} pregrasp=${PREGRASP_DISTANCE}"
echo "[autocycle] rounds=${MAX_ROUNDS} num_envs=${NUM_ENVS} timesteps=${TIMESTEPS} bc_epochs=${BC_EPOCHS}"

for round in $(seq 1 "${MAX_ROUNDS}"); do
  round_log="/tmp/isaac_ur5_b_pose_autocycle_train_round_${round}.log"
  smoke_log="/tmp/isaac_ur5_b_pose_autocycle_smoke_round_${round}.log"
  echo "[autocycle] round=${round} train_start checkpoint=${CHECKPOINT:-none}"

  train_cmd=(
    ./run_isaac_ur5_b_pose_rl_train.sh
    --headless
    --num-envs "${NUM_ENVS}"
    --timesteps "${TIMESTEPS}"
    --n-steps "${N_STEPS}"
    --bc-epochs "${BC_EPOCHS}"
    --bc-collect-steps "${BC_COLLECT_STEPS}"
    --validate-steps "${VALIDATE_STEPS}"
    --control-mode "${CONTROL_MODE}"
    --target-tomato-index "${TARGET_TOMATO_INDEX}"
    --stem-spin-deg "${STEM_SPIN_DEG}"
    --pregrasp-distance "${PREGRASP_DISTANCE}"
    --log-dir "${LOG_DIR}"
  )
  if [[ -n "${CHECKPOINT}" ]]; then
    train_cmd+=(--checkpoint "${CHECKPOINT}")
  fi

  "${train_cmd[@]}" | tee "${round_log}"
  CHECKPOINT="$(awk -F= '/^\\[train\\] saved=/{print $2}' "${round_log}" | tail -1)"
  if [[ -z "${CHECKPOINT}" || ! -f "${CHECKPOINT}" ]]; then
    echo "[autocycle] ERROR: checkpoint was not produced in round ${round}" >&2
    exit 1
  fi

  echo "[autocycle] round=${round} smoke_start checkpoint=${CHECKPOINT}"
  ./run_isaac_ur5_b_pose_rl_smoke.sh \
    --headless \
    --num-envs 1 \
    --steps "${SMOKE_STEPS}" \
    --policy ppo \
    --checkpoint "${CHECKPOINT}" \
    --control-mode "${CONTROL_MODE}" \
    --target-tomato-index "${TARGET_TOMATO_INDEX}" \
    --stem-spin-deg "${STEM_SPIN_DEG}" \
    --pregrasp-distance "${PREGRASP_DISTANCE}" \
    --no-reset-on-success \
    --stop-on-success \
    --print-final-state | tee "${smoke_log}"

  if grep -q "best_success=1.000" "${smoke_log}"; then
    echo "[autocycle] SUCCESS round=${round} checkpoint=${CHECKPOINT}"
    exit 0
  fi

  echo "[autocycle] round=${round} did not reach B pose; continuing"
done

echo "[autocycle] FAILED after ${MAX_ROUNDS} round(s). last_checkpoint=${CHECKPOINT}" >&2
exit 2
