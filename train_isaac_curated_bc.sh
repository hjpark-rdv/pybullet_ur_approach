#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

LIBRARY="${1:-${CURATED_TRAJECTORY_LIBRARY:-trajectory_dataset/curated_execution_library/latest/good_trajectories.jsonl}}"

NUM_ENVS="${NUM_ENVS:-1}"
TIMESTEPS="${TIMESTEPS:-0}"
N_STEPS="${N_STEPS:-64}"
SEED="${SEED:-17}"
STEM_SPIN_DEG="${STEM_SPIN_DEG:-0}"
PREGRASP_DISTANCE="${PREGRASP_DISTANCE:-0.05}"
CONTROL_MODE="${CONTROL_MODE:-joint_delta}"
TRAIN_TARGET_TOMATO_INDEX="${TRAIN_TARGET_TOMATO_INDEX:-1}"
BC_TRAJECTORY_EPOCHS="${BC_TRAJECTORY_EPOCHS:-80}"
BC_TRAJECTORY_REPEAT="${BC_TRAJECTORY_REPEAT:-1}"
BC_TRAJECTORY_MAX_RECORDS="${BC_TRAJECTORY_MAX_RECORDS:-0}"
BC_TRAJECTORY_OBSERVATION_MODE="${BC_TRAJECTORY_OBSERVATION_MODE:-sim}"
BC_TRAJECTORY_ACTION_MODE="${BC_TRAJECTORY_ACTION_MODE:-goal_delta}"
BC_TRAJECTORY_INTERP_SAMPLES="${BC_TRAJECTORY_INTERP_SAMPLES:-96}"
BC_TRAJECTORY_OVERSHOOT_SAMPLES="${BC_TRAJECTORY_OVERSHOOT_SAMPLES:-48}"
BC_TRAJECTORY_OVERSHOOT_RATIO="${BC_TRAJECTORY_OVERSHOOT_RATIO:-0.25}"
BC_TRAJECTORY_ROLLOUT_STEPS="${BC_TRAJECTORY_ROLLOUT_STEPS:-120}"
VALIDATE_STEPS="${VALIDATE_STEPS:-240}"
VALIDATE_TARGET_INDICES="${VALIDATE_TARGET_INDICES:-1,5,6}"
VALIDATE_TRAJECTORY_LIBRARY="${VALIDATE_TRAJECTORY_LIBRARY:-true}"
VALIDATE_TRAJECTORY_MAX_RECORDS="${VALIDATE_TRAJECTORY_MAX_RECORDS:-0}"
LOG_DIR="${LOG_DIR:-/root/works/IsaacLab/logs/isaac_ur5_b_pose_curated_bc}"
DEVICE_ARG="${DEVICE_ARG:---headless}"

if [[ ! -f "${LIBRARY}" ]]; then
  echo "[train_isaac_curated_bc] Missing library: ${LIBRARY}" >&2
  echo "Build it first: ./build_curated_trajectory_library.sh trajectory_dataset/isaac_curation_labels.jsonl trajectory_dataset/curated_execution_library/latest 1" >&2
  exit 2
fi

echo "[train_isaac_curated_bc] library=${LIBRARY}"
echo "[train_isaac_curated_bc] trajectory_bc_epochs=${BC_TRAJECTORY_EPOCHS} repeat=${BC_TRAJECTORY_REPEAT} timesteps=${TIMESTEPS}"
echo "[train_isaac_curated_bc] interp_samples=${BC_TRAJECTORY_INTERP_SAMPLES} overshoot_samples=${BC_TRAJECTORY_OVERSHOOT_SAMPLES} overshoot_ratio=${BC_TRAJECTORY_OVERSHOOT_RATIO} rollout_steps=${BC_TRAJECTORY_ROLLOUT_STEPS}"
echo "[train_isaac_curated_bc] validate_target_indices=${VALIDATE_TARGET_INDICES}"

VALIDATE_TRAJECTORY_ARGS=()
if [[ "${VALIDATE_TRAJECTORY_LIBRARY}" == "true" || "${VALIDATE_TRAJECTORY_LIBRARY}" == "1" ]]; then
  VALIDATE_TRAJECTORY_ARGS+=(--validate-trajectory-library)
  VALIDATE_TRAJECTORY_ARGS+=(--validate-trajectory-max-records "${VALIDATE_TRAJECTORY_MAX_RECORDS}")
fi

./run_isaac_ur5_b_pose_rl_train.sh \
  ${DEVICE_ARG} \
  --num-envs "${NUM_ENVS}" \
  --timesteps "${TIMESTEPS}" \
  --n-steps "${N_STEPS}" \
  --seed "${SEED}" \
  --target-tomato-index "${TRAIN_TARGET_TOMATO_INDEX}" \
  --stem-spin-deg "${STEM_SPIN_DEG}" \
  --control-mode "${CONTROL_MODE}" \
  --pregrasp-distance "${PREGRASP_DISTANCE}" \
  --bc-trajectory-library "${LIBRARY}" \
  --bc-trajectory-epochs "${BC_TRAJECTORY_EPOCHS}" \
  --bc-trajectory-repeat "${BC_TRAJECTORY_REPEAT}" \
  --bc-trajectory-max-records "${BC_TRAJECTORY_MAX_RECORDS}" \
  --bc-trajectory-observation-mode "${BC_TRAJECTORY_OBSERVATION_MODE}" \
  --bc-trajectory-action-mode "${BC_TRAJECTORY_ACTION_MODE}" \
  --bc-trajectory-interp-samples "${BC_TRAJECTORY_INTERP_SAMPLES}" \
  --bc-trajectory-overshoot-samples "${BC_TRAJECTORY_OVERSHOOT_SAMPLES}" \
  --bc-trajectory-overshoot-ratio "${BC_TRAJECTORY_OVERSHOOT_RATIO}" \
  --bc-trajectory-rollout-steps "${BC_TRAJECTORY_ROLLOUT_STEPS}" \
  --validate-steps "${VALIDATE_STEPS}" \
  --validate-target-indices "${VALIDATE_TARGET_INDICES}" \
  "${VALIDATE_TRAJECTORY_ARGS[@]}" \
  --log-dir "${LOG_DIR}" \
  "$@"
