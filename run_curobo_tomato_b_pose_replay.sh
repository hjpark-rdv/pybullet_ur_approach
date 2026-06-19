#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
target_tomato_index="${TARGET_TOMATO_INDEX:-${1:-0}}"
duration_sec="${DURATION_SEC:-${2:-4.0}}"
pregrasp_distance="${PREGRASP_DISTANCE:-${3:-0.05}}"
tomato_z_spin_deg="${TOMATO_Z_SPIN_DEG:-${4:-0.0}}"
taught_tomato_z_spin_deg="${TAUGHT_TOMATO_Z_SPIN_DEG:-${5:--40.0}}"

source /opt/ros/humble/setup.bash
if [[ -f "${repo_dir}/ros2_ws/install/setup.bash" ]]; then
  source "${repo_dir}/ros2_ws/install/setup.bash"
fi

exec /usr/bin/python3.10 "${repo_dir}/scripts/curobo_tomato0_b_pose_replay.py" \
  --repo-root "${repo_dir}" \
  --target-tomato-index "${target_tomato_index}" \
  --duration-sec "${duration_sec}" \
  --pregrasp-distance "${pregrasp_distance}" \
  --tomato-z-spin-deg "${tomato_z_spin_deg}" \
  --taught-tomato-z-spin-deg "${taught_tomato_z_spin_deg}"
