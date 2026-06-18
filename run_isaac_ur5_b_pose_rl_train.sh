#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ISAACLAB_ROOT="${ISAACLAB_ROOT:-/root/works/IsaacLab}"
USD_PATH="${ISAAC_UR5_TOOL_USD:-/root/pybullet_ur_approach/isaac_b_pose/assets/rviz_ur5_tool/rviz_ur5_tool.usd}"

if [[ ! -f "${USD_PATH}" ]]; then
  ./prepare_isaac_ur5_tool_asset.sh
fi

# Isaac Lab's launcher intentionally prefers an active virtualenv.  That breaks
# here when the ROS/project venv is active because it does not own Isaac Sim's
# SimulationApp.  Force the wrapper to use IsaacLab's bundled Isaac Sim Python.
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PATH="${PATH//${VIRTUAL_ENV}\/bin:/}"
  PATH="${PATH//:${VIRTUAL_ENV}\/bin/}"
  PATH="${PATH//${VIRTUAL_ENV}\/bin/}"
fi
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  PATH="${PATH//${CONDA_PREFIX}\/bin:/}"
  PATH="${PATH//:${CONDA_PREFIX}\/bin/}"
  PATH="${PATH//${CONDA_PREFIX}\/bin/}"
fi
unset VIRTUAL_ENV
unset CONDA_PREFIX
unset CONDA_DEFAULT_ENV
unset PYTHONHOME

cd "${ISAACLAB_ROOT}"
TERM=xterm ./isaaclab.sh -p /root/pybullet_ur_approach/isaac_b_pose/rl/train_ur5_b_pose_ppo.py \
  --robot-usd-path "${USD_PATH}" \
  "$@"
