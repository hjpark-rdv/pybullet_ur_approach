#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

URDF_OUT="${ISAAC_RVIZ_ROBOT_URDF:-/tmp/pybullet_ur_approach_rviz_ur5_tool_rl.urdf}"
USD_OUT="${ISAAC_UR5_TOOL_USD:-/root/pybullet_ur_approach/isaac_b_pose/assets/rviz_ur5_tool/rviz_ur5_tool.usd}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/root/works/IsaacLab}"

mkdir -p "$(dirname "${USD_OUT}")"

/usr/bin/python3.10 isaac_b_pose/export_rviz_robot_urdf.py --output "${URDF_OUT}" >/dev/null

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
TERM=xterm ./isaaclab.sh -p scripts/tools/convert_urdf.py \
  "${URDF_OUT}" \
  "${USD_OUT}" \
  --fix-base \
  --joint-stiffness 600 \
  --joint-damping 40 \
  --headless

echo "[prepare_isaac_ur5_tool_asset] urdf=${URDF_OUT}"
echo "[prepare_isaac_ur5_tool_asset] usd=${USD_OUT}"
