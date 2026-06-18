#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ISAACLAB_ROOT="${ISAACLAB_ROOT:-/root/works/IsaacLab}"
USD_PATH="${ISAAC_UR5_TOOL_USD:-/root/pybullet_ur_approach/isaac_b_pose/assets/rviz_ur5_tool/rviz_ur5_tool.usd}"

if [[ ! -f "${USD_PATH}" ]]; then
  ./prepare_isaac_ur5_tool_asset.sh
fi

cd "${ISAACLAB_ROOT}"
TERM=xterm ./isaaclab.sh -p /root/pybullet_ur_approach/isaac_b_pose/rl/train_ur5_b_pose_ppo.py \
  --robot-usd-path "${USD_PATH}" \
  "$@"
