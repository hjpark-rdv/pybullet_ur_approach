#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ISAACLAB_ROOT="${ISAACLAB_ROOT:-/root/works/IsaacLab}"
USD_PATH="${ISAAC_UR5_TOOL_USD:-/root/pybullet_ur_approach/isaac_b_pose/assets/rviz_ur5_tool/rviz_ur5_tool.usd}"

HEADLESS=0
for arg in "$@"; do
  if [[ "${arg}" == "--headless" ]]; then
    HEADLESS=1
    break
  fi
done

if [[ "${HEADLESS}" == "0" ]]; then
  export ISAAC_PYBULLET_IK_SUBPROCESS="${ISAAC_PYBULLET_IK_SUBPROCESS:-1}"
  if [[ -z "${DISPLAY:-}" ]]; then
    cat >&2 <<'WARN'
[run_isaac_ur5_b_pose_rl_smoke] WARNING: DISPLAY is empty.
  Isaac GUI needs a GPU-capable X/GL/Vulkan display. Use --headless for compute-only runs.
WARN
  elif command -v glxinfo >/dev/null 2>&1 && ! timeout 5s env DISPLAY="${DISPLAY}" glxinfo -B >/tmp/isaac_glx_preflight.log 2>&1; then
    cat >&2 <<WARN
[run_isaac_ur5_b_pose_rl_smoke] WARNING: DISPLAY=${DISPLAY} is not GLX/GPU usable.
  Isaac GUI may print errors such as:
    CUDA libs are present, but no suitable CUDA GPU was found
    Cannot setup ExternalDragDrop without a default window
  glxinfo failure:
$(sed -n '1,8p' /tmp/isaac_glx_preflight.log)

  The GLX preflight is capped at 5s so it cannot block Isaac startup.
  Headless RL still works. For GUI, run from a GPU-backed desktop/VirtualGL/TurboVNC/NICE DCV session,
  or fix the X server/GLX forwarding before launching Isaac.
WARN
  fi
fi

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
TERM=xterm ./isaaclab.sh -p /root/pybullet_ur_approach/isaac_b_pose/rl/smoke_ur5_b_pose_rl.py \
  --robot-usd-path "${USD_PATH}" \
  "$@"
