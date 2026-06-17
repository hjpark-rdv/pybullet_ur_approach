#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ISAAC_PYTHON="${ISAAC_PYTHON:-/root/isaaclab_env/bin/python}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Usage:
  ./run_isaac_b_pose_demo.sh [options]

Examples:
  # GUI demo with a random main-vine rotation.
  ./run_isaac_b_pose_demo.sh

  # GUI inspection mode: keep the scene open after one pass.
  ./run_isaac_b_pose_demo.sh --stay-open

  # Continuous GUI inspection mode.
  ./run_isaac_b_pose_demo.sh --loop --stay-open

  # GUI demo with a fixed 180 degree stem rotation.
  ./run_isaac_b_pose_demo.sh --stem-spin-deg 180

  # Save the generated scene as USD.
  ./run_isaac_b_pose_demo.sh --headless --stem-spin-deg 0 --save-usd condition_results/isaac_b_pose_scene.usd

  # Fast headless smoke test.
  ./run_isaac_b_pose_demo.sh --headless --stem-spin-deg 0 --seconds-per-tomato 0.01 --hold-seconds 0.01

  # Hide the imported RViz UR5/tool visual if you only want geometry.
  ./run_isaac_b_pose_demo.sh --robot-model none

Notes:
  - This is a MoveIt-free Isaac demo.
  - It now imports the same UR5 + tomato tool URDF used by the RViz launch.
  - Tomato/vine visuals are generated from the RViz tomato_scene_node geometry.
  - The B-pose tool marker follows both B-pose position and orientation.
  - Full robot IK/control is still intentionally not included in this visual demo.
USAGE
  exit 0
fi

GENERATED_URDF="${ISAAC_RVIZ_ROBOT_URDF:-/tmp/pybullet_ur_approach_rviz_ur5_tool.urdf}"
NEEDS_URDF=1
PREV_ARG=""
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" || "${arg}" == "--rviz-robot-urdf" || "${arg}" == "--robot-model=none" ]]; then
    NEEDS_URDF=0
  fi
  if [[ "${PREV_ARG}" == "--robot-model" && "${arg}" == "none" ]]; then
    NEEDS_URDF=0
  fi
  PREV_ARG="${arg}"
done

if [[ "${NEEDS_URDF}" == "1" ]]; then
  /usr/bin/python3.10 isaac_b_pose/export_rviz_robot_urdf.py --output "${GENERATED_URDF}" >/dev/null
  set -- --rviz-robot-urdf "${GENERATED_URDF}" "$@"
fi

"${ISAAC_PYTHON}" isaac_b_pose/isaac_b_pose_demo.py "$@"
