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

  # GUI demo with a fixed 180 degree stem rotation.
  ./run_isaac_b_pose_demo.sh --stem-spin-deg 180

  # Fast headless smoke test.
  ./run_isaac_b_pose_demo.sh --headless --stem-spin-deg 0 --seconds-per-tomato 0.01 --hold-seconds 0.01

Notes:
  - This is a MoveIt-free Isaac demo.
  - It visualizes the tomato vine, 8 tomatoes, B-pose targets, and a gripper proxy.
  - Full robot IK/control is intentionally not included yet.
USAGE
  exit 0
fi

"${ISAAC_PYTHON}" isaac_b_pose/isaac_b_pose_demo.py "$@"

