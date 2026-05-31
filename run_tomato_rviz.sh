#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ros2_cmd="${repo_dir}/ros2_ws/ros2_humble_py310.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ./run_tomato_rviz.sh [tomato_z_spin_deg] [taught_tomato_z_spin_deg] [extra launch args...]

Defaults:
  tomato_z_spin_deg=0
  taught_tomato_z_spin_deg=-40

Examples:
  ./run_tomato_rviz.sh
  ./run_tomato_rviz.sh 10
  ./run_tomato_rviz.sh 30 -40 show_target_tomato_only:=true

Environment overrides:
  TOMATO_Z_SPIN_DEG
  TAUGHT_TOMATO_Z_SPIN_DEG
  INCLUDE_GROUND_COLLISION
  SHOW_TARGET_TOMATO_ONLY
EOF
  exit 0
fi

tomato_z_spin_deg="${1:-${TOMATO_Z_SPIN_DEG:-0}}"
taught_tomato_z_spin_deg="${2:-${TAUGHT_TOMATO_Z_SPIN_DEG:--40}}"
include_ground_collision="${INCLUDE_GROUND_COLLISION:-true}"
show_target_tomato_only="${SHOW_TARGET_TOMATO_ONLY:-false}"

shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))

cd "${repo_dir}/ros2_ws"
exec "${ros2_cmd}" launch tomato_moveit_teach teach.launch.py \
  use_rviz:=true \
  tomato_z_spin_deg:="${tomato_z_spin_deg}" \
  taught_tomato_z_spin_deg:="${taught_tomato_z_spin_deg}" \
  include_ground_collision:="${include_ground_collision}" \
  show_target_tomato_only:="${show_target_tomato_only}" \
  "$@"
