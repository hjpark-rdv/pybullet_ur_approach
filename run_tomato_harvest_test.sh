#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ros2_cmd="${repo_dir}/ros2_ws/ros2_humble_py310.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ./run_tomato_harvest_test.sh [side] [tomato_z_spin_deg] [max_tomatoes] [continue_on_failure] [taught_tomato_z_spin_deg] [extra ros args...]

Defaults:
  side=both
  tomato_z_spin_deg=0
  max_tomatoes=0
  continue_on_failure=true
  taught_tomato_z_spin_deg=-40

Examples:
  ./run_tomato_harvest_test.sh
  ./run_tomato_harvest_test.sh right
  ./run_tomato_harvest_test.sh left 20
  ./run_tomato_harvest_test.sh both 30 1 false
  ./run_tomato_harvest_test.sh both 0 1 false -40 -p target_tomato_index:=0

Notes:
  Keep RViz/MoveIt running once, for example with ./run_tomato_rviz.sh 0.
  This command updates the active tomato_scene_node to tomato_z_spin_deg before harvesting,
  so you can try different angles without restarting RViz.
  target_tomato_index selects the actual tomato_N_tf index and ignores side/start_rank/max_tomatoes.

Environment overrides:
  TOMATO_SIDE
  TOMATO_Z_SPIN_DEG
  MAX_TOMATOES
  CONTINUE_ON_FAILURE
  TAUGHT_TOMATO_Z_SPIN_DEG
  ROBOT_Y_OFFSET
  SCENE_Y_OFFSET
  TOMATO_RADIUS_SCALE
  GRIPPER_OPENING
EOF
  exit 0
fi

side="${1:-${TOMATO_SIDE:-both}}"
tomato_z_spin_deg="${2:-${TOMATO_Z_SPIN_DEG:-0}}"
max_tomatoes="${3:-${MAX_TOMATOES:-0}}"
continue_on_failure="${4:-${CONTINUE_ON_FAILURE:-true}}"
taught_tomato_z_spin_deg="${5:-${TAUGHT_TOMATO_Z_SPIN_DEG:--40}}"
robot_y_offset="${ROBOT_Y_OFFSET:-${SCENE_Y_OFFSET:-0.0}}"
tomato_radius_scale="${TOMATO_RADIUS_SCALE:-0.5}"
gripper_opening="${GRIPPER_OPENING:-0.0525}"

shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))

cd "${repo_dir}/ros2_ws"
exec "${ros2_cmd}" run tomato_moveit_teach moveit_harvest_sequence --ros-args \
  -p side:="${side}" \
  -p tomato_z_spin_deg:="${tomato_z_spin_deg}" \
  -p taught_tomato_z_spin_deg:="${taught_tomato_z_spin_deg}" \
  -p robot_y_offset:="${robot_y_offset}" \
  -p tomato_radius_scale:="${tomato_radius_scale}" \
  -p gripper_opening:="${gripper_opening}" \
  -p max_tomatoes:="${max_tomatoes}" \
  -p include_target_tomato:=true \
  -p continue_on_failure:="${continue_on_failure}" \
  "$@"
