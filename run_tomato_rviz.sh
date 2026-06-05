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
  TOMATO_RADIUS_SCALE
  INCLUDE_GROUND_COLLISION
  INCLUDE_CEILING_COLLISION
  CEILING_Z
  CEILING_THICKNESS
  CEILING_WIDTH
  CEILING_DEPTH
  GRIPPER_OPENING
  INCLUDE_REAR_WALL_COLLISION
  REAR_WALL_DISTANCE
  REAR_WALL_THICKNESS
  REAR_WALL_WIDTH
  REAR_WALL_HEIGHT
  INCLUDE_ROBOT_REAR_WALL_COLLISION
  ROBOT_REAR_WALL_X
  ROBOT_REAR_WALL_THICKNESS
  ROBOT_REAR_WALL_WIDTH
  ROBOT_REAR_WALL_HEIGHT
  INCLUDE_ROBOT_FRONT_WALL_COLLISION
  ROBOT_FRONT_WALL_X
  ROBOT_FRONT_WALL_THICKNESS
  ROBOT_FRONT_WALL_WIDTH
  ROBOT_FRONT_WALL_HEIGHT
  INCLUDE_ROBOT_SIDE_WALL_COLLISION
  ROBOT_SIDE_WALL_Y
  ROBOT_SIDE_WALL_THICKNESS
  ROBOT_SIDE_WALL_DEPTH
  ROBOT_SIDE_WALL_HEIGHT
  SHOW_TARGET_TOMATO_ONLY
EOF
  exit 0
fi

tomato_z_spin_deg="${1:-${TOMATO_Z_SPIN_DEG:-0}}"
taught_tomato_z_spin_deg="${2:-${TAUGHT_TOMATO_Z_SPIN_DEG:--40}}"
include_ground_collision="${INCLUDE_GROUND_COLLISION:-true}"
include_ceiling_collision="${INCLUDE_CEILING_COLLISION:-true}"
ceiling_z="${CEILING_Z:-0.80}"
ceiling_thickness="${CEILING_THICKNESS:-0.040}"
ceiling_width="${CEILING_WIDTH:-1.60}"
ceiling_depth="${CEILING_DEPTH:-1.60}"
tomato_radius_scale="${TOMATO_RADIUS_SCALE:-0.5}"
gripper_opening="${GRIPPER_OPENING:-0.0525}"
include_rear_wall_collision="${INCLUDE_REAR_WALL_COLLISION:-true}"
rear_wall_distance="${REAR_WALL_DISTANCE:-0.10}"
rear_wall_thickness="${REAR_WALL_THICKNESS:-0.035}"
rear_wall_width="${REAR_WALL_WIDTH:-0.75}"
rear_wall_height="${REAR_WALL_HEIGHT:-1.10}"
include_robot_rear_wall_collision="${INCLUDE_ROBOT_REAR_WALL_COLLISION:-true}"
robot_rear_wall_x="${ROBOT_REAR_WALL_X:--0.50}"
robot_rear_wall_thickness="${ROBOT_REAR_WALL_THICKNESS:-0.040}"
robot_rear_wall_width="${ROBOT_REAR_WALL_WIDTH:-1.20}"
robot_rear_wall_height="${ROBOT_REAR_WALL_HEIGHT:-1.20}"
include_robot_front_wall_collision="${INCLUDE_ROBOT_FRONT_WALL_COLLISION:-false}"
robot_front_wall_x="${ROBOT_FRONT_WALL_X:-0.62}"
robot_front_wall_thickness="${ROBOT_FRONT_WALL_THICKNESS:-0.040}"
robot_front_wall_width="${ROBOT_FRONT_WALL_WIDTH:-1.20}"
robot_front_wall_height="${ROBOT_FRONT_WALL_HEIGHT:-1.20}"
include_robot_side_wall_collision="${INCLUDE_ROBOT_SIDE_WALL_COLLISION:-true}"
robot_side_wall_y="${ROBOT_SIDE_WALL_Y:-0.50}"
robot_side_wall_thickness="${ROBOT_SIDE_WALL_THICKNESS:-0.040}"
robot_side_wall_depth="${ROBOT_SIDE_WALL_DEPTH:-1.60}"
robot_side_wall_height="${ROBOT_SIDE_WALL_HEIGHT:-1.20}"
show_target_tomato_only="${SHOW_TARGET_TOMATO_ONLY:-false}"

shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))

cd "${repo_dir}/ros2_ws"
exec "${ros2_cmd}" launch tomato_moveit_teach teach.launch.py \
  use_rviz:=true \
  tomato_z_spin_deg:="${tomato_z_spin_deg}" \
  taught_tomato_z_spin_deg:="${taught_tomato_z_spin_deg}" \
  tomato_radius_scale:="${tomato_radius_scale}" \
  include_ground_collision:="${include_ground_collision}" \
  include_ceiling_collision:="${include_ceiling_collision}" \
  ceiling_z:="${ceiling_z}" \
  ceiling_thickness:="${ceiling_thickness}" \
  ceiling_width:="${ceiling_width}" \
  ceiling_depth:="${ceiling_depth}" \
  gripper_opening:="${gripper_opening}" \
  include_rear_wall_collision:="${include_rear_wall_collision}" \
  rear_wall_distance:="${rear_wall_distance}" \
  rear_wall_thickness:="${rear_wall_thickness}" \
  rear_wall_width:="${rear_wall_width}" \
  rear_wall_height:="${rear_wall_height}" \
  include_robot_rear_wall_collision:="${include_robot_rear_wall_collision}" \
  robot_rear_wall_x:="${robot_rear_wall_x}" \
  robot_rear_wall_thickness:="${robot_rear_wall_thickness}" \
  robot_rear_wall_width:="${robot_rear_wall_width}" \
  robot_rear_wall_height:="${robot_rear_wall_height}" \
  include_robot_front_wall_collision:="${include_robot_front_wall_collision}" \
  robot_front_wall_x:="${robot_front_wall_x}" \
  robot_front_wall_thickness:="${robot_front_wall_thickness}" \
  robot_front_wall_width:="${robot_front_wall_width}" \
  robot_front_wall_height:="${robot_front_wall_height}" \
  include_robot_side_wall_collision:="${include_robot_side_wall_collision}" \
  robot_side_wall_y:="${robot_side_wall_y}" \
  robot_side_wall_thickness:="${robot_side_wall_thickness}" \
  robot_side_wall_depth:="${robot_side_wall_depth}" \
  robot_side_wall_height:="${robot_side_wall_height}" \
  show_target_tomato_only:="${show_target_tomato_only}" \
  "$@"
