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
  ./run_tomato_rviz.sh random
  ./run_tomato_rviz.sh 30 -40 show_target_tomato_only:=true

Environment overrides:
  TOMATO_Z_SPIN_DEG            set to a number, or random/rand/랜덤
  TOMATO_Z_SPIN_BASE_DEG       base whole-vine angle used when TOMATO_Z_SPIN_DEG=random, default 0
  TOMATO_Z_SPIN_RANDOM_MIN     default 0
  TOMATO_Z_SPIN_RANDOM_MAX     default 360
  RANDOMIZE_INDIVIDUAL_STEM_SPIN
  INDIVIDUAL_STEM_SPIN_SEED
  INDIVIDUAL_STEM_SPIN_MIN_DEG
  INDIVIDUAL_STEM_SPIN_MAX_DEG
  TAUGHT_TOMATO_Z_SPIN_DEG
  ROBOT_Y_OFFSET
  SCENE_Y_OFFSET
  TOMATO_RADIUS_SCALE
  MOBILE_BASE_SIZE_X
  MOBILE_BASE_SIZE_Y
  MOBILE_BASE_SIZE_Z
  MOBILE_BASE_CENTER_Z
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
  INCLUDE_RAIL_PIPE_COLLISION
  RAIL_PIPE_LENGTH
  RAIL_PIPE_DIAMETER
  RAIL_PIPE_CENTER_SPACING
  RAIL_PIPE_CENTER_Z
  SHOW_VINE_ROW
  VINE_ROW_START_Y
  VINE_ROW_END_Y
  VINE_ROW_SPACING_Y
  ENABLE_TOOL_CAMERA
  TOOL_CAMERA_OFFSET_Z
  TOOL_CAMERA_WIDTH
  TOOL_CAMERA_HEIGHT
  TOOL_CAMERA_FPS
  TOOL_CAMERA_SYNTHETIC_DEPTH_M
  SHOW_TARGET_TOMATO_ONLY
EOF
  exit 0
fi

random_integer_seed() {
  local python_cmd
  python_cmd="$(command -v python3.10 || command -v python3)"
  "${python_cmd}" - <<'PY'
import random
print(random.randint(1, 2147483647))
PY
}

is_random_tomato_z_spin_request() {
  local requested="${1:-0}"
  case "${requested,,}" in
    random|rand|랜덤)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

raw_tomato_z_spin_deg="${1:-${TOMATO_Z_SPIN_DEG:-0}}"
individual_stem_spin_min_deg="${INDIVIDUAL_STEM_SPIN_MIN_DEG:-${TOMATO_Z_SPIN_RANDOM_MIN:-0}}"
individual_stem_spin_max_deg="${INDIVIDUAL_STEM_SPIN_MAX_DEG:-${TOMATO_Z_SPIN_RANDOM_MAX:-360}}"
if is_random_tomato_z_spin_request "${raw_tomato_z_spin_deg}"; then
  tomato_z_spin_deg="${TOMATO_Z_SPIN_BASE_DEG:-0}"
  randomize_individual_stem_spin="${RANDOMIZE_INDIVIDUAL_STEM_SPIN:-true}"
  individual_stem_spin_seed="${INDIVIDUAL_STEM_SPIN_SEED:-$(random_integer_seed)}"
  echo \
    "[tomato] randomizing each vine row around its main stem: base=${tomato_z_spin_deg}deg " \
    "seed=${individual_stem_spin_seed} range=${individual_stem_spin_min_deg}..${individual_stem_spin_max_deg}deg" >&2
else
  tomato_z_spin_deg="${raw_tomato_z_spin_deg}"
  randomize_individual_stem_spin="${RANDOMIZE_INDIVIDUAL_STEM_SPIN:-false}"
  individual_stem_spin_seed="${INDIVIDUAL_STEM_SPIN_SEED:-0}"
fi
taught_tomato_z_spin_deg="${2:-${TAUGHT_TOMATO_Z_SPIN_DEG:--40}}"
robot_y_offset="${ROBOT_Y_OFFSET:-${SCENE_Y_OFFSET:-0.0}}"
mobile_base_size_x="${MOBILE_BASE_SIZE_X:-0.60}"
mobile_base_size_y="${MOBILE_BASE_SIZE_Y:-1.00}"
mobile_base_size_z="${MOBILE_BASE_SIZE_Z:-0.10}"
mobile_base_center_z="${MOBILE_BASE_CENTER_Z:--0.05}"
include_ground_collision="${INCLUDE_GROUND_COLLISION:-true}"
include_ceiling_collision="${INCLUDE_CEILING_COLLISION:-false}"
ceiling_z="${CEILING_Z:-0.80}"
ceiling_thickness="${CEILING_THICKNESS:-0.040}"
ceiling_width="${CEILING_WIDTH:-1.60}"
ceiling_depth="${CEILING_DEPTH:-1.60}"
tomato_radius_scale="${TOMATO_RADIUS_SCALE:-0.5}"
gripper_opening="${GRIPPER_OPENING:-0.0525}"
include_rear_wall_collision="${INCLUDE_REAR_WALL_COLLISION:-false}"
rear_wall_distance="${REAR_WALL_DISTANCE:-0.10}"
rear_wall_thickness="${REAR_WALL_THICKNESS:-0.035}"
rear_wall_width="${REAR_WALL_WIDTH:-0.75}"
rear_wall_height="${REAR_WALL_HEIGHT:-1.10}"
include_robot_rear_wall_collision="${INCLUDE_ROBOT_REAR_WALL_COLLISION:-false}"
robot_rear_wall_x="${ROBOT_REAR_WALL_X:--0.50}"
robot_rear_wall_thickness="${ROBOT_REAR_WALL_THICKNESS:-0.040}"
robot_rear_wall_width="${ROBOT_REAR_WALL_WIDTH:-1.20}"
robot_rear_wall_height="${ROBOT_REAR_WALL_HEIGHT:-1.20}"
include_robot_front_wall_collision="${INCLUDE_ROBOT_FRONT_WALL_COLLISION:-false}"
robot_front_wall_x="${ROBOT_FRONT_WALL_X:-0.62}"
robot_front_wall_thickness="${ROBOT_FRONT_WALL_THICKNESS:-0.040}"
robot_front_wall_width="${ROBOT_FRONT_WALL_WIDTH:-1.20}"
robot_front_wall_height="${ROBOT_FRONT_WALL_HEIGHT:-1.20}"
include_robot_side_wall_collision="${INCLUDE_ROBOT_SIDE_WALL_COLLISION:-false}"
robot_side_wall_y="${ROBOT_SIDE_WALL_Y:-0.50}"
robot_side_wall_thickness="${ROBOT_SIDE_WALL_THICKNESS:-0.040}"
robot_side_wall_depth="${ROBOT_SIDE_WALL_DEPTH:-1.60}"
robot_side_wall_height="${ROBOT_SIDE_WALL_HEIGHT:-1.20}"
include_rail_pipe_collision="${INCLUDE_RAIL_PIPE_COLLISION:-true}"
rail_pipe_length="${RAIL_PIPE_LENGTH:-10.0}"
rail_pipe_diameter="${RAIL_PIPE_DIAMETER:-0.050}"
rail_pipe_center_spacing="${RAIL_PIPE_CENTER_SPACING:-0.55}"
rail_pipe_center_z="${RAIL_PIPE_CENTER_Z:--0.127}"
show_vine_row="${SHOW_VINE_ROW:-true}"
vine_row_start_y="${VINE_ROW_START_Y:-0.0}"
vine_row_end_y="${VINE_ROW_END_Y:-5.0}"
vine_row_spacing_y="${VINE_ROW_SPACING_Y:-0.5}"
enable_tool_camera="${ENABLE_TOOL_CAMERA:-true}"
tool_camera_offset_z="${TOOL_CAMERA_OFFSET_Z:-0.05}"
tool_camera_width="${TOOL_CAMERA_WIDTH:-640}"
tool_camera_height="${TOOL_CAMERA_HEIGHT:-480}"
tool_camera_fps="${TOOL_CAMERA_FPS:-15.0}"
tool_camera_horizontal_fov_deg="${TOOL_CAMERA_HORIZONTAL_FOV_DEG:-87.0}"
tool_camera_vertical_fov_deg="${TOOL_CAMERA_VERTICAL_FOV_DEG:-58.0}"
tool_camera_synthetic_depth_m="${TOOL_CAMERA_SYNTHETIC_DEPTH_M:-1.20}"
show_target_tomato_only="${SHOW_TARGET_TOMATO_ONLY:-false}"

shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))

cd "${repo_dir}/ros2_ws"
exec "${ros2_cmd}" launch tomato_moveit_teach teach.launch.py \
  use_rviz:=true \
  tomato_z_spin_deg:="${tomato_z_spin_deg}" \
  taught_tomato_z_spin_deg:="${taught_tomato_z_spin_deg}" \
  randomize_individual_stem_spin:="${randomize_individual_stem_spin}" \
  individual_stem_spin_seed:="${individual_stem_spin_seed}" \
  individual_stem_spin_min_deg:="${individual_stem_spin_min_deg}" \
  individual_stem_spin_max_deg:="${individual_stem_spin_max_deg}" \
  robot_y_offset:="${robot_y_offset}" \
  tomato_radius_scale:="${tomato_radius_scale}" \
  mobile_base_size_x:="${mobile_base_size_x}" \
  mobile_base_size_y:="${mobile_base_size_y}" \
  mobile_base_size_z:="${mobile_base_size_z}" \
  mobile_base_center_z:="${mobile_base_center_z}" \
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
  include_rail_pipe_collision:="${include_rail_pipe_collision}" \
  rail_pipe_length:="${rail_pipe_length}" \
  rail_pipe_diameter:="${rail_pipe_diameter}" \
  rail_pipe_center_spacing:="${rail_pipe_center_spacing}" \
  rail_pipe_center_z:="${rail_pipe_center_z}" \
  show_vine_row:="${show_vine_row}" \
  vine_row_start_y:="${vine_row_start_y}" \
  vine_row_end_y:="${vine_row_end_y}" \
  vine_row_spacing_y:="${vine_row_spacing_y}" \
  enable_tool_camera:="${enable_tool_camera}" \
  tool_camera_offset_z:="${tool_camera_offset_z}" \
  tool_camera_width:="${tool_camera_width}" \
  tool_camera_height:="${tool_camera_height}" \
  tool_camera_fps:="${tool_camera_fps}" \
  tool_camera_horizontal_fov_deg:="${tool_camera_horizontal_fov_deg}" \
  tool_camera_vertical_fov_deg:="${tool_camera_vertical_fov_deg}" \
  tool_camera_synthetic_depth_m:="${tool_camera_synthetic_depth_m}" \
  show_target_tomato_only:="${show_target_tomato_only}" \
  "$@"
