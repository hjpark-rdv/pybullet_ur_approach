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
  ./run_tomato_harvest_test.sh both random
  ./run_tomato_harvest_test.sh both 30 1 false
  ./run_tomato_harvest_test.sh both 0 1 false -40 -p target_tomato_index:=0

Notes:
  Keep RViz/MoveIt running once, for example with ./run_tomato_rviz.sh 0.
  This command updates the active tomato_scene_node to tomato_z_spin_deg before harvesting,
  so you can try different angles without restarting RViz.
  target_tomato_index selects the actual tomato_N_tf index and ignores side/start_rank/max_tomatoes.
  If ROBOT_Y_OFFSET is not set, the script reuses the active /mobile_base_tf_publisher
  robot_y_offset parameter when available, so set_robot_y_offset.sh carries into harvest tests.

Environment overrides:
  TOMATO_SIDE
  TOMATO_Z_SPIN_DEG            set to a number, or random/rand/랜덤
  TOMATO_Z_SPIN_RANDOM_MIN     default 0
  TOMATO_Z_SPIN_RANDOM_MAX     default 360
  MAX_TOMATOES
  CONTINUE_ON_FAILURE
  TAUGHT_TOMATO_Z_SPIN_DEG
  ROBOT_Y_OFFSET
  SCENE_Y_OFFSET
  TOMATO_RADIUS_SCALE
  GRIPPER_OPENING
  SHOW_VINE_ROW
  USE_NEAREST_VINE_ROW_FOR_HARVEST
  VINE_ROW_START_Y
  VINE_ROW_END_Y
  VINE_ROW_SPACING_Y
  HARVEST_CAMERA_VISIBLE_ONLY
  HARVEST_CAMERA_HORIZONTAL_FOV_DEG
  HARVEST_CAMERA_VERTICAL_FOV_DEG
  RESET_HARVESTED_TOMATOES_ON_START
EOF
  exit 0
fi

side="${1:-${TOMATO_SIDE:-both}}"

random_tomato_z_spin_deg() {
  local min="${TOMATO_Z_SPIN_RANDOM_MIN:-0}"
  local max="${TOMATO_Z_SPIN_RANDOM_MAX:-360}"
  local python_cmd
  python_cmd="$(command -v python3.10 || command -v python3)"
  "${python_cmd}" - "${min}" "${max}" <<'PY'
import random
import sys

lower = float(sys.argv[1])
upper = float(sys.argv[2])
if upper < lower:
    lower, upper = upper, lower
print(f"{random.uniform(lower, upper):.3f}")
PY
}

resolve_tomato_z_spin_deg() {
  local requested="${1:-0}"
  case "${requested,,}" in
    random|rand|랜덤)
      random_tomato_z_spin_deg
      ;;
    *)
      printf '%s\n' "${requested}"
      ;;
  esac
}

raw_tomato_z_spin_deg="${2:-${TOMATO_Z_SPIN_DEG:-0}}"
tomato_z_spin_deg="$(resolve_tomato_z_spin_deg "${raw_tomato_z_spin_deg}")"
if [[ "${raw_tomato_z_spin_deg}" != "${tomato_z_spin_deg}" ]]; then
  echo "[tomato] random tomato_z_spin_deg=${tomato_z_spin_deg}deg" >&2
fi
max_tomatoes="${3:-${MAX_TOMATOES:-0}}"
continue_on_failure="${4:-${CONTINUE_ON_FAILURE:-true}}"
taught_tomato_z_spin_deg="${5:-${TAUGHT_TOMATO_Z_SPIN_DEG:--40}}"
if [[ -n "${ROBOT_Y_OFFSET:-}" ]]; then
  robot_y_offset="${ROBOT_Y_OFFSET}"
elif [[ -n "${SCENE_Y_OFFSET:-}" ]]; then
  robot_y_offset="${SCENE_Y_OFFSET}"
else
  robot_y_offset="$(
    "${ros2_cmd}" param get /mobile_base_tf_publisher robot_y_offset 2>/dev/null \
      | awk '/Double value is:/ {print $4; found=1} END {if (!found) exit 1}' \
      || true
  )"
  robot_y_offset="${robot_y_offset:-0.0}"
fi
tomato_radius_scale="${TOMATO_RADIUS_SCALE:-0.5}"
gripper_opening="${GRIPPER_OPENING:-0.0525}"
show_vine_row="${SHOW_VINE_ROW:-true}"
use_nearest_vine_row_for_harvest="${USE_NEAREST_VINE_ROW_FOR_HARVEST:-true}"
vine_row_start_y="${VINE_ROW_START_Y:-0.0}"
vine_row_end_y="${VINE_ROW_END_Y:-5.0}"
vine_row_spacing_y="${VINE_ROW_SPACING_Y:-0.5}"
harvest_camera_visible_only="${HARVEST_CAMERA_VISIBLE_ONLY:-false}"
harvest_camera_horizontal_fov_deg="${HARVEST_CAMERA_HORIZONTAL_FOV_DEG:-87.0}"
harvest_camera_vertical_fov_deg="${HARVEST_CAMERA_VERTICAL_FOV_DEG:-58.0}"
reset_harvested_tomatoes_on_start="${RESET_HARVESTED_TOMATOES_ON_START:-false}"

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
  -p show_vine_row:="${show_vine_row}" \
  -p use_nearest_vine_row_for_harvest:="${use_nearest_vine_row_for_harvest}" \
  -p vine_row_start_y:="${vine_row_start_y}" \
  -p vine_row_end_y:="${vine_row_end_y}" \
  -p vine_row_spacing_y:="${vine_row_spacing_y}" \
  -p harvest_camera_visible_only:="${harvest_camera_visible_only}" \
  -p harvest_camera_horizontal_fov_deg:="${harvest_camera_horizontal_fov_deg}" \
  -p harvest_camera_vertical_fov_deg:="${harvest_camera_vertical_fov_deg}" \
  -p reset_harvested_tomatoes_on_start:="${reset_harvested_tomatoes_on_start}" \
  -p max_tomatoes:="${max_tomatoes}" \
  -p include_target_tomato:=true \
  -p continue_on_failure:="${continue_on_failure}" \
  "$@"
