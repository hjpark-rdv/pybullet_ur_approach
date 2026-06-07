#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ros2_cmd="${repo_dir}/ros2_ws/ros2_humble_py310.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ./randomize_tomato_z_spin.sh [angle_deg|random]

Defaults:
  angle_deg=random

Examples:
  ./randomize_tomato_z_spin.sh
  ./randomize_tomato_z_spin.sh random
  ./randomize_tomato_z_spin.sh 180
  TOMATO_Z_SPIN_RANDOM_MIN=90 TOMATO_Z_SPIN_RANDOM_MAX=180 ./randomize_tomato_z_spin.sh

Notes:
  random rotates each vine row as one main-stem group.
  All tomatoes on the same row share the same main-stem spin angle.
  Numeric values keep the old behavior: one shared angle for every row.
  Updates the running /tomato_scene_node without restarting RViz.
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

requested="${1:-random}"
individual_stem_spin_min_deg="${INDIVIDUAL_STEM_SPIN_MIN_DEG:-${TOMATO_Z_SPIN_RANDOM_MIN:-0}}"
individual_stem_spin_max_deg="${INDIVIDUAL_STEM_SPIN_MAX_DEG:-${TOMATO_Z_SPIN_RANDOM_MAX:-360}}"
case "${requested,,}" in
  random|rand|랜덤)
    angle_deg="${TOMATO_Z_SPIN_BASE_DEG:-0}"
    randomize_individual_stem_spin=true
    individual_stem_spin_seed="${INDIVIDUAL_STEM_SPIN_SEED:-$(random_integer_seed)}"
    ;;
  *)
    angle_deg="${requested}"
    randomize_individual_stem_spin="${RANDOMIZE_INDIVIDUAL_STEM_SPIN:-false}"
    individual_stem_spin_seed="${INDIVIDUAL_STEM_SPIN_SEED:-0}"
    ;;
esac

echo \
  "[tomato] setting tomato_z_spin_deg=${angle_deg}deg, " \
  "individual_stem_spin=${randomize_individual_stem_spin} (per vine row), " \
  "seed=${individual_stem_spin_seed}, " \
  "range=${individual_stem_spin_min_deg}..${individual_stem_spin_max_deg}deg"
cd "${repo_dir}/ros2_ws"
"${ros2_cmd}" param set /tomato_scene_node tomato_z_spin_deg "${angle_deg}"
"${ros2_cmd}" param set /tomato_scene_node randomize_individual_stem_spin "${randomize_individual_stem_spin}"
"${ros2_cmd}" param set /tomato_scene_node individual_stem_spin_seed "${individual_stem_spin_seed}"
"${ros2_cmd}" param set /tomato_scene_node individual_stem_spin_min_deg "${individual_stem_spin_min_deg}"
"${ros2_cmd}" param set /tomato_scene_node individual_stem_spin_max_deg "${individual_stem_spin_max_deg}"
