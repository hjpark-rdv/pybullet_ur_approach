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
  Updates the running /tomato_scene_node without restarting RViz.
EOF
  exit 0
fi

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

requested="${1:-random}"
case "${requested,,}" in
  random|rand|랜덤)
    angle_deg="$(random_tomato_z_spin_deg)"
    ;;
  *)
    angle_deg="${requested}"
    ;;
esac

echo "[tomato] setting tomato_z_spin_deg=${angle_deg}deg"
cd "${repo_dir}/ros2_ws"
"${ros2_cmd}" param set /tomato_scene_node tomato_z_spin_deg "${angle_deg}"
