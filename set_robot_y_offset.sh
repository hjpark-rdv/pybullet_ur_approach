#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ./set_robot_y_offset.sh <meters>

Examples:
  ./set_robot_y_offset.sh 0.0
  ./set_robot_y_offset.sh 1.0

Notes:
  Positive offset moves base_link +Y in world.
  Crop/rail TFs remain fixed in world/floor.
  tomato_scene_node updates its base_link-relative collision and marker positions to match.
EOF
  exit 0
fi

offset="$1"
cd "${repo_dir}/ros2_ws"
./ros2_humble_py310.sh param set /mobile_base_tf_publisher robot_y_offset "${offset}"
./ros2_humble_py310.sh param set /tomato_scene_node robot_y_offset "${offset}"
