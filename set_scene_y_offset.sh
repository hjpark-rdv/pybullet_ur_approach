#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ./set_scene_y_offset.sh <meters>

Examples:
  ./set_scene_y_offset.sh 0.0
  ./set_scene_y_offset.sh 1.0

Notes:
  Compatibility wrapper for ./set_robot_y_offset.sh.
  Positive offset moves base_link +Y in world.
  Harvested tomato IDs already stored in tomato_scene_node are preserved.
EOF
  exit 0
fi

offset="$1"
exec "${repo_dir}/set_robot_y_offset.sh" "${offset}"
