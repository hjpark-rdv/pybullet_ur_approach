#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ros2_cmd="${repo_dir}/ros2_ws/ros2_humble_py310.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  ./diagnose_tomato_grasp_pose.sh [tomato_frame] [preferred_approach_sign] [extra args...]

Defaults:
  tomato_frame=tomato_tf
  preferred_approach_sign=1

Examples:
  ./diagnose_tomato_grasp_pose.sh tomato_tf
  ./diagnose_tomato_grasp_pose.sh tomato_3_tf 1
  ./diagnose_tomato_grasp_pose.sh tomato_3_tf 1 --target-tolerance 0.003

Notes:
  This reads the current /joint_states and TF tree. If you only moved the RViz
  ghost goal without executing/updating joint_states, the report will still show
  the old robot pose.
EOF
  exit 0
fi

tomato_frame="${1:-tomato_tf}"
preferred_approach_sign="${2:-1}"

shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))

cd "${repo_dir}/ros2_ws"
exec "${ros2_cmd}" run tomato_moveit_teach grasp_pose_diagnostics \
  --tomato-frame "${tomato_frame}" \
  --preferred-approach-sign "${preferred_approach_sign}" \
  "$@"
