#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${repo_dir}/ros2_ws"

exec "${repo_dir}/ros2_ws/ros2_humble_py310.sh" run tomato_moveit_teach joint_control_gui "$@"
