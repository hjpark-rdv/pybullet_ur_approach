#!/usr/bin/env bash
set -eo pipefail

workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/humble/setup.bash
if [ -f "${workspace_dir}/install/setup.bash" ]; then
  source "${workspace_dir}/install/setup.bash"
fi

exec /usr/bin/python3.10 /opt/ros/humble/bin/ros2 "$@"
