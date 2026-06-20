#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/humble/setup.bash
if [[ -f "${repo_dir}/ros2_ws/install/setup.bash" ]]; then
  source "${repo_dir}/ros2_ws/install/setup.bash"
fi

if [[ -d /root/works/curobo ]]; then
  export PYTHONPATH="/root/works/curobo:${PYTHONPATH:-}"
fi

exec /usr/bin/python3.10 "${repo_dir}/scripts/curobo_b_pose_gui.py" \
  --repo-root "${repo_dir}"
