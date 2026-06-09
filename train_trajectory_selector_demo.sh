#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${repo_dir}/ros2_ws"
diagnostics="${1:-${repo_dir}/condition_results/20260605_002032_tomato6_duration_best_plan_only/tomato6_duration_best_plan_only.jsonl}"
output_dir="${2:-${repo_dir}/condition_results/trajectory_selector_demo}"
if [[ "${diagnostics}" != /* ]]; then
  diagnostics="${repo_dir}/${diagnostics}"
fi
if [[ "${output_dir}" != /* ]]; then
  output_dir="${repo_dir}/${output_dir}"
fi

cd "${workspace}"
source /opt/ros/humble/setup.bash
if [ -f "${workspace}/install/setup.bash" ]; then
  source "${workspace}/install/setup.bash"
fi

exec "${workspace}/ros2_humble_py310.sh" run tomato_moveit_teach trajectory_selector demo \
  --diagnostics "${diagnostics}" \
  --output-dir "${output_dir}" \
  --metric trajectory_duration_sec \
  --good-fraction 0.25 \
  --bad-fraction 0.25
