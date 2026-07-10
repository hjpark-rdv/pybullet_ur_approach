#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ws_dir="${repo_dir}/ros2_ws"
third_party_dir="${repo_dir}/.third_party"
rbpodo_sdk_dir="${third_party_dir}/rbpodo"
rbpodo_prefix="${repo_dir}/.local/rbpodo"

source /opt/ros/humble/setup.bash

git -C "${repo_dir}" submodule update --init --recursive

mkdir -p "${third_party_dir}" "${rbpodo_prefix}"
if [[ ! -d "${rbpodo_sdk_dir}/.git" ]]; then
  git clone https://github.com/RainbowRobotics/rbpodo.git "${rbpodo_sdk_dir}"
fi

cmake \
  -S "${rbpodo_sdk_dir}" \
  -B "${rbpodo_sdk_dir}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${rbpodo_prefix}"
cmake --build "${rbpodo_sdk_dir}/build" --parallel "$(nproc)"
cmake --install "${rbpodo_sdk_dir}/build"

export CMAKE_PREFIX_PATH="${rbpodo_prefix}:${CMAKE_PREFIX_PATH:-}"
cd "${ws_dir}"
colcon build \
  --symlink-install \
  --packages-select \
    rbpodo_msgs \
    rbpodo_description \
    rbpodo_hardware \
    rbpodo_bringup \
    rbpodo_moveit_config \
  --cmake-args -DCMAKE_BUILD_TYPE=Release

echo
echo "RB5 MoveIt setup complete."
echo "Run: DISPLAY=:0 ${repo_dir}/run_rbpodo_rb5_moveit.sh"
