#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ws_dir="${repo_dir}/ros2_ws"

source /opt/ros/humble/setup.bash
source "${ws_dir}/install/setup.bash"

# ROS Humble in this image is built for Python 3.10. Keep both ros2 and
# controller spawners on that interpreter; the system default is Python 3.11.
export DISPLAY="${DISPLAY:-:0}"

 /usr/bin/python3.10 /opt/ros/humble/bin/ros2 launch \
  rbpodo_moveit_config moveit.launch.py \
  model_id:=rb5_850e \
  use_fake_hardware:=true \
  fake_sensor_commands:=true \
  cb_simulation:=Simulation &
launch_pid=$!

cleanup() {
  kill "${launch_pid}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 30); do
  if /usr/bin/python3.10 /opt/ros/humble/bin/ros2 service list 2>/dev/null | grep -q '^/controller_manager/list_controllers'; then
    break
  fi
  sleep 1
done

/usr/bin/python3.10 /opt/ros/humble/lib/controller_manager/spawner \
  joint_state_broadcaster \
  --controller-manager-timeout 30 \
  --controller-manager /controller_manager
/usr/bin/python3.10 /opt/ros/humble/lib/controller_manager/spawner \
  joint_trajectory_controller \
  --controller-manager-timeout 30 \
  --controller-manager /controller_manager

wait "${launch_pid}"
