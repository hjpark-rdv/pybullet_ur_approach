#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${repo_dir}/ros2_ws"
dataset_path="${TRAJECTORY_LABEL_DATASET_PATH:-${repo_dir}/trajectory_dataset/labels.jsonl}"

cd "${workspace}"
source /opt/ros/humble/setup.bash
if [ -f "${workspace}/install/setup.bash" ]; then
  source "${workspace}/install/setup.bash"
fi

if ! timeout 3 "${workspace}/ros2_humble_py310.sh" node list 2>/dev/null | grep -qx "/tomato_scene_node"; then
  cat >&2 <<'EOF'
[labeler] /tomato_scene_node is not running yet.
[labeler] Capture needs the RViz/MoveIt scene, robot_state_publisher, and tool camera TF.
[labeler] Start this first in another terminal:
[labeler]   cd /root/pybullet_ur_approach
[labeler]   ./run_tomato_rviz.sh
EOF
fi

exec "${workspace}/ros2_humble_py310.sh" run tomato_moveit_teach trajectory_labeler_gui \
  --ros-args \
  -p trajectory_label_dataset_path:="${dataset_path}" \
  -p use_cartesian_grasp_approach:=true \
  -p cartesian_approach_mode:=top_view \
  -p cartesian_full_path_from_current:=false \
  -p joint_plan_goal_pose:=c_pre \
  -p cartesian_pregrasp_distance:=0.05 \
  -p cartesian_top_view_c_pre_distance:=0.02 \
  -p cartesian_top_view_reference_point:=tool_tip_link \
  -p plan_candidates_only:=true \
  -p harvest_camera_visible_only:=true \
  -p harvest_camera_visibility_timeout_sec:=5.0 \
  -p reset_harvested_tomatoes_on_start:=false \
  -p return_home_on_start:=false \
  -p disable_tomato_collision_for_rule_test:=false \
  "$@"
