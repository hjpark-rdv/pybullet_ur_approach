#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Isaac/URDF import prints many nonfatal startup warnings:
# - audio device warnings in containers
# - USD visual reference warnings from the converter's split asset files
# - PyBullet inertial warnings from fixed helper links used only by the IK helper
#
# Keep real failures and smoke summaries visible while hiding the noisy lines.
./run_isaac_ur5_b_pose_rl_smoke.sh "$@" 2>&1 \
  | rg -v \
    -e "Warning: in _ReportErrors" \
    -e "Unresolved reference prim path" \
    -e "introduced by @.*/rviz_ur5_tool_base\\.usd" \
    -e "^b3Warning\\[" \
    -e "^No inertial data for link" \
    -e "localinertiadiagonal" \
    -e "audio device is misconfigured" \
    -e "failed to retrieve the capabilities for device" \
    -e "failed to set the requested output" \
    -e "IOMMU is enabled" \
    -e "omni\\.isaac\\.dynamic_control is deprecated" \
    -e "pxr\\.Semantics is deprecated" \
    -e "Found duplicate of category 'Replicator'" \
    -e "Category 'Replicator' not accepted" \
    -e "No material configuration file" \
    -e "attribute viewportHandle not found" \
    -e "Unhandled attribute type VtArray" \
    -e "ManagerLiveVisualizer cannot be created" \
    -e "You are trying to run PPO on the GPU" \
    -e "model will train, but the GPU utilization" \
    -e "Disabling key-value database because another kit process is locking it" \
    -e "^mobile_base_link" \
    -e "^tool_camera_link" \
    -e "^tool_camera_depth_optical_frame" \
    -e "^tool_camera_color_optical_frame" \
    -e "^tool_rod_link" \
    -e "^tool_bend_motor_link" \
    -e "^tool_bent_rod_link" \
    -e "^tool_tip_link" \
    -e "^tool_gripper_spin_link" \
    -e "^tool_gripper_link" \
    -e "^grasp_tf"
