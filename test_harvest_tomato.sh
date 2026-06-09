# cd /root/pybullet_ur_approach
# ./run_tomato_harvest_fast.sh both 0 8 false -40 \
#   # -p target_tomato_index:=7 \
#   -p sync_robot_workspace_box_on_start:=true \
#   -p include_robot_workspace_box_collision:=true \
#   -p robot_workspace_box_rear_x:=-0.50 \
#   -p robot_workspace_box_front_x:=0.62 \
#   -p robot_workspace_box_half_y:=0.50 \
#   -p robot_workspace_box_ceiling_z:=0.80 \
#   -p robot_workspace_box_wall_thickness:=0.040 \
#   -p robot_workspace_box_height:=1.20 \
#   -p best_trajectory_selection_metric:=duration \
#   -p use_home_start_state_for_planning:=true \
#   -p use_excellent_trajectory_early_exit:=false \
#   -p plan_retries_per_grasp_candidate:=10 \
#   -p planning_attempts:=1 \
#   -p allowed_planning_time:=0.8 \
#   -p move_group_action_timeout_sec:=6.0 \
#   -p planning_pipeline_id:=pilz_industrial_motion_planner \
#   -p planner_id:=PTP \
#   -p use_start_relative_pose_joint_constraints:=false


# cd /root/pybullet_ur_approach

# ./run_tomato_harvest_fast.sh both 0 1 false -40 \
#   -p use_cartesian_grasp_approach:=true \
#   -p cartesian_approach_mode:=top_view \
#   -p cartesian_full_path_from_current:=true \
#   -p cartesian_top_view_lane_distance:=0.12 \
#   -p cartesian_pregrasp_distance:=0.09 \
#   -p cartesian_fraction_threshold:=0.95 \
#   -p cartesian_max_step:=0.005 \
#   -p cartesian_top_view_reference_point:=tool_tip_link \
#   -p target_tomato_index:=0 \
#   -p cartesian_slow_b_to_c:=true \
#   -p cartesian_b_to_c_step_duration_sec:=0.78


# cd /root/pybullet_ur_approach

# ./run_tomato_harvest_fast.sh both 90 8 true -40 \
#   -p target_tomato_index:=3 \
#   -p use_cartesian_grasp_approach:=true \
#   -p planner_selects_gripper_spin:=false \
#   -p cartesian_approach_mode:=top_view \
#   -p cartesian_full_path_from_current:=true \
#   -p cartesian_pregrasp_distance:=0.09 \
#   -p cartesian_top_view_reference_point:=tool_tip_link \
#   -p cartesian_stop_at_c_pre:=false \
#   -p cartesian_fraction_threshold:=0.95 \
#   -p cartesian_max_step:=0.005 \
#   -p cartesian_slow_b_to_c:=false \
#   -p cartesian_b_to_c_step_duration_sec:=0.30 \
#   -p use_excellent_trajectory_early_exit:=false \
#   -p stop_after_grasp_pose:=true \
#   -p grasp_twist_segment_duration_sec:=0.35 \
#   -p grasp_twist_steps_per_segment:=12 \
#   -p min_grasp_gripper_spin_deg:=-90.0\
#   -p max_grasp_gripper_spin_deg:=90.0\
#   -p min_gripper_spin_deg:=-180.0\
#   -p max_gripper_spin_deg:=180.0\
#   -p grasp_gripper_spin_limit_tolerance_deg:=30.0\
#   -p grasp_gripper_spin_final_tolerance_deg:=30.0

# -p target_tomato_index:=3 \
cd /root/pybullet_ur_approach

RANK=1
GRIPPER_X_SIGN="${GRIPPER_X_SIGN:-0.0}"
USE_GRIPPER_SPIN_SEARCH="${USE_GRIPPER_SPIN_SEARCH:-false}"
PLANNER_SELECTS_GRIPPER_SPIN="${PLANNER_SELECTS_GRIPPER_SPIN:-false}"
RETURN_HOME_BEFORE_EACH_TARGET="${RETURN_HOME_BEFORE_EACH_TARGET:-false}"
HARVEST_CAMERA_VISIBLE_ONLY="${HARVEST_CAMERA_VISIBLE_ONLY:-true}"
TOMATO_Z_SPIN_DEG="${TOMATO_Z_SPIN_DEG:-current}"
PREPLAN_VISIBLE_HARVEST_TRAJECTORIES="${PREPLAN_VISIBLE_HARVEST_TRAJECTORIES:-false}"
PREPLAN_EXECUTE_PARTIAL_SUCCESS="${PREPLAN_EXECUTE_PARTIAL_SUCCESS:-true}"
TOMATO_COLLISION_RADIUS_SCALE="${TOMATO_COLLISION_RADIUS_SCALE:-1.25}"
FINAL_GRASP_TOMATO_COLLISION_RADIUS_SCALE="${FINAL_GRASP_TOMATO_COLLISION_RADIUS_SCALE:-1.0}"
if [ "$PLANNER_SELECTS_GRIPPER_SPIN" = "auto" ]; then
  PLANNER_SELECTS_GRIPPER_SPIN=false
fi

./run_tomato_harvest_fast.sh both "$TOMATO_Z_SPIN_DEG" 8 true -40 \
  -p use_cartesian_grasp_approach:=true \
  -p planner_selects_gripper_spin:=$PLANNER_SELECTS_GRIPPER_SPIN \
  -p cartesian_approach_mode:=top_view \
  -p cartesian_full_path_from_current:=true \
  -p cartesian_pregrasp_distance:=0.05 \
  -p cartesian_top_view_reference_point:=tool_tip_link \
  -p cartesian_stop_at_c_pre:=false \
  -p cartesian_fraction_threshold:=0.95 \
  -p cartesian_max_step:=0.005 \
  -p cartesian_slow_b_to_c:=false \
  -p cartesian_b_to_c_step_duration_sec:=0.30 \
  -p harvest_camera_visible_only:=$HARVEST_CAMERA_VISIBLE_ONLY \
  -p preplan_visible_harvest_trajectories:=$PREPLAN_VISIBLE_HARVEST_TRAJECTORIES \
  -p preplan_execute_partial_success:=$PREPLAN_EXECUTE_PARTIAL_SUCCESS \
  -p include_target_tomato_collision:=true \
  -p tomato_collision_radius_scale:=$TOMATO_COLLISION_RADIUS_SCALE \
  -p final_grasp_tomato_collision_radius_scale:=$FINAL_GRASP_TOMATO_COLLISION_RADIUS_SCALE \
  -p disable_tomato_collision_for_rule_test:=false \
  -p clear_target_tomato_collision:=false \
  -p allow_target_tomato_touch:=false \
  -p use_excellent_trajectory_early_exit:=false \
  -p use_gripper_spin_search:=$USE_GRIPPER_SPIN_SEARCH \
  -p right_gripper_spin_deg:=0.0 \
  -p left_gripper_spin_deg:=0.0 \
  -p best_trajectory_selection_metric:=duration \
  -p stop_after_grasp_pose:=false \
  -p min_grasp_gripper_spin_deg:=-90.0 \
  -p max_grasp_gripper_spin_deg:=90.0 \
  -p min_gripper_spin_deg:=-180.0 \
  -p max_gripper_spin_deg:=180.0 \
  -p grasp_gripper_spin_limit_tolerance_deg:=0.0 \
  -p grasp_gripper_spin_final_tolerance_deg:=0.0 \
  -p limit_wrist_2_from_start:=false \
  -p return_home_before_each_target:=$RETURN_HOME_BEFORE_EACH_TARGET \
  -p force_gripper_x_sign:=$GRIPPER_X_SIGN \
  -p force_valid_candidate_rank:=$RANK
