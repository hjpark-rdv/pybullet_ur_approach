cd /root/pybullet_ur_approach
./run_tomato_harvest_fast.sh both 180 8 false -40 \
  -p target_tomato_index:=7 \
  -p sync_robot_workspace_box_on_start:=true \
  -p include_robot_workspace_box_collision:=true \
  -p robot_workspace_box_rear_x:=-0.50 \
  -p robot_workspace_box_front_x:=0.62 \
  -p robot_workspace_box_half_y:=0.50 \
  -p robot_workspace_box_ceiling_z:=0.80 \
  -p robot_workspace_box_wall_thickness:=0.040 \
  -p robot_workspace_box_height:=1.20 \
  -p best_trajectory_selection_metric:=duration \
  -p use_home_start_state_for_planning:=true \
  -p use_excellent_trajectory_early_exit:=false \
  -p plan_retries_per_grasp_candidate:=10 \
  -p planning_attempts:=1 \
  -p allowed_planning_time:=0.8 \
  -p move_group_action_timeout_sec:=6.0