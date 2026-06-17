#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

side="${1:-${TOMATO_SIDE:-both}}"
tomato_z_spin_deg="${2:-${TOMATO_Z_SPIN_DEG:-current}}"
max_tomatoes="${3:-${MAX_TOMATOES:-1}}"
continue_on_failure="${4:-${CONTINUE_ON_FAILURE:-true}}"
taught_tomato_z_spin_deg="${5:-${TAUGHT_TOMATO_Z_SPIN_DEG:--40}}"
label_glob="${RETRIEVED_TRAJECTORY_LABEL_GLOB:-${repo_dir}/trajectory_dataset/capture_labels/*.jsonl}"
diagnostics_path="${GRASP_DIAGNOSTICS_OUTPUT_PATH:-${repo_dir}/condition_results/$(date +%Y%m%d_%H%M%S)_retrieved_trajectory_harvest.jsonl}"

shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))

cat >&2 <<EOF
[retrieved-harvest] side=${side} tomato_z_spin_deg=${tomato_z_spin_deg} max_tomatoes=${max_tomatoes}
[retrieved-harvest] A->B: retrieve nearest saved good trajectory, warp endpoints with compute_ik, then validate
[retrieved-harvest] B->C: Cartesian approach, collision radius scale=1.0
[retrieved-harvest] target tomato collision: disabled/removed before planning
[retrieved-harvest] labels=${label_glob}
[retrieved-harvest] diagnostics=${diagnostics_path}
EOF

exec "${repo_dir}/run_tomato_harvest_fast.sh" \
  "${side}" \
  "${tomato_z_spin_deg}" \
  "${max_tomatoes}" \
  "${continue_on_failure}" \
  "${taught_tomato_z_spin_deg}" \
  -p use_cartesian_grasp_approach:=true \
  -p cartesian_approach_mode:=top_view \
  -p cartesian_full_path_from_current:=false \
  -p joint_plan_goal_pose:=b \
  -p cartesian_pregrasp_distance:=0.05 \
  -p cartesian_top_view_a_z_fraction:=0.80 \
  -p cartesian_top_view_reference_point:=tool_tip_link \
  -p cartesian_stop_at_c_pre:=false \
  -p cartesian_fraction_threshold:=0.95 \
  -p cartesian_max_step:=0.005 \
  -p cartesian_avoid_collisions:=true \
  -p cartesian_slow_b_to_c:=false \
  -p cartesian_b_to_c_step_duration_sec:=0.30 \
  -p cartesian_fallback_to_joint_grasp:=true \
  -p use_retrieved_trajectory_generator:=true \
  -p retrieved_trajectory_label_glob:="${label_glob}" \
  -p retrieved_trajectory_label:=good \
  -p retrieved_trajectory_top_k:=8 \
  -p retrieved_trajectory_max_distance:=1.25 \
  -p retrieved_trajectory_use_first_valid:=true \
  -p retrieved_trajectory_validate_goal_pose:=true \
  -p retrieved_trajectory_warp_to_current_goal:=true \
  -p retrieved_trajectory_ik_timeout_sec:=0.25 \
  -p retrieved_trajectory_avoid_collisions:=true \
  -p retrieved_trajectory_max_start_warp_deg:=120.0 \
  -p retrieved_trajectory_max_goal_warp_deg:=45.0 \
  -p select_best_trajectory_candidate:=true \
  -p use_excellent_trajectory_early_exit:=false \
  -p use_gripper_spin_search:=false \
  -p planner_selects_gripper_spin:=true \
  -p plan_retries_per_grasp_candidate:=1 \
  -p min_grasp_gripper_spin_deg:=-90.0 \
  -p max_grasp_gripper_spin_deg:=90.0 \
  -p min_gripper_spin_deg:=-180.0 \
  -p max_gripper_spin_deg:=180.0 \
  -p grasp_gripper_spin_limit_tolerance_deg:=0.0 \
  -p grasp_gripper_spin_final_tolerance_deg:=0.0 \
  -p tomato_collision_radius_scale:=1.0 \
  -p final_grasp_tomato_collision_radius_scale:=1.0 \
  -p relax_tomato_collision_margin_for_final_grasp:=false \
  -p include_target_tomato_collision:=false \
  -p clear_target_tomato_collision:=true \
  -p allow_target_tomato_touch:=false \
  -p disable_tomato_collision_for_rule_test:=false \
  -p twist_gripper_after_grasp:=true \
  -p grasp_twist_segment_duration_sec:=0.25 \
  -p grasp_twist_steps_per_segment:=8 \
  -p attach_tomato_visual_after_grasp:=true \
  -p return_home_on_start:=true \
  -p return_home_before_each_target:=true \
  -p return_home_on_finish:=true \
  -p return_home_via_reverse_grasp_path:=false \
  -p use_direct_home_trajectory:=true \
  -p direct_home_duration_sec:=2.0 \
  -p stop_after_grasp_pose:=false \
  -p harvest_camera_visible_only:=false \
  -p reset_harvested_tomatoes_on_start:=false \
  -p grasp_diagnostics_output_path:="${diagnostics_path}" \
  -p grasp_diagnostics_include_all_valid_candidates:=true \
  "$@"
