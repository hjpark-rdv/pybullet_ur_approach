#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

side="${1:-${TOMATO_SIDE:-both}}"
tomato_z_spin_deg="${2:-${TOMATO_Z_SPIN_DEG:-0}}"
max_tomatoes="${3:-${MAX_TOMATOES:-0}}"
continue_on_failure="${4:-${CONTINUE_ON_FAILURE:-true}}"
taught_tomato_z_spin_deg="${5:-${TAUGHT_TOMATO_Z_SPIN_DEG:--40}}"
planner_selects_gripper_spin="${PLANNER_SELECTS_GRIPPER_SPIN:-true}"

shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))
shift $(( $# >= 1 ? 1 : 0 ))

exec "${repo_dir}/run_tomato_harvest_test.sh" \
  "${side}" \
  "${tomato_z_spin_deg}" \
  "${max_tomatoes}" \
  "${continue_on_failure}" \
  "${taught_tomato_z_spin_deg}" \
  -p gripper_spin_step_deg:=90.0 \
  -p max_gripper_spin_candidates:=3 \
  -p planner_selects_gripper_spin:="${planner_selects_gripper_spin}" \
  -p plan_retries_per_grasp_candidate:=2 \
  -p home_plan_retries:=2 \
  -p grasp_gripper_spin_final_tolerance_deg:="${GRASP_GRIPPER_SPIN_FINAL_TOLERANCE_DEG:-30.0}" \
  -p return_home_on_start:=true \
  -p return_home_before_each_target:=true \
  -p return_home_on_finish:=true \
  -p use_direct_home_trajectory:=true \
  -p direct_home_duration_sec:=2.0 \
  -p planning_attempts:=2 \
  -p allowed_planning_time:=2.0 \
  -p move_group_action_timeout_sec:=12.0 \
  -p trajectory_action_timeout_sec:=20.0 \
  -p use_excellent_trajectory_early_exit:=true \
  -p excellent_trajectory_score_threshold:=12.0 \
  "$@"
