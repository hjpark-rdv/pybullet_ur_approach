#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
duration_sec="${DURATION_SEC:-${1:-4.0}}"
pregrasp_distance="${PREGRASP_DISTANCE:-${2:-0.05}}"
target_tomato_index="${TARGET_TOMATO_INDEX:-${3:-0}}"

exec "${repo_dir}/run_curobo_tomato_b_pose_replay.sh" \
  "${target_tomato_index}" \
  "${duration_sec}" \
  "${pregrasp_distance}"
