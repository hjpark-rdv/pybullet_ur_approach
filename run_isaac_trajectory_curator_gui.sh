#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

default_candidate="${TRAJECTORY_CURATOR_CANDIDATES:-${PWD}/trajectory_dataset/curated_selector_runs/20260619_160959/all_normalized.jsonl}"
default_selector="${TRAJECTORY_CURATOR_SELECTOR_MODEL:-${PWD}/trajectory_dataset/curated_selector_runs/20260619_160959/normalized_mlp_selector/mlp_selector_model.pt}"

args=()
if [[ -f "${default_candidate}" ]]; then
  args+=(--candidate-jsonl "${default_candidate}")
fi
if [[ -f "${default_selector}" ]]; then
  args+=(
    --selector-model "${default_selector}"
    --selector-autoload
    --selector-per-object-top-k
    --selector-top-k "${TRAJECTORY_CURATOR_TOP_K:-3}"
  )
fi

exec python3 isaac_trajectory_curator_gui.py "${args[@]}" "$@"
