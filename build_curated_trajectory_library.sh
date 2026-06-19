#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

labels="${1:-trajectory_dataset/isaac_curation_labels.jsonl}"
output_dir="${2:-trajectory_dataset/curated_execution_library/latest}"
top_k="${3:-1}"

exec ./build_curated_trajectory_library.py \
  --labels "${labels}" \
  --output-dir "${output_dir}" \
  --top-k-per-object "${top_k}"
