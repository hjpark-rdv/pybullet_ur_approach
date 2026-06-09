#!/usr/bin/env bash
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${repo_dir}/ros2_ws"
dataset_dir="${1:-${repo_dir}/trajectory_dataset/capture_labels}"
output_prefix="${2:-${repo_dir}/trajectory_dataset/global_trajectory_selector_$(date +%Y%m%d_%H%M%S)}"
epochs="${TRAJECTORY_SELECTOR_EPOCHS:-1000}"
learning_rate="${TRAJECTORY_SELECTOR_LEARNING_RATE:-0.08}"
l2="${TRAJECTORY_SELECTOR_L2:-0.001}"

if [[ "${dataset_dir}" != /* ]]; then
  dataset_dir="${repo_dir}/${dataset_dir}"
fi
if [[ "${output_prefix}" != /* ]]; then
  output_prefix="${repo_dir}/${output_prefix}"
fi

train_dataset="${output_prefix}_train.jsonl"
model_output="${output_prefix}_model.json"

python_cmd="$(command -v python3.10 || command -v python3)"
"${python_cmd}" - "${dataset_dir}" "${train_dataset}" <<'PY'
import json
import pathlib
import sys

dataset_dir = pathlib.Path(sys.argv[1]).expanduser()
output_path = pathlib.Path(sys.argv[2]).expanduser()
paths = sorted(dataset_dir.glob("*.jsonl"))
records = []
for path in paths:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload.get("schema") == "trajectory_label.v1" and payload.get("label") in {"good", "bad"}:
            records.append(payload)

if not records:
    raise SystemExit(f"no trajectory_label.v1 records found in {dataset_dir}")

output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as stream:
    for payload in records:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")

print(f"[selector] merged {len(records)} labels from {len(paths)} file(s): {output_path}")
PY

cd "${workspace}"
source /opt/ros/humble/setup.bash
if [ -f "${workspace}/install/setup.bash" ]; then
  source "${workspace}/install/setup.bash"
fi

"${workspace}/ros2_humble_py310.sh" run tomato_moveit_teach trajectory_selector train \
  --dataset "${train_dataset}" \
  --model-out "${model_output}" \
  --epochs "${epochs}" \
  --learning-rate "${learning_rate}" \
  --l2 "${l2}"

cat <<EOF
[selector] train dataset: ${train_dataset}
[selector] model output : ${model_output}
EOF
