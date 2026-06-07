#!/usr/bin/env bash
set -eo pipefail

cd /root/pybullet_ur_approach

step_count=0
failed_steps=0

for y in $(python3.10 - <<'PY'
values = []
v = 0.0
while v < 5.0:
    values.append(round(v, 2))
    v += 0.3
if not values or abs(values[-1] - 5.0) > 1e-9:
    values.append(5.0)
for value in values:
    print(f"{value:.2f}")
PY
); do
  echo "========== teleport robot Y=${y}m =========="
  ./set_robot_y_offset.sh "$y"
  sleep 0.25

  step_count=$((step_count + 1))
  if RESET_HARVESTED_TOMATOES_ON_START=false \
    ALLOW_EMPTY_HARVEST_TARGETS=true \
    HARVEST_CAMERA_VISIBLE_ONLY=true \
    ./test_harvest_tomato.sh; then
    echo "========== harvest step Y=${y}m finished OK =========="
  else
    failed_steps=$((failed_steps + 1))
    echo "========== harvest step Y=${y}m finished with failures; continuing =========="
  fi
done

echo "========== rail harvest summary: steps=${step_count}, failed_steps=${failed_steps} =========="
if [[ "${FAIL_ON_HARVEST_STEP_FAILURE:-false}" == "true" && "${failed_steps}" -gt 0 ]]; then
  exit 1
fi
