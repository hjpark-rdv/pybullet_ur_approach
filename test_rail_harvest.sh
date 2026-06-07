#!/usr/bin/env bash
set -eo pipefail

cd /root/pybullet_ur_approach

for y in $(python3.10 - <<'PY'
v = 0.0
while v <= 5.0001:
    print(f"{v:.2f}")
    v += 0.3
PY
); do
  echo "========== teleport robot Y=${y}m =========="
  ./set_robot_y_offset.sh "$y"
  sleep 0.25

  RESET_HARVESTED_TOMATOES_ON_START=false HARVEST_CAMERA_VISIBLE_ONLY=true ./test_harvest_tomato.sh
done
