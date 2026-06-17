#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

ISAAC_PYTHON="${ISAAC_PYTHON:-/root/isaaclab_env/bin/python}"

"${ISAAC_PYTHON}" - <<'PY'
import sys
import torch
import isaacsim

print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"cuda_device={torch.cuda.get_device_name(0)}")
print("isaacsim=import_ok")
PY

