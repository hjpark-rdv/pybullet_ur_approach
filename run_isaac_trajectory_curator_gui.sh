#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
exec python3 isaac_trajectory_curator_gui.py "$@"
