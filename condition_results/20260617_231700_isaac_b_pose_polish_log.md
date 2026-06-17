# Isaac B-Pose Prototype Polish Log

Date: 2026-06-17
Branch: rl_trajectory

## Purpose

User wanted the Isaac/Isaac Lab side prepared without PyBullet and without MoveIt integration yet.
The target for this stage is a verified visual/geometric demo where a randomly rotated tomato main vine has eight tomatoes, and a gripper proxy can reach each tomato's B pose.

## What Changed

- Kept the existing MoveIt-free tomato geometry and B-pose calculation intact.
- Updated the Isaac visual demo so the gripper proxy follows both:
  - B-pose position
  - B-pose orientation
- Added `--stay-open` to keep the Isaac GUI open after one pass for visual inspection.
- Added `--save-usd` to export the generated Isaac scene as a USD file.
- Updated the demo wrapper help text with GUI, loop, fixed-angle, USD, and smoke-test examples.
- Updated the Isaac B-pose README with the new commands and verification notes.
- Changed validation result timestamps from second resolution to microsecond resolution so two fast validation runs do not overwrite each other.

## Verified Commands

Environment check:

```bash
cd /root/pybullet_ur_approach
./check_isaac_lab_env.sh
```

Previously verified result:

- Python: 3.11.14
- Torch: 2.7.0+cu126
- CUDA: available
- GPU: NVIDIA GeForce RTX 3090 Ti
- Isaac Sim import: OK

Syntax/dry-run check:

```bash
cd /root/pybullet_ur_approach
python3.10 -m py_compile \
  isaac_b_pose/isaac_b_pose_demo.py \
  isaac_b_pose/b_pose_geometry.py \
  isaac_b_pose/validate_b_pose_geometry.py \
  isaac_b_pose/gpu_batch_b_pose.py

./run_isaac_b_pose_demo.sh --dry-run --stem-spin-deg 180 --pregrasp-distance 0.10
```

Headless Isaac smoke tests:

```bash
cd /root/pybullet_ur_approach

./run_isaac_b_pose_demo.sh \
  --headless \
  --stem-spin-deg 0 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1

./run_isaac_b_pose_demo.sh \
  --headless \
  --stem-spin-deg 180 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1

./run_isaac_b_pose_demo.sh \
  --headless \
  --seed 42 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1
```

Observed result:

- `stem_spin_deg=0.000`: tomato_0 through tomato_7 reached B pose.
- `stem_spin_deg=180.000`: tomato_0 through tomato_7 reached B pose.
- `seed=42`, `stem_spin_deg=98.624`: tomato_0 through tomato_7 reached B pose.
- No traceback/error/exception appeared in the filtered Isaac logs.

USD export check:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh \
  --headless \
  --stem-spin-deg 0 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1 \
  --save-usd condition_results/isaac_b_pose_scene_smoke.usd
```

Observed result:

- `condition_results/isaac_b_pose_scene_smoke.usd` was written.
- The generated USD is a smoke-test artifact and is not intended as the main source of truth.

Geometry/GPU validation:

```bash
cd /root/pybullet_ur_approach
./test_isaac_b_pose_geometry.sh
```

Observed result:

- Fixed-angle CPU validation:
  - 56 records
  - max rod-vs-tomato-z error: about `8.5e-7 deg`
  - max gripper/tomato-Y error: `0 deg`
- Randomized per-stem CPU validation:
  - 96 records
  - max B-to-C axis error: about `8.5e-7 deg`
- CUDA batch validation:
  - 8192 envs x 8 tomatoes = 65,536 cases
  - elapsed time: about `0.129 sec`
  - throughput: about `509k cases/sec`
  - max axis error: about `1.48e-6 deg`

## How To Use Tomorrow

Show a random rotated-vine Isaac GUI demo:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --stay-open
```

Show a continuously looping GUI demo:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --loop --stay-open
```

Show a fixed 180 degree vine-rotation GUI demo:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --stem-spin-deg 180 --stay-open
```

Run a quick headless smoke test:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh \
  --headless \
  --seed 42 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01
```

## Important Scope Notes

- MoveIt is not used in this Isaac B-pose prototype.
- PyBullet is not used.
- This stage does not yet include UR robot articulation, robot IK, differential IK, reinforcement learning, or contact simulation.
- This stage verifies the tomato scene geometry, random vine rotation, B/C pose construction, GPU-parallel B-pose evaluation, and an Isaac visual demo.
- The GPU-parallel component is already included through `isaac_b_pose/gpu_batch_b_pose.py`.
