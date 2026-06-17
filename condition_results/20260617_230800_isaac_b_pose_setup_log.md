# Isaac B-Pose Setup Log

Date: 2026-06-17

## Goal

MoveIt을 붙이기 전에 Isaac Sim/Isaac Lab 기반으로 토마토 줄기 회전 환경과 B pose 도달 데모의 전단계를 구성한다.

## Scope Completed

1. Isaac runtime environment
   - `/root/isaaclab_env` Python 3.11 environment confirmed.
   - `isaacsim` import confirmed after NVIDIA Omniverse EULA approval.
   - Torch CUDA confirmed on NVIDIA GeForce RTX 3090 Ti.

2. MoveIt-free tomato geometry
   - Added `isaac_b_pose/b_pose_geometry.py`.
   - Reproduces the current 8-tomato layout and main-vine spin math.
   - Computes tomato frame axes and B/C grasp poses without ROS or MoveIt.
   - B pose is the same orientation as C and offset behind C along the tomato-Y approach axis.

3. Validation
   - Added `isaac_b_pose/validate_b_pose_geometry.py`.
   - Verified 0, 10, 20, 30, 90, -90, 180 degree main-vine rotations.
   - Verified randomized stem-spin cases.
   - Outputs JSON/CSV/log files under `condition_results/`.

4. GPU parallel evaluation
   - Added `isaac_b_pose/gpu_batch_b_pose.py`.
   - 8192 environments x 8 tomatoes = 65536 B-pose cases in about 0.13 seconds on CUDA.
   - Current batch validation error is about `1.5e-6 deg`.

5. Isaac visual demo
   - Added `isaac_b_pose/isaac_b_pose_demo.py`.
   - Added `run_isaac_b_pose_demo.sh`.
   - Headless smoke test confirmed that gripper proxy reaches B pose for tomato_0 through tomato_7.
   - This demo intentionally does not use MoveIt and does not yet run full robot IK.

## Commands

Check Isaac environment:

```bash
cd /root/pybullet_ur_approach
./check_isaac_lab_env.sh
```

Run geometry and CUDA validation:

```bash
cd /root/pybullet_ur_approach
./test_isaac_b_pose_geometry.sh
```

Run GUI demo with random main-vine spin:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh
```

Run GUI demo with fixed stem angle:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --stem-spin-deg 180
```

Run headless smoke test:

```bash
cd /root/pybullet_ur_approach
./run_isaac_b_pose_demo.sh --headless --stem-spin-deg 0 --seconds-per-tomato 0.01 --hold-seconds 0.01
```

## Verified Outputs

`./test_isaac_b_pose_geometry.sh`:

- Geometry validation records: 56
- Randomized geometry validation records: 96
- CUDA batch cases: 65536
- CUDA throughput: about 505k cases/sec

`./run_isaac_b_pose_demo.sh --headless --stem-spin-deg 0 --seconds-per-tomato 0.01 --hold-seconds 0.01 --max-loops 1`:

- reached B pose for tomato_0
- reached B pose for tomato_1
- reached B pose for tomato_2
- reached B pose for tomato_3
- reached B pose for tomato_4
- reached B pose for tomato_5
- reached B pose for tomato_6
- reached B pose for tomato_7

## Notes

- The current Isaac demo uses a gripper proxy only.
- Full UR robot articulation, custom tool/gripper articulation, differential IK, and reinforcement learning task wiring remain as the next stage.
- No MoveIt dependency was added to this prototype path.

