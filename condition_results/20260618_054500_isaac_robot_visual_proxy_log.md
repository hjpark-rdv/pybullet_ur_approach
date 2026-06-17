# Isaac Robot Visual Proxy Log

Date: 2026-06-18
Branch: rl_trajectory

## Context

The previous Isaac B-pose demo intentionally showed only a tomato scene, B/C targets, and a gripper proxy.
It was built as a MoveIt-free geometry/pose validation stage, not as a full robot simulation.

The user pointed out that the screen demo should not show only the gripper.

## What Changed

- Added a lightweight robot arm visual proxy to `isaac_b_pose/isaac_b_pose_demo.py`.
- The proxy is enabled by default with:

```bash
./run_isaac_b_pose_demo.sh
```

- The proxy can be hidden with:

```bash
./run_isaac_b_pose_demo.sh --robot-visual none
```

- The demo now logs:

```text
robot_visual=proxy (proxy is visual only; not UR IK/articulation).
```

## Important Scope

- This is still not full UR articulation.
- This is still not IK.
- This is still not MoveIt.
- The visual proxy is a screen-inspection aid so the gripper no longer appears alone.
- Actual UR5/UR10 articulation and controller integration remains a later step.

## Why Not Full UR Yet

The local pip Isaac environment did not expose an immediately importable URDF importer module through the checked paths:

- `isaacsim.asset.importer.urdf`
- `omni.importer.urdf`
- `isaacsim.core.utils.extensions`

Local UR assets do exist under:

- `assets/ur5/urdf/ur5.urdf`
- `assets/ur5/meshes/ur5/...`

So full robot import is possible as a later task, but it should be done deliberately rather than rushed into the B-pose geometry prototype.

## Verification

Syntax/help:

```bash
cd /root/pybullet_ur_approach
python3.10 -m py_compile isaac_b_pose/isaac_b_pose_demo.py
./run_isaac_b_pose_demo.sh --help
```

Isaac headless smoke, fixed 0 degrees:

```bash
./run_isaac_b_pose_demo.sh \
  --headless \
  --stem-spin-deg 0 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1
```

Result:

- `robot_visual=proxy`
- tomato_0 through tomato_7 reached B pose.

Isaac headless smoke, fixed 180 degrees:

```bash
./run_isaac_b_pose_demo.sh \
  --headless \
  --stem-spin-deg 180 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1
```

Result:

- `robot_visual=proxy`
- tomato_0 through tomato_7 reached B pose.

Isaac headless smoke, random seed 43:

```bash
./run_isaac_b_pose_demo.sh \
  --headless \
  --seed 43 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1
```

Result:

- `stem_spin_deg=54.828`
- `robot_visual=proxy`
- tomato_0 through tomato_7 reached B pose.

Isaac headless smoke, gripper-only compatibility mode:

```bash
./run_isaac_b_pose_demo.sh \
  --headless \
  --robot-visual none \
  --stem-spin-deg 0 \
  --seconds-per-tomato 0.01 \
  --hold-seconds 0.01 \
  --max-loops 1
```

Result:

- `robot_visual=none`
- tomato_0 through tomato_7 reached B pose.
