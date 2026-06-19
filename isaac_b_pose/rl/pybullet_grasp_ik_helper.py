#!/usr/bin/env python3
"""Solve one grasp IK query in a separate PyBullet process.

This keeps the Isaac Sim GUI process from importing PyBullet's C extension,
which can crash/hang Kit in some desktop runs.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


REPO_ROOT = Path("/root/pybullet_ur_approach")
ISAAC_B_POSE_DIR = REPO_ROOT / "isaac_b_pose"
if str(ISAAC_B_POSE_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_B_POSE_DIR))

from export_rviz_robot_urdf import export_urdf  # noqa: E402


HOME_JOINT_POS = {
    "shoulder_pan_joint": -1.4697272500599503,
    "shoulder_lift_joint": -1.709368339146288,
    "elbow_joint": 1.7815454700655498,
    "wrist_1_joint": 1.5296236766370754,
    "wrist_2_joint": 1.5714380175053146,
    "wrist_3_joint": -0.07934115505435917,
    "tool_bend_joint": 0.7853274181506107,
    "tool_gripper_z_joint": 0.00013821118953632447,
}


def main() -> int:
    request = json.loads(sys.stdin.read())
    urdf_path = Path(request.get("urdf_path", "/tmp/pybullet_ur_approach_rviz_ur5_tool_rl.urdf"))
    if not urdf_path.exists():
        export_urdf(urdf_path, REPO_ROOT)

    import pybullet as p

    client_id = p.connect(p.DIRECT)
    try:
        robot_id = p.loadURDF(str(urdf_path), useFixedBase=True, physicsClientId=client_id)
        name_to_jid: dict[str, int] = {}
        link_to_jid: dict[str, int] = {}
        movable: list[tuple[int, str]] = []
        for joint_id in range(p.getNumJoints(robot_id, physicsClientId=client_id)):
            info = p.getJointInfo(robot_id, joint_id, physicsClientId=client_id)
            name = info[1].decode()
            link_name = info[12].decode()
            name_to_jid[name] = joint_id
            link_to_jid[link_name] = joint_id
            if info[2] != p.JOINT_FIXED:
                movable.append((joint_id, name))

        for name, value in HOME_JOINT_POS.items():
            p.resetJointState(robot_id, name_to_jid[name], float(value), physicsClientId=client_id)

        lower_limits = []
        upper_limits = []
        joint_ranges = []
        rest_poses = []
        for joint_id, name in movable:
            info = p.getJointInfo(robot_id, joint_id, physicsClientId=client_id)
            lower = float(info[8])
            upper = float(info[9])
            lower_limits.append(lower)
            upper_limits.append(upper)
            joint_ranges.append((upper - lower) if upper > lower else 2.0 * math.pi)
            rest_poses.append(float(HOME_JOINT_POS.get(name, 0.0)))

        target_pos = [float(v) for v in request["target_pos"]]
        target_quat_wxyz = [float(v) for v in request["target_quat_wxyz"]]
        target_quat_xyzw = [
            target_quat_wxyz[1],
            target_quat_wxyz[2],
            target_quat_wxyz[3],
            target_quat_wxyz[0],
        ]
        result = p.calculateInverseKinematics(
            robot_id,
            link_to_jid["grasp_tf"],
            target_pos,
            target_quat_xyzw,
            lowerLimits=lower_limits,
            upperLimits=upper_limits,
            jointRanges=joint_ranges,
            restPoses=rest_poses,
            maxNumIterations=600,
            residualThreshold=1e-7,
            physicsClientId=client_id,
        )
        q_by_name = {}
        for index, (_joint_id, name) in enumerate(movable):
            if index < len(result):
                q_by_name[name] = float(result[index])
        print(
            json.dumps(
                {
                    "ok": True,
                    "joints": {name: q_by_name.get(name, HOME_JOINT_POS[name]) for name in HOME_JOINT_POS},
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": repr(exc)}), flush=True)
        return 1
    finally:
        p.disconnect(client_id)


if __name__ == "__main__":
    raise SystemExit(main())
