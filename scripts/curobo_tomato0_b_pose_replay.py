#!/usr/bin/env python3
"""Replay a cuRobo plan from home to a selected tomato B/pregrasp pose in RViz."""

from __future__ import annotations

import argparse
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.robot import RobotCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState


JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
    "tool_bend_joint",
    "tool_gripper_z_joint",
]

HOME = [
    -1.4379491029641744,
    -1.1907401577003016,
    -2.116742584205267,
    -1.3810410438314462,
    1.5765461198564021,
    -8.504489148035646e-05,
    0.6673960827876584,
    0.035107627975484376,
]

PALM_DEPTH = 0.012
FINGER_LEN = 0.075 * 0.70
GRASP_Z = PALM_DEPTH + FINGER_LEN * 0.62
FINGERTIP_Z = PALM_DEPTH + FINGER_LEN
OBJECT_RADIUS = 0.036
BASE_OBJECT_POSITION = np.array([0.455, -0.175, 0.34], dtype=float)
TOMATO_SPECS = [
    {"offset": [0.20, -0.35, 5.35], "target": False},
    {"offset": [0.45, 2.85, 4.25], "target": False},
    {"offset": [-0.15, -0.60, 2.95], "target": False},
    {"offset": [0.25, 2.55, 1.60], "target": False},
    {"offset": [0.0, 0.0, 0.0], "target": True},
    {"offset": [0.55, 2.80, -1.35], "target": False},
    {"offset": [-0.30, -0.45, -2.80], "target": False},
    {"offset": [0.25, 1.75, -4.70], "target": False},
]


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.array(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return vector
    return vector / norm


def quaternion_from_matrix(rotation: np.ndarray) -> tuple[float, float, float, float]:
    matrix = np.array(rotation, dtype=float).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return (
            float((matrix[2, 1] - matrix[1, 2]) / s),
            float((matrix[0, 2] - matrix[2, 0]) / s),
            float((matrix[1, 0] - matrix[0, 1]) / s),
            float(0.25 * s),
        )
    if matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        return (
            float(0.25 * s),
            float((matrix[0, 1] + matrix[1, 0]) / s),
            float((matrix[0, 2] + matrix[2, 0]) / s),
            float((matrix[2, 1] - matrix[1, 2]) / s),
        )
    if matrix[1, 1] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        return (
            float((matrix[0, 1] + matrix[1, 0]) / s),
            float(0.25 * s),
            float((matrix[1, 2] + matrix[2, 1]) / s),
            float((matrix[0, 2] - matrix[2, 0]) / s),
        )
    s = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
    return (
        float((matrix[0, 2] + matrix[2, 0]) / s),
        float((matrix[1, 2] + matrix[2, 1]) / s),
        float(0.25 * s),
        float((matrix[1, 0] - matrix[0, 1]) / s),
    )


def target_stem_axis(object_position: np.ndarray) -> np.ndarray:
    robot_direction_xy = -np.array(object_position, dtype=float)[:2]
    norm = float(np.linalg.norm(robot_direction_xy))
    if norm < 1e-6:
        robot_direction_xy = np.array([-1.0, 0.0])
    else:
        robot_direction_xy /= norm
    calyx_up_angle = math.radians(45.0)
    stem_axis = np.array(
        [
            robot_direction_xy[0] * math.cos(calyx_up_angle),
            robot_direction_xy[1] * math.cos(calyx_up_angle),
            math.sin(calyx_up_angle),
        ],
        dtype=float,
    )
    return normalize(stem_axis)


def tomato_frame_axes_for(stem_axis: np.ndarray, z_spin_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tomato_z_axis = normalize(stem_axis)
    x_hint = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(tomato_z_axis, x_hint))) > 0.95:
        x_hint = np.array([0.0, 1.0, 0.0], dtype=float)
    tomato_y_axis = normalize(np.cross(tomato_z_axis, x_hint))
    tomato_x_axis = normalize(np.cross(tomato_y_axis, tomato_z_axis))
    spin_rad = math.radians(float(z_spin_deg))
    spun_x_axis = math.cos(spin_rad) * tomato_x_axis + math.sin(spin_rad) * tomato_y_axis
    spun_y_axis = -math.sin(spin_rad) * tomato_x_axis + math.cos(spin_rad) * tomato_y_axis
    return normalize(spun_x_axis), normalize(spun_y_axis), tomato_z_axis


def vine_points(object_position: np.ndarray = BASE_OBJECT_POSITION) -> tuple[np.ndarray, np.ndarray]:
    main_start = object_position + np.array([-OBJECT_RADIUS * 0.75, OBJECT_RADIUS * 1.35, -OBJECT_RADIUS * 6.00])
    main_end = object_position + np.array([-OBJECT_RADIUS * 0.35, OBJECT_RADIUS * 1.15, OBJECT_RADIUS * 6.80])
    return main_start, main_end


def point_on_segment_at_z(start: np.ndarray, end: np.ndarray, z_value: float) -> np.ndarray:
    z_delta = float(end[2] - start[2])
    if abs(z_delta) < 1e-6:
        return (start + end) * 0.5
    t = float(np.clip((z_value - start[2]) / z_delta, 0.0, 1.0))
    return (1.0 - t) * start + t * end


def branch_start_for_down_angle(main_start: np.ndarray, main_end: np.ndarray, tomato_pos: np.ndarray) -> np.ndarray:
    z_min = float(min(main_start[2], main_end[2]))
    z_max = float(max(main_start[2], main_end[2]))
    slope = math.tan(math.radians(45.0))

    def residual(z_value: float) -> float:
        point = point_on_segment_at_z(main_start, main_end, z_value)
        horizontal_distance = float(np.linalg.norm(point[:2] - tomato_pos[:2]))
        return float(point[2] - tomato_pos[2] - horizontal_distance * slope)

    low = max(z_min, float(tomato_pos[2]))
    high = z_max
    if residual(low) >= 0.0:
        return point_on_segment_at_z(main_start, main_end, low)
    if residual(high) <= 0.0:
        return point_on_segment_at_z(main_start, main_end, high)
    for _ in range(32):
        mid = (low + high) * 0.5
        if residual(mid) < 0.0:
            low = mid
        else:
            high = mid
    return point_on_segment_at_z(main_start, main_end, (low + high) * 0.5)


def is_left_of_vine_from_robot(branch_anchor: np.ndarray, tomato_pos: np.ndarray) -> bool:
    anchor_xy = np.array(branch_anchor[:2], dtype=float)
    tomato_xy = np.array(tomato_pos[:2], dtype=float)
    view_forward = anchor_xy.copy()
    if float(np.linalg.norm(view_forward)) < 1e-6:
        view_forward = tomato_xy.copy()
    if float(np.linalg.norm(view_forward)) < 1e-6:
        return False
    view_forward /= np.linalg.norm(view_forward)
    robot_left = np.array([-view_forward[1], view_forward[0]], dtype=float)
    tomato_side = tomato_xy - anchor_xy
    return float(np.dot(tomato_side, robot_left)) > 0.0


def axis_angle_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = normalize(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    axis_cross = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=float,
    )
    return c * np.eye(3) + s * axis_cross + (1.0 - c) * np.outer(axis, axis)


def tomato_layout_entry(
    target_index: int,
    tomato_z_spin_deg: float,
    taught_tomato_z_spin_deg: float,
    right_tomato_z_spin_offset_deg: float,
    left_tomato_z_spin_offset_deg: float,
    base_y_shift: float = 0.0,
) -> dict[str, object]:
    if target_index < 0 or target_index >= len(TOMATO_SPECS):
        raise ValueError(f"target tomato index must be 0..{len(TOMATO_SPECS) - 1}")
    spec = TOMATO_SPECS[target_index]
    base_tomato_pos = BASE_OBJECT_POSITION + np.array(spec["offset"], dtype=float) * OBJECT_RADIUS
    if bool(spec["target"]):
        base_tomato_pos = BASE_OBJECT_POSITION.copy()

    main_start, main_end = vine_points(BASE_OBJECT_POSITION)
    base_branch_start = branch_start_for_down_angle(main_start, main_end, base_tomato_pos)
    main_axis = normalize(main_end - main_start)
    main_spin = axis_angle_matrix(main_axis, math.radians(float(tomato_z_spin_deg)))
    target_shift = np.array([0.0, float(base_y_shift), 0.0], dtype=float)
    tomato_pos = main_start + main_spin @ (base_tomato_pos - main_start) + target_shift
    branch_start = main_start + main_spin @ (base_branch_start - main_start) + target_shift
    base_stem_axis = target_stem_axis(base_tomato_pos)
    is_left = is_left_of_vine_from_robot(branch_start, tomato_pos)
    local_z_spin = float(taught_tomato_z_spin_deg) + (
        float(left_tomato_z_spin_offset_deg) if is_left else float(right_tomato_z_spin_offset_deg)
    )
    base_axes = np.column_stack(tomato_frame_axes_for(base_stem_axis, local_z_spin))
    tomato_rotation = main_spin @ base_axes
    return {
        "index": target_index,
        "side": "left" if is_left else "right",
        "position": tomato_pos,
        "tomato_rotation": tomato_rotation,
        "local_z_spin_deg": local_z_spin,
        "main_vine_spin_deg": float(tomato_z_spin_deg),
    }


def target_b_c_pose(
    target_index: int,
    pregrasp_distance: float,
    tomato_z_spin_deg: float,
    taught_tomato_z_spin_deg: float,
    right_tomato_z_spin_offset_deg: float,
    left_tomato_z_spin_offset_deg: float,
    approach_sign: float = 1.0,
    gripper_x_sign: float = -1.0,
    base_y_shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], dict[str, object]]:
    entry = tomato_layout_entry(
        target_index,
        tomato_z_spin_deg,
        taught_tomato_z_spin_deg,
        right_tomato_z_spin_offset_deg,
        left_tomato_z_spin_offset_deg,
        base_y_shift=base_y_shift,
    )
    object_position = np.array(entry["position"], dtype=float)
    tomato_rotation = np.array(entry["tomato_rotation"], dtype=float)
    tomato_y = tomato_rotation[:, 1]
    tomato_z = tomato_rotation[:, 2]

    gripper_x = float(gripper_x_sign) * tomato_z
    gripper_z = float(approach_sign) * tomato_y
    gripper_y = normalize(np.cross(gripper_z, gripper_x))
    gripper_z = normalize(np.cross(gripper_x, gripper_y))
    gripper_rotation = np.column_stack((gripper_x, gripper_y, gripper_z))

    c_pos = object_position - gripper_z * (FINGERTIP_Z - GRASP_Z)
    tool_tip_reference = c_pos + gripper_rotation @ np.array([0.0, 0.0, -GRASP_Z], dtype=float)
    target_from_reference = c_pos - tool_tip_reference
    axis_xyz = normalize(tomato_y)
    target_reference_axis_distance = float(np.dot(tool_tip_reference - object_position, axis_xyz))
    reference_pose_xyz = object_position + axis_xyz * (target_reference_axis_distance - pregrasp_distance)
    b_pos = reference_pose_xyz + target_from_reference
    entry = dict(entry)
    entry.update(
        {
            "object_position": object_position,
            "approach_sign": float(approach_sign),
            "gripper_x_sign": float(gripper_x_sign),
            "tool_tip_position": tool_tip_reference,
        }
    )
    return b_pos, c_pos, quaternion_from_matrix(gripper_rotation), entry


def target_b_pose(
    target_index: int,
    pregrasp_distance: float,
    tomato_z_spin_deg: float,
    taught_tomato_z_spin_deg: float,
    right_tomato_z_spin_offset_deg: float,
    left_tomato_z_spin_offset_deg: float,
    approach_sign: float = 1.0,
    gripper_x_sign: float = -1.0,
    base_y_shift: float = 0.0,
) -> tuple[np.ndarray, tuple[float, float, float, float], dict[str, object]]:
    b_pos, _, quat_xyzw, entry = target_b_c_pose(
        target_index,
        pregrasp_distance,
        tomato_z_spin_deg,
        taught_tomato_z_spin_deg,
        right_tomato_z_spin_offset_deg,
        left_tomato_z_spin_offset_deg,
        approach_sign=approach_sign,
        gripper_x_sign=gripper_x_sign,
        base_y_shift=base_y_shift,
    )
    return b_pos, quat_xyzw, entry


def generated_robot_urdf(repo_root: Path) -> Path:
    launch_path = repo_root / "ros2_ws/src/tomato_moveit_teach/launch/teach.launch.py"
    spec = importlib.util.spec_from_file_location("teach_launch", launch_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {launch_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    urdf = module.load_robot_description(
        package_share=repo_root / "ros2_ws/src/tomato_moveit_teach",
        repo_root=repo_root,
        mobile_base_size_x=0.60,
        mobile_base_size_y=1.00,
        mobile_base_size_z=0.10,
        mobile_base_center_z=-0.05,
        camera_enabled=True,
        camera_offset_z=0.05,
        camera_size_x=0.085,
        camera_size_y=0.028,
        camera_size_z=0.028,
        tool_length=0.15,
        tool_radius=0.006,
        tool_tilt_x_deg=0.0,
        tool_tilt_y_deg=-45.0,
        tool_bend_straight_ratio=0.5,
        tool_gripper_under_offset_ratio=0.5,
        gripper_opening=0.0525,
        gripper_x_roll_deg=90.0,
        gripper_spin_zero_offset_rad=math.radians(90.0),
        gripper_z_rot_rad=HOME[-1],
    )
    out = repo_root / "tmp_curobo_ur5_harvest.urdf"
    out.write_text(urdf, encoding="utf-8")
    return out


def make_curobo_plan(
    repo_root: Path,
    target_index: int,
    pregrasp_distance: float,
    tomato_z_spin_deg: float,
    taught_tomato_z_spin_deg: float,
    right_tomato_z_spin_offset_deg: float,
    left_tomato_z_spin_offset_deg: float,
):
    urdf_path = generated_robot_urdf(repo_root)
    home = torch.tensor([HOME], device="cuda", dtype=torch.float32)
    robot_cfg = RobotCfg.from_basic(str(urdf_path), "base_link", ["grasp_tf"], DeviceCfg.from_basic("cuda", 0), False)
    robot_cfg.kinematics.cspace.default_joint_position.copy_(home[0])
    planner = MotionPlanner(
        MotionPlannerCfg.create(
            robot=robot_cfg,
            scene_model=None,
            use_cuda_graph=False,
            self_collision_check=False,
            num_ik_seeds=64,
            num_trajopt_seeds=8,
            position_tolerance=0.01,
            orientation_tolerance=0.1,
        )
    )
    planner.warmup(enable_graph=False, num_warmup_iterations=1)
    b_pos, quat_xyzw, entry = target_b_pose(
        target_index,
        pregrasp_distance,
        tomato_z_spin_deg,
        taught_tomato_z_spin_deg,
        right_tomato_z_spin_offset_deg,
        left_tomato_z_spin_offset_deg,
    )
    qx, qy, qz, qw = quat_xyzw
    goal_pose = GoalToolPose(
        tool_frames=["grasp_tf"],
        position=torch.tensor([[[[[float(b_pos[0]), float(b_pos[1]), float(b_pos[2])]]]]], device="cuda"),
        quaternion=torch.tensor([[[[[float(qw), float(qx), float(qy), float(qz)]]]]], device="cuda"),
    )
    q_start = JointState.from_position(home, joint_names=JOINT_NAMES)
    result = planner.plan_pose(goal_pose, q_start)
    if result is None or not bool(result.success.any().item()):
        raise RuntimeError(f"cuRobo did not find a tomato{target_index} B-pose plan.")
    plan = result.get_interpolated_plan()
    positions = plan.position.reshape(-1, plan.position.shape[-1])[:, : len(JOINT_NAMES)]
    return positions.detach().cpu().numpy(), b_pos, float(result.solve_time), entry


class CuroboReplay(Node):
    def __init__(self, action_name: str) -> None:
        super().__init__("curobo_tomato_b_pose_replay")
        self.client = ActionClient(self, FollowJointTrajectory, action_name)

    def execute(self, joint_positions: np.ndarray, duration_sec: float) -> bool:
        if not self.client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("FollowJointTrajectory action server was not found. Start RViz first.")
            return False

        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)
        step_duration = float(duration_sec) / max(1, int(joint_positions.shape[0]) - 1)
        for index, positions in enumerate(joint_positions):
            point = JointTrajectoryPoint()
            point.positions = [float(x) for x in positions]
            t = index * step_duration
            point.time_from_start.sec = int(t)
            point.time_from_start.nanosec = int((t - int(t)) * 1_000_000_000)
            trajectory.points.append(point)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        self.get_logger().info(
            f"Sending joint trajectory: points={len(trajectory.points)} duration={duration_sec:.2f}s"
        )
        future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        handle = future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("Trajectory goal was rejected.")
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=duration_sec + 10.0)
        result = result_future.result()
        if result is None:
            self.get_logger().error("No trajectory result received.")
            return False
        ok = result.result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        self.get_logger().info(f"Trajectory execution success={ok} message={result.result.error_string!r}")
        return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/root/pybullet_ur_approach")
    parser.add_argument("--target-tomato-index", type=int, default=0)
    parser.add_argument("--pregrasp-distance", type=float, default=0.05)
    parser.add_argument("--duration-sec", type=float, default=4.0)
    parser.add_argument("--tomato-z-spin-deg", type=float, default=0.0)
    parser.add_argument("--taught-tomato-z-spin-deg", type=float, default=-40.0)
    parser.add_argument("--right-tomato-z-spin-offset-deg", type=float, default=-30.0)
    parser.add_argument("--left-tomato-z-spin-offset-deg", type=float, default=250.0)
    parser.add_argument("--action", default="/fake_ur5_controller/follow_joint_trajectory")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    print(f"[curobo] planning tomato{args.target_tomato_index} B pose ...", flush=True)
    start = time.monotonic()
    joint_positions, b_pos, solve_time, entry = make_curobo_plan(
        repo_root,
        args.target_tomato_index,
        args.pregrasp_distance,
        args.tomato_z_spin_deg,
        args.taught_tomato_z_spin_deg,
        args.right_tomato_z_spin_offset_deg,
        args.left_tomato_z_spin_offset_deg,
    )
    print(
        "[curobo] plan ok "
        f"idx={entry['index']} side={entry['side']} "
        f"main_spin={entry['main_vine_spin_deg']:.1f}deg local_z_spin={entry['local_z_spin_deg']:.1f}deg "
        f"points={joint_positions.shape[0]} solve_time={solve_time:.3f}s wall={time.monotonic() - start:.3f}s "
        f"B=({b_pos[0]:.4f},{b_pos[1]:.4f},{b_pos[2]:.4f})",
        flush=True,
    )
    if args.plan_only:
        return 0

    rclpy.init()
    node = CuroboReplay(args.action)
    try:
        ok = node.execute(joint_positions, args.duration_sec)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
