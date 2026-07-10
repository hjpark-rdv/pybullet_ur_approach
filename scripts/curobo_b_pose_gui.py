#!/usr/bin/env python3
"""Tk GUI for replaying cuRobo B-pose plans without rebuilding the planner each time."""

from __future__ import annotations

import argparse
import math
import queue
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
import rclpy
import torch
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from moveit_msgs.srv import GetCartesianPath, GetPositionFK
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import JointState as RosJointState
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.robot import RobotCfg
from curobo._src.robot.kinematics.kinematics import Kinematics
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState

from curobo_tomato0_b_pose_replay import (
    HOME,
    JOINT_NAMES,
    CuroboReplay,
    generated_robot_urdf,
    target_b_c_pose,
    target_b_pose,
)

MOBILE_BASE_CENTER = np.array([0.0, 0.0, -0.05], dtype=float)
MOBILE_BASE_DIMS = np.array([0.60, 1.00, 0.10], dtype=float)
MOBILE_BASE_SCENE_DIMS = np.array([0.62, 1.02, 0.12], dtype=float)
BASE_MOUNT_IGNORE_RADIUS = 0.24
GUARD_LINK_NAMES = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "tool0",
    "tool_rod_link",
    "tool_bent_rod_link",
    "tool_tip_link",
    "tool_gripper_spin_link",
    "tool_gripper_link",
    "grasp_tf",
)
TOOL_FRAME_NAMES = tuple(dict.fromkeys(("grasp_tf", *GUARD_LINK_NAMES)))
GUARD_POINT_RADII = {
    "tool0": 0.04,
    "tool_rod_link": 0.04,
    "tool_bent_rod_link": 0.035,
    "tool_tip_link": 0.03,
    "tool_gripper_spin_link": 0.05,
    "tool_gripper_link": 0.045,
    "grasp_tf": 0.025,
}
ARM_SEGMENT_GUARD_RADIUS = 0.045
TOOL_SEGMENT_GUARD_RADIUS = 0.035
CARTESIAN_GROUP_NAME = "ur5_harvest"
CARTESIAN_BASE_FRAME = "base_link"
CARTESIAN_LINK_NAME = "grasp_tf"
CARTESIAN_A_FRACTION = 0.5
CARTESIAN_LANE_DISTANCE = 0.12
CARTESIAN_MAX_STEP = 0.005
CARTESIAN_FRACTION_THRESHOLD = 0.95
CARTESIAN_CANDIDATE_GRIPPER_X_SIGNS = (-1.0, 1.0)
RAIL_START_Y_M = 0.0
RAIL_END_Y_M = 5.0
RAIL_ROW_SPACING_Y_M = 0.5
DEFAULT_CUROBO_CSPACE_MAX_ATTEMPTS = 20
DEFAULT_CUROBO_IK_SEEDS = 64
DEFAULT_CUROBO_TRAJOPT_SEEDS = 8
CUROBO_MATCH_FINAL_POSITION_TOLERANCE_M = 0.025
CUROBO_MATCH_FINAL_ORIENTATION_TOLERANCE_RAD = 0.30
CUROBO_MATCH_LIMIT_INSET_RAD = math.radians(0.1)
CUROBO_MATCH_SOFT_LIMITS = {
    "tool_bend_joint": (-0.78539816339, 0.78539816339),
}


class ReusableCuroboBPosePlanner:
    def __init__(
        self,
        repo_root: Path,
        *,
        num_ik_seeds: int = DEFAULT_CUROBO_IK_SEEDS,
        num_trajopt_seeds: int = DEFAULT_CUROBO_TRAJOPT_SEEDS,
        cspace_max_attempts: int = DEFAULT_CUROBO_CSPACE_MAX_ATTEMPTS,
    ) -> None:
        self.repo_root = repo_root
        self.num_ik_seeds = max(1, int(num_ik_seeds))
        self.num_trajopt_seeds = max(1, int(num_trajopt_seeds))
        self.cspace_max_attempts = max(1, int(cspace_max_attempts))
        self.home = torch.tensor([HOME], device="cuda", dtype=torch.float32)
        self.home_np = np.array(HOME, dtype=float)
        urdf_path = generated_robot_urdf(repo_root)
        robot_cfg = RobotCfg.from_basic(
            str(urdf_path),
            "base_link",
            ["grasp_tf"],
            DeviceCfg.from_basic("cuda", 0),
            False,
        )
        guard_robot_cfg = RobotCfg.from_basic(
            str(urdf_path),
            "base_link",
            list(TOOL_FRAME_NAMES),
            DeviceCfg.from_basic("cuda", 0),
            False,
        )
        robot_cfg.kinematics.cspace.default_joint_position.copy_(self.home[0])
        guard_robot_cfg.kinematics.cspace.default_joint_position.copy_(self.home[0])
        self.guard_kinematics = Kinematics(guard_robot_cfg.kinematics, compute_spheres=False)
        self.planner = MotionPlanner(
            MotionPlannerCfg.create(
                robot=robot_cfg,
                # Keep cuRobo itself focused on joint trajectory generation.
                # The GUI applies the mobile-base exclusion as a post-plan link/FK guard below;
                # cuRobo's coarse cuboid scene can reject otherwise usable MoveIt/Cartesian branches.
                scene_model=None,
                use_cuda_graph=False,
                self_collision_check=False,
                num_ik_seeds=self.num_ik_seeds,
                num_trajopt_seeds=self.num_trajopt_seeds,
                position_tolerance=0.01,
                orientation_tolerance=0.1,
            )
        )
        self.planner.warmup(enable_graph=False, num_warmup_iterations=1)
        self.q_start = self._joint_state(self.home_np)

    def _joint_state(self, positions: np.ndarray) -> JointState:
        q = np.asarray(positions, dtype=np.float32).reshape(1, len(JOINT_NAMES))
        return JointState.from_position(torch.tensor(q, device="cuda"), joint_names=JOINT_NAMES)

    def _goal_pose(self, position: np.ndarray, quat_xyzw: tuple[float, float, float, float]) -> GoalToolPose:
        qx, qy, qz, qw = quat_xyzw
        return GoalToolPose(
            tool_frames=["grasp_tf"],
            position=torch.tensor(
                [[[[[float(position[0]), float(position[1]), float(position[2])]]]]],
                device="cuda",
            ),
            quaternion=torch.tensor([[[[[float(qw), float(qx), float(qy), float(qz)]]]]], device="cuda"),
        )

    def _extract_plan_positions(self, result) -> np.ndarray:
        plan = result.get_interpolated_plan()
        positions = plan.position.reshape(-1, plan.position.shape[-1])[:, : len(JOINT_NAMES)]
        return positions.detach().cpu().numpy()

    @staticmethod
    def _anchor_segment_endpoints(
        positions: np.ndarray,
        start_positions: np.ndarray,
        goal_positions: np.ndarray,
    ) -> np.ndarray:
        anchored = np.asarray(positions, dtype=float)
        start = np.asarray(start_positions, dtype=float)
        goal = np.asarray(goal_positions, dtype=float)
        if anchored.size == 0:
            return np.vstack([start, goal])
        rows = [row.copy() for row in anchored]
        if np.linalg.norm(rows[0] - start) > 1e-6:
            rows.insert(0, start.copy())
        else:
            rows[0] = start.copy()
        if np.linalg.norm(rows[-1] - goal) > 1e-6:
            rows.append(goal.copy())
        else:
            rows[-1] = goal.copy()
        return np.asarray(rows, dtype=float)

    @staticmethod
    def _inset_hard_limit_targets(positions: np.ndarray) -> tuple[np.ndarray, str]:
        adjusted = np.asarray(positions, dtype=float).copy()
        notes = []
        for joint_name, (lower, upper) in CUROBO_MATCH_SOFT_LIMITS.items():
            if joint_name not in JOINT_NAMES:
                continue
            index = JOINT_NAMES.index(joint_name)
            value = float(adjusted[index])
            if value <= lower + CUROBO_MATCH_LIMIT_INSET_RAD:
                adjusted[index] = lower + CUROBO_MATCH_LIMIT_INSET_RAD
                notes.append(
                    f"{joint_name}:{math.degrees(value):.2f}->{math.degrees(adjusted[index]):.2f}deg"
                )
            elif value >= upper - CUROBO_MATCH_LIMIT_INSET_RAD:
                adjusted[index] = upper - CUROBO_MATCH_LIMIT_INSET_RAD
                notes.append(
                    f"{joint_name}:{math.degrees(value):.2f}->{math.degrees(adjusted[index]):.2f}deg"
                )
        return adjusted, ("; ".join(notes) if notes else "none")

    def _validate_mobile_base_guard(self, positions: np.ndarray, margin: float) -> tuple[bool, str]:
        q = torch.tensor(np.asarray(positions, dtype=np.float32), device="cuda")
        state = JointState.from_position(q, joint_names=JOINT_NAMES)
        kin = self.planner.compute_kinematics(state)
        spheres = getattr(kin, "robot_spheres", None)
        if spheres is not None and int(spheres.numel()) > 0:
            data = spheres.detach().cpu().numpy().reshape(-1, 4)
            data = data[data[:, 3] > 0.0]
        else:
            data = np.empty((0, 4), dtype=float)

        if data.size == 0:
            return self._validate_mobile_base_link_guard(state, margin)

        return self._validate_mobile_base_points(data[:, :3], data[:, 3], margin, "sphere")

    def _validate_mobile_base_link_guard(self, state: JointState, margin: float) -> tuple[bool, str]:
        kin = self.guard_kinematics.compute_kinematics(state)
        frame_names = list(kin.tool_poses.tool_frames)
        pose_positions = kin.tool_poses.position.detach().cpu().numpy()
        if pose_positions.shape[-2] != len(frame_names):
            return True, "mobile-base guard skipped: link FK frame count mismatch"

        missing = [name for name in GUARD_LINK_NAMES if name not in frame_names]
        if missing:
            return True, f"mobile-base guard skipped: missing FK frames {missing}"

        frame_positions = pose_positions.reshape(-1, len(frame_names), 3)
        guard_indices = [frame_names.index(name) for name in GUARD_LINK_NAMES]
        guard_positions = frame_positions[:, guard_indices, :]

        points: list[np.ndarray] = []
        radii: list[float] = []
        for frame_set in guard_positions:
            for name, point in zip(GUARD_LINK_NAMES, frame_set):
                radius = GUARD_POINT_RADII.get(name)
                if radius is None:
                    continue
                points.append(point)
                radii.append(float(radius))
            for idx in range(len(frame_set) - 1):
                p0 = frame_set[idx]
                p1 = frame_set[idx + 1]
                radius = ARM_SEGMENT_GUARD_RADIUS if idx < 6 else TOOL_SEGMENT_GUARD_RADIUS
                for alpha in (0.25, 0.5, 0.75):
                    points.append(p0 * (1.0 - alpha) + p1 * alpha)
                    radii.append(radius)

        if not points:
            return True, "mobile-base guard skipped: no link FK samples"
        return self._validate_mobile_base_points(np.asarray(points), np.asarray(radii), margin, "link-fk")

    def _validate_mobile_base_points(
        self,
        points: np.ndarray,
        radii: np.ndarray,
        margin: float,
        source: str,
    ) -> tuple[bool, str]:
        half = MOBILE_BASE_DIMS * 0.5 + float(margin)
        center = MOBILE_BASE_CENTER
        worst_clearance = float("inf")
        hit_count = 0
        for point, radius in zip(points, radii):
            x, y, z = point
            if radius <= 0.0:
                continue
            # The fixed base sits on the mobile platform by design; ignore only that central mount volume.
            if z < 0.14 and math.hypot(float(x), float(y)) < BASE_MOUNT_IGNORE_RADIUS:
                continue
            delta = np.abs(np.array([x, y, z], dtype=float) - center) - half
            outside = np.maximum(delta, 0.0)
            outside_distance = float(np.linalg.norm(outside))
            inside = bool(np.all(delta <= 0.0))
            clearance = -float(radius) if inside else outside_distance - float(radius)
            worst_clearance = min(worst_clearance, clearance)
            if inside or clearance < 0.0:
                hit_count += 1

        if hit_count:
            return False, (
                f"mobile-base guard rejected path: source={source} hits={hit_count} "
                f"worst_clearance={worst_clearance:.4f}m"
            )
        if worst_clearance == float("inf"):
            return True, f"mobile-base guard skipped: no active {source} samples checked"
        return True, f"mobile-base guard ok: source={source} min_clearance={worst_clearance:.4f}m"

    def _plan_to_pose(
        self,
        start_positions: np.ndarray,
        target_pos: np.ndarray,
        quat_xyzw: tuple[float, float, float, float],
        guard_enabled: bool,
        guard_margin: float,
    ) -> tuple[np.ndarray, float, str]:
        result = self.planner.plan_pose(self._goal_pose(target_pos, quat_xyzw), self._joint_state(start_positions))
        if result is None or not bool(result.success.any().item()):
            raise RuntimeError("cuRobo did not find a valid pose plan.")
        positions = self._extract_plan_positions(result)
        guard_message = "mobile-base guard disabled"
        if guard_enabled:
            ok, guard_message = self._validate_mobile_base_guard(positions, guard_margin)
            if not ok:
                raise RuntimeError(guard_message)
        return positions, float(result.solve_time), guard_message

    def _plan_to_joint(
        self,
        start_positions: np.ndarray,
        goal_positions: np.ndarray,
        guard_enabled: bool,
        guard_margin: float,
    ) -> tuple[np.ndarray, float, str]:
        result = self.planner.plan_cspace(
            self._joint_state(goal_positions),
            self._joint_state(start_positions),
            max_attempts=self.cspace_max_attempts,
        )
        if result is None or not bool(result.success.any().item()):
            raise RuntimeError("cuRobo did not find a valid joint-space plan.")
        positions = self._anchor_segment_endpoints(
            self._extract_plan_positions(result),
            start_positions,
            goal_positions,
        )
        guard_message = "mobile-base guard disabled"
        if guard_enabled:
            ok, guard_message = self._validate_mobile_base_guard(positions, guard_margin)
            if not ok:
                raise RuntimeError(guard_message)
        return positions, float(result.solve_time), guard_message

    def _twist_sequence(self, start_positions: np.ndarray, twist_deg: float) -> np.ndarray:
        q0 = np.asarray(start_positions, dtype=float).copy()
        seq = []
        for offset_deg in (0.0, twist_deg, 0.0, -twist_deg, 0.0):
            q = q0.copy()
            q[-1] = q0[-1] + math.radians(float(offset_deg))
            seq.append(q)
        return np.asarray(seq, dtype=float)

    @staticmethod
    def _concat_segments(*segments: np.ndarray) -> np.ndarray:
        merged: list[np.ndarray] = []
        for segment in segments:
            if segment is None or len(segment) == 0:
                continue
            segment = np.asarray(segment, dtype=float)
            if merged and np.allclose(merged[-1], segment[0], atol=1e-6):
                merged.extend(segment[1:])
            else:
                merged.extend(segment)
        if not merged:
            raise RuntimeError("No trajectory points were generated.")
        return np.asarray(merged, dtype=float)

    def plan_joint_waypoints(
        self,
        start_positions: np.ndarray,
        waypoint_positions: list[np.ndarray],
        guard_enabled: bool,
        guard_margin: float,
    ) -> tuple[np.ndarray, list[dict[str, object]]]:
        current = np.asarray(start_positions, dtype=float)
        segments: list[np.ndarray] = []
        reports: list[dict[str, object]] = []
        for index, waypoint in enumerate(waypoint_positions, start=1):
            planning_waypoint, limit_adjustment = self._inset_hard_limit_targets(
                np.asarray(waypoint, dtype=float),
            )
            segment, solve_time, guard_message = self._plan_to_joint(
                current,
                planning_waypoint,
                guard_enabled,
                guard_margin,
            )
            segments.append(segment)
            reports.append(
                {
                    "index": index,
                    "solve_time": solve_time,
                    "guard": guard_message,
                    "points": int(segment.shape[0]),
                    "limit_adjustment": limit_adjustment,
                }
            )
            current = segment[-1]
        return self._concat_segments(*segments), reports

    def plan(
        self,
        target_index: int,
        pregrasp_distance: float,
        tomato_z_spin_deg: float,
        taught_tomato_z_spin_deg: float,
        right_tomato_z_spin_offset_deg: float,
        left_tomato_z_spin_offset_deg: float,
        guard_enabled: bool,
        guard_margin: float,
    ) -> tuple[np.ndarray, np.ndarray, float, dict[str, object]]:
        b_pos, quat_xyzw, entry = target_b_pose(
            target_index,
            pregrasp_distance,
            tomato_z_spin_deg,
            taught_tomato_z_spin_deg,
            right_tomato_z_spin_offset_deg,
            left_tomato_z_spin_offset_deg,
        )
        positions, solve_time, guard_message = self._plan_to_pose(
            self.home_np,
            b_pos,
            quat_xyzw,
            guard_enabled,
            guard_margin,
        )
        entry = dict(entry)
        entry["mobile_base_guard"] = guard_message
        return positions, b_pos, solve_time, entry

    def plan_b_c_harvest_home(
        self,
        target_index: int,
        pregrasp_distance: float,
        tomato_z_spin_deg: float,
        taught_tomato_z_spin_deg: float,
        right_tomato_z_spin_offset_deg: float,
        left_tomato_z_spin_offset_deg: float,
        guard_enabled: bool,
        guard_margin: float,
        twist_deg: float,
    ) -> tuple[np.ndarray, dict[str, object]]:
        b_pos, c_pos, quat_xyzw, entry = target_b_c_pose(
            target_index,
            pregrasp_distance,
            tomato_z_spin_deg,
            taught_tomato_z_spin_deg,
            right_tomato_z_spin_offset_deg,
            left_tomato_z_spin_offset_deg,
        )
        b_plan, b_solve, b_guard = self._plan_to_pose(
            self.home_np,
            b_pos,
            quat_xyzw,
            guard_enabled,
            guard_margin,
        )
        c_plan, c_solve, c_guard = self._plan_to_pose(
            b_plan[-1],
            c_pos,
            quat_xyzw,
            guard_enabled,
            guard_margin,
        )
        twist_plan = self._twist_sequence(c_plan[-1], twist_deg)
        twist_guard = "mobile-base guard disabled"
        if guard_enabled:
            ok, twist_guard = self._validate_mobile_base_guard(twist_plan, guard_margin)
            if not ok:
                raise RuntimeError(twist_guard)
        home_plan, home_solve, home_guard = self._plan_to_joint(
            twist_plan[-1],
            self.home_np,
            guard_enabled,
            guard_margin,
        )
        full_plan = self._concat_segments(b_plan, c_plan, twist_plan, home_plan)
        info = dict(entry)
        info.update(
            {
                "B": b_pos,
                "C": c_pos,
                "B_solve_time": b_solve,
                "C_solve_time": c_solve,
                "home_solve_time": home_solve,
                "B_guard": b_guard,
                "C_guard": c_guard,
                "twist_guard": twist_guard,
                "home_guard": home_guard,
                "points": int(full_plan.shape[0]),
            }
        )
        return full_plan, info


class CuroboBPoseGui:
    def __init__(self, root: tk.Tk, repo_root: Path) -> None:
        self.root = root
        self.repo_root = repo_root
        self.root.title("cuRobo Tomato B-Pose Replay")
        self.root.geometry("960x600")

        self.worker_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.planner: ReusableCuroboBPosePlanner | None = None
        self.replay_node: CuroboReplay | None = None
        self.tf_node = None
        self.tf_buffer: Buffer | None = None
        self.tf_listener: TransformListener | None = None
        self.cartesian_path_client = None
        self.fk_client = None
        self.last_plan: np.ndarray | None = None
        self.planner_config: tuple[int, int, int] | None = None
        self.busy = False
        self.rail_running = False
        self.rail_stop_requested = threading.Event()
        self.robot_y_offset_m = 0.0

        self.target_index = tk.IntVar(value=0)
        self.duration_sec = tk.StringVar(value="2.0")
        self.pregrasp_distance = tk.StringVar(value="0.05")
        self.tomato_z_spin_deg = tk.StringVar(value="0.0")
        self.taught_tomato_z_spin_deg = tk.StringVar(value="-40.0")
        self.right_offset_deg = tk.StringVar(value="-30.0")
        self.left_offset_deg = tk.StringVar(value="250.0")
        self.mobile_base_guard = tk.BooleanVar(value=True)
        self.mobile_base_margin_m = tk.StringVar(value="0.02")
        self.harvest_twist_deg = tk.StringVar(value="90.0")
        self.curobo_cspace_attempts = tk.StringVar(value=str(DEFAULT_CUROBO_CSPACE_MAX_ATTEMPTS))
        self.curobo_ik_seeds = tk.StringVar(value=str(DEFAULT_CUROBO_IK_SEEDS))
        self.curobo_trajopt_seeds = tk.StringVar(value=str(DEFAULT_CUROBO_TRAJOPT_SEEDS))
        self.robot_y_target_m = tk.StringVar(value="0.0")
        self.rail_start_m = tk.StringVar(value=f"{RAIL_START_Y_M:.1f}")
        self.rail_end_m = tk.StringVar(value=f"{RAIL_END_Y_M:.1f}")
        self.rail_step_m = tk.StringVar(value="0.3")
        self.rail_use_cartesian = tk.BooleanVar(value=True)
        self.rail_use_curobo = tk.BooleanVar(value=True)
        self.rail_current_y = tk.StringVar(value=f"{self.robot_y_offset_m:.2f}m")

        self._build_ui()
        self.root.after(100, self._poll_worker_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        target_frame = ttk.LabelFrame(outer, text="Tomato Target")
        target_frame.pack(fill="x", pady=(0, 8))
        for idx in range(8):
            ttk.Radiobutton(
                target_frame,
                text=str(idx),
                variable=self.target_index,
                value=idx,
            ).grid(row=0, column=idx, padx=6, pady=6, sticky="w")

        params = ttk.LabelFrame(outer, text="Planning Parameters")
        params.pack(fill="x", pady=(0, 8))
        self._entry(params, "Duration sec", self.duration_sec, 0, "Replay speed only. Try 1.5-4.0.")
        self._entry(params, "B distance m", self.pregrasp_distance, 1, "Distance behind grasp pose on tomato Y axis.")
        self._entry(params, "Stem spin deg", self.tomato_z_spin_deg, 2, "Whole main-vine spin angle.")
        self._entry(params, "Taught spin deg", self.taught_tomato_z_spin_deg, 3, "Base taught tomato frame spin.")
        self._entry(params, "Right offset deg", self.right_offset_deg, 4, "Right tomato local spin offset.")
        self._entry(params, "Left offset deg", self.left_offset_deg, 5, "Left tomato local spin offset.")
        ttk.Checkbutton(
            params,
            text="mobile base guard",
            variable=self.mobile_base_guard,
        ).grid(row=6, column=0, padx=(6, 4), pady=3, sticky="w")
        self._entry(params, "Guard margin m", self.mobile_base_margin_m, 7, "Extra clearance around the mobile base box.")
        self._entry(params, "Harvest twist deg", self.harvest_twist_deg, 8, "Post-grasp spin amount before returning home.")
        self._speed_entries(params, 9)

        rail = ttk.LabelFrame(outer, text="Rail Harvest")
        rail.pack(fill="x", pady=(0, 8))
        ttk.Label(rail, text="Robot Y m").grid(row=0, column=0, padx=(6, 4), pady=4, sticky="w")
        ttk.Entry(rail, textvariable=self.robot_y_target_m, width=8).grid(
            row=0, column=1, padx=4, pady=4, sticky="w"
        )
        self.robot_move_button = ttk.Button(rail, text="Move Robot Y", command=self.move_robot_y_offset)
        self.robot_move_button.grid(row=0, column=2, padx=4, pady=4, sticky="ew")
        ttk.Label(rail, text="current").grid(row=0, column=3, padx=(12, 2), pady=4, sticky="e")
        ttk.Label(rail, textvariable=self.rail_current_y).grid(row=0, column=4, padx=(2, 6), pady=4, sticky="w")

        ttk.Label(rail, text="Start m").grid(row=1, column=0, padx=(6, 4), pady=4, sticky="w")
        ttk.Entry(rail, textvariable=self.rail_start_m, width=8).grid(row=1, column=1, padx=4, pady=4, sticky="w")
        ttk.Label(rail, text="End m").grid(row=1, column=2, padx=(10, 4), pady=4, sticky="w")
        ttk.Entry(rail, textvariable=self.rail_end_m, width=8).grid(row=1, column=3, padx=4, pady=4, sticky="w")
        ttk.Label(rail, text="Step m").grid(row=1, column=4, padx=(10, 4), pady=4, sticky="w")
        ttk.Entry(rail, textvariable=self.rail_step_m, width=8).grid(row=1, column=5, padx=4, pady=4, sticky="w")

        ttk.Checkbutton(rail, text="cartesian", variable=self.rail_use_cartesian).grid(
            row=2, column=0, padx=8, pady=4, sticky="w"
        )
        ttk.Checkbutton(rail, text="curobo", variable=self.rail_use_curobo).grid(
            row=2, column=1, padx=8, pady=4, sticky="w"
        )
        self.rail_start_button = ttk.Button(rail, text="레일 수확 시작", command=self.start_rail_harvest)
        self.rail_stop_button = ttk.Button(rail, text="정지", command=self.stop_rail_harvest, state="disabled")
        self.rail_start_button.grid(row=2, column=2, columnspan=2, padx=4, pady=4, sticky="ew")
        self.rail_stop_button.grid(row=2, column=4, columnspan=2, padx=4, pady=4, sticky="ew")
        rail.columnconfigure(2, weight=1)
        rail.columnconfigure(3, weight=1)
        rail.columnconfigure(5, weight=1)

        buttons = ttk.LabelFrame(outer, text="Actions")
        buttons.pack(fill="x", pady=(0, 8))
        self.warmup_button = ttk.Button(buttons, text="Warmup / Reload cuRobo", command=self.warmup)
        self.plan_button = ttk.Button(buttons, text="Plan Only", command=self.plan_only)
        self.execute_button = ttk.Button(buttons, text="Execute Last Plan", command=self.execute_last_plan)
        self.plan_execute_button = ttk.Button(buttons, text="Plan + Execute", command=self.plan_and_execute)
        self.cartesian_hab_button = ttk.Button(buttons, text="Cartesian H->A->B", command=self.cartesian_h_a_b)
        self.cartesian_harvest_button = ttk.Button(
            buttons,
            text="Cartesian H->A->B->C Harvest Home",
            command=self.cartesian_h_a_b_c_harvest_home,
        )
        self.curobo_match_hab_button = ttk.Button(
            buttons,
            text="cuRobo Match H->A->B",
            command=self.curobo_match_cartesian_h_a_b,
        )
        self.curobo_match_harvest_button = ttk.Button(
            buttons,
            text="cuRobo H->A->B + Cart B->C Harvest Home",
            command=self.curobo_match_h_a_b_c_harvest_home,
        )
        self.harvest_button = ttk.Button(buttons, text="B->C Harvest Home", command=self.plan_harvest_home)
        self.home_button = ttk.Button(buttons, text="Home", command=self.home)
        action_rows = (
            (self.warmup_button, self.home_button),
            (self.plan_button, self.execute_button, self.plan_execute_button),
            (self.cartesian_hab_button, self.cartesian_harvest_button),
            (self.curobo_match_hab_button,),
            (self.harvest_button, self.curobo_match_harvest_button),
        )
        for row, row_buttons in enumerate(action_rows):
            for column, button in enumerate(row_buttons):
                button.grid(row=row, column=column, padx=4, pady=3, sticky="ew")
        for column in range(3):
            buttons.columnconfigure(column, weight=1, uniform="actions")

        self.status = ttk.Label(outer, text="cuRobo is not warmed up.", anchor="w")
        self.status.pack(fill="x", pady=(0, 4))

        log_frame = ttk.LabelFrame(outer, text="Status Log")
        log_frame.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_frame, height=16, wrap="word")
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _entry(self, parent: ttk.Frame, label: str, variable: tk.StringVar, row: int, hint: str) -> None:
        ttk.Label(parent, text=label, width=18).grid(row=row, column=0, padx=(6, 4), pady=3, sticky="w")
        ttk.Entry(parent, textvariable=variable, width=12).grid(row=row, column=1, padx=4, pady=3, sticky="w")
        ttk.Label(parent, text=hint).grid(row=row, column=2, padx=8, pady=3, sticky="w")

    def _speed_entries(self, parent: ttk.Frame, row: int) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=0, columnspan=3, padx=(6, 4), pady=3, sticky="ew")
        ttk.Label(frame, text="cuRobo speed", width=18).pack(side="left")
        for label, variable in (
            ("attempts", self.curobo_cspace_attempts),
            ("IK", self.curobo_ik_seeds),
            ("traj", self.curobo_trajopt_seeds),
        ):
            ttk.Label(frame, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(frame, textvariable=variable, width=6).pack(side="left")
        ttk.Label(frame, text="lower=faster; try 4-8 / 16-32 / 2-4").pack(side="left", padx=(10, 0))

    def log(self, text: str) -> None:
        self.log_text.insert("end", text.rstrip() + "\n")
        self.log_text.see("end")

    def set_busy(self, busy: bool, status: str | None = None) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        for button in (
            self.warmup_button,
            self.plan_button,
            self.execute_button,
            self.plan_execute_button,
            self.cartesian_hab_button,
            self.cartesian_harvest_button,
            self.curobo_match_hab_button,
            self.curobo_match_harvest_button,
            self.harvest_button,
            self.home_button,
            self.robot_move_button,
            self.rail_start_button,
        ):
            button.configure(state=state)
        self.rail_stop_button.configure(state="normal" if busy and self.rail_running else "disabled")
        if status:
            self.status.configure(text=status)

    def _numbers(
        self,
        target_override: int | None = None,
    ) -> tuple[int, float, float, float, float, float, float, bool, float, float]:
        return (
            int(self.target_index.get()) if target_override is None else int(target_override),
            float(self.pregrasp_distance.get()),
            float(self.tomato_z_spin_deg.get()),
            float(self.taught_tomato_z_spin_deg.get()),
            float(self.right_offset_deg.get()),
            float(self.left_offset_deg.get()),
            float(self.duration_sec.get()),
            bool(self.mobile_base_guard.get()),
            float(self.mobile_base_margin_m.get()),
            float(self.harvest_twist_deg.get()),
        )

    def _planner_numbers(self) -> tuple[int, int, int]:
        cspace_attempts = max(1, int(float(self.curobo_cspace_attempts.get())))
        ik_seeds = max(1, int(float(self.curobo_ik_seeds.get())))
        trajopt_seeds = max(1, int(float(self.curobo_trajopt_seeds.get())))
        return cspace_attempts, ik_seeds, trajopt_seeds

    @staticmethod
    def _nearest_vine_row_offset(robot_y_offset: float) -> float:
        if RAIL_ROW_SPACING_Y_M < 1e-9:
            return RAIL_START_Y_M
        raw_index = round((float(robot_y_offset) - RAIL_START_Y_M) / RAIL_ROW_SPACING_Y_M)
        row_y = RAIL_START_Y_M + raw_index * RAIL_ROW_SPACING_Y_M
        return min(RAIL_END_Y_M, max(RAIL_START_Y_M, row_y))

    def _target_base_y_shift(self) -> float:
        return self._nearest_vine_row_offset(self.robot_y_offset_m) - float(self.robot_y_offset_m)

    def _rail_offsets(self, start_m: float, end_m: float, step_m: float) -> list[float]:
        step = abs(float(step_m))
        if step < 1e-6:
            raise ValueError("Rail step must be greater than 0.")
        offsets: list[float] = []
        start = float(start_m)
        end = float(end_m)
        if abs(start - end) < 1e-9:
            return [round(start, 4)]
        direction = 1.0 if end > start else -1.0
        value = start
        if direction > 0:
            while value < end - 1e-9:
                offsets.append(round(value, 4))
                value += step
        else:
            while value > end + 1e-9:
                offsets.append(round(value, 4))
                value -= step
        if not offsets or abs(offsets[-1] - end) > 1e-9:
            offsets.append(round(end, 4))
        return offsets

    def _run_worker(self, label: str, fn) -> None:
        if self.busy:
            self.log("Busy. Wait for the current command to finish.")
            return
        self.set_busy(True, f"{label} ...")

        def wrapped() -> None:
            try:
                result = fn()
                self.worker_queue.put(("ok", (label, result)))
            except Exception as exc:  # noqa: BLE001 - surface GUI command failures.
                self.worker_queue.put(("error", (label, exc)))

        threading.Thread(target=wrapped, daemon=True).start()

    def _ensure_planner(self) -> ReusableCuroboBPosePlanner:
        cspace_attempts, ik_seeds, trajopt_seeds = self._planner_numbers()
        requested_config = (cspace_attempts, ik_seeds, trajopt_seeds)
        if self.planner is None or self.planner_config != requested_config:
            start = time.monotonic()
            if self.planner is not None:
                self.worker_queue.put(
                    (
                        "log",
                        "cuRobo speed parameters changed; reloading planner "
                        f"attempts={cspace_attempts} ik_seeds={ik_seeds} trajopt_seeds={trajopt_seeds}.",
                    )
                )
            self.planner = ReusableCuroboBPosePlanner(
                self.repo_root,
                cspace_max_attempts=cspace_attempts,
                num_ik_seeds=ik_seeds,
                num_trajopt_seeds=trajopt_seeds,
            )
            self.planner_config = requested_config
            self.worker_queue.put(
                (
                    "log",
                    "cuRobo warmup complete "
                    f"attempts={cspace_attempts} ik_seeds={ik_seeds} trajopt_seeds={trajopt_seeds} "
                    f"in {time.monotonic() - start:.3f}s.",
                )
            )
        return self.planner

    def _ensure_replay_node(self) -> CuroboReplay:
        if self.replay_node is None:
            self.replay_node = CuroboReplay("/fake_ur5_controller/follow_joint_trajectory")
        return self.replay_node

    def _ensure_cartesian_path_client(self):
        if self.cartesian_path_client is None:
            self.cartesian_path_client = self._ensure_replay_node().create_client(
                GetCartesianPath,
                "compute_cartesian_path",
            )
        return self.cartesian_path_client

    def _ensure_fk_client(self):
        if self.fk_client is None:
            self.fk_client = self._ensure_replay_node().create_client(
                GetPositionFK,
                "compute_fk",
            )
        return self.fk_client

    def _ensure_tf_listener(self) -> None:
        if self.tf_buffer is None:
            self.tf_node = rclpy.create_node("curobo_b_pose_gui_tf_listener")
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self.tf_node, spin_thread=True)

    def _current_cartesian_link_pose_from_tf(self, timeout_sec: float = 2.0) -> Pose:
        self._ensure_tf_listener()
        assert self.tf_buffer is not None
        deadline = time.monotonic() + max(0.0, timeout_sec)
        last_exception: TransformException | None = None
        transform = None
        while rclpy.ok():
            remaining = deadline - time.monotonic()
            try:
                transform = self.tf_buffer.lookup_transform(
                    CARTESIAN_BASE_FRAME,
                    CARTESIAN_LINK_NAME,
                    Time(),
                    timeout=Duration(seconds=min(0.10, max(0.0, remaining))),
                )
                break
            except TransformException as exc:
                last_exception = exc
                if remaining <= 0.0:
                    break
                time.sleep(min(0.05, max(0.0, remaining)))

        if transform is None:
            raise RuntimeError(
                f"Could not look up current {CARTESIAN_BASE_FRAME}->{CARTESIAN_LINK_NAME} TF: {last_exception}"
            )

        pose = Pose()
        pose.position.x = float(transform.transform.translation.x)
        pose.position.y = float(transform.transform.translation.y)
        pose.position.z = float(transform.transform.translation.z)
        pose.orientation.x = float(transform.transform.rotation.x)
        pose.orientation.y = float(transform.transform.rotation.y)
        pose.orientation.z = float(transform.transform.rotation.z)
        pose.orientation.w = float(transform.transform.rotation.w)
        return pose

    def _read_current_joint_state(self, timeout_sec: float = 3.0) -> RosJointState:
        node = self._ensure_replay_node()
        holder: dict[str, RosJointState] = {}

        def callback(msg: RosJointState) -> None:
            holder["msg"] = msg

        subscription = node.create_subscription(RosJointState, "/joint_states", callback, 10)
        deadline = time.monotonic() + max(0.0, timeout_sec)
        try:
            while rclpy.ok() and "msg" not in holder and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
        finally:
            node.destroy_subscription(subscription)
        if "msg" not in holder:
            raise RuntimeError("No /joint_states sample was received for Cartesian H pose.")
        return holder["msg"]

    def _joint_state_msg_to_positions(self, msg: RosJointState) -> np.ndarray:
        by_name = {name: float(value) for name, value in zip(msg.name, msg.position)}
        missing = [name for name in JOINT_NAMES if name not in by_name]
        if missing:
            raise RuntimeError(f"/joint_states is missing required joints: {missing}")
        return np.array([by_name[name] for name in JOINT_NAMES], dtype=float)

    def _grasp_pose_from_joint_positions(self, planner: ReusableCuroboBPosePlanner, positions: np.ndarray) -> Pose:
        state = planner._joint_state(positions)
        kin = planner.guard_kinematics.compute_kinematics(state)
        frame_names = list(kin.tool_poses.tool_frames)
        if CARTESIAN_LINK_NAME not in frame_names:
            raise RuntimeError(f"cuRobo FK did not return {CARTESIAN_LINK_NAME}")
        pose_positions = kin.tool_poses.position.detach().cpu().numpy().reshape(-1, len(frame_names), 3)
        pose_quaternions = kin.tool_poses.quaternion.detach().cpu().numpy().reshape(-1, len(frame_names), 4)
        frame_index = frame_names.index(CARTESIAN_LINK_NAME)
        pose = Pose()
        xyz = pose_positions[0, frame_index]
        quat_wxyz = pose_quaternions[0, frame_index]
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.w = float(quat_wxyz[0])
        pose.orientation.x = float(quat_wxyz[1])
        pose.orientation.y = float(quat_wxyz[2])
        pose.orientation.z = float(quat_wxyz[3])
        return pose

    @staticmethod
    def _pose_from_xyz_quat(xyz: np.ndarray, quat_xyzw: tuple[float, float, float, float]) -> Pose:
        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.x = float(quat_xyzw[0])
        pose.orientation.y = float(quat_xyzw[1])
        pose.orientation.z = float(quat_xyzw[2])
        pose.orientation.w = float(quat_xyzw[3])
        return pose

    def _cartesian_a_pose(
        self,
        h_pose: Pose,
        b_pos: np.ndarray,
        quat_xyzw,
        approach_axis: np.ndarray,
    ) -> Pose:
        approach_axis = np.array(approach_axis, dtype=float)
        axis_xy = np.array([approach_axis[0], approach_axis[1]], dtype=float)
        norm = float(np.linalg.norm(axis_xy))
        if norm < 1e-9:
            h_xyz = np.array([h_pose.position.x, h_pose.position.y, h_pose.position.z], dtype=float)
            a_xyz = h_xyz + (np.array(b_pos, dtype=float) - h_xyz) * CARTESIAN_A_FRACTION
            a_xyz[2] = float(b_pos[2])
            return self._pose_from_xyz_quat(a_xyz, quat_xyzw)

        axis_xy = axis_xy / norm
        perpendicular_xy = np.array([-axis_xy[1], axis_xy[0]], dtype=float)
        h_xy = np.array([h_pose.position.x, h_pose.position.y], dtype=float)
        b_xy = np.array([b_pos[0], b_pos[1]], dtype=float)
        h_from_b = h_xy - b_xy
        perpendicular_offset = float(np.dot(h_from_b, perpendicular_xy)) * CARTESIAN_A_FRACTION
        if abs(perpendicular_offset) < 1e-4:
            perpendicular_offset = CARTESIAN_LANE_DISTANCE

        a_xyz = np.array(b_pos, dtype=float)
        a_xyz[0:2] = b_xy + perpendicular_xy * perpendicular_offset
        a_xyz[2] = float(b_pos[2])
        return self._pose_from_xyz_quat(a_xyz, quat_xyzw)

    @staticmethod
    def _retime_joint_trajectory(trajectory: JointTrajectory, duration_sec: float) -> None:
        points = list(trajectory.points)
        if not points:
            return
        step_duration = float(duration_sec) / max(1, len(points) - 1)
        joint_count = len(trajectory.joint_names)
        for index, point in enumerate(points):
            t = index * step_duration
            point.time_from_start.sec = int(t)
            point.time_from_start.nanosec = int((t - int(t)) * 1_000_000_000)
            if len(point.velocities) != joint_count:
                point.velocities = [0.0] * joint_count
            if len(point.accelerations) != joint_count:
                point.accelerations = [0.0] * joint_count

    def _execute_robot_trajectory(self, trajectory: JointTrajectory, timeout_padding_sec: float = 10.0) -> bool:
        node = self._ensure_replay_node()
        if not node.client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("FollowJointTrajectory action server was not found. Start RViz first.")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        future = node.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
        handle = future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("Cartesian H->A->B trajectory goal was rejected.")
        duration_sec = 0.0
        if trajectory.points:
            stamp = trajectory.points[-1].time_from_start
            duration_sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future, timeout_sec=duration_sec + timeout_padding_sec)
        result = result_future.result()
        if result is None:
            raise RuntimeError("No trajectory result received for Cartesian H->A->B.")
        ok = result.result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        if not ok:
            raise RuntimeError(f"Cartesian H->A->B execution failed: {result.result.error_string!r}")
        return True

    def _robot_trajectory_to_numpy(self, trajectory: JointTrajectory) -> np.ndarray | None:
        index_by_name = {name: index for index, name in enumerate(trajectory.joint_names)}
        if any(name not in index_by_name for name in JOINT_NAMES):
            return None
        rows = []
        for point in trajectory.points:
            rows.append([float(point.positions[index_by_name[name]]) for name in JOINT_NAMES])
        return np.array(rows, dtype=float) if rows else None

    @staticmethod
    def _joint_trajectory_duration_sec(trajectory: JointTrajectory) -> float:
        if not trajectory.points:
            return 0.0
        stamp = trajectory.points[-1].time_from_start
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    @staticmethod
    def _joint_trajectory_total_path_deg(trajectory: JointTrajectory) -> float:
        index_by_name = {name: index for index, name in enumerate(trajectory.joint_names)}
        present_names = [name for name in JOINT_NAMES if name in index_by_name]
        if len(trajectory.points) < 2 or not present_names:
            return 0.0
        total = 0.0
        previous = trajectory.points[0]
        for point in trajectory.points[1:]:
            for name in present_names:
                index = index_by_name[name]
                total += abs(float(point.positions[index]) - float(previous.positions[index]))
            previous = point
        return math.degrees(total)

    def _execute_numpy_plan_with_segment_times(
        self,
        joint_positions: np.ndarray,
        segment_end_indices_and_times: list[tuple[int, float]],
        timeout_padding_sec: float = 10.0,
    ) -> bool:
        node = self._ensure_replay_node()
        if not node.client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("FollowJointTrajectory action server was not found. Start RViz first.")

        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)
        times = [0.0] * int(joint_positions.shape[0])
        start_index = 0
        start_time = 0.0
        for end_index, end_time in segment_end_indices_and_times:
            end_index = min(max(int(end_index), start_index), len(times) - 1)
            end_time = max(float(end_time), start_time)
            span = max(1, end_index - start_index)
            for index in range(start_index, end_index + 1):
                alpha = float(index - start_index) / float(span)
                times[index] = start_time + (end_time - start_time) * alpha
            start_index = end_index
            start_time = end_time
        for index in range(start_index, len(times)):
            times[index] = start_time

        for positions, t in zip(joint_positions, times):
            point = JointTrajectoryPoint()
            point.positions = [float(x) for x in positions]
            point.velocities = [0.0] * len(JOINT_NAMES)
            point.accelerations = [0.0] * len(JOINT_NAMES)
            point.time_from_start.sec = int(t)
            point.time_from_start.nanosec = int((t - int(t)) * 1_000_000_000)
            trajectory.points.append(point)

        self._ensure_replay_node().get_logger().info(
            f"Sending segmented joint trajectory: points={len(trajectory.points)} duration={times[-1]:.2f}s"
        )
        return self._execute_robot_trajectory(trajectory, timeout_padding_sec=timeout_padding_sec)

    def _current_cartesian_start(self) -> tuple[RosJointState, np.ndarray, Pose, str]:
        current_joint_state = self._read_current_joint_state()
        current_positions = self._joint_state_msg_to_positions(current_joint_state)
        try:
            h_pose = self._current_cartesian_link_pose_from_tf()
            h_source = "tf"
        except RuntimeError as exc:
            planner = self._ensure_planner()
            h_pose = self._grasp_pose_from_joint_positions(planner, current_positions)
            h_source = f"curobo_fk_fallback({exc})"
        return current_joint_state, current_positions, h_pose, h_source

    def _current_cartesian_start_from_curobo_fk(
        self,
        planner: ReusableCuroboBPosePlanner,
    ) -> tuple[RosJointState, np.ndarray, Pose, str]:
        current_joint_state = self._read_current_joint_state()
        current_positions = self._joint_state_msg_to_positions(current_joint_state)
        h_pose = self._grasp_pose_from_joint_positions(planner, current_positions)
        return current_joint_state, current_positions, h_pose, "curobo_fk"

    def _compute_cartesian_hab_candidates(
        self,
        h_pose: Pose,
        h_source: str,
        target: int,
        distance: float,
        stem_spin: float,
        taught_spin: float,
        right_offset: float,
        left_offset: float,
        log_label: str,
        base_y_shift: float = 0.0,
    ) -> list[dict[str, object]]:
        client = self._ensure_cartesian_path_client()
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("compute_cartesian_path service was not found. Start MoveIt/RViz first.")

        h_xyz = np.array([h_pose.position.x, h_pose.position.y, h_pose.position.z], dtype=float)
        valid_candidates: list[dict[str, object]] = []
        last_error = ""
        for gripper_x_sign in CARTESIAN_CANDIDATE_GRIPPER_X_SIGNS:
            b_pos, _c_pos, quat_xyzw, entry = target_b_c_pose(
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                approach_sign=1.0,
                gripper_x_sign=gripper_x_sign,
                base_y_shift=base_y_shift,
            )
            tomato_rotation = np.array(entry["tomato_rotation"], dtype=float)
            approach_axis = float(entry.get("approach_sign", 1.0)) * tomato_rotation[:, 1]
            a_pose = self._cartesian_a_pose(h_pose, b_pos, quat_xyzw, approach_axis)
            b_pose = self._pose_from_xyz_quat(b_pos, quat_xyzw)

            request = GetCartesianPath.Request()
            request.header.frame_id = CARTESIAN_BASE_FRAME
            request.header.stamp = self._ensure_replay_node().get_clock().now().to_msg()
            # Match moveit_harvest_sequence.py: let MoveIt use its current state monitor.
            request.start_state.is_diff = True
            request.group_name = CARTESIAN_GROUP_NAME
            request.link_name = CARTESIAN_LINK_NAME
            request.waypoints = [a_pose, b_pose]
            request.max_step = CARTESIAN_MAX_STEP
            request.jump_threshold = 0.0
            request.prismatic_jump_threshold = 0.0
            request.revolute_jump_threshold = 0.0
            request.avoid_collisions = True

            future = client.call_async(request)
            rclpy.spin_until_future_complete(self._ensure_replay_node(), future, timeout_sec=8.0)
            if not future.done():
                raise RuntimeError("compute_cartesian_path did not return within 8.0s.")
            response = future.result()
            if response is None:
                raise RuntimeError("compute_cartesian_path returned no response.")

            trajectory = response.solution.joint_trajectory
            point_count = len(trajectory.points)
            fraction = float(response.fraction)
            success = response.error_code.val == 1 and fraction >= CARTESIAN_FRACTION_THRESHOLD and point_count > 0
            duration_sec = self._joint_trajectory_duration_sec(trajectory)
            path_deg = self._joint_trajectory_total_path_deg(trajectory)
            a_xyz = np.array([a_pose.position.x, a_pose.position.y, a_pose.position.z], dtype=float)
            b_xyz = np.array([b_pose.position.x, b_pose.position.y, b_pose.position.z], dtype=float)
            self.worker_queue.put(
                (
                    "log",
                    f"{log_label} candidate "
                    f"idx={entry['index']} side={entry['side']} "
                    f"gripper_x_sign={gripper_x_sign:+.0f} success={success} "
                    f"error_code={response.error_code.val} fraction={fraction:.3f}/{CARTESIAN_FRACTION_THRESHOLD:.3f} "
                    f"points={point_count} duration={duration_sec:.3f}s path={path_deg:.1f}deg "
                    f"H_source={h_source} "
                    f"H=({h_xyz[0]:.4f},{h_xyz[1]:.4f},{h_xyz[2]:.4f}) "
                    f"A=({a_xyz[0]:.4f},{a_xyz[1]:.4f},{a_xyz[2]:.4f}) "
                    f"B=({b_xyz[0]:.4f},{b_xyz[1]:.4f},{b_xyz[2]:.4f})",
                )
            )
            if not success:
                last_error = (
                    f"gripper_x_sign={gripper_x_sign:+.0f} "
                    f"error_code={response.error_code.val} fraction={fraction:.3f} points={point_count}"
                )
                continue
            valid_candidates.append(
                {
                    "entry": entry,
                    "trajectory": trajectory,
                    "a_pose": a_pose,
                    "b_pose": b_pose,
                    "duration_sec": duration_sec,
                    "point_count": point_count,
                    "path_deg": path_deg,
                    "gripper_x_sign": gripper_x_sign,
                }
            )

        if not valid_candidates:
            raise RuntimeError(f"{log_label} path failed for all gripper_x_sign candidates. " + last_error)
        return valid_candidates

    def _compute_cartesian_segment_from_joint_start(
        self,
        start_positions: np.ndarray,
        waypoints: list[Pose],
        log_label: str,
    ) -> JointTrajectory:
        client = self._ensure_cartesian_path_client()
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("compute_cartesian_path service was not found. Start MoveIt/RViz first.")

        request = GetCartesianPath.Request()
        request.header.frame_id = CARTESIAN_BASE_FRAME
        request.header.stamp = self._ensure_replay_node().get_clock().now().to_msg()
        request.start_state.is_diff = False
        request.start_state.joint_state.name = list(JOINT_NAMES)
        request.start_state.joint_state.position = [float(value) for value in start_positions]
        request.group_name = CARTESIAN_GROUP_NAME
        request.link_name = CARTESIAN_LINK_NAME
        request.waypoints = waypoints
        request.max_step = CARTESIAN_MAX_STEP
        request.jump_threshold = 0.0
        request.prismatic_jump_threshold = 0.0
        request.revolute_jump_threshold = 0.0
        request.avoid_collisions = True

        future = client.call_async(request)
        rclpy.spin_until_future_complete(self._ensure_replay_node(), future, timeout_sec=8.0)
        if not future.done():
            raise RuntimeError(f"{log_label} compute_cartesian_path did not return within 8.0s.")
        response = future.result()
        if response is None:
            raise RuntimeError(f"{log_label} compute_cartesian_path returned no response.")

        trajectory = response.solution.joint_trajectory
        point_count = len(trajectory.points)
        fraction = float(response.fraction)
        success = response.error_code.val == 1 and fraction >= CARTESIAN_FRACTION_THRESHOLD and point_count > 0
        self.worker_queue.put(
            (
                "log",
                f"{log_label} Cartesian segment success={success} "
                f"error_code={response.error_code.val} fraction={fraction:.3f}/{CARTESIAN_FRACTION_THRESHOLD:.3f} "
                f"points={point_count} duration={self._joint_trajectory_duration_sec(trajectory):.3f}s "
                f"path={self._joint_trajectory_total_path_deg(trajectory):.1f}deg",
            )
        )
        if not success:
            raise RuntimeError(
                f"{log_label} Cartesian segment failed: error_code={response.error_code.val} "
                f"fraction={fraction:.3f} points={point_count}"
            )
        return trajectory

    @staticmethod
    def _select_cartesian_hab_candidate(candidates: list[dict[str, object]]) -> dict[str, object]:
        return min(
            candidates,
            key=lambda item: (
                float(item["duration_sec"]) if float(item["duration_sec"]) > 0.0 else float(item["point_count"]),
                float(item["path_deg"]),
            ),
        )

    def _cartesian_link_positions_from_joint_plan(
        self,
        planner: ReusableCuroboBPosePlanner,
        positions: np.ndarray,
    ) -> np.ndarray:
        q = torch.tensor(np.asarray(positions, dtype=np.float32), device="cuda")
        state = JointState.from_position(q, joint_names=JOINT_NAMES)
        kin = planner.guard_kinematics.compute_kinematics(state)
        frame_names = list(kin.tool_poses.tool_frames)
        if CARTESIAN_LINK_NAME not in frame_names:
            raise RuntimeError(f"cuRobo FK did not return {CARTESIAN_LINK_NAME}")
        pose_positions = kin.tool_poses.position.detach().cpu().numpy().reshape(-1, len(frame_names), 3)
        frame_index = frame_names.index(CARTESIAN_LINK_NAME)
        return pose_positions[:, frame_index, :]

    def _nearest_joint_state_to_pose(
        self,
        planner: ReusableCuroboBPosePlanner,
        positions: np.ndarray,
        pose: Pose,
    ) -> tuple[np.ndarray, int, float]:
        link_positions = self._cartesian_link_positions_from_joint_plan(planner, positions)
        target_xyz = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
        distances = np.linalg.norm(link_positions - target_xyz.reshape(1, 3), axis=1)
        index = int(np.argmin(distances))
        return np.asarray(positions[index], dtype=float), index, float(distances[index])

    def _moveit_fk_positions_for_joint_plan(self, positions: np.ndarray) -> np.ndarray:
        client = self._ensure_fk_client()
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("compute_fk service was not found. Start MoveIt/RViz first.")

        node = self._ensure_replay_node()
        fk_positions: list[np.ndarray] = []
        for point in np.asarray(positions, dtype=float):
            request = GetPositionFK.Request()
            request.header.frame_id = CARTESIAN_BASE_FRAME
            request.fk_link_names = [CARTESIAN_LINK_NAME]
            request.robot_state.joint_state.name = list(JOINT_NAMES)
            request.robot_state.joint_state.position = [float(value) for value in point]
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=3.0)
            if not future.done():
                raise RuntimeError("compute_fk did not return within 3.0s.")
            response = future.result()
            if response is None or response.error_code.val != 1 or not response.pose_stamped:
                code = None if response is None else response.error_code.val
                raise RuntimeError(f"compute_fk failed for Cartesian reference trajectory point: error_code={code}")
            pose = response.pose_stamped[0].pose
            fk_positions.append(
                np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
            )
        return np.asarray(fk_positions, dtype=float)

    def _nearest_joint_state_to_pose_with_moveit_fk(
        self,
        positions: np.ndarray,
        pose: Pose,
    ) -> tuple[np.ndarray, int, float]:
        link_positions = self._moveit_fk_positions_for_joint_plan(positions)
        target_xyz = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
        distances = np.linalg.norm(link_positions - target_xyz.reshape(1, 3), axis=1)
        index = int(np.argmin(distances))
        return np.asarray(positions[index], dtype=float), index, float(distances[index])

    @staticmethod
    def _quat_xyzw(pose: Pose) -> np.ndarray:
        quat = np.array(
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w],
            dtype=float,
        )
        norm = float(np.linalg.norm(quat))
        if norm < 1e-12:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        return quat / norm

    @classmethod
    def _orientation_error_rad(cls, current_pose: Pose, goal_pose: Pose) -> float:
        current = cls._quat_xyzw(current_pose)
        goal = cls._quat_xyzw(goal_pose)
        dot = abs(float(np.dot(current, goal)))
        dot = min(1.0, max(-1.0, dot))
        return 2.0 * math.acos(dot)

    def _current_goal_pose_error(self, goal_pose: Pose) -> tuple[float, float]:
        current_pose = self._current_cartesian_link_pose_from_tf(timeout_sec=1.0)
        current_xyz = np.array(
            [current_pose.position.x, current_pose.position.y, current_pose.position.z],
            dtype=float,
        )
        goal_xyz = np.array([goal_pose.position.x, goal_pose.position.y, goal_pose.position.z], dtype=float)
        return float(np.linalg.norm(current_xyz - goal_xyz)), self._orientation_error_rad(current_pose, goal_pose)

    def _execute_plan_with_goal_pose_validation(
        self,
        plan: np.ndarray,
        duration_sec: float,
        goal_pose: Pose,
        label: str,
    ) -> bool:
        ok = self._ensure_replay_node().execute(plan, max(0.5, duration_sec))
        if ok:
            return True
        time.sleep(0.25)
        try:
            position_error, orientation_error = self._current_goal_pose_error(goal_pose)
        except RuntimeError as exc:
            raise RuntimeError(f"{label} execution failed and final pose could not be checked: {exc}") from exc
        if (
            position_error <= CUROBO_MATCH_FINAL_POSITION_TOLERANCE_M
            and orientation_error <= CUROBO_MATCH_FINAL_ORIENTATION_TOLERANCE_RAD
        ):
            self.worker_queue.put(
                (
                    "log",
                    f"{label} controller reported failure, but final grasp_tf is acceptable: "
                    f"pos_error={position_error:.4f}m/{CUROBO_MATCH_FINAL_POSITION_TOLERANCE_M:.4f}m "
                    f"ori_error={math.degrees(orientation_error):.1f}deg/"
                    f"{math.degrees(CUROBO_MATCH_FINAL_ORIENTATION_TOLERANCE_RAD):.1f}deg. Treating as success.",
                )
            )
            return True
        raise RuntimeError(
            f"{label} execution failed: final grasp_tf error is too large "
            f"pos={position_error:.4f}m ori={math.degrees(orientation_error):.1f}deg"
        )

    def warmup(self) -> None:
        def work() -> None:
            self.planner = None
            self.planner_config = None
            self.last_plan = None
            self._ensure_planner()

        self._run_worker("Warmup cuRobo", work)

    def _plan_current(self) -> tuple[np.ndarray, np.ndarray, float, dict[str, object]]:
        target, distance, stem_spin, taught_spin, right_offset, left_offset, _, guard_enabled, guard_margin, _ = (
            self._numbers()
        )
        planner = self._ensure_planner()
        start = time.monotonic()
        plan, b_pos, solve_time, entry = planner.plan(
            target,
            distance,
            stem_spin,
            taught_spin,
            right_offset,
            left_offset,
            guard_enabled,
            guard_margin,
        )
        self.last_plan = plan
        self.worker_queue.put(
            (
                "log",
                "plan ok "
                f"idx={entry['index']} side={entry['side']} "
                f"main_spin={entry['main_vine_spin_deg']:.1f}deg local_z_spin={entry['local_z_spin_deg']:.1f}deg "
                f"solve={solve_time:.3f}s wall={time.monotonic() - start:.3f}s "
                f"points={plan.shape[0]} B=({b_pos[0]:.4f},{b_pos[1]:.4f},{b_pos[2]:.4f}) "
                f"{entry.get('mobile_base_guard', '')}",
            )
        )
        return plan, b_pos, solve_time, entry

    def plan_only(self) -> None:
        self._run_worker("Plan Only", self._plan_current)

    def execute_last_plan(self) -> None:
        def work() -> bool:
            if self.last_plan is None:
                raise RuntimeError("No plan is available. Press Plan Only or Plan + Execute first.")
            duration = float(self.duration_sec.get())
            return self._ensure_replay_node().execute(self.last_plan, duration)

        self._run_worker("Execute Last Plan", work)

    def plan_and_execute(self) -> None:
        def work() -> bool:
            plan, _, _, _ = self._plan_current()
            duration = float(self.duration_sec.get())
            return self._ensure_replay_node().execute(plan, duration)

        self._run_worker("Plan + Execute", work)

    def _cartesian_harvest_target_sync(self, target: int) -> bool:
        (
            target,
            distance,
            stem_spin,
            taught_spin,
            right_offset,
            left_offset,
            duration,
            _guard_enabled,
            _guard_margin,
            twist_deg,
        ) = self._numbers(target)
        base_y_shift = self._target_base_y_shift()

        start = time.monotonic()
        current_joint_state = self._read_current_joint_state()
        current_positions = self._joint_state_msg_to_positions(current_joint_state)
        h_pose = self._current_cartesian_link_pose_from_tf()
        h_source = "tf"

        valid_candidates = self._compute_cartesian_hab_candidates(
            h_pose,
            h_source,
            target,
            distance,
            stem_spin,
            taught_spin,
            right_offset,
            left_offset,
            f"Rail Cartesian harvest tomato{target} H->A->B",
            base_y_shift=base_y_shift,
        )
        selected = self._select_cartesian_hab_candidate(valid_candidates)
        hab_trajectory = selected["trajectory"]
        hab_plan = self._robot_trajectory_to_numpy(hab_trajectory)
        if hab_plan is None:
            raise RuntimeError("Selected Cartesian H->A->B trajectory does not contain all expected joints.")

        b_joint = np.asarray(hab_plan[-1], dtype=float)
        _b_pos, c_pos, quat_xyzw, c_entry = target_b_c_pose(
            target,
            distance,
            stem_spin,
            taught_spin,
            right_offset,
            left_offset,
            approach_sign=1.0,
            gripper_x_sign=float(selected["gripper_x_sign"]),
            base_y_shift=base_y_shift,
        )
        c_pose = self._pose_from_xyz_quat(c_pos, quat_xyzw)
        bc_trajectory = self._compute_cartesian_segment_from_joint_start(
            b_joint,
            [c_pose],
            f"Rail Cartesian harvest tomato{target} B->C",
        )
        bc_plan = self._robot_trajectory_to_numpy(bc_trajectory)
        if bc_plan is None:
            raise RuntimeError("Selected Cartesian B->C trajectory does not contain all expected joints.")
        c_joint = np.asarray(bc_plan[-1], dtype=float)

        hab_reference = ReusableCuroboBPosePlanner._anchor_segment_endpoints(
            hab_plan,
            current_positions,
            b_joint,
        )
        bc_reference = ReusableCuroboBPosePlanner._anchor_segment_endpoints(
            bc_plan,
            b_joint,
            c_joint,
        )

        twist_plan = []
        q0 = c_joint.copy()
        for offset_deg in (0.0, twist_deg, 0.0, -twist_deg, 0.0):
            q = q0.copy()
            q[-1] = q0[-1] + math.radians(float(offset_deg))
            twist_plan.append(q)
        twist_plan = np.asarray(twist_plan, dtype=float)
        home_plan = np.linspace(twist_plan[-1], np.asarray(HOME, dtype=float), num=16)
        full_plan = ReusableCuroboBPosePlanner._concat_segments(
            hab_reference,
            bc_reference,
            twist_plan,
            home_plan,
        )
        self.last_plan = full_plan

        planned_c_position = self._moveit_fk_positions_for_joint_plan(c_joint.reshape(1, -1))[0]
        c_error = float(np.linalg.norm(planned_c_position - np.asarray(c_pos, dtype=float)))
        entry = selected["entry"]
        base_duration = max(1.0, duration)
        hab_duration = base_duration
        bc_duration = max(0.35, base_duration * 0.35)
        twist_duration = max(0.7, base_duration * 0.7)
        home_duration = max(0.6, base_duration * 0.6)
        total_duration = hab_duration + bc_duration + twist_duration + home_duration
        hab_end = len(hab_reference) - 1
        bc_end = len(hab_reference) + len(bc_reference) - 2
        twist_end = len(hab_reference) + len(bc_reference) + len(twist_plan) - 3
        full_end = len(full_plan) - 1
        self.worker_queue.put(
            (
                "log",
                "Rail Cartesian harvest plan ok "
                f"target={target} idx={entry['index']} side={entry['side']} "
                f"row_shift={base_y_shift:+.3f}m gripper_x_sign={float(selected['gripper_x_sign']):+.0f} "
                f"points={full_plan.shape[0]} C_error={c_error:.4f}m "
                f"wall={time.monotonic() - start:.3f}s total_duration={total_duration:.2f}s "
                f"entry_side_check={c_entry['side']}",
            )
        )
        return self._execute_numpy_plan_with_segment_times(
            full_plan,
            [
                (hab_end, hab_duration),
                (bc_end, hab_duration + bc_duration),
                (twist_end, hab_duration + bc_duration + twist_duration),
                (full_end, total_duration),
            ],
        )

    def _curobo_harvest_target_sync(self, target: int) -> bool:
        (
            target,
            distance,
            stem_spin,
            taught_spin,
            right_offset,
            left_offset,
            duration,
            guard_enabled,
            guard_margin,
            twist_deg,
        ) = self._numbers(target)
        base_y_shift = self._target_base_y_shift()

        start = time.monotonic()
        planner = self._ensure_planner()
        _current_joint_state, current_positions, h_pose, h_source = self._current_cartesian_start_from_curobo_fk(
            planner,
        )
        valid_candidates = self._compute_cartesian_hab_candidates(
            h_pose,
            h_source,
            target,
            distance,
            stem_spin,
            taught_spin,
            right_offset,
            left_offset,
            f"Rail cuRobo branch picker tomato{target} H->A->B",
            base_y_shift=base_y_shift,
        )
        selected = self._select_cartesian_hab_candidate(valid_candidates)
        reference_trajectory = selected["trajectory"]
        reference_plan = self._robot_trajectory_to_numpy(reference_trajectory)
        if reference_plan is None:
            raise RuntimeError("Selected Cartesian H->A->B trajectory does not contain all cuRobo joints.")

        a_joint, a_index, a_error = self._nearest_joint_state_to_pose_with_moveit_fk(
            reference_plan,
            selected["a_pose"],
        )
        b_joint = np.asarray(reference_plan[-1], dtype=float)
        _b_pos, c_pos, quat_xyzw, c_entry = target_b_c_pose(
            target,
            distance,
            stem_spin,
            taught_spin,
            right_offset,
            left_offset,
            approach_sign=1.0,
            gripper_x_sign=float(selected["gripper_x_sign"]),
            base_y_shift=base_y_shift,
        )
        plan_to_b, reports = planner.plan_joint_waypoints(
            current_positions,
            [a_joint, b_joint],
            guard_enabled,
            guard_margin,
        )

        c_pose = self._pose_from_xyz_quat(c_pos, quat_xyzw)
        bc_trajectory = self._compute_cartesian_segment_from_joint_start(
            np.asarray(plan_to_b[-1], dtype=float),
            [c_pose],
            f"Rail cuRobo harvest tomato{target} B->C",
        )
        bc_reference_plan = self._robot_trajectory_to_numpy(bc_trajectory)
        if bc_reference_plan is None:
            raise RuntimeError("Selected Cartesian B->C trajectory does not contain all cuRobo joints.")
        c_joint = np.asarray(bc_reference_plan[-1], dtype=float)
        bc_reference = ReusableCuroboBPosePlanner._anchor_segment_endpoints(
            bc_reference_plan,
            np.asarray(plan_to_b[-1], dtype=float),
            c_joint,
        )
        plan_to_c = ReusableCuroboBPosePlanner._concat_segments(plan_to_b, bc_reference)
        if guard_enabled:
            ok, bc_guard = planner._validate_mobile_base_guard(bc_reference, guard_margin)
            if not ok:
                raise RuntimeError(bc_guard)
        else:
            bc_guard = "mobile-base guard disabled"

        twist_plan = planner._twist_sequence(plan_to_c[-1], twist_deg)
        twist_guard = "mobile-base guard disabled"
        if guard_enabled:
            ok, twist_guard = planner._validate_mobile_base_guard(twist_plan, guard_margin)
            if not ok:
                raise RuntimeError(twist_guard)

        home_plan, home_solve, home_guard = planner._plan_to_joint(
            twist_plan[-1],
            planner.home_np,
            guard_enabled,
            guard_margin,
        )
        full_plan = ReusableCuroboBPosePlanner._concat_segments(
            plan_to_c,
            twist_plan,
            home_plan,
        )
        self.last_plan = full_plan

        planned_c_position = self._moveit_fk_positions_for_joint_plan(plan_to_c[-1].reshape(1, -1))[0]
        c_error = float(np.linalg.norm(planned_c_position - np.asarray(c_pos, dtype=float)))
        entry = selected["entry"]
        report_text = ", ".join(
            f"seg{int(report['index'])}:solve={float(report['solve_time']):.3f}s "
            f"points={int(report['points'])} limit_inset={report.get('limit_adjustment', 'none')}"
            for report in reports
        )
        total_duration = max(1.0, duration) * 4.0 + 1.0
        self.worker_queue.put(
            (
                "log",
                "Rail cuRobo harvest plan ok "
                f"target={target} idx={entry['index']} side={entry['side']} row_shift={base_y_shift:+.3f}m "
                f"gripper_x_sign={float(selected['gripper_x_sign']):+.0f} "
                f"branch_candidate_points={len(reference_plan)} cartesian_bc_points={len(bc_reference_plan)} "
                f"A_index={a_index} A_error={a_error:.4f}m C_error={c_error:.4f}m "
                f"points={full_plan.shape[0]} HABC={plan_to_c.shape[0]} "
                f"twist={twist_plan.shape[0]} home={home_plan.shape[0]} "
                f"{report_text} B->C_guard={bc_guard} twist_guard={twist_guard} "
                f"home_solve={home_solve:.3f}s home_guard={home_guard} "
                f"wall={time.monotonic() - start:.3f}s total_duration={total_duration:.2f}s "
                f"entry_side_check={c_entry['side']}",
            )
        )
        return self._ensure_replay_node().execute(full_plan, total_duration)

    def cartesian_h_a_b(self) -> None:
        def work() -> bool:
            (
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                duration,
                _guard_enabled,
                _guard_margin,
                _twist_deg,
            ) = self._numbers()
            base_y_shift = self._target_base_y_shift()

            _current_joint_state, _current_positions, h_pose, h_source = self._current_cartesian_start()
            start = time.monotonic()
            valid_candidates = self._compute_cartesian_hab_candidates(
                h_pose,
                h_source,
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                "Cartesian H->A->B",
                base_y_shift=base_y_shift,
            )
            selected = self._select_cartesian_hab_candidate(valid_candidates)
            trajectory = selected["trajectory"]
            entry = selected["entry"]
            self.worker_queue.put(
                (
                    "log",
                    "Selected Cartesian H->A->B candidate "
                    f"idx={entry['index']} side={entry['side']} "
                    f"gripper_x_sign={float(selected['gripper_x_sign']):+.0f} "
                    f"duration={float(selected['duration_sec']):.3f}s points={int(selected['point_count'])} "
                    f"path={float(selected['path_deg']):.1f}deg "
                    f"valid={len(valid_candidates)}/{len(CARTESIAN_CANDIDATE_GRIPPER_X_SIGNS)} "
                    f"wall={time.monotonic() - start:.3f}s",
                )
            )

            self._retime_joint_trajectory(trajectory, max(0.5, duration))
            maybe_plan = self._robot_trajectory_to_numpy(trajectory)
            if maybe_plan is not None:
                self.last_plan = maybe_plan
            return self._execute_robot_trajectory(trajectory)

        self._run_worker("Cartesian H->A->B", work)

    def cartesian_h_a_b_c_harvest_home(self) -> None:
        def work() -> bool:
            (
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                duration,
                _guard_enabled,
                _guard_margin,
                twist_deg,
            ) = self._numbers()
            base_y_shift = self._target_base_y_shift()

            start = time.monotonic()
            current_joint_state = self._read_current_joint_state()
            current_positions = self._joint_state_msg_to_positions(current_joint_state)
            h_pose = self._current_cartesian_link_pose_from_tf()
            h_source = "tf"

            valid_candidates = self._compute_cartesian_hab_candidates(
                h_pose,
                h_source,
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                "Cartesian harvest H->A->B",
                base_y_shift=base_y_shift,
            )
            selected = self._select_cartesian_hab_candidate(valid_candidates)
            hab_trajectory = selected["trajectory"]
            hab_plan = self._robot_trajectory_to_numpy(hab_trajectory)
            if hab_plan is None:
                raise RuntimeError("Selected Cartesian H->A->B trajectory does not contain all expected joints.")

            b_joint = np.asarray(hab_plan[-1], dtype=float)
            _b_pos, c_pos, quat_xyzw, c_entry = target_b_c_pose(
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                approach_sign=1.0,
                gripper_x_sign=float(selected["gripper_x_sign"]),
                base_y_shift=base_y_shift,
            )
            c_pose = self._pose_from_xyz_quat(c_pos, quat_xyzw)
            bc_trajectory = self._compute_cartesian_segment_from_joint_start(
                b_joint,
                [c_pose],
                "Cartesian harvest B->C",
            )
            bc_plan = self._robot_trajectory_to_numpy(bc_trajectory)
            if bc_plan is None:
                raise RuntimeError("Selected Cartesian B->C trajectory does not contain all expected joints.")
            c_joint = np.asarray(bc_plan[-1], dtype=float)

            hab_reference = ReusableCuroboBPosePlanner._anchor_segment_endpoints(
                hab_plan,
                current_positions,
                b_joint,
            )
            bc_reference = ReusableCuroboBPosePlanner._anchor_segment_endpoints(
                bc_plan,
                b_joint,
                c_joint,
            )

            twist_plan = []
            q0 = c_joint.copy()
            for offset_deg in (0.0, twist_deg, 0.0, -twist_deg, 0.0):
                q = q0.copy()
                q[-1] = q0[-1] + math.radians(float(offset_deg))
                twist_plan.append(q)
            twist_plan = np.asarray(twist_plan, dtype=float)

            home_plan = np.linspace(twist_plan[-1], np.asarray(HOME, dtype=float), num=16)
            full_plan = ReusableCuroboBPosePlanner._concat_segments(
                hab_reference,
                bc_reference,
                twist_plan,
                home_plan,
            )
            self.last_plan = full_plan

            planned_c_position = self._moveit_fk_positions_for_joint_plan(c_joint.reshape(1, -1))[0]
            c_error = float(np.linalg.norm(planned_c_position - np.asarray(c_pos, dtype=float)))
            entry = selected["entry"]
            base_duration = max(1.0, duration)
            hab_duration = base_duration
            bc_duration = max(0.35, base_duration * 0.35)
            twist_duration = max(0.7, base_duration * 0.7)
            home_duration = max(0.6, base_duration * 0.6)
            total_duration = hab_duration + bc_duration + twist_duration + home_duration
            hab_end = len(hab_reference) - 1
            bc_end = len(hab_reference) + len(bc_reference) - 2
            twist_end = len(hab_reference) + len(bc_reference) + len(twist_plan) - 3
            full_end = len(full_plan) - 1
            self.worker_queue.put(
                (
                    "log",
                    "Cartesian H->A->B->C Harvest Home plan ok "
                    f"idx={entry['index']} side={entry['side']} "
                    f"gripper_x_sign={float(selected['gripper_x_sign']):+.0f} "
                    "source=moveit_cartesian_hab_moveit_cartesian_bc_direct_joint_harvest_home "
                    f"hab_points={len(hab_reference)} bc_points={len(bc_reference)} "
                    f"twist={len(twist_plan)} home={len(home_plan)} total_points={full_plan.shape[0]} "
                    f"C_error={c_error:.4f}m wall={time.monotonic() - start:.3f}s "
                    f"durations=HAB:{hab_duration:.2f}/BC:{bc_duration:.2f}/twist:{twist_duration:.2f}/"
                    f"home:{home_duration:.2f}s total={total_duration:.2f}s "
                    f"C=({c_pos[0]:.4f},{c_pos[1]:.4f},{c_pos[2]:.4f}) "
                    f"entry_side_check={c_entry['side']}. "
                    "cuRobo planner was not used; B->C is Cartesian; Home is direct joint interpolation.",
                )
            )
            return self._execute_numpy_plan_with_segment_times(
                full_plan,
                [
                    (hab_end, hab_duration),
                    (bc_end, hab_duration + bc_duration),
                    (twist_end, hab_duration + bc_duration + twist_duration),
                    (full_end, total_duration),
                ],
            )

        self._run_worker("Cartesian H->A->B->C Harvest Home", work)

    def curobo_match_cartesian_h_a_b(self) -> None:
        def work() -> bool:
            (
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                duration,
                guard_enabled,
                guard_margin,
                _twist_deg,
            ) = self._numbers()
            base_y_shift = self._target_base_y_shift()

            _current_joint_state, current_positions, h_pose, h_source = self._current_cartesian_start()
            start = time.monotonic()
            valid_candidates = self._compute_cartesian_hab_candidates(
                h_pose,
                h_source,
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                "cuRobo match reference Cartesian H->A->B",
                base_y_shift=base_y_shift,
            )
            selected = self._select_cartesian_hab_candidate(valid_candidates)
            reference_trajectory = selected["trajectory"]
            reference_plan = self._robot_trajectory_to_numpy(reference_trajectory)
            if reference_plan is None:
                raise RuntimeError("Selected Cartesian H->A->B trajectory does not contain all cuRobo joints.")

            a_joint, a_index, a_error = self._nearest_joint_state_to_pose_with_moveit_fk(
                reference_plan,
                selected["a_pose"],
            )
            b_joint = np.asarray(reference_plan[-1], dtype=float)
            b_positions = self._moveit_fk_positions_for_joint_plan(b_joint.reshape(1, -1))
            b_pose = selected["b_pose"]
            b_xyz = np.array([b_pose.position.x, b_pose.position.y, b_pose.position.z], dtype=float)
            b_error = float(np.linalg.norm(b_positions[0] - b_xyz))

            plan_source = "curobo_joint_waypoints"
            planner: ReusableCuroboBPosePlanner | None = None
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is unavailable; cuRobo planner cannot run")
                planner = self._ensure_planner()
                plan, reports = planner.plan_joint_waypoints(
                    current_positions,
                    [a_joint, b_joint],
                    guard_enabled,
                    guard_margin,
                )
            except RuntimeError as exc:
                plan_source = f"cartesian_reference_fallback({exc})"
                plan = ReusableCuroboBPosePlanner._anchor_segment_endpoints(
                    reference_plan,
                    current_positions,
                    b_joint,
                )
                guard_message = "mobile-base guard skipped: cuRobo unavailable before guard validation"
                if guard_enabled and planner is not None:
                    ok, guard_message = planner._validate_mobile_base_guard(plan, guard_margin)
                    if not ok:
                        raise RuntimeError(guard_message) from exc
                reports = [
                    {
                        "index": 0,
                        "solve_time": 0.0,
                        "guard": guard_message,
                        "points": int(plan.shape[0]),
                    }
                ]
            self.last_plan = plan
            entry = selected["entry"]
            report_text = ", ".join(
                f"seg{int(report['index'])}:solve={float(report['solve_time']):.3f}s "
                f"points={int(report['points'])} limit_inset={report.get('limit_adjustment', 'none')}"
                for report in reports
            )
            self.worker_queue.put(
                (
                    "log",
                    "cuRobo matched Cartesian H->A->B branch "
                    f"idx={entry['index']} side={entry['side']} "
                    f"gripper_x_sign={float(selected['gripper_x_sign']):+.0f} "
                    f"source={plan_source} "
                    f"cartesian_points={len(reference_plan)} A_index={a_index} "
                    f"A_error={a_error:.4f}m B_error={b_error:.4f}m "
                    f"points={plan.shape[0]} {report_text} "
                    f"wall={time.monotonic() - start:.3f}s. "
                    "Reason: direct cuRobo pose planning may choose a different IK branch; "
                    "this mode uses the Cartesian-selected A/B joint branch and falls back to the "
                    "verified Cartesian reference if cuRobo rejects that joint branch.",
                )
            )
            return self._execute_plan_with_goal_pose_validation(
                plan,
                max(0.5, duration),
                selected["b_pose"],
                "cuRobo Match H->A->B",
            )

        self._run_worker("cuRobo Match H->A->B", work)

    def curobo_match_h_a_b_c_harvest_home(self) -> None:
        def work() -> bool:
            (
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                duration,
                guard_enabled,
                guard_margin,
                twist_deg,
            ) = self._numbers()
            base_y_shift = self._target_base_y_shift()

            start = time.monotonic()
            planner = self._ensure_planner()
            _current_joint_state, current_positions, h_pose, h_source = self._current_cartesian_start_from_curobo_fk(
                planner,
            )
            valid_candidates = self._compute_cartesian_hab_candidates(
                h_pose,
                h_source,
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                "cuRobo harvest branch picker H->A->B",
                base_y_shift=base_y_shift,
            )
            selected = self._select_cartesian_hab_candidate(valid_candidates)
            reference_trajectory = selected["trajectory"]
            reference_plan = self._robot_trajectory_to_numpy(reference_trajectory)
            if reference_plan is None:
                raise RuntimeError("Selected Cartesian H->A->B trajectory does not contain all cuRobo joints.")

            a_joint, a_index, a_error = self._nearest_joint_state_to_pose_with_moveit_fk(
                reference_plan,
                selected["a_pose"],
            )
            b_joint = np.asarray(reference_plan[-1], dtype=float)

            _b_pos, c_pos, quat_xyzw, c_entry = target_b_c_pose(
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                approach_sign=1.0,
                gripper_x_sign=float(selected["gripper_x_sign"]),
                base_y_shift=base_y_shift,
            )
            plan_source = "curobo_hab_then_cartesian_bc"
            plan_to_b, reports = planner.plan_joint_waypoints(
                current_positions,
                [a_joint, b_joint],
                guard_enabled,
                guard_margin,
            )

            c_pose = self._pose_from_xyz_quat(c_pos, quat_xyzw)
            bc_trajectory = self._compute_cartesian_segment_from_joint_start(
                np.asarray(plan_to_b[-1], dtype=float),
                [c_pose],
                "Harvest Cartesian B->C",
            )
            bc_reference_plan = self._robot_trajectory_to_numpy(bc_trajectory)
            if bc_reference_plan is None:
                raise RuntimeError("Selected Cartesian B->C trajectory does not contain all cuRobo joints.")
            c_joint = np.asarray(bc_reference_plan[-1], dtype=float)

            bc_reference = ReusableCuroboBPosePlanner._anchor_segment_endpoints(
                bc_reference_plan,
                np.asarray(plan_to_b[-1], dtype=float),
                c_joint,
            )
            plan_to_c = ReusableCuroboBPosePlanner._concat_segments(
                plan_to_b,
                bc_reference,
            )
            if guard_enabled:
                ok, bc_guard = planner._validate_mobile_base_guard(bc_reference, guard_margin)
                if not ok:
                    raise RuntimeError(bc_guard)
            else:
                bc_guard = "mobile-base guard disabled"
            reports.append(
                {
                    "index": len(reports) + 1,
                    "solve_time": 0.0,
                    "guard": bc_guard,
                    "points": int(bc_reference.shape[0]),
                    "limit_adjustment": "B->C Cartesian only",
                }
            )

            twist_plan = planner._twist_sequence(plan_to_c[-1], twist_deg)
            twist_guard = "mobile-base guard disabled"
            if guard_enabled:
                ok, twist_guard = planner._validate_mobile_base_guard(twist_plan, guard_margin)
                if not ok:
                    raise RuntimeError(twist_guard)

            home_plan, home_solve, home_guard = planner._plan_to_joint(
                twist_plan[-1],
                planner.home_np,
                guard_enabled,
                guard_margin,
            )
            full_plan = ReusableCuroboBPosePlanner._concat_segments(
                plan_to_c,
                twist_plan,
                home_plan,
            )
            self.last_plan = full_plan

            planned_c_position = self._moveit_fk_positions_for_joint_plan(plan_to_c[-1].reshape(1, -1))[0]
            c_error = float(np.linalg.norm(planned_c_position - np.asarray(c_pos, dtype=float)))
            entry = selected["entry"]
            report_text = ", ".join(
                f"seg{int(report['index'])}:solve={float(report['solve_time']):.3f}s "
                f"points={int(report['points'])} limit_inset={report.get('limit_adjustment', 'none')}"
                for report in reports
            )
            total_duration = max(1.0, duration) * 4.0 + 1.0
            self.worker_queue.put(
                (
                    "log",
                    "cuRobo Match H->A->B->C Harvest Home plan ok "
                    f"idx={entry['index']} side={entry['side']} "
                    f"gripper_x_sign={float(selected['gripper_x_sign']):+.0f} "
                    f"source={plan_source} branch_candidate_points={len(reference_plan)} "
                    f"cartesian_bc_points={len(bc_reference_plan)} A_index={a_index} "
                    f"A_error={a_error:.4f}m C_error={c_error:.4f}m "
                    f"points={full_plan.shape[0]} HABC={plan_to_c.shape[0]} "
                    f"twist={twist_plan.shape[0]} home={home_plan.shape[0]} "
                    f"{report_text} home_solve={home_solve:.3f}s "
                    f"twist_guard={twist_guard} home_guard={home_guard} "
                    f"wall={time.monotonic() - start:.3f}s total_duration={total_duration:.2f}s "
                    f"C=({c_pos[0]:.4f},{c_pos[1]:.4f},{c_pos[2]:.4f}) "
                    f"entry_side_check={c_entry['side']}",
                )
            )
            return self._ensure_replay_node().execute(full_plan, total_duration)

        self._run_worker("cuRobo Match H->A->B->C Harvest Home", work)

    def plan_harvest_home(self) -> None:
        def work() -> bool:
            (
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                duration,
                guard_enabled,
                guard_margin,
                twist_deg,
            ) = self._numbers()
            planner = self._ensure_planner()
            start = time.monotonic()
            plan, info = planner.plan_b_c_harvest_home(
                target,
                distance,
                stem_spin,
                taught_spin,
                right_offset,
                left_offset,
                guard_enabled,
                guard_margin,
                twist_deg,
            )
            self.last_plan = plan
            total_duration = max(1.0, duration) * 3.0 + 1.0
            b = info["B"]
            c = info["C"]
            self.worker_queue.put(
                (
                    "log",
                    "B->C harvest-home plan ok "
                    f"idx={info['index']} side={info['side']} points={info['points']} "
                    f"wall={time.monotonic() - start:.3f}s "
                    f"B_solve={info['B_solve_time']:.3f}s C_solve={info['C_solve_time']:.3f}s "
                    f"home_solve={info['home_solve_time']:.3f}s "
                    f"B=({b[0]:.4f},{b[1]:.4f},{b[2]:.4f}) "
                    f"C=({c[0]:.4f},{c[1]:.4f},{c[2]:.4f}) "
                    f"{info['B_guard']} / {info['home_guard']}",
                )
            )
            return self._ensure_replay_node().execute(plan, total_duration)

        self._run_worker("B->C Harvest Home", work)

    def home(self) -> None:
        def work() -> bool:
            duration = float(self.duration_sec.get())
            plan = np.array([HOME], dtype=float)
            return self._ensure_replay_node().execute(plan, duration)

        self._run_worker("Home", work)

    def _set_robot_y_offset(self, offset_m: float) -> None:
        script = self.repo_root / "set_robot_y_offset.sh"
        if not script.exists():
            raise RuntimeError(f"Missing rail offset script: {script}")
        value = f"{float(offset_m):.4f}"
        result = subprocess.run(
            [str(script), value],
            cwd=str(self.repo_root),
            text=True,
            capture_output=True,
            timeout=15.0,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"set_robot_y_offset failed for Y={value}m: "
                f"stdout={result.stdout.strip()!r} stderr={result.stderr.strip()!r}"
            )
        self.robot_y_offset_m = float(offset_m)
        self.worker_queue.put(("rail_y", f"{self.robot_y_offset_m:.2f}m"))

    def move_robot_y_offset(self) -> None:
        if self.busy:
            self.log("Busy. Wait for the current command to finish.")
            return
        try:
            target_y_m = float(self.robot_y_target_m.get())
        except Exception as exc:  # noqa: BLE001 - show invalid UI values.
            self.log(f"Move Robot Y failed: invalid Y value: {exc}")
            return

        def work() -> dict[str, float]:
            self._set_robot_y_offset(target_y_m)
            return {"robot_y_offset_m": target_y_m}

        self._run_worker("Move Robot Y", work)

    def start_rail_harvest(self) -> None:
        if self.busy:
            self.log("Busy. Wait for the current command to finish.")
            return
        try:
            start_m = float(self.rail_start_m.get())
            end_m = float(self.rail_end_m.get())
            step_m = float(self.rail_step_m.get())
            offsets = self._rail_offsets(start_m, end_m, step_m)
        except Exception as exc:  # noqa: BLE001 - show invalid UI values.
            self.log(f"Rail Harvest failed: invalid start/end/step value: {exc}")
            return
        use_cartesian = bool(self.rail_use_cartesian.get())
        use_curobo = bool(self.rail_use_curobo.get())
        if not use_cartesian and not use_curobo:
            self.log("Rail Harvest failed: enable at least one mode: cartesian or curobo.")
            return

        self.rail_stop_requested.clear()
        self.rail_running = True

        def work() -> dict[str, object]:
            try:
                return self._rail_harvest_loop(offsets, use_cartesian, use_curobo)
            finally:
                self.rail_running = False

        self._run_worker("Rail Harvest", work)

    def stop_rail_harvest(self) -> None:
        if not self.rail_running:
            self.log("Rail Harvest is not running.")
            return
        self.rail_stop_requested.set()
        self.log("Rail Harvest stop requested. The current motion will finish, then the loop will stop.")

    def _rail_harvest_loop(
        self,
        offsets: list[float],
        use_cartesian: bool,
        use_curobo: bool,
    ) -> dict[str, object]:
        harvested: dict[tuple[float, int], str] = {}
        seen_targets: set[tuple[float, int]] = set()
        attempt_failures = 0
        attempted = 0
        steps_done = 0
        mode_text = (
            "cartesian->curobo fallback"
            if use_cartesian and use_curobo
            else "cartesian only"
            if use_cartesian
            else "curobo only"
        )
        self.worker_queue.put(
            (
                "log",
                f"Rail Harvest started: offsets={len(offsets)} start={offsets[0]:.2f}m "
                f"end={offsets[-1]:.2f}m mode={mode_text}.",
            )
        )

        for offset_m in offsets:
            if self.rail_stop_requested.is_set():
                break
            self._set_robot_y_offset(offset_m)
            row_y = self._nearest_vine_row_offset(offset_m)
            row_shift = row_y - offset_m
            steps_done += 1
            time.sleep(0.25)
            self.worker_queue.put(
                (
                    "log",
                    f"========== rail step Y={offset_m:.2f}m nearest_row={row_y:.2f}m "
                    f"target_base_y_shift={row_shift:+.3f}m ==========",
                )
            )

            for target in range(8):
                if self.rail_stop_requested.is_set():
                    break
                target_key = (round(float(row_y), 4), int(target))
                target_label = f"row{row_y:.2f}/tomato{target}"
                seen_targets.add(target_key)
                if target_key in harvested:
                    continue
                attempted += 1
                method = ""
                last_error = ""

                if use_cartesian:
                    try:
                        self.worker_queue.put(("log", f"Rail target {target_label}: trying Cartesian first."))
                        if self._cartesian_harvest_target_sync(target):
                            method = "cartesian"
                    except Exception as exc:  # noqa: BLE001 - keep rail harvesting alive.
                        last_error = f"cartesian failed: {exc}"
                        self.worker_queue.put(("log", f"Rail target {target_label}: {last_error}"))

                if not method and use_curobo:
                    try:
                        self.worker_queue.put(("log", f"Rail target {target_label}: trying cuRobo."))
                        if self._curobo_harvest_target_sync(target):
                            method = "curobo"
                    except Exception as exc:  # noqa: BLE001 - keep rail harvesting alive.
                        curobo_error = f"curobo failed: {exc}"
                        last_error = f"{last_error}; {curobo_error}" if last_error else curobo_error
                        self.worker_queue.put(("log", f"Rail target {target_label}: {curobo_error}"))

                if method:
                    harvested[target_key] = method
                    row_success_count = sum(1 for key in harvested if abs(key[0] - target_key[0]) < 1e-6)
                    self.worker_queue.put(
                        (
                            "log",
                            f"Rail target {target_label}: harvest success via {method}. "
                            f"row_success={row_success_count}/8 total_success={len(harvested)}",
                        )
                    )
                else:
                    attempt_failures += 1
                    self.worker_queue.put(
                        (
                            "log",
                            f"Rail target {target_label}: harvest attempt failed at Y={offset_m:.2f}m. "
                            f"{last_error}",
                        )
                    )

        success_count = len(harvested)
        cartesian_count = sum(1 for method in harvested.values() if method == "cartesian")
        curobo_count = sum(1 for method in harvested.values() if method == "curobo")
        failed_targets = sorted(seen_targets - set(harvested))
        failed_target_labels = [f"row{row_y:.2f}/tomato{target}" for row_y, target in failed_targets]
        stopped = self.rail_stop_requested.is_set()
        harvested_labels = {
            f"row{row_y:.2f}/tomato{target}": method
            for (row_y, target), method in sorted(harvested.items())
        }
        summary = {
            "stopped": stopped,
            "steps_done": steps_done,
            "attempted": attempted,
            "success": success_count,
            "failed": len(failed_targets),
            "failed_targets": failed_target_labels,
            "cartesian": cartesian_count,
            "curobo": curobo_count,
            "failed_attempts": attempt_failures,
            "harvested": harvested_labels,
        }
        self.worker_queue.put(
            (
                "log",
                "========== rail harvest summary: "
                f"stopped={stopped} steps={steps_done}/{len(offsets)} attempted={attempted} "
                f"success={success_count} failed={len(failed_targets)} failed_targets={failed_target_labels} "
                f"cartesian={cartesian_count} curobo={curobo_count} "
                f"failed_attempts={attempt_failures} harvested={harvested_labels} ==========",
            )
        )
        return summary

    def _poll_worker_queue(self) -> None:
        try:
            while True:
                kind, payload = self.worker_queue.get_nowait()
                if kind == "log":
                    self.log(str(payload))
                elif kind == "rail_y":
                    value = str(payload)
                    self.rail_current_y.set(value)
                    self.robot_y_target_m.set(value.replace("m", "").strip())
                elif kind == "ok":
                    label, result = payload
                    self.log(f"{label} done: {result}")
                    self.set_busy(False, f"{label} done.")
                elif kind == "error":
                    label, exc = payload
                    self.log(f"{label} failed: {exc}")
                    self.set_busy(False, f"{label} failed.")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_worker_queue)

    def _on_close(self) -> None:
        if self.replay_node is not None:
            self.replay_node.destroy_node()
            self.replay_node = None
        if self.tf_node is not None:
            self.tf_node.destroy_node()
            self.tf_node = None
            self.tf_buffer = None
            self.tf_listener = None
        try:
            rclpy.shutdown()
        except Exception:
            pass
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default="/root/pybullet_ur_approach")
    args = parser.parse_args()
    rclpy.init()
    root = tk.Tk()
    CuroboBPoseGui(root, Path(args.repo_root).resolve())
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
