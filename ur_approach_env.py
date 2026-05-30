#!/usr/bin/env python3
"""Minimal PyBullet UR5 tomato grasp test.

The script loads a UR5 arm, creates a tomato object, and uses PyBullet IK to
move a simple tool-mounted gripper so its grasp frame reaches the tomato.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data


ROOT = Path(__file__).resolve().parent
DEFAULT_ROBOT_URDF = ROOT / "assets" / "ur5" / "urdf" / "ur5.urdf"
DEFAULT_TOMATO_MESH_DIR = ROOT / "Tomato3D_obj_1_textured"
DEFAULT_MOVEIT_TAUGHT_GRASP = ROOT / "taught_grasps_moveit.json"
LEGACY_DEFAULT_OBJECT_POS = (0.65, -0.25, 0.34)
DEFAULT_OBJECT_DISTANCE_SCALE = 0.70
DEFAULT_OBJECT_POS = (
    LEGACY_DEFAULT_OBJECT_POS[0] * DEFAULT_OBJECT_DISTANCE_SCALE,
    LEGACY_DEFAULT_OBJECT_POS[1] * DEFAULT_OBJECT_DISTANCE_SCALE,
    LEGACY_DEFAULT_OBJECT_POS[2],
)
DEFAULT_OBJECT_RADIUS = 0.036
DEFAULT_GRIPPER_OPENING = 0.095
DEFAULT_TOOL_TILT_X_DEG = 0.0
DEFAULT_TOOL_TILT_Y_DEG = -45.0
DEFAULT_GRIPPER_X_ROLL_DEG = -90.0
DEFAULT_TOMATO_Z_SPIN_DEG = -40.0
DEFAULT_LEFT_TOMATO_Z_SPIN_OFFSET_DEG = 90.0
DEFAULT_TOMATO_CALYX_EXTRA_LENGTH = 0.01
MOVEIT_ARM_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
MOVEIT_GRIPPER_Z_JOINT_NAME = "tool_gripper_z_joint"
DEFAULT_START_JOINT_POSE = {
    "shoulder_pan_joint": -0.611081869037287,
    "shoulder_lift_joint": -2.9146803619877013,
    "elbow_joint": 1.7661041699683886,
    "wrist_1_joint": -0.3642672906208078,
    "wrist_2_joint": -1.611200134453888,
    "wrist_3_joint": -1.7661508843326283,
}
DEFAULT_START_GRIPPER_Z_ROTATION = 0.3386906718390226


@dataclass
class ApproachResult:
    reached: bool
    final_target_error: float
    final_surface_clearance: float
    min_surface_clearance: float
    ee_position: tuple[float, float, float]
    tool_tip_position: tuple[float, float, float]
    object_position: tuple[float, float, float]


@dataclass
class GraspResult:
    grasped: bool
    final_grasp_error: float
    grasp_position: tuple[float, float, float]
    grasp_target_position: tuple[float, float, float]
    ee_position: tuple[float, float, float]
    tool_tip_position: tuple[float, float, float]
    object_position: tuple[float, float, float]


def _number_from_mapping(mapping: Mapping[str, object], key: str, source: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source} is missing numeric '{key}'.")
    return float(value)


def load_moveit_taught_grasp(
    path: Path,
    index: int = -1,
) -> tuple[dict[str, float], float, dict[str, object]]:
    path = Path(path).expanduser().resolve()
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    records = raw_data if isinstance(raw_data, list) else [raw_data]
    if not records:
        raise ValueError(f"No taught grasp records found in {path}.")

    try:
        record = records[index]
    except IndexError as exc:
        raise ValueError(f"MoveIt taught grasp index {index} is out of range for {path}.") from exc
    if not isinstance(record, Mapping):
        raise ValueError(f"MoveIt taught grasp record at index {index} must be a JSON object.")

    robot_joints = record.get("robot_joint_positions_rad")
    if not isinstance(robot_joints, Mapping):
        raise ValueError("MoveIt taught grasp must contain 'robot_joint_positions_rad'.")
    robot_joint_positions = {
        name: _number_from_mapping(robot_joints, name, "robot_joint_positions_rad")
        for name in MOVEIT_ARM_JOINT_NAMES
    }

    gripper_joints = record.get("gripper_joint_positions_rad", {})
    if not isinstance(gripper_joints, Mapping):
        raise ValueError("'gripper_joint_positions_rad' must be a JSON object when present.")
    gripper_z_rotation = 0.0
    if MOVEIT_GRIPPER_Z_JOINT_NAME in gripper_joints:
        gripper_z_rotation = _number_from_mapping(
            gripper_joints,
            MOVEIT_GRIPPER_Z_JOINT_NAME,
            "gripper_joint_positions_rad",
        )

    return robot_joint_positions, gripper_z_rotation, dict(record)


def relocate_saved_grasp_position(
    saved_grasp_xyz: np.ndarray,
    current_object_pos: Iterable[float],
    record: Mapping[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    current_object_xyz = np.array(tuple(current_object_pos), dtype=float)
    source_object_xyz = np.array(LEGACY_DEFAULT_OBJECT_POS, dtype=float)
    record_object_position = record.get("object_position")
    if isinstance(record_object_position, Mapping):
        source_object_xyz = np.array(
            [
                _number_from_mapping(record_object_position, "x", "object_position"),
                _number_from_mapping(record_object_position, "y", "object_position"),
                _number_from_mapping(record_object_position, "z", "object_position"),
            ],
            dtype=float,
        )
    elif isinstance(record_object_position, (list, tuple)) and len(record_object_position) == 3:
        source_object_xyz = np.array([float(value) for value in record_object_position], dtype=float)
    else:
        saved_distance_to_legacy = float(np.linalg.norm(saved_grasp_xyz - source_object_xyz))
        saved_distance_to_current = float(np.linalg.norm(saved_grasp_xyz - current_object_xyz))
        if saved_distance_to_current <= saved_distance_to_legacy:
            source_object_xyz = current_object_xyz

    offset = current_object_xyz - source_object_xyz
    return saved_grasp_xyz + offset, offset


class URApproachEnv:
    def __init__(
        self,
        robot_urdf: Path = DEFAULT_ROBOT_URDF,
        ee_link_name: str = "tool0",
        gui: bool = False,
        time_step: float = 1.0 / 240.0,
        playback_slowdown: float = 1.0,
        tool_length: float = 0.15,
        tool_radius: float = 0.006,
        tool_tilt_x_deg: float = DEFAULT_TOOL_TILT_X_DEG,
        tool_tilt_y_deg: float = DEFAULT_TOOL_TILT_Y_DEG,
        gripper_x_roll_deg: float = DEFAULT_GRIPPER_X_ROLL_DEG,
        gripper_z_rotation: float = 0.0,
        animate_gripper: bool = False,
        gripper_anim_period: float = 2.0,
        align_blue_to_stem: bool = True,
        tomato_layout: str = "new",
        tomato_z_spin_deg: float = DEFAULT_TOMATO_Z_SPIN_DEG,
        left_tomato_z_spin_offset_deg: float = DEFAULT_LEFT_TOMATO_Z_SPIN_OFFSET_DEG,
        focus_tomato_side: str | None = None,
        focus_tomato_rank: int = 0,
        tool_robot_collision_check: bool = True,
        tool_robot_collision_distance_threshold: float = -0.002,
        ground_collision_check: bool = True,
        ground_collision_distance_threshold: float = -0.002,
        crop_collision_check: bool = True,
        crop_collision_distance_threshold: float = -0.001,
        harvest_condition_overrides: Mapping[str, float] | None = None,
    ) -> None:
        self.robot_urdf = Path(robot_urdf).expanduser().resolve()
        self.ee_link_name = ee_link_name
        self.gui = gui
        self.time_step = time_step
        self.playback_slowdown = max(0.0, float(playback_slowdown))
        self.tool_length = tool_length
        self.tool_radius = tool_radius
        self.tool_tilt_x_deg = float(tool_tilt_x_deg)
        self.tool_tilt_x_rad = math.radians(self.tool_tilt_x_deg)
        self.tool_tilt_y_deg = float(tool_tilt_y_deg)
        self.tool_tilt_y_rad = math.radians(self.tool_tilt_y_deg)
        self.gripper_x_roll_deg = float(gripper_x_roll_deg)
        self.gripper_x_roll_rad = math.radians(self.gripper_x_roll_deg)
        self.gripper_z_rotation = gripper_z_rotation
        self.animate_gripper = animate_gripper
        self.gripper_anim_period = max(gripper_anim_period, self.time_step * 2.0)
        self.align_blue_to_stem = align_blue_to_stem
        self.tomato_layout = tomato_layout
        self.tomato_z_spin_deg = float(tomato_z_spin_deg)
        self.tomato_z_spin_rad = math.radians(self.tomato_z_spin_deg)
        self.left_tomato_z_spin_offset_deg = float(left_tomato_z_spin_offset_deg)
        self.left_tomato_z_spin_offset_rad = math.radians(self.left_tomato_z_spin_offset_deg)
        self.focus_tomato_side = focus_tomato_side
        self.focus_tomato_rank = int(focus_tomato_rank)
        self.gripper_rotation_locked = False
        self.sim_time = 0.0
        self.client_id = -1
        self.robot_id = -1
        self.plane_id = -1
        self.table_id = -1
        self.object_id = -1
        self.tool_id = -1
        self.tool_constraint_id = -1
        self.gripper_id = -1
        self.default_gripper_opening = DEFAULT_GRIPPER_OPENING
        self.gripper_opening = DEFAULT_GRIPPER_OPENING
        self.gripper_z_slider_id = -1
        self.gripper_tf_debug_ids: list[int] = []
        self.tomato_ids: list[int] = []
        self.tomato_part_ids: list[int] = []
        self.tomato_part_ids_by_body: dict[int, list[int]] = {}
        self.tomato_stem_axis_by_body: dict[int, np.ndarray] = {}
        self.tomato_branch_anchor_by_body: dict[int, np.ndarray] = {}
        self.vine_part_ids: list[int] = []
        self.protected_stem_ids: set[int] = set()
        self.harvested_tomato_ids: set[int] = set()
        self.target_stem_axis_world = np.array([0.0, 0.0, 1.0], dtype=float)
        self.target_branch_anchor_world: np.ndarray | None = None
        self.target_vine_top_z = 0.0
        self.grasped_object_id = -1
        self.grasped_object_local_pose: tuple[tuple[float, float, float], tuple[float, float, float, float]] | None = None
        self.grasped_tomato_part_local_poses: list[
            tuple[int, tuple[float, float, float], tuple[float, float, float, float]]
        ] = []
        self.ee_link_index = -1
        self.arm_joint_names: list[str] = []
        self.arm_joint_indices: list[int] = []
        self.lower_limits: list[float] = []
        self.upper_limits: list[float] = []
        self.joint_ranges: list[float] = []
        self.rest_poses: list[float] = []
        self.joint_forces: list[float] = []
        self.ee_tf_debug_ids: list[int] = []
        self.robot_link_names_by_index: dict[int, str] = {-1: "base"}
        self.robot_parent_link_by_index: dict[int, int] = {}
        self.tool_collision_ignored_robot_links: set[int] = set()
        self.ground_collision_ignored_robot_links: set[int] = {-1}
        self.tool_robot_collision_check_enabled = tool_robot_collision_check
        self.tool_robot_collision_distance_threshold = tool_robot_collision_distance_threshold
        self.ground_collision_check_enabled = ground_collision_check
        self.ground_collision_distance_threshold = ground_collision_distance_threshold
        self.crop_collision_check_enabled = crop_collision_check
        self.crop_collision_distance_threshold = crop_collision_distance_threshold
        self.harvest_condition = self._default_harvest_condition()
        if harvest_condition_overrides:
            for key, value in harvest_condition_overrides.items():
                if key in self.harvest_condition and isinstance(value, (int, float)):
                    self.harvest_condition[key] = float(value)
        self.motion_collision: dict[str, object] | None = None

    @staticmethod
    def _default_harvest_condition() -> dict[str, float]:
        return {
            "orientation_candidate_step_deg": 22.5,
            "orientation_candidate_count_each_side": 8.0,
            "orientation_contact_offset_deg": 11.25,
            "gripper_z_candidate_step_deg": 22.5,
            "gripper_z_candidate_count_each_side": 8.0,
            "candidate_contact_weight": 4.0,
            "candidate_planned_contact_weight": 2.0,
            "candidate_x_axis_weight": 8.0,
            "candidate_tool_tip_target_weight": 0.5,
            "candidate_alignment_weight": 0.25,
            "candidate_below_center_weight": 20.0,
            "candidate_collision_penalty": 1000.0,
            "success_x_axis_radius_factor": 0.15,
            "success_contact_tolerance_scale": 1.0,
            "success_blue_alignment_deg": 12.0,
        }

    def _condition_value(self, key: str) -> float:
        return float(self.harvest_condition[key])

    def _condition_int(self, key: str) -> int:
        return max(1, int(round(self._condition_value(key))))

    def connect(self) -> None:
        mode = p.GUI if self.gui else p.DIRECT
        self.client_id = p.connect(mode)
        if self.client_id < 0:
            raise RuntimeError("Failed to connect to PyBullet.")

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.time_step)
        p.setPhysicsEngineParameter(numSolverIterations=120)

        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.resetDebugVisualizerCamera(
                cameraDistance=1.15,
                cameraYaw=92,
                cameraPitch=-12,
                cameraTargetPosition=[
                    DEFAULT_OBJECT_POS[0],
                    DEFAULT_OBJECT_POS[1] + 0.01,
                    DEFAULT_OBJECT_POS[2] + 0.02,
                ],
            )

    def close(self) -> None:
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)

    def _sleep_for_gui(self) -> None:
        if self.gui and self.playback_slowdown > 0.0:
            time.sleep(self.time_step * self.playback_slowdown)

    def _reset_camera_to_tomatoes(self, object_pos: tuple[float, float, float], object_radius: float) -> None:
        if not self.gui:
            return

        object_xyz = np.array(object_pos, dtype=float)
        target = object_xyz + np.array([0.0, 0.015, object_radius * 1.8])
        if self.tomato_layout == "mesh":
            distance = 0.78
            yaw = 94
            pitch = -8
        elif self.tomato_layout == "old":
            distance = 1.15
            yaw = 120
            pitch = -18
        else:
            distance = 0.82
            yaw = 92
            pitch = -10

        p.resetDebugVisualizerCamera(
            cameraDistance=distance,
            cameraYaw=yaw,
            cameraPitch=pitch,
            cameraTargetPosition=target.tolist(),
        )

    def reset(
        self,
        object_pos: Iterable[float],
        object_radius: float,
        initial_joint_pose: Iterable[float] | Mapping[str, float] | None = None,
    ) -> None:
        p.resetSimulation()
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.time_step)
        self.sim_time = 0.0
        self.gripper_rotation_locked = False
        self.gripper_opening = self.default_gripper_opening
        self.tomato_ids.clear()
        self.tomato_part_ids.clear()
        self.tomato_part_ids_by_body.clear()
        self.tomato_stem_axis_by_body.clear()
        self.tomato_branch_anchor_by_body.clear()
        self.vine_part_ids.clear()
        self.protected_stem_ids.clear()
        self.harvested_tomato_ids.clear()
        self.target_stem_axis_world = np.array([0.0, 0.0, 1.0], dtype=float)
        self.target_branch_anchor_world = None
        self.target_vine_top_z = 0.0
        self.grasped_object_id = -1
        self.grasped_object_local_pose = None
        self.grasped_tomato_part_local_poses.clear()
        self.motion_collision = None
        self.plane_id = p.loadURDF("plane.urdf")

        self.table_id = -1
        self.object_id = self._create_object(tuple(object_pos), object_radius)
        self._focus_visible_tomato_if_requested()
        self._add_tomato_tfs(object_radius)
        self._reset_camera_to_tomatoes(tuple(object_pos), object_radius)
        self.robot_id = p.loadURDF(
            str(self.robot_urdf),
            basePosition=[0, 0, 0],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
        )

        self._cache_robot_joints()
        self._disable_robot_scene_collisions()
        self._reset_arm_pose(initial_joint_pose)
        self._attach_tool_rod()
        self._attach_tip_gripper()
        self._add_end_effector_tf()

        for _ in range(120):
            self._step_simulation()

    def approach_object(
        self,
        object_pos: Iterable[float],
        object_radius: float,
        clearance: float,
        steps: int = 120,
        sim_steps_per_waypoint: int = 8,
        target_tolerance: float = 0.025,
        lock_orientation: bool = False,
        approach_roll: float = math.pi / 2.0,
    ) -> ApproachResult:
        object_xyz = np.array(tuple(object_pos), dtype=float)
        approach_dir = object_xyz.copy()
        approach_dir[2] = 0.0
        norm = np.linalg.norm(approach_dir)
        if norm < 1e-6:
            approach_dir = np.array([1.0, 0.0, 0.0])
        else:
            approach_dir /= norm

        target_tip_xyz = object_xyz - approach_dir * (object_radius + clearance)
        start_xyz, start_orn = self._ee_pose()
        start_tip_xyz = self._tool_tip_position()
        if lock_orientation:
            target_orn = start_orn
            tool_axis = self._tool_axis_world(start_orn)
        else:
            target_orn = self._orientation_from_x_axis(approach_dir, approach_roll)
            tool_axis = approach_dir
        target_xyz = target_tip_xyz - tool_axis * self.tool_length

        if self.gui:
            p.addUserDebugLine(start_tip_xyz, target_tip_xyz, [0.1, 0.4, 1.0], 2.0, 0)
            p.addUserDebugLine(target_tip_xyz, object_xyz, [1.0, 0.2, 0.1], 2.0, 0)
            self._add_target_marker(target_tip_xyz)

        min_surface_clearance = float("inf")
        steps = max(2, steps)
        for i in range(steps):
            t = i / (steps - 1)
            smooth_t = t * t * (3.0 - 2.0 * t)
            waypoint = (1.0 - smooth_t) * start_xyz + smooth_t * target_xyz
            self._drive_ik(waypoint, target_orn)

            for _ in range(sim_steps_per_waypoint):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()

            tip_xyz = self._tool_tip_position()
            surface_clearance = np.linalg.norm(tip_xyz - object_xyz) - object_radius
            min_surface_clearance = min(min_surface_clearance, surface_clearance)

        ee_xyz, _ = self._ee_pose()
        tip_xyz = self._tool_tip_position()
        final_target_error = float(np.linalg.norm(tip_xyz - target_tip_xyz))
        final_surface_clearance = float(np.linalg.norm(tip_xyz - object_xyz) - object_radius)

        return ApproachResult(
            reached=final_target_error <= target_tolerance,
            final_target_error=final_target_error,
            final_surface_clearance=final_surface_clearance,
            min_surface_clearance=float(min_surface_clearance),
            ee_position=tuple(float(v) for v in ee_xyz),
            tool_tip_position=tuple(float(v) for v in tip_xyz),
            object_position=tuple(float(v) for v in object_xyz),
        )

    def grasp_object(
        self,
        object_pos: Iterable[float],
        object_radius: float,
        steps: int = 140,
        sim_steps_per_waypoint: int = 8,
        target_tolerance: float = 0.018,
        approach_roll: float = math.pi / 2.0,
        attach_when_grasped: bool = True,
    ) -> GraspResult:
        object_xyz = np.array(tuple(object_pos), dtype=float)
        approach_dir = np.array([0.0, 0.0, -1.0], dtype=float)
        stem_axis = np.array(self.target_stem_axis_world, dtype=float)
        stem_axis /= np.linalg.norm(stem_axis)

        start_xyz, _ = self._ee_pose()
        start_grasp_xyz, _ = self._gripper_grasp_pose()
        if self.align_blue_to_stem and not self.animate_gripper:
            target_orn, self.gripper_z_rotation = self._top_down_orientation_for_gripper_x_axis(
                approach_dir,
                -stem_axis,
            )
            self.gripper_rotation_locked = True
            self._sync_tool_visuals()
        else:
            target_orn = self._orientation_from_x_axis(approach_dir, approach_roll)
        tomato_pos, tomato_orn = p.getBasePositionAndOrientation(self.object_id)
        tomato_rot = np.array(p.getMatrixFromQuaternion(tomato_orn), dtype=float).reshape(3, 3)
        grasp_local_offset = np.array([object_radius * 0.45, 0.0, 0.0], dtype=float)
        grasp_target_xyz = np.array(tomato_pos, dtype=float) + tomato_rot @ grasp_local_offset

        route_targets = self._grasp_route_targets(
            start_grasp_xyz=np.array(start_grasp_xyz, dtype=float),
            grasp_target_xyz=grasp_target_xyz,
            object_radius=object_radius,
            stem_axis=stem_axis,
        )

        if self.gui:
            debug_points = [np.array(start_grasp_xyz, dtype=float), *route_targets]
            for route_start, route_end in zip(debug_points, debug_points[1:]):
                p.addUserDebugLine(route_start.tolist(), route_end.tolist(), [0.2, 0.7, 1.0], 3.0, 0)
            self._add_target_marker(grasp_target_xyz)

        steps = max(2, steps)
        base_segment_steps = max(2, steps // len(route_targets))
        phase_targets = []
        for route_index, route_target in enumerate(route_targets):
            segment_steps = base_segment_steps
            if route_index == len(route_targets) - 1:
                segment_steps = max(2, steps - base_segment_steps * (len(route_targets) - 1))
            phase_targets.append((self._ee_position_for_grasp_target(route_target, target_orn), segment_steps))
        segment_start = start_xyz
        for segment_target, segment_steps in phase_targets:
            for i in range(segment_steps):
                t = i / (segment_steps - 1)
                smooth_t = t * t * (3.0 - 2.0 * t)
                waypoint = (1.0 - smooth_t) * segment_start + smooth_t * segment_target
                self._drive_ik(waypoint, target_orn)

                for _ in range(sim_steps_per_waypoint):
                    self._step_simulation()
                    if self.gui:
                        self._sleep_for_gui()
            segment_start = segment_target

        final_target_xyz = phase_targets[-1][0]
        for _ in range(max(24, sim_steps_per_waypoint * 3)):
            self._drive_ik(final_target_xyz, target_orn)
            self._step_simulation()
            if self.gui:
                self._sleep_for_gui()

        ee_xyz, _ = self._ee_pose()
        grasp_xyz, _ = self._gripper_grasp_pose()
        tip_xyz = self._tool_tip_position()
        final_error = float(np.linalg.norm(np.array(grasp_xyz) - grasp_target_xyz))
        grasped = final_error <= target_tolerance
        if grasped and attach_when_grasped:
            self._attach_grasped_object_to_gripper()

        return GraspResult(
            grasped=grasped,
            final_grasp_error=final_error,
            grasp_position=tuple(float(v) for v in grasp_xyz),
            grasp_target_position=tuple(float(v) for v in grasp_target_xyz),
            ee_position=tuple(float(v) for v in ee_xyz),
            tool_tip_position=tuple(float(v) for v in tip_xyz),
            object_position=tuple(float(v) for v in object_xyz),
        )

    def _grasp_route_targets(
        self,
        start_grasp_xyz: np.ndarray,
        grasp_target_xyz: np.ndarray,
        object_radius: float,
        stem_axis: np.ndarray,
        side_clearance: float | None = None,
        over_stem_z: float | None = None,
    ) -> list[np.ndarray]:
        _ = start_grasp_xyz, object_radius, stem_axis, side_clearance, over_stem_z
        return [np.array(grasp_target_xyz, dtype=float)]

    def _stem_avoid_direction(self, grasp_target_xyz: np.ndarray, stem_axis: np.ndarray) -> np.ndarray:
        if self.target_branch_anchor_world is not None:
            stem_avoid_direction = np.array(grasp_target_xyz, dtype=float) - self.target_branch_anchor_world
        else:
            stem_avoid_direction = -np.array(stem_axis, dtype=float)
        stem_avoid_direction[2] = 0.0
        stem_avoid_norm = np.linalg.norm(stem_avoid_direction)
        if stem_avoid_norm < 1e-6:
            return np.array([0.0, -1.0, 0.0], dtype=float)
        return stem_avoid_direction / stem_avoid_norm

    def run_teach_grasp(
        self,
        object_pos: Iterable[float],
        object_radius: float,
        save_path: Path = ROOT / "taught_grasps.json",
    ) -> None:
        if not self.gui:
            raise RuntimeError("--teach-grasp requires --gui.")

        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
        object_xyz = np.array(tuple(object_pos), dtype=float)
        approach_dir = np.array([0.0, 0.0, -1.0], dtype=float)
        stem_axis = np.array(self.target_stem_axis_world, dtype=float)
        stem_axis /= np.linalg.norm(stem_axis)
        target_orn, base_gripper_z_rotation = self._top_down_orientation_for_gripper_x_axis(
            approach_dir,
            -stem_axis,
        )
        self.gripper_rotation_locked = True
        default_grasp_local_x = object_radius * 0.45

        slider_ids = {
            "local_x": p.addUserDebugParameter("teach tomato-local X m", -0.08, 0.08, default_grasp_local_x),
            "local_y": p.addUserDebugParameter("teach tomato-local Y m", -0.08, 0.08, 0.0),
            "local_z": p.addUserDebugParameter("teach tomato-local Z m", -0.08, 0.08, 0.0),
            "over_height": p.addUserDebugParameter("teach over-height above target m", 0.08, 0.35, 0.16),
            "side_clearance": p.addUserDebugParameter("teach stem-side clearance m", 0.05, 0.35, 0.14),
            "extra_rot_deg": p.addUserDebugParameter("teach gripper extra rot deg", -90.0, 90.0, 0.0),
        }

        print("teach_grasp: sliders are active in the PyBullet GUI.")
        print("teach_grasp: press S in the PyBullet window to append the current pose to taught_grasps.json.")

        current_payload: dict[str, object] = {}
        while True:
            local_offset = np.array(
                [
                    p.readUserDebugParameter(slider_ids["local_x"]),
                    p.readUserDebugParameter(slider_ids["local_y"]),
                    p.readUserDebugParameter(slider_ids["local_z"]),
                ],
                dtype=float,
            )
            over_height = float(p.readUserDebugParameter(slider_ids["over_height"]))
            side_clearance = float(p.readUserDebugParameter(slider_ids["side_clearance"]))
            extra_rot_deg = float(p.readUserDebugParameter(slider_ids["extra_rot_deg"]))

            tomato_pos, tomato_orn = p.getBasePositionAndOrientation(self.object_id)
            tomato_rot = np.array(p.getMatrixFromQuaternion(tomato_orn), dtype=float).reshape(3, 3)
            grasp_target_xyz = np.array(tomato_pos, dtype=float) + tomato_rot @ local_offset

            self.gripper_z_rotation = base_gripper_z_rotation + math.radians(extra_rot_deg)
            ee_target_xyz = self._ee_position_for_grasp_target(grasp_target_xyz, target_orn)
            self._drive_ik(ee_target_xyz, target_orn)

            start_grasp_xyz, _ = self._gripper_grasp_pose()
            route_targets = self._grasp_route_targets(
                start_grasp_xyz=np.array(start_grasp_xyz, dtype=float),
                grasp_target_xyz=grasp_target_xyz,
                object_radius=object_radius,
                stem_axis=stem_axis,
                side_clearance=side_clearance,
                over_stem_z=grasp_target_xyz[2] + over_height,
            )
            debug_points = [np.array(start_grasp_xyz, dtype=float), *route_targets]
            for route_start, route_end in zip(debug_points, debug_points[1:]):
                p.addUserDebugLine(
                    route_start.tolist(),
                    route_end.tolist(),
                    [0.2, 0.7, 1.0],
                    lineWidth=2.0,
                    lifeTime=0.12,
                )
            marker_half = object_radius * 0.35
            for axis in np.eye(3):
                p.addUserDebugLine(
                    (grasp_target_xyz - axis * marker_half).tolist(),
                    (grasp_target_xyz + axis * marker_half).tolist(),
                    [1.0, 0.95, 0.1],
                    lineWidth=2.0,
                    lifeTime=0.12,
                )
            p.addUserDebugText(
                "teach grasp target",
                (grasp_target_xyz + np.array([0.0, 0.0, object_radius * 0.9])).tolist(),
                textColorRGB=[1.0, 0.95, 0.1],
                textSize=0.9,
                lifeTime=0.12,
            )

            ee_xyz, ee_orn = self._ee_pose()
            current_payload = {
                "name": f"teach_grasp_{time.strftime('%Y%m%d_%H%M%S')}",
                "tomato_layout": self.tomato_layout,
                "object_position": [float(v) for v in object_xyz],
                "object_radius": float(object_radius),
                "grasp_offset_tomato_local": [float(v) for v in local_offset],
                "grasp_target_world": [float(v) for v in grasp_target_xyz],
                "ee_target_world": [float(v) for v in ee_target_xyz],
                "ee_position_world": [float(v) for v in ee_xyz],
                "ee_orientation_xyzw": [float(v) for v in ee_orn],
                "gripper_z_rotation_deg": float(math.degrees(self.gripper_z_rotation)),
                "gripper_extra_rotation_deg": extra_rot_deg,
                "over_height_above_target_m": over_height,
                "side_clearance_m": side_clearance,
                "target_stem_axis_world": [float(v) for v in stem_axis],
            }

            keys = p.getKeyboardEvents()
            save_pressed = any(
                key_code in keys and keys[key_code] & p.KEY_WAS_TRIGGERED
                for key_code in (ord("s"), ord("S"))
            )
            if save_pressed:
                self._save_taught_grasp(save_path, current_payload)

            self._step_simulation()
            self._sleep_for_gui()

    def _save_taught_grasp(self, save_path: Path, payload: dict[str, object]) -> None:
        save_path = Path(save_path).expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if save_path.exists():
            try:
                data = json.loads(save_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = []
        else:
            data = []
        if not isinstance(data, list):
            data = [data]
        data.append(payload)
        save_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"saved_teach_grasp: {save_path}")

    def carry_grasped_object(
        self,
        delta_xyz: Iterable[float] = (0.0, 0.0, 0.10),
        steps: int = 80,
        sim_steps_per_waypoint: int = 8,
    ) -> None:
        start_xyz, target_orn = self._ee_pose()
        target_xyz = start_xyz + np.array(tuple(delta_xyz), dtype=float)

        steps = max(2, steps)
        for i in range(steps):
            t = i / (steps - 1)
            smooth_t = t * t * (3.0 - 2.0 * t)
            waypoint = (1.0 - smooth_t) * start_xyz + smooth_t * target_xyz
            self._drive_ik(waypoint, target_orn)

            for _ in range(sim_steps_per_waypoint):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()

    def approach_taught_joint_grasp(
        self,
        target_joint_pose: Iterable[float] | Mapping[str, float],
        target_gripper_z_rotation: float,
        steps: int = 160,
        sim_steps_per_waypoint: int = 8,
    ) -> dict[str, object]:
        return self.move_to_joint_pose(
            target_joint_pose=target_joint_pose,
            target_gripper_z_rotation=target_gripper_z_rotation,
            steps=steps,
            sim_steps_per_waypoint=sim_steps_per_waypoint,
        )

    def current_arm_joint_pose(self) -> dict[str, float]:
        return {
            joint_name: float(p.getJointState(self.robot_id, joint_index)[0])
            for joint_name, joint_index in zip(self.arm_joint_names, self.arm_joint_indices)
        }

    def _current_arm_joint_values(self) -> np.ndarray:
        return np.array(
            [p.getJointState(self.robot_id, joint_index)[0] for joint_index in self.arm_joint_indices],
            dtype=float,
        )

    def _reset_to_joint_values_direct(
        self,
        joint_values: Iterable[float],
        gripper_z_rotation: float | None = None,
    ) -> None:
        values = np.array(tuple(joint_values), dtype=float)
        for joint_index, joint_value in zip(self.arm_joint_indices, values):
            p.resetJointState(self.robot_id, joint_index, float(joint_value))
            p.setJointMotorControl2(
                self.robot_id,
                joint_index,
                p.POSITION_CONTROL,
                targetPosition=float(joint_value),
                force=250.0,
            )
        if gripper_z_rotation is not None:
            self.gripper_z_rotation = float(gripper_z_rotation)
            self.gripper_rotation_locked = True
        self._sync_tool_visuals()
        p.performCollisionDetection()

    def move_to_joint_pose(
        self,
        target_joint_pose: Iterable[float] | Mapping[str, float],
        target_gripper_z_rotation: float | None = None,
        steps: int = 160,
        sim_steps_per_waypoint: int = 8,
    ) -> dict[str, object]:
        self._reset_motion_collision_state()
        start_joint_pose = np.array(
            [p.getJointState(self.robot_id, joint_index)[0] for joint_index in self.arm_joint_indices],
            dtype=float,
        )
        target_joint_values = np.array(self._arm_joint_values_from_pose(target_joint_pose), dtype=float)
        start_gripper_z_rotation = float(self.gripper_z_rotation)
        if target_gripper_z_rotation is None:
            target_gripper_z_rotation = start_gripper_z_rotation
        else:
            target_gripper_z_rotation = float(target_gripper_z_rotation)
        self.gripper_rotation_locked = True

        steps = max(2, steps)
        for i in range(steps):
            t = i / (steps - 1)
            smooth_t = t * t * (3.0 - 2.0 * t)
            joint_values = (1.0 - smooth_t) * start_joint_pose + smooth_t * target_joint_values
            self.gripper_z_rotation = (
                (1.0 - smooth_t) * start_gripper_z_rotation + smooth_t * target_gripper_z_rotation
            )
            p.setJointMotorControlArray(
                self.robot_id,
                self.arm_joint_indices,
                p.POSITION_CONTROL,
                targetPositions=joint_values.tolist(),
                forces=self.joint_forces,
                positionGains=[0.10] * len(self.arm_joint_indices),
                velocityGains=[1.0] * len(self.arm_joint_indices),
            )

            for _ in range(sim_steps_per_waypoint):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break
            if self.motion_collision is not None:
                break

        if self.motion_collision is None:
            self.gripper_z_rotation = target_gripper_z_rotation
            p.setJointMotorControlArray(
                self.robot_id,
                self.arm_joint_indices,
                p.POSITION_CONTROL,
                targetPositions=target_joint_values.tolist(),
                forces=self.joint_forces,
                positionGains=[0.10] * len(self.arm_joint_indices),
                velocityGains=[1.0] * len(self.arm_joint_indices),
            )
            for _ in range(max(24, sim_steps_per_waypoint * 3)):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break

        current_joint_values = np.array(
            [p.getJointState(self.robot_id, joint_index)[0] for joint_index in self.arm_joint_indices],
            dtype=float,
        )
        return {
            "joint_error_rad": float(np.linalg.norm(current_joint_values - target_joint_values)),
            "max_joint_error_rad": float(np.max(np.abs(current_joint_values - target_joint_values))),
            "gripper_z_error_rad": float(abs(self.gripper_z_rotation - target_gripper_z_rotation)),
            **self._motion_collision_result(),
        }

    def rotate_gripper_z(
        self,
        delta_angle: float,
        steps: int = 60,
        sim_steps_per_waypoint: int = 8,
        ignore_crop_collision: bool = False,
    ) -> dict[str, object]:
        crop_collision_check_enabled = self.crop_collision_check_enabled
        if ignore_crop_collision:
            self.crop_collision_check_enabled = False
        self._reset_motion_collision_state()
        try:
            start_gripper_z_rotation = float(self.gripper_z_rotation)
            target_gripper_z_rotation = start_gripper_z_rotation + float(delta_angle)
            self.gripper_rotation_locked = True

            steps = max(2, steps)
            for i in range(steps):
                t = i / (steps - 1)
                smooth_t = t * t * (3.0 - 2.0 * t)
                self.gripper_z_rotation = (
                    (1.0 - smooth_t) * start_gripper_z_rotation + smooth_t * target_gripper_z_rotation
                )
                for _ in range(sim_steps_per_waypoint):
                    self._step_simulation()
                    if self.gui:
                        self._sleep_for_gui()
                    if self.motion_collision is not None:
                        break
                if self.motion_collision is not None:
                    break

            if self.motion_collision is None:
                self.gripper_z_rotation = target_gripper_z_rotation
                for _ in range(max(12, sim_steps_per_waypoint * 2)):
                    self._step_simulation()
                    if self.gui:
                        self._sleep_for_gui()
                    if self.motion_collision is not None:
                        break

            return {
                "start_gripper_z_rotation_rad": start_gripper_z_rotation,
                "target_gripper_z_rotation_rad": target_gripper_z_rotation,
                "delta_gripper_z_rotation_rad": float(delta_angle),
                "crop_collision_ignored": bool(ignore_crop_collision),
                **self._motion_collision_result(),
            }
        finally:
            self.crop_collision_check_enabled = crop_collision_check_enabled

    def _recover_to_joint_pose_ignoring_tool_collision(
        self,
        target_joint_pose: Iterable[float] | Mapping[str, float],
        target_gripper_z_rotation: float | None = None,
        steps: int = 60,
        sim_steps_per_waypoint: int = 4,
    ) -> bool:
        tool_robot_collision_check_enabled = self.tool_robot_collision_check_enabled
        ground_collision_check_enabled = self.ground_collision_check_enabled
        crop_collision_check_enabled = self.crop_collision_check_enabled
        self.tool_robot_collision_check_enabled = False
        self.ground_collision_check_enabled = False
        self.crop_collision_check_enabled = False
        try:
            self._reset_motion_collision_state()
            result = self.move_to_joint_pose(
                target_joint_pose=target_joint_pose,
                target_gripper_z_rotation=target_gripper_z_rotation,
                steps=steps,
                sim_steps_per_waypoint=sim_steps_per_waypoint,
            )
            return float(result["max_joint_error_rad"]) <= 0.03
        finally:
            self.tool_robot_collision_check_enabled = tool_robot_collision_check_enabled
            self.ground_collision_check_enabled = ground_collision_check_enabled
            self.crop_collision_check_enabled = crop_collision_check_enabled
            self._reset_motion_collision_state()

    def approach_grasp_frame_to_position(
        self,
        grasp_target_xyz: Iterable[float],
        ee_orientation: tuple[float, float, float, float],
        target_gripper_z_rotation: float,
        object_radius: float,
        tool_tip_target_xyz: Iterable[float] | None = None,
        steps: int = 160,
        sim_steps_per_waypoint: int = 8,
    ) -> dict[str, object]:
        self._reset_motion_collision_state()
        grasp_target = np.array(tuple(grasp_target_xyz), dtype=float)
        start_gripper_z_rotation = float(self.gripper_z_rotation)
        target_gripper_z_rotation = float(target_gripper_z_rotation)
        self.gripper_rotation_locked = True
        tool_tip_target = (
            np.array(tuple(tool_tip_target_xyz), dtype=float)
            if tool_tip_target_xyz is not None
            else None
        )
        precision_threshold = min(object_radius * 0.08, 0.003)
        stem_axis = np.array(self.target_stem_axis_world, dtype=float)
        stem_axis /= np.linalg.norm(stem_axis)
        start_ee_xyz, _ = self._ee_pose()
        start_grasp_xyz, _ = self._gripper_grasp_pose()
        route_targets = self._grasp_route_targets(
            start_grasp_xyz=np.array(start_grasp_xyz, dtype=float),
            grasp_target_xyz=grasp_target,
            object_radius=object_radius,
            stem_axis=stem_axis,
        )

        if self.gui:
            debug_points = [np.array(start_grasp_xyz, dtype=float), *route_targets]
            for route_start, route_end in zip(debug_points, debug_points[1:]):
                p.addUserDebugLine(route_start.tolist(), route_end.tolist(), [0.2, 0.7, 1.0], 2.0, 0.6)

        steps = max(2, steps)
        base_segment_steps = max(2, steps // len(route_targets))
        phase_targets: list[tuple[np.ndarray, int]] = []
        for route_index, route_target in enumerate(route_targets):
            segment_steps = base_segment_steps
            if route_index == len(route_targets) - 1:
                segment_steps = max(2, steps - base_segment_steps * (len(route_targets) - 1))
            phase_targets.append(
                (
                    self._ee_position_for_grasp_target(
                        route_target,
                        ee_orientation,
                        gripper_z_rotation=target_gripper_z_rotation,
                    ),
                    segment_steps,
                )
            )

        segment_start = start_ee_xyz
        elapsed_steps = 0
        total_segment_steps = max(1, sum(segment_steps for _, segment_steps in phase_targets))
        for segment_target, segment_steps in phase_targets:
            for i in range(segment_steps):
                t = i / (segment_steps - 1)
                smooth_t = t * t * (3.0 - 2.0 * t)
                rotation_t = min(1.0, elapsed_steps / total_segment_steps)
                rotation_smooth_t = rotation_t * rotation_t * (3.0 - 2.0 * rotation_t)
                self.gripper_z_rotation = (
                    (1.0 - rotation_smooth_t) * start_gripper_z_rotation
                    + rotation_smooth_t * target_gripper_z_rotation
                )
                waypoint = (1.0 - smooth_t) * segment_start + smooth_t * segment_target
                self._drive_ik(waypoint, ee_orientation)
                for _ in range(sim_steps_per_waypoint):
                    self._step_simulation()
                    if self.gui:
                        self._sleep_for_gui()
                    if self.motion_collision is not None:
                        break
                if self.motion_collision is not None:
                    break
                elapsed_steps += 1
            if self.motion_collision is not None:
                break
            segment_start = segment_target

        if self.motion_collision is None:
            self.gripper_z_rotation = target_gripper_z_rotation
        final_target_xyz = (
            self._ee_position_for_tool_tip_target(tool_tip_target, ee_orientation)
            if tool_tip_target is not None
            else phase_targets[-1][0]
        )
        if self.motion_collision is None:
            for _ in range(max(64, sim_steps_per_waypoint * 8)):
                self._drive_ik(final_target_xyz, ee_orientation)
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break

        grasp_xyz, grasp_orn = self._gripper_grasp_pose()
        tool_tip_xyz = self._tool_tip_position()
        if (
            self.motion_collision is None
            and tool_tip_target is not None
            and float(np.linalg.norm(tool_tip_xyz - tool_tip_target)) > precision_threshold
        ):
            self._reset_to_ik_pose(final_target_xyz, ee_orientation)
            for _ in range(max(12, sim_steps_per_waypoint * 2)):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break
            grasp_xyz, grasp_orn = self._gripper_grasp_pose()
            tool_tip_xyz = self._tool_tip_position()
        refinement_error = (
            float(np.linalg.norm(tool_tip_xyz - tool_tip_target))
            if tool_tip_target is not None
            else float(np.linalg.norm(np.array(grasp_xyz) - grasp_target))
        )
        position_only_refined = False
        if self.motion_collision is None and refinement_error > precision_threshold:
            position_only_refined = True
            if tool_tip_target is not None:
                self._servo_tool_tip_position(
                    tool_tip_target_xyz=tool_tip_target,
                    target_orientation=ee_orientation,
                    steps=max(60, steps // 2),
                    sim_steps_per_waypoint=sim_steps_per_waypoint,
                )
            else:
                self._servo_grasp_frame_position(
                    grasp_target_xyz=grasp_target,
                    steps=max(60, steps // 2),
                    sim_steps_per_waypoint=sim_steps_per_waypoint,
                )
            grasp_xyz, grasp_orn = self._gripper_grasp_pose()
            tool_tip_xyz = self._tool_tip_position()

        tool_tip_target_error = (
            float(np.linalg.norm(tool_tip_xyz - tool_tip_target))
            if tool_tip_target is not None
            else 0.0
        )

        return {
            "final_grasp_error_m": float(np.linalg.norm(np.array(grasp_xyz) - grasp_target)),
            "grasp_position": tuple(float(v) for v in grasp_xyz),
            "grasp_orientation": tuple(float(v) for v in grasp_orn),
            "grasp_target_position": tuple(float(v) for v in grasp_target),
            "tool_tip_position": tuple(float(v) for v in tool_tip_xyz),
            "tool_tip_target_error_m": tool_tip_target_error,
            "position_only_refined": position_only_refined,
            **self._motion_collision_result(),
        }

    def _servo_grasp_frame_position(
        self,
        grasp_target_xyz: np.ndarray,
        steps: int = 80,
        sim_steps_per_waypoint: int = 8,
    ) -> None:
        grasp_target = np.array(grasp_target_xyz, dtype=float)
        steps = max(2, steps)
        for _ in range(steps):
            grasp_xyz, _ = self._gripper_grasp_pose()
            correction = grasp_target - np.array(grasp_xyz, dtype=float)
            if float(np.linalg.norm(correction)) <= 0.002:
                break
            ee_xyz, _ = self._ee_pose()
            self._drive_ik(ee_xyz + correction, None)
            for _ in range(sim_steps_per_waypoint):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break
            if self.motion_collision is not None:
                break

    def _servo_tool_tip_position(
        self,
        tool_tip_target_xyz: np.ndarray,
        target_orientation: tuple[float, float, float, float] | None = None,
        steps: int = 80,
        sim_steps_per_waypoint: int = 8,
    ) -> None:
        tool_tip_target = np.array(tool_tip_target_xyz, dtype=float)
        steps = max(2, steps)
        for _ in range(steps):
            tip_xyz = self._tool_tip_position()
            correction = tool_tip_target - np.array(tip_xyz, dtype=float)
            if float(np.linalg.norm(correction)) <= 0.002:
                break
            ee_xyz, _ = self._ee_pose()
            self._drive_ik(ee_xyz + correction, target_orientation)
            for _ in range(sim_steps_per_waypoint):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break
            if self.motion_collision is not None:
                break

        for _ in range(10):
            if self.motion_collision is not None:
                break
            tip_xyz = self._tool_tip_position()
            correction = tool_tip_target - np.array(tip_xyz, dtype=float)
            if float(np.linalg.norm(correction)) <= 0.0015:
                break
            ee_xyz, _ = self._ee_pose()
            self._reset_to_ik_pose(ee_xyz + correction, target_orientation)
            for _ in range(max(2, sim_steps_per_waypoint)):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break

    def _gripper_inner_fingertip_local_positions(self) -> tuple[np.ndarray, np.ndarray]:
        dims = self._gripper_dimensions()
        half_opening = dims["opening"] * 0.5
        cap_inner_half_width = dims["finger_thickness"] * 0.8
        tip_z = dims["palm_depth"] + dims["finger_len"]
        blue_tip_local = np.array([-half_opening + cap_inner_half_width, 0.0, tip_z], dtype=float)
        orange_tip_local = np.array([half_opening - cap_inner_half_width, 0.0, tip_z], dtype=float)
        return blue_tip_local, orange_tip_local

    def _tomato_fingertip_contact_half_span(self, object_radius: float) -> float:
        blue_tip_local, orange_tip_local = self._gripper_inner_fingertip_local_positions()
        gripper_half_span = float((orange_tip_local[0] - blue_tip_local[0]) * 0.5)
        return min(gripper_half_span, float(object_radius) * 1.06)

    def _tomato_fingertip_contact_local_positions(self, object_radius: float) -> tuple[np.ndarray, np.ndarray]:
        contact_half_span = self._tomato_fingertip_contact_half_span(object_radius)
        blue_target_local = np.array([0.0, 0.0, contact_half_span], dtype=float)
        orange_target_local = np.array([0.0, 0.0, -contact_half_span], dtype=float)
        return blue_target_local, orange_target_local

    def _fingertip_contact_metrics(
        self,
        tomato_pos: tuple[float, float, float],
        tomato_orn: tuple[float, float, float, float],
        object_radius: float,
    ) -> dict[str, object]:
        if self.gripper_id < 0:
            return {
                "blue_contact_error_m": float("inf"),
                "orange_contact_error_m": float("inf"),
                "max_contact_error_m": float("inf"),
            }

        gripper_pos, gripper_orn = p.getBasePositionAndOrientation(self.gripper_id)
        gripper_rot = np.array(p.getMatrixFromQuaternion(gripper_orn), dtype=float).reshape(3, 3)
        tomato_rot = np.array(p.getMatrixFromQuaternion(tomato_orn), dtype=float).reshape(3, 3)
        tomato_xyz = np.array(tomato_pos, dtype=float)

        blue_tip_local, orange_tip_local = self._gripper_inner_fingertip_local_positions()
        blue_target_local, orange_target_local = self._tomato_fingertip_contact_local_positions(object_radius)

        blue_tip_world = np.array(gripper_pos, dtype=float) + gripper_rot @ blue_tip_local
        orange_tip_world = np.array(gripper_pos, dtype=float) + gripper_rot @ orange_tip_local
        blue_target_world = tomato_xyz + tomato_rot @ blue_target_local
        orange_target_world = tomato_xyz + tomato_rot @ orange_target_local

        blue_tip_tomato_local = tomato_rot.T @ (blue_tip_world - tomato_xyz)
        orange_tip_tomato_local = tomato_rot.T @ (orange_tip_world - tomato_xyz)
        blue_error = float(np.linalg.norm(blue_tip_world - blue_target_world))
        orange_error = float(np.linalg.norm(orange_tip_world - orange_target_world))
        return {
            "blue_contact_error_m": blue_error,
            "orange_contact_error_m": orange_error,
            "max_contact_error_m": max(blue_error, orange_error),
            "blue_contact_local": tuple(float(v) for v in blue_tip_tomato_local),
            "orange_contact_local": tuple(float(v) for v in orange_tip_tomato_local),
            "blue_contact_target_local": tuple(float(v) for v in blue_target_local),
            "orange_contact_target_local": tuple(float(v) for v in orange_target_local),
        }

    def _snap_active_tomato_to_gripper_contacts(
        self,
        tomato_pos: tuple[float, float, float],
        tomato_orn: tuple[float, float, float, float],
        object_radius: float,
    ) -> dict[str, object]:
        if self.object_id < 0 or self.gripper_id < 0:
            return self._fingertip_contact_metrics(tomato_pos, tomato_orn, object_radius)

        gripper_pos, gripper_orn = p.getBasePositionAndOrientation(self.gripper_id)
        gripper_rot = np.array(p.getMatrixFromQuaternion(gripper_orn), dtype=float).reshape(3, 3)
        tomato_rot = np.array(p.getMatrixFromQuaternion(tomato_orn), dtype=float).reshape(3, 3)
        tomato_xyz = np.array(tomato_pos, dtype=float)

        blue_tip_local, orange_tip_local = self._gripper_inner_fingertip_local_positions()
        blue_target_local, orange_target_local = self._tomato_fingertip_contact_local_positions(object_radius)
        blue_tip_world = np.array(gripper_pos, dtype=float) + gripper_rot @ blue_tip_local
        orange_tip_world = np.array(gripper_pos, dtype=float) + gripper_rot @ orange_tip_local
        tomato_from_blue = blue_tip_world - tomato_rot @ blue_target_local
        tomato_from_orange = orange_tip_world - tomato_rot @ orange_target_local
        snapped_tomato_pos = (tomato_from_blue + tomato_from_orange) * 0.5
        tool_tip_world = self._tool_tip_position()
        if float(tool_tip_world[2] - snapped_tomato_pos[2]) < 0.0:
            return self._fingertip_contact_metrics(tomato_pos, tomato_orn, object_radius)

        snap_delta = snapped_tomato_pos - tomato_xyz

        if float(np.linalg.norm(snap_delta)) > object_radius * 0.65:
            return self._fingertip_contact_metrics(tomato_pos, tomato_orn, object_radius)

        p.resetBasePositionAndOrientation(self.object_id, snapped_tomato_pos.tolist(), tomato_orn)
        for part_id in self.tomato_part_ids:
            part_pos, part_orn = p.getBasePositionAndOrientation(part_id)
            p.resetBasePositionAndOrientation(part_id, (np.array(part_pos, dtype=float) + snap_delta).tolist(), part_orn)

        return self._fingertip_contact_metrics(
            tuple(float(v) for v in snapped_tomato_pos),
            tomato_orn,
            object_radius,
        )

    def _gripper_orientation_with_blue_finger_to_calyx(
        self,
        z_axis_angle: float,
        blue_finger_to_calyx: bool = True,
    ) -> tuple[float, float, float, float]:
        gripper_x_axis = np.array(
            [0.0, 0.0, -1.0 if blue_finger_to_calyx else 1.0],
            dtype=float,
        )
        z_axis = np.array([math.cos(z_axis_angle), math.sin(z_axis_angle), 0.0], dtype=float)
        y_axis = np.cross(z_axis, gripper_x_axis)
        y_axis /= np.linalg.norm(y_axis)
        rotation = np.column_stack((gripper_x_axis, y_axis, z_axis))
        return self._quaternion_from_rotation_matrix(rotation)

    def _gripper_orientation_candidates_with_blue_finger_to_calyx(
        self,
        reference_rotation: np.ndarray,
        tool_tip_x_sign: float | None = None,
    ) -> list[tuple[float, float, float, float]]:
        gripper_x_axis = np.array([0.0, 0.0, -1.0], dtype=float)
        z_hint = np.array(reference_rotation[:, 2], dtype=float)
        z_hint -= gripper_x_axis * float(np.dot(z_hint, gripper_x_axis))
        reference_angle = 0.0
        if np.linalg.norm(z_hint) > 1e-6:
            reference_angle = math.atan2(float(z_hint[1]), float(z_hint[0]))

        step = math.radians(self._condition_value("orientation_candidate_step_deg"))
        candidate_count = self._condition_int("orientation_candidate_count_each_side")
        angles = [
            reference_angle,
            *[index * step for index in range(-candidate_count, candidate_count)],
        ]
        if tool_tip_x_sign is not None:
            contact_angle = math.pi if float(tool_tip_x_sign) >= 0.0 else 0.0
            contact_offset = math.radians(self._condition_value("orientation_contact_offset_deg"))
            angles = [
                contact_angle,
                reference_angle,
                contact_angle - contact_offset,
                contact_angle + contact_offset,
                *[index * step for index in range(-candidate_count, candidate_count)],
            ]
        unique_angles: list[float] = []
        for angle in angles:
            normalized = math.atan2(math.sin(angle), math.cos(angle))
            if all(abs(math.atan2(math.sin(normalized - existing), math.cos(normalized - existing))) > 1e-4 for existing in unique_angles):
                unique_angles.append(normalized)
        return [
            self._gripper_orientation_with_blue_finger_to_calyx(angle, blue_finger_to_calyx=True)
            for angle in unique_angles
        ]

    def _gripper_z_rotation_candidates(self, reference_rotation: float) -> list[float]:
        step = math.radians(self._condition_value("gripper_z_candidate_step_deg"))
        candidate_count = self._condition_int("gripper_z_candidate_count_each_side")
        offsets = [0.0, *[index * step for index in range(-candidate_count, candidate_count + 1) if index != 0]]
        return [float(reference_rotation + offset) for offset in offsets]

    def _candidate_for_fingertip_contact_grasp(
        self,
        tomato_pos: tuple[float, float, float],
        tomato_orn: tuple[float, float, float, float],
        object_radius: float,
        local_grasp_orientation: tuple[float, float, float, float],
        target_gripper_z_rotation: float,
    ) -> dict[str, object]:
        base_to_grasp_local = np.array(self._gripper_grasp_local_position(), dtype=float)
        local_grasp_rot = np.array(p.getMatrixFromQuaternion(local_grasp_orientation), dtype=float).reshape(3, 3)
        blue_tip_local, orange_tip_local = self._gripper_inner_fingertip_local_positions()
        blue_target_local, orange_target_local = self._tomato_fingertip_contact_local_positions(object_radius)
        tool_tip_local_from_blue = blue_target_local - local_grasp_rot @ blue_tip_local
        tool_tip_local_from_orange = orange_target_local - local_grasp_rot @ orange_tip_local
        tool_tip_local = (tool_tip_local_from_blue + tool_tip_local_from_orange) * 0.5
        local_grasp_position_array = tool_tip_local + local_grasp_rot @ base_to_grasp_local
        local_grasp_position = tuple(float(v) for v in local_grasp_position_array)
        grasp_target_xyz, grasp_target_orn = p.multiplyTransforms(
            tomato_pos,
            tomato_orn,
            local_grasp_position,
            local_grasp_orientation,
        )
        tool_tip_target_xyz, _ = p.multiplyTransforms(
            tomato_pos,
            tomato_orn,
            tuple(float(v) for v in tool_tip_local),
            [0.0, 0.0, 0.0, 1.0],
        )
        target_tool_tip_above_center = float(tool_tip_target_xyz[2] - tomato_pos[2])
        planned_blue_contact_local = tool_tip_local + local_grasp_rot @ blue_tip_local
        planned_orange_contact_local = tool_tip_local + local_grasp_rot @ orange_tip_local
        planned_blue_contact_error = float(np.linalg.norm(planned_blue_contact_local - blue_target_local))
        planned_orange_contact_error = float(np.linalg.norm(planned_orange_contact_local - orange_target_local))
        planned_max_contact_error = max(planned_blue_contact_error, planned_orange_contact_error)
        target_ee_orientation = self._ee_orientation_for_gripper_orientation(
            grasp_target_orn,
            target_gripper_z_rotation,
        )

        saved_joint_states = [p.getJointState(self.robot_id, joint_index)[0] for joint_index in self.arm_joint_indices]
        saved_gripper_z_rotation = float(self.gripper_z_rotation)
        saved_gripper_rotation_locked = self.gripper_rotation_locked

        self.gripper_z_rotation = float(target_gripper_z_rotation)
        self.gripper_rotation_locked = True
        ee_target_xyz = self._ee_position_for_grasp_target(np.array(grasp_target_xyz, dtype=float), target_ee_orientation)
        joint_targets = p.calculateInverseKinematics(
            bodyUniqueId=self.robot_id,
            endEffectorLinkIndex=self.ee_link_index,
            targetPosition=ee_target_xyz.tolist(),
            targetOrientation=target_ee_orientation,
            lowerLimits=self.lower_limits,
            upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges,
            restPoses=self.rest_poses,
            jointDamping=[0.05] * len(self.arm_joint_indices),
            maxNumIterations=100,
            residualThreshold=1e-5,
        )
        for joint_index, joint_value in zip(self.arm_joint_indices, joint_targets[: len(self.arm_joint_indices)]):
            p.resetJointState(self.robot_id, joint_index, float(joint_value))
        self._sync_tool_visuals()

        tool_tip_xyz = self._tool_tip_position()
        _, grasp_orn = self._gripper_grasp_pose()
        inv_tomato_pos, inv_tomato_orn = p.invertTransform(tomato_pos, tomato_orn)
        tool_tip_local_position, _ = p.multiplyTransforms(
            inv_tomato_pos,
            inv_tomato_orn,
            tool_tip_xyz.tolist(),
            [0.0, 0.0, 0.0, 1.0],
        )
        _, local_gripper_orn = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            inv_tomato_orn,
            [0.0, 0.0, 0.0],
            grasp_orn,
        )
        local_gripper_rot = np.array(p.getMatrixFromQuaternion(local_gripper_orn), dtype=float).reshape(3, 3)
        blue_finger_calyx_alignment = float(np.dot(-local_gripper_rot[:, 0], np.array([0.0, 0.0, 1.0])))
        tool_tip_target_error = float(np.linalg.norm(tool_tip_xyz - np.array(tool_tip_target_xyz, dtype=float)))
        tool_tip_x_axis_offset = float(np.linalg.norm(np.array(tool_tip_local_position, dtype=float)[1:]))
        tool_tip_above_center = float(tool_tip_xyz[2] - tomato_pos[2])
        contact_metrics = self._fingertip_contact_metrics(tomato_pos, tomato_orn, object_radius)
        candidate_collision = self._find_motion_collision()
        alignment_penalty = max(
            0.0,
            math.cos(math.radians(self._condition_value("success_blue_alignment_deg")))
            - blue_finger_calyx_alignment,
        )
        below_center_penalty = (
            max(0.0, -target_tool_tip_above_center) * self._condition_value("candidate_below_center_weight")
            + max(0.0, -tool_tip_above_center) * self._condition_value("candidate_below_center_weight")
        )
        collision_penalty = self._condition_value("candidate_collision_penalty") if candidate_collision is not None else 0.0
        score = (
            float(contact_metrics["max_contact_error_m"]) * self._condition_value("candidate_contact_weight")
            + planned_max_contact_error * self._condition_value("candidate_planned_contact_weight")
            + tool_tip_x_axis_offset * self._condition_value("candidate_x_axis_weight")
            + tool_tip_target_error * self._condition_value("candidate_tool_tip_target_weight")
            + alignment_penalty * self._condition_value("candidate_alignment_weight")
            + below_center_penalty
            + collision_penalty
        )

        for joint_index, joint_value in zip(self.arm_joint_indices, saved_joint_states):
            p.resetJointState(self.robot_id, joint_index, float(joint_value))
        self.gripper_z_rotation = saved_gripper_z_rotation
        self.gripper_rotation_locked = saved_gripper_rotation_locked
        self._sync_tool_visuals()

        return {
            "local_grasp_position": local_grasp_position,
            "local_grasp_orientation": local_grasp_orientation,
            "joint_values": [float(value) for value in joint_targets[: len(self.arm_joint_indices)]],
            "grasp_target_xyz": grasp_target_xyz,
            "grasp_target_orn": grasp_target_orn,
            "tool_tip_target_xyz": tool_tip_target_xyz,
            "target_ee_orientation": target_ee_orientation,
            "target_gripper_z_rotation": float(target_gripper_z_rotation),
            "score": score,
            "candidate_tool_tip_target_error_m": tool_tip_target_error,
            "candidate_tool_tip_x_axis_offset_m": tool_tip_x_axis_offset,
            "target_tool_tip_above_center_m": target_tool_tip_above_center,
            "candidate_tool_tip_above_center_m": tool_tip_above_center,
            "planned_blue_contact_error_m": planned_blue_contact_error,
            "planned_orange_contact_error_m": planned_orange_contact_error,
            "planned_max_contact_error_m": planned_max_contact_error,
            "candidate_blue_contact_error_m": float(contact_metrics["blue_contact_error_m"]),
            "candidate_orange_contact_error_m": float(contact_metrics["orange_contact_error_m"]),
            "candidate_max_contact_error_m": float(contact_metrics["max_contact_error_m"]),
            "candidate_collision": candidate_collision is not None,
        }

    def _joint_goal_candidates_for_gripper_pose_candidate(
        self,
        pose_candidate: Mapping[str, object],
        object_radius: float,
        target_tolerance: float,
        ik_solution_count: int,
        seed: int,
    ) -> list[dict[str, object]]:
        start_joint_values = self._current_arm_joint_values()
        start_gripper_z_rotation = float(self.gripper_z_rotation)
        saved_gripper_rotation_locked = self.gripper_rotation_locked
        lower_limits, upper_limits = self._joint_limit_arrays()
        rng = np.random.default_rng(int(seed))
        rest_pose_seeds: list[np.ndarray] = []

        def add_seed(values: Iterable[float]) -> None:
            seed_values = np.clip(np.array(tuple(values), dtype=float), lower_limits, upper_limits)
            if len(seed_values) != len(self.arm_joint_indices):
                return
            if any(float(np.linalg.norm(seed_values - existing)) < 1e-4 for existing in rest_pose_seeds):
                return
            rest_pose_seeds.append(seed_values)

        add_seed(start_joint_values)
        add_seed(self.rest_poses)
        candidate_joint_values = pose_candidate.get("joint_values")
        if isinstance(candidate_joint_values, Iterable):
            add_seed(candidate_joint_values)
        add_seed(self._arm_joint_values_from_pose(DEFAULT_START_JOINT_POSE))

        while len(rest_pose_seeds) < max(1, int(ik_solution_count)):
            add_seed(rng.uniform(lower_limits, upper_limits))

        target_gripper_z_rotation = float(pose_candidate["target_gripper_z_rotation"])
        target_ee_orientation = tuple(float(v) for v in pose_candidate["target_ee_orientation"])
        grasp_target_xyz = np.array(pose_candidate["grasp_target_xyz"], dtype=float)
        ee_target_xyz = self._ee_position_for_grasp_target(
            grasp_target_xyz,
            target_ee_orientation,
            gripper_z_rotation=target_gripper_z_rotation,
        )

        solutions: list[dict[str, object]] = []
        try:
            for seed_index, rest_pose in enumerate(rest_pose_seeds, start=1):
                for joint_index, joint_value in zip(self.arm_joint_indices, rest_pose):
                    p.resetJointState(self.robot_id, joint_index, float(joint_value))
                self.gripper_z_rotation = target_gripper_z_rotation
                self.gripper_rotation_locked = True
                self._sync_tool_visuals()
                joint_targets = p.calculateInverseKinematics(
                    bodyUniqueId=self.robot_id,
                    endEffectorLinkIndex=self.ee_link_index,
                    targetPosition=ee_target_xyz.tolist(),
                    targetOrientation=target_ee_orientation,
                    lowerLimits=self.lower_limits,
                    upperLimits=self.upper_limits,
                    jointRanges=self.joint_ranges,
                    restPoses=rest_pose.tolist(),
                    jointDamping=[0.05] * len(self.arm_joint_indices),
                    maxNumIterations=150,
                    residualThreshold=1e-5,
                )
                joint_values = np.clip(
                    np.array(joint_targets[: len(self.arm_joint_indices)], dtype=float),
                    lower_limits,
                    upper_limits,
                )
                if any(float(np.linalg.norm(joint_values - np.array(solution["joint_values"], dtype=float))) < 1e-3 for solution in solutions):
                    continue
                evaluation = self._evaluate_joint_space_grasp_candidate(
                    joint_values,
                    target_gripper_z_rotation,
                    object_radius,
                    target_tolerance,
                )
                solutions.append(
                    {
                        "ik_seed_index": seed_index,
                        "joint_values": [float(value) for value in joint_values],
                        "gripper_z_rotation": target_gripper_z_rotation,
                        "evaluation": evaluation,
                    }
                )
        finally:
            self._reset_to_joint_values_direct(start_joint_values, start_gripper_z_rotation)
            self.gripper_rotation_locked = saved_gripper_rotation_locked

        solutions.sort(
            key=lambda solution: (
                not bool(solution["evaluation"]["success"]),
                bool(solution["evaluation"]["collision_detected"]),
                float(solution["evaluation"]["score"]),
            )
        )
        return solutions

    def set_active_tomato_by_side_rank(self, side: str, rank: int) -> int:
        side_name = str(side).lower()
        if side_name not in {"left", "right"}:
            raise ValueError("side must be 'left' or 'right'.")
        rank = int(rank)
        if rank <= 0:
            raise ValueError("rank must be >= 1.")

        candidates: list[int] = []
        for tomato_id in dict.fromkeys(self.tomato_ids):
            is_left = self._is_tomato_left_of_vine_from_robot(tomato_id)
            if (side_name == "left" and is_left) or (side_name == "right" and not is_left):
                candidates.append(tomato_id)
        candidates.sort(key=lambda tomato_id: -float(p.getBasePositionAndOrientation(tomato_id)[0][2]))
        if rank > len(candidates):
            raise ValueError(f"Requested {side_name} tomato rank {rank}, but only {len(candidates)} exist.")
        tomato_id = candidates[rank - 1]
        self._set_active_tomato(tomato_id)
        return tomato_id

    def _joint_limit_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        lower = np.array(self.lower_limits, dtype=float)
        upper = np.array(self.upper_limits, dtype=float)
        current = self._current_arm_joint_values()
        invalid = upper <= lower
        lower[invalid] = current[invalid] - math.pi
        upper[invalid] = current[invalid] + math.pi
        return lower, upper

    def _evaluate_joint_space_grasp_candidate(
        self,
        joint_values: Iterable[float],
        gripper_z_rotation: float,
        object_radius: float,
        target_tolerance: float,
    ) -> dict[str, object]:
        self._reset_to_joint_values_direct(joint_values, gripper_z_rotation)
        tomato_pos, tomato_orn = p.getBasePositionAndOrientation(self.object_id)
        tomato_rot = np.array(p.getMatrixFromQuaternion(tomato_orn), dtype=float).reshape(3, 3)
        tomato_xyz = np.array(tomato_pos, dtype=float)

        tool_tip_xyz = self._tool_tip_position()
        tool_tip_local = tomato_rot.T @ (tool_tip_xyz - tomato_xyz)
        tool_tip_x_axis_offset = float(np.linalg.norm(tool_tip_local[1:]))
        tool_tip_above_center = float(tool_tip_xyz[2] - tomato_xyz[2])

        _, grasp_orn = self._gripper_grasp_pose()
        _, local_gripper_orn = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            p.invertTransform(tomato_pos, tomato_orn)[1],
            [0.0, 0.0, 0.0],
            grasp_orn,
        )
        local_gripper_rot = np.array(p.getMatrixFromQuaternion(local_gripper_orn), dtype=float).reshape(3, 3)
        blue_finger_calyx_alignment = float(np.dot(-local_gripper_rot[:, 0], np.array([0.0, 0.0, 1.0])))
        contact_metrics = self._fingertip_contact_metrics(tomato_pos, tomato_orn, object_radius)
        collision = self._find_motion_collision()

        x_axis_tolerance = min(
            float(target_tolerance),
            object_radius * self._condition_value("success_x_axis_radius_factor"),
        )
        contact_tolerance = float(target_tolerance) * self._condition_value("success_contact_tolerance_scale")
        blue_alignment_min = math.cos(math.radians(self._condition_value("success_blue_alignment_deg")))

        collision_penalty = 1000.0 if collision is not None else 0.0
        below_center_penalty = max(0.0, -tool_tip_above_center) * 25.0
        alignment_penalty = max(0.0, blue_alignment_min - blue_finger_calyx_alignment) * 2.0
        score = (
            float(contact_metrics["max_contact_error_m"]) * 12.0
            + tool_tip_x_axis_offset * 8.0
            + below_center_penalty
            + alignment_penalty
            + collision_penalty
        )
        success = (
            collision is None
            and float(contact_metrics["max_contact_error_m"]) <= contact_tolerance
            and tool_tip_x_axis_offset <= x_axis_tolerance
            and tool_tip_above_center >= 0.0
            and blue_finger_calyx_alignment >= blue_alignment_min
        )
        return {
            "success": success,
            "score": float(score),
            "joint_values": [float(v) for v in joint_values],
            "gripper_z_rotation": float(gripper_z_rotation),
            "collision": collision,
            "collision_detected": collision is not None,
            "tool_tip_x_axis_offset_m": tool_tip_x_axis_offset,
            "tool_tip_above_center_m": tool_tip_above_center,
            "blue_finger_calyx_alignment": blue_finger_calyx_alignment,
            "blue_contact_error_m": float(contact_metrics["blue_contact_error_m"]),
            "orange_contact_error_m": float(contact_metrics["orange_contact_error_m"]),
            "max_contact_error_m": float(contact_metrics["max_contact_error_m"]),
        }

    def search_joint_space_grasp(
        self,
        object_radius: float,
        iterations: int = 6,
        samples_per_iteration: int = 250,
        elite_count: int = 24,
        seed: int = 7,
        local_refine_evals: int = 600,
        target_tolerance: float = 0.025,
        execute_best: bool = True,
        steps: int = 120,
        sim_steps_per_waypoint: int = 4,
    ) -> dict[str, object]:
        rng = np.random.default_rng(int(seed))
        start_joint_values = self._current_arm_joint_values()
        start_gripper_z_rotation = float(self.gripper_z_rotation)
        lower_limits, upper_limits = self._joint_limit_arrays()
        mean = start_joint_values.copy()
        std = np.maximum((upper_limits - lower_limits) * 0.18, 0.35)
        gripper_mean = start_gripper_z_rotation
        gripper_std = math.pi * 0.65
        best: dict[str, object] | None = None
        total_samples = 0

        for _ in range(max(1, int(iterations))):
            candidates: list[dict[str, object]] = []
            for sample_index in range(max(1, int(samples_per_iteration))):
                if sample_index % 5 == 0:
                    joint_values = rng.uniform(lower_limits, upper_limits)
                    gripper_z_rotation = float(rng.uniform(-math.pi, math.pi))
                else:
                    joint_values = rng.normal(mean, std)
                    joint_values = np.clip(joint_values, lower_limits, upper_limits)
                    gripper_z_rotation = float(rng.normal(gripper_mean, gripper_std))
                    gripper_z_rotation = math.atan2(math.sin(gripper_z_rotation), math.cos(gripper_z_rotation))
                candidate = self._evaluate_joint_space_grasp_candidate(
                    joint_values,
                    gripper_z_rotation,
                    object_radius,
                    target_tolerance,
                )
                total_samples += 1
                candidates.append(candidate)
                if best is None or float(candidate["score"]) < float(best["score"]):
                    best = candidate
                if bool(candidate["success"]):
                    best = candidate
                    break

            candidates.sort(key=lambda item: float(item["score"]))
            elites = candidates[: max(1, min(int(elite_count), len(candidates)))]
            elite_joints = np.array([elite["joint_values"] for elite in elites], dtype=float)
            elite_grippers = np.array([float(elite["gripper_z_rotation"]) for elite in elites], dtype=float)
            mean = np.mean(elite_joints, axis=0)
            std = np.maximum(np.std(elite_joints, axis=0), 0.08)
            gripper_mean = float(math.atan2(np.mean(np.sin(elite_grippers)), np.mean(np.cos(elite_grippers))))
            gripper_std = max(float(np.std(elite_grippers)), math.radians(8.0))
            if best is not None and bool(best["success"]):
                break

        if best is not None and local_refine_evals > 0:
            try:
                from scipy.optimize import minimize
            except Exception:
                minimize = None
            if minimize is not None:
                bounds = [(float(low), float(high)) for low, high in zip(lower_limits, upper_limits)]
                bounds.append((-math.pi, math.pi))
                x0 = np.array([*best["joint_values"], float(best["gripper_z_rotation"])], dtype=float)

                def objective(values: np.ndarray) -> float:
                    gripper_z = float(math.atan2(math.sin(values[-1]), math.cos(values[-1])))
                    candidate = self._evaluate_joint_space_grasp_candidate(
                        values[:-1],
                        gripper_z,
                        object_radius,
                        target_tolerance,
                    )
                    return float(candidate["score"])

                result = minimize(
                    objective,
                    x0,
                    method="Powell",
                    bounds=bounds,
                    options={
                        "maxfev": int(local_refine_evals),
                        "maxiter": int(local_refine_evals),
                        "xtol": 1e-3,
                        "ftol": 1e-3,
                        "disp": False,
                    },
                )
                refined_gripper_z = float(math.atan2(math.sin(result.x[-1]), math.cos(result.x[-1])))
                refined = self._evaluate_joint_space_grasp_candidate(
                    result.x[:-1],
                    refined_gripper_z,
                    object_radius,
                    target_tolerance,
                )
                refined["local_refined"] = True
                if float(refined["score"]) < float(best["score"]) or bool(refined["success"]):
                    best = refined

        self._reset_to_joint_values_direct(start_joint_values, start_gripper_z_rotation)
        execution_result: dict[str, object] | None = None
        final_evaluation: dict[str, object] | None = None
        if best is not None and execute_best:
            execution_result = self.move_to_joint_pose(
                best["joint_values"],
                target_gripper_z_rotation=float(best["gripper_z_rotation"]),
                steps=steps,
                sim_steps_per_waypoint=sim_steps_per_waypoint,
            )
            final_evaluation = self._evaluate_joint_space_grasp_candidate(
                best["joint_values"],
                float(best["gripper_z_rotation"]),
                object_radius,
                target_tolerance,
            )

        return {
            "samples": total_samples,
            "best": best,
            "execution": execution_result,
            "final_evaluation": final_evaluation,
        }

    def _joint_state_path_distance(self, state_a: np.ndarray, state_b: np.ndarray) -> float:
        delta = np.array(state_b, dtype=float) - np.array(state_a, dtype=float)
        delta[-1] = math.atan2(math.sin(delta[-1]), math.cos(delta[-1]))
        return float(np.linalg.norm(delta))

    def _interpolate_joint_state_path(
        self,
        state_a: np.ndarray,
        state_b: np.ndarray,
        t: float,
    ) -> np.ndarray:
        start = np.array(state_a, dtype=float)
        delta = np.array(state_b, dtype=float) - start
        delta[-1] = math.atan2(math.sin(delta[-1]), math.cos(delta[-1]))
        interpolated = start + float(t) * delta
        interpolated[-1] = math.atan2(math.sin(interpolated[-1]), math.cos(interpolated[-1]))
        return interpolated

    def _rrt_state_valid(self, state: np.ndarray) -> tuple[bool, dict[str, object] | None]:
        self._reset_to_joint_values_direct(state[: len(self.arm_joint_indices)], float(state[-1]))
        collision = self._find_motion_collision()
        return collision is None, collision

    def _rrt_edge_valid(
        self,
        start_state: np.ndarray,
        end_state: np.ndarray,
        edge_resolution: float,
    ) -> tuple[bool, dict[str, object] | None, int]:
        distance = self._joint_state_path_distance(start_state, end_state)
        checks = max(2, int(math.ceil(distance / max(float(edge_resolution), 1e-4))) + 1)
        for index in range(checks):
            state = self._interpolate_joint_state_path(
                start_state,
                end_state,
                index / max(checks - 1, 1),
            )
            valid, collision = self._rrt_state_valid(state)
            if not valid:
                return False, collision, index + 1
        return True, None, checks

    def _rrt_steer(self, from_state: np.ndarray, to_state: np.ndarray, step_size: float) -> np.ndarray:
        distance = self._joint_state_path_distance(from_state, to_state)
        if distance <= float(step_size):
            return np.array(to_state, dtype=float)
        return self._interpolate_joint_state_path(from_state, to_state, float(step_size) / distance)

    def _rrt_trace_path(self, tree: list[np.ndarray], parents: list[int], node_index: int) -> list[np.ndarray]:
        path: list[np.ndarray] = []
        current = int(node_index)
        while current >= 0:
            path.append(np.array(tree[current], dtype=float))
            current = int(parents[current])
        path.reverse()
        return path

    def _simplify_joint_state_path(
        self,
        path: list[np.ndarray],
        edge_resolution: float,
        iterations: int,
        seed: int,
    ) -> tuple[list[np.ndarray], int, dict[str, object] | None]:
        if len(path) <= 2 or iterations <= 0:
            return path, 0, None
        rng = np.random.default_rng(int(seed))
        simplified = [np.array(state, dtype=float) for state in path]
        collision_checks = 0
        last_collision: dict[str, object] | None = None
        for _ in range(int(iterations)):
            if len(simplified) <= 2:
                break
            i, j = sorted(rng.choice(len(simplified), size=2, replace=False).tolist())
            if j <= i + 1:
                continue
            valid, collision, checks = self._rrt_edge_valid(simplified[i], simplified[j], edge_resolution)
            collision_checks += checks
            last_collision = collision or last_collision
            if valid:
                simplified = [*simplified[: i + 1], *simplified[j:]]
        return simplified, collision_checks, last_collision

    def plan_joint_state_path_rrt_connect(
        self,
        goal_joint_values: Iterable[float],
        goal_gripper_z_rotation: float,
        max_iterations: int = 2500,
        step_size: float = 0.35,
        edge_resolution: float = 0.06,
        goal_sample_rate: float = 0.20,
        simplify_iterations: int = 80,
        seed: int = 7,
    ) -> dict[str, object]:
        rng = np.random.default_rng(int(seed))
        start_joints = self._current_arm_joint_values()
        start_gripper = float(self.gripper_z_rotation)
        start_state = np.array([*start_joints.tolist(), start_gripper], dtype=float)
        goal_state = np.array([*np.array(tuple(goal_joint_values), dtype=float).tolist(), float(goal_gripper_z_rotation)])
        goal_state[-1] = math.atan2(math.sin(goal_state[-1]), math.cos(goal_state[-1]))
        lower_limits, upper_limits = self._joint_limit_arrays()

        collision_checks = 0
        start_valid, start_collision = self._rrt_state_valid(start_state)
        collision_checks += 1
        goal_valid, goal_collision = self._rrt_state_valid(goal_state)
        collision_checks += 1
        self._reset_to_joint_values_direct(start_joints, start_gripper)
        if not start_valid or not goal_valid:
            return {
                "success": False,
                "reason": "invalid_start" if not start_valid else "invalid_goal",
                "path": [],
                "iterations": 0,
                "nodes": 0,
                "collision_checks": collision_checks,
                "last_collision": start_collision or goal_collision,
            }

        tree_a: list[np.ndarray] = [start_state]
        parents_a: list[int] = [-1]
        tree_b: list[np.ndarray] = [goal_state]
        parents_b: list[int] = [-1]
        tree_a_is_start = True
        last_collision: dict[str, object] | None = None

        def sample_state() -> np.ndarray:
            if rng.random() < float(goal_sample_rate):
                return goal_state.copy()
            sampled_joints = rng.uniform(lower_limits, upper_limits)
            sampled_gripper = float(rng.uniform(-math.pi, math.pi))
            return np.array([*sampled_joints.tolist(), sampled_gripper], dtype=float)

        def nearest_index(tree: list[np.ndarray], target: np.ndarray) -> int:
            return int(np.argmin([self._joint_state_path_distance(state, target) for state in tree]))

        def extend_once(
            tree: list[np.ndarray],
            parents: list[int],
            target: np.ndarray,
        ) -> tuple[int | None, dict[str, object] | None, int]:
            nearest = nearest_index(tree, target)
            new_state = self._rrt_steer(tree[nearest], target, step_size)
            if self._joint_state_path_distance(tree[nearest], new_state) <= 1e-8:
                return None, None, 0
            valid, collision, checks = self._rrt_edge_valid(tree[nearest], new_state, edge_resolution)
            if not valid:
                return None, collision, checks
            tree.append(new_state)
            parents.append(nearest)
            return len(tree) - 1, None, checks

        def connect(
            tree: list[np.ndarray],
            parents: list[int],
            target: np.ndarray,
        ) -> tuple[int | None, dict[str, object] | None, int]:
            total_checks = 0
            for _ in range(1000):
                new_index, collision, checks = extend_once(tree, parents, target)
                total_checks += checks
                if collision is not None:
                    return None, collision, total_checks
                if new_index is None:
                    return None, None, total_checks
                if self._joint_state_path_distance(tree[new_index], target) <= max(edge_resolution, 1e-3):
                    return new_index, None, total_checks
            return None, None, total_checks

        for iteration in range(1, max(1, int(max_iterations)) + 1):
            new_index, collision, checks = extend_once(tree_a, parents_a, sample_state())
            collision_checks += checks
            if collision is not None:
                last_collision = collision
            if new_index is not None:
                connected_index, collision, checks = connect(tree_b, parents_b, tree_a[new_index])
                collision_checks += checks
                if collision is not None:
                    last_collision = collision
                if connected_index is not None:
                    if tree_a_is_start:
                        start_part = self._rrt_trace_path(tree_a, parents_a, new_index)
                        goal_part = self._rrt_trace_path(tree_b, parents_b, connected_index)
                    else:
                        start_part = self._rrt_trace_path(tree_b, parents_b, connected_index)
                        goal_part = self._rrt_trace_path(tree_a, parents_a, new_index)
                    path = [*start_part, *reversed(goal_part[:-1])]
                    path, shortcut_checks, shortcut_collision = self._simplify_joint_state_path(
                        path,
                        edge_resolution=edge_resolution,
                        iterations=simplify_iterations,
                        seed=int(seed) + 101,
                    )
                    collision_checks += shortcut_checks
                    if shortcut_collision is not None:
                        last_collision = shortcut_collision
                    self._reset_to_joint_values_direct(start_joints, start_gripper)
                    return {
                        "success": True,
                        "reason": "connected",
                        "path": [[float(value) for value in state] for state in path],
                        "iterations": iteration,
                        "nodes": len(tree_a) + len(tree_b),
                        "collision_checks": collision_checks,
                        "last_collision": last_collision,
                        "path_waypoints": len(path),
                    }

            tree_a, tree_b = tree_b, tree_a
            parents_a, parents_b = parents_b, parents_a
            tree_a_is_start = not tree_a_is_start

        self._reset_to_joint_values_direct(start_joints, start_gripper)
        return {
            "success": False,
            "reason": "timeout",
            "path": [],
            "iterations": int(max_iterations),
            "nodes": len(tree_a) + len(tree_b),
            "collision_checks": collision_checks,
            "last_collision": last_collision,
        }

    def execute_joint_state_path(
        self,
        path: Iterable[Iterable[float]],
        total_steps: int = 160,
        sim_steps_per_waypoint: int = 4,
    ) -> dict[str, object]:
        states = [np.array(tuple(state), dtype=float) for state in path]
        if len(states) < 2:
            return {"executed": False, "reason": "path_too_short", **self._motion_collision_result()}

        self._reset_motion_collision_state()
        segment_steps = max(3, int(total_steps) // max(len(states) - 1, 1))
        replay_frames = 0
        for segment_index, (start_state, end_state) in enumerate(zip(states, states[1:]), start=1):
            for step_index in range(segment_steps):
                state = self._interpolate_joint_state_path(
                    start_state,
                    end_state,
                    step_index / max(segment_steps - 1, 1),
                )
                self._reset_to_joint_values_direct(state[: len(self.arm_joint_indices)], float(state[-1]))
                collision = self._find_motion_collision()
                if collision is not None:
                    self.motion_collision = collision
                    return {
                        "executed": False,
                        "reason": "collision",
                        "segments_completed": segment_index - 1,
                        "replay_frames": replay_frames,
                        **self._motion_collision_result(),
                    }
                replay_frames += 1
                if self.gui:
                    self._sleep_for_gui()
            if self.motion_collision is not None:
                return {
                    "executed": False,
                    "reason": "collision",
                    "segments_completed": segment_index - 1,
                    "replay_frames": replay_frames,
                    **self._motion_collision_result(),
                }

        return {
            "executed": True,
            "reason": "complete",
            "segments_completed": len(states) - 1,
            "replay_frames": replay_frames,
            **self._motion_collision_result(),
        }

    def plan_fingertip_contact_grasp_with_rrt(
        self,
        object_radius: float,
        target_tolerance: float = 0.025,
        max_iterations: int = 2500,
        step_size: float = 0.35,
        edge_resolution: float = 0.06,
        goal_sample_rate: float = 0.20,
        goal_candidates: int = 8,
        ik_solutions_per_goal: int = 12,
        simplify_iterations: int = 80,
        seed: int = 7,
        execute_best: bool = True,
        steps: int = 160,
        sim_steps_per_waypoint: int = 4,
    ) -> dict[str, object]:
        start_joint_values = self._current_arm_joint_values()
        start_gripper_z_rotation = float(self.gripper_z_rotation)
        tomato_pos, tomato_orn = p.getBasePositionAndOrientation(self.object_id)
        local_grasp_orientation_candidates = self._gripper_orientation_candidates_with_blue_finger_to_calyx(
            np.eye(3, dtype=float),
            tool_tip_x_sign=1.0,
        )
        gripper_z_rotation_candidates = self._gripper_z_rotation_candidates(start_gripper_z_rotation)

        candidates = [
            self._candidate_for_fingertip_contact_grasp(
                tomato_pos=tomato_pos,
                tomato_orn=tomato_orn,
                object_radius=object_radius,
                local_grasp_orientation=candidate_orientation,
                target_gripper_z_rotation=candidate_gripper_z_rotation,
            )
            for candidate_orientation in local_grasp_orientation_candidates
            for candidate_gripper_z_rotation in gripper_z_rotation_candidates
        ]
        candidates.sort(key=lambda candidate: float(candidate["score"]))
        self._reset_to_joint_values_direct(start_joint_values, start_gripper_z_rotation)

        attempts: list[dict[str, object]] = []
        best_attempt: dict[str, object] | None = None
        best_planned_attempt: dict[str, object] | None = None
        best_goal_solution: dict[str, object] | None = None
        best_candidate = candidates[0] if candidates else None
        found_exact_goal = False
        for candidate_index, candidate in enumerate(candidates[: max(1, int(goal_candidates))], start=1):
            joint_goal_solutions = self._joint_goal_candidates_for_gripper_pose_candidate(
                candidate,
                object_radius=object_radius,
                target_tolerance=target_tolerance,
                ik_solution_count=ik_solutions_per_goal,
                seed=int(seed) + candidate_index * 131,
            )
            if not joint_goal_solutions:
                attempts.append(
                    {
                        "candidate_index": candidate_index,
                        "ik_solution_index": 0,
                        "candidate": candidate,
                        "goal_solution": None,
                        "goal_evaluation": None,
                        "plan": {
                            "success": False,
                            "reason": "no_ik_solution",
                            "path": [],
                            "iterations": 0,
                            "nodes": 0,
                            "collision_checks": 0,
                            "last_collision": None,
                        },
                    }
                )
                continue

            for solution_index, solution in enumerate(joint_goal_solutions, start=1):
                goal_state_eval = solution["evaluation"]
                self._reset_to_joint_values_direct(start_joint_values, start_gripper_z_rotation)
                plan = self.plan_joint_state_path_rrt_connect(
                    goal_joint_values=solution["joint_values"],
                    goal_gripper_z_rotation=float(solution["gripper_z_rotation"]),
                    max_iterations=max_iterations,
                    step_size=step_size,
                    edge_resolution=edge_resolution,
                    goal_sample_rate=goal_sample_rate,
                    simplify_iterations=simplify_iterations,
                    seed=int(seed) + candidate_index * 997 + solution_index * 37,
                )
                attempt = {
                    "candidate_index": candidate_index,
                    "ik_solution_index": solution_index,
                    "ik_seed_index": solution["ik_seed_index"],
                    "candidate": candidate,
                    "goal_solution": solution,
                    "goal_evaluation": goal_state_eval,
                    "plan": plan,
                }
                attempts.append(attempt)
                if best_attempt is None:
                    best_attempt = attempt
                if plan["success"]:
                    if best_planned_attempt is None or float(goal_state_eval["score"]) < float(
                        best_planned_attempt["goal_evaluation"]["score"]
                    ):
                        best_planned_attempt = attempt
                    if goal_state_eval["success"]:
                        best_attempt = attempt
                        best_candidate = candidate
                        best_goal_solution = solution
                        found_exact_goal = True
                        break
            if found_exact_goal:
                break
        if (
            best_attempt is None
            or not bool(best_attempt["plan"]["success"])
            or best_attempt["goal_evaluation"] is None
            or not bool(best_attempt["goal_evaluation"]["success"])
        ) and best_planned_attempt is not None:
            best_attempt = best_planned_attempt
            best_candidate = best_planned_attempt["candidate"]
            best_goal_solution = best_planned_attempt["goal_solution"]
        elif best_attempt is not None:
            best_candidate = best_attempt["candidate"]
            best_goal_solution = best_attempt["goal_solution"]

        execution_result: dict[str, object] | None = None
        final_evaluation: dict[str, object] | None = None
        if best_attempt is not None and bool(best_attempt["plan"]["success"]) and execute_best:
            execution_result = self.execute_joint_state_path(
                best_attempt["plan"]["path"],
                total_steps=steps,
                sim_steps_per_waypoint=sim_steps_per_waypoint,
            )
            final_evaluation = self._evaluate_joint_space_grasp_candidate(
                best_attempt["goal_solution"]["joint_values"],
                float(best_attempt["goal_solution"]["gripper_z_rotation"]),
                object_radius,
                target_tolerance,
            )

        return {
            "candidate_count": len(candidates),
            "attempts": attempts,
            "best_candidate": best_candidate,
            "best_goal_solution": best_goal_solution,
            "best_attempt": best_attempt,
            "execution": execution_result,
            "final_evaluation": final_evaluation,
        }

    def harvest_all_tomatoes_from_taught_grasp(
        self,
        saved_grasp_position: Iterable[float],
        saved_grasp_orientation: tuple[float, float, float, float],
        target_gripper_z_rotation: float,
        home_joint_pose: Mapping[str, float],
        reference_joint_pose: Mapping[str, float] | None,
        object_radius: float,
        steps: int = 160,
        sim_steps_per_waypoint: int = 8,
        target_tolerance: float = 0.025,
        use_saved_grasp_hint: bool = True,
    ) -> dict[str, object]:
        if use_saved_grasp_hint:
            reference_tomato_id = self.object_id
            reference_pos, reference_orn = p.getBasePositionAndOrientation(reference_tomato_id)
            inv_reference_pos, inv_reference_orn = p.invertTransform(reference_pos, reference_orn)
            local_grasp_position, local_grasp_orientation = p.multiplyTransforms(
                inv_reference_pos,
                inv_reference_orn,
                tuple(float(v) for v in saved_grasp_position),
                saved_grasp_orientation,
            )
            saved_local_grasp_rot = np.array(p.getMatrixFromQuaternion(local_grasp_orientation), dtype=float).reshape(3, 3)
            grasp_to_tool_tip_local = -np.array(self._gripper_grasp_local_position(), dtype=float)
            taught_tool_tip_local = (
                np.array(local_grasp_position, dtype=float)
                + saved_local_grasp_rot @ grasp_to_tool_tip_local
            )
            tool_tip_x_sign = 1.0 if float(taught_tool_tip_local[0]) >= 0.0 else -1.0
            local_grasp_orientation_candidates = self._gripper_orientation_candidates_with_blue_finger_to_calyx(
                saved_local_grasp_rot,
                tool_tip_x_sign=tool_tip_x_sign,
            )
        else:
            local_grasp_orientation_candidates = self._gripper_orientation_candidates_with_blue_finger_to_calyx(
                np.eye(3, dtype=float),
                tool_tip_x_sign=1.0,
            )
        gripper_z_rotation_candidates = self._gripper_z_rotation_candidates(target_gripper_z_rotation)
        saved_rest_poses = list(self.rest_poses)
        if reference_joint_pose is not None:
            self.rest_poses = [
                float(reference_joint_pose.get(joint_name, rest_pose))
                for joint_name, rest_pose in zip(self.arm_joint_names, saved_rest_poses)
            ]

        harvest_ids = list(dict.fromkeys(self.tomato_ids))
        harvest_ids.sort(key=self._harvest_order_key)
        records: list[dict[str, object]] = []
        harvested_count = 0

        try:
            for harvest_index, tomato_id in enumerate(harvest_ids, start=1):
                self._set_active_tomato(tomato_id)
                tomato_pos, tomato_orn = p.getBasePositionAndOrientation(tomato_id)
                selected_candidate = min(
                    (
                        self._candidate_for_fingertip_contact_grasp(
                            tomato_pos=tomato_pos,
                            tomato_orn=tomato_orn,
                            object_radius=object_radius,
                            local_grasp_orientation=candidate_orientation,
                            target_gripper_z_rotation=candidate_gripper_z_rotation,
                        )
                        for candidate_orientation in local_grasp_orientation_candidates
                        for candidate_gripper_z_rotation in gripper_z_rotation_candidates
                    ),
                    key=lambda candidate: float(candidate["score"]),
                )
                approach_result = self.approach_grasp_frame_to_position(
                    grasp_target_xyz=selected_candidate["grasp_target_xyz"],
                    ee_orientation=selected_candidate["target_ee_orientation"],
                    target_gripper_z_rotation=float(selected_candidate["target_gripper_z_rotation"]),
                    object_radius=object_radius,
                    tool_tip_target_xyz=selected_candidate["tool_tip_target_xyz"],
                    steps=steps,
                    sim_steps_per_waypoint=sim_steps_per_waypoint,
                )
                inv_tomato_pos, inv_tomato_orn = p.invertTransform(tomato_pos, tomato_orn)
                tool_tip_local_position, _ = p.multiplyTransforms(
                    inv_tomato_pos,
                    inv_tomato_orn,
                    approach_result["tool_tip_position"],
                    [0.0, 0.0, 0.0, 1.0],
                )
                tool_tip_local_position_array = np.array(tool_tip_local_position, dtype=float)
                tool_tip_x_axis_offset = float(np.linalg.norm(tool_tip_local_position_array[1:]))
                tool_tip_above_center = float(
                    np.array(approach_result["tool_tip_position"], dtype=float)[2] - tomato_pos[2]
                )
                _, local_gripper_orn = p.multiplyTransforms(
                    [0.0, 0.0, 0.0],
                    inv_tomato_orn,
                    [0.0, 0.0, 0.0],
                    approach_result["grasp_orientation"],
                )
                local_gripper_rot = np.array(p.getMatrixFromQuaternion(local_gripper_orn), dtype=float).reshape(3, 3)
                blue_finger_calyx_alignment = float(np.dot(-local_gripper_rot[:, 0], np.array([0.0, 0.0, 1.0])))
                contact_metrics = self._fingertip_contact_metrics(tomato_pos, tomato_orn, object_radius)
                x_axis_alignment_tolerance = min(
                    float(target_tolerance),
                    object_radius * self._condition_value("success_x_axis_radius_factor"),
                )
                contact_tolerance = float(target_tolerance) * self._condition_value("success_contact_tolerance_scale")
                motion_collision = approach_result["collision"] if approach_result["collision_detected"] else None
                motion_collision_phase = "approach" if motion_collision is not None else "none"
                approach_success = (
                    motion_collision is None
                    and float(approach_result["tool_tip_target_error_m"]) <= target_tolerance
                    and tool_tip_x_axis_offset <= x_axis_alignment_tolerance
                    and tool_tip_above_center >= 0.0
                    and blue_finger_calyx_alignment >= math.cos(
                        math.radians(self._condition_value("success_blue_alignment_deg"))
                    )
                    and float(contact_metrics["max_contact_error_m"]) <= contact_tolerance
                )
                tomato_attached = False
                tomato_detached = False
                returned_to_start = False
                placed_at_base = False
                drop_error = float("inf")
                drop_position = np.array([float("nan"), float("nan"), float("nan")], dtype=float)
                drop_zone = "none"
                stem_side = "unknown"
                stem_side_score = 0.0
                harvest_rotation_delta = 0.0
                tight_gripper_opening = float(self.gripper_opening)
                recovered_after_collision = False
                tomato_removed_after_harvest = False
                if approach_success:
                    contact_metrics = self._snap_active_tomato_to_gripper_contacts(
                        tomato_pos,
                        tomato_orn,
                        object_radius,
                    )
                    snapped_tomato_pos, snapped_tomato_orn = p.getBasePositionAndOrientation(self.object_id)
                    tight_gripper_opening = self._animate_gripper_opening(
                        self._tight_gripper_opening_for_object(object_radius),
                        steps=4,
                        sim_steps_per_waypoint=1,
                    )
                    contact_metrics = self._snap_active_tomato_to_gripper_contacts(
                        snapped_tomato_pos,
                        snapped_tomato_orn,
                        object_radius,
                    )
                    snapped_tomato_pos, _ = p.getBasePositionAndOrientation(self.object_id)
                    tool_tip_above_center = float(
                        np.array(approach_result["tool_tip_position"], dtype=float)[2] - snapped_tomato_pos[2]
                    )
                    self._attach_grasped_object_to_gripper()
                    tomato_attached = self.grasped_object_id >= 0
                    harvest_rotation_delta, stem_side, stem_side_score = self._gripper_rotation_for_stem_side(
                        tomato_pos
                    )
                    rotation_result = self.rotate_gripper_z(
                        delta_angle=harvest_rotation_delta,
                        steps=max(20, steps // 3),
                        sim_steps_per_waypoint=sim_steps_per_waypoint,
                        ignore_crop_collision=True,
                    )
                    if rotation_result["collision_detected"]:
                        motion_collision = rotation_result["collision"]
                        motion_collision_phase = "harvest_rotation"
                    if motion_collision is None:
                        return_result = self.move_to_joint_pose(
                            target_joint_pose=home_joint_pose,
                            target_gripper_z_rotation=self.gripper_z_rotation,
                            steps=steps,
                            sim_steps_per_waypoint=sim_steps_per_waypoint,
                        )
                        if self.object_id >= 0:
                            drop_position = np.array(p.getBasePositionAndOrientation(self.object_id)[0], dtype=float)
                        drop_zone = "home_pose"
                        if return_result["collision_detected"]:
                            motion_collision = return_result["collision"]
                            motion_collision_phase = "return_home_with_tomato"
                        returned_to_start = (
                            not return_result["collision_detected"]
                            and float(return_result["max_joint_error_rad"]) <= 0.01
                        )
                        placed_at_base = returned_to_start
                        drop_error = 0.0 if returned_to_start else float("inf")
                    tomato_detached = self.detach_grasped_object()
                    if tomato_detached:
                        self._animate_gripper_opening(
                            self.default_gripper_opening,
                            steps=4,
                            sim_steps_per_waypoint=1,
                        )
                        if tomato_attached:
                            self.harvested_tomato_ids.add(tomato_id)
                            tomato_removed_after_harvest = self._remove_harvested_tomato(tomato_id)
                    if motion_collision is not None and not returned_to_start:
                        recovered_after_collision = self._recover_to_joint_pose_ignoring_tool_collision(
                            target_joint_pose=home_joint_pose,
                            target_gripper_z_rotation=self.gripper_z_rotation,
                            steps=max(20, steps // 3),
                            sim_steps_per_waypoint=max(1, sim_steps_per_waypoint // 2),
                        )
                    if (
                        tomato_attached
                        and tomato_detached
                        and placed_at_base
                        and returned_to_start
                        and motion_collision is None
                    ):
                        harvested_count += 1
                else:
                    return_result = self.move_to_joint_pose(
                        target_joint_pose=home_joint_pose,
                        target_gripper_z_rotation=self.gripper_z_rotation,
                        steps=steps,
                        sim_steps_per_waypoint=sim_steps_per_waypoint,
                    )
                    if return_result["collision_detected"] and motion_collision is None:
                        motion_collision = return_result["collision"]
                        motion_collision_phase = "return_home"
                    returned_to_start = (
                        not return_result["collision_detected"]
                        and float(return_result["max_joint_error_rad"]) <= 0.01
                    )
                    if motion_collision is not None and not returned_to_start:
                        recovered_after_collision = self._recover_to_joint_pose_ignoring_tool_collision(
                            target_joint_pose=home_joint_pose,
                            target_gripper_z_rotation=self.gripper_z_rotation,
                            steps=max(20, steps // 3),
                            sim_steps_per_waypoint=max(1, sim_steps_per_waypoint // 2),
                        )

                records.append(
                    {
                        "index": harvest_index,
                        "tomato_id": tomato_id,
                        "approach_success": approach_success,
                        "tomato_attached": tomato_attached,
                        "tomato_detached": tomato_detached,
                        "tomato_removed_after_harvest": tomato_removed_after_harvest,
                        "placed_at_base": placed_at_base,
                        "drop_error_m": drop_error,
                        "drop_zone": drop_zone,
                        "drop_position": tuple(float(v) for v in drop_position),
                        "returned_to_start": returned_to_start,
                        "final_grasp_error_m": float(approach_result["final_grasp_error_m"]),
                        "tool_tip_target_error_m": float(approach_result["tool_tip_target_error_m"]),
                        "position_only_refined": bool(approach_result["position_only_refined"]),
                        "motion_collision": motion_collision is not None,
                        "motion_collision_phase": motion_collision_phase,
                        "motion_collision_detail": motion_collision,
                        "recovered_after_collision": recovered_after_collision,
                        "tool_tip_x_axis_offset_m": tool_tip_x_axis_offset,
                        "tool_tip_above_center_m": tool_tip_above_center,
                        "candidate_tool_tip_above_center_m": float(
                            selected_candidate["candidate_tool_tip_above_center_m"]
                        ),
                        "stem_side": stem_side,
                        "stem_side_score": stem_side_score,
                        "harvest_rotation_delta_deg": float(math.degrees(harvest_rotation_delta)),
                        "tight_gripper_opening_m": tight_gripper_opening,
                        "gripper_closure_m": float(self.default_gripper_opening - tight_gripper_opening),
                        "blue_finger_calyx_alignment": blue_finger_calyx_alignment,
                        "finger_axis_calyx_alignment": max(0.0, blue_finger_calyx_alignment),
                        "blue_contact_error_m": float(contact_metrics["blue_contact_error_m"]),
                        "orange_contact_error_m": float(contact_metrics["orange_contact_error_m"]),
                        "max_contact_error_m": float(contact_metrics["max_contact_error_m"]),
                        "candidate_blue_contact_error_m": float(selected_candidate["candidate_blue_contact_error_m"]),
                        "candidate_orange_contact_error_m": float(selected_candidate["candidate_orange_contact_error_m"]),
                        "candidate_collision": bool(selected_candidate["candidate_collision"]),
                    }
                )
        finally:
            self.rest_poses = saved_rest_poses

        return {
            "tomato_count": len(harvest_ids),
            "harvested_count": harvested_count,
            "records": records,
        }

    def _cache_robot_joints(self) -> None:
        self.arm_joint_names.clear()
        self.arm_joint_indices.clear()
        self.lower_limits.clear()
        self.upper_limits.clear()
        self.joint_ranges.clear()
        self.rest_poses.clear()
        self.joint_forces.clear()
        self.robot_link_names_by_index = {-1: "base"}
        self.robot_parent_link_by_index.clear()
        self.ee_link_index = -1

        for joint_index in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, joint_index)
            joint_name = info[1].decode("utf-8")
            joint_type = info[2]
            lower_limit = float(info[8])
            upper_limit = float(info[9])
            max_force = float(info[10]) if info[10] > 0 else 200.0
            child_link_name = info[12].decode("utf-8")
            parent_link_index = int(info[16])
            self.robot_link_names_by_index[joint_index] = child_link_name
            self.robot_parent_link_by_index[joint_index] = parent_link_index

            if child_link_name == self.ee_link_name:
                self.ee_link_index = joint_index

            if joint_type in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                self.arm_joint_names.append(joint_name)
                self.arm_joint_indices.append(joint_index)
                self.lower_limits.append(lower_limit)
                self.upper_limits.append(upper_limit)
                self.joint_ranges.append(max(upper_limit - lower_limit, 2.0 * math.pi))
                self.rest_poses.append(0.0)
                self.joint_forces.append(max_force)
                p.changeDynamics(self.robot_id, joint_index, linearDamping=0.04, angularDamping=0.04)
                p.setJointMotorControl2(self.robot_id, joint_index, p.VELOCITY_CONTROL, force=0)

            if self.gui:
                print(f"joint {joint_index:02d}: {joint_name:20s} child={child_link_name}")

        if self.ee_link_index < 0:
            raise ValueError(f"End effector link '{self.ee_link_name}' was not found in {self.robot_urdf}.")
        if not self.arm_joint_indices:
            raise ValueError(f"No movable joints found in {self.robot_urdf}.")
        self.tool_collision_ignored_robot_links = self._attached_tool_ignored_robot_links()
        self.ground_collision_ignored_robot_links = self._ground_collision_ignored_robot_links()

    def _attached_tool_ignored_robot_links(self) -> set[int]:
        ignored: set[int] = set()
        link_index = self.ee_link_index
        for _ in range(3):
            if link_index < 0:
                break
            ignored.add(link_index)
            link_index = self.robot_parent_link_by_index.get(link_index, -1)
        return ignored

    def _ground_collision_ignored_robot_links(self) -> set[int]:
        ignored = {-1}
        for link_index, link_name in self.robot_link_names_by_index.items():
            if link_name.startswith("base"):
                ignored.add(link_index)
        return ignored

    def _arm_joint_values_from_pose(self, joint_pose: Iterable[float] | Mapping[str, float]) -> list[float]:
        if isinstance(joint_pose, Mapping):
            missing = [name for name in self.arm_joint_names if name not in joint_pose]
            if missing:
                raise ValueError(f"Joint pose is missing joints: {', '.join(missing)}")
            initial = [float(joint_pose[name]) for name in self.arm_joint_names]
        else:
            initial = [float(value) for value in joint_pose]
        if len(initial) != len(self.arm_joint_indices):
            raise ValueError(
                f"Joint pose length {len(initial)} does not match "
                f"{len(self.arm_joint_indices)} movable joints."
            )
        return initial

    def _reset_arm_pose(self, initial_joint_pose: Iterable[float] | Mapping[str, float] | None) -> None:
        if initial_joint_pose is None:
            initial = self._arm_joint_values_from_pose(DEFAULT_START_JOINT_POSE)
        else:
            initial = self._arm_joint_values_from_pose(initial_joint_pose)

        self.rest_poses = [float(v) for v in initial]
        for joint_index, joint_value in zip(self.arm_joint_indices, initial):
            p.resetJointState(self.robot_id, joint_index, float(joint_value))
            p.setJointMotorControl2(
                self.robot_id,
                joint_index,
                p.POSITION_CONTROL,
                targetPosition=float(joint_value),
                force=250.0,
            )

    def _attach_tool_rod(self) -> None:
        self.tool_id = -1
        self.tool_constraint_id = -1
        self.gripper_id = -1
        if self.tool_length <= 0:
            return

        ee_xyz, ee_orn = self._ee_pose()
        rod_local_pos = self._tool_center_local_position()
        rod_local_orn = self._tool_rod_local_orientation()
        rod_center_xyz, rod_center_orn = p.multiplyTransforms(
            ee_xyz.tolist(),
            ee_orn,
            rod_local_pos.tolist(),
            rod_local_orn,
        )
        visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=self.tool_radius,
            length=self.tool_length,
            rgbaColor=[0.95, 0.86, 0.18, 1.0],
        )
        collision = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=self.tool_radius,
            height=self.tool_length,
        )
        self.tool_id = p.createMultiBody(
            baseMass=0.03,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=rod_center_xyz,
            baseOrientation=rod_center_orn,
        )
        self.tool_constraint_id = p.createConstraint(
            parentBodyUniqueId=self.robot_id,
            parentLinkIndex=self.ee_link_index,
            childBodyUniqueId=self.tool_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=rod_local_pos.tolist(),
            childFramePosition=[0.0, 0.0, 0.0],
            parentFrameOrientation=rod_local_orn,
            childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
        )
        p.changeConstraint(self.tool_constraint_id, maxForce=500.0)
        self._disable_robot_tool_physics_collisions(self.tool_id)
        for scene_id in (self.plane_id, self.table_id):
            if scene_id >= 0:
                p.setCollisionFilterPair(self.tool_id, scene_id, -1, -1, 0)

    def _body_link_indices(self, body_id: int) -> list[int]:
        if body_id < 0:
            return []
        return [-1, *range(p.getNumJoints(body_id))]

    def _disable_robot_tool_physics_collisions(self, body_id: int) -> None:
        if self.robot_id < 0 or body_id < 0:
            return
        for robot_link_index in self._body_link_indices(self.robot_id):
            for body_link_index in self._body_link_indices(body_id):
                p.setCollisionFilterPair(
                    self.robot_id,
                    body_id,
                    robot_link_index,
                    body_link_index,
                    0,
                )

    def _attach_tip_gripper(self) -> None:
        pivot_pos, pivot_orn = self._gripper_world_pose()
        self.gripper_id = self._create_gripper_body(pivot_pos, pivot_orn)
        self._disable_robot_tool_physics_collisions(self.gripper_id)
        if self.gui:
            self.gripper_z_slider_id = p.addUserDebugParameter(
                "gripper local-Z rot deg",
                -180.0,
                180.0,
                math.degrees(self.gripper_z_rotation),
            )
            self._add_gripper_grasp_tf()

    def _create_gripper_body(
        self,
        base_position: tuple[float, float, float],
        base_orientation: tuple[float, float, float, float],
    ) -> int:
        dims = self._gripper_dimensions()
        finger_len = dims["finger_len"]
        opening = dims["opening"]
        finger_thickness = dims["finger_thickness"]
        palm_depth = dims["palm_depth"]

        colors = [
            [0.24, 0.26, 0.28, 1.0],
            [0.0, 0.35, 1.0, 1.0],
            [1.0, 0.45, 0.0, 1.0],
            [0.0, 0.75, 1.0, 1.0],
            [1.0, 0.80, 0.0, 1.0],
        ]
        shape_half_extents = [
            [opening * 0.62, 0.014, palm_depth * 0.5],
            [finger_thickness * 0.5, 0.006, finger_len * 0.5],
            [finger_thickness * 0.5, 0.006, finger_len * 0.5],
            [finger_thickness * 0.8, 0.007, 0.005],
            [finger_thickness * 0.8, 0.007, 0.005],
        ]
        visual_shapes = [
            p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
            for half_extents, color in zip(shape_half_extents, colors)
        ]
        collision_shapes = [
            p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
            for half_extents in shape_half_extents
        ]
        link_positions = [
            [0.0, 0.0, palm_depth * 0.5],
            [-opening * 0.5, 0.0, palm_depth + finger_len * 0.5],
            [opening * 0.5, 0.0, palm_depth + finger_len * 0.5],
            [-opening * 0.5, 0.0, palm_depth + finger_len],
            [opening * 0.5, 0.0, palm_depth + finger_len],
        ]
        gripper_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=-1,
            basePosition=base_position,
            baseOrientation=base_orientation,
            linkMasses=[0.0] * len(visual_shapes),
            linkCollisionShapeIndices=collision_shapes,
            linkVisualShapeIndices=visual_shapes,
            linkPositions=link_positions,
            linkOrientations=[[0.0, 0.0, 0.0, 1.0]] * len(visual_shapes),
            linkInertialFramePositions=[[0.0, 0.0, 0.0]] * len(visual_shapes),
            linkInertialFrameOrientations=[[0.0, 0.0, 0.0, 1.0]] * len(visual_shapes),
            linkParentIndices=[0] * len(visual_shapes),
            linkJointTypes=[p.JOINT_FIXED] * len(visual_shapes),
            linkJointAxis=[[0.0, 0.0, 0.0]] * len(visual_shapes),
        )
        for link_index, color in enumerate(colors):
            p.changeVisualShape(gripper_id, link_index, rgbaColor=color)
        return gripper_id

    def _gripper_dimensions(self) -> dict[str, float]:
        return {
            "finger_len": 0.075,
            "opening": float(self.gripper_opening),
            "finger_thickness": 0.007,
            "palm_depth": 0.012,
        }

    def _clear_gripper_debug_items(self) -> None:
        for debug_id in self.gripper_tf_debug_ids:
            try:
                p.removeUserDebugItem(debug_id)
            except p.error:
                pass
        self.gripper_tf_debug_ids.clear()

    def _set_gripper_opening(self, opening: float) -> None:
        target_opening = float(np.clip(opening, 0.035, self.default_gripper_opening))
        if abs(target_opening - self.gripper_opening) < 1e-5:
            return

        self.gripper_opening = target_opening
        if self.gripper_id < 0:
            return

        pivot_pos, pivot_orn = self._gripper_world_pose()
        self._clear_gripper_debug_items()
        p.removeBody(self.gripper_id)
        self.gripper_id = self._create_gripper_body(pivot_pos, pivot_orn)
        self._disable_robot_tool_physics_collisions(self.gripper_id)
        if self.gui:
            self._add_gripper_grasp_tf()

    def _tight_gripper_opening_for_object(self, object_radius: float) -> float:
        dims = self._gripper_dimensions()
        cap_inner_half_width = dims["finger_thickness"] * 0.8
        return float(object_radius) * 2.04 + cap_inner_half_width * 2.0

    def _animate_gripper_opening(
        self,
        target_opening: float,
        steps: int = 16,
        sim_steps_per_waypoint: int = 2,
    ) -> float:
        start_opening = float(self.gripper_opening)
        steps = max(2, steps)
        for i in range(steps):
            t = i / (steps - 1)
            smooth_t = t * t * (3.0 - 2.0 * t)
            self._set_gripper_opening((1.0 - smooth_t) * start_opening + smooth_t * target_opening)
            for _ in range(sim_steps_per_waypoint):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
        return float(self.gripper_opening)

    def _gripper_grasp_local_position(self) -> list[float]:
        dims = self._gripper_dimensions()
        return [0.0, 0.0, dims["palm_depth"] + dims["finger_len"] * 0.62]

    def _gripper_grasp_pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        gripper_pos, gripper_orn = p.getBasePositionAndOrientation(self.gripper_id)
        grasp_pos, grasp_orn = p.multiplyTransforms(
            gripper_pos,
            gripper_orn,
            self._gripper_grasp_local_position(),
            [0.0, 0.0, 0.0, 1.0],
        )
        return grasp_pos, grasp_orn

    def _add_gripper_grasp_tf(self, axis_len: float = 0.035) -> None:
        if not self.gui or self.gripper_id < 0:
            return

        origin = np.array(self._gripper_grasp_local_position(), dtype=float)
        axes = [
            (np.array([axis_len, 0.0, 0.0]), [1.0, 0.0, 0.0], "grasp X"),
            (np.array([0.0, axis_len, 0.0]), [0.0, 0.8, 0.0], "grasp Y"),
            (np.array([0.0, 0.0, axis_len]), [0.0, 0.25, 1.0], "grasp Z"),
        ]
        self.gripper_tf_debug_ids.clear()
        for direction, color, label in axes:
            line_id = p.addUserDebugLine(
                origin.tolist(),
                (origin + direction).tolist(),
                color,
                lineWidth=3.0,
                lifeTime=0,
                parentObjectUniqueId=self.gripper_id,
                parentLinkIndex=-1,
            )
            text_id = p.addUserDebugText(
                label,
                (origin + direction * 1.15).tolist(),
                textColorRGB=color,
                textSize=0.85,
                lifeTime=0,
                parentObjectUniqueId=self.gripper_id,
                parentLinkIndex=-1,
            )
            self.gripper_tf_debug_ids.extend([line_id, text_id])

        label_id = p.addUserDebugText(
            "grasp_tf",
            (origin + np.array([0.0, 0.0, axis_len * 1.7])).tolist(),
            textColorRGB=[0.0, 0.25, 1.0],
            textSize=0.85,
            lifeTime=0,
            parentObjectUniqueId=self.gripper_id,
            parentLinkIndex=-1,
        )
        self.gripper_tf_debug_ids.append(label_id)

    def _sync_tool_visuals(self) -> None:
        if self.gripper_id < 0:
            return
        if self.animate_gripper:
            self.gripper_z_rotation = self._animated_gripper_z_rotation()
        elif self.gui and self.gripper_z_slider_id >= 0 and not self.gripper_rotation_locked:
            self.gripper_z_rotation = math.radians(p.readUserDebugParameter(self.gripper_z_slider_id))
        pivot_pos, pivot_orn = self._gripper_world_pose()
        p.resetBasePositionAndOrientation(self.gripper_id, pivot_pos, pivot_orn)

    def _step_simulation(self) -> None:
        p.stepSimulation()
        self.sim_time += self.time_step
        self._sync_tool_visuals()
        self._sync_grasped_object()
        self._record_tool_robot_collision_if_needed()

    def _reset_motion_collision_state(self) -> None:
        self.motion_collision = None

    def _motion_collision_result(self) -> dict[str, object]:
        collision = self.motion_collision
        return {
            "collision_detected": collision is not None,
            "collision": dict(collision) if collision is not None else None,
        }

    def _closest_motion_collision(
        self,
        collisions: Iterable[dict[str, object] | None],
    ) -> dict[str, object] | None:
        candidates = [collision for collision in collisions if collision is not None]
        if not candidates:
            return None
        return min(candidates, key=lambda collision: float(collision["distance_m"]))

    def _tool_collision_bodies(self) -> list[tuple[str, int]]:
        bodies: list[tuple[str, int]] = []
        if self.tool_id >= 0:
            bodies.append(("rod", self.tool_id))
        if self.gripper_id >= 0:
            bodies.append(("gripper", self.gripper_id))
        return bodies

    def _motion_collision_bodies(self) -> list[tuple[str, int]]:
        bodies: list[tuple[str, int]] = []
        if self.robot_id >= 0:
            bodies.append(("robot", self.robot_id))
        bodies.extend(self._tool_collision_bodies())
        return bodies

    def _tool_link_label(self, body_label: str, link_index: int) -> str:
        if body_label == "rod":
            return "rod"
        if body_label == "robot":
            return self.robot_link_names_by_index.get(link_index, f"robot_link_{link_index}")
        gripper_link_names = {
            -1: "gripper_base",
            0: "palm",
            1: "blue_finger",
            2: "orange_finger",
            3: "blue_tip",
            4: "orange_tip",
        }
        return gripper_link_names.get(link_index, f"{body_label}_link_{link_index}")

    def _scene_label(self, scene_id: int) -> str:
        if scene_id == self.plane_id:
            return "ground"
        if scene_id == self.table_id:
            return "table"
        return f"scene_body_{scene_id}"

    def _protected_crop_bodies(self) -> list[tuple[str, int]]:
        protected_bodies: list[tuple[str, int]] = []
        for tomato_id in dict.fromkeys(self.tomato_ids):
            if tomato_id == self.object_id or tomato_id in self.harvested_tomato_ids:
                continue
            protected_bodies.append(("other_tomato", tomato_id))
        for stem_id in sorted(self.protected_stem_ids):
            protected_bodies.append(("main_stem", stem_id))
        return protected_bodies

    def _find_motion_collision(self) -> dict[str, object] | None:
        return self._closest_motion_collision(
            (
                self._find_tool_robot_collision(),
                self._find_ground_collision(),
                self._find_protected_crop_collision(),
            )
        )

    def _find_protected_crop_collision(self) -> dict[str, object] | None:
        if not self.crop_collision_check_enabled:
            return None

        protected_bodies = self._protected_crop_bodies()
        if not protected_bodies:
            return None

        query_distance = max(0.0, float(self.crop_collision_distance_threshold))
        closest_collision: dict[str, object] | None = None
        closest_distance = float("inf")
        for body_label, body_id in self._motion_collision_bodies():
            for body_link_index in self._body_link_indices(body_id):
                for crop_label, crop_body_id in protected_bodies:
                    if body_id == crop_body_id:
                        continue
                    points = p.getClosestPoints(
                        body_id,
                        crop_body_id,
                        distance=query_distance,
                        linkIndexA=body_link_index,
                        linkIndexB=-1,
                    )
                    if not points:
                        continue
                    closest_point = min(points, key=lambda point: float(point[8]))
                    distance = float(closest_point[8])
                    if distance > self.crop_collision_distance_threshold:
                        continue
                    if distance >= closest_distance:
                        continue

                    body_link = self._tool_link_label(body_label, body_link_index)
                    closest_distance = distance
                    closest_collision = {
                        "collision_type": "crop",
                        "body": body_label,
                        "body_link_index": int(body_link_index),
                        "body_link": body_link,
                        "obstacle": crop_label,
                        "obstacle_body_id": int(crop_body_id),
                        "obstacle_link_index": -1,
                        "obstacle_link": crop_label,
                        "crop_body_id": int(crop_body_id),
                        "crop_body_type": crop_label,
                        "tool_body": body_label,
                        "tool_link_index": int(body_link_index),
                        "tool_link": body_link,
                        "robot_link_index": int(body_link_index) if body_label == "robot" else -1,
                        "robot_link": body_link if body_label == "robot" else crop_label,
                        "distance_m": distance,
                        "position_on_robot": tuple(float(v) for v in closest_point[5]),
                        "position_on_tool": tuple(float(v) for v in closest_point[6]),
                    }
        return closest_collision

    def _find_tool_robot_collision(self) -> dict[str, object] | None:
        if not self.tool_robot_collision_check_enabled or self.robot_id < 0:
            return None

        query_distance = max(0.0, float(self.tool_robot_collision_distance_threshold))
        closest_collision: dict[str, object] | None = None
        closest_distance = float("inf")
        robot_links = [
            link_index
            for link_index in self._body_link_indices(self.robot_id)
            if link_index not in self.tool_collision_ignored_robot_links
        ]
        for body_label, body_id in self._tool_collision_bodies():
            for robot_link_index in robot_links:
                for body_link_index in self._body_link_indices(body_id):
                    points = p.getClosestPoints(
                        self.robot_id,
                        body_id,
                        distance=query_distance,
                        linkIndexA=robot_link_index,
                        linkIndexB=body_link_index,
                    )
                    if not points:
                        continue
                    closest_point = min(points, key=lambda point: float(point[8]))
                    distance = float(closest_point[8])
                    if distance > self.tool_robot_collision_distance_threshold:
                        continue
                    if distance >= closest_distance:
                        continue
                    closest_distance = distance
                    closest_collision = {
                        "collision_type": "tool_robot",
                        "body": body_label,
                        "body_link_index": int(body_link_index),
                        "body_link": self._tool_link_label(body_label, body_link_index),
                        "obstacle": "robot",
                        "obstacle_link_index": int(robot_link_index),
                        "obstacle_link": self.robot_link_names_by_index.get(
                            robot_link_index,
                            f"link_{robot_link_index}",
                        ),
                        "tool_body": body_label,
                        "tool_link_index": int(body_link_index),
                        "tool_link": self._tool_link_label(body_label, body_link_index),
                        "robot_link_index": int(robot_link_index),
                        "robot_link": self.robot_link_names_by_index.get(
                            robot_link_index,
                            f"link_{robot_link_index}",
                        ),
                        "distance_m": distance,
                        "position_on_robot": tuple(float(v) for v in closest_point[5]),
                        "position_on_tool": tuple(float(v) for v in closest_point[6]),
                    }
        return closest_collision

    def _find_ground_collision(self) -> dict[str, object] | None:
        if not self.ground_collision_check_enabled:
            return None

        scene_body_ids = [body_id for body_id in (self.plane_id, self.table_id) if body_id >= 0]
        if not scene_body_ids:
            return None

        query_distance = max(0.0, float(self.ground_collision_distance_threshold))
        closest_collision: dict[str, object] | None = None
        closest_distance = float("inf")
        for body_label, body_id in self._motion_collision_bodies():
            body_link_indices = self._body_link_indices(body_id)
            if body_label == "robot":
                body_link_indices = [
                    link_index
                    for link_index in body_link_indices
                    if link_index not in self.ground_collision_ignored_robot_links
                ]
            for scene_id in scene_body_ids:
                scene_label = self._scene_label(scene_id)
                for body_link_index in body_link_indices:
                    points = p.getClosestPoints(
                        body_id,
                        scene_id,
                        distance=query_distance,
                        linkIndexA=body_link_index,
                        linkIndexB=-1,
                    )
                    if not points:
                        continue
                    closest_point = min(points, key=lambda point: float(point[8]))
                    distance = float(closest_point[8])
                    if distance > self.ground_collision_distance_threshold:
                        continue
                    if distance >= closest_distance:
                        continue
                    closest_distance = distance
                    body_link = self._tool_link_label(body_label, body_link_index)
                    closest_collision = {
                        "collision_type": "ground",
                        "body": body_label,
                        "body_link_index": int(body_link_index),
                        "body_link": body_link,
                        "obstacle": scene_label,
                        "obstacle_link_index": -1,
                        "obstacle_link": scene_label,
                        "tool_body": body_label,
                        "tool_link_index": int(body_link_index),
                        "tool_link": body_link,
                        "robot_link_index": -1,
                        "robot_link": scene_label,
                        "distance_m": distance,
                        "position_on_robot": tuple(float(v) for v in closest_point[5]),
                        "position_on_tool": tuple(float(v) for v in closest_point[6]),
                    }
        return closest_collision

    def _record_tool_robot_collision_if_needed(self) -> None:
        if self.motion_collision is not None:
            return
        collision = self._find_motion_collision()
        if collision is None:
            return
        self.motion_collision = collision
        if self.gui:
            position = collision.get("position_on_robot", (0.0, 0.0, 0.0))
            p.addUserDebugText(
                f"{collision.get('collision_type', 'collision')} collision",
                position,
                textColorRGB=[1.0, 0.0, 0.0],
                textSize=1.1,
                lifeTime=1.0,
            )

    def _animated_gripper_z_rotation(self) -> float:
        phase = (self.sim_time % self.gripper_anim_period) / self.gripper_anim_period
        triangle = 4.0 * abs(phase - 0.5) - 1.0
        return triangle * (math.pi / 2.0)

    def _tool_mount_orientation(self) -> tuple[float, float, float, float]:
        return p.getQuaternionFromEuler([self.tool_tilt_x_rad, self.tool_tilt_y_rad, 0.0])

    def _tool_mount_rotation(self) -> np.ndarray:
        return np.array(p.getMatrixFromQuaternion(self._tool_mount_orientation()), dtype=float).reshape(3, 3)

    def _gripper_x_roll_orientation(self) -> tuple[float, float, float, float]:
        return p.getQuaternionFromEuler([self.gripper_x_roll_rad, 0.0, 0.0])

    def _gripper_x_roll_rotation(self) -> np.ndarray:
        return np.array(p.getMatrixFromQuaternion(self._gripper_x_roll_orientation()), dtype=float).reshape(3, 3)

    def _tool_axis_local(self) -> np.ndarray:
        return self._tool_mount_rotation() @ np.array([1.0, 0.0, 0.0], dtype=float)

    def _tool_tip_local_position(self) -> np.ndarray:
        return self._tool_axis_local() * float(self.tool_length)

    def _tool_center_local_position(self) -> np.ndarray:
        return self._tool_axis_local() * float(self.tool_length) * 0.5

    def _tool_rod_local_orientation(self) -> tuple[float, float, float, float]:
        cylinder_x_orn = p.getQuaternionFromEuler([0.0, math.pi / 2.0, 0.0])
        _, rod_orn = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            self._tool_mount_orientation(),
            [0.0, 0.0, 0.0],
            cylinder_x_orn,
        )
        return rod_orn

    def _ee_orientation_for_gripper_orientation(
        self,
        gripper_orientation: tuple[float, float, float, float],
        gripper_z_rotation: float,
    ) -> tuple[float, float, float, float]:
        _, inv_x_roll = p.invertTransform([0.0, 0.0, 0.0], self._gripper_x_roll_orientation())
        _, without_x_roll = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            gripper_orientation,
            [0.0, 0.0, 0.0],
            inv_x_roll,
        )
        z_rotation = p.getQuaternionFromEuler([0.0, 0.0, float(gripper_z_rotation)])
        _, inv_z_rotation = p.invertTransform([0.0, 0.0, 0.0], z_rotation)
        _, without_gripper_z = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            without_x_roll,
            [0.0, 0.0, 0.0],
            inv_z_rotation,
        )
        _, inv_mount = p.invertTransform([0.0, 0.0, 0.0], self._tool_mount_orientation())
        _, ee_orientation = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            without_gripper_z,
            [0.0, 0.0, 0.0],
            inv_mount,
        )
        return ee_orientation

    def _gripper_world_pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        ee_xyz, ee_orn = self._ee_pose()
        pivot_pos, ee_tip_orn = p.multiplyTransforms(
            ee_xyz.tolist(),
            ee_orn,
            self._tool_tip_local_position().tolist(),
            self._tool_mount_orientation(),
        )
        z_rotation = p.getQuaternionFromEuler([0.0, 0.0, self.gripper_z_rotation])
        _, spin_orn = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            ee_tip_orn,
            [0.0, 0.0, 0.0],
            z_rotation,
        )
        _, pivot_orn = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            spin_orn,
            [0.0, 0.0, 0.0],
            self._gripper_x_roll_orientation(),
        )
        return pivot_pos, pivot_orn

    def _gripper_z_rotation_for_blue_finger(
        self,
        ee_orientation: tuple[float, float, float, float],
        stem_axis_world: np.ndarray,
    ) -> float:
        ee_rot = np.array(p.getMatrixFromQuaternion(ee_orientation), dtype=float).reshape(3, 3)
        blue_target_world = np.array(stem_axis_world, dtype=float)
        blue_target_world /= np.linalg.norm(blue_target_world)

        gripper_x_target_in_tool_mount = self._tool_mount_rotation().T @ ee_rot.T @ (-blue_target_world)
        gripper_x_target_in_tool_mount[2] = 0.0
        norm = np.linalg.norm(gripper_x_target_in_tool_mount)
        if norm < 1e-6:
            return self.gripper_z_rotation
        gripper_x_target_in_tool_mount /= norm
        return math.atan2(
            float(gripper_x_target_in_tool_mount[1]),
            float(gripper_x_target_in_tool_mount[0]),
        )

    def _ee_position_for_grasp_target(
        self,
        grasp_target_xyz: np.ndarray,
        ee_orientation: tuple[float, float, float, float],
        gripper_z_rotation: float | None = None,
    ) -> np.ndarray:
        if gripper_z_rotation is None:
            gripper_z_rotation = self.gripper_z_rotation
        gripper_z_orn = p.getQuaternionFromEuler([0.0, 0.0, float(gripper_z_rotation)])
        gripper_z_rot = np.array(p.getMatrixFromQuaternion(gripper_z_orn), dtype=float).reshape(3, 3)
        ee_rot = np.array(p.getMatrixFromQuaternion(ee_orientation), dtype=float).reshape(3, 3)
        tool_mount_rot = self._tool_mount_rotation()

        local_grasp_offset = self._tool_tip_local_position()
        local_grasp_offset += tool_mount_rot @ (
            gripper_z_rot
            @ (self._gripper_x_roll_rotation() @ np.array(self._gripper_grasp_local_position(), dtype=float))
        )
        return np.array(grasp_target_xyz, dtype=float) - ee_rot @ local_grasp_offset

    def _ee_position_for_tool_tip_target(
        self,
        tool_tip_target_xyz: np.ndarray,
        ee_orientation: tuple[float, float, float, float],
    ) -> np.ndarray:
        ee_rot = np.array(p.getMatrixFromQuaternion(ee_orientation), dtype=float).reshape(3, 3)
        return np.array(tool_tip_target_xyz, dtype=float) - ee_rot @ self._tool_tip_local_position()

    def _set_active_tomato(self, tomato_id: int) -> None:
        self.object_id = int(tomato_id)
        self.tomato_part_ids = list(self.tomato_part_ids_by_body.get(self.object_id, []))
        stem_axis = self.tomato_stem_axis_by_body.get(self.object_id)
        self.target_stem_axis_world = (
            np.array(stem_axis, dtype=float)
            if stem_axis is not None
            else np.array([0.0, 0.0, 1.0], dtype=float)
        )
        branch_anchor = self.tomato_branch_anchor_by_body.get(self.object_id)
        self.target_branch_anchor_world = (
            np.array(branch_anchor, dtype=float)
            if branch_anchor is not None
            else None
        )

    def _gripper_rotation_for_stem_side(
        self,
        tomato_pos: tuple[float, float, float],
    ) -> tuple[float, str, float]:
        tomato_xyz = np.array(tomato_pos, dtype=float)
        if self.target_branch_anchor_world is not None:
            stem_side_vector = np.array(self.target_branch_anchor_world, dtype=float) - tomato_xyz
        else:
            stem_side_vector = np.array(self.target_stem_axis_world, dtype=float)
        stem_side_vector[2] = 0.0

        view_forward_xy = tomato_xyz[:2]
        forward_norm = np.linalg.norm(view_forward_xy)
        if forward_norm < 1e-6:
            view_forward_xy = np.array([1.0, 0.0], dtype=float)
        else:
            view_forward_xy = view_forward_xy / forward_norm

        robot_view_left_xy = np.array([-view_forward_xy[1], view_forward_xy[0]], dtype=float)
        side_score = float(np.dot(stem_side_vector[:2], robot_view_left_xy))
        if side_score >= 0.0:
            return math.radians(90.0), "left", side_score
        return math.radians(-90.0), "right", side_score

    def _rear_floor_drop_position(self, harvest_index: int, object_radius: float) -> np.ndarray:
        tomato_positions = [
            np.array(p.getBasePositionAndOrientation(tomato_id)[0], dtype=float)
            for tomato_id in self.tomato_ids
        ]
        if tomato_positions:
            tomato_center_xy = np.mean([tomato_pos[:2] for tomato_pos in tomato_positions], axis=0)
        else:
            tomato_center_xy = np.array(DEFAULT_OBJECT_POS[:2], dtype=float)

        front_norm = np.linalg.norm(tomato_center_xy)
        if front_norm < 1e-6:
            front_dir = np.array([1.0, 0.0], dtype=float)
        else:
            front_dir = tomato_center_xy / front_norm
        rear_dir = -front_dir
        lateral_dir = np.array([-rear_dir[1], rear_dir[0]], dtype=float)

        spacing = max(float(object_radius) * 2.35, 0.08)
        row = (max(1, harvest_index) - 1) // 4
        col = (max(1, harvest_index) - 1) % 4
        rear_distance = max(float(object_radius) * 6.7, 0.24)
        row_offset = row * spacing
        col_offset = (col - 1.5) * spacing
        drop_xy = rear_dir * (rear_distance + row_offset) + lateral_dir * col_offset
        return np.array(
            [
                float(drop_xy[0]),
                float(drop_xy[1]),
                float(object_radius) * 1.04,
            ],
            dtype=float,
        )

    def move_grasped_object_to_position(
        self,
        target_object_position: Iterable[float],
        object_radius: float,
        steps: int = 120,
        sim_steps_per_waypoint: int = 8,
    ) -> dict[str, object]:
        self._reset_motion_collision_state()
        if self.grasped_object_id < 0 or self.grasped_object_local_pose is None:
            return {
                "placed": False,
                "object_position_error_m": float("inf"),
                "target_object_position": tuple(float(v) for v in target_object_position),
                **self._motion_collision_result(),
            }

        target_xyz = np.array(tuple(target_object_position), dtype=float)
        start_object_xyz = np.array(p.getBasePositionAndOrientation(self.grasped_object_id)[0], dtype=float)
        _, ee_orn = self._ee_pose()
        lift_z = max(float(start_object_xyz[2]), float(target_xyz[2])) + max(float(object_radius) * 5.0, 0.18)
        release_hover_xyz = target_xyz.copy()
        release_hover_xyz[2] = max(float(target_xyz[2] + object_radius * 3.2), 0.13)
        route_targets = [
            np.array([start_object_xyz[0], start_object_xyz[1], lift_z], dtype=float),
            np.array([target_xyz[0], target_xyz[1], lift_z], dtype=float),
            release_hover_xyz,
        ]

        segment_steps = max(2, steps // len(route_targets))
        for route_target in route_targets:
            for _ in range(segment_steps):
                object_xyz = np.array(p.getBasePositionAndOrientation(self.grasped_object_id)[0], dtype=float)
                correction = route_target - object_xyz
                if float(np.linalg.norm(correction)) <= 0.002:
                    break
                ee_xyz, _ = self._ee_pose()
                self._drive_ik(ee_xyz + correction, ee_orn)
                for _ in range(sim_steps_per_waypoint):
                    self._step_simulation()
                    if self.gui:
                        self._sleep_for_gui()
                    if self.motion_collision is not None:
                        break
                if self.motion_collision is not None:
                    break
            if self.motion_collision is not None:
                break

        for _ in range(16):
            if self.motion_collision is not None:
                break
            object_xyz = np.array(p.getBasePositionAndOrientation(self.grasped_object_id)[0], dtype=float)
            correction = release_hover_xyz - object_xyz
            if float(np.linalg.norm(correction)) <= 0.002:
                break
            ee_xyz, _ = self._ee_pose()
            self._reset_to_ik_pose(ee_xyz + correction, ee_orn)
            for _ in range(max(2, sim_steps_per_waypoint)):
                self._step_simulation()
                if self.gui:
                    self._sleep_for_gui()
                if self.motion_collision is not None:
                    break

        if self.motion_collision is None:
            self._set_grasped_object_world_position(target_xyz)

        final_object_xyz = np.array(p.getBasePositionAndOrientation(self.grasped_object_id)[0], dtype=float)
        error = float(np.linalg.norm(final_object_xyz - target_xyz))
        return {
            "placed": self.motion_collision is None and error <= max(float(object_radius) * 0.40, 0.015),
            "object_position_error_m": error,
            "target_object_position": tuple(float(v) for v in target_xyz),
            "object_position": tuple(float(v) for v in final_object_xyz),
            **self._motion_collision_result(),
        }

    def _set_grasped_object_world_position(self, target_object_position: np.ndarray) -> None:
        if self.grasped_object_id < 0 or self.grasped_object_local_pose is None or self.gripper_id < 0:
            return

        target_xyz = np.array(target_object_position, dtype=float)
        object_pos, object_orn = p.getBasePositionAndOrientation(self.grasped_object_id)
        delta = target_xyz - np.array(object_pos, dtype=float)
        p.resetBasePositionAndOrientation(self.grasped_object_id, target_xyz.tolist(), object_orn)

        for part_id, _, _ in self.grasped_tomato_part_local_poses:
            part_pos, part_orn = p.getBasePositionAndOrientation(part_id)
            p.resetBasePositionAndOrientation(part_id, (np.array(part_pos, dtype=float) + delta).tolist(), part_orn)

        gripper_pos, gripper_orn = p.getBasePositionAndOrientation(self.gripper_id)
        inv_gripper_pos, inv_gripper_orn = p.invertTransform(gripper_pos, gripper_orn)
        local_pos, local_orn = p.multiplyTransforms(
            inv_gripper_pos,
            inv_gripper_orn,
            target_xyz.tolist(),
            object_orn,
        )
        self.grasped_object_local_pose = (
            tuple(float(v) for v in local_pos),
            tuple(float(v) for v in local_orn),
        )

        updated_part_poses = []
        for part_id, _, _ in self.grasped_tomato_part_local_poses:
            part_pos, part_orn = p.getBasePositionAndOrientation(part_id)
            local_part_pos, local_part_orn = p.multiplyTransforms(
                inv_gripper_pos,
                inv_gripper_orn,
                part_pos,
                part_orn,
            )
            updated_part_poses.append(
                (
                    part_id,
                    tuple(float(v) for v in local_part_pos),
                    tuple(float(v) for v in local_part_orn),
                )
            )
        self.grasped_tomato_part_local_poses = updated_part_poses

    def _attach_grasped_object_to_gripper(self) -> None:
        if self.object_id < 0 or self.gripper_id < 0:
            return

        gripper_pos, gripper_orn = p.getBasePositionAndOrientation(self.gripper_id)
        inv_gripper_pos, inv_gripper_orn = p.invertTransform(gripper_pos, gripper_orn)
        object_pos, object_orn = p.getBasePositionAndOrientation(self.object_id)
        local_pos, local_orn = p.multiplyTransforms(
            inv_gripper_pos,
            inv_gripper_orn,
            object_pos,
            object_orn,
        )
        self.grasped_object_id = self.object_id
        self.grasped_object_local_pose = (
            tuple(float(v) for v in local_pos),
            tuple(float(v) for v in local_orn),
        )

        self.grasped_tomato_part_local_poses.clear()
        for part_id in self.tomato_part_ids:
            part_pos, part_orn = p.getBasePositionAndOrientation(part_id)
            local_part_pos, local_part_orn = p.multiplyTransforms(
                inv_gripper_pos,
                inv_gripper_orn,
                part_pos,
                part_orn,
            )
            self.grasped_tomato_part_local_poses.append(
                (
                    part_id,
                    tuple(float(v) for v in local_part_pos),
                    tuple(float(v) for v in local_part_orn),
                )
            )
        self._sync_grasped_object()

    def detach_grasped_object(self) -> bool:
        if self.grasped_object_id < 0 or self.grasped_object_local_pose is None:
            return False
        self._sync_grasped_object()
        self.grasped_object_id = -1
        self.grasped_object_local_pose = None
        self.grasped_tomato_part_local_poses.clear()
        return True

    def _remove_harvested_tomato(self, tomato_id: int) -> bool:
        tomato_id = int(tomato_id)
        part_ids = list(self.tomato_part_ids_by_body.pop(tomato_id, []))
        removed_any = False

        if self.grasped_object_id == tomato_id:
            self.grasped_object_id = -1
            self.grasped_object_local_pose = None
            self.grasped_tomato_part_local_poses.clear()

        for body_id in [*part_ids, tomato_id]:
            try:
                p.removeBody(body_id)
                removed_any = True
            except p.error:
                pass

        self.tomato_ids = [body_id for body_id in self.tomato_ids if body_id != tomato_id]
        self.tomato_part_ids = [body_id for body_id in self.tomato_part_ids if body_id not in part_ids]
        self.tomato_stem_axis_by_body.pop(tomato_id, None)
        self.tomato_branch_anchor_by_body.pop(tomato_id, None)
        if self.object_id == tomato_id:
            self.object_id = -1
            self.tomato_part_ids = []
        return removed_any

    def _sync_grasped_object(self) -> None:
        if self.grasped_object_id < 0 or self.grasped_object_local_pose is None or self.gripper_id < 0:
            return

        gripper_pos, gripper_orn = p.getBasePositionAndOrientation(self.gripper_id)
        local_pos, local_orn = self.grasped_object_local_pose
        object_pos, object_orn = p.multiplyTransforms(gripper_pos, gripper_orn, local_pos, local_orn)
        p.resetBasePositionAndOrientation(self.grasped_object_id, object_pos, object_orn)

        for part_id, part_local_pos, part_local_orn in self.grasped_tomato_part_local_poses:
            part_pos, part_orn = p.multiplyTransforms(
                gripper_pos,
                gripper_orn,
                part_local_pos,
                part_local_orn,
            )
            p.resetBasePositionAndOrientation(part_id, part_pos, part_orn)

    def _disable_robot_scene_collisions(self) -> None:
        scene_body_ids = [body_id for body_id in (self.plane_id, self.table_id) if body_id >= 0]
        for scene_id in scene_body_ids:
            for link_index in [-1, *range(p.getNumJoints(self.robot_id))]:
                p.setCollisionFilterPair(self.robot_id, scene_id, link_index, -1, 0)

    def _drive_ik(self, target_position: np.ndarray, target_orientation: tuple[float, ...] | None) -> None:
        kwargs = {
            "bodyUniqueId": self.robot_id,
            "endEffectorLinkIndex": self.ee_link_index,
            "targetPosition": target_position.tolist(),
            "lowerLimits": self.lower_limits,
            "upperLimits": self.upper_limits,
            "jointRanges": self.joint_ranges,
            "restPoses": self.rest_poses,
            "jointDamping": [0.05] * len(self.arm_joint_indices),
            "maxNumIterations": 100,
            "residualThreshold": 1e-5,
        }
        if target_orientation is not None:
            kwargs["targetOrientation"] = target_orientation

        joint_targets = p.calculateInverseKinematics(**kwargs)
        joint_targets = joint_targets[: len(self.arm_joint_indices)]
        p.setJointMotorControlArray(
            self.robot_id,
            self.arm_joint_indices,
            p.POSITION_CONTROL,
            targetPositions=joint_targets,
            forces=self.joint_forces,
            positionGains=[0.08] * len(self.arm_joint_indices),
            velocityGains=[1.0] * len(self.arm_joint_indices),
        )

    def _reset_to_ik_pose(
        self,
        target_position: np.ndarray,
        target_orientation: tuple[float, ...] | None,
    ) -> None:
        kwargs = {
            "bodyUniqueId": self.robot_id,
            "endEffectorLinkIndex": self.ee_link_index,
            "targetPosition": target_position.tolist(),
            "lowerLimits": self.lower_limits,
            "upperLimits": self.upper_limits,
            "jointRanges": self.joint_ranges,
            "restPoses": self.rest_poses,
            "jointDamping": [0.05] * len(self.arm_joint_indices),
            "maxNumIterations": 200,
            "residualThreshold": 1e-6,
        }
        if target_orientation is not None:
            kwargs["targetOrientation"] = target_orientation
        joint_targets = p.calculateInverseKinematics(**kwargs)
        joint_targets = joint_targets[: len(self.arm_joint_indices)]
        for joint_index, joint_value in zip(self.arm_joint_indices, joint_targets):
            p.resetJointState(self.robot_id, joint_index, float(joint_value))
            p.setJointMotorControl2(
                self.robot_id,
                joint_index,
                p.POSITION_CONTROL,
                targetPosition=float(joint_value),
                force=250.0,
            )
        self._sync_tool_visuals()

    def _ee_pose(self) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        state = p.getLinkState(self.robot_id, self.ee_link_index, computeForwardKinematics=True)
        return np.array(state[4], dtype=float), tuple(float(v) for v in state[5])

    def _tool_tip_position(self) -> np.ndarray:
        ee_xyz, ee_orn = self._ee_pose()
        tip_xyz, _ = p.multiplyTransforms(
            ee_xyz.tolist(),
            ee_orn,
            self._tool_tip_local_position().tolist(),
            [0.0, 0.0, 0.0, 1.0],
        )
        return np.array(tip_xyz, dtype=float)

    def _tool_axis_world(self, orientation: tuple[float, float, float, float]) -> np.ndarray:
        matrix = np.array(p.getMatrixFromQuaternion(orientation), dtype=float).reshape(3, 3)
        return matrix @ self._tool_axis_local()

    def _orientation_from_x_axis(
        self,
        x_axis: np.ndarray,
        roll_about_x: float = math.pi / 2.0,
    ) -> tuple[float, float, float, float]:
        x = np.array(x_axis, dtype=float)
        x /= np.linalg.norm(x)
        z_hint = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(x, z_hint))) > 0.95:
            z_hint = np.array([0.0, 1.0, 0.0])
        y = np.cross(z_hint, x)
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        y, z = (
            math.cos(roll_about_x) * y + math.sin(roll_about_x) * z,
            -math.sin(roll_about_x) * y + math.cos(roll_about_x) * z,
        )
        tool_mount_world_rotation = np.column_stack((x, y, z))
        ee_rotation = tool_mount_world_rotation @ self._tool_mount_rotation().T
        return self._quaternion_from_rotation_matrix(ee_rotation)

    def _top_down_orientation_for_gripper_x_axis(
        self,
        approach_axis: np.ndarray,
        gripper_x_axis: np.ndarray,
    ) -> tuple[tuple[float, float, float, float], float]:
        x = np.array(approach_axis, dtype=float)
        x /= np.linalg.norm(x)
        desired_gripper_x = np.array(gripper_x_axis, dtype=float)
        desired_gripper_x /= np.linalg.norm(desired_gripper_x)

        y_component = desired_gripper_x - x * float(np.dot(desired_gripper_x, x))
        y_norm = np.linalg.norm(y_component)
        if y_norm < 1e-6:
            return self._orientation_from_x_axis(x), 0.0

        y = y_component / y_norm
        z = np.cross(x, y)
        z /= np.linalg.norm(z)
        tool_mount_world_rotation = np.column_stack((x, y, z))
        ee_rotation = tool_mount_world_rotation @ self._tool_mount_rotation().T
        orientation = self._quaternion_from_rotation_matrix(ee_rotation)
        gripper_z_rotation = math.atan2(
            float(np.dot(desired_gripper_x, y)),
            float(np.dot(desired_gripper_x, x)),
        )
        return orientation, gripper_z_rotation

    def _add_end_effector_tf(self, axis_len: float = 0.12) -> None:
        if not self.gui:
            return

        axes = [
            ([axis_len, 0.0, 0.0], [1.0, 0.0, 0.0], "ee +X"),
            ([0.0, axis_len, 0.0], [0.0, 0.8, 0.0], "ee +Y"),
            ([0.0, 0.0, axis_len], [0.0, 0.25, 1.0], "ee +Z"),
        ]
        self.ee_tf_debug_ids.clear()
        origin_tick = axis_len * 0.08
        for start, end in (
            ([-origin_tick, 0.0, 0.0], [origin_tick, 0.0, 0.0]),
            ([0.0, -origin_tick, 0.0], [0.0, origin_tick, 0.0]),
            ([0.0, 0.0, -origin_tick], [0.0, 0.0, origin_tick]),
        ):
            line_id = p.addUserDebugLine(
                start,
                end,
                [1.0, 1.0, 1.0],
                lineWidth=4.0,
                lifeTime=0,
                parentObjectUniqueId=self.robot_id,
                parentLinkIndex=self.ee_link_index,
            )
            self.ee_tf_debug_ids.append(line_id)

        for end, color, label in axes:
            line_id = p.addUserDebugLine(
                [0.0, 0.0, 0.0],
                end,
                color,
                lineWidth=5.0,
                lifeTime=0,
                parentObjectUniqueId=self.robot_id,
                parentLinkIndex=self.ee_link_index,
            )
            text_id = p.addUserDebugText(
                label,
                (np.array(end, dtype=float) * 1.08).tolist(),
                textColorRGB=color,
                textSize=1.0,
                lifeTime=0,
                parentObjectUniqueId=self.robot_id,
                parentLinkIndex=self.ee_link_index,
            )
            self.ee_tf_debug_ids.extend([line_id, text_id])

        label_id = p.addUserDebugText(
            "robot_ee_tf (tool0)",
            [0.0, 0.0, axis_len * 1.45],
            textColorRGB=[0.0, 0.25, 1.0],
            textSize=0.9,
            lifeTime=0,
            parentObjectUniqueId=self.robot_id,
            parentLinkIndex=self.ee_link_index,
        )
        self.ee_tf_debug_ids.append(label_id)

    def _quaternion_from_rotation_matrix(self, matrix: np.ndarray) -> tuple[float, float, float, float]:
        trace = float(np.trace(matrix))
        if trace > 0.0:
            scale = math.sqrt(trace + 1.0) * 2.0
            qw = 0.25 * scale
            qx = (matrix[2, 1] - matrix[1, 2]) / scale
            qy = (matrix[0, 2] - matrix[2, 0]) / scale
            qz = (matrix[1, 0] - matrix[0, 1]) / scale
        else:
            diagonal = np.diag(matrix)
            axis = int(np.argmax(diagonal))
            if axis == 0:
                scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
                qw = (matrix[2, 1] - matrix[1, 2]) / scale
                qx = 0.25 * scale
                qy = (matrix[0, 1] + matrix[1, 0]) / scale
                qz = (matrix[0, 2] + matrix[2, 0]) / scale
            elif axis == 1:
                scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
                qw = (matrix[0, 2] - matrix[2, 0]) / scale
                qx = (matrix[0, 1] + matrix[1, 0]) / scale
                qy = 0.25 * scale
                qz = (matrix[1, 2] + matrix[2, 1]) / scale
            else:
                scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
                qw = (matrix[1, 0] - matrix[0, 1]) / scale
                qx = (matrix[0, 2] + matrix[2, 0]) / scale
                qy = (matrix[1, 2] + matrix[2, 1]) / scale
                qz = 0.25 * scale
        return (float(qx), float(qy), float(qz), float(qw))

    def _create_table(self) -> int:
        visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.45, 0.35, 0.015],
            rgbaColor=[0.50, 0.45, 0.38, 1.0],
        )
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.45, 0.35, 0.015])
        return p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[0.65, -0.25, 0.285],
        )

    def _create_cylinder_between(
        self,
        start: Iterable[float],
        end: Iterable[float],
        radius: float,
        color: list[float],
        collision_enabled: bool = False,
    ) -> int:
        start_xyz = np.array(tuple(start), dtype=float)
        end_xyz = np.array(tuple(end), dtype=float)
        axis = end_xyz - start_xyz
        length = float(np.linalg.norm(axis))
        if length < 1e-6:
            return -1

        visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=length,
            rgbaColor=color,
        )
        collision = (
            p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=radius,
                height=length,
            )
            if collision_enabled
            else -1
        )
        return p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=((start_xyz + end_xyz) * 0.5).tolist(),
            baseOrientation=self._orientation_from_z_axis(axis),
        )

    def _orientation_from_z_axis(self, z_axis: np.ndarray) -> tuple[float, float, float, float]:
        z = np.array(z_axis, dtype=float)
        z /= np.linalg.norm(z)
        x_hint = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(z, x_hint))) > 0.95:
            x_hint = np.array([0.0, 1.0, 0.0])
        y = np.cross(z, x_hint)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        rotation = np.column_stack((x, y, z))
        return self._quaternion_from_rotation_matrix(rotation)

    def _tomato_frame_axes_from_stem_axis(
        self,
        stem_axis: np.ndarray,
        z_spin_offset_rad: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.array(stem_axis, dtype=float)
        z /= np.linalg.norm(z)
        x_hint = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(z, x_hint))) > 0.95:
            x_hint = np.array([0.0, 1.0, 0.0])
        y = np.cross(z, x_hint)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        x /= np.linalg.norm(x)

        z_spin_rad = self.tomato_z_spin_rad + float(z_spin_offset_rad)
        c = math.cos(z_spin_rad)
        s = math.sin(z_spin_rad)
        spun_x = c * x + s * y
        spun_y = -s * x + c * y
        spun_x /= np.linalg.norm(spun_x)
        spun_y /= np.linalg.norm(spun_y)
        return spun_x, spun_y, z

    def _tomato_orientation_from_stem_axis(
        self,
        stem_axis: np.ndarray,
        z_spin_offset_rad: float = 0.0,
    ) -> tuple[float, float, float, float]:
        x, y, z = self._tomato_frame_axes_from_stem_axis(stem_axis, z_spin_offset_rad)
        return self._quaternion_from_rotation_matrix(np.column_stack((x, y, z)))

    def _is_left_of_vine_from_robot(self, branch_anchor: np.ndarray, tomato_pos: np.ndarray) -> bool:
        anchor_xy = np.array(branch_anchor[:2], dtype=float)
        tomato_xy = np.array(tomato_pos[:2], dtype=float)
        robot_xy = np.zeros(2, dtype=float)
        view_forward = anchor_xy - robot_xy
        if float(np.linalg.norm(view_forward)) < 1e-6:
            view_forward = tomato_xy - robot_xy
        if float(np.linalg.norm(view_forward)) < 1e-6:
            return False
        view_forward /= np.linalg.norm(view_forward)
        robot_left = np.array([-view_forward[1], view_forward[0]], dtype=float)
        tomato_side = tomato_xy - anchor_xy
        return float(np.dot(tomato_side, robot_left)) > 0.0

    def _is_tomato_left_of_vine_from_robot(self, tomato_id: int) -> bool:
        tomato_pos, _ = p.getBasePositionAndOrientation(tomato_id)
        branch_anchor = self.tomato_branch_anchor_by_body.get(tomato_id)
        if branch_anchor is None:
            return False
        return self._is_left_of_vine_from_robot(branch_anchor, np.array(tomato_pos, dtype=float))

    def _harvest_order_key(self, tomato_id: int) -> tuple[int, float]:
        tomato_pos, _ = p.getBasePositionAndOrientation(tomato_id)
        side_rank = 1 if self._is_tomato_left_of_vine_from_robot(tomato_id) else 0
        return side_rank, -float(tomato_pos[2])

    def _focus_visible_tomato_if_requested(self) -> None:
        if self.focus_tomato_side is None or self.focus_tomato_rank <= 0:
            return

        side = self.focus_tomato_side.lower()
        if side not in {"left", "right"}:
            raise ValueError("focus_tomato_side must be 'left', 'right', or None.")

        candidates: list[int] = []
        for tomato_id in dict.fromkeys(self.tomato_ids):
            is_left = self._is_tomato_left_of_vine_from_robot(tomato_id)
            if (side == "left" and is_left) or (side == "right" and not is_left):
                candidates.append(tomato_id)
        candidates.sort(key=lambda tomato_id: -float(p.getBasePositionAndOrientation(tomato_id)[0][2]))

        if self.focus_tomato_rank > len(candidates):
            raise ValueError(
                f"Requested {side} tomato rank {self.focus_tomato_rank}, "
                f"but only {len(candidates)} {side} tomatoes exist."
            )

        focused_tomato_id = candidates[self.focus_tomato_rank - 1]
        for tomato_id in list(dict.fromkeys(self.tomato_ids)):
            if tomato_id != focused_tomato_id:
                self._remove_harvested_tomato(tomato_id)
        self._set_active_tomato(focused_tomato_id)

    def _robot_facing_tomato_stem_axis(self, tomato_pos: np.ndarray) -> np.ndarray:
        tomato_xyz = np.array(tomato_pos, dtype=float)
        robot_direction_xy = -tomato_xyz[:2]
        norm = float(np.linalg.norm(robot_direction_xy))
        if norm < 1e-6:
            robot_direction_xy = np.array([-1.0, 0.0], dtype=float)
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
        stem_axis /= np.linalg.norm(stem_axis)
        return stem_axis

    def _point_on_segment_at_z(self, start: np.ndarray, end: np.ndarray, z_value: float) -> np.ndarray:
        start_xyz = np.array(start, dtype=float)
        end_xyz = np.array(end, dtype=float)
        z_delta = float(end_xyz[2] - start_xyz[2])
        if abs(z_delta) < 1e-6:
            return (start_xyz + end_xyz) * 0.5
        t = float(np.clip((z_value - start_xyz[2]) / z_delta, 0.0, 1.0))
        return (1.0 - t) * start_xyz + t * end_xyz

    def _branch_start_for_down_angle(
        self,
        main_start: np.ndarray,
        main_end: np.ndarray,
        tomato_pos: np.ndarray,
        down_angle_deg: float,
    ) -> np.ndarray:
        start_xyz = np.array(main_start, dtype=float)
        end_xyz = np.array(main_end, dtype=float)
        tomato_xyz = np.array(tomato_pos, dtype=float)
        z_min = float(min(start_xyz[2], end_xyz[2]))
        z_max = float(max(start_xyz[2], end_xyz[2]))
        slope = math.tan(math.radians(float(down_angle_deg)))

        def residual(z_value: float) -> float:
            point = self._point_on_segment_at_z(start_xyz, end_xyz, z_value)
            horizontal_distance = float(np.linalg.norm(point[:2] - tomato_xyz[:2]))
            return float(point[2] - tomato_xyz[2] - horizontal_distance * slope)

        low = max(z_min, float(tomato_xyz[2]))
        high = z_max
        if residual(low) >= 0.0:
            return self._point_on_segment_at_z(start_xyz, end_xyz, low)
        if residual(high) <= 0.0:
            return self._point_on_segment_at_z(start_xyz, end_xyz, high)

        for _ in range(32):
            mid = (low + high) * 0.5
            if residual(mid) < 0.0:
                low = mid
            else:
                high = mid
        return self._point_on_segment_at_z(start_xyz, end_xyz, (low + high) * 0.5)

    def _create_object(self, object_pos: tuple[float, float, float], object_radius: float) -> int:
        if self.tomato_layout == "mesh":
            return self._create_mesh_tomato_cluster(object_pos, object_radius)
        if self.tomato_layout == "old":
            return self._create_old_tomato_cluster(object_pos, object_radius)
        if self.tomato_layout == "new":
            return self._create_new_tomato_cluster(object_pos, object_radius)
        raise ValueError(f"Unknown tomato layout '{self.tomato_layout}'. Use 'mesh', 'new', or 'old'.")

    def _create_mesh_tomato_cluster(self, target_pos: tuple[float, float, float], object_radius: float) -> int:
        mesh_obj = DEFAULT_TOMATO_MESH_DIR / "base.obj"
        mesh_texture = DEFAULT_TOMATO_MESH_DIR / "texture_diffuse.png"
        if not mesh_obj.exists():
            raise FileNotFoundError(f"Tomato mesh OBJ was not found: {mesh_obj}")

        target_xyz = np.array(target_pos, dtype=float)
        self.target_vine_top_z = float(target_xyz[2] + object_radius * 5.5)
        mesh_height_units = 1.777372
        mesh_scale = object_radius * 11.0 / mesh_height_units
        mesh_orientation = p.getQuaternionFromEuler([math.pi / 2.0, 0.0, 0.0])
        target_local = np.array([-0.123, 0.840, 0.064], dtype=float)
        target_offset_world, _ = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            mesh_orientation,
            (target_local * mesh_scale).tolist(),
            [0.0, 0.0, 0.0, 1.0],
        )
        mesh_position = target_xyz - np.array(target_offset_world, dtype=float)
        visual = p.createVisualShape(
            p.GEOM_MESH,
            fileName=str(mesh_obj),
            meshScale=[mesh_scale, mesh_scale, mesh_scale],
        )
        mesh_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=visual,
            basePosition=mesh_position.tolist(),
            baseOrientation=mesh_orientation,
        )
        if mesh_texture.exists():
            texture_id = p.loadTexture(str(mesh_texture))
            p.changeVisualShape(mesh_id, -1, textureUniqueId=texture_id)
        self.vine_part_ids.append(mesh_id)
        self.tomato_part_ids.append(mesh_id)

        stem_axis = np.array([0.0, 0.58, 0.82], dtype=float)
        stem_axis /= np.linalg.norm(stem_axis)
        self.target_stem_axis_world = stem_axis
        collision = p.createCollisionShape(p.GEOM_SPHERE, radius=object_radius)
        tomato_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=-1,
            basePosition=target_pos,
            baseOrientation=self._tomato_orientation_from_stem_axis(stem_axis),
        )
        self.tomato_ids.append(tomato_id)
        self.tomato_part_ids_by_body[tomato_id] = [mesh_id]
        self.tomato_stem_axis_by_body[tomato_id] = stem_axis.copy()
        return tomato_id

    def _create_new_tomato_cluster(self, target_pos: tuple[float, float, float], object_radius: float) -> int:
        target_xyz = np.array(target_pos, dtype=float)
        branch_down_angle_deg = 45.0
        main_start = target_xyz + np.array([-object_radius * 0.75, object_radius * 1.35, -object_radius * 6.00])
        main_end = target_xyz + np.array([-object_radius * 0.35, object_radius * 1.15, object_radius * 6.80])
        self.target_vine_top_z = float(max(main_start[2], main_end[2]))
        main_stem_id = self._create_cylinder_between(
            main_start,
            main_end,
            radius=object_radius * 0.15,
            color=[0.24, 0.40, 0.18, 1.0],
            collision_enabled=True,
        )
        if main_stem_id >= 0:
            self.vine_part_ids.append(main_stem_id)
            self.protected_stem_ids.add(main_stem_id)

        target_id = -1
        tomato_specs = [
            {
                "offset": [0.20, -0.35, 5.35],
                "stem_segment_len": 1.20,
                "target": False,
            },
            {
                "offset": [0.45, 2.85, 4.25],
                "stem_segment_len": 1.30,
                "target": False,
            },
            {
                "offset": [-0.15, -0.60, 2.95],
                "stem_segment_len": 1.20,
                "target": False,
            },
            {
                "offset": [0.25, 2.55, 1.60],
                "stem_segment_len": 1.35,
                "target": False,
            },
            {
                "offset": [0.0, 0.0, 0.0],
                "stem_segment_len": 1.35,
                "target": True,
            },
            {
                "offset": [0.55, 2.80, -1.35],
                "stem_segment_len": 1.30,
                "target": False,
            },
            {
                "offset": [-0.30, -0.45, -2.80],
                "stem_segment_len": 1.15,
                "target": False,
            },
            {
                "offset": [0.25, 1.75, -4.70],
                "stem_segment_len": 1.10,
                "target": False,
            },
        ]
        for spec in tomato_specs:
            is_target = bool(spec["target"])

            tomato_pos = target_xyz + np.array(spec["offset"], dtype=float) * object_radius
            if is_target:
                tomato_pos = target_xyz.copy()

            branch_start = self._branch_start_for_down_angle(
                main_start,
                main_end,
                tomato_pos,
                branch_down_angle_deg,
            )
            z_spin_offset_rad = (
                self.left_tomato_z_spin_offset_rad
                if self._is_left_of_vine_from_robot(branch_start, tomato_pos)
                else 0.0
            )
            calyx_axis = self._robot_facing_tomato_stem_axis(tomato_pos)
            calyx_tip_pos = tomato_pos + calyx_axis * (object_radius * 1.26 + DEFAULT_TOMATO_CALYX_EXTRA_LENGTH)
            branch_vector = calyx_tip_pos - branch_start
            branch_distance = float(np.linalg.norm(branch_vector))
            branch_direction = branch_vector / branch_distance
            available_stem_length = max(float(np.linalg.norm(branch_start - calyx_tip_pos)), 0.0)
            straight_stem_length = min(
                object_radius * float(spec["stem_segment_len"]),
                available_stem_length * 0.65,
            )
            branch_elbow = calyx_tip_pos - branch_direction * straight_stem_length
            for segment_start, segment_end in ((branch_start, branch_elbow), (branch_elbow, calyx_tip_pos)):
                branch_id = self._create_cylinder_between(
                    segment_start,
                    segment_end,
                    radius=object_radius * 0.060,
                    color=[0.25, 0.42, 0.20, 1.0],
                )
                if branch_id >= 0:
                    self.vine_part_ids.append(branch_id)

            tomato_id = self._create_single_tomato(
                tuple(float(v) for v in tomato_pos),
                object_radius,
                collision_enabled=True,
                track_for_grasp=is_target,
                stem_axis_world=calyx_axis,
                z_spin_offset_rad=z_spin_offset_rad,
            )
            self.tomato_branch_anchor_by_body[tomato_id] = branch_start.copy()
            if is_target:
                target_id = tomato_id
                self.target_branch_anchor_world = branch_start.copy()

        if target_id < 0:
            raise RuntimeError("Failed to create the target tomato in the new cluster.")
        return target_id

    def _create_old_tomato_cluster(self, target_pos: tuple[float, float, float], object_radius: float) -> int:
        target_xyz = np.array(target_pos, dtype=float)
        lateral_offset = object_radius * 3.15
        row_gap = object_radius * 2.15
        vine_xyz = np.array(
            [
                target_xyz[0],
                target_xyz[1] + lateral_offset,
                target_xyz[2],
            ],
            dtype=float,
        )
        rows = [
            (target_xyz[2] + row_gap * 2.65, -1.0, -0.012),
            (target_xyz[2] + row_gap * 2.15, 1.0, 0.010),
            (target_xyz[2] + row_gap * 1.25, -1.0, 0.006),
            (target_xyz[2] + row_gap * 0.75, 1.0, -0.010),
            (target_xyz[2], -1.0, 0.0),
            (target_xyz[2] - row_gap * 0.55, 1.0, 0.010),
            (target_xyz[2] - row_gap * 1.45, -1.0, -0.006),
            (target_xyz[2] - row_gap * 1.95, 1.0, 0.008),
        ]
        z_values = [row[0] for row in rows]
        main_start = [vine_xyz[0], vine_xyz[1], min(z_values) - object_radius * 1.4]
        main_end = [vine_xyz[0], vine_xyz[1], max(z_values) + object_radius * 2.8]
        self.target_vine_top_z = float(max(main_start[2], main_end[2]))
        main_stem_id = self._create_cylinder_between(
            main_start,
            main_end,
            radius=object_radius * 0.16,
            color=[0.16, 0.62, 0.08, 1.0],
            collision_enabled=True,
        )
        if main_stem_id >= 0:
            self.vine_part_ids.append(main_stem_id)
            self.protected_stem_ids.add(main_stem_id)

        target_id = -1
        for row_index, (z, side, x_offset) in enumerate(rows):
            tomato_pos = np.array(
                [
                    target_xyz[0] + x_offset,
                    vine_xyz[1] + side * lateral_offset,
                    z,
                ],
                dtype=float,
            )
            is_target = row_index == 4
            if is_target:
                tomato_pos = target_xyz

            branch_start = np.array(
                [
                    vine_xyz[0],
                    vine_xyz[1],
                    tomato_pos[2] + object_radius * 1.45,
                ],
                dtype=float,
            )
            branch_end = tomato_pos + np.array([0.0, -side * object_radius * 0.32, object_radius * 1.05])
            branch_id = self._create_cylinder_between(
                branch_start,
                branch_end,
                radius=object_radius * 0.065,
                color=[0.13, 0.58, 0.06, 1.0],
            )
            if branch_id >= 0:
                self.vine_part_ids.append(branch_id)

            z_spin_offset_rad = (
                self.left_tomato_z_spin_offset_rad
                if self._is_left_of_vine_from_robot(branch_start, tomato_pos)
                else 0.0
            )
            tomato_id = self._create_single_tomato(
                tuple(float(v) for v in tomato_pos),
                object_radius,
                collision_enabled=True,
                track_for_grasp=is_target,
                z_spin_offset_rad=z_spin_offset_rad,
            )
            self.tomato_branch_anchor_by_body[tomato_id] = branch_start.copy()
            if is_target:
                target_id = tomato_id
                self.target_branch_anchor_world = branch_start.copy()

        if target_id < 0:
            raise RuntimeError("Failed to create the target tomato in the cluster.")
        return target_id

    def _create_single_tomato(
        self,
        object_pos: tuple[float, float, float],
        object_radius: float,
        collision_enabled: bool,
        track_for_grasp: bool,
        stem_axis_world: Iterable[float] | None = None,
        z_spin_offset_rad: float = 0.0,
    ) -> int:
        stem_axis = np.array(tuple(stem_axis_world) if stem_axis_world is not None else (0.0, 0.0, 1.0), dtype=float)
        stem_axis /= np.linalg.norm(stem_axis)
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=object_radius,
            rgbaColor=[0.92, 0.05, 0.035, 1.0],
        )
        collision = p.createCollisionShape(p.GEOM_SPHERE, radius=object_radius) if collision_enabled else -1
        tomato_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=object_pos,
            baseOrientation=self._tomato_orientation_from_stem_axis(stem_axis, z_spin_offset_rad),
        )
        self.tomato_ids.append(tomato_id)
        part_ids = self._create_tomato_stem(
            object_pos,
            object_radius,
            track_for_grasp=track_for_grasp,
            stem_axis_world=stem_axis,
            z_spin_offset_rad=z_spin_offset_rad,
        )
        self.tomato_part_ids_by_body[tomato_id] = part_ids
        self.tomato_stem_axis_by_body[tomato_id] = stem_axis.copy()
        if track_for_grasp:
            self.target_stem_axis_world = stem_axis
        return tomato_id

    def _create_tomato_stem(
        self,
        object_pos: tuple[float, float, float],
        object_radius: float,
        track_for_grasp: bool = True,
        stem_axis_world: Iterable[float] = (0.0, 0.0, 1.0),
        z_spin_offset_rad: float = 0.0,
    ) -> list[int]:
        object_xyz = np.array(object_pos, dtype=float)
        stem_axis = np.array(tuple(stem_axis_world), dtype=float)
        stem_axis /= np.linalg.norm(stem_axis)
        part_ids: list[int] = []
        stem_len = object_radius * 0.26 + DEFAULT_TOMATO_CALYX_EXTRA_LENGTH
        stem_radius = object_radius * 0.11
        leaf_count = 6
        leaf_len = object_radius * 0.72
        leaf_width = object_radius * 0.20
        leaf_thickness = object_radius * 0.08

        stem_visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=stem_radius,
            length=stem_len,
            rgbaColor=[0.02, 0.66, 0.12, 1.0],
        )
        stem_pos = object_xyz + stem_axis * (object_radius + stem_len * 0.5)
        stem_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=stem_visual,
            basePosition=stem_pos.tolist(),
            baseOrientation=self._orientation_from_z_axis(stem_axis),
        )
        p.changeVisualShape(stem_id, -1, rgbaColor=[0.02, 0.66, 0.12, 1.0])
        part_ids.append(stem_id)
        if track_for_grasp:
            self.tomato_part_ids.append(stem_id)

        leaf_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[leaf_len * 0.5, leaf_width * 0.5, leaf_thickness * 0.5],
            rgbaColor=[0.00, 0.52, 0.08, 1.0],
        )
        basis_x, basis_y, _ = self._tomato_frame_axes_from_stem_axis(stem_axis, z_spin_offset_rad)
        calyx_center = object_xyz + stem_axis * (object_radius * 1.04)
        for i in range(leaf_count):
            angle = 2.0 * math.pi * i / leaf_count
            radial = math.cos(angle) * basis_x + math.sin(angle) * basis_y
            leaf_pos = calyx_center + radial * (object_radius * 0.24)
            leaf_y = np.cross(stem_axis, radial)
            leaf_y /= np.linalg.norm(leaf_y)
            leaf_z = np.cross(radial, leaf_y)
            leaf_orn = self._quaternion_from_rotation_matrix(np.column_stack((radial, leaf_y, leaf_z)))
            leaf_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=leaf_visual,
                basePosition=leaf_pos.tolist(),
                baseOrientation=leaf_orn,
            )
            p.changeVisualShape(leaf_id, -1, rgbaColor=[0.00, 0.52, 0.08, 1.0])
            part_ids.append(leaf_id)
            if track_for_grasp:
                self.tomato_part_ids.append(leaf_id)
        return part_ids

    def _add_tomato_tfs(self, object_radius: float) -> None:
        if not self.gui:
            return

        tomato_ids = list(dict.fromkeys(self.tomato_ids))
        if self.object_id >= 0 and self.object_id not in tomato_ids:
            tomato_ids.append(self.object_id)

        for tomato_index, tomato_id in enumerate(tomato_ids):
            is_target = tomato_id == self.object_id
            label = "target_tomato_tf" if is_target else f"tomato_{tomato_index}_tf"
            self._add_tomato_tf(
                tomato_id=tomato_id,
                object_radius=object_radius,
                tf_label=label,
                is_target=is_target,
            )

    def _add_tomato_tf(
        self,
        tomato_id: int,
        object_radius: float,
        tf_label: str,
        is_target: bool,
    ) -> None:
        origin = np.zeros(3, dtype=float)
        axis_len = object_radius * (2.3 if is_target else 1.55)
        line_width = 4.0 if is_target else 2.0
        text_size = 1.0 if is_target else 0.65
        axes = [
            (np.array([axis_len, 0.0, 0.0]), [1.0, 0.0, 0.0], "X"),
            (np.array([0.0, axis_len, 0.0]), [0.0, 0.8, 0.0], "Y"),
            (np.array([0.0, 0.0, axis_len]), [0.0, 0.25, 1.0], "Z"),
        ]
        for direction, color, axis_label in axes:
            end = origin + direction
            p.addUserDebugLine(
                origin.tolist(),
                end.tolist(),
                color,
                lineWidth=line_width,
                lifeTime=0,
                parentObjectUniqueId=tomato_id,
                parentLinkIndex=-1,
            )
            if is_target:
                p.addUserDebugText(
                    axis_label,
                    (end + direction * 0.08).tolist(),
                    textColorRGB=color,
                    textSize=1.1,
                    lifeTime=0,
                    parentObjectUniqueId=tomato_id,
                    parentLinkIndex=-1,
                )

        if is_target:
            self._add_tomato_positive_x_surface_ring(tomato_id, object_radius)

        z_label_pos = (origin + np.array([0.0, 0.0, axis_len * 1.35])).tolist()
        p.addUserDebugText(
            f"{tf_label}: +Z calyx",
            z_label_pos,
            textColorRGB=[0.0, 0.25, 1.0],
            textSize=text_size,
            lifeTime=0,
            parentObjectUniqueId=tomato_id,
            parentLinkIndex=-1,
        )

    def _add_tomato_positive_x_surface_ring(self, tomato_id: int, object_radius: float) -> None:
        ring_center = np.array([object_radius * 1.018, 0.0, 0.0], dtype=float)
        ring_radius = object_radius * 0.18
        segment_count = 40
        points = []
        for index in range(segment_count + 1):
            angle = 2.0 * math.pi * index / segment_count
            points.append(
                ring_center
                + ring_radius
                * np.array([0.0, math.cos(angle), math.sin(angle)], dtype=float)
            )

        for start, end in zip(points, points[1:]):
            p.addUserDebugLine(
                start.tolist(),
                end.tolist(),
                [0.42, 0.02, 0.95],
                lineWidth=4.0,
                lifeTime=0,
                parentObjectUniqueId=tomato_id,
                parentLinkIndex=-1,
            )

    def _add_target_marker(self, target_position: np.ndarray) -> None:
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.018,
            rgbaColor=[0.1, 0.7, 1.0, 0.55],
        )
        p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=visual,
            basePosition=target_position.tolist(),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyBullet UR5 tomato grasp test.")
    parser.add_argument("--gui", action="store_true", help="Open the PyBullet GUI.")
    parser.add_argument(
        "--playback-slowdown",
        type=float,
        default=1.0,
        help="GUI playback slowdown multiplier. Use 3-8 to inspect motion more slowly.",
    )
    parser.add_argument("--robot-urdf", type=Path, default=DEFAULT_ROBOT_URDF)
    parser.add_argument("--ee-link", default="tool0")
    parser.add_argument("--object-pos", type=float, nargs=3, default=list(DEFAULT_OBJECT_POS))
    parser.add_argument("--object-radius", type=float, default=DEFAULT_OBJECT_RADIUS)
    parser.add_argument(
        "--tomato-layout",
        choices=["mesh", "new", "old"],
        default="new",
        help="Tomato vine layout. 'new' is the procedural cluster; 'mesh' is only for visual reference/debug.",
    )
    parser.add_argument(
        "--tomato-z-spin-deg",
        type=float,
        default=DEFAULT_TOMATO_Z_SPIN_DEG,
        help="Spin tomato local X/Y axes around the tomato +Z calyx axis in degrees.",
    )
    parser.add_argument(
        "--left-tomato-z-spin-offset-deg",
        type=float,
        default=DEFAULT_LEFT_TOMATO_Z_SPIN_OFFSET_DEG,
        help="Additional +Z spin for tomatoes placed on the vine's robot-left side.",
    )
    parser.add_argument(
        "--only-right-second-tomato",
        action="store_true",
        help="Hide all tomatoes except the second robot-right tomato from the top.",
    )
    parser.add_argument("--clearance", type=float, default=0.05)
    parser.add_argument(
        "--tool-length",
        type=float,
        default=0.15,
        help="Stick length attached to tool0 in meters.",
    )
    parser.add_argument("--tool-radius", type=float, default=0.006, help="Stick radius in meters.")
    parser.add_argument(
        "--tool-tilt-x-deg",
        type=float,
        default=DEFAULT_TOOL_TILT_X_DEG,
        help="Tool/gripper mount tilt around tool0 local X axis in degrees.",
    )
    parser.add_argument(
        "--tool-tilt-y-deg",
        type=float,
        default=DEFAULT_TOOL_TILT_Y_DEG,
        help="Stick/gripper mount tilt around tool0 local Y axis in degrees.",
    )
    parser.add_argument(
        "--gripper-x-roll-deg",
        type=float,
        default=DEFAULT_GRIPPER_X_ROLL_DEG,
        help="Fixed roll of the gripper body around its local X axis in degrees.",
    )
    parser.add_argument(
        "--gripper-z-rot-deg",
        type=float,
        default=math.degrees(DEFAULT_START_GRIPPER_Z_ROTATION),
        help="Initial gripper rotation around the gripper local Z axis.",
    )
    parser.add_argument(
        "--animate-gripper",
        action="store_true",
        help="Repeat gripper rotation between -90 and +90 degrees around the gripper local Z axis.",
    )
    parser.add_argument(
        "--gripper-anim-period",
        type=float,
        default=2.0,
        help="Seconds for one full -90 to +90 to -90 gripper rotation cycle.",
    )
    parser.add_argument(
        "--approach-roll-deg",
        type=float,
        default=90.0,
        help="Roll angle around tool0 +X while keeping the tool pointed at the object.",
    )
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--sim-steps-per-waypoint", type=int, default=8)
    parser.add_argument("--target-tolerance", type=float, default=0.025)
    parser.add_argument(
        "--lock-orientation",
        action="store_true",
        help="Keep the initial end-effector orientation while approaching in --approach-only mode.",
    )
    parser.add_argument(
        "--approach-only",
        action="store_true",
        help="Run the old tool-tip approach test instead of moving grasp_tf onto the tomato.",
    )
    parser.add_argument(
        "--auto-grasp",
        action="store_true",
        help="Move the robot after reset so grasp_tf reaches the target tomato.",
    )
    parser.add_argument(
        "--teach-grasp",
        action="store_true",
        help="Open GUI sliders for teaching the grasp target and approach route.",
    )
    parser.add_argument(
        "--teach-save-path",
        type=Path,
        default=ROOT / "taught_grasps.json",
        help="JSON file where --teach-grasp saves poses when S is pressed.",
    )
    parser.add_argument(
        "--use-moveit-grasp",
        action="store_true",
        help="Start from a pose saved by the RViz/MoveIt /save_taught_grasp service.",
    )
    parser.add_argument(
        "--approach-moveit-grasp",
        action="store_true",
        help="Harvest every visible tomato using the saved RViz/MoveIt taught grasp as the reference pose.",
    )
    parser.add_argument(
        "--joint-search-grasp",
        action="store_true",
        help="Search a grasp pose directly in joint space without calling PyBullet IK.",
    )
    parser.add_argument("--joint-search-iterations", type=int, default=6)
    parser.add_argument("--joint-search-samples", type=int, default=250)
    parser.add_argument("--joint-search-elite", type=int, default=24)
    parser.add_argument("--joint-search-seed", type=int, default=7)
    parser.add_argument("--joint-search-refine-evals", type=int, default=600)
    parser.add_argument(
        "--rrt-grasp",
        action="store_true",
        help="Plan an obstacle-checked joint-space path to a tomato grasp candidate with RRT-Connect.",
    )
    parser.add_argument("--rrt-iterations", type=int, default=2500)
    parser.add_argument("--rrt-step-size", type=float, default=0.35)
    parser.add_argument("--rrt-edge-resolution", type=float, default=0.06)
    parser.add_argument("--rrt-goal-sample-rate", type=float, default=0.20)
    parser.add_argument("--rrt-goal-candidates", type=int, default=8)
    parser.add_argument(
        "--rrt-ik-solutions-per-goal",
        type=int,
        default=12,
        help="Number of IK rest-pose seeds to try for each gripper goal pose candidate.",
    )
    parser.add_argument("--rrt-simplify-iterations", type=int, default=80)
    parser.add_argument("--rrt-seed", type=int, default=7)
    parser.add_argument("--rrt-target-side", choices=["left", "right"], default="right")
    parser.add_argument("--rrt-target-rank", type=int, default=2)
    parser.add_argument(
        "--moveit-grasp-path",
        type=Path,
        default=DEFAULT_MOVEIT_TAUGHT_GRASP,
        help="JSON file written by the MoveIt taught grasp saver.",
    )
    parser.add_argument(
        "--moveit-grasp-index",
        type=int,
        default=-1,
        help="Index of the taught grasp record to load; -1 means the latest record.",
    )
    parser.add_argument(
        "--manual-gripper-rotation",
        action="store_true",
        help="Use --gripper-z-rot-deg or the GUI slider instead of auto-aligning the blue finger to the tomato stem.",
    )
    parser.add_argument(
        "--disable-tool-robot-collision-check",
        action="store_true",
        help="Do not fail motions when the added tool/gripper penetrates robot links.",
    )
    parser.add_argument(
        "--tool-robot-collision-threshold",
        type=float,
        default=-0.002,
        help="Penetration depth threshold in meters for tool/gripper vs robot collision failure.",
    )
    parser.add_argument(
        "--disable-ground-collision-check",
        action="store_true",
        help="Do not fail motions when robot, tool, or gripper penetrates the ground plane.",
    )
    parser.add_argument(
        "--ground-collision-threshold",
        type=float,
        default=-0.002,
        help="Ground penetration depth threshold in meters for motion failure.",
    )
    parser.add_argument(
        "--disable-crop-collision-check",
        action="store_true",
        help="Do not fail motions when robot, tool, or gripper touches unharvested non-target tomatoes or the main vine.",
    )
    parser.add_argument(
        "--crop-collision-threshold",
        type=float,
        default=-0.001,
        help="Penetration depth threshold in meters for protected crop collision failure.",
    )
    parser.add_argument(
        "--carry-demo",
        action="store_true",
        help="After a successful grasp, move the end effector a little so the attached tomato follows.",
    )
    parser.add_argument(
        "--carry-delta",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.10],
        help="End-effector delta used by --carry-demo.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.teach_grasp and not args.gui:
        raise SystemExit("--teach-grasp requires --gui so the teaching sliders can be shown.")
    if sum(
        bool(flag)
        for flag in (
            args.use_moveit_grasp,
            args.approach_moveit_grasp,
            args.joint_search_grasp,
            args.rrt_grasp,
        )
    ) > 1:
        raise SystemExit(
            "Use only one of --use-moveit-grasp, --approach-moveit-grasp, --joint-search-grasp, or --rrt-grasp."
        )

    initial_joint_pose: Mapping[str, float] | None = None
    moveit_target_joint_pose: Mapping[str, float] | None = None
    moveit_target_gripper_z_rotation: float | None = None
    loaded_moveit_grasp: dict[str, object] | None = None
    gripper_z_rotation = math.radians(args.gripper_z_rot_deg)
    if args.use_moveit_grasp or args.approach_moveit_grasp:
        moveit_target_joint_pose, moveit_target_gripper_z_rotation, loaded_moveit_grasp = load_moveit_taught_grasp(
            args.moveit_grasp_path,
            args.moveit_grasp_index,
        )
        if args.use_moveit_grasp:
            initial_joint_pose = moveit_target_joint_pose
            gripper_z_rotation = moveit_target_gripper_z_rotation

    env = URApproachEnv(
        robot_urdf=args.robot_urdf,
        ee_link_name=args.ee_link,
        gui=args.gui,
        playback_slowdown=args.playback_slowdown,
        tool_length=args.tool_length,
        tool_radius=args.tool_radius,
        tool_tilt_x_deg=args.tool_tilt_x_deg,
        tool_tilt_y_deg=args.tool_tilt_y_deg,
        gripper_x_roll_deg=args.gripper_x_roll_deg,
        gripper_z_rotation=gripper_z_rotation,
        animate_gripper=args.animate_gripper,
        gripper_anim_period=args.gripper_anim_period,
        align_blue_to_stem=not args.manual_gripper_rotation,
        tomato_layout=args.tomato_layout,
        tomato_z_spin_deg=args.tomato_z_spin_deg,
        left_tomato_z_spin_offset_deg=args.left_tomato_z_spin_offset_deg,
        focus_tomato_side="right" if args.only_right_second_tomato or args.joint_search_grasp else None,
        focus_tomato_rank=2 if args.only_right_second_tomato or args.joint_search_grasp else 0,
        tool_robot_collision_check=not args.disable_tool_robot_collision_check,
        tool_robot_collision_distance_threshold=args.tool_robot_collision_threshold,
        ground_collision_check=not args.disable_ground_collision_check,
        ground_collision_distance_threshold=args.ground_collision_threshold,
        crop_collision_check=not args.disable_crop_collision_check,
        crop_collision_distance_threshold=args.crop_collision_threshold,
    )
    try:
        env.connect()
        env.reset(args.object_pos, args.object_radius, initial_joint_pose=initial_joint_pose)
        moveit_start_joint_pose = env.current_arm_joint_pose() if args.approach_moveit_grasp else None
        saved_grasp_xyz: np.ndarray | None = None
        saved_grasp_orn: tuple[float, float, float, float] | None = None
        if loaded_moveit_grasp is not None:
            print(f"loaded_moveit_grasp_path: {Path(args.moveit_grasp_path).expanduser().resolve()}")
            print(f"loaded_moveit_grasp_index: {args.moveit_grasp_index}")
            saved_pose = loaded_moveit_grasp.get("ee_pose")
            if isinstance(saved_pose, Mapping):
                saved_position = saved_pose.get("position")
                if isinstance(saved_position, Mapping):
                    saved_grasp_xyz = np.array(
                        [
                            _number_from_mapping(saved_position, "x", "ee_pose.position"),
                            _number_from_mapping(saved_position, "y", "ee_pose.position"),
                            _number_from_mapping(saved_position, "z", "ee_pose.position"),
                        ],
                        dtype=float,
                    )
                    saved_grasp_xyz, saved_grasp_offset = relocate_saved_grasp_position(
                        saved_grasp_xyz,
                        args.object_pos,
                        loaded_moveit_grasp,
                    )
                    print(f"relocated_moveit_grasp_offset_m: {np.round(saved_grasp_offset, 4).tolist()}")
                    current_grasp_xyz, _ = env._gripper_grasp_pose()
                    initial_moveit_position_error = np.linalg.norm(np.array(current_grasp_xyz) - saved_grasp_xyz)
                    print(f"initial_moveit_grasp_position_error_m: {initial_moveit_position_error:.4f}")
                saved_orientation = saved_pose.get("orientation_xyzw")
                if isinstance(saved_orientation, Mapping):
                    saved_grasp_orn = (
                        _number_from_mapping(saved_orientation, "x", "ee_pose.orientation_xyzw"),
                        _number_from_mapping(saved_orientation, "y", "ee_pose.orientation_xyzw"),
                        _number_from_mapping(saved_orientation, "z", "ee_pose.orientation_xyzw"),
                        _number_from_mapping(saved_orientation, "w", "ee_pose.orientation_xyzw"),
                    )
        if args.teach_grasp:
            print(f"tomato_layout: {args.tomato_layout}")
            print("motion_mode: teach_grasp")
            try:
                env.run_teach_grasp(
                    object_pos=args.object_pos,
                    object_radius=args.object_radius,
                    save_path=args.teach_save_path,
                )
            except KeyboardInterrupt:
                print("teach_grasp_stopped")
            return

        should_grasp = args.auto_grasp or (args.carry_demo and not args.approach_only)
        if args.rrt_grasp:
            motion_mode = "rrt_connect_grasp"
            if not args.only_right_second_tomato:
                target_tomato_id = env.set_active_tomato_by_side_rank(args.rrt_target_side, args.rrt_target_rank)
                target_pos, _ = p.getBasePositionAndOrientation(target_tomato_id)
                print(
                    "rrt_target: "
                    f"side={args.rrt_target_side} "
                    f"rank={args.rrt_target_rank} "
                    f"tomato_id={target_tomato_id} "
                    f"position={np.round(np.array(target_pos), 4).tolist()}"
                )
            result = env.plan_fingertip_contact_grasp_with_rrt(
                object_radius=args.object_radius,
                target_tolerance=args.target_tolerance,
                max_iterations=args.rrt_iterations,
                step_size=args.rrt_step_size,
                edge_resolution=args.rrt_edge_resolution,
                goal_sample_rate=args.rrt_goal_sample_rate,
                goal_candidates=args.rrt_goal_candidates,
                ik_solutions_per_goal=args.rrt_ik_solutions_per_goal,
                simplify_iterations=args.rrt_simplify_iterations,
                seed=args.rrt_seed,
                execute_best=True,
                steps=args.steps,
                sim_steps_per_waypoint=args.sim_steps_per_waypoint,
            )
            best_attempt = result.get("best_attempt")
            best_candidate = result.get("best_candidate")
            print(f"rrt_candidate_count: {result['candidate_count']}")
            if isinstance(best_attempt, Mapping):
                plan = best_attempt.get("plan", {})
                if isinstance(plan, Mapping):
                    last_collision = plan.get("last_collision")
                    collision_type = "none"
                    collision_body = "none"
                    collision_obstacle = "none"
                    collision_distance = float("nan")
                    if isinstance(last_collision, Mapping):
                        collision_type = str(last_collision.get("collision_type", "unknown"))
                        collision_body = str(last_collision.get("body_link", last_collision.get("tool_link", "unknown")))
                        collision_obstacle = str(
                            last_collision.get("obstacle_link", last_collision.get("robot_link", "unknown"))
                        )
                        collision_distance = float(last_collision.get("distance_m", float("nan")))
                    print(
                        "rrt_plan: "
                        f"success={plan.get('success')} "
                        f"reason={plan.get('reason')} "
                        f"candidate_index={best_attempt.get('candidate_index')} "
                        f"ik_solution_index={best_attempt.get('ik_solution_index')} "
                        f"ik_seed_index={best_attempt.get('ik_seed_index')} "
                        f"iterations={plan.get('iterations')} "
                        f"nodes={plan.get('nodes')} "
                        f"collision_checks={plan.get('collision_checks')} "
                        f"path_waypoints={plan.get('path_waypoints', 0)} "
                        f"last_collision_type={collision_type} "
                        f"last_collision_body={collision_body} "
                        f"last_collision_obstacle={collision_obstacle} "
                        f"last_collision_distance_m={collision_distance:.4f}"
                    )
            best_goal_solution = result.get("best_goal_solution")
            if isinstance(best_goal_solution, Mapping):
                goal_eval = best_goal_solution.get("evaluation", {})
                if isinstance(goal_eval, Mapping):
                    print(
                        "rrt_best_goal_solution: "
                        f"success={goal_eval['success']} "
                        f"collision={goal_eval['collision_detected']} "
                        f"score={float(goal_eval['score']):.4f} "
                        f"tool_tip_x_axis_offset_m={float(goal_eval['tool_tip_x_axis_offset_m']):.4f} "
                        f"tool_tip_above_center_m={float(goal_eval['tool_tip_above_center_m']):.4f} "
                        f"blue_calyx_sign={float(goal_eval['blue_finger_calyx_alignment']):.3f} "
                        f"blue_contact_error_m={float(goal_eval['blue_contact_error_m']):.4f} "
                        f"orange_contact_error_m={float(goal_eval['orange_contact_error_m']):.4f} "
                        f"max_contact_error_m={float(goal_eval['max_contact_error_m']):.4f}"
                    )
            if isinstance(best_candidate, Mapping):
                print(
                    "rrt_best_candidate: "
                    f"score={float(best_candidate['score']):.4f} "
                    f"candidate_collision={best_candidate['candidate_collision']} "
                    f"tool_tip_target_error_m={float(best_candidate['candidate_tool_tip_target_error_m']):.4f} "
                    f"tool_tip_x_axis_offset_m={float(best_candidate['candidate_tool_tip_x_axis_offset_m']):.4f} "
                    f"tool_tip_above_center_m={float(best_candidate['candidate_tool_tip_above_center_m']):.4f} "
                    f"blue_contact_error_m={float(best_candidate['candidate_blue_contact_error_m']):.4f} "
                    f"orange_contact_error_m={float(best_candidate['candidate_orange_contact_error_m']):.4f} "
                    f"max_contact_error_m={float(best_candidate['candidate_max_contact_error_m']):.4f} "
                    f"gripper_z_rot_deg={math.degrees(float(best_candidate['target_gripper_z_rotation'])):.1f}"
                )
            execution = result.get("execution")
            if isinstance(execution, Mapping):
                execution_collision = execution.get("collision")
                execution_collision_type = "none"
                if isinstance(execution_collision, Mapping):
                    execution_collision_type = str(execution_collision.get("collision_type", "unknown"))
                print(
                    "rrt_execution: "
                    f"executed={execution.get('executed')} "
                    f"reason={execution.get('reason')} "
                    f"collision={execution.get('collision_detected')} "
                    f"collision_type={execution_collision_type} "
                    f"segments_completed={execution.get('segments_completed')} "
                    f"replay_frames={execution.get('replay_frames')}"
                )
            final_evaluation = result.get("final_evaluation")
            if isinstance(final_evaluation, Mapping):
                print(
                    "rrt_final_evaluation: "
                    f"success={final_evaluation['success']} "
                    f"collision={final_evaluation['collision_detected']} "
                    f"score={float(final_evaluation['score']):.4f} "
                    f"tool_tip_x_axis_offset_m={float(final_evaluation['tool_tip_x_axis_offset_m']):.4f} "
                    f"tool_tip_above_center_m={float(final_evaluation['tool_tip_above_center_m']):.4f} "
                    f"blue_calyx_sign={float(final_evaluation['blue_finger_calyx_alignment']):.3f} "
                    f"blue_contact_error_m={float(final_evaluation['blue_contact_error_m']):.4f} "
                    f"orange_contact_error_m={float(final_evaluation['orange_contact_error_m']):.4f} "
                    f"max_contact_error_m={float(final_evaluation['max_contact_error_m']):.4f}"
                )
        elif args.joint_search_grasp:
            motion_mode = "joint_space_search_grasp"
            result = env.search_joint_space_grasp(
                object_radius=args.object_radius,
                iterations=args.joint_search_iterations,
                samples_per_iteration=args.joint_search_samples,
                elite_count=args.joint_search_elite,
                seed=args.joint_search_seed,
                local_refine_evals=args.joint_search_refine_evals,
                target_tolerance=args.target_tolerance,
                execute_best=True,
                steps=args.steps,
                sim_steps_per_waypoint=args.sim_steps_per_waypoint,
            )
            best = result["best"]
            print(f"joint_search_samples: {result['samples']}")
            if isinstance(best, Mapping):
                collision_detail = best.get("collision")
                collision_type = "none"
                collision_tool = "none"
                collision_obstacle = "none"
                collision_distance = float("nan")
                if isinstance(collision_detail, Mapping):
                    collision_type = str(collision_detail.get("collision_type", "unknown"))
                    collision_tool = str(collision_detail.get("body_link", collision_detail.get("tool_link", "unknown")))
                    collision_obstacle = str(collision_detail.get("obstacle_link", collision_detail.get("robot_link", "unknown")))
                    collision_distance = float(collision_detail.get("distance_m", float("nan")))
                print(
                    "joint_search_best: "
                    f"success={best['success']} "
                    f"score={float(best['score']):.4f} "
                    f"collision={best['collision_detected']} "
                    f"collision_type={collision_type} "
                    f"collision_tool={collision_tool} "
                    f"collision_obstacle={collision_obstacle} "
                    f"collision_distance_m={collision_distance:.4f} "
                    f"tool_tip_x_axis_offset_m={float(best['tool_tip_x_axis_offset_m']):.4f} "
                    f"tool_tip_above_center_m={float(best['tool_tip_above_center_m']):.4f} "
                    f"blue_calyx_sign={float(best['blue_finger_calyx_alignment']):.3f} "
                    f"blue_contact_error_m={float(best['blue_contact_error_m']):.4f} "
                    f"orange_contact_error_m={float(best['orange_contact_error_m']):.4f} "
                    f"max_contact_error_m={float(best['max_contact_error_m']):.4f} "
                    f"gripper_z_rot_deg={math.degrees(float(best['gripper_z_rotation'])):.1f}"
                )
            execution = result.get("execution")
            if isinstance(execution, Mapping):
                print(
                    "joint_search_execution: "
                    f"collision={execution['collision_detected']} "
                    f"max_joint_error_rad={float(execution['max_joint_error_rad']):.4f} "
                    f"gripper_z_error_rad={float(execution['gripper_z_error_rad']):.4f}"
                )
        elif args.approach_moveit_grasp:
            if moveit_target_joint_pose is None or moveit_target_gripper_z_rotation is None:
                raise RuntimeError("--approach-moveit-grasp requires a loaded MoveIt taught grasp.")
            if saved_grasp_xyz is None or saved_grasp_orn is None:
                raise RuntimeError("--approach-moveit-grasp requires saved ee_pose position and orientation.")
            if moveit_start_joint_pose is None:
                raise RuntimeError("--approach-moveit-grasp could not capture the start joint pose.")
            motion_mode = "moveit_grasp_approach"
            result = env.harvest_all_tomatoes_from_taught_grasp(
                saved_grasp_position=saved_grasp_xyz,
                saved_grasp_orientation=saved_grasp_orn,
                target_gripper_z_rotation=moveit_target_gripper_z_rotation,
                home_joint_pose=moveit_start_joint_pose,
                reference_joint_pose=moveit_target_joint_pose,
                object_radius=args.object_radius,
                steps=args.steps,
                sim_steps_per_waypoint=args.sim_steps_per_waypoint,
                target_tolerance=args.target_tolerance,
            )
            print(f"tomatoes_visible: {len(env.tomato_ids)}")
            print(f"tomato_count: {result['tomato_count']}")
            print(f"harvested_count: {result['harvested_count']}")
            for record in result["records"]:
                if not isinstance(record, Mapping):
                    continue
                collision_detail = record.get("motion_collision_detail")
                collision_tool = "none"
                collision_robot_link = "none"
                collision_distance = float("nan")
                collision_type = "none"
                if isinstance(collision_detail, Mapping):
                    collision_type = str(collision_detail.get("collision_type", "unknown"))
                    collision_tool = str(
                        collision_detail.get("body_link", collision_detail.get("tool_link", "unknown"))
                    )
                    collision_robot_link = str(
                        collision_detail.get("obstacle_link", collision_detail.get("robot_link", "unknown"))
                    )
                    collision_distance = float(collision_detail.get("distance_m", float("nan")))
                print(
                    "harvest_result: "
                    f"index={record['index']} "
                    f"approach_success={record['approach_success']} "
                    f"attached={record['tomato_attached']} "
                    f"detached={record['tomato_detached']} "
                    f"removed={record['tomato_removed_after_harvest']} "
                    f"placed_at_home={record['placed_at_base']} "
                    f"drop_zone={record['drop_zone']} "
                    f"drop_error_m={float(record['drop_error_m']):.4f} "
                    f"returned={record['returned_to_start']} "
                    f"refined={record['position_only_refined']} "
                    f"collision={record['motion_collision']} "
                    f"collision_type={collision_type} "
                    f"collision_phase={record['motion_collision_phase']} "
                    f"collision_tool={collision_tool} "
                    f"collision_robot_link={collision_robot_link} "
                    f"collision_distance_m={collision_distance:.4f} "
                    f"recovered_after_collision={record['recovered_after_collision']} "
                    f"candidate_collision={record['candidate_collision']} "
                    f"tool_tip_x_axis_offset_m={float(record['tool_tip_x_axis_offset_m']):.4f} "
                    f"tool_tip_above_center_m={float(record['tool_tip_above_center_m']):.4f} "
                    f"stem_side={record['stem_side']} "
                    f"harvest_rot_deg={float(record['harvest_rotation_delta_deg']):.1f} "
                    f"gripper_opening_m={float(record['tight_gripper_opening_m']):.4f} "
                    f"tool_tip_error_m={float(record['tool_tip_target_error_m']):.4f} "
                    f"finger_axis_calyx_alignment={float(record['finger_axis_calyx_alignment']):.3f} "
                    f"blue_calyx_sign={float(record['blue_finger_calyx_alignment']):.3f} "
                    f"blue_contact_error_m={float(record['blue_contact_error_m']):.4f} "
                    f"orange_contact_error_m={float(record['orange_contact_error_m']):.4f} "
                    f"error_m={float(record['final_grasp_error_m']):.4f}"
                )
        elif args.approach_only:
            motion_mode = "approach_only"
            result = env.approach_object(
                object_pos=args.object_pos,
                object_radius=args.object_radius,
                clearance=args.clearance,
                steps=args.steps,
                sim_steps_per_waypoint=args.sim_steps_per_waypoint,
                target_tolerance=args.target_tolerance,
                lock_orientation=args.lock_orientation,
                approach_roll=math.radians(args.approach_roll_deg),
            )
            print(f"reached: {result.reached}")
            print(f"final_target_error_m: {result.final_target_error:.4f}")
            print(f"final_surface_clearance_m: {result.final_surface_clearance:.4f}")
            print(f"min_surface_clearance_m: {result.min_surface_clearance:.4f}")
            print(f"ee_position: {np.round(result.ee_position, 4).tolist()}")
            print(f"tool_tip_position: {np.round(result.tool_tip_position, 4).tolist()}")
            print(f"object_position: {np.round(result.object_position, 4).tolist()}")
            if not args.lock_orientation:
                print(f"approach_roll_deg: {args.approach_roll_deg:.1f}")
        elif should_grasp:
            motion_mode = "auto_grasp"
            result = env.grasp_object(
                object_pos=args.object_pos,
                object_radius=args.object_radius,
                steps=args.steps,
                sim_steps_per_waypoint=args.sim_steps_per_waypoint,
                target_tolerance=args.target_tolerance,
                approach_roll=math.radians(args.approach_roll_deg),
            )
            print(f"grasped: {result.grasped}")
            print(f"final_grasp_error_m: {result.final_grasp_error:.4f}")
            print(f"grasp_position: {np.round(result.grasp_position, 4).tolist()}")
            print(f"grasp_target_position: {np.round(result.grasp_target_position, 4).tolist()}")
            print(f"ee_position: {np.round(result.ee_position, 4).tolist()}")
            print(f"tool_tip_position: {np.round(result.tool_tip_position, 4).tolist()}")
            print(f"object_position: {np.round(result.object_position, 4).tolist()}")
            print(f"approach_roll_deg: {args.approach_roll_deg:.1f}")
            if args.carry_demo and result.grasped:
                before_pos, _ = p.getBasePositionAndOrientation(env.object_id)
                env.carry_grasped_object(
                    delta_xyz=args.carry_delta,
                    sim_steps_per_waypoint=args.sim_steps_per_waypoint,
                )
                after_pos, _ = p.getBasePositionAndOrientation(env.object_id)
                print(f"carry_delta_m: {np.round(np.array(after_pos) - np.array(before_pos), 4).tolist()}")
        else:
            motion_mode = "idle"
            print("scene_ready: True")
            print(f"object_position: {np.round(np.array(args.object_pos), 4).tolist()}")
            print("robot_motion: idle")
        print(f"gripper_z_rot_deg: {math.degrees(env.gripper_z_rotation):.1f}")
        print(f"gripper_x_roll_deg: {env.gripper_x_roll_deg:.1f}")
        print(f"tool_tilt_y_deg: {env.tool_tilt_y_deg:.1f}")
        print(f"tomato_layout: {args.tomato_layout}")
        print(f"tomato_z_spin_deg: {env.tomato_z_spin_deg:.1f}")
        print(f"left_tomato_z_spin_offset_deg: {env.left_tomato_z_spin_offset_deg:.1f}")
        print(f"only_right_second_tomato: {args.only_right_second_tomato}")
        print(f"motion_mode: {motion_mode}")
        print(f"playback_slowdown: {env.playback_slowdown:.1f}")
        print(f"auto_grasp: {should_grasp}")
        print(f"align_blue_to_stem: {env.align_blue_to_stem and should_grasp and not args.animate_gripper}")
        print(f"animate_gripper: {args.animate_gripper}")
        print(f"tool_robot_collision_check: {env.tool_robot_collision_check_enabled}")
        print(f"tool_robot_collision_threshold_m: {env.tool_robot_collision_distance_threshold:.4f}")
        print(f"ground_collision_check: {env.ground_collision_check_enabled}")
        print(f"ground_collision_threshold_m: {env.ground_collision_distance_threshold:.4f}")
        print(f"crop_collision_check: {env.crop_collision_check_enabled}")
        print(f"crop_collision_threshold_m: {env.crop_collision_distance_threshold:.4f}")
        if args.gui:
            print("GUI is open. Press Ctrl+C in this terminal to exit.")
            while True:
                env._step_simulation()
                env._sleep_for_gui()
    finally:
        env.close()


if __name__ == "__main__":
    main()
