#!/usr/bin/env python3
"""Gymnasium wrapper for tuning the taught tomato harvest grasp.

The action does not directly command every UR joint.  It nudges the saved
MoveIt grasp pose and gripper Z joint, then lets the existing PyBullet
harvest routine evaluate the full motion with the same hard constraints used
by the visual demo.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - exercised only on missing optional deps.
    raise RuntimeError(
        "Gymnasium is required for the RL wrapper. Install dependencies with "
        "`python -m pip install -r requirements.txt`."
    ) from exc

from ur_approach_env import (
    DEFAULT_MOVEIT_TAUGHT_GRASP,
    DEFAULT_OBJECT_POS,
    DEFAULT_OBJECT_RADIUS,
    DEFAULT_ROBOT_URDF,
    DEFAULT_START_GRIPPER_Z_ROTATION,
    URApproachEnv,
    _number_from_mapping,
    load_moveit_taught_grasp,
    relocate_saved_grasp_position,
)


@dataclass(frozen=True)
class HarvestRewardWeights:
    harvested: float = 180.0
    approach_success: float = 20.0
    tomato_removed: float = 45.0
    returned_home: float = 35.0
    contact_error_m: float = 130.0
    tool_tip_x_axis_offset_m: float = 95.0
    tool_tip_below_center_m: float = 150.0
    blue_alignment_deficit: float = 45.0
    crop_collision: float = 220.0
    tool_robot_collision: float = 130.0
    ground_collision: float = 130.0
    candidate_collision: float = 25.0
    not_removed_after_attach: float = 90.0
    action_l2: float = 1.5


class TomatoHarvestGraspParamEnv(gym.Env):
    """One-step RL environment for grasp-parameter search around a taught pose."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        robot_urdf: Path = DEFAULT_ROBOT_URDF,
        moveit_grasp_path: Path = DEFAULT_MOVEIT_TAUGHT_GRASP,
        moveit_grasp_index: int = -1,
        object_pos: tuple[float, float, float] = DEFAULT_OBJECT_POS,
        object_radius: float = DEFAULT_OBJECT_RADIUS,
        tomato_layout: str = "new",
        gui: bool = False,
        steps: int = 80,
        sim_steps_per_waypoint: int = 4,
        target_tolerance: float = 0.025,
        max_grasp_offset_m: float = 0.025,
        max_gripper_z_offset_deg: float = 75.0,
        object_pos_jitter: tuple[float, float, float] = (0.0, 0.0, 0.0),
        object_radius_jitter: float = 0.0,
        reward_weights: HarvestRewardWeights | None = None,
        grasp_base_mode: str = "moveit",
        condition_overrides: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.robot_urdf = Path(robot_urdf).expanduser().resolve()
        self.moveit_grasp_path = Path(moveit_grasp_path).expanduser().resolve()
        self.moveit_grasp_index = int(moveit_grasp_index)
        self.base_object_pos = tuple(float(v) for v in object_pos)
        self.object_pos = self.base_object_pos
        self.base_object_radius = float(object_radius)
        self.object_radius = self.base_object_radius
        self.tomato_layout = tomato_layout
        self.gui = bool(gui)
        self.steps = int(steps)
        self.sim_steps_per_waypoint = int(sim_steps_per_waypoint)
        self.target_tolerance = float(target_tolerance)
        self.max_grasp_offset_m = float(max_grasp_offset_m)
        self.max_gripper_z_offset_rad = math.radians(float(max_gripper_z_offset_deg))
        self.object_pos_jitter = tuple(float(v) for v in object_pos_jitter)
        self.object_radius_jitter = float(object_radius_jitter)
        self.reward_weights = reward_weights or HarvestRewardWeights()
        self.grasp_base_mode = str(grasp_base_mode)
        if self.grasp_base_mode not in {"moveit", "condition"}:
            raise ValueError("grasp_base_mode must be 'moveit' or 'condition'.")
        self.condition_overrides = dict(condition_overrides or {})

        if self.grasp_base_mode == "moveit":
            (
                self.reference_joint_pose,
                self.base_gripper_z_rotation,
                self.moveit_record,
            ) = load_moveit_taught_grasp(self.moveit_grasp_path, self.moveit_grasp_index)
            self.raw_saved_grasp_xyz, self.saved_grasp_orn = self._saved_pose_from_record(self.moveit_record)
        else:
            self.reference_joint_pose = None
            self.base_gripper_z_rotation = 0.0
            self.moveit_record = {"source": "condition_grasp"}
            self.raw_saved_grasp_xyz = np.array(self.base_object_pos, dtype=float)
            self.saved_grasp_orn = (0.0, 0.0, 0.0, 1.0)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)

        self.env: URApproachEnv | None = None
        self.home_joint_pose: dict[str, float] | None = None
        self.saved_grasp_xyz: np.ndarray | None = None
        self.last_result: dict[str, object] | None = None
        self.last_reward = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        super().reset(seed=seed)
        self.close()
        self.object_pos = self._sample_object_pos()
        self.object_radius = self._sample_object_radius()
        self.env = URApproachEnv(
            robot_urdf=self.robot_urdf,
            gui=self.gui,
            gripper_z_rotation=DEFAULT_START_GRIPPER_Z_ROTATION,
            tomato_layout=self.tomato_layout,
            harvest_condition_overrides=self.condition_overrides,
        )
        self.env.connect()
        self.env.reset(self.object_pos, self.object_radius)
        self.home_joint_pose = self.env.current_arm_joint_pose()
        if self.grasp_base_mode == "moveit":
            self.saved_grasp_xyz, saved_offset = relocate_saved_grasp_position(
                self.raw_saved_grasp_xyz,
                self.object_pos,
                self.moveit_record,
            )
        else:
            self.saved_grasp_xyz = np.array(self.object_pos, dtype=float)
            saved_offset = np.zeros(3, dtype=float)
        self.last_result = None
        self.last_reward = 0.0
        return self._observation(), {
            "object_pos": self.object_pos,
            "object_radius": self.object_radius,
            "relocated_moveit_grasp_offset_m": saved_offset.tolist(),
            "grasp_base_mode": self.grasp_base_mode,
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self.env is None or self.home_joint_pose is None or self.saved_grasp_xyz is None:
            raise RuntimeError("Call reset() before step().")

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        grasp_offset = action[:3].astype(float) * self.max_grasp_offset_m
        gripper_z_offset = float(action[3]) * self.max_gripper_z_offset_rad

        result = self.env.harvest_all_tomatoes_from_taught_grasp(
            saved_grasp_position=self.saved_grasp_xyz + grasp_offset,
            saved_grasp_orientation=self.saved_grasp_orn,
            target_gripper_z_rotation=self.base_gripper_z_rotation + gripper_z_offset,
            home_joint_pose=self.home_joint_pose,
            reference_joint_pose=self.reference_joint_pose,
            object_radius=self.object_radius,
            steps=self.steps,
            sim_steps_per_waypoint=self.sim_steps_per_waypoint,
            target_tolerance=self.target_tolerance,
            use_saved_grasp_hint=self.grasp_base_mode == "moveit",
        )
        reward, reward_terms = self._reward(result, action)
        self.last_result = result
        self.last_reward = reward
        info = {
            **reward_terms,
            "action_grasp_offset_m": tuple(float(v) for v in grasp_offset),
            "action_gripper_z_offset_deg": math.degrees(gripper_z_offset),
            "result": result,
        }
        return self._observation(), reward, True, False, info

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def _sample_object_pos(self) -> tuple[float, float, float]:
        jitter = np.array(self.object_pos_jitter, dtype=float)
        base_pos = np.array(self.base_object_pos, dtype=float)
        if float(np.linalg.norm(jitter)) <= 0.0:
            return tuple(float(v) for v in base_pos)
        sampled = base_pos + self.np_random.uniform(-jitter, jitter)
        return tuple(float(v) for v in sampled)

    def _sample_object_radius(self) -> float:
        if self.object_radius_jitter <= 0.0:
            return float(self.base_object_radius)
        radius = self.base_object_radius + float(
            self.np_random.uniform(-self.object_radius_jitter, self.object_radius_jitter)
        )
        return max(radius, self.base_object_radius * 0.40)

    @staticmethod
    def _saved_pose_from_record(record: Mapping[str, object]) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        pose = record.get("ee_pose")
        if not isinstance(pose, Mapping):
            raise ValueError("MoveIt taught grasp must contain ee_pose.")
        position = pose.get("position")
        orientation = pose.get("orientation_xyzw")
        if not isinstance(position, Mapping) or not isinstance(orientation, Mapping):
            raise ValueError("MoveIt taught grasp ee_pose must contain position and orientation_xyzw.")
        saved_grasp_xyz = np.array(
            [
                _number_from_mapping(position, "x", "ee_pose.position"),
                _number_from_mapping(position, "y", "ee_pose.position"),
                _number_from_mapping(position, "z", "ee_pose.position"),
            ],
            dtype=float,
        )
        saved_grasp_orn = (
            _number_from_mapping(orientation, "x", "ee_pose.orientation_xyzw"),
            _number_from_mapping(orientation, "y", "ee_pose.orientation_xyzw"),
            _number_from_mapping(orientation, "z", "ee_pose.orientation_xyzw"),
            _number_from_mapping(orientation, "w", "ee_pose.orientation_xyzw"),
        )
        return saved_grasp_xyz, saved_grasp_orn

    def _observation(self) -> np.ndarray:
        target_pos = np.array(self.object_pos, dtype=np.float32)
        stem_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        branch_rel = np.zeros(3, dtype=np.float32)
        if self.env is not None and self.env.object_id >= 0:
            target_pos = np.array(p.getBasePositionAndOrientation(self.env.object_id)[0], dtype=np.float32)
            stem_axis = np.array(self.env.target_stem_axis_world, dtype=np.float32)
            if self.env.target_branch_anchor_world is not None:
                branch_rel = np.array(self.env.target_branch_anchor_world, dtype=np.float32) - target_pos

        tomato_count = 1.0
        harvested_fraction = 0.0
        collision_fraction = 0.0
        crop_collision_fraction = 0.0
        if self.last_result is not None:
            records = self._records(self.last_result)
            tomato_count = max(float(self.last_result.get("tomato_count", len(records))), 1.0)
            harvested_fraction = float(self.last_result.get("harvested_count", 0.0)) / tomato_count
            collision_count = sum(1 for record in records if record.get("motion_collision"))
            crop_collision_count = sum(
                1
                for record in records
                if self._collision_type(record.get("motion_collision_detail")) == "crop"
            )
            collision_fraction = float(collision_count) / tomato_count
            crop_collision_fraction = float(crop_collision_count) / tomato_count

        return np.array(
            [
                *target_pos.tolist(),
                *stem_axis.tolist(),
                *branch_rel.tolist(),
                float(self.object_radius),
                float(self.base_gripper_z_rotation),
                harvested_fraction,
                collision_fraction,
                crop_collision_fraction,
                float(self.last_reward) / 100.0,
            ],
            dtype=np.float32,
        )

    def _reward(self, result: Mapping[str, object], action: np.ndarray) -> tuple[float, dict[str, float]]:
        return evaluate_harvest_result(
            result,
            action,
            target_tolerance=self.target_tolerance,
            weights=self.reward_weights,
        )

    @staticmethod
    def _records(result: Mapping[str, object]) -> list[Mapping[str, object]]:
        return _records(result)

    @staticmethod
    def _collision_type(collision_detail: object) -> str:
        return _collision_type(collision_detail)


def evaluate_harvest_result(
    result: Mapping[str, object],
    action: np.ndarray,
    target_tolerance: float,
    weights: HarvestRewardWeights | None = None,
) -> tuple[float, dict[str, float]]:
    weights = weights or HarvestRewardWeights()
    records = _records(result)
    tomato_count = max(float(result.get("tomato_count", len(records))), 1.0)
    harvested_count = float(result.get("harvested_count", 0.0))
    approach_success_count = sum(1.0 for record in records if record.get("approach_success"))
    removed_count = sum(1.0 for record in records if record.get("tomato_removed_after_harvest"))
    returned_count = sum(1.0 for record in records if record.get("returned_to_start"))
    attached_count = sum(1.0 for record in records if record.get("tomato_attached"))
    not_removed_after_attach_count = sum(
        1.0
        for record in records
        if record.get("tomato_attached") and not record.get("tomato_removed_after_harvest")
    )
    candidate_collision_count = sum(1.0 for record in records if record.get("candidate_collision"))
    crop_collision_count = sum(
        1.0
        for record in records
        if _collision_type(record.get("motion_collision_detail")) == "crop"
    )
    tool_robot_collision_count = sum(
        1.0
        for record in records
        if _collision_type(record.get("motion_collision_detail")) == "tool_robot"
    )
    ground_collision_count = sum(
        1.0
        for record in records
        if _collision_type(record.get("motion_collision_detail")) == "ground"
    )
    collision_count = crop_collision_count + tool_robot_collision_count + ground_collision_count

    contact_error = sum(
        min(float(record.get("max_contact_error_m", 0.0)), 0.10)
        for record in records
    )
    x_axis_offset = sum(
        min(float(record.get("tool_tip_x_axis_offset_m", 0.0)), 0.10)
        for record in records
    )
    below_center = sum(
        min(max(0.0, -float(record.get("tool_tip_above_center_m", 0.0))), 0.10)
        for record in records
    )
    min_blue_alignment = math.cos(math.radians(12.0))
    blue_alignment_deficit = sum(
        max(0.0, min_blue_alignment - float(record.get("blue_finger_calyx_alignment", 0.0)))
        for record in records
    )

    x_axis_violation_count = sum(
        1.0
        for record in records
        if float(record.get("tool_tip_x_axis_offset_m", 0.0)) > float(target_tolerance)
    )
    below_center_violation_count = sum(
        1.0
        for record in records
        if float(record.get("tool_tip_above_center_m", 0.0)) < 0.0
    )
    blue_alignment_violation_count = sum(
        1.0
        for record in records
        if float(record.get("blue_finger_calyx_alignment", 0.0)) < min_blue_alignment
    )
    contact_violation_count = sum(
        1.0
        for record in records
        if float(record.get("max_contact_error_m", 0.0)) > float(target_tolerance)
    )

    reward = 0.0
    reward += harvested_count * weights.harvested
    reward += approach_success_count * weights.approach_success
    reward += removed_count * weights.tomato_removed
    reward += returned_count * weights.returned_home
    reward -= contact_error * weights.contact_error_m
    reward -= x_axis_offset * weights.tool_tip_x_axis_offset_m
    reward -= below_center * weights.tool_tip_below_center_m
    reward -= blue_alignment_deficit * weights.blue_alignment_deficit
    reward -= crop_collision_count * weights.crop_collision
    reward -= tool_robot_collision_count * weights.tool_robot_collision
    reward -= ground_collision_count * weights.ground_collision
    reward -= candidate_collision_count * weights.candidate_collision
    reward -= not_removed_after_attach_count * weights.not_removed_after_attach
    reward -= float(np.linalg.norm(action)) * weights.action_l2

    reward_terms = {
        "tomato_count": tomato_count,
        "harvested_count": harvested_count,
        "approach_success_count": approach_success_count,
        "attached_count": attached_count,
        "removed_count": removed_count,
        "returned_count": returned_count,
        "collision_count": collision_count,
        "candidate_collision_count": candidate_collision_count,
        "crop_collision_count": crop_collision_count,
        "tool_robot_collision_count": tool_robot_collision_count,
        "ground_collision_count": ground_collision_count,
        "not_removed_after_attach_count": not_removed_after_attach_count,
        "contact_error_sum_m": contact_error,
        "tool_tip_x_axis_offset_sum_m": x_axis_offset,
        "tool_tip_below_center_sum_m": below_center,
        "blue_alignment_deficit_sum": blue_alignment_deficit,
        "x_axis_violation_count": x_axis_violation_count,
        "below_center_violation_count": below_center_violation_count,
        "blue_alignment_violation_count": blue_alignment_violation_count,
        "contact_violation_count": contact_violation_count,
        "action_l2": float(np.linalg.norm(action)),
        "reward": reward,
    }
    return float(reward), reward_terms


def _records(result: Mapping[str, object]) -> list[Mapping[str, object]]:
    records = result.get("records", [])
    if not isinstance(records, list):
        return []
    return [record for record in records if isinstance(record, Mapping)]


def _collision_type(collision_detail: object) -> str:
    if isinstance(collision_detail, Mapping):
        return str(collision_detail.get("collision_type", "unknown"))
    return "none"
