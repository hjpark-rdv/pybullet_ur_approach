#!/usr/bin/env python3
"""Direct joint-control RL environment for tomato gripper approach.

This wrapper intentionally does not call PyBullet inverse kinematics.  The
policy commands UR arm joint deltas plus the custom gripper Z rotation, and
the robot moves through joint-space interpolation while the PyBullet scene
checks collisions at each simulated step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pybullet as p

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - exercised only on missing optional deps.
    raise RuntimeError(
        "Gymnasium is required for the RL approach wrapper. Install dependencies with "
        "`python -m pip install -r requirements.txt`."
    ) from exc

from ur_approach_env import (
    DEFAULT_OBJECT_POS,
    DEFAULT_OBJECT_RADIUS,
    DEFAULT_ROBOT_URDF,
    DEFAULT_START_GRIPPER_Z_ROTATION,
    URApproachEnv,
)


@dataclass(frozen=True)
class ApproachRewardWeights:
    success: float = 10000.0
    collision: float = 5000.0
    target_error: float = 0.20
    x_axis_offset: float = 0.40
    contact_error: float = 0.60
    below_center: float = 0.20
    blue_alignment_deficit: float = 10.0
    action_l2: float = 0.0
    step: float = 0.0
    progress: float = 30.0


class TomatoApproachJointControlEnv(gym.Env):
    """RL environment that learns only the approach-to-grasp motion.

    Success and failure are limited to the two condition groups requested:

    * collision failure for tool/rod/gripper vs robot, robot/tool vs ground,
      and non-target tomatoes/main stem;
    * grasp-approach success from tool-tip target error, tomato X-axis offset,
      tool-tip world-Z placement, blue finger calyx alignment, and fingertip
      contact errors.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        robot_urdf: Path = DEFAULT_ROBOT_URDF,
        object_pos: tuple[float, float, float] = DEFAULT_OBJECT_POS,
        object_radius: float = DEFAULT_OBJECT_RADIUS,
        tomato_layout: str = "new",
        gui: bool = False,
        target_side: str | None = "right",
        target_rank: int = 2,
        hide_other_tomatoes: bool = False,
        target_tolerance: float = 0.025,
        max_episode_steps: int = 80,
        control_steps: int = 5,
        sim_steps_per_control: int = 2,
        max_joint_step_deg: float = 4.0,
        max_gripper_step_deg: float = 8.0,
        playback_slowdown: float = 1.0,
        reward_weights: ApproachRewardWeights | None = None,
    ) -> None:
        super().__init__()
        self.robot_urdf = Path(robot_urdf).expanduser().resolve()
        self.object_pos = tuple(float(v) for v in object_pos)
        self.object_radius = float(object_radius)
        self.tomato_layout = str(tomato_layout)
        self.gui = bool(gui)
        self.target_side = target_side.lower() if isinstance(target_side, str) and target_side else None
        if self.target_side not in {None, "left", "right"}:
            raise ValueError("target_side must be 'left', 'right', or None.")
        self.target_rank = int(target_rank)
        self.hide_other_tomatoes = bool(hide_other_tomatoes)
        self.target_tolerance = float(target_tolerance)
        self.max_episode_steps = int(max_episode_steps)
        self.control_steps = int(control_steps)
        self.sim_steps_per_control = int(sim_steps_per_control)
        self.max_joint_step_rad = math.radians(float(max_joint_step_deg))
        self.max_gripper_step_rad = math.radians(float(max_gripper_step_deg))
        self.playback_slowdown = float(playback_slowdown)
        self.reward_weights = reward_weights or ApproachRewardWeights()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float32)

        self.env: URApproachEnv | None = None
        self.step_count = 0
        self.joint_lower = np.full(6, -math.pi, dtype=float)
        self.joint_upper = np.full(6, math.pi, dtype=float)
        self.previous_error_score: float | None = None
        self.last_metrics: dict[str, Any] = {}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        super().reset(seed=seed)
        self.close()
        self.env = URApproachEnv(
            robot_urdf=self.robot_urdf,
            gui=self.gui,
            playback_slowdown=self.playback_slowdown,
            gripper_z_rotation=DEFAULT_START_GRIPPER_Z_ROTATION,
            tomato_layout=self.tomato_layout,
        )
        self.env.connect()
        self.env.reset(self.object_pos, self.object_radius)
        self._select_target_tomato()
        self.joint_lower, self.joint_upper = self.env._joint_limit_arrays()
        self.step_count = 0
        self.last_metrics = self._measure()
        self.previous_error_score = self._error_score(self.last_metrics)
        return self._observation(self.last_metrics), self._info(self.last_metrics)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self.env is None:
            raise RuntimeError("Call reset() before step().")

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        current_joints = self.env._current_arm_joint_values()
        target_joints = np.clip(
            current_joints + action[:6].astype(float) * self.max_joint_step_rad,
            self.joint_lower,
            self.joint_upper,
        )
        target_gripper_z = float(self.env.gripper_z_rotation + float(action[6]) * self.max_gripper_step_rad)

        motion = self.env.move_to_joint_pose(
            target_joint_pose=target_joints,
            target_gripper_z_rotation=target_gripper_z,
            steps=self.control_steps,
            sim_steps_per_waypoint=self.sim_steps_per_control,
        )
        self.step_count += 1
        metrics = self._measure()
        metrics["motion"] = motion
        metrics["action_l2"] = float(np.linalg.norm(action))
        self.last_metrics = metrics

        collision = bool(metrics["collision_detected"])
        success = bool(metrics["success"])
        terminated = collision or success
        truncated = self.step_count >= self.max_episode_steps
        reward = self._reward(metrics, action)
        self.previous_error_score = self._error_score(metrics)
        return self._observation(metrics), reward, terminated, truncated, self._info(metrics, reward)

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def _select_target_tomato(self) -> None:
        if self.env is None or self.target_side is None or self.target_rank <= 0:
            return
        candidates: list[int] = []
        for tomato_id in dict.fromkeys(self.env.tomato_ids):
            is_left = self.env._is_tomato_left_of_vine_from_robot(tomato_id)
            if (self.target_side == "left" and is_left) or (self.target_side == "right" and not is_left):
                candidates.append(tomato_id)
        candidates.sort(key=lambda tomato_id: -float(p.getBasePositionAndOrientation(tomato_id)[0][2]))
        if self.target_rank > len(candidates):
            raise ValueError(
                f"Requested {self.target_side} tomato rank {self.target_rank}, "
                f"but only {len(candidates)} tomatoes are available on that side."
            )
        target_id = candidates[self.target_rank - 1]
        self.env._set_active_tomato(target_id)
        if self.hide_other_tomatoes:
            for tomato_id in list(dict.fromkeys(self.env.tomato_ids)):
                if tomato_id != target_id:
                    self.env._remove_harvested_tomato(tomato_id)

    def _measure(self) -> dict[str, Any]:
        if self.env is None or self.env.object_id < 0:
            raise RuntimeError("Environment has no active target tomato.")

        tomato_pos, tomato_orn = p.getBasePositionAndOrientation(self.env.object_id)
        tomato_xyz = np.array(tomato_pos, dtype=float)
        tomato_rot = np.array(p.getMatrixFromQuaternion(tomato_orn), dtype=float).reshape(3, 3)
        tool_tip_xyz = self.env._tool_tip_position()
        target_tool_tip_xyz = tomato_xyz + tomato_rot[:, 0] * self.object_radius
        tool_tip_local = tomato_rot.T @ (tool_tip_xyz - tomato_xyz)

        _, grasp_orn = self.env._gripper_grasp_pose()
        _, inv_tomato_orn = p.invertTransform(tomato_pos, tomato_orn)
        _, local_gripper_orn = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            inv_tomato_orn,
            [0.0, 0.0, 0.0],
            grasp_orn,
        )
        local_gripper_rot = np.array(p.getMatrixFromQuaternion(local_gripper_orn), dtype=float).reshape(3, 3)
        blue_alignment = float(np.dot(-local_gripper_rot[:, 0], np.array([0.0, 0.0, 1.0], dtype=float)))
        contact = self.env._fingertip_contact_metrics(tomato_pos, tomato_orn, self.object_radius)
        collision = self.env.motion_collision or self.env._find_motion_collision()

        target_error = float(np.linalg.norm(tool_tip_xyz - target_tool_tip_xyz))
        x_axis_offset = float(np.linalg.norm(tool_tip_local[1:]))
        tool_tip_above_center = float(tool_tip_xyz[2] - tomato_xyz[2])
        contact_error = float(contact["max_contact_error_m"])
        x_axis_tolerance = min(self.target_tolerance, self.object_radius * 0.15)
        min_blue_alignment = math.cos(math.radians(12.0))
        success = (
            collision is None
            and target_error <= self.target_tolerance
            and x_axis_offset <= x_axis_tolerance
            and tool_tip_above_center >= 0.0
            and blue_alignment >= min_blue_alignment
            and contact_error <= self.target_tolerance
        )

        return {
            "success": bool(success),
            "collision_detected": collision is not None,
            "collision": dict(collision) if isinstance(collision, dict) else None,
            "target_tool_tip_error_m": target_error,
            "tool_tip_x_axis_offset_m": x_axis_offset,
            "tool_tip_above_center_m": tool_tip_above_center,
            "blue_finger_calyx_alignment": blue_alignment,
            "blue_alignment_min": min_blue_alignment,
            "blue_contact_error_m": float(contact["blue_contact_error_m"]),
            "orange_contact_error_m": float(contact["orange_contact_error_m"]),
            "max_contact_error_m": contact_error,
            "target_tolerance_m": self.target_tolerance,
            "x_axis_tolerance_m": x_axis_tolerance,
            "tomato_pos": tuple(float(v) for v in tomato_xyz),
            "tomato_orn": tuple(float(v) for v in tomato_orn),
            "target_tool_tip_xyz": tuple(float(v) for v in target_tool_tip_xyz),
            "tool_tip_xyz": tuple(float(v) for v in tool_tip_xyz),
            "tool_tip_tomato_local": tuple(float(v) for v in tool_tip_local),
            "target_stem_axis_world": tuple(float(v) for v in self.env.target_stem_axis_world),
        }

    def _error_score(self, metrics: dict[str, Any]) -> float:
        alignment_deficit = max(
            0.0,
            float(metrics["blue_alignment_min"]) - float(metrics["blue_finger_calyx_alignment"]),
        )
        below_center = max(0.0, -float(metrics["tool_tip_above_center_m"]))
        return float(
            metrics["target_tool_tip_error_m"]
            + metrics["tool_tip_x_axis_offset_m"]
            + metrics["max_contact_error_m"]
            + below_center
            + alignment_deficit * self.object_radius
        )

    def _reward(self, metrics: dict[str, Any], action: np.ndarray) -> float:
        weights = self.reward_weights
        target_error_norm = float(metrics["target_tool_tip_error_m"]) / max(self.target_tolerance, 1e-6)
        x_offset_norm = float(metrics["tool_tip_x_axis_offset_m"]) / max(float(metrics["x_axis_tolerance_m"]), 1e-6)
        contact_norm = float(metrics["max_contact_error_m"]) / max(self.target_tolerance, 1e-6)
        below_norm = max(0.0, -float(metrics["tool_tip_above_center_m"])) / max(self.target_tolerance, 1e-6)
        align_deficit = max(
            0.0,
            float(metrics["blue_alignment_min"]) - float(metrics["blue_finger_calyx_alignment"]),
        )
        error_score = self._error_score(metrics)
        progress = 0.0
        if self.previous_error_score is not None:
            progress = self.previous_error_score - error_score

        reward = 0.0
        reward += weights.success if metrics["success"] else 0.0
        reward -= weights.collision if metrics["collision_detected"] else 0.0
        reward -= weights.target_error * min(target_error_norm, 8.0)
        reward -= weights.x_axis_offset * min(x_offset_norm, 8.0)
        reward -= weights.contact_error * min(contact_norm, 8.0)
        reward -= weights.below_center * min(below_norm, 8.0)
        reward -= weights.blue_alignment_deficit * min(align_deficit, 2.0)
        reward -= weights.action_l2 * float(np.linalg.norm(action))
        reward -= weights.step
        reward += weights.progress * progress / max(self.target_tolerance, 1e-6)
        return float(reward)

    def _observation(self, metrics: dict[str, Any]) -> np.ndarray:
        if self.env is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        current_joints = self.env._current_arm_joint_values()
        joint_center = (self.joint_lower + self.joint_upper) * 0.5
        joint_half_range = np.maximum((self.joint_upper - self.joint_lower) * 0.5, 1e-6)
        normalized_joints = np.clip((current_joints - joint_center) / joint_half_range, -4.0, 4.0)

        tomato_xyz = np.array(metrics["tomato_pos"], dtype=float)
        target_tip = np.array(metrics["target_tool_tip_xyz"], dtype=float)
        tool_tip = np.array(metrics["tool_tip_xyz"], dtype=float)
        tool_tip_local = np.array(metrics["tool_tip_tomato_local"], dtype=float) / max(self.object_radius, 1e-6)
        stem_axis = np.array(metrics["target_stem_axis_world"], dtype=float)
        branch_anchor = self.env.target_branch_anchor_world
        if branch_anchor is None:
            branch_rel = np.zeros(3, dtype=float)
        else:
            branch_rel = (np.array(branch_anchor, dtype=float) - tomato_xyz) / max(self.object_radius, 1e-6)
        errors = np.array(
            [
                float(metrics["target_tool_tip_error_m"]) / max(self.target_tolerance, 1e-6),
                float(metrics["tool_tip_x_axis_offset_m"]) / max(float(metrics["x_axis_tolerance_m"]), 1e-6),
                float(metrics["max_contact_error_m"]) / max(self.target_tolerance, 1e-6),
                float(metrics["tool_tip_above_center_m"]) / max(self.target_tolerance, 1e-6),
                float(metrics["blue_finger_calyx_alignment"]),
            ],
            dtype=float,
        )

        obs = np.array(
            [
                *normalized_joints.tolist(),
                math.sin(float(self.env.gripper_z_rotation)),
                math.cos(float(self.env.gripper_z_rotation)),
                *((target_tip - tool_tip) / max(self.object_radius, 1e-6)).tolist(),
                *tool_tip_local.tolist(),
                *stem_axis.tolist(),
                *branch_rel.tolist(),
                *errors.tolist(),
                float(self.step_count) / max(float(self.max_episode_steps), 1.0),
                float(self.object_radius),
                1.0 if metrics["collision_detected"] else 0.0,
                1.0 if metrics["success"] else 0.0,
            ],
            dtype=np.float32,
        )
        return obs

    def _info(self, metrics: dict[str, Any], reward: float | None = None) -> dict[str, Any]:
        collision = metrics.get("collision")
        collision_type = "none"
        collision_distance = float("nan")
        if isinstance(collision, dict):
            collision_type = str(collision.get("collision_type", "unknown"))
            collision_distance = float(collision.get("distance_m", float("nan")))
        info = {
            "success": bool(metrics["success"]),
            "collision": bool(metrics["collision_detected"]),
            "collision_type": collision_type,
            "collision_distance_m": collision_distance,
            "target_tool_tip_error_m": float(metrics["target_tool_tip_error_m"]),
            "tool_tip_x_axis_offset_m": float(metrics["tool_tip_x_axis_offset_m"]),
            "tool_tip_above_center_m": float(metrics["tool_tip_above_center_m"]),
            "blue_finger_calyx_alignment": float(metrics["blue_finger_calyx_alignment"]),
            "blue_contact_error_m": float(metrics["blue_contact_error_m"]),
            "orange_contact_error_m": float(metrics["orange_contact_error_m"]),
            "max_contact_error_m": float(metrics["max_contact_error_m"]),
            "step_count": float(self.step_count),
        }
        if reward is not None:
            info["reward"] = float(reward)
        return info
