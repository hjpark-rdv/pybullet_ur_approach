#!/usr/bin/env python3
"""Minimal PyBullet UR5 tomato grasp test.

The script loads a UR5 arm, creates a tomato object, and uses PyBullet IK to
move a simple tool-mounted gripper so its grasp frame reaches the tomato.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pybullet as p
import pybullet_data


ROOT = Path(__file__).resolve().parent
DEFAULT_ROBOT_URDF = ROOT / "assets" / "ur5" / "urdf" / "ur5.urdf"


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
    ee_position: tuple[float, float, float]
    tool_tip_position: tuple[float, float, float]
    object_position: tuple[float, float, float]


class URApproachEnv:
    def __init__(
        self,
        robot_urdf: Path = DEFAULT_ROBOT_URDF,
        ee_link_name: str = "tool0",
        gui: bool = False,
        time_step: float = 1.0 / 240.0,
        tool_length: float = 0.15,
        tool_radius: float = 0.006,
        gripper_z_rotation: float = 0.0,
        animate_gripper: bool = False,
        gripper_anim_period: float = 2.0,
        align_blue_to_stem: bool = True,
    ) -> None:
        self.robot_urdf = Path(robot_urdf).expanduser().resolve()
        self.ee_link_name = ee_link_name
        self.gui = gui
        self.time_step = time_step
        self.tool_length = tool_length
        self.tool_radius = tool_radius
        self.gripper_z_rotation = gripper_z_rotation
        self.animate_gripper = animate_gripper
        self.gripper_anim_period = max(gripper_anim_period, self.time_step * 2.0)
        self.align_blue_to_stem = align_blue_to_stem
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
        self.gripper_z_slider_id = -1
        self.gripper_tf_debug_ids: list[int] = []
        self.tomato_part_ids: list[int] = []
        self.grasped_object_id = -1
        self.grasped_object_local_pose: tuple[tuple[float, float, float], tuple[float, float, float, float]] | None = None
        self.grasped_tomato_part_local_poses: list[
            tuple[int, tuple[float, float, float], tuple[float, float, float, float]]
        ] = []
        self.ee_link_index = -1
        self.arm_joint_indices: list[int] = []
        self.lower_limits: list[float] = []
        self.upper_limits: list[float] = []
        self.joint_ranges: list[float] = []
        self.rest_poses: list[float] = []
        self.joint_forces: list[float] = []
        self.ee_tf_debug_ids: list[int] = []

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
                cameraDistance=1.8,
                cameraYaw=45,
                cameraPitch=-32,
                cameraTargetPosition=[0.45, -0.15, 0.45],
            )

    def close(self) -> None:
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)

    def reset(
        self,
        object_pos: Iterable[float],
        object_radius: float,
        initial_joint_pose: Iterable[float] | None = None,
    ) -> None:
        p.resetSimulation()
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.time_step)
        self.sim_time = 0.0
        self.gripper_rotation_locked = False
        self.tomato_part_ids.clear()
        self.grasped_object_id = -1
        self.grasped_object_local_pose = None
        self.grasped_tomato_part_local_poses.clear()
        self.plane_id = p.loadURDF("plane.urdf")

        self.table_id = -1
        self.object_id = self._create_object(tuple(object_pos), object_radius)
        self._add_tomato_tf(tuple(object_pos), object_radius)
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
                    time.sleep(self.time_step)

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
        steps: int = 140,
        sim_steps_per_waypoint: int = 8,
        target_tolerance: float = 0.018,
        approach_roll: float = math.pi / 2.0,
        attach_when_grasped: bool = True,
    ) -> GraspResult:
        object_xyz = np.array(tuple(object_pos), dtype=float)
        approach_dir = object_xyz.copy()
        approach_dir[2] = 0.0
        norm = np.linalg.norm(approach_dir)
        if norm < 1e-6:
            approach_dir = np.array([1.0, 0.0, 0.0])
        else:
            approach_dir /= norm

        start_xyz, _ = self._ee_pose()
        start_grasp_xyz, _ = self._gripper_grasp_pose()
        target_orn = self._orientation_from_x_axis(approach_dir, approach_roll)
        if self.align_blue_to_stem and not self.animate_gripper:
            self.gripper_z_rotation = self._gripper_z_rotation_for_blue_finger(
                target_orn,
                stem_axis_world=np.array([0.0, 0.0, 1.0]),
            )
            self.gripper_rotation_locked = True
            self._sync_tool_visuals()
        target_xyz = self._ee_position_for_grasp_target(object_xyz, target_orn)

        if self.gui:
            p.addUserDebugLine(start_grasp_xyz, object_xyz, [0.8, 0.1, 1.0], 2.5, 0)
            self._add_target_marker(object_xyz)

        steps = max(2, steps)
        for i in range(steps):
            t = i / (steps - 1)
            smooth_t = t * t * (3.0 - 2.0 * t)
            waypoint = (1.0 - smooth_t) * start_xyz + smooth_t * target_xyz
            self._drive_ik(waypoint, target_orn)

            for _ in range(sim_steps_per_waypoint):
                self._step_simulation()
                if self.gui:
                    time.sleep(self.time_step)

        ee_xyz, _ = self._ee_pose()
        grasp_xyz, _ = self._gripper_grasp_pose()
        tip_xyz = self._tool_tip_position()
        final_error = float(np.linalg.norm(np.array(grasp_xyz) - object_xyz))
        grasped = final_error <= target_tolerance
        if grasped and attach_when_grasped:
            self._attach_grasped_object_to_gripper()

        return GraspResult(
            grasped=grasped,
            final_grasp_error=final_error,
            grasp_position=tuple(float(v) for v in grasp_xyz),
            ee_position=tuple(float(v) for v in ee_xyz),
            tool_tip_position=tuple(float(v) for v in tip_xyz),
            object_position=tuple(float(v) for v in object_xyz),
        )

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
                    time.sleep(self.time_step)

    def _cache_robot_joints(self) -> None:
        self.arm_joint_indices.clear()
        self.lower_limits.clear()
        self.upper_limits.clear()
        self.joint_ranges.clear()
        self.rest_poses.clear()
        self.joint_forces.clear()
        self.ee_link_index = -1

        for joint_index in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, joint_index)
            joint_name = info[1].decode("utf-8")
            joint_type = info[2]
            lower_limit = float(info[8])
            upper_limit = float(info[9])
            max_force = float(info[10]) if info[10] > 0 else 200.0
            child_link_name = info[12].decode("utf-8")

            if child_link_name == self.ee_link_name:
                self.ee_link_index = joint_index

            if joint_type in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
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

    def _reset_arm_pose(self, initial_joint_pose: Iterable[float] | None) -> None:
        if initial_joint_pose is None:
            initial = [0.0, -1.2, 1.35, -1.65, -1.5708, 0.0]
        else:
            initial = list(initial_joint_pose)
        if len(initial) != len(self.arm_joint_indices):
            raise ValueError(
                f"Initial joint pose length {len(initial)} does not match "
                f"{len(self.arm_joint_indices)} movable joints."
            )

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
        rod_local_orn = p.getQuaternionFromEuler([0.0, math.pi / 2.0, 0.0])
        rod_center_xyz, rod_center_orn = p.multiplyTransforms(
            ee_xyz.tolist(),
            ee_orn,
            [self.tool_length * 0.5, 0.0, 0.0],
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
            parentFramePosition=[self.tool_length * 0.5, 0.0, 0.0],
            childFramePosition=[0.0, 0.0, 0.0],
            parentFrameOrientation=rod_local_orn,
            childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
        )
        p.changeConstraint(self.tool_constraint_id, maxForce=500.0)
        for link_index in [-1, *range(p.getNumJoints(self.robot_id))]:
            p.setCollisionFilterPair(self.robot_id, self.tool_id, link_index, -1, 0)
        for scene_id in (self.plane_id, self.table_id):
            if scene_id >= 0:
                p.setCollisionFilterPair(self.tool_id, scene_id, -1, -1, 0)

    def _attach_tip_gripper(self) -> None:
        if self.tool_length <= 0:
            return

        pivot_pos, pivot_orn = self._gripper_world_pose()
        self.gripper_id = self._create_gripper_body(pivot_pos, pivot_orn)
        if self.gui:
            self.gripper_z_slider_id = p.addUserDebugParameter(
                "gripper rod-Z rot deg",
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
        visual_shapes = [
            p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[opening * 0.62, 0.014, palm_depth * 0.5],
                rgbaColor=colors[0],
            ),
            p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[finger_thickness * 0.5, 0.006, finger_len * 0.5],
                rgbaColor=colors[1],
            ),
            p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[finger_thickness * 0.5, 0.006, finger_len * 0.5],
                rgbaColor=colors[2],
            ),
            p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[finger_thickness * 0.8, 0.007, 0.005],
                rgbaColor=colors[3],
            ),
            p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[finger_thickness * 0.8, 0.007, 0.005],
                rgbaColor=colors[4],
            ),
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
            linkCollisionShapeIndices=[-1] * len(visual_shapes),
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
            "opening": 0.095,
            "finger_thickness": 0.007,
            "palm_depth": 0.012,
        }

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

    def _animated_gripper_z_rotation(self) -> float:
        phase = (self.sim_time % self.gripper_anim_period) / self.gripper_anim_period
        triangle = 4.0 * abs(phase - 0.5) - 1.0
        return triangle * (math.pi / 2.0)

    def _gripper_world_pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        ee_xyz, ee_orn = self._ee_pose()
        pivot_pos, ee_tip_orn = p.multiplyTransforms(
            ee_xyz.tolist(),
            ee_orn,
            [self.tool_length, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        z_rotation = p.getQuaternionFromEuler([0.0, 0.0, self.gripper_z_rotation])
        _, pivot_orn = p.multiplyTransforms(
            [0.0, 0.0, 0.0],
            ee_tip_orn,
            [0.0, 0.0, 0.0],
            z_rotation,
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

        gripper_x_target_in_ee = ee_rot.T @ (-blue_target_world)
        gripper_x_target_in_ee[2] = 0.0
        norm = np.linalg.norm(gripper_x_target_in_ee)
        if norm < 1e-6:
            return self.gripper_z_rotation
        gripper_x_target_in_ee /= norm
        return math.atan2(float(gripper_x_target_in_ee[1]), float(gripper_x_target_in_ee[0]))

    def _ee_position_for_grasp_target(
        self,
        grasp_target_xyz: np.ndarray,
        ee_orientation: tuple[float, float, float, float],
    ) -> np.ndarray:
        gripper_z_orn = p.getQuaternionFromEuler([0.0, 0.0, self.gripper_z_rotation])
        gripper_z_rot = np.array(p.getMatrixFromQuaternion(gripper_z_orn), dtype=float).reshape(3, 3)
        ee_rot = np.array(p.getMatrixFromQuaternion(ee_orientation), dtype=float).reshape(3, 3)

        local_grasp_offset = np.array([self.tool_length, 0.0, 0.0], dtype=float)
        local_grasp_offset += gripper_z_rot @ np.array(self._gripper_grasp_local_position(), dtype=float)
        return np.array(grasp_target_xyz, dtype=float) - ee_rot @ local_grasp_offset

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

    def _ee_pose(self) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        state = p.getLinkState(self.robot_id, self.ee_link_index, computeForwardKinematics=True)
        return np.array(state[4], dtype=float), tuple(float(v) for v in state[5])

    def _tool_tip_position(self) -> np.ndarray:
        ee_xyz, ee_orn = self._ee_pose()
        tip_xyz, _ = p.multiplyTransforms(
            ee_xyz.tolist(),
            ee_orn,
            [self.tool_length, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        return np.array(tip_xyz, dtype=float)

    def _tool_axis_world(self, orientation: tuple[float, float, float, float]) -> np.ndarray:
        matrix = np.array(p.getMatrixFromQuaternion(orientation), dtype=float).reshape(3, 3)
        return matrix[:, 0]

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
        rotation = np.column_stack((x, y, z))
        return self._quaternion_from_rotation_matrix(rotation)

    def _add_end_effector_tf(self, axis_len: float = 0.10) -> None:
        if not self.gui:
            return

        axes = [
            ([axis_len, 0.0, 0.0], [1.0, 0.0, 0.0], "ee X"),
            ([0.0, axis_len, 0.0], [0.0, 0.8, 0.0], "ee Y"),
            ([0.0, 0.0, axis_len], [0.0, 0.25, 1.0], "ee Z"),
        ]
        self.ee_tf_debug_ids.clear()
        for end, color, label in axes:
            line_id = p.addUserDebugLine(
                [0.0, 0.0, 0.0],
                end,
                color,
                lineWidth=3.0,
                lifeTime=0,
                parentObjectUniqueId=self.robot_id,
                parentLinkIndex=self.ee_link_index,
            )
            text_id = p.addUserDebugText(
                label,
                np.array(end, dtype=float).tolist(),
                textColorRGB=color,
                textSize=0.9,
                lifeTime=0,
                parentObjectUniqueId=self.robot_id,
                parentLinkIndex=self.ee_link_index,
            )
            self.ee_tf_debug_ids.extend([line_id, text_id])

        label_id = p.addUserDebugText(
            "ee_tf",
            [0.0, 0.0, axis_len * 1.35],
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

    def _create_object(self, object_pos: tuple[float, float, float], object_radius: float) -> int:
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=object_radius,
            rgbaColor=[0.92, 0.05, 0.035, 1.0],
        )
        collision = p.createCollisionShape(p.GEOM_SPHERE, radius=object_radius)
        tomato_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=object_pos,
        )
        self._create_tomato_stem(object_pos, object_radius)
        return tomato_id

    def _create_tomato_stem(self, object_pos: tuple[float, float, float], object_radius: float) -> None:
        object_xyz = np.array(object_pos, dtype=float)
        stem_len = object_radius * 0.75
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
        stem_pos = object_xyz + np.array([0.0, 0.0, object_radius + stem_len * 0.5])
        stem_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=stem_visual,
            basePosition=stem_pos.tolist(),
            baseOrientation=p.getQuaternionFromEuler([0.18, -0.10, 0.0]),
        )
        p.changeVisualShape(stem_id, -1, rgbaColor=[0.02, 0.66, 0.12, 1.0])
        self.tomato_part_ids.append(stem_id)

        leaf_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[leaf_len * 0.5, leaf_width * 0.5, leaf_thickness * 0.5],
            rgbaColor=[0.00, 0.52, 0.08, 1.0],
        )
        leaf_z = object_radius * 1.04
        for i in range(leaf_count):
            angle = 2.0 * math.pi * i / leaf_count
            radial = np.array([math.cos(angle), math.sin(angle), 0.0])
            leaf_pos = object_xyz + radial * (object_radius * 0.24)
            leaf_pos[2] += leaf_z
            leaf_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=leaf_visual,
                basePosition=leaf_pos.tolist(),
                baseOrientation=p.getQuaternionFromEuler([0.0, 0.55, angle]),
            )
            p.changeVisualShape(leaf_id, -1, rgbaColor=[0.00, 0.52, 0.08, 1.0])
            self.tomato_part_ids.append(leaf_id)

    def _add_tomato_tf(self, object_pos: tuple[float, float, float], object_radius: float) -> None:
        origin = np.zeros(3, dtype=float)
        axis_len = object_radius * 2.2
        axes = [
            (np.array([axis_len, 0.0, 0.0]), [1.0, 0.0, 0.0], "X"),
            (np.array([0.0, axis_len, 0.0]), [0.0, 0.8, 0.0], "Y"),
            (np.array([0.0, 0.0, axis_len]), [0.0, 0.25, 1.0], "Z"),
        ]
        for direction, color, label in axes:
            end = origin + direction
            p.addUserDebugLine(
                origin.tolist(),
                end.tolist(),
                color,
                lineWidth=4.0,
                lifeTime=0,
                parentObjectUniqueId=self.object_id,
                parentLinkIndex=-1,
            )
            p.addUserDebugText(
                label,
                (end + direction * 0.08).tolist(),
                textColorRGB=color,
                textSize=1.1,
                lifeTime=0,
                parentObjectUniqueId=self.object_id,
                parentLinkIndex=-1,
            )

        z_label_pos = (origin + np.array([0.0, 0.0, axis_len * 1.35])).tolist()
        p.addUserDebugText(
            "tomato_tf: +Z stem",
            z_label_pos,
            textColorRGB=[0.0, 0.25, 1.0],
            textSize=1.0,
            lifeTime=0,
            parentObjectUniqueId=self.object_id,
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
    parser.add_argument("--robot-urdf", type=Path, default=DEFAULT_ROBOT_URDF)
    parser.add_argument("--ee-link", default="tool0")
    parser.add_argument("--object-pos", type=float, nargs=3, default=[0.65, -0.25, 0.34])
    parser.add_argument("--object-radius", type=float, default=0.04)
    parser.add_argument("--clearance", type=float, default=0.05)
    parser.add_argument("--tool-length", type=float, default=0.15, help="Stick length attached to tool0 in meters.")
    parser.add_argument("--tool-radius", type=float, default=0.006, help="Stick radius in meters.")
    parser.add_argument(
        "--gripper-z-rot-deg",
        type=float,
        default=0.0,
        help="Initial gripper rotation around the rod local Z axis at the stick tip.",
    )
    parser.add_argument(
        "--animate-gripper",
        action="store_true",
        help="Repeat gripper rotation between -90 and +90 degrees around the rod local Z axis.",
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
        help="Roll angle around tool0 +X while keeping the stick pointed at the object.",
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
        help="Run the old stick-tip approach test instead of moving grasp_tf onto the tomato.",
    )
    parser.add_argument(
        "--manual-gripper-rotation",
        action="store_true",
        help="Use --gripper-z-rot-deg or the GUI slider instead of auto-aligning the blue finger to the tomato stem.",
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
    env = URApproachEnv(
        robot_urdf=args.robot_urdf,
        ee_link_name=args.ee_link,
        gui=args.gui,
        tool_length=args.tool_length,
        tool_radius=args.tool_radius,
        gripper_z_rotation=math.radians(args.gripper_z_rot_deg),
        animate_gripper=args.animate_gripper,
        gripper_anim_period=args.gripper_anim_period,
        align_blue_to_stem=not args.manual_gripper_rotation,
    )
    try:
        env.connect()
        env.reset(args.object_pos, args.object_radius)
        if args.approach_only:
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
        else:
            result = env.grasp_object(
                object_pos=args.object_pos,
                steps=args.steps,
                sim_steps_per_waypoint=args.sim_steps_per_waypoint,
                target_tolerance=args.target_tolerance,
                approach_roll=math.radians(args.approach_roll_deg),
            )
            print(f"grasped: {result.grasped}")
            print(f"final_grasp_error_m: {result.final_grasp_error:.4f}")
            print(f"grasp_position: {np.round(result.grasp_position, 4).tolist()}")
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
        print(f"gripper_z_rot_deg: {math.degrees(env.gripper_z_rotation):.1f}")
        print(f"align_blue_to_stem: {env.align_blue_to_stem and not args.approach_only and not args.animate_gripper}")
        print(f"animate_gripper: {args.animate_gripper}")
        if args.gui:
            print("GUI is open. Press Ctrl+C in this terminal to exit.")
            while True:
                env._step_simulation()
                time.sleep(env.time_step)
    finally:
        env.close()


if __name__ == "__main__":
    main()
