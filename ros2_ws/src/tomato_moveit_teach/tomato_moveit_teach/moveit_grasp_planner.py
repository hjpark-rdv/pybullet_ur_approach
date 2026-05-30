import math

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    MoveItErrorCodes,
    OrientationConstraint,
    PositionConstraint,
)
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

from tomato_moveit_teach.geometry import quaternion_from_matrix, target_stem_axis


PALM_DEPTH = 0.012
FINGER_LEN = 0.075
OPENING = 0.095
FINGER_THICKNESS = 0.007
GRASP_Z = PALM_DEPTH + FINGER_LEN * 0.62
FINGERTIP_Z = PALM_DEPTH + FINGER_LEN


class MoveItGraspPlanner(Node):
    def __init__(self, node_name: str = "moveit_grasp_planner") -> None:
        super().__init__(node_name)
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("move_group_action", "/move_action")
        self.declare_parameter("group_name", "ur5_harvest")
        self.declare_parameter("target_link", "grasp_tf")
        self.declare_parameter("object_position", [0.455, -0.175, 0.34])
        self.declare_parameter("object_radius", 0.036)
        self.declare_parameter("tomato_z_spin_deg", -40.0)
        self.declare_parameter("position_tolerance", 0.008)
        self.declare_parameter("orientation_tolerance_deg", 14.0)
        self.declare_parameter("allowed_planning_time", 8.0)
        self.declare_parameter("planning_attempts", 8)
        self.declare_parameter("velocity_scale", 0.35)
        self.declare_parameter("acceleration_scale", 0.35)
        self.declare_parameter("execute", False)
        self.declare_parameter("try_both_approach_sides", True)
        self.declare_parameter("target_tolerance", 0.008)
        self.declare_parameter("blue_alignment_tolerance_deg", 12.0)
        self.declare_parameter("min_grasp_tf_z_above_center", 0.005)
        self.declare_parameter("min_tool_tip_z_above_center", 0.005)

        self.base_frame = str(self.get_parameter("base_frame").value)
        self.group_name = str(self.get_parameter("group_name").value)
        self.target_link = str(self.get_parameter("target_link").value)
        self.object_position = np.array(self.get_parameter("object_position").value, dtype=float)
        self.object_radius = float(self.get_parameter("object_radius").value)
        self.tomato_z_spin_deg = float(self.get_parameter("tomato_z_spin_deg").value)
        self.position_tolerance = float(self.get_parameter("position_tolerance").value)
        self.orientation_tolerance = math.radians(float(self.get_parameter("orientation_tolerance_deg").value))
        self.execute = bool(self.get_parameter("execute").value)

        self.client = ActionClient(self, MoveGroup, str(self.get_parameter("move_group_action").value))

    def plan(self) -> bool:
        self.get_logger().info("Waiting for MoveIt move_group action server...")
        if not self.client.wait_for_server(timeout_sec=15.0):
            self.get_logger().error("MoveIt action server was not found. Is teach.launch.py running?")
            return False

        approach_signs = [1.0, -1.0] if bool(self.get_parameter("try_both_approach_sides").value) else [1.0]
        for approach_sign in approach_signs:
            candidate = self._target_pose_candidate(approach_sign)
            target_pose = candidate["pose"]
            self.get_logger().info(
                "Planning to "
                f"{self.target_link} approach_sign={approach_sign:+.0f} "
                f"xyz=({target_pose.position.x:.4f}, "
                f"{target_pose.position.y:.4f}, {target_pose.position.z:.4f}), "
                f"tool_tip_z_above_center={candidate['tool_tip_z_above_center']:.4f}, "
                f"grasp_tf_z_above_center={candidate['grasp_tf_z_above_center']:.4f}, "
                f"x_axis_offset={candidate['tool_tip_x_axis_offset']:.4f}, "
                f"blue_contact_err={candidate['blue_contact_error']:.4f}, "
                f"orange_contact_err={candidate['orange_contact_error']:.4f}, "
                f"blue_align_deg={candidate['blue_alignment_angle_deg']:.2f}, "
                f"execute={self.execute}"
            )
            rejection_reasons = self._candidate_rejection_reasons(candidate)
            if rejection_reasons:
                self.get_logger().warn(
                    "Skipping candidate because " + "; ".join(rejection_reasons)
                )
                continue
            if self._plan_to_pose(target_pose):
                return True

        return False

    def _plan_to_pose(self, target_pose: Pose) -> bool:
        goal = MoveGroup.Goal()
        goal.request.group_name = self.group_name
        goal.request.pipeline_id = "ompl"
        goal.request.planner_id = "RRTConnectkConfigDefault"
        goal.request.num_planning_attempts = int(self.get_parameter("planning_attempts").value)
        goal.request.allowed_planning_time = float(self.get_parameter("allowed_planning_time").value)
        goal.request.max_velocity_scaling_factor = float(self.get_parameter("velocity_scale").value)
        goal.request.max_acceleration_scaling_factor = float(self.get_parameter("acceleration_scale").value)
        goal.request.start_state.is_diff = True
        goal.request.workspace_parameters.header.frame_id = self.base_frame
        goal.request.workspace_parameters.min_corner.x = -1.0
        goal.request.workspace_parameters.min_corner.y = -1.0
        goal.request.workspace_parameters.min_corner.z = -0.05
        goal.request.workspace_parameters.max_corner.x = 1.0
        goal.request.workspace_parameters.max_corner.y = 1.0
        goal.request.workspace_parameters.max_corner.z = 1.3
        goal.request.goal_constraints.append(self._pose_constraint(target_pose))

        goal.planning_options.plan_only = not self.execute
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 2
        goal.planning_options.replan_delay = 0.2

        future = self.client.send_goal_async(goal, feedback_callback=self._feedback)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("MoveIt rejected the planning goal.")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        action_result = result_future.result()
        if action_result is None:
            self.get_logger().error("MoveIt returned no result.")
            return False

        result = action_result.result
        trajectory = result.executed_trajectory if self.execute else result.planned_trajectory
        point_count = len(trajectory.joint_trajectory.points)
        joint_names = ", ".join(trajectory.joint_trajectory.joint_names)
        success = result.error_code.val == MoveItErrorCodes.SUCCESS
        self.get_logger().info(
            f"MoveIt result success={success} error_code={result.error_code.val} "
            f"planning_time={result.planning_time:.3f}s points={point_count} joints=[{joint_names}]"
        )
        return success

    def _feedback(self, feedback_msg) -> None:
        state = getattr(feedback_msg.feedback, "state", "")
        if state:
            self.get_logger().info(f"MoveIt state: {state}")

    def _pose_constraint(self, target_pose: Pose) -> Constraints:
        constraints = Constraints()
        constraints.name = "tomato_grasp_pose"

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.SPHERE
        primitive.dimensions = [self.position_tolerance]

        region = BoundingVolume()
        region.primitives.append(primitive)
        region.primitive_poses.append(self._position_only_pose(target_pose))

        position = PositionConstraint()
        position.header.frame_id = self.base_frame
        position.link_name = self.target_link
        position.constraint_region = region
        position.weight = 1.0
        constraints.position_constraints.append(position)

        orientation = OrientationConstraint()
        orientation.header.frame_id = self.base_frame
        orientation.link_name = self.target_link
        orientation.orientation = target_pose.orientation
        orientation.absolute_x_axis_tolerance = self.orientation_tolerance
        orientation.absolute_y_axis_tolerance = self.orientation_tolerance
        orientation.absolute_z_axis_tolerance = self.orientation_tolerance
        orientation.parameterization = OrientationConstraint.ROTATION_VECTOR
        orientation.weight = 1.0
        constraints.orientation_constraints.append(orientation)
        return constraints

    def _candidate_rejection_reasons(self, candidate: dict[str, object]) -> list[str]:
        reasons: list[str] = []
        target_tolerance = float(self.get_parameter("target_tolerance").value)
        x_axis_tolerance = min(target_tolerance, self.object_radius * 0.15)
        blue_alignment_tolerance = float(self.get_parameter("blue_alignment_tolerance_deg").value)
        min_grasp_z = float(self.get_parameter("min_grasp_tf_z_above_center").value)
        min_tool_tip_z = float(self.get_parameter("min_tool_tip_z_above_center").value)

        if float(candidate["grasp_tf_z_above_center"]) < min_grasp_z:
            reasons.append(
                f"grasp_tf is below required world-Z height "
                f"({candidate['grasp_tf_z_above_center']:.4f} < {min_grasp_z:.4f})"
            )
        if float(candidate["tool_tip_z_above_center"]) < min_tool_tip_z:
            reasons.append(
                f"tool_tip is below required world-Z height "
                f"({candidate['tool_tip_z_above_center']:.4f} < {min_tool_tip_z:.4f})"
            )
        if float(candidate["tool_tip_target_error"]) > target_tolerance:
            reasons.append(
                f"tool_tip target error is too large "
                f"({candidate['tool_tip_target_error']:.4f} > {target_tolerance:.4f})"
            )
        if float(candidate["tool_tip_x_axis_offset"]) > x_axis_tolerance:
            reasons.append(
                f"tool_tip is not on tomato X axis "
                f"({candidate['tool_tip_x_axis_offset']:.4f} > {x_axis_tolerance:.4f})"
            )
        if float(candidate["blue_alignment_angle_deg"]) > blue_alignment_tolerance:
            reasons.append(
                f"blue finger is not facing the calyx "
                f"({candidate['blue_alignment_angle_deg']:.2f}deg > {blue_alignment_tolerance:.2f}deg)"
            )
        if float(candidate["blue_contact_error"]) > target_tolerance:
            reasons.append(
                f"blue fingertip contact error is too large "
                f"({candidate['blue_contact_error']:.4f} > {target_tolerance:.4f})"
            )
        if float(candidate["orange_contact_error"]) > target_tolerance:
            reasons.append(
                f"orange fingertip contact error is too large "
                f"({candidate['orange_contact_error']:.4f} > {target_tolerance:.4f})"
            )
        return reasons

    def _target_pose_candidate(self, approach_sign: float) -> dict[str, object]:
        tomato_x, tomato_y, tomato_z = self._tomato_frame_axes()
        tomato_rotation = np.column_stack((tomato_x, tomato_y, tomato_z))
        gripper_x = -tomato_z
        gripper_z = float(approach_sign) * tomato_x
        gripper_y = np.cross(gripper_z, gripper_x)
        gripper_y /= np.linalg.norm(gripper_y)
        gripper_z = np.cross(gripper_x, gripper_y)
        gripper_z /= np.linalg.norm(gripper_z)
        rotation = np.column_stack((gripper_x, gripper_y, gripper_z))
        qx, qy, qz, qw = quaternion_from_matrix(rotation)

        target_position = self.object_position - gripper_z * (FINGERTIP_Z - GRASP_Z)
        pose = Pose()
        pose.position.x = float(target_position[0])
        pose.position.y = float(target_position[1])
        pose.position.z = float(target_position[2])
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw

        metrics = self._candidate_metrics(target_position, rotation, tomato_rotation)
        return {
            "pose": pose,
            **metrics,
        }

    def _candidate_metrics(
        self,
        grasp_tf_position: np.ndarray,
        gripper_rotation: np.ndarray,
        tomato_rotation: np.ndarray,
    ) -> dict[str, object]:
        tool_tip_offset = np.array([0.0, 0.0, -GRASP_Z], dtype=float)
        tool_tip_position = grasp_tf_position + gripper_rotation @ tool_tip_offset
        tool_tip_local = tomato_rotation.T @ (tool_tip_position - self.object_position)
        tool_tip_target_local = np.array([tool_tip_local[0], 0.0, 0.0], dtype=float)
        tool_tip_target_position = self.object_position + tomato_rotation @ tool_tip_target_local

        blue_tip_offset, orange_tip_offset = self._grasp_tf_to_inner_fingertip_offsets()
        blue_tip_position = grasp_tf_position + gripper_rotation @ blue_tip_offset
        orange_tip_position = grasp_tf_position + gripper_rotation @ orange_tip_offset

        contact_half_span = self._tomato_contact_half_span()
        blue_contact_target = self.object_position + tomato_rotation @ np.array([0.0, 0.0, contact_half_span])
        orange_contact_target = self.object_position + tomato_rotation @ np.array([0.0, 0.0, -contact_half_span])
        local_gripper_rotation = tomato_rotation.T @ gripper_rotation
        blue_alignment = float(np.dot(-local_gripper_rotation[:, 0], np.array([0.0, 0.0, 1.0])))
        blue_alignment = float(np.clip(blue_alignment, -1.0, 1.0))

        return {
            "tool_tip_position": tool_tip_position,
            "tool_tip_target_position": tool_tip_target_position,
            "tool_tip_z_above_center": float(tool_tip_position[2] - self.object_position[2]),
            "grasp_tf_z_above_center": float(grasp_tf_position[2] - self.object_position[2]),
            "tool_tip_target_error": float(np.linalg.norm(tool_tip_position - tool_tip_target_position)),
            "tool_tip_x_axis_offset": float(np.linalg.norm(tool_tip_local[1:])),
            "blue_contact_error": float(np.linalg.norm(blue_tip_position - blue_contact_target)),
            "orange_contact_error": float(np.linalg.norm(orange_tip_position - orange_contact_target)),
            "blue_alignment": blue_alignment,
            "blue_alignment_angle_deg": float(math.degrees(math.acos(blue_alignment))),
        }

    def _grasp_tf_to_inner_fingertip_offsets(self) -> tuple[np.ndarray, np.ndarray]:
        half_opening = OPENING * 0.5
        cap_inner_half_width = FINGER_THICKNESS * 0.8
        tip_z_from_grasp_tf = FINGERTIP_Z - GRASP_Z
        blue_tip = np.array([-half_opening + cap_inner_half_width, 0.0, tip_z_from_grasp_tf], dtype=float)
        orange_tip = np.array([half_opening - cap_inner_half_width, 0.0, tip_z_from_grasp_tf], dtype=float)
        return blue_tip, orange_tip

    def _tomato_contact_half_span(self) -> float:
        blue_tip, orange_tip = self._grasp_tf_to_inner_fingertip_offsets()
        gripper_half_span = float((orange_tip[0] - blue_tip[0]) * 0.5)
        return min(gripper_half_span, self.object_radius * 1.06)

    def _position_only_pose(self, source: Pose) -> Pose:
        pose = Pose()
        pose.position = source.position
        pose.orientation.w = 1.0
        return pose

    def _tomato_frame_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tomato_z_axis = target_stem_axis(self.object_position)
        x_hint = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(np.dot(tomato_z_axis, x_hint))) > 0.95:
            x_hint = np.array([0.0, 1.0, 0.0], dtype=float)
        tomato_y_axis = np.cross(tomato_z_axis, x_hint)
        tomato_y_axis /= np.linalg.norm(tomato_y_axis)
        tomato_x_axis = np.cross(tomato_y_axis, tomato_z_axis)
        tomato_x_axis /= np.linalg.norm(tomato_x_axis)

        spin_rad = math.radians(self.tomato_z_spin_deg)
        spun_x_axis = math.cos(spin_rad) * tomato_x_axis + math.sin(spin_rad) * tomato_y_axis
        spun_y_axis = -math.sin(spin_rad) * tomato_x_axis + math.cos(spin_rad) * tomato_y_axis
        spun_x_axis /= np.linalg.norm(spun_x_axis)
        spun_y_axis /= np.linalg.norm(spun_y_axis)
        return spun_x_axis, spun_y_axis, tomato_z_axis


def main() -> None:
    rclpy.init()
    node = MoveItGraspPlanner()
    try:
        success = node.plan()
        if not success:
            raise SystemExit(1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
