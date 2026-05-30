import math
from typing import Mapping

import rclpy
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, Constraints, JointConstraint, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

from tomato_moveit_teach.moveit_grasp_planner import FINGERTIP_Z, GRASP_Z, MoveItGraspPlanner


class MoveItHarvestSequence(MoveItGraspPlanner):
    def __init__(self) -> None:
        super().__init__(node_name="moveit_harvest_sequence")
        self.declare_parameter("controller_action_name", "/fake_ur5_controller/follow_joint_trajectory")
        self.declare_parameter("attached_object_id", "harvested_tomato")
        self.declare_parameter("attach_link", "grasp_tf")
        self.declare_parameter(
            "touch_links",
            [
                "tool_gripper_spin_link",
                "tool_gripper_link",
                "tool_rod_link",
                "tool_tip_link",
                "grasp_tf",
                "wrist_3_link",
            ],
        )
        self.declare_parameter("rotate_duration", 1.5)
        self.declare_parameter("place_allowed_planning_time", 8.0)
        self.declare_parameter("place_planning_attempts", 8)
        self.declare_parameter("place_remove_after_detach", True)
        self.declare_parameter("remove_target_tomato_service", "remove_target_tomato")
        self.declare_parameter("auto_rotation_direction", True)
        self.declare_parameter("left_stem_rotation_deg", 90.0)
        self.declare_parameter("right_stem_rotation_deg", -90.0)
        self.declare_parameter(
            "place_joint_names",
            [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
                "tool_gripper_z_joint",
            ],
        )
        self.declare_parameter("place_joint_positions", [0.0, -1.2, 1.35, -1.65, -1.5708, 0.0, 0.0])

        self.controller_client = ActionClient(
            self,
            FollowJointTrajectory,
            str(self.get_parameter("controller_action_name").value),
        )
        self.apply_scene_client = self.create_client(ApplyPlanningScene, "apply_planning_scene")
        self.remove_target_client = self.create_client(
            Trigger,
            str(self.get_parameter("remove_target_tomato_service").value),
        )
        self.joint_state_by_name: dict[str, float] = {}
        self.create_subscription(JointState, "joint_states", self._joint_state_callback, 10)

    def run_sequence(self) -> bool:
        self.execute = True
        candidate = self._approach_to_grasp()
        if candidate is None:
            return False

        if not self._attach_tomato(candidate):
            return False

        rotation_delta = self._harvest_rotation_delta()
        if not self._rotate_gripper_joint(rotation_delta):
            return False

        if not self._move_to_place_joints():
            return False

        if not self._detach_tomato():
            return False

        if not self._remove_harvested_target_marker():
            return False

        self.get_logger().info("Harvest sequence complete.")
        return True

    def _approach_to_grasp(self) -> dict[str, object] | None:
        self.get_logger().info("Waiting for MoveIt move_group action server...")
        if not self.client.wait_for_server(timeout_sec=15.0):
            self.get_logger().error("MoveIt action server was not found. Is teach.launch.py running?")
            return None

        approach_signs = [1.0, -1.0] if bool(self.get_parameter("try_both_approach_sides").value) else [1.0]
        for approach_sign in approach_signs:
            candidate = self._target_pose_candidate(approach_sign)
            target_pose = candidate["pose"]
            self.get_logger().info(
                "Harvest approach candidate "
                f"approach_sign={approach_sign:+.0f} "
                f"xyz=({target_pose.position.x:.4f}, {target_pose.position.y:.4f}, {target_pose.position.z:.4f}), "
                f"tool_tip_z_above_center={candidate['tool_tip_z_above_center']:.4f}, "
                f"grasp_tf_z_above_center={candidate['grasp_tf_z_above_center']:.4f}, "
                f"x_axis_offset={candidate['tool_tip_x_axis_offset']:.4f}, "
                f"blue_contact_err={candidate['blue_contact_error']:.4f}, "
                f"orange_contact_err={candidate['orange_contact_error']:.4f}, "
                f"blue_align_deg={candidate['blue_alignment_angle_deg']:.2f}"
            )
            rejection_reasons = self._candidate_rejection_reasons(candidate)
            if rejection_reasons:
                self.get_logger().warn("Skipping candidate because " + "; ".join(rejection_reasons))
                continue
            if self._plan_to_pose(target_pose):
                self.get_logger().info("Approach execution succeeded.")
                return candidate

        self.get_logger().error("No MoveIt grasp candidate satisfied the PyBullet-style grasp conditions.")
        return None

    def _attach_tomato(self, candidate: Mapping[str, object]) -> bool:
        object_id = str(self.get_parameter("attached_object_id").value)
        attach_link = str(self.get_parameter("attach_link").value)
        touch_links = [str(link) for link in self.get_parameter("touch_links").value]

        collision_object = CollisionObject()
        collision_object.id = object_id
        collision_object.header.frame_id = attach_link
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.SPHERE
        primitive.dimensions = [self.object_radius]
        collision_object.primitives.append(primitive)
        collision_object.primitive_poses.append(self._attached_tomato_local_pose(candidate))
        collision_object.operation = CollisionObject.ADD

        attached = AttachedCollisionObject()
        attached.link_name = attach_link
        attached.touch_links = touch_links
        attached.object = collision_object

        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(attached)

        success = self._apply_planning_scene(scene)
        if success:
            self.get_logger().info(f"Attached {object_id} to {attach_link}.")
        return success

    def _attached_tomato_local_pose(self, candidate: Mapping[str, object]):
        pose = self._position_only_pose(candidate["pose"])
        pose.position.x = 0.0
        pose.position.y = 0.0
        pose.position.z = FINGERTIP_Z - GRASP_Z
        return pose

    def _rotate_gripper_joint(self, delta_angle: float) -> bool:
        joint_name = "tool_gripper_z_joint"
        if not self._wait_for_joint_state(joint_name):
            return False
        if not self.controller_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("FollowJointTrajectory controller action server was not found.")
            return False

        current = float(self.joint_state_by_name.get(joint_name, 0.0))
        target = current + float(delta_angle)
        duration = max(0.1, float(self.get_parameter("rotate_duration").value))

        point = JointTrajectoryPoint()
        point.positions = [target]
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1_000_000_000)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [joint_name]
        goal.trajectory.points.append(point)

        self.get_logger().info(
            f"Rotating {joint_name}: {math.degrees(current):.1f}deg -> {math.degrees(target):.1f}deg"
        )
        future = self.controller_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Gripper rotation goal was rejected.")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        action_result = result_future.result()
        if action_result is None:
            self.get_logger().error("Gripper rotation returned no result.")
            return False
        result = action_result.result
        success = result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
        self.get_logger().info(f"Gripper rotation success={success} error_code={result.error_code}")
        return success

    def _move_to_place_joints(self) -> bool:
        joint_names = [str(name) for name in self.get_parameter("place_joint_names").value]
        joint_positions = [float(value) for value in self.get_parameter("place_joint_positions").value]
        joint_targets = dict(zip(joint_names, joint_positions))
        current_gripper = self.joint_state_by_name.get("tool_gripper_z_joint")
        if current_gripper is not None and "tool_gripper_z_joint" in joint_targets:
            joint_targets["tool_gripper_z_joint"] = float(current_gripper)

        constraints = Constraints()
        constraints.name = "place_home_joint_goal"
        for joint_name in joint_names:
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = joint_name
            joint_constraint.position = float(joint_targets[joint_name])
            joint_constraint.tolerance_above = 0.01
            joint_constraint.tolerance_below = 0.01
            joint_constraint.weight = 1.0
            constraints.joint_constraints.append(joint_constraint)

        goal = MoveGroup.Goal()
        goal.request.group_name = self.group_name
        goal.request.pipeline_id = "ompl"
        goal.request.planner_id = "RRTConnectkConfigDefault"
        goal.request.num_planning_attempts = int(self.get_parameter("place_planning_attempts").value)
        goal.request.allowed_planning_time = float(self.get_parameter("place_allowed_planning_time").value)
        goal.request.max_velocity_scaling_factor = float(self.get_parameter("velocity_scale").value)
        goal.request.max_acceleration_scaling_factor = float(self.get_parameter("acceleration_scale").value)
        goal.request.start_state.is_diff = True
        goal.request.goal_constraints.append(constraints)
        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 2
        goal.planning_options.replan_delay = 0.2

        self.get_logger().info("Moving to place/home joint pose with the tomato attached.")
        future = self.client.send_goal_async(goal, feedback_callback=self._feedback)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Place joint goal was rejected.")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        action_result = result_future.result()
        if action_result is None:
            self.get_logger().error("Place joint goal returned no result.")
            return False
        result = action_result.result
        success = result.error_code.val == 1
        self.get_logger().info(f"Place/home result success={success} error_code={result.error_code.val}")
        return success

    def _detach_tomato(self) -> bool:
        object_id = str(self.get_parameter("attached_object_id").value)
        attach_link = str(self.get_parameter("attach_link").value)

        collision_object = CollisionObject()
        collision_object.id = object_id
        collision_object.operation = CollisionObject.REMOVE

        attached = AttachedCollisionObject()
        attached.link_name = attach_link
        attached.object = collision_object

        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects.append(attached)

        if bool(self.get_parameter("place_remove_after_detach").value):
            world_remove = CollisionObject()
            world_remove.id = object_id
            world_remove.header.frame_id = self.base_frame
            world_remove.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(world_remove)

        success = self._apply_planning_scene(scene)
        if success:
            self.get_logger().info(f"Detached and removed {object_id}.")
        return success

    def _remove_harvested_target_marker(self) -> bool:
        if not self.remove_target_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().warn("remove_target_tomato service was not found; RViz tomato marker may remain visible.")
            return True
        future = self.remove_target_client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future)
        response = future.result()
        if response is None:
            self.get_logger().error("remove_target_tomato returned no response.")
            return False
        if not response.success:
            self.get_logger().error(f"remove_target_tomato failed: {response.message}")
            return False
        self.get_logger().info(response.message)
        return True

    def _harvest_rotation_delta(self) -> float:
        if not bool(self.get_parameter("auto_rotation_direction").value):
            return math.radians(float(self.get_parameter("right_stem_rotation_deg").value))
        stem_is_left = self._stem_is_left_of_tomato_from_robot_view()
        param_name = "left_stem_rotation_deg" if stem_is_left else "right_stem_rotation_deg"
        delta = math.radians(float(self.get_parameter(param_name).value))
        self.get_logger().info(
            f"Auto harvest rotation: stem_is_left={stem_is_left}, delta={math.degrees(delta):.1f}deg"
        )
        return delta

    def _stem_is_left_of_tomato_from_robot_view(self) -> bool:
        stem_axis = self._tomato_frame_axes()[2]
        stem_point = self.object_position + stem_axis * self.object_radius
        view_forward = self.object_position[:2].copy()
        norm = float((view_forward[0] ** 2 + view_forward[1] ** 2) ** 0.5)
        if norm < 1e-6:
            view_forward[0] = 1.0
            view_forward[1] = 0.0
        else:
            view_forward /= norm
        robot_left = [-float(view_forward[1]), float(view_forward[0])]
        stem_delta = stem_point[:2] - self.object_position[:2]
        return float(stem_delta[0] * robot_left[0] + stem_delta[1] * robot_left[1]) > 0.0

    def _apply_planning_scene(self, scene: PlanningScene) -> bool:
        if not self.apply_scene_client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error("ApplyPlanningScene service was not found.")
            return False
        request = ApplyPlanningScene.Request()
        request.scene = scene
        future = self.apply_scene_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        response = future.result()
        if response is None:
            self.get_logger().error("ApplyPlanningScene returned no response.")
            return False
        if not response.success:
            self.get_logger().error("ApplyPlanningScene failed.")
        return bool(response.success)

    def _joint_state_callback(self, msg: JointState) -> None:
        for name, position in zip(msg.name, msg.position):
            self.joint_state_by_name[str(name)] = float(position)

    def _wait_for_joint_state(self, joint_name: str, timeout_sec: float = 5.0) -> bool:
        deadline = self.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
        while rclpy.ok() and self.get_clock().now().nanoseconds < deadline:
            if joint_name in self.joint_state_by_name:
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        self.get_logger().error(f"Timed out waiting for joint state: {joint_name}")
        return False


def main() -> None:
    rclpy.init()
    node = MoveItHarvestSequence()
    try:
        success = node.run_sequence()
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
