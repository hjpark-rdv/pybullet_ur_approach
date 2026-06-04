import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray


DEFAULT_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
    "tool_bend_joint",
    "tool_gripper_z_joint",
]


class JointAngleMarker(Node):
    def __init__(self) -> None:
        super().__init__("joint_angle_marker")
        self.declare_parameter("reference_frame", "base_link")
        self.declare_parameter("topic", "joint_angle_markers")
        self.declare_parameter("joint_names", DEFAULT_JOINTS)
        self.declare_parameter("position", [-0.55, -0.55, 0.85])
        self.declare_parameter("text_height", 0.035)
        self.declare_parameter("publish_rate_hz", 10.0)

        topic = str(self.get_parameter("topic").value)
        self.publisher = self.create_publisher(MarkerArray, topic, 10)
        self.latest_joint_state: JointState | None = None
        self.create_subscription(JointState, "joint_states", self._joint_state_callback, 10)

        publish_rate = max(float(self.get_parameter("publish_rate_hz").value), 0.1)
        self.create_timer(1.0 / publish_rate, self._publish_marker)
        self.get_logger().info(f"Publishing current joint angle text markers on /{topic}")

    def _joint_state_callback(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def _publish_marker(self) -> None:
        marker_array = MarkerArray()
        marker = Marker()
        marker.header.frame_id = str(self.get_parameter("reference_frame").value)
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "joint_angles"
        marker.id = 0
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD

        position = [float(value) for value in self.get_parameter("position").value]
        marker.pose.position.x = position[0]
        marker.pose.position.y = position[1]
        marker.pose.position.z = position[2]
        marker.pose.orientation.w = 1.0
        marker.scale.z = float(self.get_parameter("text_height").value)
        marker.color.r = 0.96
        marker.color.g = 0.96
        marker.color.b = 0.86
        marker.color.a = 1.0
        marker.text = self._text()
        marker_array.markers.append(marker)
        self.publisher.publish(marker_array)

    def _text(self) -> str:
        joint_state = self.latest_joint_state
        if joint_state is None:
            return "Joint angles\nwaiting for /joint_states..."

        positions = {
            name: float(position)
            for name, position in zip(joint_state.name, joint_state.position)
        }
        lines = ["Joint angles"]
        for name in [str(value) for value in self.get_parameter("joint_names").value]:
            if name not in positions:
                lines.append(f"{self._short_name(name):>12s}: --")
                continue
            lines.append(f"{self._short_name(name):>12s}: {math.degrees(positions[name]):7.2f} deg")
        return "\n".join(lines)

    @staticmethod
    def _short_name(name: str) -> str:
        if name.endswith("_joint"):
            name = name[: -len("_joint")]
        return name.replace("shoulder_", "sh_").replace("wrist_", "wr_").replace("tool_gripper_z", "grip_spin")


def main() -> None:
    rclpy.init()
    node = JointAngleMarker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
