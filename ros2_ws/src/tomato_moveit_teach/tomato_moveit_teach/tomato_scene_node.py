import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from tomato_moveit_teach.geometry import orientation_from_z_axis, quaternion_from_matrix, target_stem_axis


class TomatoSceneNode(Node):
    def __init__(self) -> None:
        super().__init__("tomato_scene_node")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("tomato_frame", "tomato_tf")
        self.declare_parameter("object_position", [0.455, -0.175, 0.34])
        self.declare_parameter("object_radius", 0.036)
        self.declare_parameter("tomato_z_spin_deg", -40.0)

        self.base_frame = str(self.get_parameter("base_frame").value)
        self.tomato_frame = str(self.get_parameter("tomato_frame").value)
        self.object_position = np.array(self.get_parameter("object_position").value, dtype=float)
        self.object_radius = float(self.get_parameter("object_radius").value)
        self.tomato_z_spin_deg = float(self.get_parameter("tomato_z_spin_deg").value)
        self.stem_axis = target_stem_axis(self.object_position)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.marker_pub = self.create_publisher(MarkerArray, "tomato_markers", 10)
        self.timer = self.create_timer(0.05, self.publish_scene)
        self.get_logger().info(
            f"Publishing {self.tomato_frame} at {self.object_position.tolist()} in {self.base_frame}, "
            f"tomato_z_spin_deg={self.tomato_z_spin_deg:.1f}"
        )

    def publish_scene(self) -> None:
        now = self.get_clock().now().to_msg()
        transform = TransformStamped()
        transform.header.stamp = now
        transform.header.frame_id = self.base_frame
        transform.child_frame_id = self.tomato_frame
        transform.transform.translation.x = float(self.object_position[0])
        transform.transform.translation.y = float(self.object_position[1])
        transform.transform.translation.z = float(self.object_position[2])
        tomato_x_axis, tomato_y_axis, tomato_z_axis = self._tomato_frame_axes()
        qx, qy, qz, qw = quaternion_from_matrix(np.column_stack((tomato_x_axis, tomato_y_axis, tomato_z_axis)))
        transform.transform.rotation.x = qx
        transform.transform.rotation.y = qy
        transform.transform.rotation.z = qz
        transform.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(transform)
        self.marker_pub.publish(self._markers(now))

    def _markers(self, stamp) -> MarkerArray:
        markers = MarkerArray()
        marker_id = 0
        markers.markers.append(
            self._sphere_marker(
                marker_id,
                stamp,
                "target_tomato",
                self.object_position,
                self.object_radius,
                [0.92, 0.05, 0.035, 1.0],
            )
        )
        marker_id += 1

        markers.markers.append(self._tomato_positive_x_ring_marker(marker_id, stamp))
        marker_id += 1

        main_start = self.object_position + np.array(
            [-self.object_radius * 0.75, self.object_radius * 1.35, -self.object_radius * 6.00]
        )
        main_end = self.object_position + np.array(
            [-self.object_radius * 0.35, self.object_radius * 1.15, self.object_radius * 6.80]
        )
        markers.markers.append(
            self._cylinder_marker(marker_id, stamp, "main_vine", main_start, main_end, self.object_radius * 0.15)
        )
        marker_id += 1

        node_z = float(self.object_position[2] + self.object_radius * 1.25)
        branch_start = self._point_on_segment_at_z(main_start, main_end, node_z)
        calyx_tip = self.object_position + self.stem_axis * (self.object_radius * 1.26 + 0.01)
        markers.markers.append(
            self._cylinder_marker(
                marker_id,
                stamp,
                "target_branch",
                branch_start,
                calyx_tip,
                self.object_radius * 0.06,
            )
        )
        marker_id += 1

        stem_start = self.object_position + self.stem_axis * self.object_radius
        stem_end = calyx_tip
        markers.markers.append(
            self._cylinder_marker(
                marker_id,
                stamp,
                "target_calyx_stem",
                stem_start,
                stem_end,
                self.object_radius * 0.11,
                [0.02, 0.66, 0.12, 1.0],
            )
        )
        marker_id += 1

        for leaf_index in range(6):
            markers.markers.append(self._leaf_marker(marker_id, stamp, leaf_index))
            marker_id += 1
        return markers

    def _sphere_marker(self, marker_id, stamp, ns, pos, radius, color) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.base_frame
        marker.header.stamp = stamp
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(pos[0])
        marker.pose.position.y = float(pos[1])
        marker.pose.position.z = float(pos[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = radius * 2.0
        marker.scale.y = radius * 2.0
        marker.scale.z = radius * 2.0
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        return marker

    def _tomato_positive_x_ring_marker(self, marker_id, stamp) -> Marker:
        tomato_x_axis, tomato_y_axis, tomato_z_axis = self._tomato_frame_axes()
        center = self.object_position + tomato_x_axis * self.object_radius * 1.018
        ring_radius = self.object_radius * 0.18

        marker = Marker()
        marker.header.frame_id = self.base_frame
        marker.header.stamp = stamp
        marker.ns = "tomato_positive_x_surface"
        marker.id = marker_id
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.object_radius * 0.045
        marker.color.r = 0.42
        marker.color.g = 0.02
        marker.color.b = 0.95
        marker.color.a = 1.0

        segment_count = 40
        for index in range(segment_count + 1):
            angle = 2.0 * math.pi * index / segment_count
            point = center + ring_radius * (
                math.cos(angle) * tomato_y_axis + math.sin(angle) * tomato_z_axis
            )
            marker.points.append(Point(x=float(point[0]), y=float(point[1]), z=float(point[2])))
        return marker

    def _cylinder_marker(self, marker_id, stamp, ns, start, end, radius, color=None) -> Marker:
        if color is None:
            color = [0.24, 0.40, 0.18, 1.0]
        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)
        axis = end - start
        length = float(np.linalg.norm(axis))
        marker = Marker()
        marker.header.frame_id = self.base_frame
        marker.header.stamp = stamp
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.pose.position.x = float((start[0] + end[0]) * 0.5)
        marker.pose.position.y = float((start[1] + end[1]) * 0.5)
        marker.pose.position.z = float((start[2] + end[2]) * 0.5)
        qx, qy, qz, qw = orientation_from_z_axis(axis)
        marker.pose.orientation.x = qx
        marker.pose.orientation.y = qy
        marker.pose.orientation.z = qz
        marker.pose.orientation.w = qw
        marker.scale.x = radius * 2.0
        marker.scale.y = radius * 2.0
        marker.scale.z = length
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        return marker

    def _leaf_marker(self, marker_id, stamp, leaf_index) -> Marker:
        basis_x, basis_y, axis = self._tomato_frame_axes()
        angle = 2.0 * math.pi * leaf_index / 6.0
        radial = math.cos(angle) * basis_x + math.sin(angle) * basis_y
        center = self.object_position + axis * (self.object_radius * 1.04) + radial * (self.object_radius * 0.24)

        marker = Marker()
        marker.header.frame_id = self.base_frame
        marker.header.stamp = stamp
        marker.ns = "target_calyx_leaf"
        marker.id = marker_id
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = float(center[0])
        marker.pose.position.y = float(center[1])
        marker.pose.position.z = float(center[2])
        qx, qy, qz, qw = orientation_from_z_axis(axis)
        marker.pose.orientation.x = qx
        marker.pose.orientation.y = qy
        marker.pose.orientation.z = qz
        marker.pose.orientation.w = qw
        marker.scale.x = self.object_radius * 0.72
        marker.scale.y = self.object_radius * 0.20
        marker.scale.z = self.object_radius * 0.08
        marker.color.r = 0.0
        marker.color.g = 0.52
        marker.color.b = 0.08
        marker.color.a = 1.0
        return marker

    def _point_on_segment_at_z(self, start, end, z_value):
        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)
        z_delta = float(end[2] - start[2])
        if abs(z_delta) < 1e-6:
            return (start + end) * 0.5
        t = float(np.clip((z_value - start[2]) / z_delta, 0.0, 1.0))
        return (1.0 - t) * start + t * end

    def _tomato_frame_axes(self):
        tomato_z_axis = np.array(self.stem_axis, dtype=float)
        tomato_z_axis /= np.linalg.norm(tomato_z_axis)
        x_hint = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(tomato_z_axis, x_hint))) > 0.95:
            x_hint = np.array([0.0, 1.0, 0.0])
        tomato_y_axis = np.cross(tomato_z_axis, x_hint)
        tomato_y_axis /= np.linalg.norm(tomato_y_axis)
        tomato_x_axis = np.cross(tomato_y_axis, tomato_z_axis)
        tomato_x_axis /= np.linalg.norm(tomato_x_axis)
        spin_rad = math.radians(self.tomato_z_spin_deg)
        c = math.cos(spin_rad)
        s = math.sin(spin_rad)
        spun_x_axis = c * tomato_x_axis + s * tomato_y_axis
        spun_y_axis = -s * tomato_x_axis + c * tomato_y_axis
        spun_x_axis /= np.linalg.norm(spun_x_axis)
        spun_y_axis /= np.linalg.norm(spun_y_axis)
        tomato_x_axis = spun_x_axis
        tomato_y_axis = spun_y_axis
        return tomato_x_axis, tomato_y_axis, tomato_z_axis


def main() -> None:
    rclpy.init()
    node = TomatoSceneNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
