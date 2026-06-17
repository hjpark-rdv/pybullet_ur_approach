#!/usr/bin/env python3
"""MoveIt-free tomato vine and B-pose geometry for Isaac experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


DEFAULT_OBJECT_POS = np.array([0.455, -0.175, 0.34], dtype=float)
DEFAULT_OBJECT_RADIUS = 0.036
DEFAULT_TOMATO_RADIUS_SCALE = 0.5
DEFAULT_MAIN_VINE_VISUAL_LENGTH_SCALE = 5.0
DEFAULT_TAUGHT_TOMATO_Z_SPIN_DEG = -40.0
DEFAULT_RIGHT_TOMATO_Z_SPIN_OFFSET_DEG = -30.0
DEFAULT_LEFT_TOMATO_Z_SPIN_OFFSET_DEG = 250.0

PALM_DEPTH = 0.012
FINGER_LEN = 0.075 * 0.70
GRASP_Z = PALM_DEPTH + FINGER_LEN * 0.62
FINGERTIP_Z = PALM_DEPTH + FINGER_LEN


TOMATO_SPECS = (
    {"offset": (0.20, -0.35, 5.35), "stem_segment_len": 1.20, "target": False},
    {"offset": (0.45, 2.85, 4.25), "stem_segment_len": 1.30, "target": False},
    {"offset": (-0.15, -0.60, 2.95), "stem_segment_len": 1.20, "target": False},
    {"offset": (0.25, 2.55, 1.60), "stem_segment_len": 1.35, "target": False},
    {"offset": (0.0, 0.0, 0.0), "stem_segment_len": 1.35, "target": True},
    {"offset": (0.55, 2.80, -1.35), "stem_segment_len": 1.30, "target": False},
    {"offset": (-0.30, -0.45, -2.80), "stem_segment_len": 1.15, "target": False},
    {"offset": (0.25, 1.75, -4.70), "stem_segment_len": 1.10, "target": False},
)


def normalize(vector: Iterable[float]) -> np.ndarray:
    arr = np.array(vector, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError(f"Cannot normalize near-zero vector: {arr}")
    return arr / norm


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


def target_stem_axis(object_position: Iterable[float]) -> np.ndarray:
    tomato_pos = np.array(tuple(object_position), dtype=float)
    robot_direction_xy = -tomato_pos[:2]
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
    return normalize(stem_axis)


def rotation_distance_deg(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.array(a, dtype=float).T @ np.array(b, dtype=float)
    trace = float(np.trace(delta))
    cos_angle = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(cos_angle)))


def parallel_angle_deg(a: Iterable[float], b: Iterable[float], unsigned: bool = False) -> float:
    dot = float(np.dot(normalize(a), normalize(b)))
    if unsigned:
        dot = abs(dot)
    return float(math.degrees(math.acos(float(np.clip(dot, -1.0, 1.0)))))


@dataclass(frozen=True)
class TomatoEntry:
    index: int
    target: bool
    side: str
    position: np.ndarray
    branch_start: np.ndarray
    branch_elbow: np.ndarray
    calyx_tip: np.ndarray
    base_stem_axis: np.ndarray
    stem_axis: np.ndarray
    tomato_x: np.ndarray
    tomato_y: np.ndarray
    tomato_z: np.ndarray
    z_spin_deg: float
    main_vine_spin_deg: float

    @property
    def tomato_rotation(self) -> np.ndarray:
        return np.column_stack((self.tomato_x, self.tomato_y, self.tomato_z))

    def to_json(self) -> dict[str, object]:
        return {
            "index": self.index,
            "target": self.target,
            "side": self.side,
            "position": self.position.tolist(),
            "branch_start": self.branch_start.tolist(),
            "branch_elbow": self.branch_elbow.tolist(),
            "calyx_tip": self.calyx_tip.tolist(),
            "base_stem_axis": self.base_stem_axis.tolist(),
            "stem_axis": self.stem_axis.tolist(),
            "tomato_x": self.tomato_x.tolist(),
            "tomato_y": self.tomato_y.tolist(),
            "tomato_z": self.tomato_z.tolist(),
            "z_spin_deg": self.z_spin_deg,
            "main_vine_spin_deg": self.main_vine_spin_deg,
        }


@dataclass(frozen=True)
class BPose:
    tomato_index: int
    approach_sign: float
    gripper_x_sign: float
    c_position: np.ndarray
    b_position: np.ndarray
    rotation: np.ndarray
    pregrasp_distance: float

    @property
    def c_quaternion_xyzw(self) -> tuple[float, float, float, float]:
        return quaternion_from_matrix(self.rotation)

    @property
    def b_quaternion_xyzw(self) -> tuple[float, float, float, float]:
        return quaternion_from_matrix(self.rotation)

    def to_json(self) -> dict[str, object]:
        return {
            "tomato_index": self.tomato_index,
            "approach_sign": self.approach_sign,
            "gripper_x_sign": self.gripper_x_sign,
            "c_position": self.c_position.tolist(),
            "b_position": self.b_position.tolist(),
            "rotation_matrix": self.rotation.tolist(),
            "c_quaternion_xyzw": list(self.c_quaternion_xyzw),
            "b_quaternion_xyzw": list(self.b_quaternion_xyzw),
            "pregrasp_distance": self.pregrasp_distance,
        }


class TomatoVineGeometry:
    """Reproduces the current RViz tomato-vine layout without ROS/MoveIt."""

    def __init__(
        self,
        *,
        object_position: Iterable[float] = DEFAULT_OBJECT_POS,
        object_radius: float = DEFAULT_OBJECT_RADIUS,
        tomato_radius_scale: float = DEFAULT_TOMATO_RADIUS_SCALE,
        main_vine_visual_length_scale: float = DEFAULT_MAIN_VINE_VISUAL_LENGTH_SCALE,
        tomato_z_spin_deg: float = 0.0,
        taught_tomato_z_spin_deg: float = DEFAULT_TAUGHT_TOMATO_Z_SPIN_DEG,
        right_tomato_z_spin_offset_deg: float = DEFAULT_RIGHT_TOMATO_Z_SPIN_OFFSET_DEG,
        left_tomato_z_spin_offset_deg: float = DEFAULT_LEFT_TOMATO_Z_SPIN_OFFSET_DEG,
        scene_y_offset: float = 0.0,
        randomize_individual_stem_spin: bool = False,
        individual_stem_spin_seed: int = 0,
        individual_stem_spin_min_deg: float = 0.0,
        individual_stem_spin_max_deg: float = 360.0,
    ) -> None:
        self.base_object_position = np.array(object_position, dtype=float)
        self.object_radius = float(object_radius)
        self.tomato_radius_scale = float(tomato_radius_scale)
        self.tomato_radius = self.object_radius * self.tomato_radius_scale
        self.main_vine_visual_length_scale = float(main_vine_visual_length_scale)
        self.tomato_z_spin_deg = float(tomato_z_spin_deg)
        self.taught_tomato_z_spin_deg = float(taught_tomato_z_spin_deg)
        self.right_tomato_z_spin_offset_deg = float(right_tomato_z_spin_offset_deg)
        self.left_tomato_z_spin_offset_deg = float(left_tomato_z_spin_offset_deg)
        self.scene_y_offset = float(scene_y_offset)
        self.randomize_individual_stem_spin = bool(randomize_individual_stem_spin)
        self.individual_stem_spin_seed = int(individual_stem_spin_seed)
        self.individual_stem_spin_min_deg = float(individual_stem_spin_min_deg)
        self.individual_stem_spin_max_deg = float(individual_stem_spin_max_deg)
        self.main_start, self.main_end = self.vine_points()
        self.main_visual_start, self.main_visual_end = self.scaled_main_vine_points(
            self.main_start,
            self.main_end,
        )

    def scene_translation(self) -> np.ndarray:
        return np.array([0.0, -self.scene_y_offset, 0.0], dtype=float)

    def scene_position(self, position: Iterable[float]) -> np.ndarray:
        return np.array(position, dtype=float) + self.scene_translation()

    def vine_points(
        self,
        object_position: Iterable[float] | None = None,
        *,
        apply_scene_offset: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        if object_position is None:
            object_position = self.base_object_position
        object_position = np.array(object_position, dtype=float)
        if apply_scene_offset:
            object_position = self.scene_position(object_position)
        main_start = object_position + np.array(
            [-self.object_radius * 0.75, self.object_radius * 1.35, -self.object_radius * 6.00],
            dtype=float,
        )
        main_end = object_position + np.array(
            [-self.object_radius * 0.35, self.object_radius * 1.15, self.object_radius * 6.80],
            dtype=float,
        )
        return main_start, main_end

    def scaled_main_vine_points(
        self,
        main_start: Iterable[float],
        main_end: Iterable[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        start = np.array(main_start, dtype=float)
        end = np.array(main_end, dtype=float)
        center = (start + end) * 0.5
        half_axis = (end - start) * 0.5
        scale = max(float(self.main_vine_visual_length_scale), 1e-6)
        return center - half_axis * scale, center + half_axis * scale

    def main_vine_axis(self) -> np.ndarray:
        return normalize(self.main_end - self.main_start)

    def main_vine_spin_matrix(self, z_spin_deg: float | None = None) -> np.ndarray:
        axis = self.main_vine_axis()
        angle = math.radians(self.tomato_z_spin_deg if z_spin_deg is None else float(z_spin_deg))
        c = math.cos(angle)
        s = math.sin(angle)
        axis_cross = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ],
            dtype=float,
        )
        return c * np.eye(3) + s * axis_cross + (1.0 - c) * np.outer(axis, axis)

    def spin_vector_around_main_vine(
        self,
        vector: Iterable[float],
        z_spin_deg: float | None = None,
    ) -> np.ndarray:
        return self.main_vine_spin_matrix(z_spin_deg) @ np.array(vector, dtype=float)

    def spin_point_around_main_vine(
        self,
        point: Iterable[float],
        z_spin_deg: float | None = None,
    ) -> np.ndarray:
        point = np.array(point, dtype=float)
        return self.main_start + self.spin_vector_around_main_vine(point - self.main_start, z_spin_deg)

    @staticmethod
    def point_on_segment_at_z(start: Iterable[float], end: Iterable[float], z_value: float) -> np.ndarray:
        start = np.array(start, dtype=float)
        end = np.array(end, dtype=float)
        z_delta = float(end[2] - start[2])
        if abs(z_delta) < 1e-6:
            return (start + end) * 0.5
        t = float(np.clip((float(z_value) - start[2]) / z_delta, 0.0, 1.0))
        return (1.0 - t) * start + t * end

    def branch_start_for_down_angle(
        self,
        main_start: Iterable[float],
        main_end: Iterable[float],
        tomato_pos: Iterable[float],
        down_angle_deg: float,
    ) -> np.ndarray:
        start = np.array(main_start, dtype=float)
        end = np.array(main_end, dtype=float)
        tomato_pos = np.array(tomato_pos, dtype=float)
        z_min = float(min(start[2], end[2]))
        z_max = float(max(start[2], end[2]))
        slope = math.tan(math.radians(float(down_angle_deg)))

        def residual(z_value: float) -> float:
            point = self.point_on_segment_at_z(start, end, z_value)
            horizontal_distance = float(np.linalg.norm(point[:2] - tomato_pos[:2]))
            return float(point[2] - tomato_pos[2] - horizontal_distance * slope)

        low = max(z_min, float(tomato_pos[2]))
        high = z_max
        if residual(low) >= 0.0:
            return self.point_on_segment_at_z(start, end, low)
        if residual(high) <= 0.0:
            return self.point_on_segment_at_z(start, end, high)
        for _ in range(32):
            mid = (low + high) * 0.5
            if residual(mid) < 0.0:
                low = mid
            else:
                high = mid
        return self.point_on_segment_at_z(start, end, (low + high) * 0.5)

    @staticmethod
    def is_left_of_vine_from_robot(branch_anchor: Iterable[float], tomato_pos: Iterable[float]) -> bool:
        anchor_xy = np.array(branch_anchor, dtype=float)[:2]
        tomato_xy = np.array(tomato_pos, dtype=float)[:2]
        view_forward = anchor_xy.copy()
        if float(np.linalg.norm(view_forward)) < 1e-6:
            view_forward = tomato_xy.copy()
        if float(np.linalg.norm(view_forward)) < 1e-6:
            return False
        view_forward /= np.linalg.norm(view_forward)
        robot_left = np.array([-view_forward[1], view_forward[0]], dtype=float)
        tomato_side = tomato_xy - anchor_xy
        return float(np.dot(tomato_side, robot_left)) > 0.0

    def local_tomato_z_spin_deg(self, branch_start: Iterable[float], tomato_pos: Iterable[float]) -> float:
        z_spin_deg = self.taught_tomato_z_spin_deg
        if self.is_left_of_vine_from_robot(branch_start, tomato_pos):
            z_spin_deg += self.left_tomato_z_spin_offset_deg
        else:
            z_spin_deg += self.right_tomato_z_spin_offset_deg
        return float(z_spin_deg)

    def individual_stem_spin_offset_deg(self, tomato_index: int, row_index: int = 0) -> float:
        if not self.randomize_individual_stem_spin:
            return 0.0
        lower = self.individual_stem_spin_min_deg
        upper = self.individual_stem_spin_max_deg
        if upper < lower:
            lower, upper = upper, lower
        raw = math.sin(
            (self.individual_stem_spin_seed + 1) * 12.9898
            + (int(row_index) + 1) * 37.719
        ) * 43758.5453123
        fraction = raw - math.floor(raw)
        return float(lower + (upper - lower) * fraction)

    def individual_main_vine_spin_deg(self, tomato_index: int, row_index: int = 0) -> float:
        return float(self.tomato_z_spin_deg + self.individual_stem_spin_offset_deg(tomato_index, row_index))

    @staticmethod
    def tomato_frame_axes_for(stem_axis: Iterable[float], z_spin_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tomato_z_axis = normalize(stem_axis)
        x_hint = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(float(np.dot(tomato_z_axis, x_hint))) > 0.95:
            x_hint = np.array([0.0, 1.0, 0.0], dtype=float)
        tomato_y_axis = normalize(np.cross(tomato_z_axis, x_hint))
        tomato_x_axis = normalize(np.cross(tomato_y_axis, tomato_z_axis))

        spin_rad = math.radians(float(z_spin_deg))
        spun_x_axis = normalize(math.cos(spin_rad) * tomato_x_axis + math.sin(spin_rad) * tomato_y_axis)
        spun_y_axis = normalize(-math.sin(spin_rad) * tomato_x_axis + math.cos(spin_rad) * tomato_y_axis)
        return spun_x_axis, spun_y_axis, tomato_z_axis

    def spun_tomato_frame_axes_for(
        self,
        base_stem_axis: Iterable[float],
        z_spin_deg: float,
        main_vine_spin_deg: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base_axes = np.column_stack(self.tomato_frame_axes_for(base_stem_axis, z_spin_deg))
        spun_axes = self.main_vine_spin_matrix(main_vine_spin_deg) @ base_axes
        return spun_axes[:, 0], spun_axes[:, 1], spun_axes[:, 2]

    def tomato_entries(self, *, row_index: int = 0, row_y_offset: float = 0.0) -> list[TomatoEntry]:
        scene_translation = self.scene_translation()
        map_main_start, map_main_end = self.vine_points(self.base_object_position, apply_scene_offset=False)
        row_shift = np.array([0.0, row_y_offset, 0.0], dtype=float)
        entries: list[TomatoEntry] = []
        for index, spec in enumerate(TOMATO_SPECS):
            map_tomato_pos = self.base_object_position + np.array(spec["offset"], dtype=float) * self.object_radius
            if bool(spec["target"]):
                map_tomato_pos = self.base_object_position.copy()
            scene_tomato_pos = map_tomato_pos + scene_translation
            main_vine_spin_deg = self.individual_main_vine_spin_deg(index, row_index)
            tomato_pos = self.spin_point_around_main_vine(scene_tomato_pos, main_vine_spin_deg) + row_shift

            map_branch_start = self.branch_start_for_down_angle(
                map_main_start,
                map_main_end,
                map_tomato_pos,
                45.0,
            )
            branch_start = self.spin_point_around_main_vine(
                map_branch_start + scene_translation,
                main_vine_spin_deg,
            ) + row_shift
            base_stem_axis = target_stem_axis(map_tomato_pos)
            stem_axis = self.spin_vector_around_main_vine(base_stem_axis, main_vine_spin_deg)
            calyx_tip = tomato_pos + stem_axis * (self.tomato_radius * 1.26 + 0.01)
            branch_vector = calyx_tip - branch_start
            branch_distance = float(np.linalg.norm(branch_vector))
            branch_direction = stem_axis if branch_distance < 1e-6 else branch_vector / branch_distance
            straight_stem_length = min(
                self.object_radius * float(spec["stem_segment_len"]),
                max(branch_distance, 0.0) * 0.65,
            )
            branch_elbow = calyx_tip - branch_direction * straight_stem_length
            z_spin_deg = self.local_tomato_z_spin_deg(map_branch_start, map_tomato_pos)
            tomato_x, tomato_y, tomato_z = self.spun_tomato_frame_axes_for(
                base_stem_axis,
                z_spin_deg,
                main_vine_spin_deg,
            )
            side = "left" if self.is_left_of_vine_from_robot(branch_start, tomato_pos) else "right"
            entries.append(
                TomatoEntry(
                    index=index,
                    target=bool(spec["target"]),
                    side=side,
                    position=tomato_pos,
                    branch_start=branch_start,
                    branch_elbow=branch_elbow,
                    calyx_tip=calyx_tip,
                    base_stem_axis=base_stem_axis,
                    stem_axis=stem_axis,
                    tomato_x=tomato_x,
                    tomato_y=tomato_y,
                    tomato_z=tomato_z,
                    z_spin_deg=float(z_spin_deg),
                    main_vine_spin_deg=float(main_vine_spin_deg),
                )
            )
        return entries

    def leaf_specs_for_entry(self, entry: TomatoEntry) -> list[tuple[np.ndarray, np.ndarray]]:
        specs: list[tuple[np.ndarray, np.ndarray]] = []
        basis_x, basis_y, axis = self.spun_tomato_frame_axes_for(
            entry.base_stem_axis,
            entry.z_spin_deg,
            entry.main_vine_spin_deg,
        )
        for leaf_index in range(6):
            angle = 2.0 * math.pi * leaf_index / 6.0
            radial = math.cos(angle) * basis_x + math.sin(angle) * basis_y
            center = (
                entry.position
                + axis * (self.tomato_radius * 1.04)
                + radial * (self.tomato_radius * 0.24)
            )
            specs.append((center, axis))
        return specs

    def vine_row_offsets(self, start: float = 0.0, end: float = 5.0, spacing: float = 0.5) -> list[float]:
        spacing = abs(float(spacing))
        if spacing < 1e-6:
            return [float(start)]
        step = spacing if end >= start else -spacing
        offsets = []
        value = float(start)
        if step > 0.0:
            while value <= end + 1e-9:
                offsets.append(value)
                value += step
        else:
            while value >= end - 1e-9:
                offsets.append(value)
                value += step
        return offsets


def b_pose_for_entry(
    entry: TomatoEntry,
    *,
    pregrasp_distance: float = 0.10,
    approach_sign: float = 1.0,
    gripper_x_sign: float = -1.0,
) -> BPose:
    tomato_rotation = entry.tomato_rotation
    tomato_y = tomato_rotation[:, 1]
    tomato_z = tomato_rotation[:, 2]
    gripper_x = normalize(float(gripper_x_sign) * tomato_z)
    gripper_z = normalize(float(approach_sign) * tomato_y)
    gripper_y = normalize(np.cross(gripper_z, gripper_x))
    gripper_z = normalize(np.cross(gripper_x, gripper_y))
    rotation = np.column_stack((gripper_x, gripper_y, gripper_z))

    c_position = entry.position - gripper_z * (FINGERTIP_Z - GRASP_Z)
    b_position = c_position - gripper_z * float(pregrasp_distance)
    return BPose(
        tomato_index=entry.index,
        approach_sign=1.0 if approach_sign >= 0.0 else -1.0,
        gripper_x_sign=1.0 if gripper_x_sign >= 0.0 else -1.0,
        c_position=c_position,
        b_position=b_position,
        rotation=rotation,
        pregrasp_distance=float(pregrasp_distance),
    )


def b_pose_metrics(entry: TomatoEntry, b_pose: BPose) -> dict[str, float]:
    rotation = b_pose.rotation
    b_to_c = normalize(b_pose.c_position - b_pose.b_position)
    expected_approach = normalize(rotation[:, 2])
    tomato_y = normalize(entry.tomato_y)
    tomato_z = normalize(entry.tomato_z)
    return {
        "rod_tomato_z_parallel_angle_deg": parallel_angle_deg(rotation[:, 0], b_pose.gripper_x_sign * tomato_z),
        "gripper_tomato_y_parallel_angle_deg": parallel_angle_deg(rotation[:, 2], b_pose.approach_sign * tomato_y),
        "b_to_c_axis_angle_deg": parallel_angle_deg(b_to_c, expected_approach),
        "b_to_c_distance_m": float(np.linalg.norm(b_pose.c_position - b_pose.b_position)),
        "b_c_orientation_error_deg": rotation_distance_deg(b_pose.rotation, b_pose.rotation),
        "tomato_axes_orthogonality_error": float(np.linalg.norm(entry.tomato_rotation.T @ entry.tomato_rotation - np.eye(3))),
    }
