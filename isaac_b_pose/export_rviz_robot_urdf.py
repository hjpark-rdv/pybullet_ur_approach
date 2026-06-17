#!/usr/bin/env python3
"""Export the same UR5 + tomato tool URDF that the RViz launch uses."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def _load_teach_launch(repo_root: Path):
    launch_path = repo_root / "ros2_ws" / "src" / "tomato_moveit_teach" / "launch" / "teach.launch.py"
    spec = importlib.util.spec_from_file_location("tomato_teach_launch_for_export", launch_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load launch module from {launch_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export_urdf(output_path: Path, repo_root: Path) -> Path:
    module = _load_teach_launch(repo_root)
    package_share = repo_root / "ros2_ws" / "src" / "tomato_moveit_teach"
    urdf = module.load_robot_description(
        package_share,
        repo_root,
        0.60,  # mobile_base_size_x
        1.00,  # mobile_base_size_y
        0.10,  # mobile_base_size_z
        -0.05,  # mobile_base_center_z
        True,  # enable_tool_camera
        0.05,  # tool_camera_offset_z
        0.085,  # tool_camera_size_x
        0.028,  # tool_camera_size_y
        0.028,  # tool_camera_size_z
        0.15,  # tool_length
        0.006,  # tool_radius
        0.0,  # tool_tilt_x_deg
        -45.0,  # tool_tilt_y_deg, currently kept for RViz launch parity
        0.5,  # tool_bend_straight_ratio
        0.5,  # tool_gripper_under_offset_ratio
        0.0525,  # gripper_opening
        90.0,  # gripper_x_roll_deg
        1.5707963267948966,  # gripper_spin_zero_offset_rad
        0.0,  # gripper_z_rot_rad, home publisher handles live spin offset in ROS
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(urdf, encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("/root/pybullet_ur_approach"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = export_urdf(args.output.expanduser().resolve(), args.repo_root.expanduser().resolve())
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
