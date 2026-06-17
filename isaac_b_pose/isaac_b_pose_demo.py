#!/usr/bin/env python3
"""Isaac Sim visual demo for RViz-derived tomato B-pose targets.

This still does not use MoveIt. It visualizes the RViz tomato scene geometry,
the same UR5/tool URDF used by the RViz launch, and a B-pose tool marker that
moves to the computed B poses.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from b_pose_geometry import TomatoVineGeometry, b_pose_for_entry, normalize, quaternion_from_matrix  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Only print B-pose data; do not start Isaac.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--stem-spin-deg", type=float, default=None)
    parser.add_argument("--random-min-deg", type=float, default=-180.0)
    parser.add_argument("--random-max-deg", type=float, default=180.0)
    parser.add_argument("--pregrasp-distance", type=float, default=0.10)
    parser.add_argument("--approach-sign", type=float, default=1.0)
    parser.add_argument("--show-vine-row", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vine-row-start-y", type=float, default=0.0)
    parser.add_argument("--vine-row-end-y", type=float, default=5.0)
    parser.add_argument("--vine-row-spacing-y", type=float, default=0.5)
    parser.add_argument("--robot-model", choices=("rviz-ur5", "none"), default="rviz-ur5")
    parser.add_argument("--rviz-robot-urdf", type=Path, default=None)
    parser.add_argument("--show-b-pose-tool-marker", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seconds-per-tomato", type=float, default=1.0)
    parser.add_argument("--hold-seconds", type=float, default=0.25)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--stay-open", action="store_true", help="Keep the Isaac window open after the demo loop.")
    parser.add_argument("--max-loops", type=int, default=1)
    parser.add_argument("--save-usd", type=Path, default=None, help="Export the generated scene to this USD file.")
    return parser.parse_args()


def choose_stem_spin(args: argparse.Namespace) -> float:
    if args.stem_spin_deg is not None:
        return float(args.stem_spin_deg)
    rng = np.random.default_rng(args.seed)
    return float(rng.uniform(args.random_min_deg, args.random_max_deg))


def quat_from_z_axis(z_axis: np.ndarray) -> tuple[float, float, float, float]:
    z = normalize(z_axis)
    x_hint = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(z, x_hint))) > 0.95:
        x_hint = np.array([0.0, 1.0, 0.0], dtype=float)
    y = normalize(np.cross(z, x_hint))
    x = normalize(np.cross(y, z))
    return quaternion_from_matrix(np.column_stack((x, y, z)))


def dry_run(args: argparse.Namespace) -> None:
    stem_spin = choose_stem_spin(args)
    scene = TomatoVineGeometry(tomato_z_spin_deg=stem_spin)
    print(f"stem_spin_deg={stem_spin:.3f}")
    for entry in scene.tomato_entries():
        b_pose = b_pose_for_entry(entry, pregrasp_distance=args.pregrasp_distance, approach_sign=args.approach_sign)
        print(
            f"tomato_{entry.index}: side={entry.side:5s} "
            f"B=({b_pose.b_position[0]:+.4f},{b_pose.b_position[1]:+.4f},{b_pose.b_position[2]:+.4f}) "
            f"C=({b_pose.c_position[0]:+.4f},{b_pose.c_position[1]:+.4f},{b_pose.c_position[2]:+.4f})"
        )


def run_isaac(args: argparse.Namespace) -> None:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": bool(args.headless)})

    import omni.kit.commands
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    def make_material(path: str, color: tuple[float, float, float]) -> Sdf.Path:
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material.GetPath()

    red = make_material("/World/Materials/tomato_red", (0.92, 0.05, 0.035))
    green = make_material("/World/Materials/stem_green", (0.24, 0.40, 0.18))
    branch_green = make_material("/World/Materials/branch_green", (0.25, 0.42, 0.20))
    leaf_green = make_material("/World/Materials/leaf_green", (0.0, 0.52, 0.08))
    row_green = make_material("/World/Materials/row_green", (0.24, 0.40, 0.18))
    blue = make_material("/World/Materials/b_pose_blue", (0.04, 0.30, 0.95))
    yellow = make_material("/World/Materials/b_pose_tool_yellow", (0.95, 0.78, 0.10))
    white = make_material("/World/Materials/path_white", (0.85, 0.85, 0.85))
    rail_silver = make_material("/World/Materials/rail_silver", (0.78, 0.78, 0.74))

    def bind(path: str, material_path: Sdf.Path) -> None:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material.Get(stage, material_path))

    def set_translate(path: str, xyz: np.ndarray) -> None:
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))

    def set_xform_pose(path: str, xyz: np.ndarray, rotation_matrix: np.ndarray) -> None:
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        qx, qy, qz, qw = quaternion_from_matrix(rotation_matrix)
        xform.AddTranslateOp().Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
        xform.AddOrientOp().Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))

    def set_cube_pose(path: str, center: np.ndarray, scale: tuple[float, float, float]) -> None:
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        xform.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))

    def set_oriented_cube_pose(
        path: str,
        center: np.ndarray,
        rotation_matrix: np.ndarray,
        scale: tuple[float, float, float],
    ) -> None:
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        qx, qy, qz, qw = quaternion_from_matrix(rotation_matrix)
        xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        xform.AddOrientOp().Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
        xform.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))

    def set_z_axis_cube_pose(
        path: str,
        center: np.ndarray,
        z_axis: np.ndarray,
        scale: tuple[float, float, float],
    ) -> None:
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        qx, qy, qz, qw = quat_from_z_axis(z_axis)
        xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        xform.AddOrientOp().Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
        xform.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))

    def cylinder_between(path: str, start: np.ndarray, end: np.ndarray, radius: float, material: Sdf.Path) -> None:
        axis = np.array(end, dtype=float) - np.array(start, dtype=float)
        length = float(np.linalg.norm(axis))
        if length < 1e-9:
            return
        cylinder = UsdGeom.Cylinder.Define(stage, path)
        cylinder.CreateRadiusAttr(float(radius))
        cylinder.CreateHeightAttr(length)
        center = (np.array(start, dtype=float) + np.array(end, dtype=float)) * 0.5
        qx, qy, qz, qw = quat_from_z_axis(axis)
        xform = UsdGeom.Xformable(cylinder.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        xform.AddOrientOp().Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
        bind(path, material)

    def sphere(path: str, center: np.ndarray, radius: float, material: Sdf.Path) -> None:
        UsdGeom.Sphere.Define(stage, path).CreateRadiusAttr(float(radius))
        set_translate(path, center)
        bind(path, material)

    def cube(path: str, center: np.ndarray, scale: tuple[float, float, float], material: Sdf.Path) -> None:
        UsdGeom.Cube.Define(stage, path).CreateSizeAttr(1.0)
        set_cube_pose(path, center, scale)
        bind(path, material)

    def oriented_cube(
        path: str,
        center: np.ndarray,
        rotation_matrix: np.ndarray,
        scale: tuple[float, float, float],
        material: Sdf.Path,
    ) -> None:
        UsdGeom.Cube.Define(stage, path).CreateSizeAttr(1.0)
        set_oriented_cube_pose(path, center, rotation_matrix, scale)
        bind(path, material)

    def z_axis_cube(
        path: str,
        center: np.ndarray,
        z_axis: np.ndarray,
        scale: tuple[float, float, float],
        material: Sdf.Path,
    ) -> None:
        UsdGeom.Cube.Define(stage, path).CreateSizeAttr(1.0)
        set_z_axis_cube_pose(path, center, z_axis, scale)
        bind(path, material)

    def set_joint_state(root_path: str, joint_values_rad: dict[str, float]) -> None:
        for joint_name, value_rad in joint_values_rad.items():
            prim = stage.GetPrimAtPath(f"{root_path}/joints/{joint_name}")
            if not prim.IsValid():
                continue
            value_deg = float(math.degrees(value_rad))
            for attr_name in ("state:angular:physics:position", "drive:angular:physics:targetPosition"):
                attr = prim.GetAttribute(attr_name)
                if attr:
                    attr.Set(value_deg)

    def import_rviz_robot() -> str | None:
        if args.robot_model == "none":
            print("[isaac_b_pose_demo] robot_model=none", flush=True)
            return None
        if args.rviz_robot_urdf is None:
            print("[isaac_b_pose_demo] robot_model=rviz-ur5 skipped: --rviz-robot-urdf not provided", flush=True)
            return None
        urdf_path = args.rviz_robot_urdf.expanduser().resolve()
        if not urdf_path.exists():
            print(f"[isaac_b_pose_demo] robot_model=rviz-ur5 skipped: URDF not found: {urdf_path}", flush=True)
            return None

        status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        if not status:
            print("[isaac_b_pose_demo] robot_model=rviz-ur5 skipped: URDFCreateImportConfig failed", flush=True)
            return None
        import_config.merge_fixed_joints = False
        import_config.fix_base = True
        import_config.make_default_prim = False
        import_config.create_physics_scene = True
        import_config.collision_from_visuals = False
        status, root_path = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(urdf_path),
            import_config=import_config,
        )
        if not status:
            print(f"[isaac_b_pose_demo] robot_model=rviz-ur5 import failed: {urdf_path}", flush=True)
            return None

        set_joint_state(
            str(root_path),
            {
                "shoulder_pan_joint": -1.4697272500599503,
                "shoulder_lift_joint": -1.709368339146288,
                "elbow_joint": 1.7815454700655498,
                "wrist_1_joint": 1.5296236766370754,
                "wrist_2_joint": 1.5714380175053146,
                "wrist_3_joint": -0.07934115505435917,
                "tool_bend_joint": 0.7853274181506107,
                "tool_gripper_z_joint": 0.00013821118953632447,
            },
        )
        for _ in range(3):
            app.update()
        checks = {
            "root": stage.GetPrimAtPath(str(root_path)).IsValid(),
            "tool_gripper_link": stage.GetPrimAtPath(f"{root_path}/tool_gripper_link").IsValid(),
            "tool_gripper_spin_link": stage.GetPrimAtPath(f"{root_path}/tool_gripper_spin_link").IsValid(),
            "grasp_tf": stage.GetPrimAtPath(f"{root_path}/grasp_tf").IsValid(),
        }
        print(f"[isaac_b_pose_demo] robot_model=rviz-ur5 root={root_path} checks={checks}", flush=True)
        return str(root_path)

    light = UsdLux.DistantLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(650.0)
    UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 35.0))
    import_rviz_robot()

    stem_spin = choose_stem_spin(args)
    scene = TomatoVineGeometry(tomato_z_spin_deg=stem_spin)
    entries = scene.tomato_entries()
    cylinder_between("/World/main_vine", scene.main_visual_start, scene.main_visual_end, scene.object_radius * 0.15, green)

    def draw_tomato_entry(entry, prefix: str) -> None:
        path_root = f"{prefix}/tomato_{entry.index}"
        sphere(path_root, entry.position, scene.tomato_radius, red)
        cylinder_between(f"{path_root}_branch_0", entry.branch_start, entry.branch_elbow, scene.object_radius * 0.06, branch_green)
        cylinder_between(f"{path_root}_branch_1", entry.branch_elbow, entry.calyx_tip, scene.object_radius * 0.06, branch_green)
        cylinder_between(
            f"{path_root}_calyx_stem",
            entry.position + entry.stem_axis * scene.tomato_radius,
            entry.calyx_tip,
            scene.tomato_radius * 0.11,
            leaf_green,
        )
        for leaf_index, (leaf_center, _leaf_axis) in enumerate(scene.leaf_specs_for_entry(entry)):
            z_axis_cube(
                f"{path_root}_leaf_{leaf_index}",
                leaf_center,
                _leaf_axis,
                (
                    scene.tomato_radius * 0.72,
                    scene.tomato_radius * 0.20,
                    scene.tomato_radius * 0.08,
                ),
                leaf_green,
            )

    b_poses = []
    for entry in entries:
        draw_tomato_entry(entry, "/World/tomatoes")
        b_pose = b_pose_for_entry(entry, pregrasp_distance=args.pregrasp_distance, approach_sign=args.approach_sign)
        b_poses.append((entry, b_pose))
        sphere(f"/World/b_targets/b_{entry.index}", b_pose.b_position, scene.tomato_radius * 0.20, blue)
        cylinder_between(
            f"/World/b_to_c/b_to_c_{entry.index}",
            b_pose.b_position,
            b_pose.c_position,
            scene.tomato_radius * 0.025,
            white,
        )

    if args.show_vine_row:
        for row_index, row_y_offset in enumerate(
            scene.vine_row_offsets(args.vine_row_start_y, args.vine_row_end_y, args.vine_row_spacing_y)
        ):
            if abs(row_y_offset) < 1e-9:
                continue
            shift = np.array([0.0, row_y_offset, 0.0], dtype=float)
            cylinder_between(
                f"/World/vine_rows/row_{row_index}/main_vine",
                scene.main_visual_start + shift,
                scene.main_visual_end + shift,
                scene.object_radius * 0.15,
                row_green,
            )
            for row_entry in scene.tomato_entries(row_index=row_index, row_y_offset=row_y_offset):
                draw_tomato_entry(row_entry, f"/World/vine_rows/row_{row_index}")

    cylinder_between(
        "/World/rail_pipe_pos_x",
        np.array([0.55 * 0.5, -10.0 * 0.5, -0.127], dtype=float),
        np.array([0.55 * 0.5, 10.0 * 0.5, -0.127], dtype=float),
        0.050 * 0.5,
        rail_silver,
    )
    cylinder_between(
        "/World/rail_pipe_neg_x",
        np.array([-0.55 * 0.5, -10.0 * 0.5, -0.127], dtype=float),
        np.array([-0.55 * 0.5, 10.0 * 0.5, -0.127], dtype=float),
        0.050 * 0.5,
        rail_silver,
    )

    home = np.array([0.20, -0.55, 0.62], dtype=float)
    if args.show_b_pose_tool_marker:
        UsdGeom.Xform.Define(stage, "/World/b_pose_tool_marker")
        set_xform_pose("/World/b_pose_tool_marker", home, np.eye(3))
        cube("/World/b_pose_tool_marker/body", np.array([0.0, 0.0, 0.0]), (0.035, 0.025, 0.025), yellow)
        cube("/World/b_pose_tool_marker/finger_a", np.array([0.0, 0.03, -0.025]), (0.008, 0.008, 0.045), yellow)
        cube("/World/b_pose_tool_marker/finger_b", np.array([0.0, -0.03, -0.025]), (0.008, 0.008, 0.045), yellow)

    print(f"[isaac_b_pose_demo] stem_spin_deg={stem_spin:.3f}", flush=True)
    print("[isaac_b_pose_demo] MoveIt is not used; RViz UR5/tool URDF is visual reference only.", flush=True)
    print("[isaac_b_pose_demo] b_pose_tool_marker follows computed B position and orientation.", flush=True)
    if args.save_usd is not None:
        args.save_usd.parent.mkdir(parents=True, exist_ok=True)
        stage.GetRootLayer().Export(str(args.save_usd))
        print(f"[isaac_b_pose_demo] saved_usd={args.save_usd}", flush=True)

    frame_dt = 1.0 / 60.0
    loops = 0
    while True:
        for entry, b_pose in b_poses:
            if not app.is_running():
                break
            start = home
            target = b_pose.b_position
            steps = max(2, int(args.seconds_per_tomato / frame_dt))
            for step in range(steps):
                alpha = (step + 1) / steps
                xyz = start * (1.0 - alpha) + target * alpha
                if args.show_b_pose_tool_marker:
                    set_xform_pose("/World/b_pose_tool_marker", xyz, b_pose.rotation)
                app.update()
            print(f"[isaac_b_pose_demo] reached B pose for tomato_{entry.index}", flush=True)
            hold_steps = max(1, int(args.hold_seconds / frame_dt))
            for _ in range(hold_steps):
                app.update()
            for step in range(steps // 2):
                alpha = (step + 1) / max(1, steps // 2)
                xyz = target * (1.0 - alpha) + home * alpha
                if args.show_b_pose_tool_marker:
                    set_xform_pose("/World/b_pose_tool_marker", xyz, b_pose.rotation)
                app.update()
        loops += 1
        if not app.is_running() or not args.loop or loops >= args.max_loops:
            break

    print("[isaac_b_pose_demo] demo_complete", flush=True)
    if args.stay_open and not args.headless:
        print("[isaac_b_pose_demo] stay-open enabled; close the Isaac window to exit.", flush=True)
        while app.is_running():
            app.update()

    time.sleep(0.2)
    app.close()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        dry_run(args)
        return 0
    run_isaac(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
