#!/usr/bin/env python3
"""Isaac Sim visual demo for random stem rotations and B-pose targets.

This does not use MoveIt.  It visualizes the tomato vine, all eight tomatoes,
their computed B poses, and a simple gripper proxy moving to each B pose.
"""

from __future__ import annotations

import argparse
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
    parser.add_argument("--seconds-per-tomato", type=float, default=1.0)
    parser.add_argument("--hold-seconds", type=float, default=0.25)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--stay-open", action="store_true", help="Keep the Isaac window open after the demo loop.")
    parser.add_argument("--max-loops", type=int, default=1)
    parser.add_argument("--save-usd", type=Path, default=None, help="Export the generated scene to this USD file.")
    parser.add_argument(
        "--robot-visual",
        choices=("proxy", "none"),
        default="proxy",
        help="Show a lightweight robot arm visual proxy. This is not UR articulation/IK yet.",
    )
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

    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
    import omni.usd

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

    red = make_material("/World/Materials/tomato_red", (0.95, 0.04, 0.02))
    green = make_material("/World/Materials/stem_green", (0.14, 0.42, 0.10))
    blue = make_material("/World/Materials/b_pose_blue", (0.04, 0.30, 0.95))
    yellow = make_material("/World/Materials/gripper_yellow", (0.95, 0.78, 0.10))
    white = make_material("/World/Materials/path_white", (0.85, 0.85, 0.85))
    robot_grey = make_material("/World/Materials/robot_grey", (0.38, 0.40, 0.40))
    robot_dark = make_material("/World/Materials/robot_dark", (0.05, 0.055, 0.06))

    def bind(path: str, material_path: Sdf.Path) -> None:
        UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).Bind(UsdShade.Material.Get(stage, material_path))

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

    def cylinder_between(path: str, start: np.ndarray, end: np.ndarray, radius: float, material: Sdf.Path) -> None:
        axis = np.array(end, dtype=float) - np.array(start, dtype=float)
        length = float(np.linalg.norm(axis))
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            cylinder = UsdGeom.Cylinder(prim)
        else:
            cylinder = UsdGeom.Cylinder.Define(stage, path)
        cylinder.CreateRadiusAttr(float(radius))
        cylinder.CreateHeightAttr(length)
        center = (np.array(start, dtype=float) + np.array(end, dtype=float)) * 0.5
        qx, qy, qz, qw = quat_from_z_axis(axis)
        rotation = Gf.Quatf(float(qw), float(qx), float(qy), float(qz))
        xform = UsdGeom.Xformable(cylinder.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        xform.AddOrientOp().Set(rotation)
        bind(path, material)

    def sphere(path: str, center: np.ndarray, radius: float, material: Sdf.Path) -> None:
        stage_prim = stage.GetPrimAtPath(path)
        if stage_prim.IsValid():
            prim = UsdGeom.Sphere(stage_prim)
        else:
            prim = UsdGeom.Sphere.Define(stage, path)
        prim.CreateRadiusAttr(float(radius))
        set_translate(path, center)
        bind(path, material)

    def set_cube_pose(path: str, center: np.ndarray, scale: tuple[float, float, float]) -> None:
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        xform.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))

    def cube(path: str, center: np.ndarray, scale: tuple[float, float, float], material: Sdf.Path) -> None:
        stage_prim = stage.GetPrimAtPath(path)
        if stage_prim.IsValid():
            prim = UsdGeom.Cube(stage_prim)
        else:
            prim = UsdGeom.Cube.Define(stage, path)
        prim.CreateSizeAttr(1.0)
        set_cube_pose(path, center, scale)
        bind(path, material)

    light = UsdLux.DistantLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(650.0)
    UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 35.0))

    stem_spin = choose_stem_spin(args)
    scene = TomatoVineGeometry(tomato_z_spin_deg=stem_spin)
    entries = scene.tomato_entries()
    cylinder_between("/World/main_vine", scene.main_start, scene.main_end, scene.object_radius * 0.12, green)

    b_poses = []
    for entry in entries:
        path_root = f"/World/tomatoes/tomato_{entry.index}"
        sphere(path_root, entry.position, scene.tomato_radius, red)
        cylinder_between(f"{path_root}_branch_0", entry.branch_start, entry.branch_elbow, scene.object_radius * 0.045, green)
        cylinder_between(f"{path_root}_branch_1", entry.branch_elbow, entry.calyx_tip, scene.object_radius * 0.045, green)
        cylinder_between(
            f"{path_root}_calyx",
            entry.position + entry.stem_axis * scene.tomato_radius,
            entry.calyx_tip,
            scene.tomato_radius * 0.09,
            green,
        )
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

    home = np.array([0.20, -0.55, 0.62], dtype=float)
    body_scale = (0.035, 0.025, 0.025)
    finger_scale = (0.008, 0.008, 0.045)
    UsdGeom.Xform.Define(stage, "/World/gripper_proxy")
    set_xform_pose("/World/gripper_proxy", home, np.eye(3))
    cube("/World/gripper_proxy/body", np.array([0.0, 0.0, 0.0]), body_scale, yellow)
    cube("/World/gripper_proxy/finger_a", np.array([0.0, 0.03, -0.025]), finger_scale, yellow)
    cube("/World/gripper_proxy/finger_b", np.array([0.0, -0.03, -0.025]), finger_scale, yellow)

    robot_base = np.array([0.0, -0.75, 0.0], dtype=float)
    robot_shoulder = robot_base + np.array([0.0, 0.0, 0.38], dtype=float)

    def update_robot_proxy(gripper_position: np.ndarray, gripper_rotation: np.ndarray) -> None:
        if args.robot_visual == "none":
            return
        wrist = np.array(gripper_position, dtype=float) - gripper_rotation[:, 0] * 0.22
        elbow = np.array(
            [
                0.12,
                (robot_shoulder[1] + wrist[1]) * 0.5,
                max(float(robot_shoulder[2]), float(wrist[2])) + 0.18,
            ],
            dtype=float,
        )
        cube("/World/robot_proxy/mobile_base", robot_base + np.array([0.0, 0.0, 0.035]), (0.32, 0.24, 0.07), robot_dark)
        cylinder_between("/World/robot_proxy/base_column", robot_base + np.array([0.0, 0.0, 0.07]), robot_shoulder, 0.045, robot_dark)
        cylinder_between("/World/robot_proxy/upper_arm", robot_shoulder, elbow, 0.035, robot_grey)
        cylinder_between("/World/robot_proxy/forearm", elbow, wrist, 0.030, robot_grey)
        cylinder_between("/World/robot_proxy/wrist_tool", wrist, gripper_position, 0.018, robot_dark)
        sphere("/World/robot_proxy/shoulder_joint", robot_shoulder, 0.060, robot_dark)
        sphere("/World/robot_proxy/elbow_joint", elbow, 0.050, robot_dark)
        sphere("/World/robot_proxy/wrist_joint", wrist, 0.040, robot_dark)

    update_robot_proxy(home, np.eye(3))

    print(f"[isaac_b_pose_demo] stem_spin_deg={stem_spin:.3f}", flush=True)
    print("[isaac_b_pose_demo] MoveIt is not used; gripper_proxy moves to computed B poses.", flush=True)
    print("[isaac_b_pose_demo] gripper_proxy follows both B position and B orientation.", flush=True)
    print(f"[isaac_b_pose_demo] robot_visual={args.robot_visual} (proxy is visual only; not UR IK/articulation).", flush=True)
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
                set_xform_pose("/World/gripper_proxy", xyz, b_pose.rotation)
                update_robot_proxy(xyz, b_pose.rotation)
                app.update()
            print(f"[isaac_b_pose_demo] reached B pose for tomato_{entry.index}", flush=True)
            hold_steps = max(1, int(args.hold_seconds / frame_dt))
            for _ in range(hold_steps):
                app.update()
            for step in range(steps // 2):
                alpha = (step + 1) / max(1, steps // 2)
                xyz = target * (1.0 - alpha) + home * alpha
                set_xform_pose("/World/gripper_proxy", xyz, b_pose.rotation)
                update_robot_proxy(xyz, b_pose.rotation)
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
