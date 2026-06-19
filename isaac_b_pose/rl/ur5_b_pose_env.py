#!/usr/bin/env python3
"""Isaac Lab DirectRLEnv for driving the real UR5/tool articulation to tomato B poses."""

from __future__ import annotations

import math
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
ISAAC_B_POSE_DIR = THIS_DIR.parent
if str(ISAAC_B_POSE_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_B_POSE_DIR))

from b_pose_geometry import TomatoVineGeometry, b_pose_for_entry, normalize, quaternion_from_matrix  # noqa: E402
from export_rviz_robot_urdf import export_urdf  # noqa: E402

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_box_minus, quat_error_magnitude, sample_uniform, subtract_frame_transforms


REPO_ROOT = Path("/root/pybullet_ur_approach")
DEFAULT_USD_PATH = REPO_ROOT / "isaac_b_pose" / "assets" / "rviz_ur5_tool" / "rviz_ur5_tool.usd"

HOME_JOINT_POS = {
    "shoulder_pan_joint": -1.4697272500599503,
    "shoulder_lift_joint": -1.709368339146288,
    "elbow_joint": 1.7815454700655498,
    "wrist_1_joint": 1.5296236766370754,
    "wrist_2_joint": 1.5714380175053146,
    "wrist_3_joint": -0.07934115505435917,
    "tool_bend_joint": 0.7853274181506107,
    "tool_gripper_z_joint": 0.00013821118953632447,
}


class PyBulletGraspIkSolver:
    """Small URDF IK helper used to provide joint-space targets for RL rewards."""

    def __init__(self, urdf_path: Path | None = None) -> None:
        if urdf_path is None:
            urdf_path = Path("/tmp/pybullet_ur_approach_rviz_ur5_tool_rl.urdf")
        urdf_path = Path(urdf_path)
        if not urdf_path.exists():
            export_urdf(urdf_path, REPO_ROOT)

        self.urdf_path = urdf_path
        self.joint_names = tuple(HOME_JOINT_POS.keys())
        self._use_subprocess = os.environ.get("ISAAC_PYBULLET_IK_SUBPROCESS", "0") == "1"
        self._helper_path = THIS_DIR / "pybullet_grasp_ik_helper.py"
        if self._use_subprocess:
            if not self._helper_path.exists():
                raise FileNotFoundError(f"PyBullet IK helper does not exist: {self._helper_path}")
            return

        import pybullet as p

        self.p = p
        self.client_id = p.connect(p.DIRECT)
        self.robot_id = p.loadURDF(str(urdf_path), useFixedBase=True, physicsClientId=self.client_id)
        self.name_to_jid: dict[str, int] = {}
        self.link_to_jid: dict[str, int] = {}
        self.movable: list[tuple[int, str]] = []
        for joint_id in range(p.getNumJoints(self.robot_id, physicsClientId=self.client_id)):
            info = p.getJointInfo(self.robot_id, joint_id, physicsClientId=self.client_id)
            name = info[1].decode()
            link_name = info[12].decode()
            self.name_to_jid[name] = joint_id
            self.link_to_jid[link_name] = joint_id
            if info[2] != p.JOINT_FIXED:
                self.movable.append((joint_id, name))
        self.target_link_id = self.link_to_jid["grasp_tf"]
        self.lower_limits = []
        self.upper_limits = []
        self.joint_ranges = []
        self.rest_poses = []
        for joint_id, name in self.movable:
            info = p.getJointInfo(self.robot_id, joint_id, physicsClientId=self.client_id)
            lower = float(info[8])
            upper = float(info[9])
            self.lower_limits.append(lower)
            self.upper_limits.append(upper)
            self.joint_ranges.append((upper - lower) if upper > lower else 2.0 * math.pi)
            self.rest_poses.append(float(HOME_JOINT_POS.get(name, 0.0)))

    def solve(self, target_pos: np.ndarray, target_quat_wxyz: np.ndarray) -> np.ndarray:
        if self._use_subprocess:
            request = {
                "urdf_path": str(self.urdf_path),
                "target_pos": [float(v) for v in target_pos],
                "target_quat_wxyz": [float(v) for v in target_quat_wxyz],
            }
            completed = subprocess.run(
                [sys.executable, str(self._helper_path)],
                input=json.dumps(request),
                text=True,
                capture_output=True,
                check=True,
            )
            payload_line = None
            for line in reversed(completed.stdout.splitlines()):
                json_start = line.find("{")
                if json_start >= 0:
                    payload_line = line[json_start:].strip()
                    break
            if payload_line is None:
                raise RuntimeError(
                    "PyBullet IK helper did not return JSON. "
                    f"stdout={completed.stdout!r} stderr={completed.stderr!r}"
                )
            payload = json.loads(payload_line)
            if not payload.get("ok", False):
                raise RuntimeError(f"PyBullet IK helper failed: {payload}")
            return np.array([payload["joints"][name] for name in self.joint_names], dtype=np.float32)

        p = self.p
        for name, value in HOME_JOINT_POS.items():
            p.resetJointState(
                self.robot_id,
                self.name_to_jid[name],
                float(value),
                physicsClientId=self.client_id,
            )
        quat_xyzw = [
            float(target_quat_wxyz[1]),
            float(target_quat_wxyz[2]),
            float(target_quat_wxyz[3]),
            float(target_quat_wxyz[0]),
        ]
        result = p.calculateInverseKinematics(
            self.robot_id,
            self.target_link_id,
            [float(v) for v in target_pos],
            quat_xyzw,
            lowerLimits=self.lower_limits,
            upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges,
            restPoses=self.rest_poses,
            maxNumIterations=600,
            residualThreshold=1e-7,
            physicsClientId=self.client_id,
        )
        q_by_name = {}
        for index, (_joint_id, name) in enumerate(self.movable):
            if index < len(result):
                q_by_name[name] = float(result[index])
        return np.array([q_by_name.get(name, HOME_JOINT_POS[name]) for name in self.joint_names], dtype=np.float32)


def _target_pose_arrays(
    tomato_indices: np.ndarray,
    stem_spins_deg: np.ndarray,
    pregrasp_distance: float,
    approach_sign: float,
    gripper_x_sign: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return B-pose position and quaternion arrays in the robot base frame."""
    positions = np.zeros((len(tomato_indices), 3), dtype=np.float32)
    quaternions_wxyz = np.zeros((len(tomato_indices), 4), dtype=np.float32)
    for row, (tomato_index, stem_spin_deg) in enumerate(zip(tomato_indices, stem_spins_deg, strict=True)):
        scene = TomatoVineGeometry(tomato_z_spin_deg=float(stem_spin_deg))
        entry = scene.tomato_entries()[int(tomato_index)]
        b_pose = b_pose_for_entry(
            entry,
            pregrasp_distance=pregrasp_distance,
            approach_sign=approach_sign,
            gripper_x_sign=gripper_x_sign,
        )
        qx, qy, qz, qw = quaternion_from_matrix(b_pose.rotation)
        positions[row] = b_pose.b_position.astype(np.float32)
        quaternions_wxyz[row] = np.array([qw, qx, qy, qz], dtype=np.float32)
    return positions, quaternions_wxyz


@configclass
class UR5TomatoBPoseEnvCfg(DirectRLEnvCfg):
    """Configuration for B-pose approach RL.

    The policy outputs a 6D relative Cartesian command:

    - `dx, dy, dz` in meters, scaled by `position_action_scale`
    - `droll, dpitch, dyaw` in radians, scaled by `rotation_action_scale`

    A DifferentialIKController converts that command into real UR5/tool joint position targets.
    """

    # env
    decimation = 2
    episode_length_s = 8.0
    action_space = 6
    observation_space = 44
    state_space = 0

    # sim
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=256,
        env_spacing=1.6,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    # robot
    robot_usd_path: str = str(DEFAULT_USD_PATH)
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEFAULT_USD_PATH),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                fix_root_link=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
            ),
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=HOME_JOINT_POS),
        actuators={
            "ur_arm": ImplicitActuatorCfg(
                joint_names_expr=[
                    "shoulder_pan_joint",
                    "shoulder_lift_joint",
                    "elbow_joint",
                    "wrist_1_joint",
                    "wrist_2_joint",
                    "wrist_3_joint",
                ],
                effort_limit_sim=120.0,
                velocity_limit_sim=3.0,
                stiffness=800.0,
                damping=120.0,
            ),
            "tool_bend": ImplicitActuatorCfg(
                joint_names_expr=["tool_bend_joint"],
                effort_limit_sim=8.0,
                velocity_limit_sim=2.0,
                stiffness=120.0,
                damping=24.0,
            ),
            "tool_spin": ImplicitActuatorCfg(
                joint_names_expr=["tool_gripper_z_joint"],
                effort_limit_sim=4.0,
                velocity_limit_sim=3.0,
                stiffness=80.0,
                damping=18.0,
            ),
        },
    )

    # controller
    ik_controller: DifferentialIKControllerCfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=True,
        ik_method="dls",
    )
    ik_joint_names_expr: tuple[str, ...] = (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
        "tool_bend_joint",
        "tool_gripper_z_joint",
    )
    ee_body_name: str = "grasp_tf"

    # action scaling
    control_mode = "task_space_ik"
    position_action_scale = 0.025
    rotation_action_scale = 0.10
    joint_action_scale = 0.015
    dof_velocity_scale = 0.05
    joint_target_error_scale = 1.0 / math.pi

    # target sampling
    pregrasp_distance = 0.05
    approach_sign = 1.0
    gripper_x_sign = -1.0
    auto_select_pose_candidate = True
    random_stem_spin = True
    stem_spin_min_deg = -180.0
    stem_spin_max_deg = 180.0
    target_tomato_index = -1
    show_tomato_visuals = True
    show_b_pose_visuals = True

    # Analytic obstacle model used by the RL reward/done path.  The USD tomato
    # scene is visual-only; this tensor model is what the policy actually feels.
    enable_obstacle_avoidance = True
    target_tomato_is_obstacle = True
    obstacle_clearance_m = 0.025
    obstacle_fail_margin_m = -0.002
    obstacle_body_radius_m = 0.012
    obstacle_tomato_radius_scale = 1.20
    obstacle_capsule_radius_scale = 1.60
    obstacle_body_names_expr: tuple[str, ...] = (
        "tool_rod_link",
        "tool_bent_rod_link",
        "tool_tip_link",
        "tool_gripper_spin_link",
        "tool_gripper_link",
        "grasp_tf",
    )

    # reset
    joint_reset_noise = 0.0

    # success thresholds
    success_pos_tol = 0.025
    success_rot_tol_rad = math.radians(18.0)
    terminate_on_success = True
    terminate_on_collision = True

    # reward scales
    rew_alive = 0.05
    rew_success = 20.0
    rew_distance = 4.0
    rew_orientation = 6.0
    rew_combined_pose = 12.0
    rew_joint_target = 4.0
    rew_oracle_action = 10.0
    rew_obstacle_clearance = 5.0
    rew_collision_penalty = 35.0
    rew_action_penalty = 0.025
    rew_joint_vel_penalty = 0.002


class UR5TomatoBPoseEnv(DirectRLEnv):
    """Drive the imported RViz UR5/tool articulation to sampled tomato B poses."""

    cfg: UR5TomatoBPoseEnvCfg

    def __init__(self, cfg: UR5TomatoBPoseEnvCfg, render_mode: str | None = None, **kwargs):
        usd_path = Path(cfg.robot_usd_path).expanduser().resolve()
        if not usd_path.exists():
            raise FileNotFoundError(
                f"UR5/tool USD asset does not exist: {usd_path}. "
                "Run ./prepare_isaac_ur5_tool_asset.sh first."
            )
        cfg.robot.spawn.usd_path = str(usd_path)
        super().__init__(cfg, render_mode, **kwargs)

        self.dt = self.cfg.sim.dt * self.cfg.decimation
        self._ik_controller = DifferentialIKController(self.cfg.ik_controller, self.num_envs, self.device)

        joint_ids = []
        for joint_name in self.cfg.ik_joint_names_expr:
            ids, _names = self._robot.find_joints(joint_name)
            if len(ids) != 1:
                raise RuntimeError(f"Expected one joint for {joint_name!r}, found {ids}")
            joint_ids.append(ids[0])
        self._ik_joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)

        body_ids, _body_names = self._robot.find_bodies(self.cfg.ee_body_name)
        if len(body_ids) != 1:
            raise RuntimeError(f"Expected one body for {self.cfg.ee_body_name!r}, found {body_ids}")
        self._ee_body_id = body_ids[0]
        self._ee_jacobian_id = self._ee_body_id - 1 if self._robot.is_fixed_base else self._ee_body_id

        obstacle_body_ids: list[int] = []
        obstacle_body_names: list[str] = []
        for body_name in self.cfg.obstacle_body_names_expr:
            ids, names = self._robot.find_bodies(body_name)
            if not ids:
                continue
            body_id = int(ids[0])
            if body_id in obstacle_body_ids:
                continue
            obstacle_body_ids.append(body_id)
            obstacle_body_names.append(str(names[0]))
        if not obstacle_body_ids:
            raise RuntimeError(
                "No obstacle-check body ids were found from "
                f"{self.cfg.obstacle_body_names_expr!r}"
            )
        self._obstacle_body_ids = torch.tensor(obstacle_body_ids, device=self.device, dtype=torch.long)
        self._obstacle_body_names = tuple(obstacle_body_names)

        self._joint_lower = self._robot.data.soft_joint_pos_limits[0, self._ik_joint_ids, 0].to(self.device)
        self._joint_upper = self._robot.data.soft_joint_pos_limits[0, self._ik_joint_ids, 1].to(self.device)
        self._joint_targets = self._robot.data.default_joint_pos[:, self._ik_joint_ids].clone()
        self._pb_ik_solver = PyBulletGraspIkSolver()
        self._target_joint_cache: dict[tuple[int, float, float, float], np.ndarray] = {}

        self._actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        self.target_pos_b = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_quat_b = torch.zeros((self.num_envs, 4), device=self.device)
        self.target_joint_pos = torch.zeros((self.num_envs, len(self._ik_joint_ids)), device=self.device)
        self.joint_pos_error = torch.zeros((self.num_envs, len(self._ik_joint_ids)), device=self.device)
        self.command_target_error = torch.zeros((self.num_envs, len(self._ik_joint_ids)), device=self.device)
        self.target_tomato_indices = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.target_stem_spin_deg = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)

        self._max_obstacle_spheres = 8
        self._max_obstacle_capsules = 25
        self.obstacle_sphere_centers_b = torch.zeros(
            (self.num_envs, self._max_obstacle_spheres, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self.obstacle_sphere_radii = torch.zeros(
            (self.num_envs, self._max_obstacle_spheres),
            dtype=torch.float32,
            device=self.device,
        )
        self.obstacle_capsule_start_b = torch.zeros(
            (self.num_envs, self._max_obstacle_capsules, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self.obstacle_capsule_end_b = torch.zeros_like(self.obstacle_capsule_start_b)
        self.obstacle_capsule_radii = torch.zeros(
            (self.num_envs, self._max_obstacle_capsules),
            dtype=torch.float32,
            device=self.device,
        )
        self.min_obstacle_clearance = torch.full((self.num_envs,), 1.0, dtype=torch.float32, device=self.device)
        self.mean_obstacle_clearance = torch.full((self.num_envs,), 1.0, dtype=torch.float32, device=self.device)
        self.collision_buf = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.success_buf = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.last_collision_dones = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.last_success_dones = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)

        self.ee_pos_b = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_quat_b = torch.zeros((self.num_envs, 4), device=self.device)
        self.pos_error = torch.zeros((self.num_envs, 3), device=self.device)
        self.rot_error_axis_angle = torch.zeros((self.num_envs, 3), device=self.device)
        self.rot_error = torch.zeros((self.num_envs,), device=self.device)
        self.distance = torch.zeros((self.num_envs,), device=self.device)

        print(
            "[UR5TomatoBPoseEnv] "
            f"num_envs={self.num_envs} device={self.device} "
            f"fixed_base={self._robot.is_fixed_base} "
            f"ik_joints={self.cfg.ik_joint_names_expr} ee_body={self.cfg.ee_body_name} "
            f"obstacle_bodies={self._obstacle_body_names}",
            flush=True,
        )

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)
        if bool(self.cfg.show_tomato_visuals):
            self._spawn_tomato_scene_visuals()

    def _spawn_tomato_scene_visuals(self) -> None:
        """Draw one RViz-matched tomato cluster for visual inspection.

        The RL target math samples per environment, but visual geometry is kept
        as a single global, non-colliding scene.  This keeps large headless
        batches light while still showing the correct tomato layout when
        running one visual environment.
        """
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        import omni.usd

        stage = omni.usd.get_context().get_stage()
        root_path = "/World/tomato_scene"
        UsdGeom.Xform.Define(stage, root_path)
        UsdGeom.Xform.Define(stage, f"{root_path}/tomatoes")
        UsdGeom.Xform.Define(stage, f"{root_path}/b_targets")
        UsdGeom.Xform.Define(stage, f"{root_path}/b_to_c")

        def make_material(path: str, color: tuple[float, float, float]) -> Sdf.Path:
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return material.GetPath()

        tomato_red = make_material("/World/Materials/rl_tomato_red", (0.92, 0.05, 0.035))
        stem_green = make_material("/World/Materials/rl_stem_green", (0.24, 0.40, 0.18))
        branch_green = make_material("/World/Materials/rl_branch_green", (0.25, 0.42, 0.20))
        leaf_green = make_material("/World/Materials/rl_leaf_green", (0.0, 0.52, 0.08))
        target_blue = make_material("/World/Materials/rl_b_pose_blue", (0.04, 0.30, 0.95))
        path_white = make_material("/World/Materials/rl_path_white", (0.85, 0.85, 0.85))

        def bind(path: str, material_path: Sdf.Path) -> None:
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material.Get(stage, material_path))

        def quat_from_z_axis(z_axis: np.ndarray) -> tuple[float, float, float, float]:
            z = normalize(z_axis)
            x_hint = np.array([1.0, 0.0, 0.0], dtype=float)
            if abs(float(np.dot(z, x_hint))) > 0.95:
                x_hint = np.array([0.0, 1.0, 0.0], dtype=float)
            y = normalize(np.cross(z, x_hint))
            x = normalize(np.cross(y, z))
            return quaternion_from_matrix(np.column_stack((x, y, z)))

        def set_translate(path: str, xyz: np.ndarray) -> None:
            prim = stage.GetPrimAtPath(path)
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))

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

        def z_axis_cube(
            path: str,
            center: np.ndarray,
            z_axis: np.ndarray,
            scale: tuple[float, float, float],
            material: Sdf.Path,
        ) -> None:
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1.0)
            qx, qy, qz, qw = quat_from_z_axis(z_axis)
            xform = UsdGeom.Xformable(cube.GetPrim())
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
            xform.AddOrientOp().Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
            xform.AddScaleOp().Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
            bind(path, material)

        if bool(self.cfg.random_stem_spin):
            visual_spin_deg = 0.0
        else:
            visual_spin_deg = float(self.cfg.stem_spin_min_deg)
        scene = TomatoVineGeometry(tomato_z_spin_deg=visual_spin_deg)
        cylinder_between(
            f"{root_path}/main_vine",
            scene.main_visual_start,
            scene.main_visual_end,
            scene.object_radius * 0.15,
            stem_green,
        )

        for entry in scene.tomato_entries():
            tomato_root = f"{root_path}/tomatoes/tomato_{entry.index}"
            sphere(tomato_root, entry.position, scene.tomato_radius, tomato_red)
            cylinder_between(f"{tomato_root}_branch_0", entry.branch_start, entry.branch_elbow, scene.object_radius * 0.06, branch_green)
            cylinder_between(f"{tomato_root}_branch_1", entry.branch_elbow, entry.calyx_tip, scene.object_radius * 0.06, branch_green)
            cylinder_between(
                f"{tomato_root}_calyx_stem",
                entry.position + entry.stem_axis * scene.tomato_radius,
                entry.calyx_tip,
                scene.tomato_radius * 0.11,
                leaf_green,
            )
            for leaf_index, (leaf_center, leaf_axis) in enumerate(scene.leaf_specs_for_entry(entry)):
                z_axis_cube(
                    f"{tomato_root}_leaf_{leaf_index}",
                    leaf_center,
                    leaf_axis,
                    (
                        scene.tomato_radius * 0.72,
                        scene.tomato_radius * 0.20,
                        scene.tomato_radius * 0.08,
                    ),
                    leaf_green,
                )
            if bool(self.cfg.show_b_pose_visuals):
                b_pose = b_pose_for_entry(
                    entry,
                    pregrasp_distance=float(self.cfg.pregrasp_distance),
                    approach_sign=float(self.cfg.approach_sign),
                    gripper_x_sign=float(self.cfg.gripper_x_sign),
                )
                sphere(f"{root_path}/b_targets/b_{entry.index}", b_pose.b_position, scene.tomato_radius * 0.20, target_blue)
                cylinder_between(
                    f"{root_path}/b_to_c/b_to_c_{entry.index}",
                    b_pose.b_position,
                    b_pose.c_position,
                    scene.tomato_radius * 0.025,
                    path_white,
                )

        print(
            f"[UR5TomatoBPoseEnv] tomato visuals spawned stem_spin_deg={visual_spin_deg:.3f} "
            f"entries=8 root={root_path}",
            flush=True,
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clamp(-1.0, 1.0)

    def _apply_action(self) -> None:
        if self.cfg.control_mode == "joint_delta":
            joint_pos_des = self._joint_targets + self._actions[:, : len(self._ik_joint_ids)] * self.cfg.joint_action_scale
            joint_pos_des = torch.clamp(joint_pos_des, self._joint_lower, self._joint_upper)
            self._joint_targets[:] = joint_pos_des
            self._robot.set_joint_position_target(joint_pos_des, joint_ids=self._ik_joint_ids)
            return

        self._refresh_ee_pose()
        command = torch.zeros((self.num_envs, 6), device=self.device)
        command[:, :3] = self._actions[:, :3] * self.cfg.position_action_scale
        command[:, 3:6] = self._actions[:, 3:6] * self.cfg.rotation_action_scale
        self._ik_controller.set_command(command, ee_pos=self.ee_pos_b, ee_quat=self.ee_quat_b)

        jacobian = self._robot.root_physx_view.get_jacobians()[:, self._ee_jacobian_id, :, self._ik_joint_ids]
        joint_pos = self._robot.data.joint_pos[:, self._ik_joint_ids]
        joint_pos_des = self._ik_controller.compute(self.ee_pos_b, self.ee_quat_b, jacobian, joint_pos)
        joint_pos_des = torch.clamp(joint_pos_des, self._joint_lower, self._joint_upper)
        self._joint_targets[:] = joint_pos_des
        self._robot.set_joint_position_target(joint_pos_des, joint_ids=self._ik_joint_ids)

    def _get_observations(self) -> dict:
        self._refresh_ee_pose()
        self._refresh_obstacle_metrics()
        joint_pos = self._robot.data.joint_pos[:, self._ik_joint_ids]
        joint_vel = self._robot.data.joint_vel[:, self._ik_joint_ids]
        self.joint_pos_error = self.target_joint_pos - joint_pos
        self.command_target_error = self.target_joint_pos - self._joint_targets
        joint_pos_scaled = 2.0 * (joint_pos - self._joint_lower) / (self._joint_upper - self._joint_lower) - 1.0
        stem_spin_norm = (self.target_stem_spin_deg / 180.0).unsqueeze(-1)
        tomato_norm = (self.target_tomato_indices.float() / 7.0).unsqueeze(-1)
        min_clearance_norm = (self.min_obstacle_clearance / 0.10).unsqueeze(-1)
        mean_clearance_norm = (self.mean_obstacle_clearance / 0.10).unsqueeze(-1)
        collision_flag = self.collision_buf.float().unsqueeze(-1)
        clearance_margin_norm = ((self.min_obstacle_clearance - self.cfg.obstacle_clearance_m) / 0.10).unsqueeze(-1)
        obs = torch.cat(
            (
                joint_pos_scaled,
                joint_vel * self.cfg.dof_velocity_scale,
                self.pos_error,
                self.rot_error_axis_angle,
                stem_spin_norm,
                tomato_norm,
                self.joint_pos_error * self.cfg.joint_target_error_scale,
                self.command_target_error * self.cfg.joint_target_error_scale,
                min_clearance_norm,
                mean_clearance_norm,
                collision_flag,
                clearance_margin_norm,
            ),
            dim=-1,
        )
        return {"policy": torch.clamp(obs, -5.0, 5.0)}

    def _get_rewards(self) -> torch.Tensor:
        self._refresh_ee_pose()
        self._refresh_obstacle_metrics()
        distance_reward = torch.exp(-18.0 * self.distance)
        orientation_reward = torch.exp(-2.0 * self.rot_error)
        normalized_distance = self.distance / max(float(self.cfg.success_pos_tol), 1e-6)
        normalized_rotation = self.rot_error / max(float(self.cfg.success_rot_tol_rad), 1e-6)
        combined_pose_reward = torch.exp(-0.5 * (torch.square(normalized_distance) + torch.square(normalized_rotation)))
        joint_pos = self._robot.data.joint_pos[:, self._ik_joint_ids]
        self.joint_pos_error = self.target_joint_pos - joint_pos
        self.command_target_error = self.target_joint_pos - self._joint_targets
        joint_target_reward = torch.exp(-2.0 * torch.mean(torch.abs(self.joint_pos_error), dim=-1))
        oracle_action_reward = torch.zeros_like(joint_target_reward)
        if self.cfg.control_mode == "joint_delta":
            oracle_actions = torch.clamp(self.command_target_error / self.cfg.joint_action_scale, -1.0, 1.0)
            action_error = torch.mean(
                torch.abs(self._actions[:, : len(self._ik_joint_ids)] - oracle_actions),
                dim=-1,
            )
            oracle_action_reward = torch.exp(-8.0 * action_error)
        action_penalty = torch.sum(torch.square(self._actions), dim=-1)
        joint_vel_penalty = torch.sum(torch.square(self._robot.data.joint_vel[:, self._ik_joint_ids]), dim=-1)
        success = (self.distance <= self.cfg.success_pos_tol) & (self.rot_error <= self.cfg.success_rot_tol_rad)
        self.success_buf[:] = success
        obstacle_deficit = torch.clamp(float(self.cfg.obstacle_clearance_m) - self.min_obstacle_clearance, min=0.0)
        obstacle_clearance_reward = torch.exp(-60.0 * obstacle_deficit)
        collision_penalty = self.collision_buf.float()
        rewards = (
            self.cfg.rew_alive
            + self.cfg.rew_distance * distance_reward
            + self.cfg.rew_orientation * orientation_reward
            + self.cfg.rew_combined_pose * combined_pose_reward
            + self.cfg.rew_joint_target * joint_target_reward
            + self.cfg.rew_oracle_action * oracle_action_reward
            + self.cfg.rew_obstacle_clearance * obstacle_clearance_reward
            - self.cfg.rew_action_penalty * action_penalty
            - self.cfg.rew_joint_vel_penalty * joint_vel_penalty
            - self.cfg.rew_collision_penalty * collision_penalty
            + self.cfg.rew_success * success.float()
        )
        self.extras["log"] = {
            "distance_m": self.distance.mean(),
            "rot_error_rad": self.rot_error.mean(),
            "success_rate": success.float().mean(),
            "collision_rate": self.collision_buf.float().mean(),
            "min_obstacle_clearance_m": self.min_obstacle_clearance.mean(),
            "distance_reward": distance_reward.mean(),
            "orientation_reward": orientation_reward.mean(),
            "combined_pose_reward": combined_pose_reward.mean(),
            "joint_target_reward": joint_target_reward.mean(),
            "oracle_action_reward": oracle_action_reward.mean(),
            "obstacle_clearance_reward": obstacle_clearance_reward.mean(),
        }
        return rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._refresh_ee_pose()
        self._refresh_obstacle_metrics()
        success = (self.distance <= self.cfg.success_pos_tol) & (self.rot_error <= self.cfg.success_rot_tol_rad)
        self.success_buf[:] = success
        collision = self.collision_buf if bool(self.cfg.enable_obstacle_avoidance) else torch.zeros_like(success)
        self.last_success_dones[:] = success
        self.last_collision_dones[:] = collision & ~success
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = torch.zeros_like(success)
        if bool(self.cfg.terminate_on_success):
            terminated |= success
        if bool(self.cfg.terminate_on_collision):
            terminated |= collision
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        super()._reset_idx(env_ids)

        joint_pos = self._robot.data.default_joint_pos[env_ids].clone()
        if self.cfg.joint_reset_noise > 0.0:
            noise = sample_uniform(
                -self.cfg.joint_reset_noise,
                self.cfg.joint_reset_noise,
                joint_pos[:, self._ik_joint_ids].shape,
                self.device,
            )
            joint_pos[:, self._ik_joint_ids] += noise
            joint_pos[:, self._ik_joint_ids] = torch.clamp(
                joint_pos[:, self._ik_joint_ids],
                self._joint_lower,
                self._joint_upper,
            )
        joint_vel = torch.zeros_like(joint_pos)

        default_root_state = self._robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self._robot.set_joint_position_target(joint_pos[:, self._ik_joint_ids], joint_ids=self._ik_joint_ids, env_ids=env_ids)
        self._joint_targets[env_ids] = joint_pos[:, self._ik_joint_ids]

        self._sample_targets(env_ids)
        self._ik_controller.reset(env_ids)
        self._refresh_ee_pose(env_ids)

    def _sample_targets(self, env_ids: torch.Tensor) -> None:
        count = int(env_ids.numel())
        if int(self.cfg.target_tomato_index) >= 0:
            tomato_indices = np.full((count,), int(self.cfg.target_tomato_index), dtype=np.int64)
        else:
            tomato_indices = np.random.randint(0, 8, size=count, dtype=np.int64)

        if self.cfg.random_stem_spin:
            stem_spins = np.random.uniform(
                float(self.cfg.stem_spin_min_deg),
                float(self.cfg.stem_spin_max_deg),
                size=count,
            ).astype(np.float32)
        else:
            stem_spins = np.zeros((count,), dtype=np.float32)

        pos_np = np.zeros((count, 3), dtype=np.float32)
        quat_np = np.zeros((count, 4), dtype=np.float32)
        joint_targets = np.zeros((count, len(self.cfg.ik_joint_names_expr)), dtype=np.float32)
        for row, (tomato_index, stem_spin_deg) in enumerate(zip(tomato_indices, stem_spins, strict=True)):
            candidate_signs = (
                ((float(self.cfg.approach_sign), float(self.cfg.gripper_x_sign)),)
                if not bool(self.cfg.auto_select_pose_candidate)
                else ((1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (-1.0, 1.0))
            )
            home = np.array([HOME_JOINT_POS[name] for name in self.cfg.ik_joint_names_expr], dtype=np.float32)
            ranked_candidates: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
            for approach_sign, gripper_x_sign in candidate_signs:
                pose_np, pose_quat_np = _target_pose_arrays(
                    np.array([int(tomato_index)], dtype=np.int64),
                    np.array([float(stem_spin_deg)], dtype=np.float32),
                    self.cfg.pregrasp_distance,
                    approach_sign,
                    gripper_x_sign,
                )
                cache_key = (
                    int(tomato_index),
                    round(float(stem_spin_deg), 4),
                    round(float(self.cfg.pregrasp_distance), 4),
                    round(float(approach_sign), 4),
                    round(float(gripper_x_sign), 4),
                )
                cached = self._target_joint_cache.get(cache_key)
                if cached is None:
                    cached = self._pb_ik_solver.solve(pose_np[0], pose_quat_np[0])
                    self._target_joint_cache[cache_key] = cached
                abs_delta = np.abs(cached - home)
                ranked_candidates.append(
                    (
                        float(np.max(abs_delta)),
                        float(np.sum(abs_delta)),
                        pose_np[0],
                        pose_quat_np[0],
                        cached,
                    )
                )
            ranked_candidates.sort(key=lambda item: (item[0], item[1]))
            _max_joint_delta, _total_joint_delta, chosen_pos, chosen_quat, chosen_joints = ranked_candidates[0]
            pos_np[row] = chosen_pos
            quat_np[row] = chosen_quat
            joint_targets[row] = chosen_joints
        self.target_pos_b[env_ids] = torch.tensor(pos_np, dtype=torch.float32, device=self.device)
        self.target_quat_b[env_ids] = torch.tensor(quat_np, dtype=torch.float32, device=self.device)
        self.target_joint_pos[env_ids] = torch.tensor(joint_targets, dtype=torch.float32, device=self.device)
        self.target_tomato_indices[env_ids] = torch.tensor(tomato_indices, dtype=torch.long, device=self.device)
        self.target_stem_spin_deg[env_ids] = torch.tensor(stem_spins, dtype=torch.float32, device=self.device)
        self._sample_obstacles(env_ids, tomato_indices, stem_spins)

    def _sample_obstacles(
        self,
        env_ids: torch.Tensor,
        tomato_indices: np.ndarray,
        stem_spins_deg: np.ndarray,
    ) -> None:
        sphere_centers = np.zeros((len(tomato_indices), self._max_obstacle_spheres, 3), dtype=np.float32)
        sphere_radii = np.full((len(tomato_indices), self._max_obstacle_spheres), -1.0e6, dtype=np.float32)
        capsule_start = np.zeros((len(tomato_indices), self._max_obstacle_capsules, 3), dtype=np.float32)
        capsule_end = np.zeros_like(capsule_start)
        capsule_radii = np.full((len(tomato_indices), self._max_obstacle_capsules), -1.0e6, dtype=np.float32)

        for row, (target_index, stem_spin_deg) in enumerate(zip(tomato_indices, stem_spins_deg, strict=True)):
            scene = TomatoVineGeometry(tomato_z_spin_deg=float(stem_spin_deg))
            tomato_radius = scene.tomato_radius * float(self.cfg.obstacle_tomato_radius_scale)
            branch_radius = scene.object_radius * 0.06 * float(self.cfg.obstacle_capsule_radius_scale)
            calyx_radius = scene.tomato_radius * 0.11 * float(self.cfg.obstacle_capsule_radius_scale)
            main_radius = scene.object_radius * 0.15 * float(self.cfg.obstacle_capsule_radius_scale)

            entries = scene.tomato_entries()
            for sphere_index, entry in enumerate(entries):
                sphere_centers[row, sphere_index] = entry.position.astype(np.float32)
                if bool(self.cfg.target_tomato_is_obstacle) or int(entry.index) != int(target_index):
                    sphere_radii[row, sphere_index] = float(tomato_radius)

            capsule_index = 0
            capsule_start[row, capsule_index] = scene.main_visual_start.astype(np.float32)
            capsule_end[row, capsule_index] = scene.main_visual_end.astype(np.float32)
            capsule_radii[row, capsule_index] = float(main_radius)
            capsule_index += 1
            for entry in entries:
                capsule_start[row, capsule_index] = entry.branch_start.astype(np.float32)
                capsule_end[row, capsule_index] = entry.branch_elbow.astype(np.float32)
                capsule_radii[row, capsule_index] = float(branch_radius)
                capsule_index += 1
                capsule_start[row, capsule_index] = entry.branch_elbow.astype(np.float32)
                capsule_end[row, capsule_index] = entry.calyx_tip.astype(np.float32)
                capsule_radii[row, capsule_index] = float(branch_radius)
                capsule_index += 1
                capsule_start[row, capsule_index] = (
                    entry.position + entry.stem_axis * scene.tomato_radius
                ).astype(np.float32)
                capsule_end[row, capsule_index] = entry.calyx_tip.astype(np.float32)
                capsule_radii[row, capsule_index] = float(calyx_radius)
                capsule_index += 1

        self.obstacle_sphere_centers_b[env_ids] = torch.tensor(sphere_centers, dtype=torch.float32, device=self.device)
        self.obstacle_sphere_radii[env_ids] = torch.tensor(sphere_radii, dtype=torch.float32, device=self.device)
        self.obstacle_capsule_start_b[env_ids] = torch.tensor(capsule_start, dtype=torch.float32, device=self.device)
        self.obstacle_capsule_end_b[env_ids] = torch.tensor(capsule_end, dtype=torch.float32, device=self.device)
        self.obstacle_capsule_radii[env_ids] = torch.tensor(capsule_radii, dtype=torch.float32, device=self.device)

    @staticmethod
    def _point_segment_distance(points: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
        segment = end - start
        segment_len_sq = torch.clamp(torch.sum(torch.square(segment), dim=-1), min=1e-9)
        point_to_start = points[:, :, None, :] - start[:, None, :, :]
        t = torch.sum(point_to_start * segment[:, None, :, :], dim=-1) / segment_len_sq[:, None, :]
        t = torch.clamp(t, 0.0, 1.0)
        closest = start[:, None, :, :] + t[..., None] * segment[:, None, :, :]
        return torch.linalg.norm(points[:, :, None, :] - closest, dim=-1)

    def _refresh_obstacle_metrics(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        if not bool(self.cfg.enable_obstacle_avoidance):
            self.min_obstacle_clearance[env_ids] = 1.0
            self.mean_obstacle_clearance[env_ids] = 1.0
            self.collision_buf[env_ids] = False
            return

        body_pose_w = self._robot.data.body_pose_w[env_ids][:, self._obstacle_body_ids]
        root_pose_w = self._robot.data.root_pose_w[env_ids]
        env_count = int(body_pose_w.shape[0])
        body_count = int(body_pose_w.shape[1])
        root_pos = root_pose_w[:, None, 0:3].expand(env_count, body_count, 3).reshape(-1, 3)
        root_quat = root_pose_w[:, None, 3:7].expand(env_count, body_count, 4).reshape(-1, 4)
        body_pos = body_pose_w[:, :, 0:3].reshape(-1, 3)
        body_quat = body_pose_w[:, :, 3:7].reshape(-1, 4)
        body_points_b, _body_quat_b = subtract_frame_transforms(root_pos, root_quat, body_pos, body_quat)
        body_points_b = body_points_b.reshape(env_count, body_count, 3)

        sphere_distance = torch.linalg.norm(
            body_points_b[:, :, None, :] - self.obstacle_sphere_centers_b[env_ids][:, None, :, :],
            dim=-1,
        )
        sphere_clearance = (
            sphere_distance
            - self.obstacle_sphere_radii[env_ids][:, None, :]
            - float(self.cfg.obstacle_body_radius_m)
        )

        capsule_distance = self._point_segment_distance(
            body_points_b,
            self.obstacle_capsule_start_b[env_ids],
            self.obstacle_capsule_end_b[env_ids],
        )
        capsule_clearance = (
            capsule_distance
            - self.obstacle_capsule_radii[env_ids][:, None, :]
            - float(self.cfg.obstacle_body_radius_m)
        )

        per_body_clearance = torch.minimum(
            torch.min(sphere_clearance, dim=-1).values,
            torch.min(capsule_clearance, dim=-1).values,
        )
        self.min_obstacle_clearance[env_ids] = torch.min(per_body_clearance, dim=-1).values
        self.mean_obstacle_clearance[env_ids] = torch.mean(per_body_clearance, dim=-1)
        self.collision_buf[env_ids] = self.min_obstacle_clearance[env_ids] <= float(self.cfg.obstacle_fail_margin_m)

    def _refresh_ee_pose(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        ee_pose_w = self._robot.data.body_pose_w[env_ids, self._ee_body_id]
        root_pose_w = self._robot.data.root_pose_w[env_ids]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],
            ee_pose_w[:, 3:7],
        )
        self.ee_pos_b[env_ids] = ee_pos_b
        self.ee_quat_b[env_ids] = ee_quat_b
        self.pos_error[env_ids] = self.target_pos_b[env_ids] - ee_pos_b
        self.rot_error_axis_angle[env_ids] = quat_box_minus(self.target_quat_b[env_ids], ee_quat_b)
        self.rot_error[env_ids] = quat_error_magnitude(self.target_quat_b[env_ids], ee_quat_b)
        self.distance[env_ids] = torch.linalg.norm(self.pos_error[env_ids], dim=-1)
