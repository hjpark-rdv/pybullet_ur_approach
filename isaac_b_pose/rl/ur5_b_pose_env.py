#!/usr/bin/env python3
"""Isaac Lab DirectRLEnv for driving the real UR5/tool articulation to tomato B poses."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
ISAAC_B_POSE_DIR = THIS_DIR.parent
if str(ISAAC_B_POSE_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_B_POSE_DIR))

from b_pose_geometry import TomatoVineGeometry, b_pose_for_entry, quaternion_from_matrix  # noqa: E402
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
        import pybullet as p

        if urdf_path is None:
            urdf_path = Path("/tmp/pybullet_ur_approach_rviz_ur5_tool_rl.urdf")
        urdf_path = Path(urdf_path)
        if not urdf_path.exists():
            export_urdf(urdf_path, REPO_ROOT)

        self.p = p
        self.client_id = p.connect(p.DIRECT)
        self.robot_id = p.loadURDF(str(urdf_path), useFixedBase=True, physicsClientId=self.client_id)
        self.joint_names = tuple(HOME_JOINT_POS.keys())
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
    observation_space = 40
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

    # reset
    joint_reset_noise = 0.0

    # success thresholds
    success_pos_tol = 0.025
    success_rot_tol_rad = math.radians(18.0)

    # reward scales
    rew_alive = 0.05
    rew_success = 20.0
    rew_distance = 4.0
    rew_orientation = 6.0
    rew_combined_pose = 12.0
    rew_joint_target = 4.0
    rew_oracle_action = 10.0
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

        self.ee_pos_b = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_quat_b = torch.zeros((self.num_envs, 4), device=self.device)
        self.pos_error = torch.zeros((self.num_envs, 3), device=self.device)
        self.rot_error_axis_angle = torch.zeros((self.num_envs, 3), device=self.device)
        self.rot_error = torch.zeros((self.num_envs,), device=self.device)
        self.distance = torch.zeros((self.num_envs,), device=self.device)

        print(
            "[UR5TomatoBPoseEnv] "
            f"num_envs={self.num_envs} device={self.device} "
            f"ik_joints={self.cfg.ik_joint_names_expr} ee_body={self.cfg.ee_body_name}",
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
        joint_pos = self._robot.data.joint_pos[:, self._ik_joint_ids]
        joint_vel = self._robot.data.joint_vel[:, self._ik_joint_ids]
        self.joint_pos_error = self.target_joint_pos - joint_pos
        self.command_target_error = self.target_joint_pos - self._joint_targets
        joint_pos_scaled = 2.0 * (joint_pos - self._joint_lower) / (self._joint_upper - self._joint_lower) - 1.0
        stem_spin_norm = (self.target_stem_spin_deg / 180.0).unsqueeze(-1)
        tomato_norm = (self.target_tomato_indices.float() / 7.0).unsqueeze(-1)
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
            ),
            dim=-1,
        )
        return {"policy": torch.clamp(obs, -5.0, 5.0)}

    def _get_rewards(self) -> torch.Tensor:
        self._refresh_ee_pose()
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
        rewards = (
            self.cfg.rew_alive
            + self.cfg.rew_distance * distance_reward
            + self.cfg.rew_orientation * orientation_reward
            + self.cfg.rew_combined_pose * combined_pose_reward
            + self.cfg.rew_joint_target * joint_target_reward
            + self.cfg.rew_oracle_action * oracle_action_reward
            - self.cfg.rew_action_penalty * action_penalty
            - self.cfg.rew_joint_vel_penalty * joint_vel_penalty
            + self.cfg.rew_success * success.float()
        )
        self.extras["log"] = {
            "distance_m": self.distance.mean(),
            "rot_error_rad": self.rot_error.mean(),
            "success_rate": success.float().mean(),
            "distance_reward": distance_reward.mean(),
            "orientation_reward": orientation_reward.mean(),
            "combined_pose_reward": combined_pose_reward.mean(),
            "joint_target_reward": joint_target_reward.mean(),
            "oracle_action_reward": oracle_action_reward.mean(),
        }
        return rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._refresh_ee_pose()
        success = (self.distance <= self.cfg.success_pos_tol) & (self.rot_error <= self.cfg.success_rot_tol_rad)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return success, time_out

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
