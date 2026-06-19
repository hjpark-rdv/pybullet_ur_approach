#!/usr/bin/env python3
"""Train a PPO policy for the Isaac Lab UR5 tomato B-pose approach environment."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--timesteps", type=int, default=50_000)
parser.add_argument("--n-steps", type=int, default=64)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--target-tomato-index", type=int, default=-1)
parser.add_argument("--stem-spin-deg", type=float, default=None)
parser.add_argument("--control-mode", choices=("task_space_ik", "joint_delta"), default="task_space_ik")
parser.add_argument("--pregrasp-distance", type=float, default=None)
parser.add_argument("--approach-sign", type=float, default=None)
parser.add_argument("--gripper-x-sign", type=float, default=None)
parser.add_argument("--disable-auto-pose-candidate", action="store_true")
parser.add_argument("--robot-usd-path", type=Path, default=None)
parser.add_argument("--log-dir", type=Path, default=Path("logs/isaac_ur5_b_pose_ppo"))
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--validate-steps", type=int, default=240)
parser.add_argument("--bc-epochs", type=int, default=0)
parser.add_argument("--bc-collect-steps", type=int, default=160)
parser.add_argument("--bc-trajectory-library", type=Path, default=None)
parser.add_argument("--bc-trajectory-epochs", type=int, default=0)
parser.add_argument("--bc-trajectory-repeat", type=int, default=1)
parser.add_argument("--bc-trajectory-max-records", type=int, default=0)
parser.add_argument("--bc-trajectory-observation-mode", choices=("sim", "synthetic"), default="sim")
parser.add_argument("--bc-trajectory-action-mode", choices=("next_point", "goal_delta"), default="goal_delta")
parser.add_argument("--bc-trajectory-interp-samples", type=int, default=0)
parser.add_argument("--bc-trajectory-overshoot-samples", type=int, default=0)
parser.add_argument("--bc-trajectory-overshoot-ratio", type=float, default=0.20)
parser.add_argument("--bc-trajectory-rollout-steps", type=int, default=0)
parser.add_argument("--validate-target-indices", default="")
parser.add_argument("--validate-trajectory-library", action="store_true")
parser.add_argument("--validate-trajectory-max-records", type=int, default=0)
parser.add_argument("--progress-bar", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402

from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "isaac_b_pose" / "rl") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "isaac_b_pose" / "rl"))

from ur5_b_pose_env import UR5TomatoBPoseEnv, UR5TomatoBPoseEnvCfg  # noqa: E402


class ProgressCallback(BaseCallback):
    def __init__(self, print_every: int = 2_000):
        super().__init__()
        self.print_every = int(print_every)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.print_every == 0:
            env = self.training_env.unwrapped
            raw_env = env.env.unwrapped if hasattr(env, "env") else env
            raw_env._refresh_ee_pose()
            print(
                f"[train] steps={self.num_timesteps} "
                f"mean_dist={raw_env.distance.mean().item():.4f}m "
                f"mean_rot={raw_env.rot_error.mean().item():.4f}rad "
                f"last_success={raw_env.extras.get('log', {}).get('success_rate', torch.tensor(0.0)).item():.3f} "
                f"last_collision={raw_env.extras.get('log', {}).get('collision_rate', torch.tensor(0.0)).item():.3f}",
                flush=True,
            )
        return True


def oracle_joint_delta_actions(env: UR5TomatoBPoseEnv) -> torch.Tensor:
    actions = torch.zeros((env.num_envs, env.cfg.action_space), device=env.device)
    if env.cfg.control_mode == "joint_delta":
        actions[:, : len(env._ik_joint_ids)] = torch.clamp(
            (env.target_joint_pos - env._joint_targets) / env.cfg.joint_action_scale,
            -1.0,
            1.0,
        )
    else:
        env._refresh_ee_pose()
        actions[:, :3] = torch.clamp(env.pos_error / env.cfg.position_action_scale, -1.0, 1.0)
        actions[:, 3:6] = torch.clamp(env.rot_error_axis_angle / env.cfg.rotation_action_scale, -1.0, 1.0)
    return actions


def behavior_clone_oracle(model: PPO, env: UR5TomatoBPoseEnv, collect_steps: int, epochs: int) -> None:
    if epochs <= 0:
        return
    obs, _ = env.reset()
    obs_batches = []
    action_batches = []
    with torch.no_grad():
        for _ in range(int(collect_steps)):
            actions = oracle_joint_delta_actions(env)
            obs_batches.append(obs["policy"].detach().clone())
            action_batches.append(actions.detach().clone())
            obs, _rew, _terminated, _truncated, _info = env.step(actions)

    obs_tensor = torch.cat(obs_batches, dim=0).to(model.device)
    action_tensor = torch.cat(action_batches, dim=0).to(model.device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    batch_size = min(8192, int(obs_tensor.shape[0]))
    model.policy.set_training_mode(True)
    for epoch in range(int(epochs)):
        permutation = torch.randperm(obs_tensor.shape[0], device=model.device)
        losses = []
        for start in range(0, obs_tensor.shape[0], batch_size):
            indices = permutation[start : start + batch_size]
            distribution = model.policy.get_distribution(obs_tensor[indices])
            mean_action = distribution.distribution.mean
            loss = torch.mean(torch.square(mean_action - action_tensor[indices]))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(
            f"[bc] epoch={epoch + 1}/{epochs} loss={np.mean(losses):.6f} samples={obs_tensor.shape[0]}",
            flush=True,
        )
    env.reset()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_absolute():
        path = REPO_ROOT / path
    records: list[dict[str, Any]] = []
    with path.expanduser().open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _record_object_id(record: dict[str, Any]) -> str:
    if record.get("library_object_id"):
        return str(record["library_object_id"])
    try:
        value = record["context"]["perception_observation"]["selected_tomato"]["object_id"]
        if value:
            return str(value)
    except (KeyError, TypeError):
        pass
    try:
        value = record["context"]["selected_object_id"]
        if value:
            return str(value)
    except (KeyError, TypeError):
        pass
    return str(record.get("selected_object_id") or record.get("object_id") or "")


def _tomato_index_from_object_id(object_id: str) -> int | None:
    match = re.search(r"(?:other_)?tomato_(\d+)$", object_id)
    if match:
        return int(match.group(1))
    if object_id == "target_tomato":
        return 0
    return None


def _trajectory_joint_vectors(record: dict[str, Any], env: UR5TomatoBPoseEnv) -> list[torch.Tensor]:
    candidate = record.get("candidate")
    if not isinstance(candidate, dict):
        return []
    trajectory = candidate.get("trajectory")
    if not isinstance(trajectory, dict):
        return []
    joint_names = trajectory.get("joint_names")
    points = trajectory.get("points")
    if not isinstance(joint_names, list) or not isinstance(points, list):
        return []
    index_by_name = {str(name): index for index, name in enumerate(joint_names)}
    vectors: list[torch.Tensor] = []
    for point in points:
        positions = None
        if isinstance(point, dict):
            positions = point.get("positions")
            if positions is None:
                positions = point.get("q")
        if not isinstance(positions, list):
            continue
        values: list[float] = []
        missing = False
        for joint_name in env.cfg.ik_joint_names_expr:
            source_index = index_by_name.get(joint_name)
            if source_index is None or source_index >= len(positions):
                missing = True
                break
            values.append(float(positions[source_index]))
        if not missing:
            vectors.append(torch.tensor(values, dtype=torch.float32, device=env.device))
    return vectors


def _quat_wxyz_from_rpy(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return torch.tensor([qw, qx, qy, qz], dtype=torch.float32)


def _planning_pose_from_record(record: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor] | None:
    try:
        pose = record["candidate"]["planning_pose"]
        xyz = pose["xyz"]
        rpy = pose["rpy_rad"]
        if len(xyz) != 3 or len(rpy) != 3:
            return None
        pos = torch.tensor([float(value) for value in xyz], dtype=torch.float32)
        quat = _quat_wxyz_from_rpy(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        return pos, quat
    except (KeyError, TypeError, ValueError):
        return None


def _apply_curated_target(
    env: UR5TomatoBPoseEnv,
    record: dict[str, Any],
    q_goal: torch.Tensor,
    tomato_index: int,
    stem_spin_deg: float,
    *,
    use_final_joint_fk_pose: bool = True,
) -> None:
    # The saved MoveIt planning pose is not guaranteed to use the same end-effector
    # frame as this Isaac environment (`grasp_tf`).  For curated BC/evaluation,
    # the only fully reliable target is the FK pose produced by the saved final
    # joint state in this Isaac robot.  Use that as B so pose rewards,
    # observations, and supervised joint targets all describe the same endpoint.
    _ = record
    env.target_joint_pos[:] = q_goal.to(env.device).unsqueeze(0).expand(env.num_envs, -1)
    env.target_tomato_indices[:] = int(tomato_index)
    env.target_stem_spin_deg[:] = float(stem_spin_deg)
    if use_final_joint_fk_pose:
        target_pos_b, target_quat_b = _fk_pose_from_joint_target(env, q_goal)
        env.target_pos_b[:] = target_pos_b
        env.target_quat_b[:] = target_quat_b
        env._refresh_ee_pose()


def _fk_pose_from_joint_target(env: UR5TomatoBPoseEnv, q_goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    saved_joint_pos = env._robot.data.joint_pos.clone()
    saved_joint_vel = env._robot.data.joint_vel.clone()
    saved_joint_targets = env._joint_targets.clone()

    q_goal_batch = q_goal.to(env.device).unsqueeze(0).expand(env.num_envs, -1)
    probe_joint_pos = saved_joint_pos.clone()
    probe_joint_pos[:, env._ik_joint_ids] = q_goal_batch
    probe_joint_vel = torch.zeros_like(saved_joint_vel)

    env._robot.write_joint_state_to_sim(probe_joint_pos, probe_joint_vel)
    env._robot.set_joint_position_target(q_goal_batch, joint_ids=env._ik_joint_ids)
    env.sim.forward()
    env._robot.update(0.0)
    env._refresh_ee_pose()

    target_pos_b = env.ee_pos_b.detach().clone()
    target_quat_b = env.ee_quat_b.detach().clone()

    env._robot.write_joint_state_to_sim(saved_joint_pos, saved_joint_vel)
    env._robot.set_joint_position_target(saved_joint_targets, joint_ids=env._ik_joint_ids)
    env._joint_targets[:] = saved_joint_targets
    env.sim.forward()
    env._robot.update(0.0)
    env._refresh_ee_pose()
    return target_pos_b, target_quat_b


def _synthetic_joint_delta_observation(
    env: UR5TomatoBPoseEnv,
    q_current: torch.Tensor,
    q_goal: torch.Tensor,
    tomato_index: int,
    stem_spin_deg: float,
) -> torch.Tensor:
    q_current = q_current.to(env.device)
    q_goal = q_goal.to(env.device)
    joint_pos_scaled = 2.0 * (q_current - env._joint_lower) / (env._joint_upper - env._joint_lower) - 1.0
    joint_vel_scaled = torch.zeros_like(q_current)
    pos_error = torch.zeros((3,), dtype=torch.float32, device=env.device)
    rot_error_axis_angle = torch.zeros((3,), dtype=torch.float32, device=env.device)
    joint_error = (q_goal - q_current) * env.cfg.joint_target_error_scale
    min_clearance = torch.tensor([1.0], dtype=torch.float32, device=env.device)
    mean_clearance = torch.tensor([1.0], dtype=torch.float32, device=env.device)
    collision_flag = torch.tensor([0.0], dtype=torch.float32, device=env.device)
    clearance_margin = torch.tensor(
        [(0.10 - float(env.cfg.obstacle_clearance_m)) / 0.10],
        dtype=torch.float32,
        device=env.device,
    )
    obs = torch.cat(
        (
            joint_pos_scaled,
            joint_vel_scaled,
            pos_error,
            rot_error_axis_angle,
            torch.tensor([float(stem_spin_deg) / 180.0], dtype=torch.float32, device=env.device),
            torch.tensor([float(tomato_index) / 7.0], dtype=torch.float32, device=env.device),
            joint_error,
            joint_error,
            min_clearance,
            mean_clearance,
            collision_flag,
            clearance_margin,
        ),
        dim=0,
    )
    return torch.clamp(obs, -5.0, 5.0).unsqueeze(0)


def _parse_validate_target_indices(value: str) -> list[int]:
    indices: list[int] = []
    for token in str(value or "").replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        indices.append(int(token))
    return indices


def behavior_clone_trajectory_library(
    model: PPO,
    env: UR5TomatoBPoseEnv,
    library_path: Path | None,
    epochs: int,
    repeat: int,
    max_records: int,
) -> dict[str, Any]:
    if epochs <= 0 or library_path is None:
        return {"enabled": False, "samples": 0, "records": 0, "objects": {}}
    if not library_path.is_absolute():
        library_path = REPO_ROOT / library_path
    print(f"[bc_trajectory] reading library={library_path}", flush=True)
    records = _read_jsonl(library_path)
    print(f"[bc_trajectory] loaded_records={len(records)} library={library_path}", flush=True)
    if max_records > 0:
        records = records[: int(max_records)]
        print(f"[bc_trajectory] max_records applied, using_records={len(records)}", flush=True)
    if not records:
        raise RuntimeError(f"No curated trajectory records found: {library_path}")
    if env.cfg.control_mode != "joint_delta":
        raise RuntimeError("Curated trajectory BC currently requires --control-mode joint_delta.")

    obs_batches: list[torch.Tensor] = []
    action_batches: list[torch.Tensor] = []
    object_counts: dict[str, int] = {}
    used_records = 0

    original_target_index = int(env.cfg.target_tomato_index)
    original_random_stem_spin = bool(env.cfg.random_stem_spin)
    original_stem_min = float(env.cfg.stem_spin_min_deg)
    original_stem_max = float(env.cfg.stem_spin_max_deg)

    fixed_stem_spin = float(args_cli.stem_spin_deg) if args_cli.stem_spin_deg is not None else 0.0
    observation_mode = str(args_cli.bc_trajectory_observation_mode)
    action_mode = str(args_cli.bc_trajectory_action_mode)
    interp_samples = max(0, int(args_cli.bc_trajectory_interp_samples))
    overshoot_samples = max(0, int(args_cli.bc_trajectory_overshoot_samples))
    overshoot_ratio = max(0.0, float(args_cli.bc_trajectory_overshoot_ratio))
    rollout_steps = max(0, int(args_cli.bc_trajectory_rollout_steps))
    try:
        env.cfg.random_stem_spin = False
        env.cfg.stem_spin_min_deg = fixed_stem_spin
        env.cfg.stem_spin_max_deg = fixed_stem_spin
        print(
            f"[bc_trajectory] building samples observation_mode={observation_mode} "
            f"action_mode={action_mode} interp_samples={interp_samples} "
            f"overshoot_samples={overshoot_samples} overshoot_ratio={overshoot_ratio:.3f} "
            f"rollout_steps={rollout_steps} "
            f"repeat={max(1, int(repeat))}",
            flush=True,
        )
        for record in records:
            object_id = _record_object_id(record)
            tomato_index = _tomato_index_from_object_id(object_id)
            joint_vectors = _trajectory_joint_vectors(record, env)
            if tomato_index is None or len(joint_vectors) < 2:
                continue

            used_records += 1
            object_counts[object_id] = object_counts.get(object_id, 0) + 1
            q_goal = joint_vectors[-1]
            if observation_mode == "sim":
                env.cfg.target_tomato_index = int(tomato_index)
                env.reset()
                _apply_curated_target(env, record, q_goal, int(tomato_index), fixed_stem_spin)

            q_currents = list(joint_vectors[:-1])
            q_nexts = list(joint_vectors[1:])
            if interp_samples > 0:
                q_start = joint_vectors[0]
                for alpha in torch.linspace(0.0, 1.0, interp_samples + 2, device=env.device)[1:-1]:
                    q_currents.append((1.0 - alpha) * q_start + alpha * q_goal)
                    q_nexts.append(q_goal)
            # During rollout, the commanded joint target can drift a little past
            # the final pose before the policy has learned to brake.  Add target
            # and beyond-target states so BC teaches zero/reverse actions near B.
            q_currents.append(q_goal)
            q_nexts.append(q_goal)
            if overshoot_samples > 0 and overshoot_ratio > 0.0:
                q_start = joint_vectors[0]
                direction = q_goal - q_start
                for alpha in torch.linspace(
                    1.0,
                    1.0 + overshoot_ratio,
                    overshoot_samples + 2,
                    device=env.device,
                )[1:-1]:
                    q_currents.append(q_start + alpha * direction)
                    q_nexts.append(q_goal)

            for q_current, q_next in zip(q_currents, q_nexts, strict=True):
                if observation_mode == "sim":
                    full_joint_pos = env._robot.data.joint_pos.clone()
                    full_joint_vel = torch.zeros_like(full_joint_pos)
                    q_current_batch = q_current.unsqueeze(0).expand(env.num_envs, -1)
                    full_joint_pos[:, env._ik_joint_ids] = q_current_batch
                    env._robot.write_joint_state_to_sim(full_joint_pos, full_joint_vel)
                    env._robot.set_joint_position_target(q_current_batch, joint_ids=env._ik_joint_ids)
                    env._joint_targets[:] = q_current_batch
                    env.sim.forward()
                    env._robot.update(0.0)
                    obs_batches.append(env._get_observations()["policy"][0:1].detach().clone())
                else:
                    obs_batches.append(
                        _synthetic_joint_delta_observation(env, q_current, q_goal, int(tomato_index), fixed_stem_spin)
                    )
                action = torch.zeros((1, env.cfg.action_space), dtype=torch.float32, device=env.device)
                q_action_target = q_goal if action_mode == "goal_delta" else q_next
                action[:, : len(env._ik_joint_ids)] = torch.clamp(
                    (q_action_target.unsqueeze(0) - q_current.unsqueeze(0)) / env.cfg.joint_action_scale,
                    -1.0,
                    1.0,
                )
                action_batches.append(action.detach().clone())

            if observation_mode == "sim" and rollout_steps > 0:
                env.cfg.target_tomato_index = int(tomato_index)
                env.reset()
                _apply_curated_target(env, record, q_goal, int(tomato_index), fixed_stem_spin)
                obs = env._get_observations()
                for _step in range(rollout_steps):
                    action = torch.zeros((env.num_envs, env.cfg.action_space), dtype=torch.float32, device=env.device)
                    action[:, : len(env._ik_joint_ids)] = torch.clamp(
                        (env.target_joint_pos - env._joint_targets) / env.cfg.joint_action_scale,
                        -1.0,
                        1.0,
                    )
                    obs_batches.append(obs["policy"][0:1].detach().clone())
                    action_batches.append(action[0:1].detach().clone())
                    obs, _rew, _terminated, _truncated, _info = env.step(action)
                    if (
                        env.distance[0].item() <= env.cfg.success_pos_tol
                        and env.rot_error[0].item() <= env.cfg.success_rot_tol_rad
                    ):
                        # Add a few settle samples around B so the policy learns
                        # to stop instead of driving through the target.
                        for _hold in range(8):
                            zero_action = torch.zeros_like(action)
                            obs_batches.append(obs["policy"][0:1].detach().clone())
                            action_batches.append(zero_action[0:1].detach().clone())
                            obs, _rew, _terminated, _truncated, _info = env.step(zero_action)
                        break
    finally:
        env.cfg.target_tomato_index = original_target_index
        env.cfg.random_stem_spin = original_random_stem_spin
        env.cfg.stem_spin_min_deg = original_stem_min
        env.cfg.stem_spin_max_deg = original_stem_max

    if int(repeat) > 1 and obs_batches:
        base_obs = list(obs_batches)
        base_actions = list(action_batches)
        for _ in range(int(repeat) - 1):
            obs_batches.extend(tensor.clone() for tensor in base_obs)
            action_batches.extend(tensor.clone() for tensor in base_actions)
        object_counts = {key: value * int(repeat) for key, value in object_counts.items()}
        used_records *= int(repeat)

    if not obs_batches:
        raise RuntimeError(f"Curated trajectory library did not produce any BC samples: {library_path}")

    obs_tensor = torch.cat(obs_batches, dim=0).to(model.device)
    action_tensor = torch.cat(action_batches, dim=0).to(model.device)
    print(
        f"[bc_trajectory] built samples={obs_tensor.shape[0]} records={used_records} "
        f"objects={object_counts}; starting supervised updates ...",
        flush=True,
    )
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    batch_size = min(8192, int(obs_tensor.shape[0]))
    model.policy.set_training_mode(True)
    for epoch in range(int(epochs)):
        permutation = torch.randperm(obs_tensor.shape[0], device=model.device)
        losses = []
        for start in range(0, obs_tensor.shape[0], batch_size):
            indices = permutation[start : start + batch_size]
            distribution = model.policy.get_distribution(obs_tensor[indices])
            mean_action = distribution.distribution.mean
            loss = torch.mean(torch.square(mean_action - action_tensor[indices]))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(
            f"[bc_trajectory] epoch={epoch + 1}/{epochs} "
            f"loss={np.mean(losses):.6f} samples={obs_tensor.shape[0]} "
            f"records={used_records} objects={object_counts}",
            flush=True,
        )

    return {
        "enabled": True,
        "library": str(library_path.expanduser()),
        "epochs": int(epochs),
        "repeat": int(repeat),
        "overshoot_samples": int(overshoot_samples),
        "overshoot_ratio": float(overshoot_ratio),
        "rollout_steps": int(rollout_steps),
        "samples": int(obs_tensor.shape[0]),
        "records": int(used_records),
        "objects": object_counts,
    }


def make_cfg() -> UR5TomatoBPoseEnvCfg:
    cfg = UR5TomatoBPoseEnvCfg()
    cfg.scene.num_envs = int(args_cli.num_envs)
    cfg.sim.device = args_cli.device
    cfg.control_mode = str(args_cli.control_mode)
    cfg.action_space = 8 if cfg.control_mode == "joint_delta" else 6
    if args_cli.pregrasp_distance is not None:
        cfg.pregrasp_distance = float(args_cli.pregrasp_distance)
    if args_cli.approach_sign is not None:
        cfg.approach_sign = 1.0 if float(args_cli.approach_sign) >= 0.0 else -1.0
    if args_cli.gripper_x_sign is not None:
        cfg.gripper_x_sign = 1.0 if float(args_cli.gripper_x_sign) >= 0.0 else -1.0
    if args_cli.disable_auto_pose_candidate:
        cfg.auto_select_pose_candidate = False
    cfg.target_tomato_index = int(args_cli.target_tomato_index)
    if args_cli.stem_spin_deg is None:
        cfg.random_stem_spin = True
    else:
        cfg.random_stem_spin = False
        cfg.stem_spin_min_deg = float(args_cli.stem_spin_deg)
        cfg.stem_spin_max_deg = float(args_cli.stem_spin_deg)
    if args_cli.robot_usd_path is not None:
        cfg.robot_usd_path = str(args_cli.robot_usd_path.expanduser().resolve())
    cfg.seed = int(args_cli.seed)
    return cfg


def validate_policy(model: PPO, env: UR5TomatoBPoseEnv, steps: int) -> dict[str, float]:
    obs, _ = env.reset()
    best_success = 0.0
    best_dist = float("inf")
    best_rot = float("inf")
    success_events = 0.0
    collision_events = 0.0
    timeout_events = 0.0
    success_seen = torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
    for _ in range(int(steps)):
        action_np, _ = model.predict(obs["policy"].detach().cpu().numpy(), deterministic=True)
        actions = torch.as_tensor(action_np, dtype=torch.float32, device=env.device)
        obs, _rew, terminated, truncated, _info = env.step(actions)
        success_dones = env.last_success_dones
        collision_dones = env.last_collision_dones
        success_seen |= success_dones
        success_events += float(success_dones.float().sum().item())
        collision_events += float(collision_dones.float().sum().item())
        timeout_events += float(truncated.float().sum().item())
        env._refresh_ee_pose()
        pose_success = (
            (env.distance <= env.cfg.success_pos_tol)
            & (env.rot_error <= env.cfg.success_rot_tol_rad)
        ).float().mean().item()
        success = max(float(success_dones.float().mean().item()), pose_success)
        best_success = max(best_success, success)
        best_dist = min(best_dist, env.distance.mean().item())
        best_rot = min(best_rot, env.rot_error.mean().item())
    return {
        "best_success": best_success,
        "rollout_success_coverage": float(success_seen.float().mean().item()),
        "episode_success_rate": success_events / max(success_events + collision_events + timeout_events, 1.0),
        "success_events": success_events,
        "collision_events": collision_events,
        "timeout_events": timeout_events,
        "best_mean_distance_m": best_dist,
        "best_mean_rotation_rad": best_rot,
    }


def validate_policy_for_targets(model: PPO, env: UR5TomatoBPoseEnv, steps: int, target_indices: list[int]) -> dict[str, Any]:
    if not target_indices:
        return validate_policy(model, env, steps)
    original_target_index = int(env.cfg.target_tomato_index)
    original_random_stem_spin = bool(env.cfg.random_stem_spin)
    original_stem_min = float(env.cfg.stem_spin_min_deg)
    original_stem_max = float(env.cfg.stem_spin_max_deg)
    results: dict[str, Any] = {}
    try:
        env.cfg.random_stem_spin = False
        fixed_stem_spin = float(args_cli.stem_spin_deg) if args_cli.stem_spin_deg is not None else 0.0
        env.cfg.stem_spin_min_deg = fixed_stem_spin
        env.cfg.stem_spin_max_deg = fixed_stem_spin
        for tomato_index in target_indices:
            env.cfg.target_tomato_index = int(tomato_index)
            results[f"tomato_{tomato_index}"] = validate_policy(model, env, steps)
        return results
    finally:
        env.cfg.target_tomato_index = original_target_index
        env.cfg.random_stem_spin = original_random_stem_spin
        env.cfg.stem_spin_min_deg = original_stem_min
        env.cfg.stem_spin_max_deg = original_stem_max
        env.reset()


def validate_policy_on_trajectory_library(
    model: PPO,
    env: UR5TomatoBPoseEnv,
    library_path: Path | None,
    steps: int,
    max_records: int,
) -> dict[str, Any]:
    if library_path is None:
        return {"enabled": False}
    if not library_path.is_absolute():
        library_path = REPO_ROOT / library_path
    records = _read_jsonl(library_path)
    if max_records > 0:
        records = records[: int(max_records)]

    original_target_index = int(env.cfg.target_tomato_index)
    original_random_stem_spin = bool(env.cfg.random_stem_spin)
    original_stem_min = float(env.cfg.stem_spin_min_deg)
    original_stem_max = float(env.cfg.stem_spin_max_deg)
    original_terminate_on_success = bool(env.cfg.terminate_on_success)
    original_terminate_on_collision = bool(env.cfg.terminate_on_collision)

    fixed_stem_spin = float(args_cli.stem_spin_deg) if args_cli.stem_spin_deg is not None else 0.0
    summaries: list[dict[str, Any]] = []
    try:
        env.cfg.random_stem_spin = False
        env.cfg.stem_spin_min_deg = fixed_stem_spin
        env.cfg.stem_spin_max_deg = fixed_stem_spin
        env.cfg.terminate_on_success = False
        env.cfg.terminate_on_collision = False

        for record in records:
            object_id = _record_object_id(record)
            tomato_index = _tomato_index_from_object_id(object_id)
            joint_vectors = _trajectory_joint_vectors(record, env)
            if tomato_index is None or len(joint_vectors) < 2:
                continue

            env.cfg.target_tomato_index = int(tomato_index)
            obs, _ = env.reset()
            _apply_curated_target(env, record, joint_vectors[-1], int(tomato_index), fixed_stem_spin)
            obs = env._get_observations()
            best_dist = float("inf")
            best_rot = float("inf")
            success_seen = False
            collision_seen = False
            for _step in range(int(steps)):
                action_np, _ = model.predict(obs["policy"].detach().cpu().numpy(), deterministic=True)
                actions = torch.as_tensor(action_np, dtype=torch.float32, device=env.device)
                obs, _rew, _terminated, _truncated, _info = env.step(actions)
                env._refresh_ee_pose()
                env._refresh_obstacle_metrics()
                best_dist = min(best_dist, float(env.distance[0].item()))
                best_rot = min(best_rot, float(env.rot_error[0].item()))
                success_seen = success_seen or (
                    env.distance[0].item() <= env.cfg.success_pos_tol
                    and env.rot_error[0].item() <= env.cfg.success_rot_tol_rad
                )
                collision_seen = collision_seen or bool(env.collision_buf[0].item())
            summaries.append(
                {
                    "object_id": object_id,
                    "sample_id": record.get("sample_id"),
                    "success": bool(success_seen),
                    "collision_seen": bool(collision_seen),
                    "best_distance_m": best_dist,
                    "best_rotation_rad": best_rot,
                }
            )
    finally:
        env.cfg.target_tomato_index = original_target_index
        env.cfg.random_stem_spin = original_random_stem_spin
        env.cfg.stem_spin_min_deg = original_stem_min
        env.cfg.stem_spin_max_deg = original_stem_max
        env.cfg.terminate_on_success = original_terminate_on_success
        env.cfg.terminate_on_collision = original_terminate_on_collision
        env.reset()

    success_count = sum(1 for item in summaries if item["success"])
    return {
        "enabled": True,
        "library": str(library_path),
        "count": len(summaries),
        "success_count": success_count,
        "success_rate": success_count / max(len(summaries), 1),
        "items": summaries,
    }


def main() -> int:
    torch.manual_seed(int(args_cli.seed))
    np.random.seed(int(args_cli.seed))

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = args_cli.log_dir.expanduser().resolve() / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")

    cfg = make_cfg()
    print("[train] creating Isaac env ...", flush=True)
    env = UR5TomatoBPoseEnv(cfg)
    print("[train] wrapping env for SB3 ...", flush=True)
    sb3_env = Sb3VecEnvWrapper(env)
    print("[train] SB3 env ready.", flush=True)

    n_steps = max(2, int(args_cli.n_steps))
    batch_size = max(64, min(4096, n_steps * cfg.scene.num_envs // 4))
    if args_cli.checkpoint is not None:
        print(f"[train] loading checkpoint={args_cli.checkpoint}", flush=True)
        model = PPO.load(str(args_cli.checkpoint.expanduser().resolve()), env=sb3_env, device="cuda")
    else:
        print("[train] creating PPO model ...", flush=True)
        model = PPO(
            "MlpPolicy",
            sb3_env,
            verbose=1,
            seed=int(args_cli.seed),
            device="cuda",
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=8,
            gamma=0.96,
            gae_lambda=0.92,
            learning_rate=3e-4,
            clip_range=0.2,
            ent_coef=0.0,
            tensorboard_log=str(log_dir),
            policy_kwargs={"net_arch": [256, 256], "log_std_init": -1.0},
        )
    print("[train] PPO model ready.", flush=True)

    print("[train] starting oracle BC if enabled ...", flush=True)
    behavior_clone_oracle(model, env, int(args_cli.bc_collect_steps), int(args_cli.bc_epochs))
    print("[train] starting curated trajectory BC if enabled ...", flush=True)
    trajectory_bc_summary = behavior_clone_trajectory_library(
        model,
        env,
        args_cli.bc_trajectory_library,
        int(args_cli.bc_trajectory_epochs),
        int(args_cli.bc_trajectory_repeat),
        int(args_cli.bc_trajectory_max_records),
    )
    (log_dir / "trajectory_bc_summary.json").write_text(
        json.dumps(trajectory_bc_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    callbacks = [
        CheckpointCallback(save_freq=max(1_000, n_steps * cfg.scene.num_envs), save_path=str(log_dir), name_prefix="model"),
        ProgressCallback(print_every=max(1, n_steps * cfg.scene.num_envs)),
    ]
    if int(args_cli.timesteps) > 0:
        model.learn(total_timesteps=int(args_cli.timesteps), callback=callbacks, progress_bar=bool(args_cli.progress_bar))
    final_path = log_dir / "model_final.zip"
    model.save(str(final_path))
    metrics: dict[str, Any] = {
        "env_targets": validate_policy_for_targets(
            model,
            env,
            int(args_cli.validate_steps),
            _parse_validate_target_indices(args_cli.validate_target_indices),
        )
    }
    if bool(args_cli.validate_trajectory_library):
        metrics["curated_trajectory_targets"] = validate_policy_on_trajectory_library(
            model,
            env,
            args_cli.bc_trajectory_library,
            int(args_cli.validate_steps),
            int(args_cli.validate_trajectory_max_records),
        )
    metrics_text = json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (log_dir / "validation.txt").write_text(metrics_text, encoding="utf-8")
    print(f"[train] saved={final_path}", flush=True)
    print(f"[train] validation={metrics}", flush=True)
    sb3_env.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
