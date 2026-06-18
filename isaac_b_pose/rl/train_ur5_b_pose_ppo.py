#!/usr/bin/env python3
"""Train a PPO policy for the Isaac Lab UR5 tomato B-pose approach environment."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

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


def main() -> int:
    torch.manual_seed(int(args_cli.seed))
    np.random.seed(int(args_cli.seed))

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = args_cli.log_dir.expanduser().resolve() / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")

    cfg = make_cfg()
    env = UR5TomatoBPoseEnv(cfg)
    sb3_env = Sb3VecEnvWrapper(env)

    n_steps = max(2, int(args_cli.n_steps))
    batch_size = max(64, min(4096, n_steps * cfg.scene.num_envs // 4))
    if args_cli.checkpoint is not None:
        model = PPO.load(str(args_cli.checkpoint.expanduser().resolve()), env=sb3_env, device="cuda")
    else:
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

    behavior_clone_oracle(model, env, int(args_cli.bc_collect_steps), int(args_cli.bc_epochs))

    callbacks = [
        CheckpointCallback(save_freq=max(1_000, n_steps * cfg.scene.num_envs), save_path=str(log_dir), name_prefix="model"),
        ProgressCallback(print_every=max(1, n_steps * cfg.scene.num_envs)),
    ]
    if int(args_cli.timesteps) > 0:
        model.learn(total_timesteps=int(args_cli.timesteps), callback=callbacks, progress_bar=bool(args_cli.progress_bar))
    final_path = log_dir / "model_final.zip"
    model.save(str(final_path))
    metrics = validate_policy(model, env, int(args_cli.validate_steps))
    metrics_text = "\n".join(f"{key}: {value}" for key, value in metrics.items()) + "\n"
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
