#!/usr/bin/env python3
"""Train/evaluate direct joint-control RL for tomato approach."""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from rl_approach_env import TomatoApproachJointControlEnv
from ur_approach_env import DEFAULT_OBJECT_POS, DEFAULT_OBJECT_RADIUS


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct joint-control RL for tomato gripper approach.")
    parser.add_argument("--timesteps", type=int, default=2048)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "tomato_approach_joint_ppo")
    parser.add_argument("--eval-model", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--vec-start-method", choices=["fork", "forkserver", "spawn"], default="fork")
    parser.add_argument("--object-pos", type=float, nargs=3, default=list(DEFAULT_OBJECT_POS))
    parser.add_argument("--object-radius", type=float, default=DEFAULT_OBJECT_RADIUS)
    parser.add_argument("--tomato-layout", choices=["mesh", "new", "old"], default="new")
    parser.add_argument("--target-side", choices=["left", "right", "none"], default="right")
    parser.add_argument("--target-rank", type=int, default=2)
    parser.add_argument("--hide-other-tomatoes", action="store_true")
    parser.add_argument("--target-tolerance", type=float, default=0.025)
    parser.add_argument("--max-episode-steps", type=int, default=80)
    parser.add_argument("--control-steps", type=int, default=5)
    parser.add_argument("--sim-steps-per-control", type=int, default=2)
    parser.add_argument("--max-joint-step-deg", type=float, default=4.0)
    parser.add_argument("--max-gripper-step-deg", type=float, default=8.0)
    parser.add_argument("--playback-slowdown", type=float, default=1.0)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--progress-interval", type=int, default=1000)
    return parser.parse_args()


def make_env(args: argparse.Namespace, rank: int = 0) -> TomatoApproachJointControlEnv:
    target_side = None if args.target_side == "none" else args.target_side
    return TomatoApproachJointControlEnv(
        object_pos=tuple(args.object_pos),
        object_radius=args.object_radius,
        tomato_layout=args.tomato_layout,
        gui=args.gui,
        target_side=target_side,
        target_rank=args.target_rank,
        hide_other_tomatoes=args.hide_other_tomatoes,
        target_tolerance=args.target_tolerance,
        max_episode_steps=args.max_episode_steps,
        control_steps=args.control_steps,
        sim_steps_per_control=args.sim_steps_per_control,
        max_joint_step_deg=args.max_joint_step_deg,
        max_gripper_step_deg=args.max_gripper_step_deg,
        playback_slowdown=args.playback_slowdown,
    )


def make_monitored_env(args: argparse.Namespace, rank: int):
    from stable_baselines3.common.monitor import Monitor

    def _init():
        env = make_env(args, rank)
        env.action_space.seed(args.seed + rank)
        env.observation_space.seed(args.seed + rank)
        return Monitor(env)

    return _init


def print_summary(info: dict[str, Any], reward: float | None = None) -> None:
    if reward is not None:
        print(f"reward: {reward:.3f}")
    for key in (
        "success",
        "collision",
        "collision_type",
        "collision_distance_m",
        "target_tool_tip_error_m",
        "tool_tip_x_axis_offset_m",
        "tool_tip_above_center_m",
        "blue_finger_calyx_alignment",
        "blue_contact_error_m",
        "orange_contact_error_m",
        "max_contact_error_m",
        "step_count",
    ):
        value = info.get(key)
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


class ProgressPrinter:
    def __init__(self, interval: int) -> None:
        self.interval = max(0, int(interval))
        self.recent_rewards: deque[float] = deque(maxlen=50)
        self.recent_success: deque[float] = deque(maxlen=50)
        self.recent_collision: deque[float] = deque(maxlen=50)
        self.started_at = time.monotonic()
        self.last_print_step = 0

    def callback(self):
        from stable_baselines3.common.callbacks import BaseCallback

        outer = self

        class _Callback(BaseCallback):
            def _on_step(self) -> bool:
                infos = self.locals.get("infos", [])
                rewards = self.locals.get("rewards", [])
                for reward in np.asarray(rewards, dtype=float).reshape(-1):
                    outer.recent_rewards.append(float(reward))
                for info in infos:
                    if isinstance(info, dict):
                        outer.recent_success.append(1.0 if info.get("success") else 0.0)
                        outer.recent_collision.append(1.0 if info.get("collision") else 0.0)
                if outer.interval and self.num_timesteps - outer.last_print_step >= outer.interval:
                    elapsed = max(time.monotonic() - outer.started_at, 1e-6)
                    reward_mean = np.mean(outer.recent_rewards) if outer.recent_rewards else float("nan")
                    success_rate = np.mean(outer.recent_success) if outer.recent_success else float("nan")
                    collision_rate = np.mean(outer.recent_collision) if outer.recent_collision else float("nan")
                    print(
                        "[progress] "
                        f"steps={self.num_timesteps} "
                        f"elapsed={elapsed:.1f}s "
                        f"fps={self.num_timesteps / elapsed:.1f} "
                        f"recent_reward={reward_mean:.3f} "
                        f"success_rate={success_rate:.3f} "
                        f"collision_rate={collision_rate:.3f}",
                        flush=True,
                    )
                    outer.last_print_step = self.num_timesteps
                return True

        return _Callback()


def run_smoke_test(args: argparse.Namespace) -> None:
    env = make_env(args)
    try:
        obs, info = env.reset(seed=args.seed)
        print(f"obs_shape: {obs.shape}")
        print("reset:")
        print_summary(info)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        print("after_zero_action:")
        print_summary(info, reward)
        print(f"terminated: {terminated}")
        print(f"truncated: {truncated}")
        hold_gui(args, env)
    finally:
        env.close()


def run_training(args: argparse.Namespace) -> None:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import SubprocVecEnv
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 is required for training. Run "
            "`python -m pip install -r requirements.txt` first."
        ) from exc

    num_envs = max(1, int(args.num_envs))
    if args.gui and num_envs > 1:
        raise SystemExit("--gui can only be used with --num-envs 1.")
    cpu_count = os.cpu_count() or 1
    if num_envs > cpu_count:
        print(f"warning: requested num_envs={num_envs}, but os.cpu_count()={cpu_count}")

    if num_envs == 1:
        env = Monitor(make_env(args))
    else:
        env = SubprocVecEnv(
            [make_monitored_env(args, rank) for rank in range(num_envs)],
            start_method=args.vec_start_method,
        )
    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            verbose=1,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=0.98,
            device="cpu",
        )
        callback = ProgressPrinter(args.progress_interval).callback()
        model.learn(total_timesteps=args.timesteps, callback=callback)
        args.model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.model_path)
        print(f"saved_model: {args.model_path}")
        print(f"num_envs: {num_envs}")
        print(f"cpu_count: {cpu_count}")
    finally:
        env.close()


def run_eval(args: argparse.Namespace) -> None:
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 is required for evaluation. Run "
            "`python -m pip install -r requirements.txt` first."
        ) from exc

    model = PPO.load(args.eval_model, device="cpu")
    for episode_index in range(max(1, args.eval_episodes)):
        env = make_env(args)
        try:
            obs, _ = env.reset(seed=args.seed + episode_index)
            total_reward = 0.0
            terminated = False
            truncated = False
            info: dict[str, Any] = {}
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
            print(f"episode: {episode_index + 1}")
            print_summary(info, total_reward)
            hold_gui(args, env)
        finally:
            env.close()


def hold_gui(args: argparse.Namespace, env: TomatoApproachJointControlEnv) -> None:
    if not args.gui or env.env is None:
        return
    print("GUI is open. Press Ctrl+C in this terminal to exit.")
    try:
        while True:
            env.env._step_simulation()
            time.sleep(env.env.time_step * max(args.playback_slowdown, 0.0))
    except KeyboardInterrupt:
        print("gui_closed")


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(args)
    elif args.eval_model is not None:
        run_eval(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
