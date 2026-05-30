#!/usr/bin/env python3
"""Train or smoke-test the tomato grasp parameter RL wrapper."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from rl_grasp_env import TomatoHarvestGraspParamEnv
from ur_approach_env import DEFAULT_MOVEIT_TAUGHT_GRASP, DEFAULT_OBJECT_POS, DEFAULT_OBJECT_RADIUS


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL tuning for the PyBullet tomato harvest grasp.")
    parser.add_argument("--timesteps", type=int, default=256, help="Total PPO training timesteps.")
    parser.add_argument("--n-steps", type=int, default=8, help="PPO rollout length.")
    parser.add_argument("--batch-size", type=int, default=8, help="PPO batch size.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel PyBullet env processes.")
    parser.add_argument(
        "--vec-start-method",
        choices=["fork", "forkserver", "spawn"],
        default="fork",
        help="Multiprocessing start method used by SubprocVecEnv.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "tomato_grasp_ppo")
    parser.add_argument("--moveit-grasp-path", type=Path, default=DEFAULT_MOVEIT_TAUGHT_GRASP)
    parser.add_argument("--moveit-grasp-index", type=int, default=-1)
    parser.add_argument("--object-pos", type=float, nargs=3, default=list(DEFAULT_OBJECT_POS))
    parser.add_argument("--object-radius", type=float, default=DEFAULT_OBJECT_RADIUS)
    parser.add_argument("--tomato-layout", choices=["mesh", "new", "old"], default="new")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--sim-steps-per-waypoint", type=int, default=4)
    parser.add_argument("--target-tolerance", type=float, default=0.025)
    parser.add_argument("--max-grasp-offset", type=float, default=0.025)
    parser.add_argument("--max-gripper-z-offset-deg", type=float, default=75.0)
    parser.add_argument(
        "--object-pos-jitter",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="Uniform random XYZ jitter range for each episode.",
    )
    parser.add_argument(
        "--object-radius-jitter",
        type=float,
        default=0.0,
        help="Uniform random tomato radius jitter range for each episode.",
    )
    parser.add_argument("--gui", action="store_true", help="Run the PyBullet GUI during smoke/eval.")
    parser.add_argument("--smoke-test", action="store_true", help="Run one zero-action episode and print reward terms.")
    parser.add_argument("--eval-model", type=Path, help="Load a saved PPO model and run one evaluation episode.")
    return parser.parse_args()


def make_env(args: argparse.Namespace, rank: int = 0) -> TomatoHarvestGraspParamEnv:
    return TomatoHarvestGraspParamEnv(
        moveit_grasp_path=args.moveit_grasp_path,
        moveit_grasp_index=args.moveit_grasp_index,
        object_pos=tuple(args.object_pos),
        object_radius=args.object_radius,
        tomato_layout=args.tomato_layout,
        gui=args.gui,
        steps=args.steps,
        sim_steps_per_waypoint=args.sim_steps_per_waypoint,
        target_tolerance=args.target_tolerance,
        max_grasp_offset_m=args.max_grasp_offset,
        max_gripper_z_offset_deg=args.max_gripper_z_offset_deg,
        object_pos_jitter=tuple(args.object_pos_jitter),
        object_radius_jitter=args.object_radius_jitter,
    )


def make_monitored_env(args: argparse.Namespace, rank: int):
    from stable_baselines3.common.monitor import Monitor

    def _init():
        env = make_env(args, rank=rank)
        env.action_space.seed(args.seed + rank)
        env.observation_space.seed(args.seed + rank)
        return Monitor(env)

    return _init


def print_episode_summary(reward: float, info: dict[str, object]) -> None:
    print(f"reward: {reward:.3f}")
    for key in (
        "tomato_count",
        "harvested_count",
        "approach_success_count",
        "attached_count",
        "removed_count",
        "returned_count",
        "collision_count",
        "crop_collision_count",
        "tool_robot_collision_count",
        "ground_collision_count",
        "candidate_collision_count",
        "not_removed_after_attach_count",
        "contact_error_sum_m",
        "tool_tip_x_axis_offset_sum_m",
        "tool_tip_below_center_sum_m",
        "blue_alignment_deficit_sum",
        "x_axis_violation_count",
        "below_center_violation_count",
        "blue_alignment_violation_count",
        "contact_violation_count",
        "action_l2",
    ):
        value = info.get(key)
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print(f"action_gripper_z_offset_deg: {float(info.get('action_gripper_z_offset_deg', 0.0)):.2f}")
    print(f"action_grasp_offset_m: {info.get('action_grasp_offset_m')}")


def run_smoke_test(args: argparse.Namespace) -> None:
    env = make_env(args)
    try:
        env.reset(seed=args.seed)
        _, reward, _, _, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
        print_episode_summary(reward, info)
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
            gamma=0.0,
            device="cpu",
        )
        model.learn(total_timesteps=args.timesteps)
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

    env = make_env(args)
    try:
        obs, _ = env.reset(seed=args.seed)
        model = PPO.load(args.eval_model, device="cpu")
        action, _ = model.predict(obs, deterministic=True)
        _, reward, _, _, info = env.step(action)
        print_episode_summary(reward, info)
        hold_gui(args, env)
    finally:
        env.close()


def hold_gui(args: argparse.Namespace, env: TomatoHarvestGraspParamEnv) -> None:
    if not args.gui or env.env is None:
        return
    print("GUI is open. Press Ctrl+C in this terminal to exit.")
    try:
        while True:
            env.env._step_simulation()
            time.sleep(env.env.time_step)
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
