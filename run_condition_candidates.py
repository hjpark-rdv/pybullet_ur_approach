#!/usr/bin/env python3
"""Train and evaluate multiple tomato grasp reward-condition candidates."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import statistics
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError:  # pragma: no cover - train_profile reports the actionable install error.
    BaseCallback = object  # type: ignore[misc,assignment]

from rl_grasp_env import HarvestRewardWeights, TomatoHarvestGraspParamEnv
from ur_approach_env import (
    DEFAULT_MOVEIT_TAUGHT_GRASP,
    DEFAULT_OBJECT_POS,
    DEFAULT_OBJECT_RADIUS,
    DEFAULT_ROBOT_URDF,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_CONDITION_DIR = ROOT / "reward_conditions"
DEFAULT_RESULT_DIR = ROOT / "condition_results"
DEFAULT_MODEL_DIR = ROOT / "models" / "condition_candidates"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="조건식 프로파일 여러 개를 학습, 평가하고 결과 txt를 저장합니다."
    )
    parser.add_argument("--condition-dir", type=Path, default=DEFAULT_CONDITION_DIR)
    parser.add_argument("--condition-glob", default="*.py")
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--rounds", type=int, default=1, help="Repeat all profiles with shifted seeds.")
    parser.add_argument(
        "--stop-reward",
        type=float,
        help="Stop early when any profile reaches this mean eval reward.",
    )
    parser.add_argument("--eval-episodes", type=int, default=3)

    parser.add_argument("--timesteps", type=int, default=1024)
    parser.add_argument("--n-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument(
        "--vec-start-method",
        choices=["fork", "forkserver", "spawn"],
        default="fork",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--verbose", type=int, default=0)
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=1000,
        help="Print training progress every N timesteps. Set 0 to disable.",
    )
    parser.add_argument(
        "--early-stop-check-interval",
        type=int,
        default=0,
        help="Check stagnant training every N timesteps. Set 0 to disable early stopping.",
    )
    parser.add_argument(
        "--early-stop-min-steps",
        type=int,
        default=1000,
        help="Do not early-stop before this many timesteps.",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=1500,
        help="Stop if recent reward has not improved for this many timesteps.",
    )
    parser.add_argument(
        "--early-stop-min-reward-improvement",
        type=float,
        default=25.0,
        help="Recent reward must beat the previous best by this margin to count as improvement.",
    )
    parser.add_argument(
        "--early-stop-min-harvested",
        type=float,
        default=3.0,
        help="Below this recent harvested mean, stagnant training may be stopped.",
    )
    parser.add_argument(
        "--early-stop-max-collisions",
        type=float,
        default=5.0,
        help="Above this recent collision mean, stagnant training may be stopped.",
    )

    parser.add_argument("--robot-urdf", type=Path, default=DEFAULT_ROBOT_URDF)
    parser.add_argument("--moveit-grasp-path", type=Path, default=DEFAULT_MOVEIT_TAUGHT_GRASP)
    parser.add_argument("--moveit-grasp-index", type=int, default=-1)
    parser.add_argument(
        "--grasp-base-mode",
        choices=["moveit", "condition"],
        default="moveit",
        help="moveit uses the saved JSON grasp as the local hint; condition builds grasp candidates from geometry only.",
    )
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
    )
    parser.add_argument("--object-radius-jitter", type=float, default=0.0)
    return parser.parse_args()


def load_condition_profiles(condition_dir: Path, pattern: str) -> list[dict[str, Any]]:
    profile_paths = sorted(condition_dir.expanduser().resolve().glob(pattern))
    profiles: list[dict[str, Any]] = []
    for path in profile_paths:
        if path.name.startswith("__"):
            continue
        profile = load_condition_profile(path)
        profile["path"] = path
        profile["reward_weights"] = reward_weights_from_profile(profile)
        profiles.append(profile)
    if not profiles:
        raise SystemExit(f"No condition profiles found in {condition_dir} with pattern {pattern!r}.")
    return profiles


def load_condition_profile(path: Path) -> dict[str, Any]:
    module_name = f"condition_profile_{safe_name(path.stem)}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load condition profile: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    raw_profile = getattr(module, "PROFILE", None)
    if callable(raw_profile):
        raw_profile = raw_profile()
    if not isinstance(raw_profile, Mapping):
        raise RuntimeError(f"{path} must define PROFILE as a mapping or a callable returning a mapping.")

    profile = dict(raw_profile)
    profile.setdefault("key", safe_name(path.stem))
    profile.setdefault("description", "")
    profile.setdefault("train_overrides", {})
    profile.setdefault("ppo_overrides", {})
    return profile


def reward_weights_from_profile(profile: Mapping[str, Any]) -> HarvestRewardWeights:
    weights = profile.get("reward_weights", HarvestRewardWeights())
    if isinstance(weights, HarvestRewardWeights):
        return weights
    if isinstance(weights, Mapping):
        return HarvestRewardWeights(**dict(weights))
    raise TypeError(f"Unsupported reward_weights for profile {profile.get('key')!r}: {type(weights).__name__}")


def safe_name(value: object) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    if not name:
        return "condition"
    if name[0].isdigit():
        return f"_{name}"
    return name


def profile_key(profile: Mapping[str, Any]) -> str:
    return safe_name(profile.get("key", "condition"))


def train_value(profile: Mapping[str, Any], args: argparse.Namespace, name: str) -> Any:
    overrides = profile.get("train_overrides", {})
    if isinstance(overrides, Mapping) and name in overrides:
        return overrides[name]
    return getattr(args, name)


def ppo_value(profile: Mapping[str, Any], args: argparse.Namespace, name: str) -> Any:
    overrides = profile.get("ppo_overrides", {})
    if isinstance(overrides, Mapping) and name in overrides:
        return overrides[name]
    return getattr(args, name)


def condition_overrides_from_profile(profile: Mapping[str, Any]) -> dict[str, float]:
    overrides = profile.get("condition_overrides", {})
    if not isinstance(overrides, Mapping):
        return {}
    return {
        str(key): float(value)
        for key, value in overrides.items()
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    }


def build_env(
    profile: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    rank: int,
    gui: bool = False,
) -> TomatoHarvestGraspParamEnv:
    return TomatoHarvestGraspParamEnv(
        robot_urdf=Path(train_value(profile, args, "robot_urdf")),
        moveit_grasp_path=Path(train_value(profile, args, "moveit_grasp_path")),
        moveit_grasp_index=int(train_value(profile, args, "moveit_grasp_index")),
        object_pos=tuple(float(v) for v in train_value(profile, args, "object_pos")),
        object_radius=float(train_value(profile, args, "object_radius")),
        tomato_layout=str(train_value(profile, args, "tomato_layout")),
        gui=gui,
        steps=int(train_value(profile, args, "steps")),
        sim_steps_per_waypoint=int(train_value(profile, args, "sim_steps_per_waypoint")),
        target_tolerance=float(train_value(profile, args, "target_tolerance")),
        max_grasp_offset_m=float(train_value(profile, args, "max_grasp_offset")),
        max_gripper_z_offset_deg=float(train_value(profile, args, "max_gripper_z_offset_deg")),
        object_pos_jitter=tuple(float(v) for v in train_value(profile, args, "object_pos_jitter")),
        object_radius_jitter=float(train_value(profile, args, "object_radius_jitter")),
        reward_weights=reward_weights_from_profile(profile),
        grasp_base_mode=str(train_value(profile, args, "grasp_base_mode")),
        condition_overrides=condition_overrides_from_profile(profile),
    )


def make_monitored_env(profile: Mapping[str, Any], args: argparse.Namespace, rank: int, seed: int):
    from stable_baselines3.common.monitor import Monitor

    def _init():
        env = build_env(profile, args, rank=rank)
        env.action_space.seed(seed + rank)
        env.observation_space.seed(seed + rank)
        return Monitor(env)

    return _init


class TrainingProgressCallback(BaseCallback):  # type: ignore[misc]
    """Print concise progress from the harvest reward terms during PPO training."""

    tracked_metric_keys = (
        "harvested_count",
        "collision_count",
        "approach_success_count",
        "removed_count",
        "returned_count",
        "contact_error_sum_m",
        "tool_tip_x_axis_offset_sum_m",
    )

    def __init__(
        self,
        *,
        run_stem: str,
        total_timesteps: int,
        interval: int,
        window: int = 100,
        early_stop_check_interval: int = 0,
        early_stop_min_steps: int = 1000,
        early_stop_patience: int = 1500,
        early_stop_min_reward_improvement: float = 25.0,
        early_stop_min_harvested: float = 3.0,
        early_stop_max_collisions: float = 5.0,
    ) -> None:
        super().__init__(verbose=0)
        self.run_stem = run_stem
        self.total_timesteps = max(1, int(total_timesteps))
        self.interval = max(0, int(interval))
        self.next_log_timestep = max(1, self.interval)
        self.early_stop_check_interval = max(0, int(early_stop_check_interval))
        self.next_early_stop_check_timestep = max(1, self.early_stop_check_interval)
        self.early_stop_min_steps = max(0, int(early_stop_min_steps))
        self.early_stop_patience = max(1, int(early_stop_patience))
        self.early_stop_min_reward_improvement = float(early_stop_min_reward_improvement)
        self.early_stop_min_harvested = float(early_stop_min_harvested)
        self.early_stop_max_collisions = float(early_stop_max_collisions)
        self.best_recent_reward: float | None = None
        self.best_recent_reward_timestep = 0
        self.stop_reason = ""
        self.started_at = time.monotonic()
        self.recent_rewards: deque[float] = deque(maxlen=max(1, int(window)))
        self.recent_metrics: dict[str, deque[float]] = {
            key: deque(maxlen=max(1, int(window))) for key in self.tracked_metric_keys
        }

    def _on_training_start(self) -> None:
        self.started_at = time.monotonic()
        self.next_log_timestep = max(1, self.interval)
        self.next_early_stop_check_timestep = max(1, self.early_stop_check_interval)
        self.best_recent_reward = None
        self.best_recent_reward_timestep = 0
        self.stop_reason = ""
        if self.interval > 0:
            print(
                f"[progress] {self.run_stem}: start total_timesteps={self.total_timesteps} "
                f"interval={self.interval}",
                flush=True,
            )

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        if isinstance(infos, list | tuple):
            for info in infos:
                if isinstance(info, Mapping):
                    self._record_info(info)

        if self.interval > 0 and self.num_timesteps >= self.next_log_timestep:
            self._print_progress()
            while self.next_log_timestep <= self.num_timesteps:
                self.next_log_timestep += self.interval
        if self.early_stop_check_interval > 0 and self.num_timesteps >= self.next_early_stop_check_timestep:
            if self._should_stop_early():
                print(f"[early-stop] {self.run_stem}: {self.stop_reason}", flush=True)
                return False
            while self.next_early_stop_check_timestep <= self.num_timesteps:
                self.next_early_stop_check_timestep += self.early_stop_check_interval
        return True

    def _record_info(self, info: Mapping[str, Any]) -> None:
        reward = info.get("reward")
        if reward is None and isinstance(info.get("episode"), Mapping):
            reward = info["episode"].get("r")  # type: ignore[index]
        if isinstance(reward, (int, float)) and math.isfinite(float(reward)):
            self.recent_rewards.append(float(reward))

        for key in self.tracked_metric_keys:
            value = info.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                self.recent_metrics[key].append(float(value))

    def _print_progress(self) -> None:
        elapsed = max(time.monotonic() - self.started_at, 1e-9)
        fps = self.num_timesteps / elapsed
        percent = min(100.0, self.num_timesteps / self.total_timesteps * 100.0)
        print(
            "[progress] {run} steps={steps}/{total} ({percent:.1f}%) "
            "elapsed={elapsed:.1f}s fps={fps:.1f} recent_reward={reward} "
            "harvested={harvested} collisions={collisions} approach={approach} "
            "removed={removed} returned={returned} contact_err={contact} x_axis_err={x_axis}".format(
                run=self.run_stem,
                steps=self.num_timesteps,
                total=self.total_timesteps,
                percent=percent,
                elapsed=elapsed,
                fps=fps,
                reward=self._mean_text(self.recent_rewards),
                harvested=self._metric_text("harvested_count"),
                collisions=self._metric_text("collision_count"),
                approach=self._metric_text("approach_success_count"),
                removed=self._metric_text("removed_count"),
                returned=self._metric_text("returned_count"),
                contact=self._metric_text("contact_error_sum_m"),
                x_axis=self._metric_text("tool_tip_x_axis_offset_sum_m"),
            ),
            flush=True,
        )

    def _metric_text(self, key: str) -> str:
        return self._mean_text(self.recent_metrics[key])

    @staticmethod
    def _mean_text(values: deque[float]) -> str:
        if not values:
            return "n/a"
        return f"{statistics.fmean(values):.3f}"

    def _mean_value(self, values: deque[float]) -> float | None:
        if not values:
            return None
        return float(statistics.fmean(values))

    def _metric_value(self, key: str) -> float | None:
        return self._mean_value(self.recent_metrics[key])

    def _should_stop_early(self) -> bool:
        recent_reward = self._mean_value(self.recent_rewards)
        if recent_reward is None:
            return False

        if (
            self.best_recent_reward is None
            or recent_reward >= self.best_recent_reward + self.early_stop_min_reward_improvement
        ):
            self.best_recent_reward = recent_reward
            self.best_recent_reward_timestep = int(self.num_timesteps)
            return False

        if int(self.num_timesteps) < self.early_stop_min_steps:
            return False

        stagnant_steps = int(self.num_timesteps) - self.best_recent_reward_timestep
        if stagnant_steps < self.early_stop_patience:
            return False

        harvested = self._metric_value("harvested_count")
        collisions = self._metric_value("collision_count")
        harvested_bad = harvested is not None and harvested < self.early_stop_min_harvested
        collision_bad = collisions is not None and collisions > self.early_stop_max_collisions
        if harvested_bad or collision_bad:
            self.stop_reason = (
                f"no reward improvement for {stagnant_steps} steps "
                f"(best_recent_reward={self.best_recent_reward:.3f} at step "
                f"{self.best_recent_reward_timestep}, current_recent_reward={recent_reward:.3f}, "
                f"harvested={self._value_text(harvested)}, collisions={self._value_text(collisions)})"
            )
            return True
        return False

    @staticmethod
    def _value_text(value: float | None) -> str:
        if value is None:
            return "n/a"
        return f"{value:.3f}"


def train_profile(
    profile: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    run_stem: str,
    seed: int,
) -> tuple[Path, float]:
    try:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import SubprocVecEnv
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 and torch are required. Run `python -m pip install -r requirements.txt` first."
        ) from exc

    torch.set_num_threads(max(1, int(args.torch_threads)))
    num_envs = max(1, int(train_value(profile, args, "num_envs")))
    cpu_count = os.cpu_count() or 1
    if num_envs > cpu_count:
        print(f"warning: requested num_envs={num_envs}, os.cpu_count()={cpu_count}", flush=True)

    if num_envs == 1:
        env = Monitor(build_env(profile, args, rank=0))
    else:
        env = SubprocVecEnv(
            [make_monitored_env(profile, args, rank, seed) for rank in range(num_envs)],
            start_method=str(args.vec_start_method),
        )

    model_path = args.model_dir.expanduser().resolve() / f"{run_stem}.zip"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()
    total_timesteps = max(1, int(train_value(profile, args, "timesteps")))
    callback = None
    if int(args.progress_interval) > 0 or int(args.early_stop_check_interval) > 0:
        callback = TrainingProgressCallback(
            run_stem=run_stem,
            total_timesteps=total_timesteps,
            interval=int(args.progress_interval),
            early_stop_check_interval=int(args.early_stop_check_interval),
            early_stop_min_steps=int(args.early_stop_min_steps),
            early_stop_patience=int(args.early_stop_patience),
            early_stop_min_reward_improvement=float(args.early_stop_min_reward_improvement),
            early_stop_min_harvested=float(args.early_stop_min_harvested),
            early_stop_max_collisions=float(args.early_stop_max_collisions),
        )
    print(
        f"[train-config] {run_stem}: num_envs={num_envs}, timesteps={total_timesteps}, "
        f"cpu_count={cpu_count}, device={args.device}",
        flush=True,
    )
    try:
        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            verbose=int(args.verbose),
            n_steps=max(1, int(ppo_value(profile, args, "n_steps"))),
            batch_size=max(2, int(ppo_value(profile, args, "batch_size"))),
            learning_rate=float(ppo_value(profile, args, "learning_rate")),
            ent_coef=float(ppo_value(profile, args, "ent_coef")),
            clip_range=float(ppo_value(profile, args, "clip_range")),
            n_epochs=max(1, int(ppo_value(profile, args, "n_epochs"))),
            gamma=float(ppo_value(profile, args, "gamma")),
            gae_lambda=float(ppo_value(profile, args, "gae_lambda")),
            device=str(args.device),
        )
        model.learn(total_timesteps=total_timesteps, callback=callback)
        model.save(model_path)
    finally:
        env.close()
    return model_path, time.monotonic() - started_at


def evaluate_profile(
    profile: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    model_path: Path,
    seed: int,
) -> dict[str, Any]:
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 is required. Run `python -m pip install -r requirements.txt` first."
        ) from exc

    model = PPO.load(model_path, device=str(args.device))
    episodes: list[dict[str, Any]] = []
    rewards: list[float] = []
    for episode_index in range(max(1, int(args.eval_episodes))):
        env = build_env(profile, args, rank=episode_index)
        try:
            obs, reset_info = env.reset(seed=seed + 10_000 + episode_index)
            action, _ = model.predict(obs, deterministic=True)
            _, reward, _, _, info = env.step(action)
            reward = float(reward)
            rewards.append(reward)
            episodes.append(
                {
                    "episode": episode_index + 1,
                    "reward": reward,
                    "action": np.asarray(action, dtype=float).tolist(),
                    "reset_info": json_ready(reset_info),
                    "info": json_ready(info),
                }
            )
        finally:
            env.close()

    metric_means = mean_numeric_info([episode["info"] for episode in episodes])
    return {
        "reward_mean": statistics.fmean(rewards),
        "reward_std": statistics.pstdev(rewards) if len(rewards) > 1 else 0.0,
        "reward_min": min(rewards),
        "reward_max": max(rewards),
        "metric_means": metric_means,
        "episodes": episodes,
    }


def mean_numeric_info(infos: list[Mapping[str, Any]]) -> dict[str, float]:
    values_by_key: dict[str, list[float]] = {}
    for info in infos:
        for key, value in info.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                values_by_key.setdefault(key, []).append(float(value))
    return {
        key: statistics.fmean(values)
        for key, values in sorted(values_by_key.items())
        if values
    }


def write_result_report(
    profile: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    run_stem: str,
    model_path: Path,
    train_seconds: float,
    eval_result: Mapping[str, Any],
    round_index: int,
    seed: int,
) -> Path:
    result_dir = args.result_dir.expanduser().resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"{run_stem}_테스트결과.txt"

    lines = [
        "조건식 테스트 결과",
        f"created_at: {datetime.now().isoformat(timespec='seconds')}",
        f"profile_key: {profile_key(profile)}",
        f"profile_file: {profile.get('path')}",
        f"round: {round_index + 1}",
        f"seed: {seed}",
        f"description: {profile.get('description', '')}",
        f"model_path: {model_path}",
        f"train_seconds: {train_seconds:.2f}",
        "",
        "학습 설정",
        json.dumps(training_config(profile, args), ensure_ascii=False, indent=2),
        "",
        "보상 가중치",
        json.dumps(json_ready(reward_weights_from_profile(profile)), ensure_ascii=False, indent=2),
        "",
        "평가 요약",
        f"reward_mean: {float(eval_result['reward_mean']):.6f}",
        f"reward_std: {float(eval_result['reward_std']):.6f}",
        f"reward_min: {float(eval_result['reward_min']):.6f}",
        f"reward_max: {float(eval_result['reward_max']):.6f}",
        "",
        "평균 세부 항목",
    ]
    metric_means = eval_result.get("metric_means", {})
    if isinstance(metric_means, Mapping):
        for key, value in metric_means.items():
            lines.append(f"{key}: {float(value):.6f}")

    lines.extend(["", "episode 세부 결과"])
    for episode in eval_result.get("episodes", []):
        if not isinstance(episode, Mapping):
            continue
        info = episode.get("info", {})
        lines.append(
            "episode={episode} reward={reward:.6f} harvested={harvested} "
            "collisions={collisions} action={action}".format(
                episode=episode.get("episode"),
                reward=float(episode.get("reward", 0.0)),
                harvested=info.get("harvested_count") if isinstance(info, Mapping) else None,
                collisions=info.get("collision_count") if isinstance(info, Mapping) else None,
                action=episode.get("action"),
            )
        )
    lines.extend(["", "raw_json"])
    lines.append(
        json.dumps(
            {
                "profile": json_ready(profile),
                "training_config": training_config(profile, args),
                "model_path": str(model_path),
                "train_seconds": train_seconds,
                "eval": json_ready(eval_result),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result_path


def write_summary(result_records: list[dict[str, Any]], args: argparse.Namespace, run_tag: str) -> Path:
    summary_path = args.result_dir.expanduser().resolve() / f"{run_tag}_summary.txt"
    ranked = sorted(result_records, key=lambda item: float(item["eval"]["reward_mean"]), reverse=True)
    lines = [
        "조건식 후보군 요약",
        f"created_at: {datetime.now().isoformat(timespec='seconds')}",
        f"total_results: {len(ranked)}",
        "",
    ]
    for index, record in enumerate(ranked, start=1):
        metrics = record["eval"].get("metric_means", {})
        lines.append(
            "{rank}. {key} round={round} reward_mean={reward:.6f} harvested_mean={harvested:.3f} "
            "collision_mean={collision:.3f}".format(
                rank=index,
                key=record["profile_key"],
                round=record["round"],
                reward=float(record["eval"]["reward_mean"]),
                harvested=float(metrics.get("harvested_count", 0.0)) if isinstance(metrics, Mapping) else 0.0,
                collision=float(metrics.get("collision_count", 0.0)) if isinstance(metrics, Mapping) else 0.0,
            )
        )
        lines.append(f"   result_file: {record['result_path']}")
        lines.append(f"   model_path: {record['model_path']}")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def training_config(profile: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    keys = [
        "timesteps",
        "num_envs",
        "steps",
        "sim_steps_per_waypoint",
        "target_tolerance",
        "max_grasp_offset",
        "max_gripper_z_offset_deg",
        "object_pos_jitter",
        "object_radius_jitter",
        "object_pos",
        "object_radius",
        "tomato_layout",
        "moveit_grasp_path",
        "moveit_grasp_index",
        "grasp_base_mode",
    ]
    ppo_keys = [
        "n_steps",
        "batch_size",
        "learning_rate",
        "ent_coef",
        "clip_range",
        "n_epochs",
        "gamma",
        "gae_lambda",
    ]
    return {
        "train": {key: json_ready(train_value(profile, args, key)) for key in keys},
        "ppo": {key: json_ready(ppo_value(profile, args, key)) for key in ppo_keys},
        "condition_overrides": json_ready(condition_overrides_from_profile(profile)),
    }


def json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return json_ready(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items() if key != "result"}
    if isinstance(value, tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    return value


def main() -> None:
    args = parse_args()
    args.condition_dir = args.condition_dir.expanduser().resolve()
    args.result_dir = args.result_dir.expanduser().resolve()
    args.model_dir = args.model_dir.expanduser().resolve()
    profiles = load_condition_profiles(args.condition_dir, args.condition_glob)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    result_records: list[dict[str, Any]] = []
    for round_index in range(max(1, int(args.rounds))):
        for profile in profiles:
            key = profile_key(profile)
            seed = int(args.seed) + round_index * 1000
            run_stem = f"{run_tag}_r{round_index + 1:02d}_{key}"
            print(f"[train] {run_stem}", flush=True)
            model_path, train_seconds = train_profile(
                profile,
                args,
                run_stem=run_stem,
                seed=seed,
            )
            print(f"[eval]  {run_stem}", flush=True)
            eval_result = evaluate_profile(
                profile,
                args,
                model_path=model_path,
                seed=seed,
            )
            result_path = write_result_report(
                profile,
                args,
                run_stem=run_stem,
                model_path=model_path,
                train_seconds=train_seconds,
                eval_result=eval_result,
                round_index=round_index,
                seed=seed,
            )
            record = {
                "profile_key": key,
                "round": round_index + 1,
                "seed": seed,
                "model_path": str(model_path),
                "result_path": str(result_path),
                "train_seconds": train_seconds,
                "eval": eval_result,
            }
            result_records.append(record)
            print(
                "[result] {key}: reward_mean={reward:.3f}, file={path}".format(
                    key=key,
                    reward=float(eval_result["reward_mean"]),
                    path=result_path,
                ),
                flush=True,
            )
            if args.stop_reward is not None and float(eval_result["reward_mean"]) >= float(args.stop_reward):
                summary_path = write_summary(result_records, args, run_tag)
                print(f"[summary] {summary_path}", flush=True)
                return

    summary_path = write_summary(result_records, args, run_tag)
    print(f"[summary] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
