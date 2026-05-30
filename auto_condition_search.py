#!/usr/bin/env python3
"""Generate, train, evaluate, and mutate reward-condition profiles forever."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from run_condition_candidates import (
    DEFAULT_CONDITION_DIR,
    DEFAULT_RESULT_DIR,
    load_condition_profile,
    reward_weights_from_profile,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_RUNNER = ROOT / "run_condition_candidates.py"
AUTO_PARENT_KEYS = ("auto_parent_key", "auto_generation", "auto_strategy")


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="결과를 보고 새 reward condition 파일을 계속 생성하며 학습/평가를 반복합니다.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--condition-dir", type=Path, default=DEFAULT_CONDITION_DIR)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    parser.add_argument(
        "--seed-condition-glob",
        default="20260530_*.py",
        help="Initial human-written profiles used as parents.",
    )
    parser.add_argument("--generated-prefix", default="auto")
    parser.add_argument(
        "--max-generations",
        type=int,
        default=0,
        help="0 means keep generating until a stop target is reached or Ctrl+C.",
    )
    parser.add_argument("--candidates-per-generation", type=int, default=3)
    parser.add_argument("--top-k-parents", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stop-reward", type=float, default=1200.0)
    parser.add_argument("--stop-harvested", type=float, default=7.0)
    parser.add_argument("--stop-collisions", type=float, default=1.0)
    parser.add_argument("--sleep-between-runs", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--search-log",
        type=Path,
        help="Optional explicit auto-search log path.",
    )
    args, runner_args = parser.parse_known_args()
    return args, runner_args


def main() -> None:
    args, runner_args = parse_args()
    args.condition_dir = args.condition_dir.expanduser().resolve()
    args.result_dir = args.result_dir.expanduser().resolve()
    args.runner = args.runner.expanduser().resolve()
    args.condition_dir.mkdir(parents=True, exist_ok=True)
    args.result_dir.mkdir(parents=True, exist_ok=True)

    search_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    search_log = (
        args.search_log.expanduser().resolve()
        if args.search_log
        else args.result_dir / f"{search_tag}_auto_condition_search.txt"
    )

    seed_profiles = load_seed_profiles(args.condition_dir, args.seed_condition_glob)
    history: list[dict[str, Any]] = []
    generated_count = 0
    generation = 1

    log(
        search_log,
        "auto_condition_search started\n"
        f"condition_dir: {args.condition_dir}\n"
        f"result_dir: {args.result_dir}\n"
        f"runner_args: {' '.join(runner_args)}\n"
        f"seed_profiles: {[profile_key(item['profile']) for item in seed_profiles]}\n",
    )

    try:
        while args.max_generations <= 0 or generation <= args.max_generations:
            parents = choose_parents(seed_profiles, history, args.top_k_parents)
            generated_paths = []
            for candidate_index in range(max(1, int(args.candidates_per_generation))):
                parent = parents[candidate_index % len(parents)]
                metrics = parent.get("metrics", {})
                strategy = choose_strategy(metrics, candidate_index, generation)
                generated_count += 1
                profile_path = generate_condition_profile(
                    parent=parent,
                    metrics=metrics,
                    generation=generation,
                    candidate_index=candidate_index + 1,
                    generated_count=generated_count,
                    strategy=strategy,
                    condition_dir=args.condition_dir,
                    generated_prefix=args.generated_prefix,
                )
                generated_paths.append(profile_path)
                log(search_log, f"[generated] generation={generation} path={profile_path}")

            for profile_path in generated_paths:
                result = run_condition_profile(
                    profile_path,
                    args,
                    runner_args,
                    seed=args.seed + generated_count + generation * 1000,
                    search_log=search_log,
                )
                if result is None:
                    continue
                history.append(result)
                best = best_result(history)
                log(
                    search_log,
                    "[best] key={key} reward={reward:.3f} harvested={harvested:.3f} "
                    "collisions={collisions:.3f} file={file}".format(
                        key=best["key"],
                        reward=best["reward_mean"],
                        harvested=best["metrics"].get("harvested_count", 0.0),
                        collisions=best["metrics"].get("collision_count", 99.0),
                        file=best["result_file"],
                    ),
                )
                if reached_stop_target(best, args):
                    log(search_log, "[stop] target reached")
                    print(f"[auto-stop] target reached. log={search_log}", flush=True)
                    return
                if args.sleep_between_runs > 0.0:
                    time.sleep(float(args.sleep_between_runs))

            generation += 1
    except KeyboardInterrupt:
        log(search_log, "[stop] interrupted by user")
        print(f"[auto-stop] interrupted. log={search_log}", flush=True)


def load_seed_profiles(condition_dir: Path, pattern: str) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for path in sorted(condition_dir.glob(pattern)):
        if path.name.startswith("__"):
            continue
        profile = load_condition_profile(path)
        if any(key in profile for key in AUTO_PARENT_KEYS):
            continue
        profiles.append({"profile": profile, "profile_path": path, "metrics": {}})
    if not profiles:
        raise SystemExit(f"No seed condition profiles found in {condition_dir} with pattern {pattern!r}.")
    return profiles


def choose_parents(
    seed_profiles: list[dict[str, Any]],
    history: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if not history:
        return seed_profiles
    ranked = sorted(history, key=lambda item: item["reward_mean"], reverse=True)
    return ranked[: max(1, int(top_k))]


def choose_strategy(metrics: Mapping[str, Any], candidate_index: int, generation: int) -> str:
    harvested = metric(metrics, "harvested_count", 0.0)
    collisions = metric(metrics, "collision_count", 8.0)
    contact = metric(metrics, "contact_error_sum_m", 0.6)
    x_axis = metric(metrics, "tool_tip_x_axis_offset_sum_m", 0.6)
    returned = metric(metrics, "returned_count", 0.0)

    if not metrics:
        initial = ["collision_escape", "precision_tighten", "condition_geometry", "exploration_expand"]
        return initial[(generation + candidate_index - 1) % len(initial)]
    if collisions > 5.0 and candidate_index == 0:
        return "collision_escape"
    if harvested < 3.0 and candidate_index == 1:
        return "exploration_expand"
    if contact > 0.35 or x_axis > 0.35:
        return "precision_tighten"
    if returned < harvested:
        return "return_home"
    if collisions <= 2.0 and harvested >= 4.0:
        return "success_refine"
    return ["reward_rebalance", "collision_escape", "precision_tighten"][candidate_index % 3]


def generate_condition_profile(
    *,
    parent: Mapping[str, Any],
    metrics: Mapping[str, Any],
    generation: int,
    candidate_index: int,
    generated_count: int,
    strategy: str,
    condition_dir: Path,
    generated_prefix: str,
) -> Path:
    parent_profile = parent["profile"]
    parent_key = profile_key(parent_profile)
    weights = weights_dict(parent_profile)
    train_overrides = dict(parent_profile.get("train_overrides", {}))
    ppo_overrides = dict(parent_profile.get("ppo_overrides", {}))
    condition_overrides = dict(parent_profile.get("condition_overrides", {}))

    mutate(
        weights,
        train_overrides,
        ppo_overrides,
        condition_overrides,
        metrics,
        strategy,
        generation,
        candidate_index,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    key = safe_name(f"{generated_prefix}_g{generation:03d}_{generated_count:04d}_{strategy}")
    filename = f"{timestamp}_{key}.py"
    path = condition_dir / filename
    description = (
        f"자동 생성 조건식. parent={parent_key}, strategy={strategy}, "
        f"metrics={compact_metrics(metrics)}"
    )
    content = render_profile(
        key=key,
        description=description,
        weights=weights,
        train_overrides=train_overrides,
        ppo_overrides=ppo_overrides,
        condition_overrides=condition_overrides,
        parent_key=parent_key,
        generation=generation,
        strategy=strategy,
    )
    path.write_text(content, encoding="utf-8")
    return path


def mutate(
    weights: dict[str, float],
    train_overrides: dict[str, Any],
    ppo_overrides: dict[str, Any],
    condition_overrides: dict[str, Any],
    metrics: Mapping[str, Any],
    strategy: str,
    generation: int,
    candidate_index: int,
) -> None:
    collisions = metric(metrics, "collision_count", 8.0)
    harvested = metric(metrics, "harvested_count", 0.0)
    contact = metric(metrics, "contact_error_sum_m", 0.6)
    x_axis = metric(metrics, "tool_tip_x_axis_offset_sum_m", 0.6)

    train_overrides.setdefault("object_pos_jitter", [0.006, 0.006, 0.003])
    train_overrides.setdefault("object_radius_jitter", 0.0015)
    train_overrides.setdefault("max_grasp_offset", 0.025)
    train_overrides.setdefault("max_gripper_z_offset_deg", 75.0)
    ppo_overrides.setdefault("learning_rate", 0.0003)
    ppo_overrides.setdefault("ent_coef", 0.002)
    condition_overrides.setdefault("route_over_height_radius_factor", 3.0)
    condition_overrides.setdefault("route_over_height_min_m", 0.10)
    condition_overrides.setdefault("route_side_clearance_radius_factor", 3.2)
    condition_overrides.setdefault("route_side_clearance_min_m", 0.12)
    condition_overrides.setdefault("candidate_collision_penalty", 1000.0)
    condition_overrides.setdefault("candidate_contact_weight", 4.0)
    condition_overrides.setdefault("candidate_x_axis_weight", 8.0)
    condition_overrides.setdefault("candidate_below_center_weight", 20.0)
    condition_overrides.setdefault("success_x_axis_radius_factor", 0.15)
    condition_overrides.setdefault("success_contact_tolerance_scale", 1.0)
    condition_overrides.setdefault("success_blue_alignment_deg", 12.0)
    condition_overrides.setdefault("gripper_z_candidate_step_deg", 22.5)
    condition_overrides.setdefault("gripper_z_candidate_count_each_side", 8.0)
    condition_overrides.setdefault("orientation_candidate_step_deg", 22.5)
    condition_overrides.setdefault("orientation_candidate_count_each_side", 8.0)

    if strategy == "collision_escape":
        scale(weights, "crop_collision", 1.25 + min(collisions, 8.0) * 0.025, 80.0, 650.0)
        scale(weights, "tool_robot_collision", 1.18, 60.0, 500.0)
        scale(weights, "ground_collision", 1.18, 60.0, 500.0)
        scale(weights, "candidate_collision", 1.20, 10.0, 140.0)
        train_overrides["max_grasp_offset"] = clamp(float(train_overrides["max_grasp_offset"]) * 1.12, 0.014, 0.045)
        train_overrides["max_gripper_z_offset_deg"] = clamp(
            float(train_overrides["max_gripper_z_offset_deg"]) * 1.08,
            35.0,
            110.0,
        )
        condition_overrides["route_over_height_radius_factor"] = clamp(
            float(condition_overrides["route_over_height_radius_factor"]) * 1.18,
            2.4,
            6.0,
        )
        condition_overrides["route_side_clearance_radius_factor"] = clamp(
            float(condition_overrides["route_side_clearance_radius_factor"]) * 1.25,
            2.6,
            7.0,
        )
        condition_overrides["route_side_clearance_min_m"] = clamp(
            float(condition_overrides["route_side_clearance_min_m"]) + 0.02,
            0.08,
            0.28,
        )
        condition_overrides["candidate_collision_penalty"] = clamp(
            float(condition_overrides["candidate_collision_penalty"]) * 1.35,
            300.0,
            3500.0,
        )
        condition_overrides["candidate_below_center_weight"] = clamp(
            float(condition_overrides["candidate_below_center_weight"]) * 1.15,
            8.0,
            80.0,
        )
        ppo_overrides["ent_coef"] = clamp(float(ppo_overrides["ent_coef"]) * 1.35 + 0.001, 0.0, 0.025)
    elif strategy == "precision_tighten":
        scale(weights, "contact_error_m", 1.28 + min(contact, 1.0) * 0.08, 70.0, 420.0)
        scale(weights, "tool_tip_x_axis_offset_m", 1.30 + min(x_axis, 1.0) * 0.08, 60.0, 360.0)
        scale(weights, "blue_alignment_deficit", 1.22, 20.0, 220.0)
        train_overrides["target_tolerance"] = clamp(float(train_overrides.get("target_tolerance", 0.025)) * 0.92, 0.014, 0.032)
        train_overrides["max_grasp_offset"] = clamp(float(train_overrides["max_grasp_offset"]) * 0.90, 0.012, 0.040)
        condition_overrides["candidate_contact_weight"] = clamp(
            float(condition_overrides["candidate_contact_weight"]) * 1.35,
            2.0,
            18.0,
        )
        condition_overrides["candidate_x_axis_weight"] = clamp(
            float(condition_overrides["candidate_x_axis_weight"]) * 1.35,
            3.0,
            28.0,
        )
        condition_overrides["success_x_axis_radius_factor"] = clamp(
            float(condition_overrides["success_x_axis_radius_factor"]) * 0.92,
            0.08,
            0.28,
        )
        condition_overrides["success_contact_tolerance_scale"] = clamp(
            float(condition_overrides["success_contact_tolerance_scale"]) * 0.95,
            0.65,
            1.40,
        )
        condition_overrides["success_blue_alignment_deg"] = clamp(
            float(condition_overrides["success_blue_alignment_deg"]) * 0.92,
            6.0,
            18.0,
        )
    elif strategy == "exploration_expand":
        scale(weights, "harvested", 1.12 + max(0.0, 3.0 - harvested) * 0.04, 90.0, 360.0)
        scale(weights, "approach_success", 1.15, 5.0, 80.0)
        scale(weights, "tomato_removed", 1.12, 10.0, 120.0)
        scale(weights, "action_l2", 0.75, 0.2, 8.0)
        train_overrides["max_grasp_offset"] = clamp(float(train_overrides["max_grasp_offset"]) * 1.25, 0.014, 0.055)
        train_overrides["max_gripper_z_offset_deg"] = clamp(
            float(train_overrides["max_gripper_z_offset_deg"]) * 1.20,
            45.0,
            125.0,
        )
        condition_overrides["gripper_z_candidate_step_deg"] = clamp(
            float(condition_overrides["gripper_z_candidate_step_deg"]) * 0.75,
            7.5,
            30.0,
        )
        condition_overrides["gripper_z_candidate_count_each_side"] = clamp(
            float(condition_overrides["gripper_z_candidate_count_each_side"]) + 2.0,
            4.0,
            16.0,
        )
        condition_overrides["orientation_candidate_step_deg"] = clamp(
            float(condition_overrides["orientation_candidate_step_deg"]) * 0.80,
            7.5,
            30.0,
        )
        condition_overrides["orientation_candidate_count_each_side"] = clamp(
            float(condition_overrides["orientation_candidate_count_each_side"]) + 2.0,
            4.0,
            16.0,
        )
        condition_overrides["success_contact_tolerance_scale"] = clamp(
            float(condition_overrides["success_contact_tolerance_scale"]) * 1.12,
            0.65,
            1.60,
        )
        ppo_overrides["ent_coef"] = clamp(float(ppo_overrides["ent_coef"]) * 1.6 + 0.002, 0.0, 0.035)
    elif strategy == "condition_geometry":
        train_overrides["grasp_base_mode"] = "condition"
        scale(weights, "contact_error_m", 1.15, 70.0, 380.0)
        scale(weights, "tool_tip_x_axis_offset_m", 1.15, 60.0, 320.0)
        train_overrides["max_grasp_offset"] = clamp(float(train_overrides["max_grasp_offset"]) * 0.95, 0.012, 0.040)
        condition_overrides["candidate_contact_weight"] = clamp(
            float(condition_overrides["candidate_contact_weight"]) * 1.20,
            2.0,
            18.0,
        )
        condition_overrides["candidate_x_axis_weight"] = clamp(
            float(condition_overrides["candidate_x_axis_weight"]) * 1.20,
            3.0,
            28.0,
        )
        condition_overrides["route_side_clearance_radius_factor"] = clamp(
            float(condition_overrides["route_side_clearance_radius_factor"]) * 1.10,
            2.6,
            7.0,
        )
        ppo_overrides["ent_coef"] = clamp(float(ppo_overrides["ent_coef"]) + 0.002, 0.0, 0.025)
    elif strategy == "return_home":
        scale(weights, "returned_home", 1.45, 20.0, 180.0)
        scale(weights, "not_removed_after_attach", 1.20, 20.0, 220.0)
        scale(weights, "tool_robot_collision", 1.12, 60.0, 500.0)
        condition_overrides["route_over_height_radius_factor"] = clamp(
            float(condition_overrides["route_over_height_radius_factor"]) * 1.10,
            2.4,
            6.0,
        )
    elif strategy == "success_refine":
        scale(weights, "harvested", 1.08, 90.0, 420.0)
        scale(weights, "returned_home", 1.15, 20.0, 180.0)
        scale(weights, "crop_collision", 1.10, 80.0, 700.0)
        scale(weights, "action_l2", 1.10, 0.2, 10.0)
        condition_overrides["candidate_collision_penalty"] = clamp(
            float(condition_overrides["candidate_collision_penalty"]) * 1.10,
            300.0,
            3500.0,
        )
        condition_overrides["success_contact_tolerance_scale"] = clamp(
            float(condition_overrides["success_contact_tolerance_scale"]) * 0.95,
            0.65,
            1.40,
        )
        ppo_overrides["ent_coef"] = clamp(float(ppo_overrides["ent_coef"]) * 0.80, 0.0, 0.020)
    else:
        scale(weights, "harvested", 1.08, 90.0, 360.0)
        scale(weights, "crop_collision", 1.08, 80.0, 560.0)
        if collisions > 5.0 and harvested < 3.0:
            scale(weights, "crop_collision", 0.90, 80.0, 560.0)
            scale(weights, "approach_success", 1.20, 5.0, 80.0)
            condition_overrides["route_side_clearance_radius_factor"] = clamp(
                float(condition_overrides["route_side_clearance_radius_factor"]) * 1.12,
                2.6,
                7.0,
            )

    if generation % 3 == 0 and candidate_index == 1:
        current_mode = train_overrides.get("grasp_base_mode", "moveit")
        train_overrides["grasp_base_mode"] = "condition" if current_mode == "moveit" else "moveit"

    ppo_overrides["learning_rate"] = clamp(float(ppo_overrides["learning_rate"]), 0.00008, 0.0008)
    for key, value in list(condition_overrides.items()):
        if isinstance(value, (int, float)):
            condition_overrides[key] = float(value)


def run_condition_profile(
    profile_path: Path,
    args: argparse.Namespace,
    runner_args: list[str],
    *,
    seed: int,
    search_log: Path,
) -> dict[str, Any] | None:
    command = [
        str(args.python),
        str(args.runner),
        *runner_args,
        "--condition-dir",
        str(args.condition_dir),
        "--condition-glob",
        profile_path.name,
        "--result-dir",
        str(args.result_dir),
        "--seed",
        str(seed),
    ]
    log(search_log, f"[run] {' '.join(command)}")
    if args.dry_run:
        print("[dry-run]", " ".join(command), flush=True)
        return None

    result_file: Path | None = None
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        log(search_log, line.rstrip("\n"))
        parsed = parse_result_path(line)
        if parsed is not None:
            result_file = parsed
    return_code = process.wait()
    if return_code != 0:
        log(search_log, f"[error] runner exited with code {return_code}")
        return None
    if result_file is None:
        log(search_log, "[error] runner produced no result path")
        return None
    return parse_result_file(result_file, profile_path)


def parse_result_path(line: str) -> Path | None:
    match = re.search(r"file=(.+)$", line.strip())
    if not match:
        return None
    return Path(match.group(1)).expanduser().resolve()


def parse_result_file(result_file: Path, profile_path: Path) -> dict[str, Any]:
    text = result_file.read_text(encoding="utf-8")
    marker = "raw_json\n"
    if marker not in text:
        raise RuntimeError(f"{result_file} does not contain raw_json.")
    raw = text.split(marker, 1)[1]
    payload = json.loads(raw)
    evaluation = payload.get("eval", {})
    metrics = evaluation.get("metric_means", {})
    profile = payload.get("profile", {})
    return {
        "key": str(profile.get("key", profile_path.stem)),
        "profile": profile,
        "profile_path": profile_path,
        "result_file": result_file,
        "reward_mean": float(evaluation.get("reward_mean", float("-inf"))),
        "metrics": metrics if isinstance(metrics, Mapping) else {},
        "raw": payload,
    }


def reached_stop_target(result: Mapping[str, Any], args: argparse.Namespace) -> bool:
    metrics = result.get("metrics", {})
    return (
        float(result.get("reward_mean", float("-inf"))) >= float(args.stop_reward)
        and metric(metrics, "harvested_count", 0.0) >= float(args.stop_harvested)
        and metric(metrics, "collision_count", 99.0) <= float(args.stop_collisions)
    )


def best_result(history: list[dict[str, Any]]) -> dict[str, Any]:
    return max(history, key=lambda item: float(item["reward_mean"]))


def render_profile(
    *,
    key: str,
    description: str,
    weights: Mapping[str, float],
    train_overrides: Mapping[str, Any],
    ppo_overrides: Mapping[str, Any],
    condition_overrides: Mapping[str, Any],
    parent_key: str,
    generation: int,
    strategy: str,
) -> str:
    weight_args = ",\n        ".join(f"{name}={float(value)!r}" for name, value in weights.items())
    return (
        '"""Auto-generated reward profile for tomato harvest grasp learning."""\n\n'
        "from rl_grasp_env import HarvestRewardWeights\n\n\n"
        "PROFILE = {\n"
        f'    "key": {key!r},\n'
        f'    "description": {description!r},\n'
        f'    "auto_parent_key": {parent_key!r},\n'
        f'    "auto_generation": {int(generation)},\n'
        f'    "auto_strategy": {strategy!r},\n'
        "    \"reward_weights\": HarvestRewardWeights(\n"
        f"        {weight_args},\n"
        "    ),\n"
        f'    "train_overrides": {json.dumps(train_overrides, ensure_ascii=False, indent=8)},\n'
        f'    "ppo_overrides": {json.dumps(ppo_overrides, ensure_ascii=False, indent=8)},\n'
        f'    "condition_overrides": {json.dumps(condition_overrides, ensure_ascii=False, indent=8)},\n'
        "}\n"
    )


def profile_key(profile: Mapping[str, Any]) -> str:
    return safe_name(profile.get("key", "condition"))


def weights_dict(profile: Mapping[str, Any]) -> dict[str, float]:
    weights = reward_weights_from_profile(profile)
    return {key: float(value) for key, value in asdict(weights).items()}


def metric(metrics: Mapping[str, Any], key: str, default: float) -> float:
    value = metrics.get(key, default) if isinstance(metrics, Mapping) else default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return float(default)
    return float(value)


def scale(weights: dict[str, float], key: str, factor: float, lower: float, upper: float) -> None:
    weights[key] = clamp(float(weights.get(key, lower)) * float(factor), lower, upper)


def clamp(value: float, lower: float, upper: float) -> float:
    return max(float(lower), min(float(upper), float(value)))


def safe_name(value: object) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return name or "auto_condition"


def compact_metrics(metrics: Mapping[str, Any]) -> str:
    if not metrics:
        return "seed"
    keys = (
        "reward",
        "harvested_count",
        "collision_count",
        "contact_error_sum_m",
        "tool_tip_x_axis_offset_sum_m",
        "returned_count",
    )
    parts = []
    for key in keys:
        if key in metrics:
            parts.append(f"{key}={metric(metrics, key, 0.0):.3f}")
    return ", ".join(parts) if parts else "no numeric metrics"


def log(path: Path, message: str) -> None:
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line.rstrip("\n") + "\n")


if __name__ == "__main__":
    main()
