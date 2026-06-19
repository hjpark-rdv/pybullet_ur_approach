#!/usr/bin/env python3
"""Smoke-test the Isaac Lab UR5 tomato B-pose RL environment."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=240)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--policy", choices=("oracle", "random", "zero", "ppo"), default="oracle")
parser.add_argument(
    "--policy-device",
    choices=("cpu", "cuda", "auto"),
    default="cpu",
    help="Device used only for PPO policy inference. CPU avoids GUI CUDA contention and is fast enough for smoke runs.",
)
parser.add_argument("--target-tomato-index", type=int, default=-1)
parser.add_argument("--stem-spin-deg", type=float, default=None)
parser.add_argument("--control-mode", choices=("task_space_ik", "joint_delta"), default="task_space_ik")
parser.add_argument("--pregrasp-distance", type=float, default=None)
parser.add_argument("--approach-sign", type=float, default=None)
parser.add_argument("--gripper-x-sign", type=float, default=None)
parser.add_argument("--disable-auto-pose-candidate", action="store_true")
parser.add_argument("--robot-usd-path", type=Path, default=None)
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--ik-method", choices=("dls", "pinv", "svd", "trans"), default=None)
parser.add_argument("--oracle-rot-sign", type=float, default=1.0)
parser.add_argument("--success-rot-deg", type=float, default=None)
parser.add_argument("--print-final-state", action="store_true")
parser.add_argument("--stop-on-success", action="store_true")
parser.add_argument("--hold-seconds-on-success", type=float, default=0.0)
parser.add_argument("--no-reset-on-success", action="store_true")
parser.add_argument("--no-reset-on-collision", action="store_true")
parser.add_argument("--stay-open", action="store_true", help="Keep the Isaac GUI open after the smoke run finishes.")
parser.add_argument("--wait-for-start-file", type=Path, default=None)
parser.add_argument("--clear-start-file", action="store_true")
parser.add_argument("--start-poll-sec", type=float, default=0.1)
parser.add_argument(
    "--target-command-file",
    type=Path,
    default=None,
    help="Keep Isaac open and run a new rollout whenever this JSON command file appears.",
)
parser.add_argument("--clear-target-command-file", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.wait_for_start_file is not None and bool(args_cli.clear_start_file):
    initial_start_file = args_cli.wait_for_start_file.expanduser().resolve()
    if initial_start_file.exists():
        initial_start_file.unlink()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402


def _install_numpy_pickle_compat_aliases() -> None:
    """Let SB3 checkpoints pickled with NumPy 2 load inside Isaac's NumPy 1 path."""
    try:
        importlib.import_module("numpy._core")
        return
    except ModuleNotFoundError:
        pass

    try:
        importlib.import_module("numpy")
        numpy_core = importlib.import_module("numpy.core")
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"[smoke] WARNING: could not install NumPy pickle aliases: {exc}", flush=True)
        return

    sys.modules.setdefault("numpy._core", numpy_core)
    for name in ("multiarray", "numeric", "umath", "fromnumeric", "shape_base"):
        try:
            sys.modules.setdefault(f"numpy._core.{name}", importlib.import_module(f"numpy.core.{name}"))
        except Exception:
            pass


def _ppo_load_custom_objects() -> dict:
    """Avoid unpickling Gymnasium Box RNG state across Isaac/NumPy versions."""
    import numpy as np
    from gymnasium import spaces

    return {
        "observation_space": spaces.Box(-np.inf, np.inf, shape=(44,), dtype=np.float32),
        "action_space": spaces.Box(-100.0, 100.0, shape=(8,), dtype=np.float32),
    }


preloaded_ppo_model = None
if args_cli.policy == "ppo":
    if args_cli.checkpoint is None:
        raise ValueError("--checkpoint is required when --policy ppo")
    checkpoint_path = args_cli.checkpoint.expanduser().resolve()
    print(
        f"[smoke] loading PPO checkpoint before env creation: {checkpoint_path} "
        f"device={args_cli.policy_device}",
        flush=True,
    )
    _install_numpy_pickle_compat_aliases()
    preloaded_ppo_model = PPO.load(
        str(checkpoint_path),
        device=str(args_cli.policy_device),
        custom_objects=_ppo_load_custom_objects(),
    )
    print("[smoke] PPO checkpoint loaded before env creation.", flush=True)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "isaac_b_pose" / "rl") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "isaac_b_pose" / "rl"))

from ur5_b_pose_env import UR5TomatoBPoseEnv, UR5TomatoBPoseEnvCfg  # noqa: E402


def _load_target_command(command_path: Path) -> dict[str, object]:
    text = command_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if text.startswith("{"):
        command = json.loads(text)
        if not isinstance(command, dict):
            raise ValueError(f"Target command must be a JSON object: {command_path}")
        return command
    return {"target_tomato_index": int(text)}


def _apply_target_command(env: UR5TomatoBPoseEnv, command: dict[str, object]) -> int:
    if "target_tomato_index" in command:
        env.cfg.target_tomato_index = int(command["target_tomato_index"])
    if "stem_spin_deg" in command:
        env.cfg.random_stem_spin = False
        stem_spin_deg = float(command["stem_spin_deg"])
        env.cfg.stem_spin_min_deg = stem_spin_deg
        env.cfg.stem_spin_max_deg = stem_spin_deg
    elif bool(command.get("random_stem_spin", False)):
        env.cfg.random_stem_spin = True
    if "pregrasp_distance" in command:
        env.cfg.pregrasp_distance = float(command["pregrasp_distance"])
    if "approach_sign" in command:
        env.cfg.approach_sign = 1.0 if float(command["approach_sign"]) >= 0.0 else -1.0
        env.cfg.auto_select_pose_candidate = False
    if "gripper_x_sign" in command:
        env.cfg.gripper_x_sign = 1.0 if float(command["gripper_x_sign"]) >= 0.0 else -1.0
        env.cfg.auto_select_pose_candidate = False
    if "auto_select_pose_candidate" in command:
        env.cfg.auto_select_pose_candidate = bool(command["auto_select_pose_candidate"])
    return int(command.get("steps", args_cli.steps))


def _trajectory_from_command(command: dict[str, object]) -> dict[str, object] | None:
    trajectory = command.get("trajectory")
    if isinstance(trajectory, dict):
        return trajectory
    candidate = command.get("candidate")
    if isinstance(candidate, dict) and isinstance(candidate.get("trajectory"), dict):
        return candidate["trajectory"]
    return None


def _run_joint_trajectory_replay(
    env: UR5TomatoBPoseEnv,
    command: dict[str, object],
    *,
    label: str,
) -> dict[str, torch.Tensor]:
    trajectory = _trajectory_from_command(command)
    if trajectory is None:
        raise ValueError("Replay command must contain trajectory or candidate.trajectory.")
    joint_names = trajectory.get("joint_names")
    points = trajectory.get("points")
    if not isinstance(joint_names, list) or not isinstance(points, list) or not points:
        raise ValueError("Replay trajectory must contain joint_names and non-empty points.")

    env_joint_names = list(env.cfg.ik_joint_names_expr)
    joint_index_by_name = {name: index for index, name in enumerate(joint_names)}
    missing = [name for name in env_joint_names if name not in joint_index_by_name]
    if missing:
        raise ValueError(f"Replay trajectory is missing joint(s): {missing}")

    obs, _ = env.reset()
    env._refresh_ee_pose()
    action_scale = float(env.cfg.joint_action_scale)
    max_substeps = max(1, int(command.get("max_substeps_per_point", 12)))
    replay_speed = max(1.0e-6, float(command.get("replay_speed", 1.0)))
    hold_seconds = max(0.0, float(command.get("hold_seconds", 0.0)))
    loop_count = max(1, int(command.get("loop_count", 1)))
    verbose_every = max(1, int(command.get("verbose_every", 10)))

    ordered_targets: list[torch.Tensor] = []
    ordered_times: list[float] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        q = point.get("q", point.get("positions"))
        if not isinstance(q, list):
            continue
        if len(q) < len(joint_names):
            continue
        ordered = [float(q[joint_index_by_name[name]]) for name in env_joint_names]
        ordered_targets.append(torch.tensor(ordered, dtype=torch.float32, device=env.device))
        ordered_times.append(float(point.get("t", 0.0)))
    if not ordered_targets:
        raise ValueError("Replay trajectory had no usable joint points.")

    print(
        f"[smoke] {label} replay start points={len(ordered_targets)} loops={loop_count} "
        f"speed={replay_speed:.3f} joints={env_joint_names}",
        flush=True,
    )
    total_steps = 0
    for loop_index in range(loop_count):
        previous_t = ordered_times[0]
        for point_index, (target, point_t) in enumerate(zip(ordered_targets, ordered_times, strict=True)):
            if point_index == 0:
                desired_substeps = 1
            else:
                dt = max(0.0, (point_t - previous_t) / replay_speed)
                desired_substeps = max(1, min(max_substeps, int(round(dt / max(env.dt, 1.0e-6)))))
            previous_t = point_t
            for _ in range(desired_substeps):
                delta = target.unsqueeze(0) - env._joint_targets
                actions = torch.clamp(delta / action_scale, -1.0, 1.0)
                obs, _rew, _terminated, _truncated, _info = env.step(actions)
                total_steps += 1
            if point_index % verbose_every == 0 or point_index == len(ordered_targets) - 1:
                err = torch.max(torch.abs(target.unsqueeze(0) - env._joint_targets)).item()
                print(
                    f"[smoke] {label} replay loop={loop_index + 1}/{loop_count} "
                    f"point={point_index + 1}/{len(ordered_targets)} max_target_err={err:.4f}rad",
                    flush=True,
                )

    if hold_seconds > 0.0:
        hold_steps = max(1, int(round(hold_seconds / max(env.dt, 1.0e-6))))
        zero_actions = torch.zeros((env.num_envs, env.cfg.action_space), dtype=torch.float32, device=env.device)
        for _ in range(hold_steps):
            obs, _rew, _terminated, _truncated, _info = env.step(zero_actions)
            total_steps += 1

    env._refresh_ee_pose()
    print(
        f"[smoke] {label} replay done total_steps={total_steps} "
        f"ee_pos={env.ee_pos_b[0].detach().cpu().numpy().tolist()}",
        flush=True,
    )
    return obs


def _policy_actions(env: UR5TomatoBPoseEnv, obs: dict[str, torch.Tensor], model) -> torch.Tensor:
    if args_cli.policy == "oracle":
        env._refresh_ee_pose()
        actions = torch.zeros((env.num_envs, env.cfg.action_space), device=env.device)
        if env.cfg.control_mode == "joint_delta":
            actions[:, : len(env._ik_joint_ids)] = torch.clamp(
                (env.target_joint_pos - env._joint_targets) / env.cfg.joint_action_scale,
                -1.0,
                1.0,
            )
        else:
            actions[:, :3] = torch.clamp(env.pos_error / env.cfg.position_action_scale, -1.0, 1.0)
            actions[:, 3:6] = torch.clamp(
                float(args_cli.oracle_rot_sign) * env.rot_error_axis_angle / env.cfg.rotation_action_scale,
                -1.0,
                1.0,
            )
        return actions
    if args_cli.policy == "random":
        return torch.rand((env.num_envs, env.cfg.action_space), device=env.device) * 2.0 - 1.0
    if args_cli.policy == "ppo":
        action_np, _ = model.predict(obs["policy"].detach().cpu().numpy(), deterministic=True)
        return torch.as_tensor(action_np, dtype=torch.float32, device=env.device)
    return torch.zeros((env.num_envs, env.cfg.action_space), device=env.device)


def _run_rollout(
    env: UR5TomatoBPoseEnv,
    obs: dict[str, torch.Tensor],
    model,
    *,
    steps: int,
    label: str,
) -> tuple[dict[str, torch.Tensor], float]:
    best_success = 0.0
    best_dist = float("inf")
    best_rot = float("inf")
    best_combined_score = float("inf")
    best_combined_dist = float("inf")
    best_combined_rot = float("inf")
    best_snapshot = {}
    success_events = 0.0
    collision_events = 0.0
    timeout_events = 0.0
    success_seen = torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)
    stopped_on_success = False
    for step in range(int(steps)):
        actions = _policy_actions(env, obs, model)

        obs, _rew, terminated, truncated, _info = env.step(actions)
        del _rew
        success_dones = env.last_success_dones
        collision_dones = env.last_collision_dones
        success_seen |= success_dones
        success_events += float(success_dones.float().sum().item())
        collision_events += float(collision_dones.float().sum().item())
        timeout_events += float(truncated.float().sum().item())
        env._refresh_ee_pose()
        env._refresh_obstacle_metrics()
        pose_success = (
            (env.distance <= env.cfg.success_pos_tol)
            & (env.rot_error <= env.cfg.success_rot_tol_rad)
        ).float().mean().item()
        success = max(float(success_dones.float().mean().item()), pose_success)
        mean_dist = env.distance.mean().item()
        mean_rot = env.rot_error.mean().item()
        mean_clearance = env.min_obstacle_clearance.mean().item()
        combined_score = (env.distance / env.cfg.success_pos_tol + env.rot_error / env.cfg.success_rot_tol_rad).mean().item()
        best_success = max(best_success, success)
        best_dist = min(best_dist, mean_dist)
        best_rot = min(best_rot, mean_rot)
        if combined_score < best_combined_score:
            best_combined_score = combined_score
            best_combined_dist = mean_dist
            best_combined_rot = mean_rot
            best_snapshot = {
                "step": step,
                "joint_pos": env._robot.data.joint_pos[0, env._ik_joint_ids].detach().cpu().clone(),
                "root_pose": env._robot.data.root_pose_w[0].detach().cpu().clone(),
                "ee_pos": env.ee_pos_b[0].detach().cpu().clone(),
                "ee_quat": env.ee_quat_b[0].detach().cpu().clone(),
                "target_pos": env.target_pos_b[0].detach().cpu().clone(),
                "target_quat": env.target_quat_b[0].detach().cpu().clone(),
                "distance": float(env.distance[0].detach().cpu()),
                "rotation": float(env.rot_error[0].detach().cpu()),
            }
        if step % 20 == 0 or step == int(steps) - 1:
            print(
                f"[smoke] {label} step={step:04d} success={success:.3f} "
                f"target={int(env.target_tomato_indices[0].item())} "
                f"stem_spin={float(env.target_stem_spin_deg[0].item()):.1f}deg "
                f"mean_dist={mean_dist:.4f}m mean_rot={mean_rot:.4f}rad "
                f"clearance={mean_clearance:.4f}m combined={combined_score:.3f} "
                f"terminated={terminated.float().mean().item():.3f} "
                f"collision={collision_dones.float().mean().item():.3f} "
                f"truncated={truncated.float().mean().item():.3f} "
                f"done={(terminated | truncated).float().mean().item():.3f}",
                flush=True,
            )
        if bool(args_cli.stop_on_success) and bool(success_dones.any().item()):
            print(
                f"[smoke] {label} stop_on_success step={step} "
                f"success_envs={success_dones.nonzero().flatten().tolist()}",
                flush=True,
            )
            stopped_on_success = True
            break

    if stopped_on_success and float(args_cli.hold_seconds_on_success) > 0.0:
        hold_steps = max(1, int(float(args_cli.hold_seconds_on_success) / (env.cfg.sim.dt * env.cfg.decimation)))
        zero_actions = torch.zeros((env.num_envs, env.cfg.action_space), device=env.device)
        for _ in range(hold_steps):
            obs, _rew, _terminated, _truncated, _info = env.step(zero_actions)

    print(
        f"[smoke] {label} summary policy={args_cli.policy} "
        f"best_success={best_success:.3f} best_mean_dist={best_dist:.4f}m "
        f"best_mean_rot={best_rot:.4f}rad "
        f"rollout_success_coverage={success_seen.float().mean().item():.3f} "
        f"episode_success_rate={success_events / max(success_events + collision_events + timeout_events, 1.0):.3f} "
        f"success_events={success_events:.0f} collision_events={collision_events:.0f} "
        f"timeout_events={timeout_events:.0f} "
        f"best_combined={best_combined_score:.3f} "
        f"best_combined_dist={best_combined_dist:.4f}m "
        f"best_combined_rot={best_combined_rot:.4f}rad",
        flush=True,
    )
    if args_cli.print_final_state:
        env._refresh_ee_pose()
        joint_pos = env._robot.data.joint_pos[0, env._ik_joint_ids].detach().cpu().numpy()
        joint_lower = env._joint_lower.detach().cpu().numpy()
        joint_upper = env._joint_upper.detach().cpu().numpy()
        ee_pos = env.ee_pos_b[0].detach().cpu().numpy()
        ee_quat = env.ee_quat_b[0].detach().cpu().numpy()
        target_pos = env.target_pos_b[0].detach().cpu().numpy()
        target_quat = env.target_quat_b[0].detach().cpu().numpy()
        root_pose = env._robot.data.root_pose_w[0].detach().cpu().numpy()
        print(f"[smoke] {label} final env0 joints:", flush=True)
        for name, value, lower, upper in zip(env.cfg.ik_joint_names_expr, joint_pos, joint_lower, joint_upper, strict=True):
            print(
                f"  {name}: {value:+.4f} rad ({value * 180.0 / torch.pi:+.1f} deg), "
                f"limits=[{lower:+.3f}, {upper:+.3f}]",
                flush=True,
            )
        print(
            f"[smoke] {label} final env0 root_pos={root_pose[0:3].tolist()} "
            f"root_quat_wxyz={root_pose[3:7].tolist()} fixed_base={env._robot.is_fixed_base}",
            flush=True,
        )
        for body_name in ("base_link", "shoulder_link", "upper_arm_link", "forearm_link", "tool0", "grasp_tf"):
            body_ids, _ = env._robot.find_bodies(body_name)
            if len(body_ids) == 1:
                body_pose = env._robot.data.body_pose_w[0, body_ids[0]].detach().cpu().numpy()
                print(
                    f"[smoke] {label} final env0 body {body_name} "
                    f"pos={body_pose[0:3].tolist()} quat_wxyz={body_pose[3:7].tolist()}",
                    flush=True,
                )
        print(
            f"[smoke] {label} final env0 ee_pos={ee_pos.tolist()} target_pos={target_pos.tolist()} "
            f"dist={env.distance[0].item():.5f}m",
            flush=True,
        )
        print(
            f"[smoke] {label} final env0 ee_quat_wxyz={ee_quat.tolist()} "
            f"target_quat_wxyz={target_quat.tolist()} rot={env.rot_error[0].item():.5f}rad",
            flush=True,
        )
        if best_snapshot:
            print(
                f"[smoke] {label} best env0 step={best_snapshot['step']} "
                f"dist={best_snapshot['distance']:.5f}m rot={best_snapshot['rotation']:.5f}rad",
                flush=True,
            )
    return obs, best_success


def main() -> int:
    cfg = UR5TomatoBPoseEnvCfg()
    cfg.scene.num_envs = int(args_cli.num_envs)
    cfg.sim.device = args_cli.device
    cfg.seed = int(args_cli.seed)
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
    if args_cli.ik_method is not None:
        cfg.ik_controller.ik_method = args_cli.ik_method
    cfg.target_tomato_index = int(args_cli.target_tomato_index)
    if args_cli.success_rot_deg is not None:
        cfg.success_rot_tol_rad = float(args_cli.success_rot_deg) * torch.pi / 180.0
    if bool(args_cli.no_reset_on_success):
        cfg.terminate_on_success = False
    if bool(args_cli.no_reset_on_collision):
        cfg.terminate_on_collision = False
    if args_cli.stem_spin_deg is None:
        cfg.random_stem_spin = True
    else:
        cfg.random_stem_spin = False
        cfg.stem_spin_min_deg = float(args_cli.stem_spin_deg)
        cfg.stem_spin_max_deg = float(args_cli.stem_spin_deg)
    if args_cli.robot_usd_path is not None:
        cfg.robot_usd_path = str(args_cli.robot_usd_path.expanduser().resolve())

    env = UR5TomatoBPoseEnv(cfg)
    obs, _ = env.reset()
    model = None
    if args_cli.policy == "ppo":
        model = preloaded_ppo_model
        print("[smoke] PPO checkpoint ready.", flush=True)

    if args_cli.wait_for_start_file is not None:
        start_file = args_cli.wait_for_start_file.expanduser().resolve()
        print(f"[smoke] ready; waiting for start file: {start_file}", flush=True)
        while simulation_app.is_running() and not start_file.exists():
            simulation_app.update()
            time.sleep(max(0.01, float(args_cli.start_poll_sec)))
        if not simulation_app.is_running():
            env.close()
            print("[smoke] Isaac app closed before start file was received.", flush=True)
            return 130
        print(f"[smoke] start file received: {start_file}", flush=True)
        if bool(args_cli.clear_start_file) and start_file.exists():
            start_file.unlink()

    if args_cli.target_command_file is not None:
        command_path = args_cli.target_command_file.expanduser().resolve()
        print(f"[smoke] interactive target mode ready; waiting for command file: {command_path}", flush=True)
        best_success = 0.0
        run_count = 0
        while simulation_app.is_running():
            while simulation_app.is_running() and not command_path.exists():
                simulation_app.update()
                time.sleep(max(0.01, float(args_cli.start_poll_sec)))
            if not simulation_app.is_running():
                break
            command = _load_target_command(command_path)
            if bool(args_cli.clear_target_command_file) and command_path.exists():
                command_path.unlink()
            steps = _apply_target_command(env, command)
            run_count += 1
            print(f"[smoke] interactive run {run_count} command={command}", flush=True)
            mode = str(command.get("mode", "target")).strip().lower()
            if mode in {"replay", "replay_trajectory", "trajectory"} or _trajectory_from_command(command) is not None:
                obs = _run_joint_trajectory_replay(env, command, label=f"run{run_count}")
            else:
                obs, _ = env.reset()
                obs, run_success = _run_rollout(env, obs, model, steps=steps, label=f"run{run_count}")
                best_success = max(best_success, run_success)
        env.close()
        return 0 if best_success > 0.0 or args_cli.policy != "oracle" else 2

    obs, best_success = _run_rollout(env, obs, model, steps=int(args_cli.steps), label="run")
    if bool(args_cli.stay_open):
        if bool(getattr(args_cli, "headless", False)):
            print("[smoke] stay-open requested, but headless is enabled; exiting.", flush=True)
        else:
            print("[smoke] stay-open enabled; close the Isaac window to exit.", flush=True)
            while simulation_app.is_running():
                simulation_app.update()
    env.close()
    return 0 if best_success > 0.0 or args_cli.policy != "oracle" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
