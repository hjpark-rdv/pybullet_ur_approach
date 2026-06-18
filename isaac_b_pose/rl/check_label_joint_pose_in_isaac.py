#!/usr/bin/env python3
"""Check where a saved RViz/MoveIt trajectory joint pose lands in Isaac."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--label-jsonl", type=Path, required=True)
parser.add_argument("--record-index", type=int, default=0)
parser.add_argument("--target-tomato-index", type=int, default=0)
parser.add_argument("--stem-spin-deg", type=float, default=0.0)
parser.add_argument("--robot-usd-path", type=Path, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "isaac_b_pose" / "rl") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "isaac_b_pose" / "rl"))

from ur5_b_pose_env import UR5TomatoBPoseEnv, UR5TomatoBPoseEnvCfg  # noqa: E402


def load_record(path: Path, record_index: int) -> dict:
    records = []
    with path.expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise RuntimeError(f"No records in {path}")
    return records[int(record_index)]


def main() -> int:
    debug_lines: list[str] = []

    def log(message: str) -> None:
        debug_lines.append(message)
        print(message, flush=True)
        (Path("/tmp/isaac_label_joint_pose_check.log")).write_text(
            "\n".join(debug_lines) + "\n",
            encoding="utf-8",
        )

    log("[check] starting label joint pose check")
    cfg = UR5TomatoBPoseEnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.device = args_cli.device
    cfg.random_stem_spin = False
    cfg.target_tomato_index = int(args_cli.target_tomato_index)
    cfg.stem_spin_min_deg = float(args_cli.stem_spin_deg)
    cfg.stem_spin_max_deg = float(args_cli.stem_spin_deg)
    if args_cli.robot_usd_path is not None:
        cfg.robot_usd_path = str(args_cli.robot_usd_path.expanduser().resolve())

    record = load_record(args_cli.label_jsonl, args_cli.record_index)
    log("[check] loaded label record")
    trajectory = record["candidate"]["trajectory"]
    joint_names = trajectory["joint_names"]
    q = np.asarray(trajectory["points"][-1]["q"], dtype=np.float32)
    planning_pose = record["candidate"].get("planning_pose", {})
    selected_grasp = (
        record.get("context", {})
        .get("perception_observation", {})
        .get("selected_grasp_pose_base", {})
    )

    env = UR5TomatoBPoseEnv(cfg)
    log("[check] env created")
    env.reset()
    log("[check] env reset complete")
    current = env._robot.data.joint_pos.clone()
    desired_by_name: dict[str, float] = {}
    for name, value in zip(joint_names, q, strict=True):
        ids, _ = env._robot.find_joints(name)
        if len(ids) == 1:
            current[:, ids[0]] = float(value)
            desired_by_name[name] = float(value)
    zeros = torch.zeros_like(current)
    env._robot.write_joint_state_to_sim(current, zeros)
    env._robot.set_joint_position_target(current)
    env.sim.forward()
    env._robot.update(0.0)
    env._refresh_ee_pose()
    log("[check] label final joint pose applied")
    actual_joint_pos = env._robot.data.joint_pos[0].detach().cpu()
    for name, desired in desired_by_name.items():
        ids, _ = env._robot.find_joints(name)
        if len(ids) == 1:
            actual = float(actual_joint_pos[ids[0]])
            log(f"[check] joint {name} desired={desired:+.6f} actual={actual:+.6f} diff={actual - desired:+.6f}")

    root_pose_w = env._robot.data.root_pose_w[0:1]
    for body_name in ("grasp_tf", "tool_tip_link", "tool_gripper_link", "tool_gripper_spin_link", "tool0"):
        body_ids, _ = env._robot.find_bodies(body_name)
        if len(body_ids) != 1:
            log(f"[check] body {body_name}: not found")
            continue
        body_pose_w = env._robot.data.body_pose_w[0:1, body_ids[0]]
        body_pos_b, body_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            body_pose_w[:, 0:3],
            body_pose_w[:, 3:7],
        )
        log(
            f"[check] body {body_name} pos={body_pos_b[0].detach().cpu().numpy().tolist()} "
            f"quat_wxyz={body_quat_b[0].detach().cpu().numpy().tolist()}"
        )

    log(f"[check] label={args_cli.label_jsonl} record_index={args_cli.record_index}")
    log(f"[check] label_object={record.get('context', {}).get('selected_object_id')} label={record.get('label')}")
    log(f"[check] target_pos={env.target_pos_b[0].detach().cpu().numpy().tolist()}")
    log(f"[check] ee_pos={env.ee_pos_b[0].detach().cpu().numpy().tolist()}")
    log(f"[check] distance_to_env_target_m={env.distance[0].item():.6f}")
    log(f"[check] rot_to_env_target_rad={env.rot_error[0].item():.6f}")
    if planning_pose:
        log(f"[check] label_planning_pose_xyz={planning_pose.get('xyz')} rpy_rad={planning_pose.get('rpy_rad')}")
    if selected_grasp:
        log(f"[check] label_selected_grasp_xyz={selected_grasp.get('xyz')} rpy_rad={selected_grasp.get('rpy_rad')}")
    env.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        simulation_app.close()
