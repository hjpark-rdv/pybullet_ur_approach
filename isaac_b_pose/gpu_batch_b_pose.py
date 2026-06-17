#!/usr/bin/env python3
"""GPU-batched random stem rotation and B-pose evaluation.

This intentionally avoids MoveIt.  It is the fast, vectorized front half of the
future Isaac Lab task: many random vine rotations are generated on the GPU, then
the B pose for all 8 tomatoes is computed in parallel.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from b_pose_geometry import FINGERTIP_Z, GRASP_Z, TomatoVineGeometry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pregrasp-distance", type=float, default=0.10)
    parser.add_argument("--approach-sign", type=float, default=1.0)
    parser.add_argument("--gripper-x-sign", type=float, default=-1.0)
    parser.add_argument("--min-spin-deg", type=float, default=-180.0)
    parser.add_argument("--max-spin-deg", type=float, default=180.0)
    parser.add_argument(
        "--per-tomato-spin",
        action="store_true",
        help="Use independent main-vine spin angles per tomato instead of one angle per stem/env.",
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--output-dir", type=Path, default=Path("condition_results"))
    parser.add_argument("--write-sample-count", type=int, default=32)
    return parser.parse_args()


def rodrigues(axis: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Return rotation matrices for a fixed 3D axis and batched angles."""
    axis = axis / axis.norm()
    kx = torch.tensor(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=angles.dtype,
        device=angles.device,
    )
    eye = torch.eye(3, dtype=angles.dtype, device=angles.device)
    c = torch.cos(angles)[..., None, None]
    s = torch.sin(angles)[..., None, None]
    outer = torch.outer(axis, axis)
    return c * eye + s * kx + (1.0 - c) * outer


def build_base_tensors(device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    scene = TomatoVineGeometry(tomato_z_spin_deg=0.0)
    entries = scene.tomato_entries()
    positions = torch.tensor(np.array([entry.position for entry in entries]), dtype=dtype, device=device)
    tomato_x = torch.tensor(np.array([entry.tomato_x for entry in entries]), dtype=dtype, device=device)
    tomato_y = torch.tensor(np.array([entry.tomato_y for entry in entries]), dtype=dtype, device=device)
    tomato_z = torch.tensor(np.array([entry.tomato_z for entry in entries]), dtype=dtype, device=device)
    main_start = torch.tensor(scene.main_start, dtype=dtype, device=device)
    main_axis = torch.tensor(scene.main_vine_axis(), dtype=dtype, device=device)
    return {
        "positions": positions,
        "tomato_x": tomato_x,
        "tomato_y": tomato_y,
        "tomato_z": tomato_z,
        "main_start": main_start,
        "main_axis": main_axis,
    }


def evaluate_batch(args: argparse.Namespace) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    base = build_base_tensors(device, dtype)

    spin_shape = (args.num_envs, 8) if args.per_tomato_spin else (args.num_envs, 1)
    spin_deg = torch.empty(spin_shape, dtype=dtype, device=device).uniform_(
        float(args.min_spin_deg),
        float(args.max_spin_deg),
        generator=generator,
    )
    if not args.per_tomato_spin:
        spin_deg = spin_deg.expand(-1, 8)
    spin_rad = torch.deg2rad(spin_deg)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    rotations = rodrigues(base["main_axis"], spin_rad)
    rel_pos = base["positions"][None, :, :] - base["main_start"]
    positions = base["main_start"] + torch.einsum("ntij,tj->nti", rotations, rel_pos[0])
    tomato_y = torch.einsum("ntij,tj->nti", rotations, base["tomato_y"])
    tomato_z = torch.einsum("ntij,tj->nti", rotations, base["tomato_z"])

    gripper_x = float(args.gripper_x_sign) * tomato_z
    gripper_x = gripper_x / gripper_x.norm(dim=-1, keepdim=True)
    gripper_z = float(args.approach_sign) * tomato_y
    gripper_z = gripper_z / gripper_z.norm(dim=-1, keepdim=True)
    gripper_y = torch.linalg.cross(gripper_z, gripper_x, dim=-1)
    gripper_y = gripper_y / gripper_y.norm(dim=-1, keepdim=True)
    gripper_z = torch.linalg.cross(gripper_x, gripper_y, dim=-1)
    gripper_z = gripper_z / gripper_z.norm(dim=-1, keepdim=True)

    c_positions = positions - gripper_z * float(FINGERTIP_Z - GRASP_Z)
    b_positions = c_positions - gripper_z * float(args.pregrasp_distance)

    rod_dot = (gripper_x * (float(args.gripper_x_sign) * tomato_z)).sum(dim=-1).clamp(-1.0, 1.0)
    y_dot = (gripper_z * (float(args.approach_sign) * tomato_y)).sum(dim=-1).clamp(-1.0, 1.0)
    bc_axis = c_positions - b_positions
    bc_axis = bc_axis / bc_axis.norm(dim=-1, keepdim=True)
    bc_dot = (bc_axis * gripper_z).sum(dim=-1).clamp(-1.0, 1.0)
    rod_err_deg = torch.rad2deg(torch.acos(rod_dot))
    y_err_deg = torch.rad2deg(torch.acos(y_dot))
    bc_err_deg = torch.rad2deg(torch.acos(bc_dot))
    distance = (c_positions - b_positions).norm(dim=-1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    total_cases = int(args.num_envs * 8)
    summary = {
        "num_envs": int(args.num_envs),
        "total_tomato_cases": total_cases,
        "device": str(device),
        "elapsed_sec": elapsed,
        "cases_per_sec": total_cases / elapsed if elapsed > 0.0 else None,
        "seed": int(args.seed),
        "per_tomato_spin": bool(args.per_tomato_spin),
        "max_rod_z_error_deg": float(rod_err_deg.max().item()),
        "max_gripper_y_error_deg": float(y_err_deg.max().item()),
        "max_b_to_c_axis_error_deg": float(bc_err_deg.max().item()),
        "max_distance_delta_m": float((distance - float(args.pregrasp_distance)).abs().max().item()),
    }
    tensors = {
        "spin_deg": spin_deg,
        "positions": positions,
        "b_positions": b_positions,
        "c_positions": c_positions,
        "rod_err_deg": rod_err_deg,
        "y_err_deg": y_err_deg,
        "bc_err_deg": bc_err_deg,
    }
    return summary, tensors


def write_outputs(args: argparse.Namespace, summary: dict[str, object], tensors: dict[str, torch.Tensor]) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = args.output_dir / f"{stamp}_isaac_gpu_b_pose_batch.json"
    sample_count = max(0, min(int(args.write_sample_count), int(args.num_envs)))
    samples = []
    spin_deg = tensors["spin_deg"].detach().cpu()
    b_positions = tensors["b_positions"].detach().cpu()
    c_positions = tensors["c_positions"].detach().cpu()
    for env_id in range(sample_count):
        for tomato_index in range(8):
            samples.append(
                {
                    "env_id": env_id,
                    "tomato_index": tomato_index,
                    "main_vine_spin_deg": float(spin_deg[env_id, tomato_index].item()),
                    "b_position": [float(x) for x in b_positions[env_id, tomato_index].tolist()],
                    "c_position": [float(x) for x in c_positions[env_id, tomato_index].tolist()],
                }
            )
    payload = {"summary": summary, "samples": samples}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def main() -> int:
    args = parse_args()
    summary, tensors = evaluate_batch(args)
    path = write_outputs(args, summary, tensors)
    print(json.dumps(summary, indent=2))
    print(f"wrote={path}")
    failed = (
        summary["max_rod_z_error_deg"] > 1.0e-3
        or summary["max_gripper_y_error_deg"] > 1.0e-3
        or summary["max_b_to_c_axis_error_deg"] > 1.0e-3
        or summary["max_distance_delta_m"] > 1.0e-6
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
