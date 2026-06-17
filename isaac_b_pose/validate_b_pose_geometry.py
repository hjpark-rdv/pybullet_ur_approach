#!/usr/bin/env python3
"""Validate B-pose geometry before Isaac or MoveIt is involved."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from b_pose_geometry import TomatoVineGeometry, b_pose_for_entry, b_pose_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angles-deg", type=float, nargs="*", default=[0.0, 10.0, 20.0, 30.0, 90.0, -90.0, 180.0])
    parser.add_argument("--pregrasp-distance", type=float, default=0.10)
    parser.add_argument("--approach-sign", type=float, default=1.0)
    parser.add_argument("--gripper-x-sign", type=float, default=-1.0)
    parser.add_argument("--randomize-individual-stem-spin", action="store_true")
    parser.add_argument("--random-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--individual-min-deg", type=float, default=0.0)
    parser.add_argument("--individual-max-deg", type=float, default=360.0)
    parser.add_argument("--angle-tolerance-deg", type=float, default=1.0e-6)
    parser.add_argument("--distance-tolerance-m", type=float, default=1.0e-9)
    parser.add_argument("--output-dir", type=Path, default=Path("condition_results"))
    return parser.parse_args()


def validate_case(
    *,
    main_spin_deg: float,
    pregrasp_distance: float,
    approach_sign: float,
    gripper_x_sign: float,
    randomize_individual_stem_spin: bool,
    random_seed: int,
    individual_min_deg: float,
    individual_max_deg: float,
) -> list[dict[str, object]]:
    scene = TomatoVineGeometry(
        tomato_z_spin_deg=main_spin_deg,
        randomize_individual_stem_spin=randomize_individual_stem_spin,
        individual_stem_spin_seed=random_seed,
        individual_stem_spin_min_deg=individual_min_deg,
        individual_stem_spin_max_deg=individual_max_deg,
    )
    records: list[dict[str, object]] = []
    for entry in scene.tomato_entries():
        b_pose = b_pose_for_entry(
            entry,
            pregrasp_distance=pregrasp_distance,
            approach_sign=approach_sign,
            gripper_x_sign=gripper_x_sign,
        )
        metrics = b_pose_metrics(entry, b_pose)
        records.append(
            {
                "main_spin_deg": main_spin_deg,
                "random_seed": random_seed,
                "tomato_index": entry.index,
                "side": entry.side,
                "target": entry.target,
                "main_vine_spin_deg": entry.main_vine_spin_deg,
                "tomato_z_spin_deg": entry.z_spin_deg,
                "tomato_position": entry.position.tolist(),
                "b_position": b_pose.b_position.tolist(),
                "c_position": b_pose.c_position.tolist(),
                "b_quaternion_xyzw": list(b_pose.b_quaternion_xyzw),
                "c_quaternion_xyzw": list(b_pose.c_quaternion_xyzw),
                **metrics,
            }
        )
    return records


def write_outputs(records: list[dict[str, object]], output_dir: Path) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    json_path = output_dir / f"{stamp}_isaac_b_pose_validation.json"
    csv_path = output_dir / f"{stamp}_isaac_b_pose_validation.csv"
    txt_path = output_dir / f"{stamp}_isaac_b_pose_validation.log"

    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    fieldnames = [
        "main_spin_deg",
        "random_seed",
        "tomato_index",
        "side",
        "target",
        "main_vine_spin_deg",
        "tomato_z_spin_deg",
        "rod_tomato_z_parallel_angle_deg",
        "gripper_tomato_y_parallel_angle_deg",
        "b_to_c_axis_angle_deg",
        "b_to_c_distance_m",
        "b_c_orientation_error_deg",
        "tomato_axes_orthogonality_error",
        "tomato_position",
        "b_position",
        "c_position",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    max_axis_err = max(float(r["rod_tomato_z_parallel_angle_deg"]) for r in records)
    max_y_err = max(float(r["gripper_tomato_y_parallel_angle_deg"]) for r in records)
    max_bc_err = max(float(r["b_to_c_axis_angle_deg"]) for r in records)
    max_distance_err = max(abs(float(r["b_to_c_distance_m"]) - float(records[0]["b_to_c_distance_m"])) for r in records)
    max_ortho_err = max(float(r["tomato_axes_orthogonality_error"]) for r in records)

    lines = [
        "Isaac B-pose geometry validation",
        f"records={len(records)}",
        f"max rod-vs-tomato-z angle error deg={max_axis_err:.12f}",
        f"max gripper-z-vs-tomato-y angle error deg={max_y_err:.12f}",
        f"max B-to-C axis angle error deg={max_bc_err:.12f}",
        f"max B-to-C distance consistency error m={max_distance_err:.12e}",
        f"max tomato axis orthogonality error={max_ortho_err:.12e}",
        "",
        "Notes:",
        "- B and C share the same orientation.",
        "- B is offset from C along the tomato-Y approach axis.",
        "- This validation does not import Isaac or MoveIt.",
    ]
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, txt_path


def main() -> int:
    args = parse_args()
    records: list[dict[str, object]] = []
    seed_cases = args.random_seeds or [0]
    for angle in args.angles_deg:
        for seed in seed_cases:
            records.extend(
                validate_case(
                    main_spin_deg=angle,
                    pregrasp_distance=args.pregrasp_distance,
                    approach_sign=args.approach_sign,
                    gripper_x_sign=args.gripper_x_sign,
                    randomize_individual_stem_spin=args.randomize_individual_stem_spin,
                    random_seed=seed,
                    individual_min_deg=args.individual_min_deg,
                    individual_max_deg=args.individual_max_deg,
                )
            )

    json_path, csv_path, txt_path = write_outputs(records, args.output_dir)

    max_axis_err = max(float(r["rod_tomato_z_parallel_angle_deg"]) for r in records)
    max_y_err = max(float(r["gripper_tomato_y_parallel_angle_deg"]) for r in records)
    max_bc_err = max(float(r["b_to_c_axis_angle_deg"]) for r in records)
    max_distance_delta = max(
        abs(float(r["b_to_c_distance_m"]) - args.pregrasp_distance)
        for r in records
    )
    failed = (
        max_axis_err > args.angle_tolerance_deg
        or max_y_err > args.angle_tolerance_deg
        or max_bc_err > args.angle_tolerance_deg
        or max_distance_delta > args.distance_tolerance_m
    )

    print(f"records={len(records)}")
    print(f"json={json_path}")
    print(f"csv={csv_path}")
    print(f"log={txt_path}")
    print(f"max_rod_z_error_deg={max_axis_err:.12f}")
    print(f"max_gripper_y_error_deg={max_y_err:.12f}")
    print(f"max_b_to_c_axis_error_deg={max_bc_err:.12f}")
    print(f"max_b_to_c_distance_delta_m={max_distance_delta:.12e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
