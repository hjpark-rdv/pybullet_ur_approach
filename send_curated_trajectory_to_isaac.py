#!/usr/bin/env python3
"""Send a curated trajectory replay command to a running Isaac smoke server."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


REPO_DIR = Path(__file__).resolve().parent
DEFAULT_COMMAND_FILE = Path("/tmp/isaac_ur5_b_pose_target.json")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _selected_object_id(record: dict[str, Any]) -> str:
    if record.get("library_object_id"):
        return str(record["library_object_id"])
    try:
        value = record["context"]["perception_observation"]["selected_tomato"]["object_id"]
        if value:
            return str(value)
    except (KeyError, TypeError):
        pass
    return str(record.get("selected_object_id") or "?")


def _candidate(record: dict[str, Any]) -> dict[str, Any]:
    candidate = record.get("candidate")
    if not isinstance(candidate, dict):
        raise ValueError("Selected record does not contain candidate.")
    return candidate


def _find_record(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    filtered = records
    if args.object_id:
        filtered = [record for record in filtered if _selected_object_id(record) == args.object_id]
    if args.sample_id:
        filtered = [record for record in filtered if str(record.get("sample_id")) == args.sample_id]
    if not filtered:
        raise SystemExit(f"No curated trajectory matched object_id={args.object_id!r} sample_id={args.sample_id!r}")
    filtered.sort(key=lambda item: -float(item.get("library_score") or 0.0))
    index = max(0, int(args.rank) - 1)
    if index >= len(filtered):
        raise SystemExit(f"Rank {args.rank} is out of range for {len(filtered)} matched trajectory(s).")
    return filtered[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--object-id", default="")
    parser.add_argument("--sample-id", default="")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--command-file", type=Path, default=DEFAULT_COMMAND_FILE)
    parser.add_argument("--loop-count", type=int, default=1)
    parser.add_argument("--hold-seconds", type=float, default=0.5)
    parser.add_argument("--replay-speed", type=float, default=2.0)
    parser.add_argument("--max-substeps-per-point", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = _read_jsonl(args.library.expanduser())
    record = _find_record(records, args)
    command = {
        "mode": "replay_trajectory",
        "sample_id": record.get("sample_id"),
        "candidate_id": record.get("candidate_id"),
        "candidate_key": record.get("curation", {}).get("candidate_key") or record.get("sample_id"),
        "selected_object_id": _selected_object_id(record),
        "library_score": record.get("library_score"),
        "candidate": _candidate(record),
        "loop_count": max(1, int(args.loop_count)),
        "hold_seconds": max(0.0, float(args.hold_seconds)),
        "replay_speed": max(1.0e-6, float(args.replay_speed)),
        "max_substeps_per_point": max(1, int(args.max_substeps_per_point)),
    }
    _write_json_atomic(args.command_file.expanduser(), command)
    print(
        "[send_curated_trajectory_to_isaac] "
        f"object={command['selected_object_id']} sample={command['sample_id']} "
        f"score={float(command.get('library_score') or 0.0):.3f} "
        f"speed={command['replay_speed']} command_file={args.command_file.expanduser()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
