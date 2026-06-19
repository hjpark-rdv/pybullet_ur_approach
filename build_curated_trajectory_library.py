#!/usr/bin/env python3
"""Build an executable trajectory library from Isaac curation labels."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_DIR = Path(__file__).resolve().parent
DEFAULT_LABELS = REPO_DIR / "trajectory_dataset" / "isaac_curation_labels.jsonl"
DEFAULT_OUTPUT_DIR = REPO_DIR / "trajectory_dataset" / "curated_execution_library"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _record_key(record: dict[str, Any]) -> str:
    for key in ("sample_id", "candidate_id", "planning_request_id"):
        value = record.get(key)
        if value:
            return str(value)
    candidate = record.get("candidate")
    if isinstance(candidate, dict):
        trajectory = candidate.get("trajectory")
        if isinstance(trajectory, dict):
            points = trajectory.get("points")
            if isinstance(points, list):
                return f"anonymous_{len(points)}_{hash(json.dumps(candidate, sort_keys=True, default=str))}"
    return f"anonymous_{hash(json.dumps(record, sort_keys=True, default=str))}"


def _selected_object_id(record: dict[str, Any]) -> str:
    try:
        value = record["context"]["perception_observation"]["selected_tomato"]["object_id"]
        if value:
            return str(value)
    except (KeyError, TypeError):
        pass
    try:
        value = record["context"]["selected_object_id"]
        if value:
            return str(value)
    except (KeyError, TypeError):
        pass
    return str(record.get("selected_object_id") or record.get("object_id") or "?")


def _candidate_metrics(record: dict[str, Any]) -> dict[str, Any]:
    candidate = record.get("candidate")
    if not isinstance(candidate, dict):
        return {}
    metrics = candidate.get("trajectory_metrics")
    return metrics if isinstance(metrics, dict) else {}


def _duration(record: dict[str, Any]) -> float:
    metrics = _candidate_metrics(record)
    for key in ("duration", "trajectory_duration_sec"):
        try:
            return float(metrics[key])
        except (KeyError, TypeError, ValueError):
            pass
    trajectory = record.get("candidate", {}).get("trajectory", {})
    points = trajectory.get("points", []) if isinstance(trajectory, dict) else []
    if points:
        try:
            return float(points[-1].get("t", 0.0))
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _load_candidate_cache(source_paths: set[Path]) -> dict[tuple[Path, str], dict[str, Any]]:
    cache: dict[tuple[Path, str], dict[str, Any]] = {}
    for path in sorted(source_paths):
        for record in _read_jsonl(path):
            cache[(path, _record_key(record))] = record
    return cache


def build_library(args: argparse.Namespace) -> dict[str, Any]:
    labels = _read_jsonl(args.labels)
    accepted_labels = [
        label
        for label in labels
        if str(label.get("label", "")).strip().lower() in set(args.accept_labels)
    ]
    source_paths = {
        Path(label["source_jsonl"]).expanduser()
        for label in accepted_labels
        if label.get("source_jsonl")
    }
    cache = _load_candidate_cache(source_paths)

    library: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for label in accepted_labels:
        source = Path(label.get("source_jsonl", "")).expanduser()
        key = str(label.get("candidate_key") or label.get("sample_id") or "")
        candidate = cache.get((source, key))
        if candidate is None:
            missing.append({"candidate_key": key, "source_jsonl": str(source)})
            continue
        record = json.loads(json.dumps(candidate))
        object_id = _selected_object_id(record)
        curation = {
            "label": label.get("label"),
            "candidate_key": key,
            "source_jsonl": str(source),
            "selector_good_probability": label.get("selector_good_probability"),
            "selector_model": label.get("selector_model"),
            "curated_stamp_unix": label.get("stamp_unix"),
        }
        record["curation"] = curation
        record["library_object_id"] = object_id
        record["library_score"] = float(label.get("selector_good_probability") or 0.0)
        record["library_duration_sec"] = _duration(record)
        library.append(record)

    library.sort(key=lambda item: (item["library_object_id"], -float(item["library_score"]), item.get("sample_id", "")))

    by_object: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in library:
        by_object[record["library_object_id"]].append(record)
    top_per_object: list[dict[str, Any]] = []
    for object_id in sorted(by_object):
        records = sorted(by_object[object_id], key=lambda item: -float(item["library_score"]))
        top_per_object.extend(records[: max(1, int(args.top_k_per_object))])

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    all_path = output_dir / "good_trajectories.jsonl"
    top_path = output_dir / f"top{args.top_k_per_object}_per_object.jsonl"
    summary_path = output_dir / "summary.json"
    _write_jsonl(all_path, library)
    _write_jsonl(top_path, top_per_object)

    summary = {
        "schema": "isaac_curated_trajectory_library.v1",
        "created_unix": time.time(),
        "labels": str(args.labels),
        "accepted_labels": list(args.accept_labels),
        "source_files": [str(path) for path in sorted(source_paths)],
        "output_dir": str(output_dir),
        "all_trajectories": str(all_path),
        "top_per_object": str(top_path),
        "count": len(library),
        "top_per_object_count": len(top_per_object),
        "missing_count": len(missing),
        "missing": missing,
        "objects": {
            object_id: {
                "count": len(records),
                "top_score": max(float(record["library_score"]) for record in records),
                "top_sample_id": sorted(records, key=lambda item: -float(item["library_score"]))[0].get("sample_id"),
            }
            for object_id, records in sorted(by_object.items())
        },
    }
    _write_json(summary_path, summary)
    return summary


def parse_args() -> argparse.Namespace:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / stamp)
    parser.add_argument("--accept-labels", nargs="+", default=["good"])
    parser.add_argument("--top-k-per-object", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_library(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
