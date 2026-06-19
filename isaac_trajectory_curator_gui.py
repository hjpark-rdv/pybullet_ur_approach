#!/usr/bin/env python3
"""Small GUI for curation/replay of saved trajectory candidates in Isaac.

This is intentionally independent from ROS.  It reads JSONL trajectory records,
lets the user mark them as good/bad/unsure, and sends replay commands to a
running Isaac smoke process through the same command-file mechanism used for
live target switching.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from tkinter import ttk
from typing import Any


REPO_DIR = Path(__file__).resolve().parent
DEFAULT_COMMAND_FILE = Path("/tmp/isaac_ur5_b_pose_target.json")
DEFAULT_LABEL_PATH = REPO_DIR / "trajectory_dataset" / "isaac_curation_labels.jsonl"
DEFAULT_SELECTOR_MODEL_PATH = (
    REPO_DIR
    / "trajectory_dataset"
    / "curated_selector_runs"
    / "20260619_160959"
    / "normalized_mlp_selector"
    / "mlp_selector_model.pt"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    tmp_path.replace(path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _latest_capture_label_file() -> Path | None:
    capture_dir = REPO_DIR / "trajectory_dataset" / "capture_labels"
    files = sorted(capture_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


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


def _nested_get(payload: dict[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = payload
    for key in keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key, default)
    return value


def _float_text(value: Any, digits: int = 3, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "?"
    return f"{number:.{digits}f}{suffix}"


def _candidate(record: dict[str, Any]) -> dict[str, Any]:
    candidate = record.get("candidate")
    return candidate if isinstance(candidate, dict) else record


def _trajectory(record: dict[str, Any]) -> dict[str, Any] | None:
    candidate = _candidate(record)
    trajectory = candidate.get("trajectory")
    return trajectory if isinstance(trajectory, dict) else None


def _candidate_metrics(record: dict[str, Any]) -> dict[str, Any]:
    candidate = _candidate(record)
    metrics = candidate.get("trajectory_metrics")
    return metrics if isinstance(metrics, dict) else {}


def _selected_object_id(record: dict[str, Any]) -> str:
    value = _nested_get(record, "context", "perception_observation", "selected_tomato", "object_id")
    if value:
        return str(value)
    value = _nested_get(record, "context", "selected_object_id")
    return str(value) if value else "?"


class IsaacTrajectoryCuratorGui:
    def __init__(self, args: argparse.Namespace) -> None:
        self.command_file = Path(args.command_file).expanduser()
        self.label_path = Path(args.label_jsonl).expanduser()
        self.candidate_path = Path(args.candidate_jsonl).expanduser() if args.candidate_jsonl else _latest_capture_label_file()
        self.records: list[dict[str, Any]] = []
        self.labels_by_key: dict[str, dict[str, Any]] = {}
        self.selector_scores_by_key: dict[str, float] = {}
        self.selector_model_path = Path(args.selector_model).expanduser() if args.selector_model else DEFAULT_SELECTOR_MODEL_PATH
        self.isaac_process: subprocess.Popen[str] | None = None

        self.root = tk.Tk()
        self.root.title("Isaac Trajectory Curator")
        self.root.geometry("1520x850")

        self.status_var = tk.StringVar(value="Load candidates, start Isaac server, then replay and label.")
        self.path_var = tk.StringVar(value=str(self.candidate_path or ""))
        self.command_var = tk.StringVar(value=str(self.command_file))
        self.label_path_var = tk.StringVar(value=str(self.label_path))
        self.selector_model_var = tk.StringVar(value=str(self.selector_model_path))
        self.selector_threshold_var = tk.StringVar(value=f"{args.selector_threshold:.2f}")
        self.selector_top_k_var = tk.StringVar(value=str(args.selector_top_k))
        self.selector_uncertain_min_var = tk.StringVar(value=f"{args.selector_uncertain_min:.2f}")
        self.selector_uncertain_max_var = tk.StringVar(value=f"{args.selector_uncertain_max:.2f}")
        self.selector_filter_var = tk.BooleanVar(value=args.selector_filter)
        self.selector_sort_var = tk.BooleanVar(value=args.selector_sort)
        self.selector_per_object_top_k_var = tk.BooleanVar(value=args.selector_per_object_top_k)
        self.selector_uncertain_only_var = tk.BooleanVar(value=args.selector_uncertain_only)
        self.selector_unreviewed_only_var = tk.BooleanVar(value=args.selector_unreviewed_only)
        self.loop_var = tk.StringVar(value="1")
        self.hold_var = tk.StringVar(value="1.0")
        self.speed_var = tk.StringVar(value="1.0")
        self.checkpoint_var = tk.StringVar(
            value="/root/works/IsaacLab/logs/isaac_ur5_b_pose_autocycle_bc/20260618_225836/model_final.zip"
        )
        self.train_status_var = tk.StringVar(value="")

        self._build_ui()
        self._load_labels()
        if self.candidate_path:
            self._load_candidates(self.candidate_path)
        if args.selector_autoload and self.selector_model_path.exists() and self.records:
            try:
                self._score_candidates_with_selector()
            except Exception as exc:
                self._set_status(f"Selector autoload failed: {exc}")

    def _build_ui(self) -> None:
        root = self.root
        top = ttk.Frame(root, padding=8)
        top.pack(fill=tk.BOTH, expand=True)

        status_row = ttk.Frame(top)
        status_row.pack(fill=tk.X)
        ttk.Label(status_row, textvariable=self.status_var, anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)

        path_frame = ttk.LabelFrame(top, text="Files / Isaac command", padding=6)
        path_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(path_frame, text="Candidates").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(path_frame, textvariable=self.path_var).grid(row=0, column=1, sticky=tk.EW, padx=4)
        ttk.Button(path_frame, text="Browse", command=self._browse_candidates).grid(row=0, column=2, padx=2)
        ttk.Button(path_frame, text="Load", command=self._ui_load_candidates).grid(row=0, column=3, padx=2)
        ttk.Label(path_frame, text="Labels").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(path_frame, textvariable=self.label_path_var).grid(row=1, column=1, sticky=tk.EW, padx=4)
        ttk.Label(path_frame, text="Command").grid(row=2, column=0, sticky=tk.W)
        ttk.Entry(path_frame, textvariable=self.command_var).grid(row=2, column=1, sticky=tk.EW, padx=4)
        path_frame.columnconfigure(1, weight=1)

        selector_frame = ttk.LabelFrame(top, text="MLP trajectory selector", padding=6)
        selector_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(selector_frame, text="Model").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(selector_frame, textvariable=self.selector_model_var).grid(row=0, column=1, sticky=tk.EW, padx=4)
        ttk.Button(selector_frame, text="Browse", command=self._browse_selector_model).grid(row=0, column=2, padx=2)
        ttk.Button(selector_frame, text="Load / Score", command=self._ui_score_candidates_with_selector).grid(row=0, column=3, padx=2)
        ttk.Checkbutton(selector_frame, text="sort by prob", variable=self.selector_sort_var, command=self._populate_tree).grid(
            row=1, column=0, sticky=tk.W, pady=(4, 0)
        )
        ttk.Checkbutton(selector_frame, text="show prob >=", variable=self.selector_filter_var, command=self._populate_tree).grid(
            row=1, column=1, sticky=tk.W, pady=(4, 0)
        )
        ttk.Entry(selector_frame, width=6, textvariable=self.selector_threshold_var).grid(row=1, column=1, sticky=tk.W, padx=(118, 4), pady=(4, 0))
        ttk.Checkbutton(selector_frame, text="per-object top", variable=self.selector_per_object_top_k_var, command=self._populate_tree).grid(
            row=1, column=2, sticky=tk.W, padx=2, pady=(4, 0)
        )
        ttk.Entry(selector_frame, width=4, textvariable=self.selector_top_k_var).grid(row=1, column=2, sticky=tk.W, padx=(112, 2), pady=(4, 0))
        ttk.Checkbutton(selector_frame, text="unreviewed only", variable=self.selector_unreviewed_only_var, command=self._populate_tree).grid(
            row=1, column=3, sticky=tk.W, padx=2, pady=(4, 0)
        )
        ttk.Checkbutton(selector_frame, text="uncertain", variable=self.selector_uncertain_only_var, command=self._populate_tree).grid(
            row=2, column=0, sticky=tk.W, pady=(4, 0)
        )
        ttk.Label(selector_frame, text="min").grid(row=2, column=1, sticky=tk.W, pady=(4, 0))
        ttk.Entry(selector_frame, width=6, textvariable=self.selector_uncertain_min_var).grid(row=2, column=1, sticky=tk.W, padx=(28, 4), pady=(4, 0))
        ttk.Label(selector_frame, text="max").grid(row=2, column=1, sticky=tk.W, padx=(90, 4), pady=(4, 0))
        ttk.Entry(selector_frame, width=6, textvariable=self.selector_uncertain_max_var).grid(row=2, column=1, sticky=tk.W, padx=(122, 4), pady=(4, 0))
        ttk.Button(selector_frame, text="Apply View", command=self._populate_tree).grid(row=2, column=2, sticky=tk.W, padx=2, pady=(4, 0))
        ttk.Button(selector_frame, text="Clear Scores", command=self._clear_selector_scores).grid(row=2, column=3, sticky=tk.W, padx=2, pady=(4, 0))
        selector_frame.columnconfigure(1, weight=1)

        control_frame = ttk.LabelFrame(top, text="Isaac replay / label", padding=6)
        control_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(control_frame, text="Start Isaac Replay Server", command=self._start_isaac_server).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Replay Selected", command=self._replay_selected).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Good", command=lambda: self._mark_selected("good")).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Bad", command=lambda: self._mark_selected("bad")).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Unsure", command=lambda: self._mark_selected("unsure")).pack(side=tk.LEFT, padx=2)
        ttk.Button(control_frame, text="Save Labels", command=self._save_labels).pack(side=tk.LEFT, padx=2)
        for label, var, width in (("loops", self.loop_var, 4), ("hold", self.hold_var, 5), ("speed", self.speed_var, 5)):
            ttk.Label(control_frame, text=label).pack(side=tk.LEFT, padx=(12, 2))
            ttk.Entry(control_frame, width=width, textvariable=var).pack(side=tk.LEFT)

        train_frame = ttk.LabelFrame(top, text="Training / evaluation hooks", padding=6)
        train_frame.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(train_frame, text="Checkpoint").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(train_frame, width=82, textvariable=self.checkpoint_var).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        ttk.Button(train_frame, text="Train All8 BC/PPO Script", command=self._run_train_all8).pack(side=tk.LEFT, padx=2)
        ttk.Button(train_frame, text="Eval All8 Headless", command=self._run_eval_all8).pack(side=tk.LEFT, padx=2)
        ttk.Label(train_frame, textvariable=self.train_status_var).pack(side=tk.LEFT, padx=8)

        middle = ttk.PanedWindow(top, orient=tk.HORIZONTAL)
        middle.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        left = ttk.Frame(middle, padding=4)
        right = ttk.Frame(middle, padding=4)
        middle.add(left, weight=4)
        middle.add(right, weight=2)

        columns = ("label", "object", "prob", "score", "duration", "joint_path", "points", "spin", "id")
        self.tree = ttk.Treeview(left, columns=columns, show="headings", selectmode="browse")
        for column, title, width in (
            ("label", "Label", 72),
            ("object", "Object", 126),
            ("prob", "GoodProb", 76),
            ("score", "Score", 78),
            ("duration", "Duration", 82),
            ("joint_path", "JointPath", 86),
            ("points", "Pts", 48),
            ("spin", "Spin", 72),
            ("id", "ID", 300),
        ):
            self.tree.heading(column, text=title)
            self.tree.column(column, width=width, anchor=tk.CENTER if column != "id" else tk.W, stretch=column == "id")
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.tree.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self._show_selected_details())
        self.tree.bind("<Double-1>", lambda _event: self._replay_selected())

        ttk.Label(right, text="Selected candidate details").pack(anchor=tk.W)
        self.details = tk.Text(right, height=34)
        self.details.pack(fill=tk.BOTH, expand=True)

    def _load_labels(self) -> None:
        self.label_path = Path(self.label_path_var.get()).expanduser()
        self.labels_by_key = {}
        for record in _read_jsonl(self.label_path):
            key = str(record.get("candidate_key", ""))
            if key:
                self.labels_by_key[key] = record

    def _load_candidates(self, path: Path) -> None:
        self.candidate_path = path.expanduser()
        self.records = [record for record in _read_jsonl(self.candidate_path) if _trajectory(record) is not None]
        self.selector_scores_by_key = {}
        self.path_var.set(str(self.candidate_path))
        self._populate_tree()
        self._set_status(f"Loaded {len(self.records)} replayable candidate(s) from {self.candidate_path}")

    def _populate_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        indices = list(range(len(self.records)))
        threshold = self._selector_threshold()
        if self.selector_unreviewed_only_var.get():
            indices = [
                index
                for index in indices
                if _record_key(self.records[index]) not in self.labels_by_key
            ]
        if self.selector_filter_var.get():
            indices = [
                index
                for index in indices
                if self.selector_scores_by_key.get(_record_key(self.records[index]), -1.0) >= threshold
            ]
        if self.selector_uncertain_only_var.get():
            low, high = self._selector_uncertain_range()
            indices = [
                index
                for index in indices
                if low <= self.selector_scores_by_key.get(_record_key(self.records[index]), -1.0) <= high
            ]
        if self.selector_sort_var.get() and self.selector_scores_by_key:
            indices.sort(key=lambda index: self.selector_scores_by_key.get(_record_key(self.records[index]), -1.0), reverse=True)
        if self.selector_per_object_top_k_var.get() and self.selector_scores_by_key:
            indices = self._limit_indices_per_object(indices, self._selector_top_k())
        for index in indices:
            record = self.records[index]
            self.tree.insert("", tk.END, iid=str(index), values=self._row_values(record))
        if self.records:
            suffix = ""
            if self.selector_scores_by_key:
                suffix = f" | scored={len(self.selector_scores_by_key)} visible={len(indices)}"
            self._set_status(f"Loaded {len(self.records)} candidate(s){suffix}")

    def _row_values(self, record: dict[str, Any]) -> tuple[str, str, str, str, str, str, str, str, str]:
        key = _record_key(record)
        saved_label = self.labels_by_key.get(key, {}).get("label", record.get("label", ""))
        candidate = _candidate(record)
        trajectory = _trajectory(record) or {}
        metrics = _candidate_metrics(record)
        points = trajectory.get("points")
        return (
            str(saved_label or ""),
            _selected_object_id(record),
            self._selector_probability_text(record),
            _float_text(metrics.get("score", metrics.get("trajectory_score")), 3),
            _float_text(metrics.get("duration", metrics.get("trajectory_duration_sec")), 3, "s"),
            _float_text(metrics.get("joint_path_length", metrics.get("total_path_motion")), 3),
            str(len(points) if isinstance(points, list) else "?"),
            _float_text(candidate.get("gripper_spin_deg"), 1, "deg"),
            key,
        )

    def _selected_index(self) -> int | None:
        selection = self.tree.selection()
        if not selection:
            return None
        try:
            return int(selection[0])
        except ValueError:
            return None

    def _selected_record(self) -> dict[str, Any] | None:
        index = self._selected_index()
        if index is None or index < 0 or index >= len(self.records):
            return None
        return self.records[index]

    def _browse_candidates(self) -> None:
        initial = str((self.candidate_path or REPO_DIR / "trajectory_dataset" / "capture_labels").parent)
        filename = filedialog.askopenfilename(
            title="Open trajectory candidate JSONL",
            initialdir=initial,
            filetypes=(("JSONL files", "*.jsonl"), ("All files", "*")),
        )
        if filename:
            self.path_var.set(filename)

    def _browse_selector_model(self) -> None:
        filename = filedialog.askopenfilename(
            title="Open MLP selector model",
            initialdir=str(self.selector_model_path.parent),
            filetypes=(("PyTorch model", "*.pt"), ("All files", "*")),
        )
        if filename:
            self.selector_model_var.set(filename)

    def _ui_load_candidates(self) -> None:
        try:
            self._load_labels()
            self._load_candidates(Path(self.path_var.get()))
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            self._set_status(f"Load failed: {exc}")

    def _ui_score_candidates_with_selector(self) -> None:
        try:
            self._score_candidates_with_selector()
        except Exception as exc:
            messagebox.showerror("Selector failed", str(exc))
            self._set_status(f"Selector failed: {exc}")

    def _selector_threshold(self) -> float:
        try:
            value = float(self.selector_threshold_var.get())
        except ValueError:
            value = 0.90
        return max(0.0, min(1.0, value))

    def _selector_top_k(self) -> int:
        try:
            value = int(float(self.selector_top_k_var.get()))
        except ValueError:
            value = 3
        return max(1, min(999, value))

    def _selector_uncertain_range(self) -> tuple[float, float]:
        try:
            low = float(self.selector_uncertain_min_var.get())
        except ValueError:
            low = 0.40
        try:
            high = float(self.selector_uncertain_max_var.get())
        except ValueError:
            high = 0.80
        low = max(0.0, min(1.0, low))
        high = max(0.0, min(1.0, high))
        if low > high:
            low, high = high, low
        return low, high

    def _limit_indices_per_object(self, indices: list[int], top_k: int) -> list[int]:
        buckets: dict[str, list[int]] = {}
        for index in indices:
            buckets.setdefault(_selected_object_id(self.records[index]), []).append(index)
        selected: list[int] = []
        for object_id in sorted(buckets):
            bucket = buckets[object_id]
            bucket.sort(key=lambda index: self.selector_scores_by_key.get(_record_key(self.records[index]), -1.0), reverse=True)
            selected.extend(bucket[:top_k])
        if self.selector_sort_var.get():
            selected.sort(key=lambda index: self.selector_scores_by_key.get(_record_key(self.records[index]), -1.0), reverse=True)
        return selected

    def _selector_probability_text(self, record: dict[str, Any]) -> str:
        value = self.selector_scores_by_key.get(_record_key(record))
        if value is None:
            return ""
        return f"{value:.3f}"

    def _clear_selector_scores(self) -> None:
        self.selector_scores_by_key = {}
        self._populate_tree()
        self._set_status("Cleared selector scores.")

    def _score_candidates_with_selector(self) -> None:
        if not self.records:
            raise RuntimeError("Load candidate JSONL first.")
        model_path = Path(self.selector_model_var.get()).expanduser()
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        scores = self._predict_selector_probabilities(model_path, self.records)
        self.selector_scores_by_key = {
            _record_key(record): score
            for record, score in zip(self.records, scores)
        }
        self.selector_model_path = model_path
        self._populate_tree()
        top_score = max(scores) if scores else 0.0
        self._set_status(
            f"Scored {len(scores)} candidate(s) with {model_path.name}; top_good_prob={top_score:.3f}"
        )

    def _predict_selector_probabilities(self, model_path: Path, records: list[dict[str, Any]]) -> list[float]:
        try:
            import numpy as np
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise RuntimeError("PyTorch/numpy is required to use the MLP selector.") from exc

        src_dir = REPO_DIR / "ros2_ws" / "src" / "tomato_moveit_teach"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from tomato_moveit_teach.trajectory_dataset import FEATURE_NAMES, extract_features

        try:
            payload = torch.load(model_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(model_path, map_location="cpu")
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError(f"{model_path} is not a supported MLP selector model.")

        input_dim = int(payload.get("input_dim", len(FEATURE_NAMES)))
        hidden_dims = tuple(int(value) for value in payload.get("hidden_dims", (64, 32)))
        dropout = float(payload.get("dropout", 0.0))
        class SelectorMlp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                layers: list[nn.Module] = []
                previous = input_dim
                for hidden in hidden_dims:
                    layers.append(nn.Linear(previous, hidden))
                    layers.append(nn.ReLU())
                    if dropout > 0.0:
                        layers.append(nn.Dropout(dropout))
                    previous = hidden
                layers.append(nn.Linear(previous, 1))
                self.net = nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x).squeeze(-1)

        model = SelectorMlp()
        model.load_state_dict(payload["state_dict"])
        model.eval()

        features = []
        for record in records:
            vector = extract_features(record)
            if len(vector) != input_dim:
                raise ValueError(f"Feature length mismatch: {len(vector)} != {input_dim}")
            features.append(vector)
        mean = np.asarray(payload.get("mean"), dtype=np.float32)
        std = np.asarray(payload.get("std"), dtype=np.float32)
        if mean.shape != (input_dim,) or std.shape != (input_dim,):
            raise ValueError("Model mean/std shape does not match input_dim.")
        std = np.where(std < 1e-6, 1.0, std)
        x = torch.as_tensor((np.asarray(features, dtype=np.float32) - mean) / std, dtype=torch.float32)
        with torch.no_grad():
            probabilities = torch.sigmoid(model(x)).cpu().numpy()
        return [float(value) for value in probabilities]

    def _show_selected_details(self) -> None:
        record = self._selected_record()
        self.details.delete("1.0", tk.END)
        if record is None:
            return
        key = _record_key(record)
        label_record = self.labels_by_key.get(key)
        summary = {
            "candidate_key": key,
            "saved_label": label_record.get("label") if isinstance(label_record, dict) else None,
            "selected_object_id": _selected_object_id(record),
            "candidate_id": record.get("candidate_id"),
            "sample_id": record.get("sample_id"),
            "selector_good_probability": self.selector_scores_by_key.get(key),
            "metrics": _candidate_metrics(record),
            "planning_pose": _candidate(record).get("planning_pose"),
            "start_state": _candidate(record).get("start_state"),
            "perception": _nested_get(record, "context", "perception_observation"),
        }
        self.details.insert(tk.END, json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))

    def _replay_selected(self) -> None:
        record = self._selected_record()
        if record is None:
            messagebox.showwarning("No candidate", "Select a candidate first.")
            return
        try:
            command_path = Path(self.command_var.get()).expanduser()
            self.command_file = command_path
            command = {
                "mode": "replay_trajectory",
                "sample_id": record.get("sample_id"),
                "candidate_id": record.get("candidate_id"),
                "candidate_key": _record_key(record),
                "selected_object_id": _selected_object_id(record),
                "candidate": _candidate(record),
                "loop_count": int(float(self.loop_var.get())),
                "hold_seconds": float(self.hold_var.get()),
                "replay_speed": float(self.speed_var.get()),
            }
            _write_json_atomic(command_path, command)
            self._set_status(f"Replay command written for {_record_key(record)} -> {command_path}")
        except Exception as exc:
            messagebox.showerror("Replay failed", str(exc))
            self._set_status(f"Replay failed: {exc}")

    def _mark_selected(self, label: str) -> None:
        record = self._selected_record()
        index = self._selected_index()
        if record is None or index is None:
            messagebox.showwarning("No candidate", "Select a candidate first.")
            return
        key = _record_key(record)
        self.labels_by_key[key] = {
            "schema": "isaac_trajectory_curation_label.v1",
            "stamp_unix": time.time(),
            "candidate_key": key,
            "label": label,
            "source_jsonl": str(self.candidate_path),
            "sample_id": record.get("sample_id"),
            "candidate_id": record.get("candidate_id"),
            "selected_object_id": _selected_object_id(record),
            "selector_good_probability": self.selector_scores_by_key.get(key),
            "selector_model": str(self.selector_model_path) if self.selector_scores_by_key else "",
            "metrics": _candidate_metrics(record),
        }
        self.tree.item(str(index), values=self._row_values(record))
        self._show_selected_details()
        self._set_status(f"Marked {key} as {label}. Press Save Labels to persist.")

    def _save_labels(self) -> None:
        try:
            self.label_path = Path(self.label_path_var.get()).expanduser()
            _write_jsonl(self.label_path, list(self.labels_by_key.values()))
            self._set_status(f"Saved {len(self.labels_by_key)} label(s) to {self.label_path}")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            self._set_status(f"Save failed: {exc}")

    def _start_isaac_server(self) -> None:
        if self.isaac_process is not None and self.isaac_process.poll() is None:
            self._set_status("Isaac replay server is already running from this GUI.")
            return
        command_path = Path(self.command_var.get()).expanduser()
        self.command_file = command_path
        command = [
            str(REPO_DIR / "run_isaac_ur5_b_pose_rl_smoke_quiet.sh"),
            "--num-envs",
            "1",
            "--steps",
            "240",
            "--policy",
            "zero",
            "--control-mode",
            "joint_delta",
            "--target-command-file",
            str(command_path),
            "--clear-target-command-file",
            "--no-reset-on-success",
            "--no-reset-on-collision",
            "--print-final-state",
        ]
        env = os.environ.copy()
        env.setdefault("DISPLAY", ":0")
        self.isaac_process = subprocess.Popen(command, cwd=str(REPO_DIR), env=env, text=True)
        self._set_status(f"Started Isaac replay server pid={self.isaac_process.pid}. Wait until it says interactive target mode ready.")

    def _run_train_all8(self) -> None:
        env = os.environ.copy()
        env.setdefault("TIMESTEPS", "0")
        env.setdefault("BC_EPOCHS", "100")
        env.setdefault("BC_COLLECT_STEPS", "1100")
        self._spawn_background("train", [str(REPO_DIR / "train_isaac_ur5_b_pose_all8.sh")], env=env)

    def _run_eval_all8(self) -> None:
        checkpoint = self.checkpoint_var.get().strip()
        if not checkpoint:
            messagebox.showwarning("Missing checkpoint", "Set checkpoint path first.")
            return
        self._spawn_background("eval", [str(REPO_DIR / "eval_isaac_ur5_b_pose_all8.sh"), checkpoint, "0"])

    def _spawn_background(self, name: str, command: list[str], env: dict[str, str] | None = None) -> None:
        log_dir = REPO_DIR / "condition_results" / "isaac_curator_jobs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{name}_{int(time.time())}.log"
        with log_path.open("w", encoding="utf-8") as stream:
            subprocess.Popen(command, cwd=str(REPO_DIR), env=env, stdout=stream, stderr=subprocess.STDOUT, text=True)
        self.train_status_var.set(f"{name} running: {log_path}")
        self._set_status(f"Started {name}; log={log_path}")

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)
        self.root.update_idletasks()

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-jsonl", type=Path, default=None)
    parser.add_argument("--label-jsonl", type=Path, default=DEFAULT_LABEL_PATH)
    parser.add_argument("--command-file", type=Path, default=DEFAULT_COMMAND_FILE)
    parser.add_argument("--selector-model", type=Path, default=DEFAULT_SELECTOR_MODEL_PATH)
    parser.add_argument("--selector-threshold", type=float, default=0.90)
    parser.add_argument("--selector-top-k", type=int, default=3)
    parser.add_argument("--selector-uncertain-min", type=float, default=0.40)
    parser.add_argument("--selector-uncertain-max", type=float, default=0.80)
    parser.add_argument("--selector-filter", action="store_true")
    parser.add_argument("--selector-per-object-top-k", action="store_true")
    parser.add_argument("--selector-uncertain-only", action="store_true")
    parser.add_argument("--selector-unreviewed-only", action="store_true")
    parser.add_argument("--no-selector-sort", dest="selector_sort", action="store_false")
    parser.add_argument("--selector-autoload", action="store_true")
    parser.set_defaults(selector_sort=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gui = IsaacTrajectoryCuratorGui(args)
    gui.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
