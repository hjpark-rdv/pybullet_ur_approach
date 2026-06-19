#!/usr/bin/env python3
"""Train and score a small MLP trajectory selector from curated labels.

The existing ROS package already owns the feature extraction contract.  This
script keeps the MLP experiment reproducible without changing the label files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


REPO_DIR = Path(__file__).resolve().parent
SRC_DIR = REPO_DIR / "ros2_ws" / "src" / "tomato_moveit_teach"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tomato_moveit_teach.trajectory_dataset import FEATURE_NAMES, extract_features, read_jsonl  # noqa: E402


def _selected_object_id(record: dict[str, Any]) -> str:
    context = record.get("context")
    if not isinstance(context, dict):
        context = {}
    perception = context.get("perception_observation")
    if not isinstance(perception, dict):
        perception = {}
    tomato = perception.get("selected_tomato")
    if isinstance(tomato, dict) and tomato.get("object_id"):
        return str(tomato["object_id"])
    return str(record.get("object_id") or "?")


def _label_to_float(record: dict[str, Any]) -> float | None:
    label = str(record.get("label", "")).strip().lower()
    if label == "good":
        return 1.0
    if label == "bad":
        return 0.0
    score = record.get("human_score")
    try:
        value = float(score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if value >= 0.75:
        return 1.0
    if value <= 0.25:
        return 0.0
    return None


def _load_xy(path: Path) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    rows: list[dict[str, Any]] = []
    features: list[list[float]] = []
    labels: list[float] = []
    for record in read_jsonl(path):
        label = _label_to_float(record)
        if label is None:
            continue
        vector = extract_features(record)
        if len(vector) != len(FEATURE_NAMES):
            raise ValueError(f"{path}: feature length mismatch {len(vector)} != {len(FEATURE_NAMES)}")
        rows.append(record)
        features.append(vector)
        labels.append(label)
    if not rows:
        raise ValueError(f"{path}: no good/bad labels found")
    return rows, np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.float32)


class SelectorMlp(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], dropout: float) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _metrics(probabilities: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.float32)
    positives = labels == 1.0
    negatives = labels == 0.0
    true_positive = int(np.sum((predictions == 1.0) & positives))
    true_negative = int(np.sum((predictions == 0.0) & negatives))
    false_positive = int(np.sum((predictions == 1.0) & negatives))
    false_negative = int(np.sum((predictions == 0.0) & positives))
    accuracy = float(np.mean(predictions == labels)) if len(labels) else 0.0
    true_positive_rate = true_positive / max(1, int(np.sum(positives)))
    true_negative_rate = true_negative / max(1, int(np.sum(negatives)))
    balanced_accuracy = 0.5 * (true_positive_rate + true_negative_rate)
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "positive_mean_prob": float(np.mean(probabilities[positives])) if np.any(positives) else 0.0,
        "negative_mean_prob": float(np.mean(probabilities[negatives])) if np.any(negatives) else 0.0,
    }


def _predict(
    model: SelectorMlp,
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    x = torch.as_tensor((features - mean) / std, dtype=torch.float32, device=device)
    with torch.no_grad():
        return torch.sigmoid(model(x)).detach().cpu().numpy()


def _write_predictions(
    output_jsonl: Path,
    output_csv: Path,
    rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> None:
    payloads: list[dict[str, Any]] = []
    for record, probability, label in zip(rows, probabilities, labels):
        candidate = record.get("candidate") if isinstance(record.get("candidate"), dict) else {}
        metrics = candidate.get("trajectory_metrics") if isinstance(candidate.get("trajectory_metrics"), dict) else {}
        payloads.append(
            {
                "sample_id": record.get("sample_id"),
                "candidate_id": record.get("candidate_id"),
                "planning_request_id": record.get("planning_request_id"),
                "object_id": _selected_object_id(record),
                "label": record.get("label"),
                "target": int(label),
                "predicted_good_probability": float(probability),
                "duration": metrics.get("duration", metrics.get("trajectory_duration_sec")),
                "joint_path": metrics.get("joint_path_length", metrics.get("total_path_motion")),
                "score": metrics.get("score"),
                "gripper_spin_deg": candidate.get("gripper_spin_deg"),
                "gripper_x_sign": candidate.get("gripper_x_sign"),
            }
        )
    payloads.sort(key=lambda item: float(item["predicted_good_probability"]), reverse=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as stream:
        for payload in payloads:
            stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = [
            "predicted_good_probability",
            "label",
            "object_id",
            "candidate_id",
            "sample_id",
            "duration",
            "joint_path",
            "score",
            "gripper_spin_deg",
            "gripper_x_sign",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for payload in payloads:
            writer.writerow({key: payload.get(key) for key in fieldnames})


def _threshold_precision(probabilities: np.ndarray, labels: np.ndarray, thresholds: list[float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        mask = probabilities >= threshold
        count = int(np.sum(mask))
        good = int(np.sum(labels[mask] == 1.0)) if count else 0
        rows.append(
            {
                "threshold": threshold,
                "count": count,
                "good": good,
                "precision": good / count if count else None,
            }
        )
    return rows


def train(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    train_rows, train_x, train_y = _load_xy(args.train_jsonl)
    test_rows, test_x, test_y = _load_xy(args.test_jsonl)
    all_rows, all_x, all_y = _load_xy(args.all_jsonl)

    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-6] = 1.0

    hidden_dims = tuple(int(item) for item in args.hidden.split(",") if item.strip())
    model = SelectorMlp(train_x.shape[1], hidden_dims, args.dropout).to(device)
    x_train = torch.as_tensor((train_x - mean) / std, dtype=torch.float32, device=device)
    y_train = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    positive = float(np.sum(train_y == 1.0))
    negative = float(np.sum(train_y == 0.0))
    pos_weight = torch.tensor([negative / max(1.0, positive)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_state: dict[str, torch.Tensor] | None = None
    best: dict[str, Any] | None = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            train_prob = _predict(model, train_x, mean, std, device)
            test_prob = _predict(model, test_x, mean, std, device)
            train_metrics = _metrics(train_prob, train_y, args.threshold)
            test_metrics = _metrics(test_prob, test_y, args.threshold)
            candidate = {
                "epoch": epoch,
                "loss": float(loss.detach().cpu()),
                "train_accuracy": train_metrics["accuracy"],
                **test_metrics,
            }
            if best is None or candidate["balanced_accuracy"] > best["balanced_accuracy"]:
                best = candidate
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    assert best is not None and best_state is not None
    model.load_state_dict(best_state)
    train_prob = _predict(model, train_x, mean, std, device)
    test_prob = _predict(model, test_x, mean, std, device)
    all_prob = _predict(model, all_x, mean, std, device)
    train_metrics = _metrics(train_prob, train_y, args.threshold)
    test_metrics = _metrics(test_prob, test_y, args.threshold)
    all_metrics = _metrics(all_prob, all_y, args.threshold)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "mlp_selector_model.pt"
    torch.save(
        {
            "schema": "tomato_trajectory_selector.torch_mlp.v1",
            "feature_names": FEATURE_NAMES,
            "input_dim": train_x.shape[1],
            "hidden_dims": hidden_dims,
            "dropout": args.dropout,
            "threshold": args.threshold,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "state_dict": best_state,
        },
        model_path,
    )

    _write_predictions(output_dir / "all_predictions.jsonl", output_dir / "all_predictions.csv", all_rows, all_prob, all_y)
    _write_predictions(output_dir / "test_predictions.jsonl", output_dir / "test_predictions.csv", test_rows, test_prob, test_y)

    meta = {
        "schema": "tomato_trajectory_selector.torch_mlp_run.v1",
        "model_path": str(model_path),
        "train_path": str(args.train_jsonl),
        "test_path": str(args.test_jsonl),
        "all_path": str(args.all_jsonl),
        "feature_count": len(FEATURE_NAMES),
        "hidden_dims": list(hidden_dims),
        "dropout": args.dropout,
        "threshold": args.threshold,
        "seed": args.seed,
        "train_count": len(train_y),
        "test_count": len(test_y),
        "all_count": len(all_y),
        "train_good": int(np.sum(train_y == 1.0)),
        "train_bad": int(np.sum(train_y == 0.0)),
        "test_good": int(np.sum(test_y == 1.0)),
        "test_bad": int(np.sum(test_y == 0.0)),
        "all_good": int(np.sum(all_y == 1.0)),
        "all_bad": int(np.sum(all_y == 0.0)),
        "best_epoch": best["epoch"],
        "best_checkpoint_metrics": best,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "all_metrics": all_metrics,
        "all_threshold_precision": _threshold_precision(
            all_prob,
            all_y,
            [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5],
        ),
    }
    (output_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return meta


def parse_args() -> argparse.Namespace:
    default_run = REPO_DIR / "trajectory_dataset" / "curated_selector_runs" / "20260619_160959"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, default=default_run / "train_normalized.jsonl")
    parser.add_argument("--test-jsonl", type=Path, default=default_run / "test_normalized.jsonl")
    parser.add_argument("--all-jsonl", type=Path, default=default_run / "all_normalized.jsonl")
    parser.add_argument("--output-dir", type=Path, default=default_run / "normalized_mlp_selector")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden", default="64,32")
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    meta = train(args)
    print(json.dumps({
        "model_path": meta["model_path"],
        "output_dir": str(args.output_dir),
        "test_metrics": meta["test_metrics"],
        "all_threshold_precision": meta["all_threshold_precision"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
