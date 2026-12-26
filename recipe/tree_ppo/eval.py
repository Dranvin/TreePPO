from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from pprint import pprint
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np


def pairwise_ranking_auc(scores: Sequence[float], labels: Sequence[float]) -> float:
    """Return pairwise AUC over positive/negative rollout pairs."""
    positives = [score for score, label in zip(scores, labels) if label > 0]
    negatives = [score for score, label in zip(scores, labels) if label <= 0]
    total = len(positives) * len(negatives)
    if total == 0:
        return 0.5

    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / total


def top_k_success_recall(
    scores: Sequence[float], labels: Sequence[float], k: int
) -> float:
    """Fraction of all successful rollouts covered by the top-k scored items."""
    if k <= 0:
        raise ValueError("k must be positive")
    total_success = sum(1 for label in labels if label > 0)
    if total_success == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    covered = sum(1 for idx in order[:k] if labels[idx] > 0)
    return covered / total_success


def calibration_buckets(
    values: Sequence[float],
    labels: Sequence[float],
    num_buckets: int = 10,
) -> List[Mapping[str, float]]:
    """Bucket predicted return values and report empirical success rates."""
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")

    buckets: Dict[int, List[float]] = defaultdict(list)
    value_buckets: Dict[int, List[float]] = defaultdict(list)
    for value, label in zip(values, labels):
        clipped = min(max(float(value), 0.0), 1.0)
        bucket = min(int(clipped * num_buckets), num_buckets - 1)
        value_buckets[bucket].append(clipped)
        buckets[bucket].append(float(label))

    rows = []
    for bucket in range(num_buckets):
        labels_in_bucket = buckets.get(bucket, [])
        values_in_bucket = value_buckets.get(bucket, [])
        count = len(labels_in_bucket)
        rows.append(
            {
                "bucket": float(bucket),
                "count": float(count),
                "mean_value": sum(values_in_bucket) / count if count else 0.0,
                "empirical_success": sum(labels_in_bucket) / count if count else 0.0,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Grouped critic reliability summaries for K-rollout evaluation.
# (consolidated from reliability.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RolloutScore:
    """One rollout scored by the critic."""

    group_id: str
    score: float
    label: float


def summarize_grouped_scores(
    rows: Sequence[RolloutScore],
    top_ks: Sequence[int] = (1, 2, 4),
    num_buckets: int = 10,
) -> Dict[str, object]:
    """Summarize same-question rollout ranking quality."""
    grouped: Dict[str, List[RolloutScore]] = defaultdict(list)
    for row in rows:
        grouped[row.group_id].append(row)

    aucs: List[float] = []
    topk_values: Dict[int, List[float]] = {int(k): [] for k in top_ks}
    comparable_groups = 0
    success_groups = 0

    for group_rows in grouped.values():
        scores = [row.score for row in group_rows]
        labels = [row.label for row in group_rows]
        has_pos = any(label > 0 for label in labels)
        has_neg = any(label <= 0 for label in labels)
        if has_pos:
            success_groups += 1
        if has_pos and has_neg:
            comparable_groups += 1
            aucs.append(pairwise_ranking_auc(scores, labels))
        for k in topk_values:
            topk_values[k].append(
                top_k_success_recall(scores, labels, k=min(k, len(scores)))
            )

    scores_all = [row.score for row in rows]
    labels_all = [row.label for row in rows]
    summary: Dict[str, object] = {
        "rollout_count": float(len(rows)),
        "question_count": float(len(grouped)),
        "comparable_question_count": float(comparable_groups),
        "success_question_count": float(success_groups),
        "pairwise_ranking_auc": sum(aucs) / len(aucs) if aucs else 0.5,
        "calibration_buckets": calibration_buckets(
            scores_all, labels_all, num_buckets=num_buckets
        ),
    }
    for k, values in topk_values.items():
        summary[f"top_{k}_success_recall"] = (
            sum(values) / len(values) if values else 0.0
        )
    return summary


def flatten_metrics(
    summary: Mapping[str, object], prefix: str = "turn_critic_eval"
) -> Dict[str, float]:
    """Flatten scalar reliability metrics for the PPO logger."""
    flat: Dict[str, float] = {}
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            flat[f"{prefix}/{key}"] = float(value)
    return flat


# ---------------------------------------------------------------------------
# Run Search-R1 actor rollouts for offline QA evaluation.
# (consolidated from collect_actor_rollouts.py)
# ---------------------------------------------------------------------------
