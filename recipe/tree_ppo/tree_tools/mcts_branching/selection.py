from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .tree_store import QuestionTreeStore


# (qid, node_id) -> critic V value
VMap = Mapping[Tuple[str, str], float]


@dataclass
class SelectedNode:
    qid: str
    node_id: str
    score: float
    mode: str  # "recovery" or "exploration"
    components: Dict[str, float] = field(default_factory=dict)


def _is_finite_v(v: Optional[float]) -> bool:
    """Skip None and non-finite (NaN, inf) V values — silent critic-side bugs
    must not corrupt selection ranking. Caller should monitor for skips."""
    return v is not None and math.isfinite(v)


# ---------------- top-level orchestration ----------------


def summarize_selection(picks: Sequence[SelectedNode]) -> Dict[str, Any]:
    """Per-step selection breakdown for trainer logging / wandb.

    Reports: total picks, count per mode, count per qid (sorted desc),
    score statistics. Cheap; safe to call every PPO step.
    """
    if not picks:
        return {
            "total": 0,
            "by_mode": {},
            "n_unique_qids": 0,
            "score_min": 0.0,
            "score_max": 0.0,
            "score_mean": 0.0,
        }
    by_mode: Dict[str, int] = {}
    by_qid: Dict[str, int] = {}
    scores: List[float] = []
    for p in picks:
        by_mode[p.mode] = by_mode.get(p.mode, 0) + 1
        by_qid[p.qid] = by_qid.get(p.qid, 0) + 1
        scores.append(p.score)
    return {
        "total": len(picks),
        "by_mode": by_mode,
        "n_unique_qids": len(by_qid),
        "max_picks_in_one_qid": max(by_qid.values()),
        "score_min": min(scores),
        "score_max": max(scores),
        "score_mean": sum(scores) / len(scores),
    }


GenCandidate = Tuple[str, str, str, int, int, float]
