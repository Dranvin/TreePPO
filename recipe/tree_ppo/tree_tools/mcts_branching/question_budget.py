"""Rank questions by mean critic value and allocate continuations."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any, Sequence

import numpy as np

from .selection import GenCandidate, SelectedNode


MODES = {"question_medium_two_rounds_root"}


def select_question_budget_nodes(
    candidates: Sequence[GenCandidate],
    *,
    mode: str,
    rng: np.random.Generator | None = None,
    root_sources: dict[str, tuple[str, int]] | None = None,
    fixed_budget: int = 0,
) -> tuple[list[SelectedNode], dict[str, Any]]:
    """Use raw mean V ranks, with 3/6/3 branches for hard/medium/easy.

    Finite-score questions are ranked after random tie-breaking. The middle
    floor(n/3) questions receive six; the others receive three. The n % 3
    remaining slots go to randomly selected outer-tier questions (four each).
    With fewer than three scored questions, use four each. Unscored questions
    always receive four.
    """
    if mode not in MODES:
        raise ValueError(f"unsupported question-budget mode: {mode}")
    max_rounds = 2
    if rng is None:
        rng = np.random.default_rng()
    by_qid = defaultdict(list)
    for candidate in candidates:
        by_qid[candidate[0]].append(candidate)
    if fixed_budget:
        if fixed_budget < 1 or max_rounds is None or root_sources is None:
            raise ValueError(
                "Fixed warmup budget requires capped rounds and root sources"
            )
        for qid in root_sources:
            by_qid[qid]  # include questions without any recoverable prefix
    qids = sorted(by_qid)
    scores = {}
    for qid in qids:
        finite = [
            float(c[5])
            for c in by_qid[qid]
            if c[5] is not None and math.isfinite(float(c[5]))
        ]
        scores[qid] = (
            float(np.mean(finite)) if finite and not fixed_budget else float("nan")
        )
    scored = [q for q in qids if math.isfinite(scores[q])]
    rng.shuffle(scored)
    scored.sort(key=scores.__getitem__)
    n = len(scored)
    tiers = {q: -1 for q in qids}
    budget_mean = fixed_budget or 4
    budgets = {q: budget_mean for q in qids}
    k = n // 3
    lo = (n - k) // 2
    for i, q in enumerate(scored):
        tiers[q] = 0 if i < lo else (1 if i < lo + k else 2)
    if not fixed_budget and n >= 3:
        high_budget_qids = {q for q in scored if tiers[q] == 1}
        for q in scored:
            budgets[q] = 6 if q in high_budget_qids else 3
        remaining = 4 * n - sum(budgets[q] for q in scored)
        outer = [q for q in scored if q not in high_budget_qids]
        for i in rng.choice(len(outer), size=remaining, replace=False):
            budgets[outer[int(i)]] += 1
    assert sum(budgets.values()) == budget_mean * len(qids)
    picks = []
    root_total = 0
    root_qids = 0
    for q in qids:
        pool = by_qid[q]
        remaining = budgets[q]
        counts = Counter()
        for _ in range(max_rounds):
            if remaining == 0:
                break
            take = min(remaining, len(pool))
            counts.update(
                int(i) for i in rng.choice(len(pool), size=take, replace=False)
            )
            remaining -= take
        for i, count in sorted(counts.items()):
            _, uid, parent, depth, state_index, v = pool[i]
            picks.append(
                SelectedNode(
                    qid=q,
                    node_id=parent,
                    score=float(count),
                    mode=mode,
                    components={
                        "uid": uid,
                        "parent_node_id": parent,
                        "child_node_id": parent,
                        "depth": int(depth),
                        "state_index": int(state_index),
                        "n_branches": count,
                        "from_root": 0,
                        "v_critic": float(v) if v is not None else float("nan"),
                        "question_score": scores[q],
                        "difficulty_tier": tiers[q],
                        "question_budget": budgets[q],
                        "weight": 1.0,
                    },
                )
            )
        if remaining:
            if root_sources is None or q not in root_sources:
                raise ValueError(f"missing root source for question {q!r}")
            root_id, source_index = root_sources[q]
            if not root_id or source_index < 0:
                raise ValueError(f"invalid root source for question {q!r}")
            picks.append(
                SelectedNode(
                    qid=q,
                    node_id=root_id,
                    score=float(remaining),
                    mode=mode,
                    components={
                        "parent_node_id": root_id,
                        "child_node_id": root_id,
                        "depth": 0,
                        "state_index": -1,
                        "source_index": source_index,
                        "n_branches": remaining,
                        "from_root": 1,
                        "question_score": scores[q],
                        "difficulty_tier": tiers[q],
                        "question_budget": budgets[q],
                        "weight": 1.0,
                    },
                )
            )
            root_total += remaining
            root_qids += 1
    summary = {
        "n_qids": len(qids),
        "n_candidates": len(candidates),
        "n_selected": len(picks),
        "n_branches_total": sum(budgets.values()),
        "n_selected_per_qid_mean": float(budget_mean) if qids else 0.0,
        "fixed_warmup_budget": fixed_budget,
        "n_qids_under_filled": 0,
        "budget_expected": budget_mean * len(qids),
        "budget_error": 0,
        "budget_only_uniform_within_qid": 1,
        "with_replacement": int(max_rounds is None),
        "n_unscored_qids": len(qids) - n,
        "selection_max_rounds": max_rounds or 0,
        "n_root_rollouts": root_total,
        "n_qids_root_fallback": root_qids,
        "n_prefix_rollouts": sum(budgets.values()) - root_total,
        "n_unique_prefix_positions": sum(not p.components["from_root"] for p in picks),
        "max_branches_one_node": max(
            (p.components["n_branches"] for p in picks), default=0
        ),
        "max_branches_one_qid": max(budgets.values(), default=0),
        "min_branches_one_qid": min(budgets.values(), default=0),
        "question_budget_std": float(np.std(list(budgets.values()))) if qids else 0.0,
    }
    for tier, label in enumerate(("hard", "mid", "easy")):
        group = [q for q in scored if tiers[q] == tier]
        summary[f"n_tier_{label}"] = len(group)
        summary[f"tier_{label}_score_mean"] = (
            float(np.mean([scores[q] for q in group])) if group else 0.0
        )
        summary[f"tier_{label}_budget_mean"] = (
            float(np.mean([budgets[q] for q in group])) if group else 0.0
        )
    for b in (3, 4, 6):
        summary[f"n_qids_budget_{b}"] = sum(v == b for v in budgets.values())
    return picks, summary
