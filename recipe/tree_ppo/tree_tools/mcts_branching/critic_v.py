"""Batched V(s) inference for the candidate set of a PPO step.

Reuses the existing `LocalTurnCritic` / `DistributedTurnCritic.predict_values`
contract (Sequence[str] -> List[float]). No new model is loaded; this module is
pure orchestration + dedup + result mapping.

Two-stage API by design so callers can unit-test the planning phase without
touching a critic:

  1. `collect_v_requests(store, candidate_node_ids, include_children=True)`
     gathers (qid, node_id, prefix_text) triples, deduped across overlapping
     candidate sets and parent/child overlaps. Pure function — no critic, no
     GPU.
  2. `batch_predict_v(predictor, requests)` makes the one-shot critic call and
     returns `{(qid, node_id) -> V}`.

For Exploration scoring the candidate set is `all_internal_branchable` per
qid; for Recovery it is the set of nodes on failed round-1 rollouts. The
caller (selection module) supplies the candidate map, this module batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .semantic_tree import SemanticTree
from .tree_store import QuestionTreeStore


# Type alias: anything with `predict_values(Sequence[str]) -> Sequence[float]`.
PredictValuesFn = Callable[[Sequence[str]], Sequence[float]]


@dataclass(frozen=True)
class VRequest:
    qid: str
    node_id: str
    prefix_text: str


def branchable_node_ids(store: QuestionTreeStore, qid: str) -> List[str]:
    """node_ids eligible for branching from THIS PPO step (fresh state set).

    Wrapper around `SemanticTree.all_internal_branchable()` for convenience.
    """
    tree = store.get_or_load(qid)
    return [n.node_id for n in tree.all_internal_branchable()]


def collect_v_requests(
    store: QuestionTreeStore,
    candidate_node_ids: Mapping[str, Sequence[str]],
    include_children: bool = True,
) -> List[VRequest]:
    """Build a deduped list of V-inference targets.

    Args:
        store: QuestionTreeStore (driver-side).
        candidate_node_ids: {qid -> [node_id, ...]} — the nodes selection
            cares about for THIS step. The caller decides scope (Recovery
            subset, Exploration subset, or union).
        include_children: if True, also include each candidate's direct
            children — required for the `std(V(children))` term in
            Exploration scoring.

    Returns:
        List of VRequest, sorted by (qid, node_id) for determinism, with no
        duplicate (qid, node_id) pairs.
    """
    seen: set[Tuple[str, str]] = set()
    out: List[VRequest] = []

    for qid in sorted(candidate_node_ids):
        node_ids = candidate_node_ids[qid]
        if not node_ids:
            continue
        tree = store.get_or_load(qid)
        targets: List[str] = []
        for nid in node_ids:
            if (qid, nid) not in seen:
                seen.add((qid, nid))
                targets.append(nid)
            if include_children:
                for cid in tree.get(nid).children_ids:
                    if (qid, cid) not in seen:
                        seen.add((qid, cid))
                        targets.append(cid)
        # Stable sort within question for determinism
        for nid in sorted(targets):
            out.append(
                VRequest(qid=qid, node_id=nid, prefix_text=tree.prefix_text(nid))
            )
    return out


def batch_predict_v(
    predictor: PredictValuesFn,
    requests: Sequence[VRequest],
) -> Dict[Tuple[str, str], float]:
    """One-shot call to `predictor.predict_values` over all requests.

    Returns `{(qid, node_id) -> V}`. `predictor` is duck-typed against the
    existing `LocalTurnCritic` / `DistributedTurnCritic.predict_values` API.
    """
    if not requests:
        return {}
    texts = [r.prefix_text for r in requests]
    values = predictor(texts)
    if len(values) != len(texts):
        raise ValueError(
            f"predictor returned {len(values)} values for {len(texts)} texts"
        )
    return {(r.qid, r.node_id): float(v) for r, v in zip(requests, values)}


# ---------------- testing aids ----------------


class MockVPredictor:
    """Deterministic mock predictor for unit tests.

    `value_fn(prefix_text) -> float` lets tests probe specific scoring shapes
    without loading a real critic. Default is constant 0.5.
    """

    def __init__(self, value_fn: Optional[Callable[[str], float]] = None):
        self.value_fn = value_fn or (lambda _t: 0.5)
        self.calls: List[List[str]] = []

    def predict_values(self, texts: Sequence[str]) -> List[float]:
        self.calls.append(list(texts))
        return [float(self.value_fn(t)) for t in texts]
