"""Convert generated continuations into APVT records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


from .tree_store import RolloutRecord


# ---------------- data structures ----------------


@dataclass(frozen=True)
class ContinuationPlan:
    """What the trainer needs to issue ONE vLLM continuation request."""

    qid: str
    parent_node_id: str
    parent_depth: int
    parent_state_index: int  # transient — points into THIS step's meta_info
    n_to_generate: int
    temperature: float
    target_m: int = 0  # kept continuations wanted after diverse-select
    source_index: Optional[int] = None  # row in initial batch for root re-roll plans


@dataclass
class GeneratedContinuation:
    """One decoded rollout from the round-2 vLLM batch.

    `full_search_queries` is the trajectory as decoded — i.e. parent prefix
    queries + the new ones. `parent_depth` says where the new ones start;
    `first_new_query` is a convenience accessor.

    `source_pool_index` is an optional trainer-side hint: row index in the
    round-2 DataProto this generation came from. Lets the trainer subset the
    DataProto to only the kept generations after `apply_diverse_select`.
    """

    qid: str
    question_text: str
    parent_node_id: str
    parent_depth: int
    full_search_queries: List[str]
    final_return: float
    final_score: float
    state_index_per_full_search: Optional[List[int]] = None
    next_turn_per_full_search: Optional[List[int]] = None
    is_terminal_at_last: bool = False
    level: Optional[str] = None
    source_pool_index: Optional[int] = None
    target_m: Optional[int] = None

    @property
    def first_new_query(self) -> Optional[str]:
        if len(self.full_search_queries) <= self.parent_depth:
            return None
        return self.full_search_queries[self.parent_depth]


@dataclass
class DiverseSelectResult:
    kept: List[GeneratedContinuation]
    # (qid, parent_node_id) that received fewer than m kept items — the
    # trainer can re-issue these with a temperature bump (see DESIGN.md §5).
    under_filled: List[Tuple[str, str]] = field(default_factory=list)
    # Number of candidates rejected by similarity filter, for logging.
    n_rejected_similar: int = 0
    # Per-kept-record node walk through the tree (aligned with kept_records
    # built by build_round2_records). Populated by ingest_round2 when it
    # ingests records into the tree. Required for Change-B critic-target=tree
    # (per-prefix MC return lookup). Empty when there are no kept records.
    kept_walks: List[List[str]] = field(default_factory=list)


# ---------------- stage 1: planning ----------------


def build_round2_records(kept: Sequence[GeneratedContinuation]) -> List[RolloutRecord]:
    """Convert each kept generation into a trimmed `RolloutRecord` ready for
    `QuestionTreeStore.update_from_rollouts`.

    Delegates the trim to `RolloutRecord.from_branch_output(parent_depth=...)`,
    which slices off the parent prefix per code review High 2.
    """
    return [
        RolloutRecord.from_branch_output(
            qid=g.qid,
            question_text=g.question_text,
            full_search_queries=g.full_search_queries,
            starting_node_id=g.parent_node_id,
            parent_depth=g.parent_depth,
            final_return=g.final_return,
            final_score=g.final_score,
            state_index_per_full_search=g.state_index_per_full_search,
            next_turn_per_full_search=g.next_turn_per_full_search,
            is_terminal_at_last=g.is_terminal_at_last,
            level=g.level,
        )
        for g in kept
    ]
