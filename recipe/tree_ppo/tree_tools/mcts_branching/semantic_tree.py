"""Per-question semantic prefix tree for online PPO branching.

Departures from `recipe/tree_ppo/coldstart/exact_tree.py`:
  * Child lookup uses cosine similarity over E5 embeddings, not normalized-text
    exact match. Exact-text hits still take a fast path.
  * Each node stores all merged query variants (for actor-side rejection
    sampling) and sufficient statistics over returns (for value variance /
    Critic-MC disagreement). Raw per-rollout returns/scores are NOT stored —
    we keep `count, sum, sumsq` so mean/std are O(1) and JSON size stays flat.
  * No MCTS budget/selection here — selection lives in a separate module
    (Recovery / Exploration scoring) that this class is the input for.

Persistent vs transient state (post-code-review 2026-05-19):
  * Persistent (saved to JSON/NPZ): visit_count, value_sum, value_sumsq,
    score_sum, score_sumsq, query_variants, variant_norms_seen,
    representative_query/norm/embedding, children_ids, is_terminal.
  * Transient (per-PPO-step, reset on load): state_index, next_turn.
    These point into the current step's vLLM meta_info and have no meaning
    across steps. `clear_fresh_states()` should be called at the start of
    each PPO step to drop stale indices.

The tree is encoder-agnostic: methods that need embeddings take them as
arguments (the caller batches embedding via EmbedCache). This keeps the data
structure independent of GPU state and trivially unit-testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Set, Any, Dict, List, Optional, Tuple

import numpy as np


def normalize_query(q: str) -> str:
    return " ".join((q or "").strip().lower().split())


@dataclass
class SemanticTreeNode:
    node_id: str
    depth: int
    parent_id: Optional[str]
    # representative_query: the first raw query that created this node
    representative_query: Optional[str]
    representative_norm: Optional[str]
    representative_embedding: Optional[
        np.ndarray
    ]  # unit-norm float32, or None for root
    query_variants: List[str] = field(
        default_factory=list
    )  # all raw queries merged here
    variant_norms_seen: List[str] = field(
        default_factory=list
    )  # for fast-path cache priming
    visit_count: int = 0
    # Sufficient statistics (constant-space; raw per-rollout values discarded).
    # std uses the population formula sqrt(max(sumsq/n - mean^2, 0)).
    value_sum: float = 0.0
    value_sumsq: float = 0.0
    score_sum: float = 0.0
    score_sumsq: float = 0.0
    children_ids: List[str] = field(default_factory=list)
    children_by_norm: Dict[str, str] = field(
        default_factory=dict
    )  # fast-path: exact-norm → child_id
    # Transient — points into current PPO step's meta_info, reset across steps.
    state_index: int = -1
    next_turn: int = -1
    # Persistent — true iff some rollout terminated at this node.
    is_terminal: bool = False

    @property
    def value_mean(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0

    @property
    def score_mean(self) -> float:
        return self.score_sum / self.visit_count if self.visit_count > 0 else 0.0

    @property
    def value_std(self) -> float:
        if self.visit_count < 2:
            return 0.0
        m = self.value_sum / self.visit_count
        var = self.value_sumsq / self.visit_count - m * m
        return float(max(var, 0.0)) ** 0.5

    @property
    def score_std(self) -> float:
        if self.visit_count < 2:
            return 0.0
        m = self.score_sum / self.visit_count
        var = self.score_sumsq / self.visit_count - m * m
        return float(max(var, 0.0)) ** 0.5

    def add_visit(self, final_return: float, final_score: float) -> None:
        self.visit_count += 1
        r = float(final_return)
        s = float(final_score)
        self.value_sum += r
        self.value_sumsq += r * r
        self.score_sum += s
        self.score_sumsq += s * s


class SemanticTree:
    """One tree per question. Embedder is supplied per call; tree itself is pure data."""

    def __init__(
        self,
        question_id: str,
        question: str,
        sim_threshold: float = 0.85,
        level: Optional[str] = None,
        embed_dim: Optional[int] = None,
        match_mode: str = "semantic",
    ) -> None:
        self.question_id = question_id
        self.question = question
        self.level = level
        if match_mode not in {"semantic", "normalized"}:
            raise ValueError(f"Unsupported tree match mode: {match_mode}")
        self.match_mode = match_mode
        self.sim_threshold = float(sim_threshold)
        self.embed_dim: Optional[int] = embed_dim
        self.nodes: Dict[str, SemanticTreeNode] = {}
        self._next_idx = 0
        self.root_id = self._new_node(
            depth=0,
            parent_id=None,
            representative_query=None,
            representative_norm=None,
            representative_embedding=None,
            state_index=-1,
            next_turn=0,
        )

    # ---------------- construction primitives ----------------

    def _new_node(
        self,
        depth: int,
        parent_id: Optional[str],
        representative_query: Optional[str],
        representative_norm: Optional[str],
        representative_embedding: Optional[np.ndarray],
        state_index: int = -1,
        next_turn: int = -1,
    ) -> str:
        node_id = f"n{self._next_idx:06d}"
        self._next_idx += 1
        node = SemanticTreeNode(
            node_id=node_id,
            depth=depth,
            parent_id=parent_id,
            representative_query=representative_query,
            representative_norm=representative_norm,
            representative_embedding=representative_embedding,
            state_index=state_index,
            next_turn=next_turn,
        )
        if representative_query is not None:
            node.query_variants.append(representative_query)
            if representative_norm:
                node.variant_norms_seen.append(representative_norm)
        self.nodes[node_id] = node
        return node_id

    def root(self) -> SemanticTreeNode:
        return self.nodes[self.root_id]

    def get(self, node_id: str) -> SemanticTreeNode:
        return self.nodes[node_id]

    # ---------------- semantic match ----------------

    def _semantic_match_child(
        self,
        parent: SemanticTreeNode,
        emb: np.ndarray,
    ) -> Optional[str]:
        if self.match_mode == "normalized" or not parent.children_ids:
            return None
        # Gather embeddings of children that have one (skip root-as-parent edge case).
        child_ids: List[str] = []
        child_embs: List[np.ndarray] = []
        for cid in parent.children_ids:
            c = self.nodes[cid]
            if c.representative_embedding is None:
                continue
            child_ids.append(cid)
            child_embs.append(c.representative_embedding)
        if not child_ids:
            return None
        matrix = np.stack(child_embs, axis=0)
        sims = matrix @ emb.astype(np.float32)
        best = int(np.argmax(sims))
        if float(sims[best]) >= self.sim_threshold:
            return child_ids[best]
        return None

    # ---------------- rollout ingestion ----------------

    def insert_rollout(
        self,
        search_queries: List[str],
        search_embeddings: np.ndarray,
        final_return: float,
        final_score: float,
        starting_node_id: Optional[str] = None,
        state_index_per_search: Optional[List[int]] = None,
        next_turn_per_search: Optional[List[int]] = None,
        is_terminal_at_last: bool = False,
    ) -> List[str]:
        """Walk the rollout into the tree, creating/merging nodes as needed.

        `search_embeddings` must have shape (len(search_queries), embed_dim) and
        rows must be unit-norm so cosine similarity = dot product.
        """
        n = len(search_queries)
        if search_embeddings.shape[0] != n:
            raise ValueError("search_embeddings rows must match search_queries length")
        if state_index_per_search is None:
            state_index_per_search = [-1] * n
        if next_turn_per_search is None:
            next_turn_per_search = [-1] * n

        start_id = starting_node_id if starting_node_id is not None else self.root_id
        node = self.nodes[start_id]
        node.add_visit(final_return, final_score)
        visited = [node.node_id]

        for i, q in enumerate(search_queries):
            qn = normalize_query(q)
            emb = search_embeddings[i].astype(np.float32, copy=False)
            if self.embed_dim is None:
                self.embed_dim = int(emb.shape[-1])
            # exact-norm fast path
            child_id = node.children_by_norm.get(qn)
            if child_id is None:
                # semantic match against existing children
                child_id = self._semantic_match_child(node, emb)
                if child_id is None:
                    child_id = self._new_node(
                        depth=node.depth + 1,
                        parent_id=node.node_id,
                        representative_query=q,
                        representative_norm=qn,
                        representative_embedding=emb.copy(),
                        state_index=state_index_per_search[i],
                        next_turn=next_turn_per_search[i],
                    )
                    node.children_ids.append(child_id)
                else:
                    # merge: record variant on existing child
                    existing = self.nodes[child_id]
                    if q not in existing.query_variants:
                        existing.query_variants.append(q)
                    if qn not in existing.variant_norms_seen:
                        existing.variant_norms_seen.append(qn)
                    # Fresh transient state ALWAYS overwrites — see module docstring.
                    if state_index_per_search[i] >= 0:
                        existing.state_index = state_index_per_search[i]
                        existing.next_turn = next_turn_per_search[i]
                node.children_by_norm[qn] = child_id
            else:
                # exact-norm hit: fresh transient state ALWAYS overwrites
                existing = self.nodes[child_id]
                if state_index_per_search[i] >= 0:
                    existing.state_index = state_index_per_search[i]
                    existing.next_turn = next_turn_per_search[i]
            child = self.nodes[child_id]
            child.add_visit(final_return, final_score)
            visited.append(child_id)
            node = child

        if is_terminal_at_last and visited:
            self.nodes[visited[-1]].is_terminal = True

        return visited

    # ---------------- read helpers (selection / diversity) ----------------

    def path_queries(self, node_id: str) -> List[str]:
        """List of representative_query from root → node_id (excluding root)."""
        out: List[str] = []
        cur = self.nodes[node_id]
        # Hard cap to defend against parent_id cycles introduced by buggy merges.
        # max_turns ~3 per rollout, so any legitimate path is well under 1000.
        MAX_DEPTH = 1024
        seen: set[str] = set()
        steps = 0
        while cur.parent_id is not None:
            if cur.node_id in seen or steps >= MAX_DEPTH:
                # Cycle or runaway depth — bail out with what we have so far.
                break
            seen.add(cur.node_id)
            if cur.representative_query is not None:
                out.append(cur.representative_query)
            cur = self.nodes[cur.parent_id]
            steps += 1
        out.reverse()
        return out

    def path_node_ids(self, node_id: str) -> List[str]:
        """Node ids from root → `node_id`, INCLUSIVE of both ends.

        `path_queries` drops the root (it has no query); this keeps it, because
        callers need a node sequence that lines up 1:1 with the critic's prefix
        list (prefix 0 = question only = root). Same cycle/runaway guards.
        """
        out: List[str] = []
        cur = self.nodes.get(node_id)
        MAX_DEPTH = 1024
        seen: set[str] = set()
        steps = 0
        while cur is not None:
            if cur.node_id in seen or steps >= MAX_DEPTH:
                break
            seen.add(cur.node_id)
            out.append(cur.node_id)
            if cur.parent_id is None:
                break
            cur = self.nodes.get(cur.parent_id)
            steps += 1
        out.reverse()
        return out

    def prefix_text(self, node_id: str, format_version: str = "v3") -> str:
        """Critic-format prefix for the path from root to `node_id`.

        v3 (default, matches critic v3 cold-start training format):
          '<question>{q}</question><search>q1</search>...<search>qk</search>'
          No newlines, <question></question> closing tag, no <answer> here
          (answer-action samples are emitted separately in training only when
          the rollout terminates at <answer>; selection-time prefix_text is
          always pre-answer).

        format_version='legacy': old v1/v2 format
          'Question: {q}\\n<search>q1</search>\\n...' for backward compat
          with pre-v3 critic checkpoints.
        """
        qs = self.path_queries(node_id)
        q = (self.question or "").strip()
        if format_version == "legacy":
            if not qs:
                return f"Question: {q}"
            body = "\n".join(f"<search>{s}</search>" for s in qs)
            return f"Question: {q}\n{body}"
        # v3 (default)
        body = "".join(f"<search>{s}</search>" for s in qs)
        return f"<question>{q}</question>{body}"

    def children_embeddings(self, node_id: str) -> Tuple[List[str], np.ndarray]:
        """For diverse-select rejection sampling: return (variants, embedding-matrix)
        of all variants under all children of `node_id`. Variants list is the
        flattened list of query_variants across children; matrix has matching rows
        using the child's representative_embedding for each variant (cheap proxy).

        Empty-case contract: callers MUST check `len(variants) == 0` before doing
        matrix ops. When empty, matrix has shape `(0, embed_dim)` if the tree has
        observed any embedding, else `(0, 0)`. Do not rely on (0, 1).
        """
        parent = self.nodes[node_id]
        variants: List[str] = []
        embs: List[np.ndarray] = []
        for cid in parent.children_ids:
            c = self.nodes[cid]
            if c.representative_embedding is None:
                continue
            for v in c.query_variants:
                variants.append(v)
                embs.append(c.representative_embedding)
        if not embs:
            d = self.embed_dim if self.embed_dim is not None else 0
            return [], np.zeros((0, d), dtype=np.float32)
        return variants, np.stack(embs, axis=0)

    def all_internal_branchable(self, min_depth: int = 1) -> List[SemanticTreeNode]:
        """Nodes eligible to be branched from in the CURRENT PPO step:
        have captured fresh state (state_index >= 0), not terminal, depth>=min_depth.

        Note: state_index is transient and only valid within one step. Must call
        `clear_fresh_states()` at the start of each step before re-populating.
        """
        out = []
        for n in self.nodes.values():
            if n.depth >= min_depth and n.state_index >= 0 and not n.is_terminal:
                out.append(n)
        return out

    def opportunity_gap(
        self, node_id: str, min_visit: int = 2
    ) -> Tuple[float, Optional[str]]:
        """Node-level Actionable Value Gap g_e(u) and the child that realizes it.

        ``g_e(u) = [ max_{c in children, visit_count(c) >= min_visit} value_mean(c)
                     - value_mean(u) ]_+`` — how much a known, sufficiently-visited
        child improves over the node's own empirical value. Returns
        ``(gap, best_child_id)``; ``(0.0, None)`` when no child clears ``min_visit``.

        ``min_visit`` guards against a single lucky success creating a spurious
        high-value branch under binary rewards (see evolution.py / plan).
        """
        node = self.nodes[node_id]
        base = node.value_mean
        best_val: Optional[float] = None
        best_child: Optional[str] = None
        for cid in node.children_ids:
            child = self.nodes.get(cid)
            if child is None or child.visit_count < int(min_visit):
                continue
            cm = child.value_mean
            if best_val is None or cm > best_val:
                best_val = cm
                best_child = cid
        if best_val is None:
            return 0.0, None
        return float(max(best_val - base, 0.0)), best_child

    def validate_and_repair(self) -> Dict[str, int]:
        """Detect and repair structural corruption in the tree.

        Defends against the "child node points to ancestor as parent" cycle
        bug that historically froze training (see project-mcts-branching-status).
        Runs four passes; each one logs how many fixes happened.

        Returns dict with counts: {
          'unknown_parent_reparented': nodes whose parent_id pointed to a
            missing node, repaired by attaching to root,
          'children_deduped': children_ids entries removed because the same
            child appeared multiple times under a single parent,
          'parent_child_mismatch': edges fixed where parent.children_ids
            included a child whose own parent_id pointed elsewhere,
          'cycles_broken': ancestor cycles broken by reparenting one node to root,
        }
        """
        report = {
            "unknown_parent_reparented": 0,
            "children_deduped": 0,
            "parent_child_mismatch": 0,
            "cycles_broken": 0,
        }
        # Pass 1: unknown parent_id → reparent to root
        for nid, node in self.nodes.items():
            if nid == self.root_id:
                continue
            if node.parent_id is not None and node.parent_id not in self.nodes:
                node.parent_id = self.root_id
                report["unknown_parent_reparented"] += 1

        # Pass 2: dedupe children_ids per parent
        for node in self.nodes.values():
            seen: Set[str] = set()
            dedup: List[str] = []
            for cid in node.children_ids:
                if cid in seen or cid not in self.nodes:
                    report["children_deduped"] += 1
                    continue
                seen.add(cid)
                dedup.append(cid)
            if len(dedup) != len(node.children_ids):
                node.children_ids = dedup

        # Pass 3: parent ↔ child consistency. For every node N with parent P,
        # ensure N ∈ P.children_ids. For every (P, C) edge in P.children_ids,
        # ensure C.parent_id == P. If mismatch, trust child.parent_id (it's
        # the canonical direction) and remove inconsistent child entry.
        for nid, node in self.nodes.items():
            if nid == self.root_id:
                continue
            pid = node.parent_id
            if pid is None or pid not in self.nodes:
                continue
            parent = self.nodes[pid]
            if nid not in parent.children_ids:
                parent.children_ids.append(nid)
                report["parent_child_mismatch"] += 1
        for parent in self.nodes.values():
            keep: List[str] = []
            for cid in parent.children_ids:
                child = self.nodes.get(cid)
                if child is None:
                    report["parent_child_mismatch"] += 1
                    continue
                if child.parent_id != parent.node_id:
                    # canonical direction wins → drop this entry
                    report["parent_child_mismatch"] += 1
                    continue
                keep.append(cid)
            if len(keep) != len(parent.children_ids):
                parent.children_ids = keep

        # Pass 4: ancestor-cycle detection. Walk up parent_id from every node
        # with a depth cap = tree size. If we revisit a node, we hit a cycle —
        # break by reparenting the deepest cycle-member to root.
        n_total = len(self.nodes)
        for nid in list(self.nodes.keys()):
            if nid == self.root_id:
                continue
            cur = self.nodes[nid]
            seen: Set[str] = {nid}
            steps = 0
            while cur.parent_id is not None and cur.parent_id in self.nodes:
                if steps > n_total:
                    break
                if cur.parent_id in seen:
                    # cycle: cur.parent_id is an ancestor we've already walked
                    self.nodes[cur.parent_id].parent_id = self.root_id
                    if cur.parent_id not in self.nodes[self.root_id].children_ids:
                        self.nodes[self.root_id].children_ids.append(cur.parent_id)
                    report["cycles_broken"] += 1
                    break
                seen.add(cur.parent_id)
                cur = self.nodes[cur.parent_id]
                steps += 1

        # Rebuild children_by_norm fast-paths after potential mutation
        for parent in self.nodes.values():
            parent.children_by_norm.clear()
            for cid in parent.children_ids:
                child = self.nodes.get(cid)
                if child is None:
                    continue
                norms = list(child.variant_norms_seen)
                if child.representative_norm and child.representative_norm not in norms:
                    norms.append(child.representative_norm)
                for vn in norms:
                    if vn:
                        parent.children_by_norm[vn] = cid
        return report

    def clear_fresh_states(self) -> None:
        """Reset transient branchability info between PPO steps.

        state_index and next_turn point into the current step's vLLM meta_info;
        they have no meaning across steps. Call this once at the start of each
        PPO step before re-inserting that step's rollouts.
        """
        for n in self.nodes.values():
            n.state_index = -1
            n.next_turn = -1

    # ---------------- serialization ----------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the tree to a JSON-able dict.

        Persists sufficient statistics (sum / sumsq / count) — not raw rollout
        lists — so JSON size stays O(n_nodes). Transient state (state_index,
        next_turn) is intentionally omitted; reload defaults to -1.
        """
        return {
            "question_id": self.question_id,
            "question": self.question,
            "level": self.level,
            "sim_threshold": self.sim_threshold,
            "match_mode": self.match_mode,
            "embed_dim": self.embed_dim,
            "root_id": self.root_id,
            "n_nodes": len(self.nodes),
            "n_total_rollouts": self.root().visit_count,
            "nodes": {
                nid: {
                    "depth": n.depth,
                    "parent_id": n.parent_id,
                    "representative_query": n.representative_query,
                    "representative_norm": n.representative_norm,
                    "query_variants": list(n.query_variants),
                    "variant_norms_seen": list(n.variant_norms_seen),
                    "visit_count": n.visit_count,
                    "value_sum": n.value_sum,
                    "value_sumsq": n.value_sumsq,
                    "score_sum": n.score_sum,
                    "score_sumsq": n.score_sumsq,
                    "children": list(n.children_ids),
                    "is_terminal": n.is_terminal,
                }
                for nid, n in self.nodes.items()
            },
        }

    # Embeddings are stored separately (npz) keyed by (qid, node_id) to keep the
    # JSON-able to_dict() compact. Methods for that live in QuestionTreeStore.
    def embeddings_dump(self) -> Tuple[List[str], np.ndarray]:
        node_ids: List[str] = []
        embs: List[np.ndarray] = []
        for nid, n in self.nodes.items():
            if n.representative_embedding is not None:
                node_ids.append(nid)
                embs.append(n.representative_embedding)
        if not embs:
            return [], np.zeros((0, 1), dtype=np.float32)
        return node_ids, np.stack(embs, axis=0)

    def embeddings_load(self, node_ids: List[str], matrix: np.ndarray) -> None:
        for nid, vec in zip(node_ids, matrix):
            if nid in self.nodes:
                self.nodes[nid].representative_embedding = vec.astype(
                    np.float32, copy=False
                )

    @classmethod
    def from_coldstart_dict(
        cls,
        d: Dict[str, Any],
        sim_threshold: float = 0.85,
    ) -> "SemanticTree":
        """Reconstruct a SemanticTree from a cold-start MCTS dump record.

        Cold-start schema (`coldstart/trees/hotpotqa_mcts/semantic/shard*/
        per_question_tree.jsonl`):

            top-level: question_id, question, level, root_id, n_nodes,
                       n_total_rollouts, tree, budget, semantic_merge
            node:      depth, parent_id, query, visit_count, value_mean,
                       score_mean, children, is_terminal

        Schema-gap mapping (sufficient stats):
          * value_sum   = value_mean × visit_count    (exact)
          * value_sumsq = visit_count × value_mean²   (ZERO-VARIANCE APPROX —
              cold-start did not dump sumsq. Acceptable: Recovery/Exploration
              selection currently does not use per-node value variance —
              Exploration's std term is cross-children std-of-means, which only
              needs each child's mean. sumsq is retained as a sufficient-stat
              slot for future UCB-tuned / diagnostics; under-estimating it
              biases nothing today.)
          * score_sum, score_sumsq: same recipe.
          * representative_query / representative_norm: cold-start `query`.
          * query_variants / variant_norms_seen: single-entry from `query`
              (semantic_merge collapsed paraphrases into one query upstream).
          * representative_embedding: None — populated lazily on first online
              use via `QuestionTreeStore._lazy_embed_warmstart_nodes`.
        """
        qid = str(d["question_id"])
        t = cls(
            question_id=qid,
            question=d["question"],
            sim_threshold=sim_threshold,
            level=d.get("level"),
            embed_dim=None,
        )
        t.nodes = {}
        cold_nodes: Dict[str, Dict[str, Any]] = d["tree"]
        # Keep _next_idx past any existing nNNNNNN id so future _new_node calls
        # don't collide with cold-start node ids when online rollouts extend
        # the tree.
        max_idx = -1
        for nid in cold_nodes.keys():
            if isinstance(nid, str) and nid.startswith("n") and nid[1:].isdigit():
                max_idx = max(max_idx, int(nid[1:]))
        t._next_idx = max_idx + 1
        t.root_id = str(d["root_id"])

        for nid, cn in cold_nodes.items():
            q = cn.get("query")
            if q is None or q == "":
                qn = None
                variants: List[str] = []
                norms: List[str] = []
            else:
                qn = normalize_query(q)
                variants = [q]
                norms = [qn] if qn else []
            vc = int(cn.get("visit_count", 0))
            vmean = float(cn.get("value_mean", 0.0))
            smean = float(cn.get("score_mean", 0.0))
            node = SemanticTreeNode(
                node_id=nid,
                depth=int(cn.get("depth", 0)),
                parent_id=cn.get("parent_id"),
                representative_query=q,
                representative_norm=qn,
                representative_embedding=None,
                query_variants=variants,
                variant_norms_seen=norms,
                visit_count=vc,
                value_sum=vmean * vc,
                value_sumsq=vc * (vmean * vmean),
                score_sum=smean * vc,
                score_sumsq=vc * (smean * smean),
                children_ids=list(cn.get("children", [])),
                state_index=-1,
                next_turn=-1,
                is_terminal=bool(cn.get("is_terminal", False)),
            )
            t.nodes[nid] = node

        # Rebuild children_by_norm exact-match fast-path.
        for parent in t.nodes.values():
            for cid in parent.children_ids:
                child = t.nodes.get(cid)
                if child is None or not child.representative_norm:
                    continue
                parent.children_by_norm[child.representative_norm] = cid
        # Defensive: cold-start dumps from old merge scripts can contain
        # parent_id cycles or stale child entries. Repair before returning
        # so downstream code (path_queries, prefix_text, selection) sees a
        # well-formed tree. See project_mcts_branching_status — cycles
        # historically froze training before path_queries had its hard cap.
        t.validate_and_repair()
        return t

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SemanticTree":
        """Reconstruct a tree from `to_dict` output.

        Transient state (state_index, next_turn) resets to -1 on load by design
        — see module docstring. children_by_norm is rebuilt from each child's
        variant_norms_seen so exact-match fast-path survives reload for every
        merged variant, not just the representative.
        """
        t = cls(
            question_id=d["question_id"],
            question=d["question"],
            sim_threshold=d.get("sim_threshold", 0.85),
            match_mode=d.get("match_mode", "semantic"),
            level=d.get("level"),
            embed_dim=d.get("embed_dim"),
        )
        # Replace the auto-created root so we can re-key node ids exactly.
        t.nodes = {}
        t._next_idx = d.get("n_nodes", 0)
        t.root_id = d["root_id"]
        for nid, nd in d["nodes"].items():
            node = SemanticTreeNode(
                node_id=nid,
                depth=nd["depth"],
                parent_id=nd["parent_id"],
                representative_query=nd.get("representative_query"),
                representative_norm=nd.get("representative_norm"),
                representative_embedding=None,  # loaded separately via embeddings_load
                query_variants=list(nd.get("query_variants", [])),
                variant_norms_seen=list(nd.get("variant_norms_seen", [])),
                visit_count=int(nd.get("visit_count", 0)),
                value_sum=float(nd.get("value_sum", 0.0)),
                value_sumsq=float(nd.get("value_sumsq", 0.0)),
                score_sum=float(nd.get("score_sum", 0.0)),
                score_sumsq=float(nd.get("score_sumsq", 0.0)),
                children_ids=list(nd.get("children", [])),
                state_index=-1,  # transient, reset on load
                next_turn=-1,  # transient, reset on load
                is_terminal=bool(nd.get("is_terminal", False)),
            )
            t.nodes[nid] = node
        # Reconstruct each node's children_by_norm. variant_norms_seen now persists,
        # so every merged paraphrase regains its exact-match fast path.
        for parent in t.nodes.values():
            for cid in parent.children_ids:
                child = t.nodes.get(cid)
                if child is None:
                    continue
                norms_for_child = list(child.variant_norms_seen)
                if (
                    child.representative_norm
                    and child.representative_norm not in norms_for_child
                ):
                    norms_for_child.append(child.representative_norm)
                for vn in norms_for_child:
                    if vn:
                        parent.children_by_norm[vn] = cid
        # Defensive repair: same rationale as from_coldstart_dict.
        t.validate_and_repair()
        return t
