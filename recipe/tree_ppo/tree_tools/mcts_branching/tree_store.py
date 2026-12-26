"""Driver-side state container for per-question SemanticTrees.

Lives inside the existing verl-based `TurnCriticPPOTrainer` (no new trainer
class). Responsibilities:
  * Lazy load a question's tree from disk on first access in a PPO step.
  * Hold a bounded LRU of hot trees in memory.
  * Batch-embed all new rollout queries through `EmbedCache` and walk them into
    the right tree.
  * Atomic per-question persistence: `q_{qid}.json` (structure + stats) +
    `q_{qid}.npz` (representative embeddings).
  * Evict dirty entries with a flush, clean entries silently.

Verl coupling: zero. Caller passes RolloutRecord (plain dataclass) parsed from
DataProto upstream. This keeps the store unit-testable without verl.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .embed_cache import EmbedCache
from .semantic_tree import SemanticTree, normalize_query


_SAFE_QID = re.compile(r"[^A-Za-z0-9_.-]")


def _safe_qid(qid: str) -> str:
    """Make `qid` safe to use as a filename component."""
    s = _SAFE_QID.sub("_", str(qid))
    return s if s else "q"


@dataclass
class RolloutRecord:
    """Minimal info needed to insert one rollout into its question's tree.

    Parsed from a DataProto row by the caller. `state_index_per_search` /
    `next_turn_per_search` mirror what `capture_search_prefix_states` produces
    in the existing rollout path; pass [-1, ...] if not captured.

    CONTRACT — round-2 trimming:
      `search_queries` must contain ONLY the searches that occurred AFTER
      `starting_node_id`'s position. Verl branch outputs typically encode the
      parent prefix + new continuation; callers MUST trim before constructing
      the record. Use `RolloutRecord.from_branch_output(...)` to do this safely.
      Failing to trim duplicates the parent path and corrupts the tree.
    """

    qid: str
    question_text: str  # used to lazy-create the tree if missing
    search_queries: List[str]
    final_return: float
    final_score: float
    starting_node_id: Optional[str] = None  # for round-2 continuations
    state_index_per_search: Optional[List[int]] = None
    next_turn_per_search: Optional[List[int]] = None
    is_terminal_at_last: bool = False
    level: Optional[str] = None  # propagated to new trees

    @classmethod
    def from_branch_output(
        cls,
        qid: str,
        question_text: str,
        full_search_queries: List[str],
        starting_node_id: str,
        parent_depth: int,
        final_return: float,
        final_score: float,
        state_index_per_full_search: Optional[List[int]] = None,
        next_turn_per_full_search: Optional[List[int]] = None,
        is_terminal_at_last: bool = False,
        level: Optional[str] = None,
    ) -> "RolloutRecord":
        """Build a round-2 RolloutRecord from a verl branch output.

        `full_search_queries` is the complete decoded search list (parent prefix
        + new continuations). This method slices off the first `parent_depth`
        entries so only the continuations are stored. Same slicing is applied
        to the per-search alignment lists if provided.

        Mirrors the existing offline pattern in
        `recipe/tree_ppo/coldstart/mcts_collect.py` so online and offline trim
        identically.
        """
        if parent_depth < 0:
            raise ValueError(f"parent_depth must be >= 0, got {parent_depth}")
        if parent_depth > len(full_search_queries):
            raise ValueError(
                f"parent_depth={parent_depth} exceeds full_search_queries length "
                f"{len(full_search_queries)}"
            )
        trimmed = list(full_search_queries[parent_depth:])
        si = (
            list(state_index_per_full_search[parent_depth:])
            if state_index_per_full_search is not None
            else None
        )
        nt = (
            list(next_turn_per_full_search[parent_depth:])
            if next_turn_per_full_search is not None
            else None
        )
        return cls(
            qid=qid,
            question_text=question_text,
            search_queries=trimmed,
            final_return=final_return,
            final_score=final_score,
            starting_node_id=starting_node_id,
            state_index_per_search=si,
            next_turn_per_search=nt,
            is_terminal_at_last=is_terminal_at_last,
            level=level,
        )


class QuestionTreeStore:
    def __init__(
        self,
        disk_root: str,
        embed_cache: EmbedCache,
        max_in_memory: int = 4096,
        sim_threshold: float = 0.85,
        match_mode: str = "semantic",
    ) -> None:
        self.disk_root = Path(disk_root)
        self.disk_root.mkdir(parents=True, exist_ok=True)
        self.embed_cache = embed_cache
        self.max_in_memory = int(max_in_memory)
        if match_mode not in {"semantic", "normalized"}:
            raise ValueError(f"Unsupported tree match mode: {match_mode}")
        self.match_mode = match_mode
        self.sim_threshold = float(sim_threshold)
        self._cache: "OrderedDict[str, SemanticTree]" = OrderedDict()
        self._dirty: Set[str] = set()
        # qids loaded from cold-start warmstart whose node embeddings are still
        # missing. Populated lazily on first `update_from_rollouts` touch so we
        # don't pay E5 cost up-front for questions never visited this run.
        self._needs_lazy_embed: Set[str] = set()

    # ---------------- paths ----------------

    def _json_path(self, qid: str) -> Path:
        return self.disk_root / f"q_{_safe_qid(qid)}.json"

    def _npz_path(self, qid: str) -> Path:
        return self.disk_root / f"q_{_safe_qid(qid)}.npz"

    # ---------------- cache primitives ----------------

    def __contains__(self, qid: str) -> bool:
        return qid in self._cache or self._json_path(qid).exists()

    def __len__(self) -> int:
        return len(self._cache)

    def get_or_load(
        self,
        qid: str,
        question_text: Optional[str] = None,
        level: Optional[str] = None,
    ) -> SemanticTree:
        if qid in self._cache:
            self._cache.move_to_end(qid)
            return self._cache[qid]

        json_path = self._json_path(qid)
        if json_path.exists():
            tree = self._load_from_disk(qid)
        else:
            if question_text is None:
                raise ValueError(f"qid={qid} not on disk and no question_text given")
            tree = SemanticTree(
                question_id=qid,
                question=question_text,
                sim_threshold=self.sim_threshold,
                match_mode=self.match_mode,
                level=level,
            )
        self._put(qid, tree)
        return tree

    def _put(self, qid: str, tree: SemanticTree) -> None:
        self._cache[qid] = tree
        self._cache.move_to_end(qid)
        self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        while len(self._cache) > self.max_in_memory:
            old_qid, old_tree = self._cache.popitem(last=False)
            if old_qid in self._dirty:
                self._dump_to_disk(old_qid, old_tree)
                self._dirty.discard(old_qid)

    # ---------------- rollout ingestion ----------------

    def update_from_rollouts(
        self, rollouts: Sequence[RolloutRecord]
    ) -> List[List[str]]:
        """Walk a batch of rollouts (possibly from many questions) into their trees.

        All unique queries across all rollouts are embedded in one EmbedCache
        call to maximize encoder batch utilization. Warm-start trees touched by
        this batch are also lazy-embedded in one cross-question batch before
        insertion, avoiding one encoder call per qid.

        Returns a list of node-id walks aligned with `rollouts` (each walk is the
        list returned by `SemanticTree.insert_rollout`, starting with the
        starting node and including every node visited). Callers can use these
        walks to feed Recovery selection (which needs the path of each failed
        rollout).
        """
        return self.update_from_rollouts_with_timing(rollouts)

    def update_from_rollouts_with_timing(
        self,
        rollouts: Sequence[RolloutRecord],
        timing_raw: Optional[Dict[str, float]] = None,
        timer_prefix: str = "",
    ) -> List[List[str]]:
        """Like `update_from_rollouts`, optionally accumulating sub-timings.

        The store remains trainer-agnostic: timings are plain seconds added to
        `timing_raw` under keys such as `mcts_ingest_lazy_warmstart_embed`.
        """
        if not rollouts:
            return []

        # Collect unique normalized queries for one batched embed call.
        t0 = time.perf_counter()
        all_queries: List[str] = []
        seen: Set[str] = set()
        first_meta_by_qid: Dict[str, Tuple[str, Optional[str]]] = {}
        for r in rollouts:
            first_meta_by_qid.setdefault(r.qid, (r.question_text, r.level))
            for q in r.search_queries:
                n = normalize_query(q)
                if n and n not in seen:
                    seen.add(n)
                    all_queries.append(n)
        self._add_timing(timing_raw, f"{timer_prefix}mcts_ingest_collect_queries", t0)

        if all_queries:
            t0 = time.perf_counter()
            self.embed_cache.encode(all_queries)
            self._add_timing(
                timing_raw, f"{timer_prefix}mcts_ingest_online_query_embed", t0
            )

        # Load each qid once, then batch lazy-embed all warm-start nodes touched
        # by this rollout batch. This is the hot path for cold-start online RL:
        # a batch of 256 questions should pay one encoder call, not 256.
        t0 = time.perf_counter()
        trees_by_qid: Dict[str, SemanticTree] = {}
        for qid, (question_text, level) in first_meta_by_qid.items():
            trees_by_qid[qid] = self.get_or_load(
                qid,
                question_text=question_text,
                level=level,
            )
        self._add_timing(timing_raw, f"{timer_prefix}mcts_ingest_get_or_load", t0)

        lazy_qids = [qid for qid in first_meta_by_qid if qid in self._needs_lazy_embed]
        if lazy_qids:
            t0 = time.perf_counter()
            self._lazy_embed_warmstart_nodes_batch(
                [(qid, trees_by_qid[qid]) for qid in lazy_qids]
            )
            for qid in lazy_qids:
                self._needs_lazy_embed.discard(qid)
            self._add_timing(
                timing_raw, f"{timer_prefix}mcts_ingest_lazy_warmstart_embed", t0
            )

        # Walk each rollout into its tree.
        t0 = time.perf_counter()
        walks: List[List[str]] = []
        for r in rollouts:
            tree = trees_by_qid[r.qid]
            # The cross-qid preload above can exceed a tiny max_in_memory in
            # unit tests or constrained runs. Promote the target tree back into
            # the LRU immediately before mutating it so dirty eviction/flush
            # semantics remain correct.
            if self._cache.get(r.qid) is not tree:
                self._put(r.qid, tree)
            # Note: an earlier defensive check raised when `search_queries[0]`
            # normalised-equal `parent.representative_norm`, on the theory that
            # the caller had forgotten to trim parent prefix off. That check
            # turned out to produce false positives in PPO smoke v7: with
            # warmstart trees + a base actor that's near-deterministic on some
            # prompts, the actor legitimately reproduces the parent node's
            # query verbatim as its first continuation search. The trim
            # contract is now enforced by `RolloutRecord.from_branch_output`,
            # so the belt-and-suspenders check has been removed. Legitimate
            # repeated queries get absorbed by the exact-norm fast path /
            # semantic-merge — the tree handles this naturally.
            if r.search_queries:
                embs = self.embed_cache.encode(r.search_queries)
            else:
                embs = np.zeros((0, self.embed_cache.embed_dim), dtype=np.float32)
            walked = tree.insert_rollout(
                search_queries=list(r.search_queries),
                search_embeddings=embs,
                final_return=r.final_return,
                final_score=r.final_score,
                starting_node_id=r.starting_node_id,
                state_index_per_search=r.state_index_per_search,
                next_turn_per_search=r.next_turn_per_search,
                is_terminal_at_last=r.is_terminal_at_last,
            )
            walks.append(walked)
            self._dirty.add(r.qid)
        self._add_timing(timing_raw, f"{timer_prefix}mcts_ingest_insert_tree", t0)
        return walks

    @staticmethod
    def _add_timing(
        timing_raw: Optional[Dict[str, float]], key: str, start: float
    ) -> None:
        if timing_raw is None:
            return
        timing_raw[key] = timing_raw.get(key, 0.0) + (time.perf_counter() - start)

    # ---------------- persistence ----------------

    def flush(
        self, qids: Optional[Sequence[str]] = None, also_flush_embed_cache: bool = True
    ) -> int:
        """Write trees to disk. Returns number of trees written.

        If `qids` is None, flushes everything currently dirty in cache.
        """
        target = list(qids) if qids is not None else list(self._dirty)
        written = 0
        for qid in target:
            # Single lookup, not `in` + `[]`: with async_tree_flush this runs on a
            # background thread while the main thread can still evict from the cache.
            tree = self._cache.get(qid)
            if tree is None:
                continue
            self._dump_to_disk(qid, tree)
            self._dirty.discard(qid)
            written += 1
        if also_flush_embed_cache:
            self.embed_cache.flush()
        return written

    def _dump_to_disk(self, qid: str, tree: SemanticTree) -> None:
        json_path = self._json_path(qid)
        npz_path = self._npz_path(qid)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        # Writer-unique staging name. atomic-replace alone does not protect a shared
        # `.tmp` path: with async_tree_flush two threads can write the same qid at once
        # and one would publish the other's half-written file.
        stage = f".tmp.{threading.get_ident()}"

        # JSON (structure + stats, no embeddings)
        tmp_json = json_path.with_suffix(json_path.suffix + stage)
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(tree.to_dict(), f, ensure_ascii=False)
        tmp_json.replace(json_path)

        # NPZ (representative embeddings)
        node_ids, matrix = tree.embeddings_dump()
        tmp_npz = npz_path.with_suffix(npz_path.suffix + stage)
        with open(tmp_npz, "wb") as f:
            np.savez(
                f,
                node_ids=np.asarray(node_ids, dtype=object),
                embeddings=matrix
                if matrix.size
                else np.zeros((0, self.embed_cache.embed_dim), dtype=np.float32),
            )
        tmp_npz.replace(npz_path)

    def _load_from_disk(self, qid: str) -> SemanticTree:
        json_path = self._json_path(qid)
        npz_path = self._npz_path(qid)
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            # The json IS the tree; unlike the npz there is nothing to fall back to.
            # Say which file and what to do instead of raising a bare decode error.
            raise RuntimeError(
                f"tree {qid} json at {json_path} is corrupt ({type(e).__name__}: {e}). "
                "Delete that one file to restart this question's tree from empty, or "
                "restore it from the last mcts_state snapshot."
            ) from e
        tree = SemanticTree.from_dict(d)
        if tree.match_mode != self.match_mode:
            raise ValueError(
                f"Tree match mode mismatch for {qid}: "
                f"saved={tree.match_mode}, requested={self.match_mode}; "
                "use a fresh tree directory"
            )
        if npz_path.exists():
            import zipfile

            try:
                data = np.load(npz_path, allow_pickle=True)
                node_ids = [str(x) for x in data["node_ids"].tolist()]
                matrix = data["embeddings"]
            except (EOFError, OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
                # A truncated / empty / corrupt npz (e.g. a 0-byte seed copy or an
                # interrupted async flush on a networked FS) must NOT crash the whole
                # run. Fall back to the json structure with no embeddings and mark the
                # qid for lazy re-embed on next touch (same as the dim-mismatch path).
                import warnings

                warnings.warn(
                    f"tree {qid} npz at {npz_path} is unreadable "
                    f"({type(e).__name__}: {e}); discarding embeddings (structure "
                    f"preserved from json). Mark for lazy re-embed on next touch.",
                    RuntimeWarning,
                )
                self._needs_lazy_embed.add(qid)
                return tree
            if matrix.size and matrix.shape[1] != self.embed_cache.embed_dim:
                import warnings

                warnings.warn(
                    f"tree {qid} npz at {npz_path} has dim={matrix.shape[1]} "
                    f"but current encoder.embed_dim={self.embed_cache.embed_dim}; "
                    f"discarding stale embeddings (structure preserved). Mark for "
                    f"lazy re-embed on next touch.",
                    RuntimeWarning,
                )
                self._needs_lazy_embed.add(qid)
            else:
                tree.embeddings_load(node_ids, matrix)
        return tree

    # ---------------- cold-start warmstart ----------------

    def load_warmstart_from_jsonl(
        self,
        paths: Sequence[str],
        overwrite_existing: bool = False,
        eager_embed: bool = False,
    ) -> int:
        """Load cold-start MCTS trees from one or more JSONL files.

        Each line is one record in the cold-start schema (see
        `SemanticTree.from_coldstart_dict`). Loaded trees go straight into the
        in-memory cache and are marked dirty so the next `flush()` writes them
        to `disk_root` in the SemanticTree native format.

        Embedding strategy:
          * `eager_embed=False` (default): mark each qid in `_needs_lazy_embed`;
            `update_from_rollouts` will batch-encode missing embeddings the
            first time that question is touched online. Amortizes E5 cost over
            actually-visited questions.
          * `eager_embed=True`: batch-encode every node's representative_query
            now, in one pass per file. Use only when memory & encoder time
            permit (e.g. tests with MockEncoder).

        Args:
            paths: list of JSONL file paths.
            overwrite_existing: if True, replace any already-loaded/persisted
                tree for the same qid; if False, skip those qids.
            eager_embed: see above.

        Returns: number of trees loaded.
        """
        loaded = 0
        for path in paths:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"warmstart path not found: {path}")
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    qid = str(rec["question_id"])
                    if not overwrite_existing and qid in self:
                        continue
                    if self.match_mode != "semantic":
                        raise ValueError(
                            "Legacy coldstart dumps cannot verify normalized matching; "
                            "start with fresh ALFWorld trees"
                        )
                    tree = SemanticTree.from_coldstart_dict(
                        rec,
                        sim_threshold=self.sim_threshold,
                    )
                    self._put(qid, tree)
                    self._dirty.add(qid)
                    if eager_embed:
                        self._lazy_embed_warmstart_nodes(tree)
                    else:
                        self._needs_lazy_embed.add(qid)
                    loaded += 1
        return loaded

    def _lazy_embed_warmstart_nodes(self, tree: SemanticTree) -> None:
        """Populate `representative_embedding` for nodes that have a query but
        no embedding (typical for cold-start-loaded trees).

        Encoding goes through `EmbedCache.encode`, which dedupes and caches
        across calls and across questions — repeated queries cost nothing.
        """
        pending_ids: List[str] = []
        pending_queries: List[str] = []
        for nid, node in tree.nodes.items():
            if (
                node.representative_query is not None
                and node.representative_embedding is None
            ):
                pending_ids.append(nid)
                pending_queries.append(node.representative_query)
        if not pending_queries:
            return
        embs = self.embed_cache.encode(pending_queries)
        for nid, emb in zip(pending_ids, embs):
            tree.nodes[nid].representative_embedding = emb.astype(
                np.float32, copy=False
            )
        if tree.embed_dim is None and embs.shape[0] > 0:
            tree.embed_dim = int(embs.shape[-1])

    def _lazy_embed_warmstart_nodes_batch(
        self,
        items: Sequence[Tuple[str, SemanticTree]],
    ) -> None:
        """Populate missing warm-start node embeddings across qids in one call."""
        pending: List[Tuple[SemanticTree, str]] = []
        pending_queries: List[str] = []
        for _qid, tree in items:
            for nid, node in tree.nodes.items():
                if (
                    node.representative_query is not None
                    and node.representative_embedding is None
                ):
                    pending.append((tree, nid))
                    pending_queries.append(node.representative_query)
        if not pending_queries:
            return
        embs = self.embed_cache.encode(pending_queries)
        for (tree, nid), emb in zip(pending, embs):
            tree.nodes[nid].representative_embedding = emb.astype(
                np.float32, copy=False
            )
            if tree.embed_dim is None:
                tree.embed_dim = int(emb.shape[-1])

    # ---------------- transient state lifecycle ----------------

    def clear_fresh_states(self, qids: Optional[Sequence[str]] = None) -> None:
        """Reset transient state_index / next_turn on every in-memory tree.

        Call this at the start of each PPO step BEFORE inserting that step's
        round-1 rollouts. Without this, branchable-node selection sees stale
        indices that point into a previous step's vLLM meta_info.
        """
        targets = list(qids) if qids is not None else list(self._cache.keys())
        for qid in targets:
            tree = self._cache.get(qid)
            if tree is not None:
                tree.clear_fresh_states()

    # ---------------- inspection ----------------

    def in_memory_qids(self) -> List[str]:
        return list(self._cache.keys())

    def dirty_qids(self) -> List[str]:
        return sorted(self._dirty)
