from __future__ import annotations
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import numpy as np
from .continuation import (
    ContinuationPlan,
    DiverseSelectResult,
    GeneratedContinuation,
    build_round2_records,
)
from .critic_v import (
    PredictValuesFn,
    batch_predict_v,
    branchable_node_ids,
    collect_v_requests,
)
from .e5_encoder import E5Encoder, EncoderLike, build_encoder
from .embed_cache import EmbedCache
from .selection import SelectedNode, summarize_selection
from .tree_store import QuestionTreeStore, RolloutRecord
from .question_budget import (
    MODES as QUESTION_BUDGET_MODES,
    select_question_budget_nodes,
)


@dataclass
class MctsBranchingConfig:
    """All knobs in one place; trainer maps from OmegaConf via `from_dict`."""

    enabled: bool = False
    disk_root: str = "outputs/trees/default_run/"
    embed_cache_path: Optional[str] = None
    encoder_model_path: str = "intfloat/e5-base-v2"
    encoder_device: str = "cpu"
    match_mode: str = "semantic"
    sim_threshold: float = 0.85
    max_in_memory_trees: int = 4096
    failure_score_threshold: float = 0.8
    critic_target_source: str = "blended"
    critic_target_min_visit: int = 1
    return_stats_scope: str = "history"
    critic_target_current_weight: float = 0.8
    evolution_enabled: bool = False
    evolution_min_visit: int = 2
    fixed_question_budget: int = 0
    selection_mode: str = "question_medium_two_rounds_root"
    branches_per_node: int = 1
    async_tree_flush: bool = False
    require_branchable: bool = True
    warmstart_paths: List[str] = field(default_factory=list)
    warmstart_eager_embed: bool = False

    def __post_init__(self) -> None:
        if (
            self.return_stats_scope != "history"
            or self.critic_target_source != "blended"
            or self.critic_target_current_weight != 0.8
            or (self.selection_mode not in QUESTION_BUDGET_MODES)
        ):
            raise ValueError("Only persistent APVT with alpha=0.8 is supported")
        if self.branches_per_node != 1:
            raise ValueError("Invalid TreePPO branch budget")
        if self.critic_target_source == "blended":
            weight = float(self.critic_target_current_weight)
            if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
                raise ValueError(
                    "critic_target_current_weight must be finite and in [0, 1] when critic_target_source='blended'"
                )
            if int(self.critic_target_min_visit) < 1:
                raise ValueError(
                    "critic_target_min_visit must be >= 1 when critic_target_source='blended'"
                )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MctsBranchingConfig":
        kwargs = {
            f.name: d[f.name] for f in cls.__dataclass_fields__.values() if f.name in d
        }
        if "warmstart_paths" in kwargs and kwargs["warmstart_paths"] is not None:
            kwargs["warmstart_paths"] = [str(p) for p in kwargs["warmstart_paths"]]
        return cls(**kwargs)


def _v3_prefix(question: str, queries: Sequence[str]) -> str:
    """Critic v3 action-only prefix from RAW trajectory queries (no tree lookup):
    ``<question>{q}</question><search>q1</search>...<search>qk</search>``. Matches
    ``SemanticTree.prefix_text(format_version='v3')`` but built straight from the
    rollout's own search list so it is unaffected by semantic merging."""
    q = (question or "").strip()
    body = "".join((f"<search>{s}</search>" for s in queries))
    return f"<question>{q}</question>{body}"


class MctsBranchingPlugin:
    """Encapsulates all MCTS-branching state and the 5 lifecycle methods."""

    def __init__(
        self,
        config: MctsBranchingConfig,
        *,
        tree_store: Optional[QuestionTreeStore] = None,
        encoder: Optional[EncoderLike] = None,
    ) -> None:
        self.config = config
        if tree_store is not None:
            self.tree_store = tree_store
        else:
            if encoder is None:
                encoder = build_encoder(
                    model_path=config.encoder_model_path, device=config.encoder_device
                )
            embed_path = (
                config.embed_cache_path
                or f"{config.disk_root.rstrip('/')}/embed_cache.npz"
            )
            cache = EmbedCache(encoder, persist_path=embed_path)
            self.tree_store = QuestionTreeStore(
                disk_root=config.disk_root,
                embed_cache=cache,
                max_in_memory=config.max_in_memory_trees,
                sim_threshold=config.sim_threshold,
                match_mode=config.match_mode,
            )
        self._n_warmstart_loaded = 0
        if config.warmstart_paths:
            self._n_warmstart_loaded = self.tree_store.load_warmstart_from_jsonl(
                config.warmstart_paths,
                overwrite_existing=False,
                eager_embed=config.warmstart_eager_embed,
            )
        self._touched_qids_this_step: Set[str] = set()
        self._flush_thread: Optional[threading.Thread] = None

    def join_pending_flush(self) -> None:
        """Block until any background tree-flush thread (async_tree_flush) finishes.

        MUST be called before any operation that MUTATES trees or writes them to
        disk (begin_step's clear + ingest, checkpoint snapshot). Between end_step
        and the next such call only tree READS happen, so the flush is race-free.
        """
        t = self._flush_thread
        if t is not None:
            t.join()
            self._flush_thread = None

    def begin_step(self) -> None:
        """Clear transient `state_index` / `next_turn` across all in-memory trees.

        Must be called BEFORE inserting this step's round-1 rollouts, otherwise
        stale per-step pointers from previous steps would survive (see code
        review High 1).
        """
        self.join_pending_flush()
        self._touched_qids_this_step.clear()
        self.tree_store.clear_fresh_states()

    def ingest_round1(
        self,
        records: Sequence[RolloutRecord],
        timing_raw: Optional[Dict[str, float]] = None,
        timer_prefix: str = "",
    ) -> List[List[str]]:
        """Walk round-1 rollouts into per-question trees.

        Returns per-record node-id walks aligned with `records` order. Walks
        feed `plan_round2` (Recovery scoring needs the path each failed rollout
        took).
        """
        self._touched_qids_this_step.update((r.qid for r in records))
        return self.tree_store.update_from_rollouts_with_timing(
            records, timing_raw=timing_raw, timer_prefix=timer_prefix
        )

    def plan_round2(
        self,
        records: Sequence[RolloutRecord],
        walks: Sequence[Sequence[str]],
        v_predictor: PredictValuesFn,
        rng: Optional[np.random.Generator] = None,
        cand_entropy: Optional[Mapping[str, float]] = None,
    ) -> Tuple[
        List[ContinuationPlan], List[SelectedNode], Dict[str, Any], List[Dict[str, Any]]
    ]:
        cfg = self.config
        if len(records) != len(walks):
            raise ValueError(
                f"records and walks must be aligned: {len(records)} vs {len(walks)}"
            )
        failed: Dict[str, List[List[str]]] = {}
        all_walks_by_qid: Dict[str, List[List[str]]] = {}
        per_qid_scores: Dict[str, List[float]] = {}
        per_qid_returns: Dict[str, List[float]] = {}
        qids: Set[str] = set()
        for r, walk in zip(records, walks):
            qids.add(r.qid)
            all_walks_by_qid.setdefault(r.qid, []).append(list(walk))
            per_qid_scores.setdefault(r.qid, []).append(float(r.final_score))
            per_qid_returns.setdefault(r.qid, []).append(float(r.final_return))
            if r.final_score < cfg.failure_score_threshold:
                failed.setdefault(r.qid, []).append(list(walk))
        qids_list = sorted(qids)
        mixed_count = 0
        for qid, scores in per_qid_scores.items():
            has_succ = any((s >= cfg.failure_score_threshold for s in scores))
            has_fail = any((s < cfg.failure_score_threshold for s in scores))
            if has_succ and has_fail:
                mixed_count += 1
        mixed_outcome_rate_r1 = mixed_count / max(len(per_qid_scores), 1)
        candidate_map: Dict[str, List[str]] = {}
        for qid in qids_list:
            ids = branchable_node_ids(self.tree_store, qid)
            if ids:
                candidate_map[qid] = ids
        if cfg.selection_mode not in QUESTION_BUDGET_MODES:
            raise ValueError("Expected the TreePPO question budget")
        if len(records) != len(walks):
            raise ValueError("Missing prefix walks")
        cand_prefixes = []
        cand_meta = []
        for ridx, (rec, walk) in enumerate(zip(records, walks)):
            si_list = rec.state_index_per_search or []
            for k in range(len(rec.search_queries)):
                si = si_list[k] if k < len(si_list) else -1
                if si is None or int(si) < 0:
                    continue
                node_id = walk[k + 1] if k + 1 < len(walk) else walk[-1] if walk else ""
                cand_prefixes.append(
                    _v3_prefix(rec.question_text, rec.search_queries[: k + 1])
                )
                cand_meta.append((rec.qid, f"r{ridx}d{k + 1}", node_id, k + 1, int(si)))
        v_requests = [] if cfg.fixed_question_budget else cand_prefixes
        vlist = (
            [float("nan")] * len(cand_prefixes)
            if cfg.fixed_question_budget
            else list(v_predictor(cand_prefixes))
            if cand_prefixes
            else []
        )
        gen_candidates = [
            (m[0], m[1], m[2], m[3], m[4], float(v)) for m, v in zip(cand_meta, vlist)
        ]
        if len(vlist) != len(cand_meta):
            raise ValueError("Missing critic predictions")
        root_sources = {}
        for i, rec in enumerate(records):
            if rec.qid not in root_sources:
                root_sources[rec.qid] = (
                    self.tree_store.get_or_load(rec.qid).root_id,
                    i,
                )
        picks, sel_summary = select_question_budget_nodes(
            gen_candidates,
            mode=cfg.selection_mode,
            rng=rng,
            root_sources=root_sources,
            fixed_budget=cfg.fixed_question_budget,
        )
        plans = [
            ContinuationPlan(
                qid=p.qid,
                parent_node_id=str(p.components.get("parent_node_id", "")),
                parent_depth=int(p.components.get("depth", 0)),
                parent_state_index=int(p.components.get("state_index", -1)),
                n_to_generate=max(
                    1, int(p.components.get("n_branches", cfg.branches_per_node))
                ),
                temperature=1.0,
                source_index=p.components.get("source_index"),
            )
            for p in picks
        ]
        dump_rows = self._build_selection_dump_rows(records, walks, cand_meta, vlist)
        if cfg.selection_mode in QUESTION_BUDGET_MODES:
            question_info = {p.qid: p.components for p in picks}
            for row in dump_rows:
                info = question_info[row["qid"]]
                for key in ("question_score", "difficulty_tier", "question_budget"):
                    row[key] = info[key]
        summary = summarize_selection(picks)
        summary["n_failed_rollouts"] = sum((len(w) for w in failed.values()))
        summary["n_branchable_qids"] = len(candidate_map)
        summary["n_plans"] = len(plans)
        summary["n_v_requests"] = len(v_requests)
        _depths = []
        _widths = []
        _nnodes = []
        for _qid in per_qid_scores.keys():
            try:
                _tree = self.tree_store.get_or_load(_qid)
            except Exception:
                continue
            if _tree is None or not getattr(_tree, "nodes", None):
                continue
            _level_counts = {}
            _max_depth = 0
            for _n in _tree.nodes.values():
                _d = int(getattr(_n, "depth", 0))
                _level_counts[_d] = _level_counts.get(_d, 0) + 1
                if _d > _max_depth:
                    _max_depth = _d
            _depths.append(_max_depth)
            _widths.append(max(_level_counts.values()) if _level_counts else 0)
            _nnodes.append(len(_tree.nodes))
        if _depths:
            summary["tree_depth_max"] = float(max(_depths))
            summary["tree_depth_min"] = float(min(_depths))
            summary["tree_depth_mean"] = float(sum(_depths) / len(_depths))
            summary["tree_width_max"] = float(max(_widths))
            summary["tree_width_min"] = float(min(_widths))
            summary["tree_width_mean"] = float(sum(_widths) / len(_widths))
            summary["tree_n_nodes_mean"] = float(sum(_nnodes) / len(_nnodes))
            summary["tree_n_trees"] = float(len(_depths))
        summary["mixed_outcome_rate_r1"] = float(mixed_outcome_rate_r1)
        if sel_summary:
            for k, v in sel_summary.items():
                summary[k] = v
        return (plans, picks, summary, dump_rows)

    def _build_selection_dump_rows(
        self,
        records: Sequence[RolloutRecord],
        walks: Sequence[Sequence[str]],
        cand_meta: Sequence[Tuple[str, str, str, int, int]],
        vlist: Sequence[float],
    ) -> List[Dict[str, Any]]:
        """One observation row per raw candidate node (aligned with cand_meta /
        vlist). Fills v_pred, tree_target (merged node value_mean), outcome_mean
        (fresh MC = mean final_return over round-1 rollouts through the node) and
        n_rollouts_through. entropy_mean / entropy_max are set to None here and
        filled later by the trainer once per-token entropy is available. `step` is
        also filled by the trainer.
        """
        cfg = self.config
        min_visit = int(getattr(cfg, "critic_target_min_visit", 1))
        returns_by_node: Dict[Tuple[str, str], List[float]] = {}
        for rec, walk in zip(records, walks):
            si_list = rec.state_index_per_search or []
            for k in range(len(rec.search_queries)):
                si = si_list[k] if k < len(si_list) else -1
                if si is None or int(si) < 0:
                    continue
                node_id = walk[k + 1] if k + 1 < len(walk) else walk[-1] if walk else ""
                returns_by_node.setdefault((rec.qid, node_id), []).append(
                    float(rec.final_return)
                )
        step_n: Dict[Tuple[str, str], int] = {}
        step_s: Dict[Tuple[str, str], float] = {}
        for rec, walk in zip(records, walks):
            for nid in walk:
                key = (rec.qid, nid)
                step_n[key] = step_n.get(key, 0) + 1
                step_s[key] = step_s.get(key, 0.0) + float(rec.final_return)
        rows: List[Dict[str, Any]] = []
        for (qid, uid, node_id, depth, _si), v in zip(cand_meta, vlist):
            tree_target: Optional[float] = None
            mem_n_pre: Optional[int] = None
            mem_v_pre: Optional[float] = None
            try:
                tree = self.tree_store.get_or_load(qid)
                node = tree.get(node_id)
                if node is not None:
                    if int(node.visit_count) >= min_visit:
                        tree_target = float(node.value_mean)
                    n_pre = int(node.visit_count) - int(step_n.get((qid, node_id), 0))
                    s_pre = float(node.value_sum) - float(
                        step_s.get((qid, node_id), 0.0)
                    )
                    mem_n_pre = max(n_pre, 0)
                    mem_v_pre = s_pre / n_pre if n_pre > 0 else None
            except Exception:
                tree_target = None
            outs = returns_by_node.get((qid, node_id), [])
            rows.append(
                {
                    "qid": qid,
                    "uid": uid,
                    "node_id": node_id,
                    "depth": int(depth),
                    "v_pred": float(v) if v is not None and np.isfinite(v) else None,
                    "entropy_mean": None,
                    "entropy_max": None,
                    "tree_target": tree_target,
                    "mem_n_pre": mem_n_pre,
                    "mem_v_pre": mem_v_pre,
                    "outcome_mean": float(sum(outs) / len(outs)) if outs else None,
                    "n_rollouts_through": int(len(outs)),
                    "branch_n": None,
                    "branch_return_mean": None,
                    "was_selected": False,
                }
            )
        return rows

    def ingest_round2(
        self,
        generations: Sequence[GeneratedContinuation],
        rng: Optional[np.random.Generator] = None,
        timing_raw: Optional[Dict[str, float]] = None,
        timer_prefix: str = "",
    ) -> Tuple[List[RolloutRecord], DiverseSelectResult]:
        """Store all sampled continuations in APVT."""
        result = DiverseSelectResult(
            kept=list(generations), under_filled=[], n_rejected_similar=0
        )
        records = build_round2_records(result.kept)
        if records:
            self._touched_qids_this_step.update((r.qid for r in records))
            walks = self.tree_store.update_from_rollouts_with_timing(
                records, timing_raw=timing_raw, timer_prefix=timer_prefix
            )
            result.kept_walks = list(walks)
        return (records, result)

    def end_step(self) -> int:
        """Persist this step's touched dirty trees + embed cache.

        Warm-start loading marks many trees dirty because their native on-disk
        format has not been materialized yet. Flushing all dirty qids every PPO
        step turns the first online step into a huge conversion job. Step-level
        flush only needs qids actually mutated by this step; checkpoint snapshot
        code still calls `tree_store.flush()` directly when a full durable state
        is required.

        With `async_tree_flush`, the per-tree disk write runs on a background thread so
        it overlaps the post-rollout GPU compute; `join_pending_flush()` (called by
        begin_step and the checkpoint snapshot) guarantees it finishes before any tree
        mutation or other flush. Two things keep that thread safe: the embed cache is
        flushed here on the main thread (it has one shared staging path, so it must not
        be written concurrently), and the per-tree write stages under a thread-unique
        name. The main thread can still evict a qid from the tree cache while the thread
        runs, which `flush` handles by skipping any qid that is no longer resident.
        """
        qids = sorted(self._touched_qids_this_step)
        if not getattr(self.config, "async_tree_flush", False):
            return self.tree_store.flush(qids=qids)
        self.join_pending_flush()
        self.tree_store.embed_cache.flush()
        self._flush_thread = threading.Thread(
            target=self.tree_store.flush,
            kwargs={"qids": qids, "also_flush_embed_cache": False},
            name="mcts-tree-flush",
            daemon=True,
        )
        self._flush_thread.start()
        return len(qids)
