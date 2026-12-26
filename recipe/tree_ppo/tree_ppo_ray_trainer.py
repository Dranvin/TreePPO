"""PPO trainer that uses a Search-only turn-level critic."""

from __future__ import annotations
import hashlib
import json
import os
import re
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any, Dict, Iterable, List, Sequence, Tuple
import numpy as np
import torch
from codetiming import Timer
from omegaconf import open_dict
from tensordict import TensorDict
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    Role,
    apply_kl_penalty,
    compute_advantage as verl_compute_advantage,
    compute_data_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.utils.torch_functional import masked_mean
from verl.utils.seqlen_balancing import (
    get_seqlen_balanced_partitions,
    log_seqlen_unbalance,
)
from recipe.tree_ppo.tree_critic_worker import (
    GENERIC_ACTION_INPUT_SCHEMA,
    LEGACY_CRITIC_INPUT_SCHEMA,
    is_turn_critic_checkpoint,
    load_turn_critic_checkpoint,
    save_turn_critic_checkpoint,
)
from recipe.tree_ppo.tree_critic_worker import build_last_turn_pool_mask
from recipe.tree_ppo.tree_critic_worker import (
    build_constant_warmup_scheduler,
    first_optimizer_lr,
)
from recipe.tree_ppo.eval import RolloutScore, flatten_metrics, summarize_grouped_scores
from recipe.tree_ppo.parsing import parse_search_r1_trajectory
from recipe.tree_ppo.parsing import TurnKind
from recipe.tree_ppo.core_tree_ppo import abnormal_metrics_for_trajectories
from recipe.tree_ppo.core_tree_ppo import (
    compute_turn_advantages,
    compute_turn_gae_advantages,
    token_advantages_from_offsets,
    trajectory_format_valid,
    _overlaps,
)
from recipe.tree_ppo.core_tree_ppo import (
    compute_turn_critic_advantage,
    is_turn_critic_adv_estimator,
)
from recipe.tree_ppo.tree_rollout import GenerationConfig, LLMGenerationManager
from recipe.tree_ppo.tree_rollout import summarize_rollout_records
from recipe.tree_ppo.tree_tools.mcts_branching import (
    snapshot_plugin_state as _mcts_snapshot_plugin_state,
    restore_plugin_state as _mcts_restore_plugin_state,
    GeneratedContinuation,
    MctsBranchingConfig,
    MctsBranchingPlugin,
    RolloutRecord,
)

_ACTIVE_TASK = "search"


def _set_active_task(name: Optional[str]) -> None:
    global _ACTIVE_TASK
    _ACTIVE_TASK = str(name or "search").lower()


def _parse_traj(question, response, excluded_spans=None, **kw):
    if _ACTIVE_TASK == "search":
        return parse_search_r1_trajectory(
            question, response, excluded_spans=excluded_spans, **kw
        )
    from recipe.tree_ppo.tasks import get_task

    return get_task(_ACTIVE_TASK).parse_trajectory(
        question, response, excluded_spans=excluded_spans, **kw
    )


@dataclass
class TurnCriticOutput:
    """Online critic outputs for one PPO batch."""

    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor
    loss_mask: torch.Tensor
    turn_ids: torch.Tensor
    metrics: Dict[str, float]
    case_scores: List[Dict[str, Any]]
    turn_format_mask: torch.Tensor | None = None


@dataclass
class ActorUpdateFilterResult:
    batch: DataProto | None
    kept: int
    dropped: int
    quality_dropped: int = 0
    uncertainty_dropped: int = 0
    alignment_dropped: int = 0
    alignment_added: int = 0
    uncertainty_groups_kept: int = 0
    uncertainty_groups_dropped: int = 0


@dataclass
class PreparedPPOBatch:
    batch: DataProto
    final_scores: torch.Tensor
    final_returns: torch.Tensor
    metrics: Dict[str, float]


_METRIC_KEEP_PREFIXES = (
    "env/",
    "turn_critic/",
    "critic/",
    "memory/",
    "tree_value_memory/",
    "training/",
    "val/",
    "mcts_branching/",
    "format_penalty/",
    "abnormal_trajectory/",
    "timing_s/",
)
_METRIC_KEEP_EXACT = {
    "actor/pg_loss",
    "actor/pg_clipfrac",
    "actor/entropy_loss",
    "actor/ppo_kl",
    "actor/kl_loss",
    "actor/kl_coef",
    "actor/grad_norm",
    "actor/lr",
    "actor/turn_log_ratio_mean_mean",
    "actor/turn_clip_ratio_high",
    "actor/turn_clip_ratio_low",
    "actor/turn_count",
    "actor/turn_ratio_mean",
    "actor/turn_ratio_max",
    "actor/atpo_clip_ratio_low",
    "actor/atpo_clip_ratio_high",
    "actor/is_ratio_fmt_valid_traj_mean",
    "actor/is_ratio_fmt_valid_traj_max",
    "actor/is_ratio_fmt_invalid_traj_mean",
    "actor/is_ratio_fmt_invalid_traj_max",
    "actor/turn_count_fmt_valid_traj",
    "actor/turn_count_fmt_invalid_traj",
    "response_length/mean",
    "response_length/clip_ratio",
    "global_step",
    "global_steps",
    "timing_s/step",
}


def _slim_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Return a filtered metrics dict that drops verbose/legacy keys.

    Keeps env/*, turn_critic/*, critic/*, val/*, mcts_branching/* + a hand-picked
    set of actor / response-length / timing keys. Everything else is dropped to
    cut wandb noise during long training runs.
    """
    out: Dict[str, Any] = {}
    for key, value in metrics.items():
        if key in _METRIC_KEEP_EXACT or any(
            (key.startswith(p) for p in _METRIC_KEEP_PREFIXES)
        ):
            out[key] = value
    return out


def _score_bucket_name(score: float) -> str | None:
    value = float(score)
    if value >= 1.0 - 1e-06:
        return "score1"
    if value >= 0.8 - 1e-06:
        return "score08"
    if value <= 0.2 + 1e-06:
        return "score02_or_lower"
    return None


def _delta_positive_ratio(delta_values: Sequence[float]) -> float:
    if not delta_values:
        return 0.0
    return float(np.mean(np.asarray(delta_values, dtype=np.float64) > 0.0))


def _empty_prefix_value_cache(count: int) -> np.ndarray:
    cache = np.empty(count, dtype=object)
    for idx in range(count):
        cache[idx] = ()
    return cache


def _cached_prefix_values_for_item(
    batch: DataProto, idx: int, expected_count: int
) -> List[float] | None:
    cache = batch.non_tensor_batch.get("turn_critic_cached_prefix_values")
    if not isinstance(cache, np.ndarray) or idx >= len(cache):
        return None
    values = cache[idx]
    if values is None:
        return None
    if isinstance(values, np.ndarray):
        values = values.tolist()
    elif isinstance(values, tuple):
        values = list(values)
    elif not isinstance(values, list):
        return None
    if len(values) != expected_count:
        return None
    return [float(value) for value in values]


def _monotonic_violation_rate(delta_values: Sequence[float]) -> float:
    if not delta_values:
        return 0.0
    return float(np.mean(np.asarray(delta_values, dtype=np.float64) < 0.0))


def _build_case_score_dict(
    prefix_values: Sequence[float],
    critic_turn_scores: Sequence[Dict[str, Any]],
    *,
    final_score: float | None = None,
    success_threshold: float = 0.8,
) -> Dict[str, Any]:
    prefix_values = [float(value) for value in prefix_values]
    delta_values = [
        float(prefix_values[idx] - prefix_values[idx - 1])
        for idx in range(1, len(prefix_values))
    ]
    root_value = float(prefix_values[0]) if prefix_values else None
    final_value = float(prefix_values[-1]) if prefix_values else None
    value_gain = (
        float(final_value - root_value)
        if root_value is not None and final_value is not None
        else None
    )
    success = (
        None if final_score is None else float(final_score) >= float(success_threshold)
    )
    return {
        "critic_prefix_values": prefix_values,
        "critic_delta_values": delta_values,
        "critic_turn_scores": [dict(score) for score in critic_turn_scores],
        "critic_value_mean": float(np.mean(prefix_values)) if prefix_values else None,
        "critic_value_min": float(np.min(prefix_values)) if prefix_values else None,
        "critic_value_max": float(np.max(prefix_values)) if prefix_values else None,
        "critic_value_last": final_value,
        "critic_root_value": root_value,
        "critic_final_prefix_value": final_value,
        "critic_value_gain": value_gain,
        "final_score": None if final_score is None else float(final_score),
        "is_success_rollout": success,
        "score_bucket": None
        if final_score is None
        else _score_bucket_name(float(final_score)),
    }


def _rollout_trend_metrics(
    case_scores: Sequence[Dict[str, Any]], *, success_threshold: float = 0.8
) -> Dict[str, float]:
    success_value_gains: List[float] = []
    failure_value_gains: List[float] = []
    success_positive_ratios: List[float] = []
    failure_positive_ratios: List[float] = []
    success_violation_rates: List[float] = []
    failure_violation_rates: List[float] = []
    bucket_value_gains: Dict[str, List[float]] = {}
    for case in case_scores:
        final_score = case.get("final_score")
        if final_score is None:
            continue
        final_score = float(final_score)
        delta_values = [float(value) for value in case.get("critic_delta_values", [])]
        value_gain = case.get("critic_value_gain")
        if value_gain is None:
            continue
        value_gain = float(value_gain)
        positive_ratio = _delta_positive_ratio(delta_values)
        violation_rate = _monotonic_violation_rate(delta_values)
        if final_score >= float(success_threshold):
            success_value_gains.append(value_gain)
            success_positive_ratios.append(positive_ratio)
            success_violation_rates.append(violation_rate)
        else:
            failure_value_gains.append(value_gain)
            failure_positive_ratios.append(positive_ratio)
            failure_violation_rates.append(violation_rate)
        bucket = case.get("score_bucket") or _score_bucket_name(final_score)
        if bucket is not None:
            bucket_value_gains.setdefault(bucket, []).append(value_gain)
    metrics: Dict[str, float] = {
        "turn_critic/success_rollout_value_gain_mean": _safe_mean(success_value_gains),
        "turn_critic/failure_rollout_value_gain_mean": _safe_mean(failure_value_gains),
        "turn_critic/success_rollout_delta_positive_ratio": _safe_mean(
            success_positive_ratios
        ),
        "turn_critic/failure_rollout_delta_positive_ratio": _safe_mean(
            failure_positive_ratios
        ),
        "turn_critic/success_rollout_monotonic_violation_rate": _safe_mean(
            success_violation_rates
        ),
        "turn_critic/failure_rollout_monotonic_violation_rate": _safe_mean(
            failure_violation_rates
        ),
    }
    for bucket, gains in bucket_value_gains.items():
        metrics[f"turn_critic/{bucket}_value_gain_mean"] = _safe_mean(gains)
    return metrics


def _critic_diagnostic_metrics(
    values: Sequence[float], returns: Sequence[float], turn_advantages: Sequence[float]
) -> Dict[str, float]:
    """Compute lightweight diagnostics from old critic values used for PPO."""
    values_array = np.asarray(values, dtype=np.float64)
    returns_array = np.asarray(returns, dtype=np.float64)
    advantages_array = np.asarray(
        [
            float(getattr(advantage, "advantage", advantage))
            for advantage in turn_advantages
        ],
        dtype=np.float64,
    )
    value_std = float(values_array.std()) if values_array.size else 0.0
    advantage_std = float(advantages_array.std()) if advantages_array.size else 0.0
    if values_array.size != returns_array.size or values_array.size == 0:
        value_return_corr = 0.0
        auc = 0.5
    else:
        return_std = float(returns_array.std())
        if value_std == 0.0 or return_std == 0.0:
            value_return_corr = 0.0
        else:
            value_return_corr = float(np.corrcoef(values_array, returns_array)[0, 1])
        positives = values_array[returns_array > 0.0]
        negatives = values_array[returns_array <= 0.0]
        total_pairs = positives.size * negatives.size
        if total_pairs == 0:
            auc = 0.5
        else:
            wins = 0.0
            for positive in positives:
                wins += float(np.sum(positive > negatives))
                wins += 0.5 * float(np.sum(positive == negatives))
            auc = float(wins / total_pairs)
    return {
        "turn_critic/value_std": value_std,
        "turn_critic/value_return_corr": value_return_corr,
        "turn_critic/auc": auc,
        "turn_critic/advantage_std": advantage_std,
    }


def _normalize_actor_advantages(
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    mode: str = "none",
    eps: float = 1e-08,
    turn_values: Sequence[float] | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Normalize actor advantages before PPO loss without changing critic returns."""
    mode = str(mode or "none").lower()
    if mode in {"false", "0", "no"}:
        mode = "none"
    if mode in {"true", "1", "yes"}:
        mode = "token"
    if mode not in {"none", "token", "turn"}:
        raise ValueError(
            f"Unsupported trainer.turn_advantage_normalization={mode!r}; expected one of: none, token, turn"
        )
    active_mask = loss_mask > 0
    active_count = int(active_mask.sum().item())
    metrics: Dict[str, float] = {"turn_critic/actor_advantage_normalization_std": 0.0}
    if mode == "none" or active_count <= 1:
        return (advantages, metrics)
    if mode == "turn":
        stat_values = torch.tensor(
            [float(value) for value in turn_values or []],
            dtype=advantages.dtype,
            device=advantages.device,
        )
        stat_count = int(stat_values.numel())
        if stat_count <= 1:
            return (advantages, metrics)
        mean = stat_values.mean()
        var = stat_values.var(unbiased=True)
        metrics["turn_critic/actor_advantage_normalization_count"] = float(stat_count)
        metrics["turn_critic/actor_advantage_raw_mean"] = float(mean.detach().cpu())
    else:
        active_values = advantages[active_mask]
        mean = active_values.mean()
        var = active_values.var(unbiased=True)
        metrics["turn_critic/actor_advantage_normalization_count"] = float(active_count)
        metrics["turn_critic/actor_advantage_raw_mean"] = float(mean.detach().cpu())
    std = torch.sqrt(var + float(eps))
    if not bool(torch.isfinite(std).item()) or float(std.detach().cpu()) <= 0.0:
        return (advantages, metrics)
    normalized = advantages.clone()
    normalized[active_mask] = (normalized[active_mask] - mean) / std
    metrics["turn_critic/actor_advantage_normalization_std"] = float(std.detach().cpu())
    return (normalized, metrics)


def _turn_advantage_normalization_config(owner: Any) -> Tuple[str, float]:
    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    if cfg is None:
        return ("none", 1e-08)
    mode = str(cfg.get("turn_advantage_normalization", "none"))
    eps = float(cfg.get("turn_advantage_normalization_eps", 1e-08))
    return (mode, eps)


def _critic_target_source_config(owner: Any) -> str:
    """Return the legacy MCTS critic-target mode for diagnostics."""
    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    if cfg is None or not hasattr(cfg, "get"):
        return "rollout"
    mcts = cfg.get("mcts_branching", None)
    if mcts is None or not hasattr(mcts, "get"):
        return "rollout"
    return str(mcts.get("critic_target_source", "rollout"))


def _blended_critic_target(
    *,
    rollout_return: float,
    node_value_sum: float,
    node_visit_count: int,
    owned_by_rollout: bool,
    current_weight: float,
    min_history_visits: int,
) -> Optional[float]:
    """Build one de-leaked current/tree critic target.

    The semantic tree has already ingested the current PPO step.  For a walk
    entry owned by this rollout, its return is therefore present once in the
    node sufficient statistics and must be removed before the historical mean
    is formed.  Inherited branch-prefix entries were not written by this
    rollout, so their node statistics are already leave-one-out.

    ``None`` means that no independent tree history remains; the existing
    consumer then falls back to the rollout return.  This preserves an exact
    one-loss path: the only value loss is the usual clipped MSE against the
    returned scalar target.
    """
    alpha = float(current_weight)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("current_weight must be finite and in [0, 1]")
    min_visits = int(min_history_visits)
    if min_visits < 1:
        raise ValueError("min_history_visits must be >= 1")
    count = int(node_visit_count)
    value_sum = float(node_value_sum)
    current = float(rollout_return)
    if owned_by_rollout:
        history_count = count - 1
        history_sum = value_sum - current
    else:
        history_count = count
        history_sum = value_sum
    if history_count < min_visits:
        return None
    history_mean = history_sum / float(history_count)
    if not np.isfinite(history_mean):
        return None
    return alpha * current + (1.0 - alpha) * history_mean


def _prefix_gradient_mode_config(owner):
    return "replay_all"


def _perq_gradient_average_enabled(owner: Any) -> bool:
    """Whether GRPO-style per-question gradient averaging is on.

    CONFIG-AUTHORITATIVE. ``trainer.turn_advantage_perq_equalize`` is the source of
    truth (read exactly like every other ``turn_advantage_*`` setting, from
    ``owner.trainer_config``). The env var ``TURN_ADVANTAGE_PERQ_EQUALIZE`` is only a
    fallback for contexts that lack the config, and if it EXPLICITLY DISAGREES with the
    config we **fail loud** rather than silently pick one.

    Why: previously env was read FIRST, so ``run_treeppo.sh``'s ``:-False`` env default
    could silently override ``++trainer.turn_advantage_perq_equalize=true`` and disable
    perq (the ~step150 collapse fix) despite the config saying True — this happened to the
    norepl dyn_n2 run. Fail-loud makes any script/YAML drift impossible to miss.
    """
    import os

    def _truthy(x: Any) -> bool:
        if isinstance(x, str):
            return x.strip().lower() in {"true", "1", "yes", "on"}
        return bool(x)

    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    cfg_raw = cfg.get("turn_advantage_perq_equalize", None) if cfg is not None else None
    cfg_b = _truthy(cfg_raw) if cfg_raw is not None else None
    env_raw = os.environ.get("TURN_ADVANTAGE_PERQ_EQUALIZE")
    env_b = _truthy(env_raw) if env_raw is not None and env_raw != "" else None
    if cfg_b is not None and env_b is not None and (cfg_b != env_b):
        raise ValueError(
            f"perq (turn_advantage_perq_equalize) config/env MISMATCH: config={cfg_raw!r} -> {cfg_b}, env TURN_ADVANTAGE_PERQ_EQUALIZE={env_raw!r} -> {env_b}. Config is authoritative; align scripts/train.sh + run_treeppo.sh export with the YAML (or unset the env) so per-question gradient averaging is not silently toggled."
        )
    if cfg_b is not None:
        return cfg_b
    if env_b is not None:
        return env_b
    return False


def _equalize_advantages_per_question(
    advantages: torch.Tensor, batch: Any, *, group_key: str = "index"
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """GRPO-style per-question gradient averaging (folded into advantages).

    The actor loss aggregates as ``(1/N) sum_i L_i`` — every trajectory ROW weighted
    equally (``core_tree_ppo._seq_mean_token_mean`` per row, then
    ``loss = policy_loss / gradient_accumulation`` in the actor update; equivalent
    because ``ppo_mini % ppo_micro == 0`` is asserted and ``use_dynamic_bsz`` is
    rejected, so every micro-batch holds the same number of rows).
    With uneven per-question branch budgets a few heavily-branched questions then
    dominate the gradient. Because the PPO surrogate is positively homogeneous in the
    advantage (the clip acts on the ratio, not on A: for ``c>0``,
    ``max(-cA r, -cA clip(r)) = c * max(-A r, -A clip(r))``), scaling row ``i`` of
    question ``q`` by ``c_q = N / (Q * N_q)`` turns the effective loss into
    ``(1/Q) sum_q (1/N_q) sum_{i in q} L_i`` — average WITHIN a question, then ACROSS
    questions, exactly like GRPO's constant group size. Mean-preserving
    (``mean_i c_{q(i)} = 1``) so the overall gradient scale / effective LR is
    unchanged. Applied at full-batch scope, so it is transparent to micro-batch
    splitting. Questions with fewer rollouts (e.g. a hard qid that got 0 branches)
    get each row up-weighted, so every question still contributes equally.
    """
    metrics: Dict[str, float] = {}
    n = int(advantages.size(0))
    groups = _group_indices_by_prompt(batch, preferred_key=group_key)
    q = len(groups)
    metrics["actor/perq_equalize_groups"] = float(q)
    if q <= 1 or n <= 1:
        return (advantages, metrics)
    scale = torch.ones(n, dtype=advantages.dtype, device=advantages.device)
    for indices in groups.values():
        nq = len(indices)
        if nq <= 0:
            continue
        c_q = float(n) / (float(q) * float(nq))
        for i in indices:
            if 0 <= i < n:
                scale[i] = c_q
    advantages = advantages * scale.unsqueeze(-1)
    metrics["actor/perq_equalize_scale_min"] = float(scale.min().detach().cpu())
    metrics["actor/perq_equalize_scale_max"] = float(scale.max().detach().cpu())
    metrics["actor/perq_equalize_rows_per_q_mean"] = float(n) / float(q)
    return (advantages, metrics)


def _turn_advantage_estimator_config(owner: Any) -> Tuple[str, float, float]:
    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    if cfg is None:
        return ("mc", 1.0, 1.0)
    estimator = str(cfg.get("turn_advantage_estimator", "mc")).lower()
    gamma = float(cfg.get("turn_gae_gamma", 1.0))
    lam = float(cfg.get("turn_gae_lambda", 1.0))
    return (estimator, gamma, lam)


def _turn_format_turn_penalty_config(owner: Any) -> float:
    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    if cfg is None:
        return 0.0
    return float(cfg.get("turn_format_turn_penalty", 0.0))


def _turn_binary_pm_reward_config(owner: Any) -> bool:
    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    if cfg is None:
        return False
    return bool(cfg.get("turn_binary_pm_reward", False))


def _turn_format_require_think_config(owner: Any) -> bool:
    """Whether a turn must carry a paired <think> to be format-valid.

    Default True (legacy strict format). Set False to make a closed
    <search>/<answer> alone format-valid (drops the <think> requirement).
    """
    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    if cfg is None:
        return True
    return bool(cfg.get("turn_format_require_think", True))


def _compute_configured_turn_advantages(
    owner: Any, parsed, prefix_values, reward: float
):
    estimator, gamma, lam = _turn_advantage_estimator_config(owner)
    if estimator in {"mc", "monte_carlo", "monte-carlo", "prefix_baseline"}:
        return compute_turn_advantages(parsed, prefix_values, reward)
    if estimator in {"gae", "turn_gae", "turn-gae", "td_lambda", "td-lambda"}:
        fmt_pen = _turn_format_turn_penalty_config(owner)
        binary_pm = _turn_binary_pm_reward_config(owner)
        return compute_turn_gae_advantages(
            parsed,
            prefix_values,
            reward,
            gamma=gamma,
            lam=lam,
            format_penalty=fmt_pen,
            binary_pm_reward=binary_pm,
        )
    raise ValueError(
        f"Unsupported trainer.turn_advantage_estimator={estimator!r}; expected 'mc' or 'gae'."
    )


def _branching_success_threshold(owner: Any) -> float:
    cfg = getattr(owner, "trainer_config", None)
    if cfg is None:
        cfg = getattr(owner, "config", None)
    if cfg is None:
        return 0.8
    branching_cfg = cfg.get("branching", {}) if hasattr(cfg, "get") else {}
    return float(branching_cfg.get("success_score_threshold", 0.8))


def _merge_text_spans(spans: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    ordered = sorted(
        ((int(start), int(end)) for start, end in spans if int(end) > int(start))
    )
    if not ordered:
        return []
    merged: List[Tuple[int, int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))
    return merged


def _environment_text_spans_from_offsets(
    offsets: Sequence[Tuple[int, int]], env_loss_mask: torch.Tensor
) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    flat_mask = env_loss_mask.detach().float().cpu().tolist()
    for token_idx, (start, end) in enumerate(offsets[: len(flat_mask)]):
        if float(flat_mask[token_idx]) <= 0.0 and int(end) > int(start):
            spans.append((int(start), int(end)))
    return _merge_text_spans(spans)


def _text_segments_from_token_mask(
    response_text: str, offsets: Sequence[Tuple[int, int]], token_mask: torch.Tensor
) -> List[Dict[str, Any]]:
    spans: List[Tuple[int, int]] = []
    flat_mask = token_mask.detach().float().cpu().tolist()
    for token_idx, (start, end) in enumerate(offsets[: len(flat_mask)]):
        if float(flat_mask[token_idx]) > 0.0 and int(end) > int(start):
            spans.append((int(start), int(end)))
    segments: List[Dict[str, Any]] = []
    for start, end in _merge_text_spans(spans):
        segments.append(
            {"start": int(start), "end": int(end), "text": response_text[start:end]}
        )
    return segments


def _reorder_per_example_meta_info(
    meta_info: Dict[str, Any], indices: torch.Tensor, batch_size: int
) -> None:
    indices_np = indices.detach().cpu().numpy()
    indices_list = [int(item) for item in indices_np.tolist()]
    for key, value in list(meta_info.items()):
        if isinstance(value, torch.Tensor) and value.shape[:1] == (batch_size,):
            meta_info[key] = value[indices.to(value.device)]
        elif isinstance(value, np.ndarray) and value.shape[:1] == (batch_size,):
            meta_info[key] = value[indices_np]
        elif isinstance(value, list) and len(value) == batch_size:
            meta_info[key] = [value[item] for item in indices_list]
        elif isinstance(value, tuple) and len(value) == batch_size:
            meta_info[key] = tuple((value[item] for item in indices_list))


def _safe_std(values: Sequence[float]) -> float:
    values_array = np.asarray(values, dtype=np.float64)
    return float(values_array.std()) if values_array.size else 0.0


def _safe_mean(values: Sequence[float]) -> float:
    values_array = np.asarray(values, dtype=np.float64)
    return float(values_array.mean()) if values_array.size else 0.0


def _valid_action_metrics(batch: DataProto, prefix: str) -> Dict[str, float]:
    count = len(batch)
    turns_stats = np.asarray(
        batch.meta_info.get("turns_stats", [0] * count), dtype=np.float64
    )
    valid_action_stats = np.asarray(
        batch.meta_info.get("valid_action_stats", [0] * count), dtype=np.float64
    )
    valid_search_stats = np.asarray(
        batch.meta_info.get("valid_search_stats", [0] * count), dtype=np.float64
    )
    denominator = np.maximum(turns_stats, 1.0)
    per_trajectory_ratio = valid_action_stats / denominator
    total_turns = float(turns_stats.sum())
    total_valid_actions = float(valid_action_stats.sum())
    return {
        f"{prefix}/number_of_actions": _safe_mean(turns_stats),
        f"{prefix}/number_of_valid_action": _safe_mean(valid_action_stats),
        f"{prefix}/ratio_of_valid_action": total_valid_actions / total_turns
        if total_turns > 0.0
        else 0.0,
        f"{prefix}/trajectory_valid_action_ratio_mean": _safe_mean(
            per_trajectory_ratio
        ),
        f"{prefix}/all_valid_action_trajectory_ratio": float(
            np.mean(per_trajectory_ratio >= 1.0)
        )
        if per_trajectory_ratio.size
        else 0.0,
        f"{prefix}/number_of_valid_search": _safe_mean(valid_search_stats),
    }


def _response_length_metrics(batch: DataProto, threshold: int) -> Dict[str, float]:
    """Response-length tail + the drop rate the overlong filter would see.

    `actor_update_max_response_length` defaults to 0 (off) because a threshold below
    the healthy tail silently halves the actor batch. Read p95/p99 from a good run,
    set the threshold above them, then watch `actor/overlong_frac`.
    """
    width = batch.batch["responses"].shape[-1]
    lengths = batch.batch["attention_mask"][:, -width:].sum(dim=-1).float()
    out = {
        "actor/response_length_p95": float(torch.quantile(lengths, 0.95).item()),
        "actor/response_length_p99": float(torch.quantile(lengths, 0.99).item()),
    }
    if threshold > 0:
        out["actor/overlong_frac"] = float((lengths > threshold).float().mean().item())
    return out


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _non_tensor_group_key(
    batch: DataProto, idx: int, preferred_key: str = "index"
) -> str:
    """Return a stable prompt-level group key for repeated rollout samples."""
    for key in (preferred_key, "index", "uid", "question"):
        if key in batch.non_tensor_batch:
            value = batch.non_tensor_batch[key][idx]
            return str(value.item() if hasattr(value, "item") else value)
    return str(idx)


def _group_indices_by_prompt(
    batch: DataProto, preferred_key: str = "index"
) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for idx in range(len(batch)):
        groups.setdefault(_non_tensor_group_key(batch, idx, preferred_key), []).append(
            idx
        )
    return groups


def _reward_dispersion_metrics(
    batch: DataProto,
    final_scores: torch.Tensor,
    final_returns: torch.Tensor,
    group_key: str = "index",
    success_threshold: float = 0.5,
) -> Dict[str, float]:
    """RAGEN-style prompt-group reward statistics for n_agent rollouts."""
    scores = final_scores.detach().float().cpu().numpy().astype(np.float64)
    returns = final_returns.detach().float().cpu().numpy().astype(np.float64)
    success = returns > success_threshold
    groups = _group_indices_by_prompt(batch, preferred_key=group_key)
    score_means: List[float] = []
    score_stds: List[float] = []
    all_success = 0
    all_fail = 0
    mixed_outcome = 0
    comparable_groups = 0
    for indices in groups.values():
        if len(indices) <= 1:
            continue
        comparable_groups += 1
        group_scores = scores[indices]
        group_success = success[indices]
        score_means.append(float(group_scores.mean()))
        score_stds.append(float(group_scores.std()))
        if bool(np.all(group_success)):
            all_success += 1
        elif bool(np.all(~group_success)):
            all_fail += 1
        else:
            mixed_outcome += 1
    denominator = max(comparable_groups, 1)
    return {
        "critic/score/std": _safe_std(scores),
        "question/group_count": float(len(groups)),
        "question/score_mean_mean": _safe_mean(score_means),
        "question/score_mean_std": _safe_std(score_means),
        "question/score_std_mean": _safe_mean(score_stds),
        "question/score_std_max": float(max(score_stds)) if score_stds else 0.0,
        "question/all_success_ratio": float(all_success / denominator),
        "question/all_fail_ratio": float(all_fail / denominator),
        "question/mixed_outcome_ratio": float(mixed_outcome / denominator),
    }


def _masked_response_sums(batch: DataProto, key: str) -> torch.Tensor:
    tensor = batch.batch[key].float()
    width = tensor.shape[-1]
    mask = batch.batch["attention_mask"][:, -width:].to(
        device=tensor.device, dtype=tensor.dtype
    )
    return (tensor * mask).sum(dim=-1)


def _check_actor_batch_finite(batch: DataProto, *, where: str) -> None:
    """Fail fast if a tensor entering the actor PPO update is non-finite.

    Catches the failure mode where a corrupted critic produces NaN/Inf
    advantages or returns that would silently poison actor weights at
    `optimizer.step()` — once the actor is poisoned, vLLM emits token id 0
    (`!`) for every sample and the run is unrecoverable.

    Concrete trigger we hit (code P1, 2026-05-20): legacy cold-start critic
    checkpoint silently failed to load — `is_turn_critic_checkpoint` did not
    recognise the `pytorch_model.bin + value_head_config.json` layout, so
    `SearchOnlyCritic` ended up with a randomly-initialised Qwen2.5-3B
    backbone, critic outputs were garbage, advantages/returns turned NaN,
    and the actor update wrote NaN weights to vLLM.

    Checked fields: `advantages`, `returns`, `values`, `old_log_probs` — any
    of which feeding into the PPO loss as non-finite makes the loss NaN.
    """
    bad: List[str] = []
    tensors = batch.batch if hasattr(batch, "batch") and batch.batch is not None else {}
    for key in ("advantages", "returns", "values", "old_log_probs", "ref_log_prob"):
        if key not in tensors:
            continue
        t = tensors[key]
        if not torch.is_tensor(t) or not torch.is_floating_point(t):
            continue
        if not torch.isfinite(t).all():
            n_nan = int(torch.isnan(t).sum().item())
            n_inf = int(torch.isinf(t).sum().item())
            bad.append(f"{key}(nan={n_nan},inf={n_inf},numel={int(t.numel())})")
    if bad:
        raise RuntimeError(
            f"[finite_guard:{where}] actor update batch contains non-finite values: "
            + "; ".join(bad)
            + ". Refusing to step actor — would corrupt weights and cause vLLM to emit token-0 (`!`) for every subsequent sample. Most likely the critic outputs are garbage; check the startup log for 'Some weights of ... were not initialized' (silent ckpt-load failure) or for NaN in earlier turn_critic/value_loss metrics."
        )


def _actor_train_token_metrics(batch: DataProto) -> Dict[str, float]:
    """Summarize actor-training tensors on tokens selected by `loss_mask`."""
    if "loss_mask" not in batch.batch or "advantages" not in batch.batch:
        return {}
    advantages = batch.batch["advantages"].detach().float()
    width = advantages.shape[-1]
    response_attention = batch.batch["attention_mask"][:, -width:].to(
        device=advantages.device, dtype=torch.bool
    )
    loss_mask = batch.batch["loss_mask"][:, -width:].to(
        device=advantages.device, dtype=torch.bool
    )
    active_mask = loss_mask & response_attention
    active_count = int(active_mask.sum().item())
    response_count = int(response_attention.sum().item())
    metrics = {
        "actor/train_tokens/count": float(active_count),
        "actor/train_tokens/coverage": float(active_count / max(response_count, 1)),
    }
    if active_count == 0:
        return metrics
    active_advantages = advantages[:, -width:][active_mask]
    metrics.update(
        {
            "actor/train_advantages/mean": float(
                active_advantages.mean().detach().cpu()
            ),
            "actor/train_advantages/max": float(active_advantages.max().detach().cpu()),
            "actor/train_advantages/min": float(active_advantages.min().detach().cpu()),
            "actor/train_advantages/std": _safe_std(active_advantages.cpu().numpy()),
        }
    )
    if "returns" in batch.batch:
        active_returns = (
            batch.batch["returns"].detach().float()[:, -width:][active_mask]
        )
        metrics.update(
            {
                "actor/train_returns/mean": float(active_returns.mean().detach().cpu()),
                "actor/train_returns/max": float(active_returns.max().detach().cpu()),
                "actor/train_returns/min": float(active_returns.min().detach().cpu()),
                "actor/train_returns/std": _safe_std(active_returns.cpu().numpy()),
            }
        )
    if "values" in batch.batch:
        active_values = batch.batch["values"].detach().float()[:, -width:][active_mask]
        metrics.update(
            {
                "actor/train_values/mean": float(active_values.mean().detach().cpu()),
                "actor/train_values/max": float(active_values.max().detach().cpu()),
                "actor/train_values/min": float(active_values.min().detach().cpu()),
                "actor/train_values/std": _safe_std(active_values.cpu().numpy()),
            }
        )
    return metrics


def _select_rollout_case_indices(
    case_summaries: Sequence[Dict[str, Any]],
    positive_count: int = 5,
    low_reward_count: int = 5,
    low_reward_threshold: float = 0.2,
) -> List[int]:
    """Select high-turn successful and low-reward rollout examples."""
    positives = [
        (idx, case)
        for idx, case in enumerate(case_summaries)
        if bool(case.get("success", False))
        or float(case.get("final_return", 0.0)) >= 1.0
    ]
    low_rewards = [
        (idx, case)
        for idx, case in enumerate(case_summaries)
        if float(case.get("reward", 0.0)) <= low_reward_threshold
    ]
    positives.sort(key=lambda item: (-int(item[1].get("turn_count", 0)), item[0]))
    low_rewards.sort(
        key=lambda item: (
            -int(item[1].get("turn_count", 0)),
            float(item[1].get("reward", 0.0)),
            item[0],
        )
    )
    selected = [idx for idx, _ in positives[:positive_count]]
    selected.extend(
        (idx for idx, _ in low_rewards[:low_reward_count] if idx not in selected)
    )
    return selected


class _DecodeHelpers:
    def _decode_response(self, batch: DataProto, idx: int) -> str:
        text, _offsets = self._decode_response_with_offsets(batch, idx)
        return text

    def _decode_response_with_offsets(self, batch: DataProto, idx: int):
        response_width = batch.batch["responses"].shape[-1]
        response_mask = batch.batch["attention_mask"][idx, -response_width:].bool()
        valid_ids = batch.batch["responses"][idx][response_mask]
        pieces = []
        offsets = []
        cursor = 0
        for token_id in valid_ids.detach().cpu().tolist():
            piece = self.actor_tokenizer.decode(
                [int(token_id)], skip_special_tokens=True
            )
            start = cursor
            cursor += len(piece)
            offsets.append((start, cursor))
            pieces.append(piece)
        return ("".join(pieces), offsets)

    def _response_offsets(self, response_text):
        encoded = self.actor_tokenizer(
            response_text, add_special_tokens=False, return_offsets_mapping=True
        )
        return encoded["offset_mapping"]

    def _token_advantages(self, response_text, turn_advantages, offsets=None):
        try:
            if offsets is None:
                offsets = self._response_offsets(response_text)
            return token_advantages_from_offsets(offsets, turn_advantages)
        except Exception:
            from recipe.tree_ppo.core_tree_ppo import TokenAdvantageBatch

            length = len(
                self.actor_tokenizer(response_text, add_special_tokens=False)[
                    "input_ids"
                ]
            )
            adv = torch.zeros(length, dtype=torch.float32)
            mask = torch.zeros(length, dtype=torch.float32)
            vals = torch.zeros(length, dtype=torch.float32)
            turn_ids = torch.zeros(length, dtype=torch.long)
            if turn_advantages:
                adv[:] = float(turn_advantages[0].advantage)
                mask[:] = 1.0
                vals[:] = float(turn_advantages[0].value)
                turn_ids[:] = 1
            return TokenAdvantageBatch(
                advantages=adv, loss_mask=mask, values=vals, turn_ids=turn_ids
            )


class DistributedTurnCritic:
    """Driver-side adapter for the colocated turn critic worker group."""

    def __init__(self, worker_group, actor_tokenizer, trainer_config=None):
        self.worker_group = worker_group
        self.actor_tokenizer = actor_tokenizer
        self.trainer_config = trainer_config

    def _merge_worker_outputs(self, outputs, expected_count: int):
        values = [0.0 for _ in range(expected_count)]
        metrics: Dict[str, float] = {}
        for output in outputs:
            if not output:
                continue
            for idx, value in output.get("items", []):
                values[int(idx)] = float(value)
            if output.get("metrics"):
                metrics.update(
                    {key: float(value) for key, value in output["metrics"].items()}
                )
        return (values, metrics)

    def predict_values(self, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        outputs = self.worker_group.predict_prefixes(list(texts))
        values, _ = self._merge_worker_outputs(outputs, len(texts))
        return values

    def save_checkpoint(self, output_dir: str) -> None:
        self.worker_group.save_checkpoint(output_dir)

    def save_training_state(self, output_dir: str) -> None:
        self.worker_group.save_training_state(os.path.join(output_dir, "turn_critic"))

    def load_training_state(self, input_dir: str) -> None:
        self.worker_group.load_training_state(os.path.join(input_dir, "turn_critic"))

    def build_turn_outputs(
        self,
        batch: DataProto,
        final_returns: torch.Tensor,
        final_scores: torch.Tensor | None = None,
    ) -> TurnCriticOutput:
        response_width = batch.batch["responses"].shape[-1]
        advantages = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)
        returns = torch.zeros_like(advantages)
        values = torch.zeros_like(advantages)
        loss_mask = torch.zeros_like(advantages)
        turn_ids = torch.zeros_like(batch.batch["responses"], dtype=torch.long)
        turn_format_mask = torch.zeros_like(advantages)
        env_loss_mask = (
            batch.batch["info_mask"][:, -response_width:].float()
            if "info_mask" in batch.batch
            else torch.ones_like(advantages, dtype=torch.float32)
        )
        all_prefix_texts: List[str] = []
        all_prefix_returns: List[float] = []
        per_item_prefixes: List[Tuple[int, int]] = []
        parsed_items = []
        prefix_gradient_mode = _prefix_gradient_mode_config(self)
        owned_from_arr = (
            batch.non_tensor_batch.get("mcts_walk_owned_from")
            if hasattr(batch, "non_tensor_batch")
            else None
        )
        replayed_token_total = 0
        actor_token_total = 0
        mc_targets_arr = (
            batch.non_tensor_batch.get("mcts_mc_targets")
            if hasattr(batch, "non_tensor_batch")
            else None
        )
        mc_target_source = _critic_target_source_config(self)
        n_mc_overrides = 0
        n_mc_fallback = 0
        mc_override_target_per_pos: List[Optional[float]] = []
        qids_seen = set()
        qids_with_mc_override = set()
        n_format_valid_traj = 0
        require_think = _turn_format_require_think_config(self)
        _t_decode0 = time.perf_counter()
        for idx in range(len(batch)):
            question = str(batch.non_tensor_batch["question"][idx])
            response_text, offsets = self._decode_response_with_offsets(batch, idx)
            excluded_spans = _environment_text_spans_from_offsets(
                offsets, env_loss_mask[idx]
            )
            reward = float(final_returns[idx].item())
            parsed = _parse_traj(
                question,
                response_text,
                excluded_spans=excluded_spans,
                require_think=require_think,
            )
            parsed_items.append((parsed, response_text, reward, offsets))
            start = len(all_prefix_texts)
            all_prefix_texts.extend(parsed.prefixes)
            row_targets: Optional[Tuple[Optional[float], ...]] = None
            if mc_targets_arr is not None and idx < len(mc_targets_arr):
                row_targets = mc_targets_arr[idx]
            row_had_mc_override = False
            n_format_valid_traj += int(trajectory_format_valid(parsed.turns))
            for k in range(len(parsed.prefixes)):
                if (
                    row_targets is not None
                    and k < len(row_targets)
                    and (row_targets[k] is not None)
                ):
                    all_prefix_returns.append(float(row_targets[k]))
                    mc_override_target_per_pos.append(float(row_targets[k]))
                    n_mc_overrides += 1
                    row_had_mc_override = True
                else:
                    all_prefix_returns.append(
                        batch.non_tensor_batch["apvt_terminal"][idx]
                    )
                    mc_override_target_per_pos.append(None)
                    n_mc_fallback += 1
            qid = str(_non_tensor_group_key(batch, idx, preferred_key="index"))
            qids_seen.add(qid)
            if row_had_mc_override:
                qids_with_mc_override.add(qid)
            per_item_prefixes.append((start, len(all_prefix_texts)))
        _t_decode_s = time.perf_counter() - _t_decode0
        all_values: List[float] = [0.0 for _ in all_prefix_texts]
        uncached_texts: List[str] = []
        uncached_positions: List[int] = []
        cached_prefix_count = 0
        for idx, (start, end) in enumerate(per_item_prefixes):
            cached_values = _cached_prefix_values_for_item(batch, idx, end - start)
            if cached_values is not None:
                all_values[start:end] = cached_values
                cached_prefix_count += len(cached_values)
                continue
            for pos in range(start, end):
                uncached_texts.append(all_prefix_texts[pos])
                uncached_positions.append(pos)
        if uncached_texts:
            _t_pred0 = time.perf_counter()
            predict_outputs = self.worker_group.predict_prefixes(uncached_texts)
            predicted_values, _ = self._merge_worker_outputs(
                predict_outputs, len(uncached_texts)
            )
            for pos, value in zip(uncached_positions, predicted_values):
                all_values[pos] = float(value)
            _t_predict_s = time.perf_counter() - _t_pred0
        else:
            _t_predict_s = 0.0
        _mc_target_errs = [
            all_values[pos] - target
            for pos, target in enumerate(mc_override_target_per_pos)
            if target is not None
            and np.isfinite(all_values[pos])
            and np.isfinite(target)
        ]
        v_vs_mc_target_mae = (
            float(np.mean([abs(e) for e in _mc_target_errs]))
            if _mc_target_errs
            else None
        )
        v_vs_mc_target_mse = (
            float(np.mean([e * e for e in _mc_target_errs]))
            if _mc_target_errs
            else None
        )
        v_vs_mc_target_cov = float(len(_mc_target_errs))
        mapped_tokens = 0
        mapped_turns = 0
        all_turn_advantages = []
        train_texts: List[str] = []
        train_returns: List[float] = []
        train_old_values: List[float] = []
        normalization_values = []
        case_scores: List[Dict[str, Any]] = []
        estimator, _gae_gamma, _gae_lam = _turn_advantage_estimator_config(self)
        use_gae_targets = estimator in {
            "gae",
            "turn_gae",
            "turn-gae",
            "td_lambda",
            "td-lambda",
        }
        for idx, (parsed, response_text, reward, offsets) in enumerate(parsed_items):
            start, end = per_item_prefixes[idx]
            prefix_values = all_values[start:end]
            turn_advantages = ()
            if not prefix_values:
                case_scores.append(
                    _build_case_score_dict(
                        [],
                        [],
                        final_score=None
                        if final_scores is None
                        else float(final_scores[idx].item()),
                        success_threshold=_branching_success_threshold(self),
                    )
                )
                continue
            row_targets: Optional[Tuple[Optional[float], ...]] = None
            if mc_targets_arr is not None and idx < len(mc_targets_arr):
                row_targets = mc_targets_arr[idx]
            scale = 10.0 if _ACTIVE_TASK == "alfworld" else 1.0
            turn_advantages = _compute_configured_turn_advantages(
                self, parsed, [v / scale for v in prefix_values], reward
            )
            if use_gae_targets:
                for turn in turn_advantages:
                    train_texts.append(parsed.prefixes[int(turn.prefix_index)])
                    pidx = int(turn.prefix_index)
                    if (
                        row_targets is not None
                        and pidx < len(row_targets)
                        and (row_targets[pidx] is not None)
                    ):
                        train_returns.append(float(row_targets[pidx]))
                    else:
                        train_returns.append(
                            float(batch.non_tensor_batch["apvt_terminal"][idx])
                        )
                    train_old_values.append(float(turn.value) * scale)
                if parsed.answer and parsed.prefixes:
                    answer_state = (
                        f"{parsed.prefixes[-1]}\n<answer>{parsed.answer}</answer>"
                    )
                    train_texts.append(answer_state)
                    train_returns.append(
                        float(batch.non_tensor_batch["apvt_terminal"][idx])
                    )
                    train_old_values.append(
                        float(prefix_values[-1]) if prefix_values else float(reward)
                    )
            case_scores.append(
                _build_case_score_dict(
                    prefix_values,
                    [
                        {
                            "turn_index": int(turn_idx),
                            "prefix_index": int(turn.prefix_index),
                            "start": int(turn.start),
                            "end": int(turn.end),
                            "critic_value": float(turn.value),
                            "raw_advantage": float(turn.advantage),
                            "target_return": float(
                                turn.target_return
                                if turn.target_return is not None
                                else reward
                            ),
                        }
                        for turn_idx, turn in enumerate(turn_advantages)
                    ],
                    final_score=None
                    if final_scores is None
                    else float(final_scores[idx].item()),
                    success_threshold=_branching_success_threshold(self),
                )
            )
            row_owned_from = 0
            if owned_from_arr is not None and idx < len(owned_from_arr):
                try:
                    row_owned_from = int(owned_from_arr[idx])
                except (TypeError, ValueError):
                    row_owned_from = 0
            replay_turn_ids = {
                turn_idx + 1
                for turn_idx, turn in enumerate(turn_advantages)
                if int(turn.prefix_index) < row_owned_from
            }
            inherited_turn_ids = (
                replay_turn_ids
                if prefix_gradient_mode == "continuation_only"
                else set()
            )
            all_turn_advantages.extend(turn_advantages)
            normalization_values.extend(
                (
                    float(turn.advantage)
                    for turn_idx, turn in enumerate(turn_advantages)
                    if turn_idx + 1 not in inherited_turn_ids
                )
            )
            mapped_turns += len(turn_advantages) - len(inherited_turn_ids)
            token_batch = self._token_advantages(
                response_text, turn_advantages, offsets=offsets
            )
            length = min(response_width, token_batch.advantages.numel())
            if length == 0:
                continue
            token_mask = token_batch.loss_mask[:length] * env_loss_mask[idx, :length]
            _tok_turn_ids = (
                token_batch.turn_ids[:length].to(dtype=torch.long)
                if token_batch.turn_ids is not None
                else torch.zeros(length, dtype=torch.long)
            )
            if replay_turn_ids:
                replay_mask = torch.zeros(length, dtype=torch.float32)
                for _tid in replay_turn_ids:
                    replay_mask += (_tok_turn_ids == int(_tid)).float()
                replayed_token_total += int(
                    ((replay_mask > 0).float() * token_mask).sum().item()
                )
            actor_token_total += int(token_mask.sum().item())
            if inherited_turn_ids:
                keep = torch.ones(length, dtype=torch.float32)
                for _tid in inherited_turn_ids:
                    keep = keep * (_tok_turn_ids != int(_tid)).float()
                token_mask = token_mask * keep
            token_advantages = token_batch.advantages[:length] * token_mask
            token_values = token_batch.values[:length] * token_mask
            advantages[idx, :length] = token_advantages
            returns[idx, :length] = token_advantages + token_values
            loss_mask[idx, :length] = token_mask
            values[idx, :length] = token_values
            token_turn_ids = (
                token_batch.turn_ids[:length].to(dtype=torch.long)
                if token_batch.turn_ids is not None
                else torch.zeros(length, dtype=torch.long)
            )
            turn_ids[idx, :length] = token_turn_ids * (token_mask > 0).to(
                dtype=torch.long
            )
            traj_format_valid = 1.0 if trajectory_format_valid(parsed.turns) else 0.0
            turn_format_mask[idx, :length] = (
                traj_format_valid * (token_mask > 0).float()
            )
            mapped_tokens += int(token_mask.sum().item())
            uncovered_actor_mask = (
                env_loss_mask[idx, :length]
                * (token_batch.loss_mask[:length] <= 0).float()
            )
            if uncovered_actor_mask.sum().item() > 0:
                fallback_value = float(prefix_values[-1])
                fallback_advantage = float(reward) - fallback_value
                fallback_turn_id = (
                    int(token_turn_ids.max().item()) + 1
                    if token_turn_ids.numel()
                    else 1
                )
                normalization_values.append(fallback_advantage)
                advantages[idx, :length] += uncovered_actor_mask * fallback_advantage
                returns[idx, :length] += uncovered_actor_mask * float(reward)
                values[idx, :length] += uncovered_actor_mask * fallback_value
                loss_mask[idx, :length] += uncovered_actor_mask
                turn_ids[idx, :length] += (
                    uncovered_actor_mask.to(dtype=torch.long) * fallback_turn_id
                )
                mapped_tokens += int(uncovered_actor_mask.sum().item())
        if not use_gae_targets:
            train_texts = list(all_prefix_texts)
            train_returns = list(all_prefix_returns)
            train_old_values = list(all_values)
        if train_texts:
            if _ACTIVE_TASK == "alfworld":
                train_returns = [v * 10.0 for v in train_returns]
            _t_train0 = time.perf_counter()
            train_outputs = self.worker_group.train_prefixes(
                train_texts, train_returns, train_old_values
            )
            _, train_metrics = self._merge_worker_outputs(
                train_outputs, len(train_texts)
            )
            _t_train_s = time.perf_counter() - _t_train0
        else:
            _t_train_s = 0.0
            train_metrics = {
                "turn_critic/value_loss": 0.0,
                "turn_critic/prefix_count": 0.0,
                "turn_critic/value_mean": 0.0,
                "turn_critic/vpred_mean": 0.0,
                "turn_critic/return_mean": 0.0,
                "turn_critic/vf_clipfrac": 0.0,
                "turn_critic/vf_explained_var": 0.0,
                "turn_critic/grad_norm": 0.0,
                "turn_critic/lr": 0.0,
            }
        norm_mode, norm_eps = _turn_advantage_normalization_config(self)
        advantages, normalization_metrics = _normalize_actor_advantages(
            advantages,
            loss_mask,
            mode=norm_mode,
            eps=norm_eps,
            turn_values=normalization_values,
        )
        if _perq_gradient_average_enabled(self):
            advantages, _perq_metrics = _equalize_advantages_per_question(
                advantages, batch
            )
            normalization_metrics.update(_perq_metrics)
        diagnostic_values = train_old_values if train_old_values else all_values
        diagnostic_returns = train_returns if train_returns else all_prefix_returns
        metrics = {
            **train_metrics,
            **abnormal_metrics_for_trajectories([item[0] for item in parsed_items]),
            **_critic_diagnostic_metrics(
                diagnostic_values, diagnostic_returns, all_turn_advantages
            ),
            **_rollout_trend_metrics(
                case_scores, success_threshold=_branching_success_threshold(self)
            ),
            **normalization_metrics,
            "turn_critic/prefix_value_cache_hit_count": float(cached_prefix_count),
            "turn_critic/prefix_value_cache_hit_ratio": float(cached_prefix_count)
            / max(float(len(all_prefix_texts)), 1.0),
            "turn_critic/mapped_turn_count": float(mapped_turns),
            "turn_critic/loss_tokens": float(mapped_tokens),
            "turn_critic/loss_token_coverage": float(mapped_tokens)
            / max(
                float(batch.batch["attention_mask"][:, -response_width:].sum().item()),
                1.0,
            ),
            "turn_critic/prefix_gradient_continuation_only": 1.0
            if prefix_gradient_mode == "continuation_only"
            else 0.0,
            "turn_critic/replayed_actor_tokens": float(replayed_token_total),
            "turn_critic/replayed_actor_token_frac": float(replayed_token_total)
            / max(float(actor_token_total), 1.0),
            "turn_critic/v_vs_mc_target_coverage": v_vs_mc_target_cov,
            "turn_critic/t_decode_parse_s": float(_t_decode_s),
            "turn_critic/t_predict_oldv_s": float(_t_predict_s),
            "turn_critic/t_train_prefixes_s": float(_t_train_s),
            "turn_critic/strict_format_valid_ratio": float(n_format_valid_traj)
            / max(float(len(batch)), 1.0),
            "turn_critic/mc_override_prefix_count": float(n_mc_overrides),
            "turn_critic/mc_fallback_prefix_count": float(n_mc_fallback),
            "turn_critic/mc_override_prefix_ratio": float(n_mc_overrides)
            / max(float(n_mc_overrides + n_mc_fallback), 1.0),
            "turn_critic/mc_n_qids": float(len(qids_seen)),
            "turn_critic/mc_n_qids_with_override": float(len(qids_with_mc_override)),
            "turn_critic/mc_qid_override_ratio": float(len(qids_with_mc_override))
            / max(float(len(qids_seen)), 1.0),
        }
        if v_vs_mc_target_mae is not None:
            metrics["turn_critic/v_vs_mc_target_mae"] = v_vs_mc_target_mae
        if v_vs_mc_target_mse is not None:
            metrics["turn_critic/v_vs_mc_target_mse"] = v_vs_mc_target_mse
        if mc_target_source == "blended":
            metrics["turn_critic/v_vs_blended_target_coverage"] = v_vs_mc_target_cov
            if v_vs_mc_target_mae is not None:
                metrics["turn_critic/v_vs_blended_target_mae"] = v_vs_mc_target_mae
            if v_vs_mc_target_mse is not None:
                metrics["turn_critic/v_vs_blended_target_mse"] = v_vs_mc_target_mse
        return TurnCriticOutput(
            advantages,
            returns,
            values,
            loss_mask,
            turn_ids,
            metrics,
            case_scores,
            turn_format_mask=turn_format_mask,
        )

    def _decode_response(self, batch: DataProto, idx: int) -> str:
        return _DecodeHelpers._decode_response(self, batch, idx)

    def _decode_response_with_offsets(self, batch: DataProto, idx: int):
        return _DecodeHelpers._decode_response_with_offsets(self, batch, idx)

    def _response_offsets(self, response_text):
        return _DecodeHelpers._response_offsets(self, response_text)

    def _token_advantages(self, response_text, turn_advantages, offsets=None):
        return _DecodeHelpers._token_advantages(
            self, response_text, turn_advantages, offsets=offsets
        )


class TurnCriticPPOTrainer(RayPPOTrainer):
    """Search-R1 PPO trainer with local turn-level Qwen critic."""

    def _initialize_tree_value_memory_runtime(self):
        self.tree_value_memory_runtime = None
        self.action_only_critic_runtime = None

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Balance sequence lengths while keeping per-example rollout metadata aligned."""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = attention_mask.view(batch_size, -1).sum(-1).tolist()
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        global_idx = torch.tensor(
            [j for partition in global_partition_lst for j in partition]
        )
        batch.reorder(global_idx)
        _reorder_per_example_meta_info(batch.meta_info, global_idx, batch_size)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst,
            partitions=global_partition_lst,
            prefix=logging_prefix,
        )
        metrics.update(global_balance_stats)

    def init_workers(self):
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {
            pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()
        }
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.ActorRollout],
            config=self.config.actor_rollout_ref,
            role="actor_rollout",
        )
        self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        if self.use_reference_policy:
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls
        turn_critic_backend = str(
            self.config.turn_critic.get("backend", "gpu_colocated")
        )
        if turn_critic_backend == "gpu_colocated":
            import ray
            from recipe.tree_ppo.tree_critic_worker import TurnCriticWorker

            turn_critic_cls = RayClassWithInitArgs(
                cls=ray.remote(TurnCriticWorker), config=self.config.turn_critic
            )
            self.resource_pool_to_cls[resource_pool]["turn_critic"] = turn_critic_cls
        else:
            raise ValueError(
                f"Unsupported turn_critic.backend={turn_critic_backend!r}; only 'gpu_colocated' is supported."
            )
        all_wg = {}
        self.wg_dicts = []
        from verl.single_controller.ray.base import create_colocated_worker_cls

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            self.wg_dicts.append(wg_dict)
        self.use_critic = False
        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()
        if turn_critic_backend == "gpu_colocated":
            self.turn_critic_wg = all_wg["turn_critic"]
            self.turn_critic_wg.init_model()
            self.turn_critic = DistributedTurnCritic(
                self.turn_critic_wg,
                actor_tokenizer=self.tokenizer,
                trainer_config=self.config.trainer,
            )
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()
        mcts_cfg_raw = self.config.trainer.get("mcts_branching", {}) or {}
        if bool(mcts_cfg_raw.get("enabled", False)):
            self.mcts_branching = MctsBranchingPlugin(
                MctsBranchingConfig.from_dict(dict(mcts_cfg_raw))
            )
        else:
            self.mcts_branching = None
        self.tree_value_memory_runtime = None
        self.action_only_critic_runtime = None

    def _mcts_branching_enabled(self) -> bool:
        return getattr(self, "mcts_branching", None) is not None

    def _compute_diagnostic_metrics(self, batch: DataProto) -> Dict[str, float]:
        """Per-step diagnostic: parser / tool-call format error ratio.

        From batch.meta_info["valid_action_stats"] / ["turns_stats"].

        NOTE: critic-V vs target MAE is computed inside
        DistributedTurnCritic.build_turn_outputs (`v_vs_tree_value_mean_*` or
        `v_vs_blended_target_*`), where both V and the exact scalar target are in
        scope. The verl_native path does not stash per-prefix V on the batch, so
        it cannot be reconstructed here.
        """
        out: Dict[str, float] = {}
        turns = batch.meta_info.get("turns_stats")
        valid_actions = batch.meta_info.get("valid_action_stats")
        if (
            turns is not None
            and valid_actions is not None
            and (len(turns) == len(valid_actions))
            and (len(turns) > 0)
        ):
            turns_np = np.asarray(turns, dtype=np.float64)
            valid_np = np.asarray(valid_actions, dtype=np.float64)
            denom = np.maximum(turns_np, 1.0)
            invalid_ratio_per_traj = 1.0 - valid_np / denom
            out["env/parser_error_ratio"] = float(invalid_ratio_per_traj.mean())
            out["env/parser_error_traj_ratio"] = float(
                (invalid_ratio_per_traj > 0).mean()
            )
        return out

    def _sync_actor_kl_loss_coef(
        self, batch: DataProto, metrics: Dict[str, float]
    ) -> None:
        if not self.config.actor_rollout_ref.actor.use_kl_loss:
            return
        kl_cfg = self.config.algorithm.kl_ctrl
        kl_ctrl_type = str(kl_cfg.get("type", "fixed"))
        next_kl_coef = float(self.config.actor_rollout_ref.actor.kl_loss_coef)
        if kl_ctrl_type == "adaptive":
            if not self.use_reference_policy or "ref_log_prob" not in batch.batch:
                raise RuntimeError(
                    "Adaptive actor KL requires a reference policy and ref_log_prob."
                )
            responses = batch.batch["responses"]
            response_length = responses.size(1)
            attention_mask = (
                batch.batch["info_mask"]
                if "info_mask" in batch.batch
                else batch.batch["attention_mask"]
            )
            response_mask = attention_mask[:, -response_length:]
            kld = core_algos.kl_penalty(
                batch.batch["old_log_probs"],
                batch.batch["ref_log_prob"],
                kl_penalty=self.config.algorithm.kl_penalty,
            )
            kld = kld * response_mask
            current_kl = masked_mean(kld, mask=response_mask, axis=-1)
            current_kl = torch.mean(current_kl, dim=0).item()
            batch_size = int(batch.batch.batch_size[0])
            self.kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
            next_kl_coef = float(self.kl_ctrl.value)
            metrics["critic/kl"] = current_kl
            metrics["critic/kl_coeff"] = next_kl_coef
        self.actor_rollout_wg.set_actor_kl_loss_coef(kl_loss_coef=next_kl_coef)

    @staticmethod
    def _subset_meta_info(
        meta_info: Dict[str, Any], keep_indices: np.ndarray, original_count: int
    ) -> Dict[str, Any]:
        subset: Dict[str, Any] = {}
        for key, value in meta_info.items():
            if (
                isinstance(value, torch.Tensor)
                and value.ndim > 0
                and (value.size(0) == original_count)
            ):
                index_tensor = torch.as_tensor(
                    keep_indices, dtype=torch.long, device=value.device
                )
                subset[key] = value.index_select(0, index_tensor)
            elif (
                isinstance(value, np.ndarray)
                and value.ndim > 0
                and (value.shape[0] == original_count)
            ):
                subset[key] = value[keep_indices]
            elif isinstance(value, list) and len(value) == original_count:
                subset[key] = [value[int(idx)] for idx in keep_indices]
            elif isinstance(value, tuple) and len(value) == original_count:
                subset[key] = tuple((value[int(idx)] for idx in keep_indices))
            else:
                subset[key] = value
        return subset

    @classmethod
    def _select_dataproto_indices(
        cls, batch: DataProto, indices: np.ndarray, original_count: int | None = None
    ) -> DataProto:
        if original_count is None:
            original_count = len(batch)
        index_tensor = torch.as_tensor(indices, dtype=torch.long)
        non_tensor_batch: Dict[str, Any] = {}
        for key, value in batch.non_tensor_batch.items():
            if (
                isinstance(value, np.ndarray)
                and value.ndim > 0
                and (value.shape[0] == original_count)
            ):
                non_tensor_batch[key] = value[indices]
            elif isinstance(value, list) and len(value) == original_count:
                non_tensor_batch[key] = [value[int(idx)] for idx in indices]
            elif isinstance(value, tuple) and len(value) == original_count:
                non_tensor_batch[key] = tuple((value[int(idx)] for idx in indices))
            else:
                non_tensor_batch[key] = value
        return DataProto(
            batch=batch.batch[index_tensor],
            non_tensor_batch=non_tensor_batch,
            meta_info=cls._subset_meta_info(batch.meta_info, indices, original_count),
        )

    @classmethod
    def _concat_dataproto_batches(cls, batches: Sequence[DataProto]) -> DataProto:
        tensor_values: Dict[str, List[torch.Tensor]] = {}
        for key in batches[0].batch.keys():
            values = [batch.batch[key] for batch in batches]
            max_shape = list(values[0].shape)
            for value in values[1:]:
                max_shape = [
                    max(current, int(size))
                    for current, size in zip(max_shape, value.shape)
                ]
            padded_values = []
            for value in values:
                pad_spec: List[int] = []
                for dim in range(value.ndim - 1, 0, -1):
                    pad_spec.extend([0, max_shape[dim] - int(value.shape[dim])])
                padded_values.append(torch.nn.functional.pad(value, pad_spec, value=0))
            tensor_values[key] = padded_values
        new_batch = TensorDict(
            {key: torch.cat(values, dim=0) for key, values in tensor_values.items()},
            batch_size=[sum((len(batch) for batch in batches))],
        )
        non_tensor_batch = {}
        for key in batches[0].non_tensor_batch.keys():
            non_tensor_batch[key] = np.concatenate(
                [batch.non_tensor_batch[key] for batch in batches], axis=0
            )
        combined = DataProto(
            batch=new_batch, non_tensor_batch=non_tensor_batch, meta_info={}
        )
        meta_info: Dict[str, Any] = {}
        first_meta = batches[0].meta_info
        for key, first_value in first_meta.items():
            values = [batch.meta_info.get(key) for batch in batches]
            lengths = [len(batch) for batch in batches]
            if all(
                (
                    isinstance(value, torch.Tensor)
                    and value.ndim > 0
                    and (value.size(0) == length)
                    for value, length in zip(values, lengths)
                )
            ):
                meta_info[key] = torch.cat(list(values), dim=0)
            elif all(
                (
                    isinstance(value, np.ndarray)
                    and value.ndim > 0
                    and (value.shape[0] == length)
                    for value, length in zip(values, lengths)
                )
            ):
                meta_info[key] = np.concatenate(list(values), axis=0)
            elif all(
                (
                    isinstance(value, list) and len(value) == length
                    for value, length in zip(values, lengths)
                )
            ):
                merged: List[Any] = []
                for value in values:
                    merged.extend(value)
                meta_info[key] = merged
            elif all(
                (
                    isinstance(value, tuple) and len(value) == length
                    for value, length in zip(values, lengths)
                )
            ):
                merged_tuple: Tuple[Any, ...] = ()
                for value in values:
                    merged_tuple += value
                meta_info[key] = merged_tuple
            else:
                meta_info[key] = first_value
        for key in ("turns_stats", "valid_action_stats", "valid_search_stats"):
            value = meta_info.get(key)
            if value is not None and len(value) != len(combined):
                raise ValueError(
                    f"meta_info[{key!r}] has {len(value)} entries after concat but the batch has {len(combined)} rows; one side is missing the key or has a wrong length, and positional reads downstream would misalign."
                )
        combined.meta_info = meta_info
        return combined

    def _align_actor_update_batch(
        self, batch: DataProto, mini_batch_size: int
    ) -> Tuple[DataProto | None, int, int]:
        if mini_batch_size <= 0 or len(batch) == 0:
            return (batch, 0, 0)
        remainder = int(len(batch) % mini_batch_size)
        if remainder == 0:
            return (batch, 0, 0)
        mode = str(
            self.config.trainer.get("actor_update_batch_adjust_mode", "copy")
        ).lower()
        if mode == "none":
            return (batch, 0, 0)
        if mode == "delete":
            if len(batch) < mini_batch_size:
                return (None, len(batch), 0)
            keep_count = len(batch) - remainder
            keep_indices = np.arange(keep_count, dtype=np.int64)
            return (self._select_dataproto_indices(batch, keep_indices), remainder, 0)
        if mode != "copy":
            raise ValueError(
                f"Unsupported trainer.actor_update_batch_adjust_mode={mode!r}; expected one of {{'copy', 'delete', 'none'}}."
            )
        to_add = mini_batch_size - remainder
        replace = to_add > len(batch)
        seed = int(self.config.get("data", {}).get("seed", 0))
        rng = np.random.default_rng(
            (seed << 20) + int(getattr(self, "global_steps", 0))
        )
        duplicate_indices = rng.choice(len(batch), to_add, replace=replace).astype(
            np.int64
        )
        all_indices = np.concatenate(
            [np.arange(len(batch), dtype=np.int64), duplicate_indices]
        )
        return (self._select_dataproto_indices(batch, all_indices), 0, to_add)

    def _filter_actor_update_batch(
        self,
        batch: DataProto,
        final_scores: torch.Tensor | None = None,
        final_returns: torch.Tensor | None = None,
        *,
        align: bool | None = None,
    ) -> ActorUpdateFilterResult:
        cfg = self.config.trainer
        max_response_length = int(cfg.get("actor_update_max_response_length", 0))
        min_valid_action_ratio = float(
            cfg.get("actor_update_min_valid_action_ratio", 0.0)
        )
        min_valid_searches = int(cfg.get("actor_update_min_valid_searches", 0))
        drop_mask = np.zeros(len(batch), dtype=bool)
        quality_dropped = 0
        response_width = batch.batch["responses"].shape[-1]
        response_lengths = (
            batch.batch["attention_mask"][:, -response_width:]
            .sum(dim=-1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.int64)
        )
        turns_stats = np.asarray(
            batch.meta_info.get("turns_stats", [1] * len(batch)), dtype=np.float32
        )
        valid_action_stats = np.asarray(
            batch.meta_info.get("valid_action_stats", [0] * len(batch)),
            dtype=np.float32,
        )
        valid_search_stats = np.asarray(
            batch.meta_info.get("valid_search_stats", [0] * len(batch)), dtype=np.int64
        )
        valid_action_ratio = valid_action_stats / np.maximum(turns_stats, 1.0)
        quality_mask = np.zeros(len(batch), dtype=bool)
        if min_valid_action_ratio > 0.0:
            quality_mask |= valid_action_ratio < min_valid_action_ratio
        if min_valid_searches > 0:
            quality_mask |= valid_search_stats < min_valid_searches
        overlong = (
            response_lengths > max_response_length if max_response_length > 0 else None
        )
        if overlong is not None:
            quality_mask |= overlong
        drop_mask |= quality_mask
        quality_dropped = int(quality_mask.sum())
        uncertainty_dropped = 0
        alignment_dropped = 0
        uncertainty_groups_kept = 0
        uncertainty_groups_dropped = 0
        if _as_bool(cfg.get("actor_update_uncertainty_filter", False)):
            metric_name = str(cfg.get("actor_update_uncertainty_metric", "score"))
            group_key = str(cfg.get("actor_update_uncertainty_group_key", "index"))
            top_p = float(cfg.get("actor_update_uncertainty_top_p", 1.0))
            min_std = float(cfg.get("actor_update_uncertainty_min_std", 0.0))
            include_zero = _as_bool(
                cfg.get("actor_update_uncertainty_include_zero", False)
            )
            top_p_mode = str(
                cfg.get("actor_update_uncertainty_top_p_mode", "count")
            ).lower()
            selection_eps = float(
                cfg.get("actor_update_uncertainty_selection_eps", 0.01)
            )
            if metric_name == "return":
                if final_returns is None:
                    final_returns = self._extract_final_binary_returns(
                        batch, batch.batch["token_level_scores"]
                    )
                metric_values = (
                    final_returns.detach().float().cpu().numpy().astype(np.float64)
                )
            else:
                if final_scores is None:
                    final_scores = self._extract_final_scores(
                        batch, batch.batch["token_level_scores"]
                    )
                metric_values = (
                    final_scores.detach().float().cpu().numpy().astype(np.float64)
                )
            groups = _group_indices_by_prompt(batch, preferred_key=group_key)
            group_stats: List[Tuple[str, float]] = []
            for key, indices in groups.items():
                active_indices = [idx for idx in indices if not drop_mask[idx]]
                if len(active_indices) <= 1:
                    continue
                std = float(metric_values[active_indices].std())
                if include_zero or std > min_std:
                    group_stats.append((key, std))
            if group_stats:
                group_stats.sort(key=lambda item: item[1], reverse=True)
                if top_p_mode == "linear":
                    clipped_top_p = min(max(top_p, 0.0), 1.0)
                    if clipped_top_p >= 1.0 and include_zero:
                        keep_group_count = len(group_stats)
                    else:
                        total_std = sum((max(std, 0.0) for _, std in group_stats))
                        threshold = clipped_top_p * total_std - selection_eps
                        cumulative = 0.0
                        keep_group_count = 0
                        for _, std in group_stats:
                            if cumulative >= threshold:
                                break
                            if std <= 0.0:
                                break
                            cumulative += std
                            keep_group_count += 1
                        keep_group_count = (
                            max(1, keep_group_count) if group_stats else 0
                        )
                elif top_p_mode == "count":
                    keep_group_count = max(
                        1, int(np.ceil(len(group_stats) * min(max(top_p, 0.0), 1.0)))
                    )
                else:
                    raise ValueError(
                        f"Unsupported trainer.actor_update_uncertainty_top_p_mode={top_p_mode!r}; expected one of {{'count', 'linear'}}."
                    )
                kept_groups = {key for key, _ in group_stats[:keep_group_count]}
                comparable_groups = {
                    key
                    for key, indices in groups.items()
                    if len([idx for idx in indices if not drop_mask[idx]]) > 1
                }
                uncertainty_groups_kept = len(kept_groups)
                uncertainty_groups_dropped = max(
                    len(comparable_groups) - len(kept_groups), 0
                )
                uncertainty_mask = np.zeros(len(batch), dtype=bool)
                for idx in range(len(batch)):
                    if drop_mask[idx]:
                        continue
                    key = _non_tensor_group_key(batch, idx, group_key)
                    if key in comparable_groups and key not in kept_groups:
                        uncertainty_mask[idx] = True
                drop_mask |= uncertainty_mask
                uncertainty_dropped = int(uncertainty_mask.sum())
        align_to_mini_batch = (
            _as_bool(cfg.get("actor_update_align_to_mini_batch", True))
            if align is None
            else align
        )
        actor_rollout_ref_cfg = self.config.get("actor_rollout_ref", {})
        actor_cfg = (
            actor_rollout_ref_cfg.get("actor", {})
            if hasattr(actor_rollout_ref_cfg, "get")
            else {}
        )
        mini_batch_size = (
            int(actor_cfg.get("ppo_mini_batch_size", 0))
            if hasattr(actor_cfg, "get")
            else 0
        )
        dropped = int(drop_mask.sum())
        if dropped == 0:
            aligned_batch = batch
            alignment_added = 0
            if align_to_mini_batch and mini_batch_size > 0:
                aligned_batch, alignment_dropped, alignment_added = (
                    self._align_actor_update_batch(batch, mini_batch_size)
                )
            if aligned_batch is None:
                kept = 0
            else:
                kept = len(aligned_batch)
            return ActorUpdateFilterResult(
                batch=aligned_batch,
                kept=kept,
                dropped=alignment_dropped,
                quality_dropped=0,
                uncertainty_dropped=0,
                alignment_dropped=alignment_dropped,
                alignment_added=alignment_added,
                uncertainty_groups_kept=uncertainty_groups_kept,
                uncertainty_groups_dropped=uncertainty_groups_dropped,
            )
        keep_indices = np.flatnonzero(~drop_mask)
        if keep_indices.size == 0:
            return ActorUpdateFilterResult(
                batch=None,
                kept=0,
                dropped=dropped,
                quality_dropped=quality_dropped,
                uncertainty_dropped=uncertainty_dropped,
                alignment_dropped=alignment_dropped,
                uncertainty_groups_kept=uncertainty_groups_kept,
                uncertainty_groups_dropped=uncertainty_groups_dropped,
            )
        filtered_batch = self._select_dataproto_indices(batch, keep_indices)
        alignment_added = 0
        if align_to_mini_batch and mini_batch_size > 0:
            filtered_batch, alignment_dropped, alignment_added = (
                self._align_actor_update_batch(filtered_batch, mini_batch_size)
            )
            if filtered_batch is None:
                return ActorUpdateFilterResult(
                    batch=None,
                    kept=0,
                    dropped=dropped + alignment_dropped,
                    quality_dropped=quality_dropped,
                    uncertainty_dropped=uncertainty_dropped,
                    alignment_dropped=alignment_dropped,
                    alignment_added=alignment_added,
                    uncertainty_groups_kept=uncertainty_groups_kept,
                    uncertainty_groups_dropped=uncertainty_groups_dropped,
                )
        return ActorUpdateFilterResult(
            batch=filtered_batch,
            kept=len(filtered_batch),
            dropped=dropped + alignment_dropped,
            quality_dropped=quality_dropped,
            uncertainty_dropped=uncertainty_dropped,
            alignment_dropped=alignment_dropped,
            alignment_added=alignment_added,
            uncertainty_groups_kept=uncertainty_groups_kept,
            uncertainty_groups_dropped=uncertainty_groups_dropped,
        )

    def _branching_config(self):
        cfg = self.config.trainer.get("branching", {})
        return cfg if cfg is not None else {}

    def _branching_enabled(self) -> bool:
        cfg = self._branching_config()
        return (
            _as_bool(cfg.get("enabled", False))
            and bool(self.config.do_search)
            and (
                str(self.config.turn_critic.get("backend", "local")) == "gpu_colocated"
            )
        )

    @staticmethod
    def _set_initial_rollout_metadata(batch: DataProto) -> None:
        count = len(batch)
        batch.non_tensor_batch["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(count)], dtype=object
        )
        batch.non_tensor_batch["rollout_type"] = np.array(
            ["initial"] * count, dtype=object
        )
        batch.non_tensor_batch["branch_source_index"] = np.array(
            [-1] * count, dtype=object
        )
        batch.non_tensor_batch["branch_turn_index"] = np.array(
            [-1] * count, dtype=object
        )
        batch.non_tensor_batch["branch_prefix_searches"] = np.array(
            [-1] * count, dtype=object
        )
        batch.non_tensor_batch["branch_delta_value"] = np.array(
            [np.nan] * count, dtype=object
        )
        batch.non_tensor_batch["branch_value"] = np.array(
            [np.nan] * count, dtype=object
        )
        batch.non_tensor_batch["branch_parent_value"] = np.array(
            [np.nan] * count, dtype=object
        )
        batch.non_tensor_batch["branch_child_value"] = np.array(
            [np.nan] * count, dtype=object
        )
        batch.non_tensor_batch["branch_child_prefix_searches"] = np.array(
            [-1] * count, dtype=object
        )
        batch.non_tensor_batch["branch_priority"] = np.array(
            [np.nan] * count, dtype=object
        )
        batch.non_tensor_batch["turn_critic_cached_prefix_values"] = (
            _empty_prefix_value_cache(count)
        )

    def _dataproto_to_round1_records(
        self, batch: DataProto, final_scores: torch.Tensor, final_returns: torch.Tensor
    ) -> List[RolloutRecord]:
        """Parse round-1 DataProto rows into RolloutRecord for the MCTS plugin.

        `state_index_per_search[k]` is a flat index into
        `batch.meta_info["search_prefix_states"]` of the state captured after
        the (k+1)-th search. The plugin stores this on the tree node as the
        transient `state_index`; the trainer reads it back from the same flat
        list when building round-2 continuations.
        """
        response_width = batch.batch["responses"].shape[-1]
        env_loss_mask = (
            batch.batch["info_mask"][:, -response_width:].float()
            if "info_mask" in batch.batch
            else torch.ones_like(batch.batch["responses"], dtype=torch.float32)
        )
        search_prefix_states = batch.meta_info.get("search_prefix_states", [])
        states_by_source: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for flat_idx, state in enumerate(search_prefix_states):
            src = int(state.get("source_index", -1))
            if src < 0:
                continue
            prefix_n = int(state.get("prefix_searches", 0))
            next_turn = int(state.get("next_turn", 0))
            states_by_source[src].append((prefix_n, flat_idx, next_turn))
        for v in states_by_source.values():
            v.sort()
        records: List[RolloutRecord] = []
        scores = final_scores.detach().float().cpu().tolist()
        returns = final_returns.detach().float().cpu().tolist()
        for idx in range(len(batch)):
            question = str(batch.non_tensor_batch["question"][idx])
            question_key = _non_tensor_group_key(batch, idx, preferred_key="index")
            response_text, offsets = self.turn_critic._decode_response_with_offsets(
                batch, idx
            )
            excluded_spans = _environment_text_spans_from_offsets(
                offsets, env_loss_mask[idx]
            )
            parsed = _parse_traj(question, response_text, excluded_spans=excluded_spans)
            searches = list(parsed.searches)
            state_index_per_search = [-1] * len(searches)
            next_turn_per_search = [-1] * len(searches)
            for prefix_n, flat_idx, next_t in states_by_source.get(idx, []):
                if 1 <= prefix_n <= len(searches):
                    state_index_per_search[prefix_n - 1] = flat_idx
                    next_turn_per_search[prefix_n - 1] = next_t
            records.append(
                RolloutRecord(
                    qid=str(question_key),
                    question_text=question,
                    search_queries=searches,
                    final_return=float(returns[idx]),
                    final_score=float(scores[idx]),
                    state_index_per_search=state_index_per_search,
                    next_turn_per_search=next_turn_per_search,
                    is_terminal_at_last=bool(parsed.answer),
                )
            )
        return records

    def _build_branch_batch_from_plans(
        self,
        plans: Sequence[Any],
        initial_batch: DataProto,
        generation_manager: LLMGenerationManager,
        timing_raw: Dict[str, float],
        timer_prefix: str = "",
    ) -> Tuple["DataProto | None", List[int]]:
        """Drive `continue_llm_loop_from_prefix_states_with_prompts` from
        a list of `ContinuationPlan`s. Returns the round-2 DataProto and an
        index map (one plan_idx per row) so `_dataproto_to_generations` can
        attach each row back to its plan.
        """
        search_prefix_states = initial_batch.meta_info.get("search_prefix_states", [])
        if not plans:
            return (None, [])
        expanded: List[Tuple[int, Any, Dict[str, Any], int]] = []
        for plan_idx, plan in enumerate(plans):
            if int(plan.parent_state_index) >= 0:
                try:
                    state = dict(search_prefix_states[int(plan.parent_state_index)])
                except (IndexError, ValueError, TypeError):
                    continue
                source_idx = int(state.get("source_index", -1))
                if source_idx < 0:
                    continue
            else:
                source_idx = int(getattr(plan, "source_index", -1))
                if source_idx < 0 or source_idx >= len(initial_batch):
                    continue
                prompt_ids = (
                    initial_batch.batch["prompts"][source_idx : source_idx + 1]
                    .detach()
                    .cpu()
                    .long()
                )
                prompt_width = prompt_ids.shape[-1]
                if "attention_mask" in initial_batch.batch:
                    prompt_attention_mask = (
                        initial_batch.batch["attention_mask"][
                            source_idx : source_idx + 1, :prompt_width
                        ]
                        .detach()
                        .cpu()
                        .long()
                    )
                else:
                    prompt_attention_mask = torch.ones_like(
                        prompt_ids, dtype=torch.long
                    )
                if "position_ids" in initial_batch.batch:
                    prompt_position_ids = (
                        initial_batch.batch["position_ids"][
                            source_idx : source_idx + 1, :prompt_width
                        ]
                        .detach()
                        .cpu()
                        .long()
                    )
                else:
                    prompt_position_ids = torch.arange(
                        prompt_width, dtype=torch.long
                    ).unsqueeze(0)
                empty_response = prompt_ids[:, :0]
                state = {
                    "source_index": source_idx,
                    "turn_index": 0,
                    "next_turn": 0,
                    "prefix_searches": 0,
                    "rolling": {
                        "input_ids": prompt_ids,
                        "attention_mask": prompt_attention_mask,
                        "position_ids": prompt_position_ids,
                    },
                    "right_side": {
                        "responses": empty_response,
                        "responses_with_info_mask": empty_response,
                    },
                    "turns_stats": 1,
                    "valid_action_stats": 0,
                    "valid_search_stats": 0,
                    "invalid_action_stats": 0,
                }
            if "actor_turn_prompts" in initial_batch.batch:
                state["right_side"] = dict(state["right_side"])
                for context_key in ("actor_turn_prompts", "actor_turn_spans"):
                    if context_key not in state["right_side"]:
                        state["right_side"][context_key] = torch.zeros_like(
                            initial_batch.batch[context_key][
                                source_idx : source_idx + 1
                            ]
                        ).cpu()
            for _ in range(int(plan.n_to_generate)):
                expanded.append((plan_idx, plan, dict(state), source_idx))
        if not expanded:
            return (None, [])
        n_rows = len(expanded)
        source_indices = np.asarray([e[3] for e in expanded], dtype=np.int64)
        prompt_indices = torch.as_tensor(source_indices, dtype=torch.long)
        prompt_input_ids = (
            initial_batch.batch["prompts"]
            .index_select(0, prompt_indices)
            .detach()
            .cpu()
            .long()
        )
        prefix_states = [e[2] for e in expanded]
        with _timer(f"{timer_prefix}branch_gen", timing_raw):
            branch_output = (
                generation_manager.continue_llm_loop_from_prefix_states_multi_depth(
                    prefix_states, prompt_input_ids
                )
            )
        timing_raw[f"{timer_prefix}branch_gen_depths"] = float(
            len({int(e[2].get("next_turn", 0)) for e in expanded})
        )
        for key in branch_output.batch.keys():
            branch_output.batch[key] = branch_output.batch[key].long()
        branch_base = self._select_dataproto_indices(initial_batch, source_indices)
        branch_non_tensor = dict(branch_base.non_tensor_batch)
        branch_non_tensor.pop("env_reward", None)
        branch_batch = DataProto(
            batch=TensorDict({}, batch_size=[n_rows]),
            non_tensor_batch=branch_non_tensor,
            meta_info={},
        )
        branch_batch.non_tensor_batch["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(n_rows)], dtype=object
        )
        branch_batch.non_tensor_batch["rollout_type"] = np.array(
            ["branch"] * n_rows, dtype=object
        )
        branch_batch.non_tensor_batch["branch_source_index"] = np.array(
            [e[3] for e in expanded], dtype=object
        )
        branch_batch.non_tensor_batch["mcts_plan_idx"] = np.array(
            [e[0] for e in expanded], dtype=object
        )
        branch_batch.non_tensor_batch["turn_critic_cached_prefix_values"] = (
            _empty_prefix_value_cache(n_rows)
        )
        branch_batch = branch_batch.union(branch_output)
        plan_idx_per_row = [e[0] for e in expanded]
        return (branch_batch, plan_idx_per_row)

    def _dataproto_to_generations(
        self,
        r2_proto: DataProto,
        plans: Sequence[Any],
        plan_idx_per_row: Sequence[int],
        r2_final_scores: torch.Tensor,
        r2_final_returns: torch.Tensor,
    ) -> List[GeneratedContinuation]:
        """Decode round-2 DataProto rows into GeneratedContinuation objects.
        `parent_node_id` / `parent_depth` come from the plan via plan_idx_per_row.
        """
        response_width = r2_proto.batch["responses"].shape[-1]
        env_loss_mask = (
            r2_proto.batch["info_mask"][:, -response_width:].float()
            if "info_mask" in r2_proto.batch
            else torch.ones_like(r2_proto.batch["responses"], dtype=torch.float32)
        )
        scores = r2_final_scores.detach().float().cpu().tolist()
        returns = r2_final_returns.detach().float().cpu().tolist()
        gens: List[GeneratedContinuation] = []
        from recipe.tree_ppo.tree_tools.mcts_branching.semantic_tree import (
            normalize_query,
        )

        n_echo_ok = 0
        n_echo_text_match = 0
        n_echo_missing = 0
        for row_idx in range(len(r2_proto)):
            plan_idx = int(plan_idx_per_row[row_idx])
            plan = plans[plan_idx]
            qid = str(_non_tensor_group_key(r2_proto, row_idx, preferred_key="index"))
            question = str(r2_proto.non_tensor_batch["question"][row_idx])
            response_text, offsets = self.turn_critic._decode_response_with_offsets(
                r2_proto, row_idx
            )
            excluded_spans = _environment_text_spans_from_offsets(
                offsets, env_loss_mask[row_idx]
            )
            parsed = _parse_traj(question, response_text, excluded_spans=excluded_spans)
            parent_depth = int(plan.parent_depth)
            try:
                parent_tree = self.mcts_branching.tree_store.get_or_load(qid)
                parent_prefix = list(parent_tree.path_queries(str(plan.parent_node_id)))
            except Exception:
                parent_prefix = []
            if len(parent_prefix) < parent_depth:
                pad = [""] * (parent_depth - len(parent_prefix))
                parent_prefix = parent_prefix + pad
            elif len(parent_prefix) > parent_depth:
                parent_prefix = parent_prefix[:parent_depth]
            searches = list(parsed.searches)
            if len(searches) >= parent_depth:
                full_queries = searches
                n_echo_ok += 1
                if parent_depth > 0:
                    got = [normalize_query(s) for s in searches[:parent_depth]]
                    want = [normalize_query(s) for s in parent_prefix]
                    n_echo_text_match += int(got == want)
            else:
                full_queries = list(parent_prefix)
                n_echo_missing += 1
            gens.append(
                GeneratedContinuation(
                    qid=qid,
                    question_text=question,
                    parent_node_id=str(plan.parent_node_id),
                    parent_depth=parent_depth,
                    full_search_queries=full_queries,
                    final_return=float(returns[row_idx]),
                    final_score=float(scores[row_idx]),
                    is_terminal_at_last=bool(parsed.answer),
                    source_pool_index=row_idx,
                    target_m=int(getattr(plan, "target_m", 0)) or None,
                )
            )
        n_rows = max(len(gens), 1)
        self._last_r2_echo = {
            "r2_echo_ok_frac": float(n_echo_ok) / n_rows,
            "r2_echo_missing_frac": float(n_echo_missing) / n_rows,
            "r2_echo_text_match_frac": float(n_echo_text_match) / n_rows,
        }
        return gens

    def _prepare_ppo_batch(
        self,
        batch_dict: Dict[str, Any],
        gen_config: GenerationConfig,
        generation_manager: LLMGenerationManager,
        timing_raw: Dict[str, float],
        timer_prefix: str = "",
    ) -> PreparedPPOBatch:
        metrics: Dict[str, float] = {}
        batch: DataProto = DataProto.from_single_dict(batch_dict)
        _warmup_n_agent = int(
            self.config.actor_rollout_ref.rollout.get("warmup_n_agent", 0)
        )
        _critic_warmup = int(self.config.trainer.get("critic_warmup", 0))
        if _warmup_n_agent > 0 and int(self.global_steps) < _critic_warmup:
            _n_agent = _warmup_n_agent
        else:
            _n_agent = int(self.config.actor_rollout_ref.rollout.n_agent)
        metrics["env/effective_n_agent"] = float(_n_agent)
        if self._mcts_branching_enabled():
            self.mcts_branching.config.fixed_question_budget = (
                int(self.config.trainer.get("warmup_extra_rollouts", 0))
                if int(self.global_steps) < _critic_warmup
                else 0
            )
        metrics["training/actor_frozen"] = float(
            int(self.global_steps) < _critic_warmup
        )
        batch = batch.repeat(repeat_times=_n_agent, interleave=True)
        interactive_keys = (
            ["reward_model"]
            if self.config.do_search
            and getattr(self, "_task", "search") in {"webshop", "alfworld"}
            else []
        )
        gen_batch = batch.pop(
            batch_keys=["input_ids", "attention_mask", "position_ids"],
            non_tensor_batch_keys=interactive_keys,
        )
        if not self.config.do_search:
            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
            batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
            )
            batch = batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
            )
            batch = batch.union(gen_batch_output)
        elif not self._branching_enabled():
            first_input_ids = (
                gen_batch.batch["input_ids"][:, -gen_config.max_start_length :]
                .clone()
                .long()
            )
            with _timer(f"{timer_prefix}gen", timing_raw):
                generation_manager.timing_raw = timing_raw
                final_gen_batch_output = generation_manager.run_llm_loop(
                    gen_batch=gen_batch, initial_input_ids=first_input_ids
                )
            for key in final_gen_batch_output.batch.keys():
                final_gen_batch_output.batch[key] = final_gen_batch_output.batch[
                    key
                ].long()
            with torch.no_grad():
                rollout_cfg = self.config.actor_rollout_ref.rollout
                final_gen_batch_output.meta_info["micro_batch_size"] = int(
                    rollout_cfg.log_prob_micro_batch_size
                )
                final_gen_batch_output.meta_info["max_token_len"] = int(
                    rollout_cfg.get("log_prob_max_token_len_per_gpu", 16384)
                )
                final_gen_batch_output.meta_info["use_dynamic_bsz"] = bool(
                    rollout_cfg.get("log_prob_use_dynamic_bsz", False)
                )
                final_gen_batch_output.meta_info["temperature"] = float(
                    rollout_cfg.temperature
                )
                output = self.actor_rollout_wg.compute_log_prob(final_gen_batch_output)
                final_gen_batch_output = final_gen_batch_output.union(output)
            batch.non_tensor_batch["uid"] = batch.non_tensor_batch["index"].copy()
            batch = batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
            )
            batch = batch.union(final_gen_batch_output)
            if getattr(self, "_task", "search") in {"webshop", "alfworld"}:
                batch.non_tensor_batch["env_reward"] = np.array(
                    [float(x) for x in generation_manager.env_rewards], dtype=object
                )
        elif self._mcts_branching_enabled():
            batch = self._run_mcts_branching_round(
                batch,
                gen_batch,
                gen_config,
                generation_manager,
                timing_raw,
                metrics,
                timer_prefix,
            )
        else:
            raise NotImplementedError(
                "Legacy trainer.branching path was removed in the 2026-05-25 dead-code cleanup; enable trainer.mcts_branching instead."
            )
        if "row_uid" not in batch.non_tensor_batch:
            batch.non_tensor_batch["row_uid"] = np.asarray(
                [f"r{index}" for index in range(len(batch))], dtype=object
            )
        self._balance_batch(batch, metrics=metrics)
        batch.meta_info["global_token_num"] = torch.sum(
            batch.batch["attention_mask"], dim=-1
        ).tolist()
        for key in batch.batch.keys():
            if key != "old_log_probs":
                batch.batch[key] = batch.batch[key].long()
        batch = self._recompute_logprob_and_ref(batch, timing_raw, timer_prefix)
        with _timer(f"{timer_prefix}selection_obs_dump", timing_raw):
            self._dump_selection_observations(batch)
        batch, final_scores, final_returns = self._score_and_compute_advantage(
            batch, timing_raw, metrics, timer_prefix
        )
        return PreparedPPOBatch(
            batch=batch,
            final_scores=final_scores,
            final_returns=final_returns,
            metrics=metrics,
        )

    def _run_mcts_branching_round(
        self,
        batch: DataProto,
        gen_batch: DataProto,
        gen_config: GenerationConfig,
        generation_manager: LLMGenerationManager,
        timing_raw: Dict[str, float],
        metrics: Dict[str, float],
        timer_prefix: str = "",
    ) -> DataProto:
        """Round-1 generation + question-tree ingest + round-2 branch selection/
        generation + merge + world-size pad. Pure move from `_prepare_ppo_batch`;
        behaviour/side-effect order unchanged. Mutates `metrics` in place, returns
        the merged+padded batch."""
        if int(self.config.actor_rollout_ref.rollout.n) != 1:
            raise ValueError("mcts_branching requires actor_rollout_ref.rollout.n == 1")
        self.mcts_branching.begin_step()
        first_input_ids = (
            gen_batch.batch["input_ids"][:, -gen_config.max_start_length :]
            .clone()
            .long()
        )
        with _timer(f"{timer_prefix}gen", timing_raw):
            generation_manager.timing_raw = timing_raw
            final_gen_batch_output = generation_manager.run_llm_loop(
                gen_batch=gen_batch,
                initial_input_ids=first_input_ids,
                capture_search_prefix_states=True,
            )
        for key in final_gen_batch_output.batch.keys():
            final_gen_batch_output.batch[key] = final_gen_batch_output.batch[key].long()
        batch = batch.repeat(
            repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
        )
        batch = batch.union(final_gen_batch_output)
        self._set_initial_rollout_metadata(batch)
        with _timer(f"{timer_prefix}mcts_reward_round1", timing_raw):
            provisional_reward_tensor = self.reward_fn(batch)
            provisional_final_scores = self._extract_final_scores(
                batch, provisional_reward_tensor
            )
            provisional_final_returns = self._extract_final_binary_returns(
                batch, provisional_reward_tensor
            )
        with _timer(f"{timer_prefix}mcts_records_round1", timing_raw):
            r1_records = self._dataproto_to_round1_records(
                batch, provisional_final_scores, provisional_final_returns
            )
        metrics["mcts_branching/round1_trajectory_count"] = float(len(r1_records))
        with _timer(f"{timer_prefix}mcts_ingest_round1", timing_raw):
            walks = self.mcts_branching.ingest_round1(
                r1_records, timing_raw=timing_raw, timer_prefix=timer_prefix
            )
        uid_by_ridx = list(batch.non_tensor_batch.get("uid", []))
        walks_arr = np.empty(len(walks), dtype=object)
        for _i, _w in enumerate(walks):
            walks_arr[_i] = tuple(_w)
        batch.non_tensor_batch["mcts_walks"] = walks_arr
        _ow = np.empty(len(walks), dtype=object)
        for _i in range(len(walks)):
            _ow[_i] = 0
        batch.non_tensor_batch["mcts_walk_owned_from"] = _ow
        cand_entropy = None
        with _timer(f"{timer_prefix}mcts_plan_round2", timing_raw):
            v_predictor = self.turn_critic.predict_values
            if getattr(self, "_task", "search") in {"webshop", "alfworld"}:

                def v_predictor(texts):
                    converted = []
                    for text in texts:
                        question_match = re.search(
                            "<question>(.*?)</question>", text, re.DOTALL
                        )
                        goal = question_match.group(1) if question_match else ""
                        actions = re.findall("<search>(.*?)</search>", text, re.DOTALL)
                        converted.append(
                            f"<goal>{goal}</goal>"
                            + "".join((f"<act>{action}</act>" for action in actions))
                        )
                    return self.turn_critic.predict_values(converted)

            plans, picks, sel_summary, dump_rows = self.mcts_branching.plan_round2(
                r1_records,
                walks,
                v_predictor=v_predictor,
                rng=np.random.default_rng(int(getattr(self, "global_steps", 0))),
                cand_entropy=cand_entropy,
            )
        for k, v in sel_summary.items():
            if isinstance(v, (int, float)):
                metrics[f"mcts_branching/{k}"] = float(v)
        self._pending_selection_dump = None
        if dump_rows:
            pending: Dict[Any, Dict[str, Any]] = {}
            for row in dump_rows:
                uid = str(row.get("uid", ""))
                try:
                    ridx = int(uid.split("d")[0][1:])
                except (ValueError, IndexError):
                    continue
                if ridx < 0 or ridx >= len(uid_by_ridx):
                    continue
                k = int(row["depth"]) - 1
                row["batch_uid"] = str(uid_by_ridx[ridx])
                row["step"] = int(getattr(self, "global_steps", 0))
                pending[row["batch_uid"], k] = row
            if pending:
                self._pending_selection_dump = pending
        branch_batch = None
        evo_r2_returns: List[Tuple[str, float]] = []
        evo_r2_walks: List[Tuple[str, Tuple[str, ...]]] = []
        r2_gens: List[GeneratedContinuation] = []
        if plans:
            r2_proto, plan_idx_per_row = self._build_branch_batch_from_plans(
                plans, batch, generation_manager, timing_raw, timer_prefix
            )
            if r2_proto is not None and len(r2_proto) > 0:
                with _timer(f"{timer_prefix}mcts_reward_round2", timing_raw):
                    r2_reward_tensor = self.reward_fn(r2_proto)
                    r2_final_scores = self._extract_final_scores(
                        r2_proto, r2_reward_tensor
                    )
                    r2_final_returns = self._extract_final_binary_returns(
                        r2_proto, r2_reward_tensor
                    )
                with _timer(f"{timer_prefix}mcts_records_round2", timing_raw):
                    r2_gens = self._dataproto_to_generations(
                        r2_proto,
                        plans,
                        plan_idx_per_row,
                        r2_final_scores,
                        r2_final_returns,
                    )
                rng = np.random.default_rng(int(getattr(self, "global_steps", 0)))
                with _timer(f"{timer_prefix}mcts_ingest_round2", timing_raw):
                    kept_records, ds_result = self.mcts_branching.ingest_round2(
                        r2_gens,
                        rng=rng,
                        timing_raw=timing_raw,
                        timer_prefix=timer_prefix,
                    )
                for _k, _v in (getattr(self, "_last_r2_echo", None) or {}).items():
                    metrics[f"mcts_branching/{_k}"] = float(_v)
                metrics["mcts_branching/n_kept"] = float(len(ds_result.kept))
                metrics["mcts_branching/n_under_filled"] = float(
                    len(ds_result.under_filled)
                )
                metrics["mcts_branching/n_rejected_similar"] = float(
                    ds_result.n_rejected_similar
                )
                for _g in r2_gens or []:
                    evo_r2_returns.append((str(_g.qid), float(_g.final_return)))
                kept_full_walks: List[Tuple[Tuple[str, ...], int]] = []
                for _i, _g in enumerate(ds_result.kept):
                    _w = (
                        tuple(ds_result.kept_walks[_i])
                        if _i < len(ds_result.kept_walks)
                        else ()
                    )
                    _inh: Tuple[str, ...] = ()
                    if _w:
                        try:
                            _t = self.mcts_branching.tree_store.get_or_load(str(_g.qid))
                            _inh = tuple(_t.path_node_ids(str(_w[0]))[:-1])
                        except Exception:
                            _inh = ()
                    kept_full_walks.append((_inh + _w, len(_inh)))
                    if _w:
                        evo_r2_walks.append((str(_g.qid), _inh + _w))
                filtered_pool: List[int] = []
                filtered_branch_walks: List[Tuple[str, ...]] = []
                filtered_owned_from: List[int] = []
                for i, g in enumerate(ds_result.kept):
                    if g.source_pool_index is None:
                        continue
                    filtered_pool.append(int(g.source_pool_index))
                    full_walk_i, owned_from_i = (
                        kept_full_walks[i] if i < len(kept_full_walks) else ((), 0)
                    )
                    filtered_branch_walks.append(full_walk_i)
                    filtered_owned_from.append(int(owned_from_i))
                kept_pool_indices = np.array(filtered_pool, dtype=np.int64)
                if kept_pool_indices.size:
                    branch_batch = self._select_dataproto_indices(
                        r2_proto, kept_pool_indices
                    )
                    _bw = np.empty(len(filtered_branch_walks), dtype=object)
                    for _i, _w in enumerate(filtered_branch_walks):
                        _bw[_i] = tuple(_w)
                    branch_batch.non_tensor_batch["mcts_walks"] = _bw
                    _bo = np.empty(len(filtered_owned_from), dtype=object)
                    for _i, _o in enumerate(filtered_owned_from):
                        _bo[_i] = int(_o)
                    branch_batch.non_tensor_batch["mcts_walk_owned_from"] = _bo
        if self._pending_selection_dump and r2_gens:
            agg: Dict[Tuple[str, str], List[float]] = {}
            for _g in r2_gens:
                agg.setdefault((str(_g.qid), str(_g.parent_node_id)), []).append(
                    float(_g.final_return)
                )
            for _row in self._pending_selection_dump.values():
                _key = (str(_row.get("qid", "")), str(_row.get("node_id", "")))
                _rs = agg.get(_key)
                if _rs:
                    _row["branch_n"] = int(len(_rs))
                    _row["branch_return_mean"] = float(sum(_rs) / len(_rs))
                    _row["was_selected"] = True
        with _timer(f"{timer_prefix}mcts_evolution", timing_raw):
            metrics.update(
                self._record_evolution(
                    r1_records,
                    walks,
                    picks,
                    r2_returns=evo_r2_returns,
                    r2_walks=evo_r2_walks,
                )
            )
        with _timer(f"{timer_prefix}mcts_end_step", timing_raw):
            self.mcts_branching.end_step()
        batch.meta_info.pop("search_prefix_states", None)
        if branch_batch is not None:
            batch = self._concat_dataproto_batches([batch, branch_batch])
        metrics["mcts_branching/final_trajectory_count"] = float(len(batch))
        metrics["branching/total_trajectory_count_after_merge"] = float(len(batch))
        world_size = self.actor_rollout_wg.world_size
        remainder = len(batch) % world_size
        if remainder != 0:
            pad_size = world_size - remainder
            pad_indices = np.arange(pad_size, dtype=np.int64)
            pad_batch = self._select_dataproto_indices(batch, pad_indices)
            batch = self._concat_dataproto_batches([batch, pad_batch])
        return batch

    def _record_evolution(
        self,
        r1_records: Sequence[Any],
        walks: Sequence[Sequence[str]],
        picks: Optional[Sequence[Any]],
        r2_returns: Optional[Sequence[Tuple[str, float]]] = None,
        r2_walks: Optional[Sequence[Tuple[str, Tuple[str, ...]]]] = None,
    ) -> Dict[str, float]:
        """Concept 2 (measurement-only): compute + append per-(prompt, step) RL
        evolution records for this step's rollouts. Returns dataset-level aggregate
        metrics ({} when disabled). Never raises into the training loop.

        ``r2_returns`` / ``r2_walks`` are ``(qid, value)`` pairs for the round-2
        branch rollouts. They make ``V_step`` — the prompt's value over ALL of this
        step's rollouts — which is the basis for trainability; a round-1-only value
        is 2 samples wide and its epoch delta is mostly sampling noise.
        """
        if getattr(self, "mcts_branching", None) is None:
            return {}
        cfg = self.mcts_branching.config
        if not bool(getattr(cfg, "evolution_enabled", False)):
            return {}
        try:
            from .tree_tools.mcts_branching import compute_evolution_record

            store = self.mcts_branching.tree_store
            min_visit = int(getattr(cfg, "evolution_min_visit", 2))
            step = int(getattr(self, "global_steps", 0))
            by_qid: Dict[str, Dict[str, list]] = {}
            for rec, walk in zip(r1_records, walks):
                q = str(rec.qid)
                slot = by_qid.setdefault(q, {"returns": [], "walks": []})
                slot["returns"].append(float(rec.final_return))
                slot["walks"].append(list(walk))
            branch_by_qid: Dict[str, int] = {}
            for p in picks or []:
                q = str(getattr(p, "qid", ""))
                branch_by_qid[q] = branch_by_qid.get(q, 0) + 1
            r2_ret_by_qid: Dict[str, List[float]] = {}
            for q, val in r2_returns or []:
                r2_ret_by_qid.setdefault(str(q), []).append(float(val))
            r2_walk_by_qid: Dict[str, List[list]] = {}
            for q, w in r2_walks or []:
                r2_walk_by_qid.setdefault(str(q), []).append(list(w))
            records: List[Dict[str, Any]] = []
            g_list: List[float] = []
            d_list: List[float] = []
            for qid, slot in by_qid.items():
                try:
                    tree = store.get_or_load(qid)
                except Exception:
                    tree = None
                budget = len(slot["returns"]) + branch_by_qid.get(qid, 0)
                rec = compute_evolution_record(
                    qid,
                    slot["returns"],
                    slot["walks"],
                    tree,
                    r2_returns=r2_ret_by_qid.get(qid),
                    r2_walks=r2_walk_by_qid.get(qid),
                    min_visit=min_visit,
                    step=step,
                    budget=budget,
                )
                if rec is not None:
                    records.append(rec)
                    g_list.append(rec["G_e"])
                    d_list.append(rec["D_e"])
            if records:
                self._append_evolution_records(records)
            metrics: Dict[str, float] = {}
            if g_list:
                metrics["evolution/G_mean"] = float(sum(g_list) / len(g_list))
                metrics["evolution/D_mean"] = float(sum(d_list) / len(d_list))
                metrics["evolution/n_prompts"] = float(len(records))
            return metrics
        except Exception as e:
            print(
                f"[evolution] record_step failed (ignored): {type(e).__name__}: {e}",
                flush=True,
            )
            return {}

    def _append_evolution_records(self, records: Sequence[Dict[str, Any]]) -> None:
        """Append evolution records as JSONL under <mcts_state>/evolution/records.jsonl.

        Derived from the tree disk_root (``<mcts_state>/live/trees``); the log lives
        at ``<mcts_state>/evolution/records.jsonl``. T_hat / T* are computed offline
        from this series (see explore/analyze_evolution.py).
        """
        disk_root = str(getattr(self.mcts_branching.config, "disk_root", "") or "")
        if not disk_root:
            return
        log_dir = os.path.join(
            os.path.dirname(os.path.dirname(disk_root.rstrip("/"))), "evolution"
        )
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, "records.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _recompute_logprob_and_ref(
        self, batch: DataProto, timing_raw: Dict[str, float], timer_prefix: str = ""
    ) -> DataProto:
        """Single old-log-prob recompute for the whole merged batch (branching path
        only) + reference log-prob. Pure move from `_prepare_ppo_batch`."""
        if self._branching_enabled():
            with _timer(f"{timer_prefix}log_prob", timing_raw):
                with torch.no_grad():
                    rollout_cfg = self.config.actor_rollout_ref.rollout
                    batch.meta_info["micro_batch_size"] = int(
                        rollout_cfg.log_prob_micro_batch_size
                    )
                    batch.meta_info["max_token_len"] = int(
                        rollout_cfg.get("log_prob_max_token_len_per_gpu", 16384)
                    )
                    batch.meta_info["use_dynamic_bsz"] = bool(
                        rollout_cfg.get("log_prob_use_dynamic_bsz", False)
                    )
                    batch.meta_info["temperature"] = float(rollout_cfg.temperature)
                    if getattr(self, "_pending_selection_dump", None):
                        batch.meta_info["compute_entropys"] = True
                    log_prob_output = self.actor_rollout_wg.compute_log_prob(batch)
                    batch = batch.union(log_prob_output)
                    batch.meta_info.pop("compute_entropys", None)
        if self.use_reference_policy:
            with _timer(f"{timer_prefix}ref", timing_raw):
                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                batch = batch.union(ref_log_prob)
        return batch

    def _dump_selection_observations(self, batch: DataProto) -> None:
        """Write the per-node observation JSONL for the random_generated mode.

        Reduces the per-token actor entropy (``batch.batch["entropys"]``, produced
        this step by the log-prob pass) to a per-(rollout, SEARCH-turn) mean/max
        using the SAME decode+parse+offset machinery as the critic, then joins it
        onto the stashed selection rows (which already carry v_pred / tree_target /
        outcome_mean) by (batch_uid, prefix_index). One JSONL row per raw candidate.
        No-op unless a pending dump was stashed AND entropy is present.
        """
        pending = getattr(self, "_pending_selection_dump", None)
        if not pending:
            return
        if "entropys" not in batch.batch:
            self._pending_selection_dump = None
            return
        response_width = batch.batch["responses"].shape[-1]
        env_loss_mask = (
            batch.batch["info_mask"][:, -response_width:].float()
            if "info_mask" in batch.batch
            else None
        )
        require_think = _turn_format_require_think_config(self)
        ntb = batch.non_tensor_batch
        for idx in range(len(batch)):
            if "rollout_type" in ntb:
                if str(ntb["rollout_type"][idx]) != "initial":
                    continue
            uid = str(ntb["uid"][idx]) if "uid" in ntb else ""
            if not uid:
                continue
            try:
                question = str(ntb["question"][idx])
                response_text, offsets = self.turn_critic._decode_response_with_offsets(
                    batch, idx
                )
                excluded_spans = (
                    _environment_text_spans_from_offsets(offsets, env_loss_mask[idx])
                    if env_loss_mask is not None
                    else None
                )
                parsed = _parse_traj(
                    question,
                    response_text,
                    excluded_spans=excluded_spans,
                    require_think=require_think,
                )
                response_mask = batch.batch["attention_mask"][
                    idx, -response_width:
                ].bool()
                ent_valid = (
                    batch.batch["entropys"][idx][response_mask]
                    .detach()
                    .float()
                    .cpu()
                    .tolist()
                )
            except Exception:
                continue
            for turn in parsed.turns:
                if turn.kind != TurnKind.SEARCH:
                    continue
                row = pending.get((uid, int(turn.prefix_index)))
                if row is None:
                    continue
                tok_ent = [
                    ent_valid[t]
                    for t, off in enumerate(offsets)
                    if t < len(ent_valid) and _overlaps(off, turn)
                ]
                if tok_ent:
                    row["entropy_mean"] = float(sum(tok_ent) / len(tok_ent))
                    row["entropy_max"] = float(max(tok_ent))
        out_dir = (
            Path(str(self.config.trainer.default_local_dir)) / "selection_observations"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"global_step_{self.global_steps}.jsonl"
        _cols = (
            "step",
            "qid",
            "uid",
            "node_id",
            "depth",
            "v_pred",
            "entropy_mean",
            "entropy_max",
            "tree_target",
            "outcome_mean",
            "n_rollouts_through",
            "mem_n_pre",
            "mem_v_pre",
            "branch_n",
            "branch_return_mean",
            "was_selected",
        )
        with out_path.open("w") as fh:
            for row in pending.values():
                fh.write(
                    json.dumps({c: row.get(c) for c in _cols}, ensure_ascii=False)
                    + "\n"
                )
        dropped = sorted({k for row in pending.values() for k in row} - set(_cols))
        if dropped:
            print(f"[selection_dump] not written (add to _cols if wanted): {dropped}")
        self._pending_selection_dump = None

    def _score_and_compute_advantage(
        self,
        batch: DataProto,
        timing_raw: Dict[str, float],
        metrics: Dict[str, float],
        timer_prefix: str = "",
    ) -> Tuple[DataProto, torch.Tensor, torch.Tensor]:
        """Reward → (branch diagnostics) → KL penalty → dispersion metrics →
        turn-critic advantage. Returns (batch, final_scores, final_returns).
        Pure move from `_prepare_ppo_batch`; behaviour/order unchanged."""
        with _timer(f"{timer_prefix}adv", timing_raw):
            with _timer(f"{timer_prefix}adv_reward", timing_raw):
                reward_tensor = self.reward_fn(batch)
            batch.batch["token_level_scores"] = reward_tensor
            final_scores = self._extract_final_scores(batch, reward_tensor)
            final_returns = self._extract_final_binary_returns(batch, reward_tensor)
            if not self.config.actor_rollout_ref.actor.use_kl_loss:
                batch, kl_metrics = apply_kl_penalty(
                    batch,
                    kl_ctrl=self.kl_ctrl,
                    kl_penalty=self.config.algorithm.kl_penalty,
                )
                metrics.update(kl_metrics)
            else:
                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
            metrics.update(
                _reward_dispersion_metrics(
                    batch=batch,
                    final_scores=final_scores,
                    final_returns=final_returns,
                    group_key=str(
                        self.config.trainer.get(
                            "actor_update_uncertainty_group_key", "index"
                        )
                    ),
                )
            )
            trajectory_rewards = _masked_response_sums(batch, "token_level_rewards")
            metrics["critic/rewards/std"] = _safe_std(
                trajectory_rewards.detach().float().cpu().numpy()
            )
            batch = self._compute_verl_advantage(
                batch, final_scores, final_returns, metrics, timing_raw=timing_raw
            )
        return (batch, final_scores, final_returns)

    def _maybe_attach_mc_targets(
        self,
        batch: DataProto,
        final_returns: Optional[torch.Tensor] = None,
        metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        if getattr(self, "mcts_branching", None) is None:
            return
        cfg = self.mcts_branching.config
        source = str(getattr(cfg, "critic_target_source", "rollout"))
        if source != "blended":
            return
        walks_arr = batch.non_tensor_batch.get("mcts_walks")
        if walks_arr is None:
            return
        owned_arr = batch.non_tensor_batch.get("mcts_walk_owned_from")
        store = self.mcts_branching.tree_store
        min_visit = int(getattr(cfg, "critic_target_min_visit", 1))
        blended = True
        if blended and final_returns is None:
            raise ValueError(
                "critic_target_source='blended' requires final_returns to build the single mixed target"
            )
        if blended and len(final_returns) < len(batch):
            raise ValueError(
                f"critic_target_source='blended' requires one final return per batch row: got {len(final_returns)} returns for {len(batch)} rows"
            )
        current_weight = float(getattr(cfg, "critic_target_current_weight", 0.7))
        n_rows = len(batch)
        mc_targets: List[Tuple[Optional[float], ...]] = []
        tree_load_failed = 0
        blended_count = 0
        blended_fallback_count = 0
        blended_abs_shift_sum = 0.0
        for idx in range(n_rows):
            try:
                walk = walks_arr[idx]
            except IndexError:
                walk = ()
            if not walk:
                mc_targets.append(())
                continue
            qid = str(_non_tensor_group_key(batch, idx, preferred_key="index"))
            try:
                tree = store.get_or_load(qid)
            except Exception as e:
                if tree_load_failed == 0:
                    print(
                        f"[mcts_mc_targets] tree load failed for qid={qid}: {type(e).__name__}: {e}"
                    )
                tree_load_failed += 1
                blended_fallback_count += len(walk)
                mc_targets.append(())
                continue
            r = None
            if blended and final_returns is not None and (idx < len(final_returns)):
                r = float(final_returns[idx].item())
            owned_from = 0
            if owned_arr is not None and idx < len(owned_arr):
                try:
                    owned_from = int(owned_arr[idx])
                except (TypeError, ValueError):
                    owned_from = 0
            row_targets: List[Optional[float]] = []
            for k, nid in enumerate(walk):
                try:
                    node = tree.get(nid)
                    n = int(node.visit_count)
                    vm = float(node.value_mean)
                    owned = k >= owned_from
                    if r is None:
                        raise ValueError(
                            f"missing final return for blended target row {idx}"
                        )
                    target = _blended_critic_target(
                        rollout_return=r,
                        node_value_sum=float(node.value_sum),
                        node_visit_count=n,
                        owned_by_rollout=owned,
                        current_weight=current_weight,
                        min_history_visits=min_visit,
                    )
                    row_targets.append(target)
                    if target is None:
                        blended_fallback_count += 1
                    else:
                        blended_count += 1
                        blended_abs_shift_sum += abs(float(target) - r)
                except Exception:
                    row_targets.append(None)
                    blended_fallback_count += 1
            mc_targets.append(tuple(row_targets))
        _mt = np.empty(len(mc_targets), dtype=object)
        for _i, _t in enumerate(mc_targets):
            _mt[_i] = _t
        batch.non_tensor_batch["mcts_mc_targets"] = _mt
        if metrics is not None:
            metrics["mcts_branching/mc_target_tree_load_failed"] = float(
                tree_load_failed
            )
            metrics["mcts_branching/blended_target_active"] = 1.0
            metrics["mcts_branching/blended_target_current_weight"] = current_weight
            metrics["mcts_branching/blended_target_tree_weight"] = 1.0 - current_weight
            metrics["mcts_branching/blended_target_prefix_count"] = float(blended_count)
            metrics["mcts_branching/blended_target_fallback_count"] = float(
                blended_fallback_count
            )
            metrics["mcts_branching/blended_target_mean_abs_shift_from_return"] = (
                blended_abs_shift_sum / max(float(blended_count), 1.0)
            )

    def _compute_verl_advantage(
        self,
        batch: DataProto,
        final_scores: torch.Tensor,
        final_returns: torch.Tensor,
        metrics: Dict[str, float],
        timing_raw: Optional[Dict[str, float]] = None,
    ) -> DataProto:
        """Compute advantages through the configured verl estimator branch."""
        _tr = timing_raw if timing_raw is not None else {}
        adv_estimator = str(
            self.config.algorithm.get("adv_estimator", "turn_critic")
        ).lower()
        with _timer("adv_mc_targets", _tr):
            self._maybe_attach_mc_targets(batch, final_returns, metrics=metrics)
        if is_turn_critic_adv_estimator(adv_estimator):
            batch.non_tensor_batch["apvt_terminal"] = (
                final_returns.detach().cpu().numpy()
            )
            turn_targets = self._select_turn_advantage_targets(
                final_scores, final_returns
            )
            with _timer("adv_turn_critic", _tr):
                batch, turn_metrics = compute_turn_critic_advantage(
                    batch,
                    turn_critic=self.turn_critic,
                    turn_targets=turn_targets,
                    final_scores=final_scores,
                )
            metrics.update(turn_metrics)
            metrics.update(_actor_train_token_metrics(batch))
            self._sync_actor_kl_loss_coef(batch, metrics)
            return batch
        batch = verl_compute_advantage(
            batch,
            adv_estimator=adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
        )
        if (
            self.config.do_search
            and self.config.actor_rollout_ref.actor.state_masking
            and ("loss_mask" not in batch.batch)
        ):
            batch, mask_metrics = self._create_loss_mask(batch, {})
            metrics.update(mask_metrics)
        metrics.update(_actor_train_token_metrics(batch))
        return batch

    def _collect_actor_update_batch(
        self,
        batch_dict: Dict[str, Any],
        prepared: PreparedPPOBatch,
        gen_config: GenerationConfig,
        generation_manager: LLMGenerationManager,
        timing_raw: Dict[str, float],
        metrics: Dict[str, float],
    ) -> ActorUpdateFilterResult:
        cfg = self.config.trainer
        target_trajectories = int(
            cfg.get("actor_update_resample_target_trajectories", 0)
        )
        if target_trajectories <= 0:
            target_trajectories = len(prepared.batch)
        max_attempts = int(cfg.get("actor_update_resample_attempts", 0))
        raw_results: List[ActorUpdateFilterResult] = []
        first = self._filter_actor_update_batch(
            prepared.batch, prepared.final_scores, prepared.final_returns, align=False
        )
        raw_results.append(first)
        total_raw_kept = first.kept
        attempts_used = 0
        generated_trajectories = 0
        while total_raw_kept < target_trajectories and attempts_used < max_attempts:
            attempts_used += 1
            extra = self._prepare_ppo_batch(
                batch_dict=batch_dict,
                gen_config=gen_config,
                generation_manager=generation_manager,
                timing_raw=timing_raw,
                timer_prefix=f"resample{attempts_used}_",
            )
            generated_trajectories += len(extra.batch)
            extra_result = self._filter_actor_update_batch(
                extra.batch, extra.final_scores, extra.final_returns, align=False
            )
            raw_results.append(extra_result)
            total_raw_kept += extra_result.kept
        kept_batches = [
            result.batch
            for result in raw_results
            if result.batch is not None and result.kept > 0
        ]
        quality_dropped = sum((result.quality_dropped for result in raw_results))
        uncertainty_dropped = sum(
            (result.uncertainty_dropped for result in raw_results)
        )
        prealign_dropped = sum((result.dropped for result in raw_results))
        uncertainty_groups_kept = sum(
            (result.uncertainty_groups_kept for result in raw_results)
        )
        uncertainty_groups_dropped = sum(
            (result.uncertainty_groups_dropped for result in raw_results)
        )
        metrics["actor/resample_attempts_used"] = float(attempts_used)
        metrics["actor/resample_generated_trajectories"] = float(generated_trajectories)
        metrics["actor/resample_raw_kept_trajectories"] = float(total_raw_kept)
        metrics["actor/resample_target_trajectories"] = float(target_trajectories)
        total_generated_trajectories = len(prepared.batch) + generated_trajectories
        metrics["actor/resample_raw_kept_ratio"] = (
            float(total_raw_kept) / float(total_generated_trajectories)
            if total_generated_trajectories > 0
            else 0.0
        )
        if not kept_batches:
            return ActorUpdateFilterResult(
                batch=None,
                kept=0,
                dropped=prealign_dropped,
                quality_dropped=quality_dropped,
                uncertainty_dropped=uncertainty_dropped,
                uncertainty_groups_kept=uncertainty_groups_kept,
                uncertainty_groups_dropped=uncertainty_groups_dropped,
            )
        combined = (
            kept_batches[0]
            if len(kept_batches) == 1
            else self._concat_dataproto_batches(kept_batches)
        )
        if len(combined) > target_trajectories:
            combined = self._select_dataproto_indices(
                combined, np.arange(target_trajectories, dtype=np.int64)
            )
        alignment_dropped = 0
        alignment_added = 0
        align_to_mini_batch = _as_bool(
            cfg.get("actor_update_align_to_mini_batch", True)
        )
        actor_rollout_ref_cfg = self.config.get("actor_rollout_ref", {})
        actor_cfg = (
            actor_rollout_ref_cfg.get("actor", {})
            if hasattr(actor_rollout_ref_cfg, "get")
            else {}
        )
        mini_batch_size = (
            int(actor_cfg.get("ppo_mini_batch_size", 0))
            if hasattr(actor_cfg, "get")
            else 0
        )
        if align_to_mini_batch and mini_batch_size > 0:
            combined, alignment_dropped, alignment_added = (
                self._align_actor_update_batch(combined, mini_batch_size)
            )
            if combined is None:
                return ActorUpdateFilterResult(
                    batch=None,
                    kept=0,
                    dropped=prealign_dropped + alignment_dropped,
                    quality_dropped=quality_dropped,
                    uncertainty_dropped=uncertainty_dropped,
                    alignment_dropped=alignment_dropped,
                    alignment_added=alignment_added,
                    uncertainty_groups_kept=uncertainty_groups_kept,
                    uncertainty_groups_dropped=uncertainty_groups_dropped,
                )
        metrics.update(_valid_action_metrics(combined, prefix="actor/update_env"))
        return ActorUpdateFilterResult(
            batch=combined,
            kept=len(combined),
            dropped=prealign_dropped + alignment_dropped,
            quality_dropped=quality_dropped,
            uncertainty_dropped=uncertainty_dropped,
            alignment_dropped=alignment_dropped,
            alignment_added=alignment_added,
            uncertainty_groups_kept=uncertainty_groups_kept,
            uncertainty_groups_dropped=uncertainty_groups_dropped,
        )

    def _validate(self):
        import sys

        vray = sys.modules[RayPPOTrainer.__module__]
        if not hasattr(vray, "LLMGenerationManager"):
            return self._add_val_macro_average(super()._validate())
        orig_gm = vray.LLMGenerationManager
        if getattr(self, "_task", "search") == "webshop":
            from recipe.webshop_support import ChainWebShopGenerationManager

            env_url = str(self.config.get("webshop_env_url", "http://127.0.0.1:8008"))
            history_length = int(self.config.get("webshop_history_length", 2))
            max_prompt_chars = int(self.config.get("webshop_max_prompt_chars", 13000))

            class _ConfiguredWebShopManager(ChainWebShopGenerationManager):
                def __init__(inner_self, *args, **kwargs):
                    super().__init__(
                        *args,
                        env_url=env_url,
                        history_length=history_length,
                        max_prompt_chars=max_prompt_chars,
                        **kwargs,
                    )

            vray.LLMGenerationManager = _ConfiguredWebShopManager
        elif getattr(self, "_task", "search") == "alfworld":
            from recipe.alfworld_support import ChainAlfWorldGenerationManager

            env_url = str(self.config.get("alfworld_env_url", "http://127.0.0.1:8009"))
            history_length = int(self.config.get("alfworld_history_length", 2))
            max_prompt_chars = int(self.config.get("alfworld_max_prompt_chars", 12000))

            class _ConfiguredAlfWorldManager(ChainAlfWorldGenerationManager):
                def __init__(inner_self, *args, **kwargs):
                    super().__init__(
                        *args,
                        env_url=env_url,
                        history_length=history_length,
                        max_prompt_chars=max_prompt_chars,
                        **kwargs,
                    )

            vray.LLMGenerationManager = _ConfiguredAlfWorldManager
        elif self.config.trainer.get("invalid_action_continue", False):

            class _ContinueInvalidSearchManager(LLMGenerationManager):
                def __init__(inner_self, *args, **kwargs):
                    kwargs["config"].invalid_action_continue = True
                    super().__init__(*args, **kwargs)

            vray.LLMGenerationManager = _ContinueInvalidSearchManager
        else:
            vray.LLMGenerationManager = LLMGenerationManager
        original_val_loader = self.val_dataloader
        selected_games = None
        try:
            if (
                getattr(self, "_task", "search") == "alfworld"
                and self.config.get("alfworld_eval_protocol", "full") == "treeppo_multi"
            ):
                from environment.alfworld.evaluation import validation_indices
                from verl.utils.dataset.rl_dataset import collate_fn

                eval_round = getattr(self, "_alfworld_eval_round", 0)
                indices, selected_games = validation_indices(
                    self.val_dataset, eval_round
                )
                self.val_dataloader = [
                    collate_fn([self.val_dataset[i] for i in indices])
                ]
            metrics = self._add_val_macro_average(super()._validate())
            if getattr(self, "_task", "search") == "alfworld":
                score = metrics.get("val/test_score/alfworld_valid_seen")
                if score is not None:
                    metrics["val/success_rate"] = score
                if selected_games is not None:
                    metrics["val/episodes"] = len(selected_games)
                    metrics["val/unique_games"] = len(set(selected_games))
                    from pathlib import Path
                    import json

                    folder = (
                        Path(self.config.trainer.default_local_dir)
                        / "validation_protocol"
                    )
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / f"step_{self.global_steps}.json").write_text(
                        json.dumps(
                            {
                                "protocol": "treeppo_multi",
                                "round": eval_round,
                                "seed": 1000,
                                "temperature": 0.4,
                                "max_turns": self.config.max_turns,
                                "invalid_action_stop_count": 0,
                                "games": selected_games,
                                "metrics": metrics,
                            },
                            indent=2,
                        )
                        + "\n"
                    )
                    self._alfworld_eval_round = eval_round + 1
            return metrics
        finally:
            self.val_dataloader = original_val_loader
            vray.LLMGenerationManager = orig_gm

    @staticmethod
    def _add_val_macro_average(metrics):
        """Add a combined ``val/test_score/mean`` alongside verl's per-dataset
        ``val/test_score/<data_source>`` breakdown (which it already emits). The
        aggregate is a MACRO-average — equal weight per dataset, matching the "Avg"
        convention in QA benchmark tables — so a large val set (e.g. 1024 hotpotqa)
        doesn't swamp a small one (e.g. 125 bamboogle). Per-dataset keys are left
        untouched. No-op if there are no per-dataset val scores."""
        if not isinstance(metrics, dict):
            return metrics
        per_ds = [
            v
            for k, v in metrics.items()
            if k.startswith("val/test_score/") and k != "val/test_score/mean"
        ]
        if per_ds:
            metrics["val/test_score/mean"] = float(sum(per_ds) / len(per_ds))
        return metrics

    def fit(self):
        logger = self.logger
        self._explicit_checkpoint_steps()
        self.global_steps = 0
        import random as _random

        _seed = int(self.config.data.get("seed", 42))
        _random.seed(_seed)
        np.random.seed(_seed)
        torch.manual_seed(_seed)
        torch.cuda.manual_seed_all(_seed)
        print(f"[tree_ppo] global seed fixed to {_seed}")
        self._task = str(self.config.get("task", "search")).lower()
        _set_active_task(self._task)
        self._load_training_state()
        self._initialize_tree_value_memory_runtime()
        if self.val_reward_fn is not None and self.config.trainer.get(
            "val_before_train", True
        ):
            from pprint import pprint

            cached = self._maybe_load_cached_val_metrics()
            if cached is not None:
                val_metrics = cached
                pprint(f"Initial validation metrics (cached): {val_metrics}")
            else:
                val_metrics = self._validate()
                pprint(f"Initial validation metrics: {val_metrics}")
                self._save_val_metrics_cache(val_metrics)
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return
        self.global_steps += 1
        gen_config = GenerationConfig(
            rollout_keep_awake=bool(
                self.config.trainer.get("rollout_keep_awake", False)
            ),
            max_turns=self.config.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_obs_length=self.config.data.max_obs_length,
            num_gpus=self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes,
            no_think_rl=self.config.algorithm.no_think_rl,
            search_url=self.config.retriever.url,
            topk=self.config.retriever.topk,
            max_invalid_actions=int(
                self.config.trainer.get("invalid_action_stop_count", 0)
            ),
            invalid_action_continue=bool(
                self.config.trainer.get("invalid_action_continue", False)
            ),
            force_answer_on_max_turns=bool(
                self.config.trainer.get("force_answer_on_max_turns", False)
            ),
            webshop_history_length=int(self.config.get("webshop_history_length", 2)),
            webshop_max_prompt_chars=int(
                self.config.get("webshop_max_prompt_chars", 13000)
            ),
        )
        if self._task == "webshop":
            from recipe.tree_ppo.tree_rollout import WebShopGenerationManager

            generation_manager = WebShopGenerationManager(
                tokenizer=self.tokenizer,
                actor_rollout_wg=self.actor_rollout_wg,
                config=gen_config,
                env_url=str(
                    self.config.get("webshop_env_url", "http://127.0.0.1:8008")
                ),
            )
        elif self._task == "alfworld":
            from recipe.alfworld_support import AlfWorldGenerationManager

            generation_manager = AlfWorldGenerationManager(
                tokenizer=self.tokenizer,
                actor_rollout_wg=self.actor_rollout_wg,
                config=gen_config,
                env_url=str(
                    self.config.get("alfworld_env_url", "http://127.0.0.1:8009")
                ),
                history_length=int(self.config.get("alfworld_history_length", 2)),
                max_prompt_chars=int(
                    self.config.get("alfworld_max_prompt_chars", 12000)
                ),
            )
        else:
            generation_manager = LLMGenerationManager(
                tokenizer=self.tokenizer,
                actor_rollout_wg=self.actor_rollout_wg,
                config=gen_config,
            )
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                print(f"epoch {epoch}, step {self.global_steps}")
                metrics = {}
                timing_raw = {}
                self._on_step_begin()
                with _timer("step", timing_raw):
                    with _timer("prepare_total", timing_raw):
                        prepared = self._prepare_ppo_batch(
                            batch_dict=batch_dict,
                            gen_config=gen_config,
                            generation_manager=generation_manager,
                            timing_raw=timing_raw,
                        )
                    batch = prepared.batch
                    final_scores = prepared.final_scores
                    final_returns = prepared.final_returns
                    metrics.update(prepared.metrics)
                    with _timer("rollout_cases", timing_raw):
                        self._save_rollout_cases(batch, final_scores, final_returns)
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        self._run_actor_update(
                            batch_dict=batch_dict,
                            prepared=prepared,
                            batch=batch,
                            gen_config=gen_config,
                            generation_manager=generation_manager,
                            timing_raw=timing_raw,
                            metrics=metrics,
                        )
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            val_metrics.update(
                                self._validate_turn_critic_ranking(generation_manager)
                            )
                        metrics.update(val_metrics)
                    if self._checkpoint_due():
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()
                            self._save_turn_critic_checkpoint()
                            if getattr(self, "_task", None) == "alfworld":
                                marker_dir = (
                                    Path(str(self.config.trainer.default_local_dir))
                                    / "completed"
                                )
                                marker_dir.mkdir(parents=True, exist_ok=True)
                                marker = (
                                    marker_dir / f"global_step_{self.global_steps}.json"
                                )
                                temporary = marker.with_suffix(".tmp")
                                temporary.write_text(
                                    json.dumps({"step": self.global_steps}) + "\n"
                                )
                                os.replace(temporary, marker)
                metrics.update(compute_data_metrics(batch=batch, use_critic=False))
                if "critic/score/mean" in metrics:
                    metrics["critic/score/merged_mean"] = metrics["critic/score/mean"]
                metrics.update(
                    compute_timing_metrics(batch=batch, timing_raw=timing_raw)
                )
                metrics.update(self._compute_diagnostic_metrics(batch))
                logger.log(data=_slim_metrics(metrics), step=self.global_steps)
                self.global_steps += 1
                if self.global_steps >= self.total_training_steps:
                    self._save_final_checkpoint_artifacts()
                    if self.val_reward_fn is not None:
                        val_metrics = self._validate()
                        val_metrics.update(
                            self._validate_turn_critic_ranking(generation_manager)
                        )
                        from pprint import pprint

                        pprint(f"Final validation metrics: {val_metrics}")
                        logger.log(data=val_metrics, step=self.global_steps)
                    return

    def _explicit_checkpoint_steps(self) -> set[int] | None:
        steps = self.config.trainer.get("checkpoint_steps", None)
        if steps is None:
            return None
        from omegaconf import ListConfig

        if not isinstance(steps, (list, tuple, ListConfig)) or any(
            (
                isinstance(step, bool)
                or not isinstance(step, int)
                or step < 1
                or (step >= self.total_training_steps)
                for step in steps
            )
        ):
            raise ValueError(
                "checkpoint_steps must be a list of update steps in [1, total_training_steps)"
            )
        return set(steps)

    def _checkpoint_due(self) -> bool:
        steps = self._explicit_checkpoint_steps()
        if steps is not None:
            return self.global_steps in steps
        frequency = int(self.config.trainer.save_freq)
        return frequency > 0 and (
            self.global_steps % frequency == 0
            or self.global_steps + 1 >= self.total_training_steps
        )

    def _save_final_checkpoint_artifacts(self) -> None:
        if self._explicit_checkpoint_steps() is not None:
            return
        self._save_turn_critic_checkpoint(tag="final")
        if self._mcts_branching_enabled():
            _mcts_snapshot_plugin_state(
                self.mcts_branching, self._mcts_snapshot_dir(tag="final")
            )
        if int(
            self.config.trainer.critic_warmup
        ) >= self.total_training_steps and self.config.trainer.get(
            "save_coldstart_optimizer", True
        ):
            self.turn_critic.save_training_state(
                os.path.join(
                    str(self.config.trainer.default_local_dir),
                    "critic_training_state_final",
                )
            )

    def _on_step_begin(self) -> None:
        """Hook fired once per training step, before the `step` timer. Default
        no-op; `VerlNativeTurnCriticPPOTrainer` overrides it to snapshot the
        warmup-end critic + tree. (PR3: shared fit loop, mode-specific behaviour
        moved to hooks.)"""
        return None

    def _run_actor_update(
        self,
        *,
        batch_dict: Dict[str, Any],
        prepared: PreparedPPOBatch,
        batch: DataProto,
        gen_config: GenerationConfig,
        generation_manager: LLMGenerationManager,
        timing_raw: Dict[str, float],
        metrics: Dict[str, float],
    ) -> None:
        """Actor update strategy hook (called only when past critic_warmup).
        Base = Tree-PPO filter/resample path. `VerlNativeTurnCriticPPOTrainer`
        overrides with the direct verl actor update."""
        metrics.update(
            _response_length_metrics(
                batch,
                int(self.config.trainer.get("actor_update_max_response_length", 0)),
            )
        )
        with _timer("update_actor", timing_raw):
            actor_batch = self._collect_actor_update_batch(
                batch_dict=batch_dict,
                prepared=prepared,
                gen_config=gen_config,
                generation_manager=generation_manager,
                timing_raw=timing_raw,
                metrics=metrics,
            )
            metrics["actor/filter_dropped_trajectories"] = float(actor_batch.dropped)
            metrics["actor/filter_kept_trajectories"] = float(actor_batch.kept)
            metrics["actor/filter_quality_dropped_trajectories"] = float(
                actor_batch.quality_dropped
            )
            metrics["actor/filter_uncertainty_dropped_trajectories"] = float(
                actor_batch.uncertainty_dropped
            )
            metrics["actor/filter_alignment_dropped_trajectories"] = float(
                actor_batch.alignment_dropped
            )
            metrics["actor/filter_alignment_added_trajectories"] = float(
                actor_batch.alignment_added
            )
            metrics["actor/filter_uncertainty_kept_groups"] = float(
                actor_batch.uncertainty_groups_kept
            )
            metrics["actor/filter_uncertainty_dropped_groups"] = float(
                actor_batch.uncertainty_groups_dropped
            )
            if actor_batch.batch is not None and actor_batch.kept > 0:
                _check_actor_batch_finite(
                    actor_batch.batch, where="TurnCriticPPOTrainer.fit"
                )
                actor_output = self.actor_rollout_wg.update_actor(actor_batch.batch)
                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                metrics.update(actor_output_metrics)

    def _save_turn_critic_checkpoint(self, tag: str | None = None) -> None:
        output_root = str(self.config.trainer.default_local_dir)
        suffix = tag or f"global_step_{self.global_steps}"
        output_dir = os.path.join(output_root, "turn_critic", suffix)
        self.turn_critic.save_checkpoint(output_dir)

    def _training_state_dir(self, tag: str | None = None) -> str:
        output_root = str(self.config.trainer.default_local_dir)
        suffix = tag or f"global_step_{self.global_steps}"
        return os.path.join(output_root, "training_state", suffix)

    def _val_before_train_cache_key(self) -> str:
        """Deterministic cache key from (actor model, val data, decoding params).

        Two runs with identical (actor, val_file, val_data_num, decoding params)
        will produce byte-identical val_before_train metrics, so we can skip
        the ~5-10min recompute on relaunch.
        """
        cfg = self.config
        keymap = {
            "actor_model_path": str(cfg.actor_rollout_ref.model.path),
            "val_file": str(cfg.data.val_files),
            "val_data_num": int(cfg.data.get("val_data_num", -1)),
            "val_batch_size": int(cfg.data.val_batch_size),
            "max_prompt_length": int(cfg.data.max_prompt_length),
            "max_response_length": int(cfg.data.max_response_length),
            "max_obs_length": int(cfg.data.get("max_obs_length", -1)),
            "max_turns": int(cfg.get("max_turns", -1)),
            "rollout_temperature": float(cfg.actor_rollout_ref.rollout.temperature),
            "rollout_top_p": float(cfg.actor_rollout_ref.rollout.top_p),
            "retriever_url": str(cfg.retriever.url)
            if cfg.get("retriever") is not None
            else "",
            "retriever_topk": int(cfg.retriever.topk)
            if cfg.get("retriever") is not None
            else -1,
        }
        blob = json.dumps(keymap, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def _val_before_train_cache_path(self) -> str:
        root = str(
            self.config.trainer.get(
                "val_before_train_cache_dir",
                os.path.join(
                    os.path.dirname(str(self.config.trainer.default_local_dir)),
                    ".val_cache",
                ),
            )
        )
        return os.path.join(root, f"{self._val_before_train_cache_key()}.json")

    def _maybe_load_cached_val_metrics(self) -> dict | None:
        if not _as_bool(self.config.trainer.get("val_before_train_cache", True)):
            return None
        path = self._val_before_train_cache_path()
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                blob = json.load(f)
            return {str(k): float(v) for k, v in blob["metrics"].items()}
        except Exception as exc:
            print(f"[val_cache] failed to read {path}: {exc}; will recompute")
            return None

    def _save_val_metrics_cache(self, metrics: dict) -> None:
        if not _as_bool(self.config.trainer.get("val_before_train_cache", True)):
            return
        path = self._val_before_train_cache_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keymap_blob = {
            "metrics": {str(k): float(v) for k, v in metrics.items()},
            "key_hash": self._val_before_train_cache_key(),
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(keymap_blob, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
        print(f"[val_cache] saved → {path}")

    def _mcts_snapshot_dir(self, tag: str | None = None) -> str:
        output_root = str(self.config.trainer.default_local_dir)
        suffix = tag or f"global_step_{self.global_steps}"
        return os.path.join(output_root, "mcts_state", "snapshots", suffix)

    @staticmethod
    def _mcts_snapshot_dir_for_state(state_dir: str) -> str:
        """`<root>/training_state/<tag>` -> `<root>/mcts_state/snapshots/<tag>`.

        Derived from the resumed state dir, NOT from this run's default_local_dir, so
        resuming into a fresh output dir finds the tree that goes with the critic.
        """
        state_dir = os.path.normpath(str(state_dir))
        return os.path.join(
            os.path.dirname(os.path.dirname(state_dir)),
            "mcts_state",
            "snapshots",
            os.path.basename(state_dir),
        )

    def _save_checkpoint(self):
        super()._save_checkpoint()
        if self.config.trainer.get("save_training_state", False):
            self._save_training_state()

    def _save_training_state(self):
        state_dir = self._training_state_dir()
        os.makedirs(state_dir, exist_ok=True)
        self.turn_critic.save_training_state(state_dir)
        with open(os.path.join(state_dir, "phase_state.json"), "w") as stream:
            json.dump(
                {
                    "global_step": self.global_steps,
                    "actor_checkpoint": os.path.join(
                        str(self.config.trainer.default_local_dir),
                        "actor",
                        f"global_step_{self.global_steps}",
                    ),
                    "dataloader_exact_resume_verified": False,
                },
                stream,
                indent=2,
            )
        if self._mcts_branching_enabled():
            info = _mcts_snapshot_plugin_state(
                self.mcts_branching, self._mcts_snapshot_dir()
            )
            print(f"[mcts_snapshot] step={self.global_steps} {info}")
        runtime = getattr(self, "tree_value_memory_runtime", None)
        if runtime is not None:
            path = runtime.snapshot(
                self._training_state_dir(), step_id=int(self.global_steps)
            )
            print(
                f"[tree_value_memory_checkpoint] step={self.global_steps} path={path}",
                flush=True,
            )

    def _load_training_state(self):
        resume_from = self.config.trainer.get("resume_from", None)
        if not resume_from:
            critic_init = self.config.trainer.get("turn_critic_init_state", "")
            if critic_init:
                self.turn_critic.load_training_state(str(critic_init))
                print(
                    f"[critic_phase_init] restored model and optimizer from {critic_init}",
                    flush=True,
                )
            return
        super()._load_training_state()
        self.turn_critic.load_training_state(resume_from)
        if self._mcts_branching_enabled():
            snap_dir = self._mcts_snapshot_dir_for_state(resume_from)
            if not os.path.exists(snap_dir):
                raise FileNotFoundError(
                    f"mcts_branching is enabled but no tree snapshot exists for resume_from={resume_from!r} (looked for {snap_dir}). Resuming without it would silently drop the question tree. Point resume_from at a step that has a snapshot, or disable mcts_branching."
                )
            info = _mcts_restore_plugin_state(self.mcts_branching, snap_dir)
            print(f"[mcts_restore] step={self.global_steps} from={snap_dir} {info}")

    def _extract_final_binary_returns(
        self, batch: DataProto, reward_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Extract final EM returns before KL or shaped step rewards are applied."""
        final_scores = TurnCriticPPOTrainer._extract_final_scores(batch, reward_tensor)
        if getattr(self, "_task", "search") == "webshop":
            return (final_scores >= 1.0 - 1e-06).float()
        return (final_scores > 0.5).float()

    @staticmethod
    def _extract_final_scores(
        batch: DataProto, reward_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Extract the final scalar reward from the last response token."""
        response_width = batch.batch["responses"].shape[-1]
        response_mask = batch.batch["attention_mask"][:, -response_width:].bool()
        final_indices = response_mask.long().sum(dim=-1).clamp(min=1) - 1
        return reward_tensor.gather(1, final_indices[:, None]).squeeze(-1).float()

    def _select_turn_advantage_targets(
        self, final_scores: torch.Tensor, final_returns: torch.Tensor
    ) -> torch.Tensor:
        """Choose the Monte-Carlo target used by the turn critic and actor advantages."""
        source = str(
            self.config.trainer.get("turn_advantage_return_source", "return")
        ).lower()
        if source in {"return", "returns", "binary", "final_return", "final_returns"}:
            return final_returns
        if source in {"score", "scores", "final_score", "final_scores"}:
            return final_scores
        raise ValueError(
            f"Unsupported trainer.turn_advantage_return_source={source!r}; expected 'return' or 'score'. The former 'tree' mode was removed because it sent semantic Memory means directly to actor returns."
        )

    def _rollout_case_config(self) -> Tuple[int, int, int, float, int, int, bool]:
        cfg = self.config.trainer
        return (
            int(cfg.get("rollout_case_save_freq", 10)),
            int(cfg.get("rollout_case_positive_count", 5)),
            int(cfg.get("rollout_case_low_reward_count", 5)),
            float(cfg.get("rollout_case_low_reward_threshold", 0.2)),
            int(cfg.get("rollout_case_warmup_steps", 0)),
            int(cfg.get("rollout_case_warmup_save_freq", 0)),
            _as_bool(cfg.get("rollout_case_save_all", False)),
        )

    def _should_save_rollout_cases(self, batch: DataProto | None = None) -> bool:
        (
            save_freq,
            _positive_count,
            _low_reward_count,
            _low_reward_threshold,
            warmup_steps,
            warmup_save_freq,
            _save_all,
        ) = self._rollout_case_config()
        active_freq = save_freq
        if warmup_steps > 0 and self.global_steps <= warmup_steps:
            active_freq = warmup_save_freq
        if active_freq <= 0:
            scheduled = False
        else:
            scheduled = self.global_steps % active_freq == 0
        if scheduled:
            return True
        if batch is None:
            return False
        threshold = float(
            self.config.trainer.get("rollout_case_save_valid_action_ratio_below", 0.0)
        )
        if threshold <= 0.0:
            return False
        turns_stats = np.asarray(
            batch.meta_info.get("turns_stats", []), dtype=np.float64
        )
        valid_action_stats = np.asarray(
            batch.meta_info.get("valid_action_stats", []), dtype=np.float64
        )
        if turns_stats.size == 0 or valid_action_stats.size != turns_stats.size:
            return False
        total_turns = float(turns_stats.sum())
        if total_turns <= 0.0:
            return False
        valid_action_ratio = float(valid_action_stats.sum()) / total_turns
        return valid_action_ratio < threshold

    def _save_rollout_cases(
        self, batch: DataProto, final_scores: torch.Tensor, final_returns: torch.Tensor
    ) -> None:
        (
            _save_freq,
            positive_count,
            low_reward_count,
            low_reward_threshold,
            _warmup_steps,
            _warmup_save_freq,
            save_all,
        ) = self._rollout_case_config()
        if not self._should_save_rollout_cases(batch):
            return
        case_summaries: List[Dict[str, Any]] = []
        records: List[Dict[str, Any]] = []
        scores = final_scores.detach().float().cpu().tolist()
        binary_returns = final_returns.detach().float().cpu().tolist()
        response_width = batch.batch["responses"].shape[-1]
        response_lengths = (
            batch.batch["attention_mask"][:, -response_width:]
            .sum(dim=-1)
            .detach()
            .cpu()
            .tolist()
        )
        env_loss_mask = (
            batch.batch["info_mask"][:, -response_width:].float()
            if "info_mask" in batch.batch
            else torch.ones_like(batch.batch["responses"], dtype=torch.float32)
        )
        actor_loss_mask = (
            batch.batch["loss_mask"][:, -response_width:].float()
            if "loss_mask" in batch.batch
            else env_loss_mask
        )

        def _pad_meta_list(lst, target_len, fill=None):
            lst = list(lst)
            if len(lst) < target_len:
                lst = lst + [fill] * (target_len - len(lst))
            return lst

        batch_len = len(batch)
        turns_stats = _pad_meta_list(batch.meta_info.get("turns_stats", []), batch_len)
        valid_action_stats = _pad_meta_list(
            batch.meta_info.get("valid_action_stats", []), batch_len
        )
        valid_search_stats = _pad_meta_list(
            batch.meta_info.get("valid_search_stats", []), batch_len
        )
        invalid_action_stats = _pad_meta_list(
            batch.meta_info.get("invalid_action_stats", []), batch_len
        )
        turn_critic_case_scores = _pad_meta_list(
            batch.meta_info.get("turn_critic_case_scores", []), batch_len, fill={}
        )
        for idx in range(len(batch)):
            question = str(batch.non_tensor_batch["question"][idx])
            response, offsets = self.turn_critic._decode_response_with_offsets(
                batch, idx
            )
            excluded_spans = _environment_text_spans_from_offsets(
                offsets, env_loss_mask[idx]
            )
            parsed = _parse_traj(question, response, excluded_spans=excluded_spans)
            actor_update_segments = _text_segments_from_token_mask(
                response, offsets, actor_loss_mask[idx]
            )
            environment_segments = [
                {"start": int(start), "end": int(end), "text": response[start:end]}
                for start, end in excluded_spans
            ]
            reward = float(scores[idx])
            final_return = float(binary_returns[idx])
            turn_count = len(parsed.turns)
            valid_action_count = valid_action_stats[idx]
            turn_stat = turns_stats[idx]
            critic_scores = (
                turn_critic_case_scores[idx]
                if idx < len(turn_critic_case_scores)
                and isinstance(turn_critic_case_scores[idx], dict)
                else {}
            )
            valid_action_ratio = (
                float(valid_action_count) / max(float(turn_stat), 1.0)
                if valid_action_count is not None and turn_stat is not None
                else None
            )
            case_summaries.append(
                {
                    "reward": reward,
                    "final_return": final_return,
                    "success": final_return >= 1.0,
                    "turn_count": turn_count,
                }
            )
            records.append(
                {
                    "global_step": int(self.global_steps),
                    "batch_index": int(idx),
                    "uid": self._non_tensor_value(batch, "uid", idx),
                    "index": self._non_tensor_value(batch, "index", idx),
                    "rollout_type": self._non_tensor_value(batch, "rollout_type", idx),
                    "branch_source_index": self._non_tensor_value(
                        batch, "branch_source_index", idx
                    ),
                    "branch_turn_index": self._non_tensor_value(
                        batch, "branch_turn_index", idx
                    ),
                    "branch_prefix_searches": self._non_tensor_value(
                        batch, "branch_prefix_searches", idx
                    ),
                    "branch_child_prefix_searches": self._non_tensor_value(
                        batch, "branch_child_prefix_searches", idx
                    ),
                    "branch_delta_value": self._non_tensor_value(
                        batch, "branch_delta_value", idx
                    ),
                    "branch_value": self._non_tensor_value(batch, "branch_value", idx),
                    "branch_parent_value": self._non_tensor_value(
                        batch, "branch_parent_value", idx
                    ),
                    "branch_child_value": self._non_tensor_value(
                        batch, "branch_child_value", idx
                    ),
                    "branch_priority": self._non_tensor_value(
                        batch, "branch_priority", idx
                    ),
                    "question": question,
                    "reward": reward,
                    "final_return": final_return,
                    "success": final_return >= 1.0,
                    "response_length": int(response_lengths[idx]),
                    "turns_stats": None
                    if turns_stats[idx] is None
                    else int(turns_stats[idx]),
                    "valid_action_stats": None
                    if valid_action_stats[idx] is None
                    else int(valid_action_stats[idx]),
                    "valid_action_ratio": valid_action_ratio,
                    "valid_search_stats": None
                    if valid_search_stats[idx] is None
                    else int(valid_search_stats[idx]),
                    "invalid_action_stats": None
                    if invalid_action_stats[idx] is None
                    else int(invalid_action_stats[idx]),
                    "turn_count": turn_count,
                    "search_count": len(parsed.searches),
                    "searches": list(parsed.searches),
                    "raw_unmasked_response": response,
                    "environment_spans": [
                        [int(start), int(end)] for start, end in excluded_spans
                    ],
                    "environment_segments": environment_segments,
                    "actor_update_segments": actor_update_segments,
                    "actor_update_text": "\n\n".join(
                        (segment["text"] for segment in actor_update_segments)
                    ),
                    "critic_prefixes": critic_scores.get(
                        "critic_prefix_texts", list(parsed.prefixes)
                    ),
                    "critic_final_prefix": critic_scores.get(
                        "critic_prefix_texts", list(parsed.prefixes)
                    )[-1]
                    if critic_scores.get("critic_prefix_texts", list(parsed.prefixes))
                    else "",
                    "critic_prefix_values": critic_scores.get(
                        "critic_prefix_values", []
                    ),
                    "critic_delta_values": critic_scores.get("critic_delta_values", []),
                    "critic_turn_scores": critic_scores.get("critic_turn_scores", []),
                    "critic_value_mean": critic_scores.get("critic_value_mean"),
                    "critic_value_min": critic_scores.get("critic_value_min"),
                    "critic_value_max": critic_scores.get("critic_value_max"),
                    "critic_value_last": critic_scores.get("critic_value_last"),
                    "critic_root_value": critic_scores.get("critic_root_value"),
                    "critic_final_prefix_value": critic_scores.get(
                        "critic_final_prefix_value"
                    ),
                    "critic_value_gain": critic_scores.get("critic_value_gain"),
                    "critic_score_bucket": critic_scores.get("score_bucket"),
                    "critic_success_rollout": critic_scores.get("is_success_rollout"),
                    "turns": [
                        {
                            "kind": str(turn.kind.value),
                            "prefix_index": int(turn.prefix_index),
                            "start": int(turn.start),
                            "end": int(turn.end),
                            "content": turn.content,
                        }
                        for turn in parsed.turns
                    ],
                    "response": response,
                }
            )
        if save_all:
            selected = list(range(len(records)))
        else:
            selected = _select_rollout_case_indices(
                case_summaries,
                positive_count=positive_count,
                low_reward_count=low_reward_count,
                low_reward_threshold=low_reward_threshold,
            )
        output_dir = Path(str(self.config.trainer.default_local_dir)) / "rollout_cases"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"global_step_{self.global_steps}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for idx in selected:
                json.dump(records[idx], handle, ensure_ascii=False)
                handle.write("\n")
        print(f"Saved {len(selected)} rollout cases to {output_path}")
        selected_records = [records[idx] for idx in selected]
        sanity_summary = summarize_rollout_records(selected_records)
        sanity_path = output_dir / f"global_step_{self.global_steps}.sanity.json"
        with sanity_path.open("w", encoding="utf-8") as handle:
            json.dump(sanity_summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        warning_text = ", ".join(sanity_summary.get("warnings", [])) or "ok"
        print(f"Saved rollout sanity summary to {sanity_path} ({warning_text})")

    @staticmethod
    def _non_tensor_value(batch: DataProto, key: str, idx: int):
        values = batch.non_tensor_batch.get(key)
        if values is None:
            return None
        value = values[idx]
        if hasattr(value, "item"):
            value = value.item()
        return str(value)

    def _validate_turn_critic_ranking(
        self, generation_manager: LLMGenerationManager
    ) -> Dict[str, float]:
        eval_rollouts = int(self.config.turn_critic.get("eval_rollouts", 0))
        if eval_rollouts <= 1 or self.val_reward_fn is None:
            return {}
        max_batches = int(self.config.turn_critic.get("eval_max_batches", 1))
        top_ks = tuple(
            (int(k) for k in self.config.turn_critic.get("eval_top_ks", [1, 2, 4]))
        )
        num_buckets = int(self.config.turn_critic.get("eval_num_buckets", 10))
        gen_config = generation_manager.config
        rows: List[RolloutScore] = []
        for batch_idx, batch_dict in enumerate(self.val_dataloader):
            if batch_idx >= max_batches:
                break
            batch: DataProto = DataProto.from_single_dict(batch_dict)
            batch = batch.repeat(repeat_times=eval_rollouts, interleave=True)
            webshop_keys = (
                ["reward_model"]
                if getattr(self, "_task", "search") in {"webshop", "alfworld"}
                else []
            )
            gen_batch = batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=webshop_keys,
            )
            gen_batch.meta_info["validate"] = True
            first_input_ids = (
                gen_batch.batch["input_ids"][:, -gen_config.max_start_length :]
                .clone()
                .long()
            )
            final_gen_batch_output = generation_manager.run_llm_loop(
                gen_batch=gen_batch, initial_input_ids=first_input_ids
            )
            for key in final_gen_batch_output.batch.keys():
                final_gen_batch_output.batch[key] = final_gen_batch_output.batch[
                    key
                ].long()
            batch = batch.union(final_gen_batch_output)
            reward_tensor = self.val_reward_fn(batch)
            final_returns = self._extract_final_binary_returns(batch, reward_tensor)
            prefix_texts: List[str] = []
            row_meta: List[Tuple[str, float]] = []
            for idx in range(len(batch)):
                question = str(batch.non_tensor_batch["question"][idx])
                response, offsets = self.turn_critic._decode_response_with_offsets(
                    batch, idx
                )
                response_width = batch.batch["responses"].shape[-1]
                env_loss_mask = (
                    batch.batch["info_mask"][idx, -response_width:].float()
                    if "info_mask" in batch.batch
                    else torch.ones(
                        response_width,
                        dtype=torch.float32,
                        device=batch.batch["responses"].device,
                    )
                )
                excluded_spans = _environment_text_spans_from_offsets(
                    offsets, env_loss_mask
                )
                parsed = _parse_traj(question, response, excluded_spans=excluded_spans)
                if not parsed.prefixes:
                    continue
                group_id = str(
                    batch.non_tensor_batch.get(
                        "index", batch.non_tensor_batch["question"]
                    )[idx]
                )
                prefix_texts.append(parsed.prefixes[-1])
                row_meta.append((group_id, float(final_returns[idx].item())))
            values = self.turn_critic.predict_values(prefix_texts)
            for value, (group_id, label) in zip(values, row_meta):
                rows.append(
                    RolloutScore(group_id=group_id, score=float(value), label=label)
                )
        if not rows:
            return {}
        summary = summarize_grouped_scores(rows, top_ks=top_ks, num_buckets=num_buckets)
        return flatten_metrics(summary)


class VerlNativeTurnCriticPPOTrainer(TurnCriticPPOTrainer):
    """Turn-critic PPO path that keeps Search-R1/verl's actor update flow.

    This mode intentionally avoids Tree-PPO's actor-batch filtering/resampling
    layer. The prepared batch is passed directly to the verl actor worker after
    turn-critic advantages and `loss_mask` have been written.
    """

    def _on_step_begin(self) -> None:
        if (
            int(self.config.trainer.get("critic_warmup", 0)) > 0
            and self.global_steps == int(self.config.trainer.critic_warmup)
            and (not getattr(self, "_saved_warmup_critic", False))
        ):
            self._save_turn_critic_checkpoint(
                tag=f"critic_warmup_end_step{self.global_steps}"
            )
            if self._mcts_branching_enabled():
                tree_snap_dir = self._mcts_snapshot_dir(
                    tag=f"critic_warmup_end_step{self.global_steps}"
                )
                info = _mcts_snapshot_plugin_state(self.mcts_branching, tree_snap_dir)
                print(
                    f"[Tree-PPO] saved warmup-end question tree at {tree_snap_dir} {info}"
                )
            self._saved_warmup_critic = True
            print(
                f"[Tree-PPO] saved warmup-end critic at global_step {self.global_steps}"
            )

    def _run_actor_update(
        self,
        *,
        batch_dict: Dict[str, Any],
        prepared: PreparedPPOBatch,
        batch: DataProto,
        gen_config: GenerationConfig,
        generation_manager: LLMGenerationManager,
        timing_raw: Dict[str, float],
        metrics: Dict[str, float],
    ) -> None:
        with _timer("update_actor", timing_raw):
            metrics.update(_valid_action_metrics(batch, prefix="actor/update_env"))
            metrics.update(
                _response_length_metrics(
                    batch,
                    int(self.config.trainer.get("actor_update_max_response_length", 0)),
                )
            )
            _check_actor_batch_finite(batch, where="VerlNativeTurnCriticPPOTrainer.fit")
            actor_output = self.actor_rollout_wg.update_actor(batch)
            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
            metrics.update(actor_output_metrics)


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last
