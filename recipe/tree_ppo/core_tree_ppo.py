"""Consolidated from recipe/tree_ppo/ppo/ (turn_advantage, turn_policy_loss, verl_advantage, batch_builder, abnormal_trajectory, actor_worker, rewards)."""

from __future__ import annotations

import itertools
import re
import string
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.utils.py_functional import append_to_dict
from verl.utils.reward_score import qa_em_format
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.utils.seqlen_balancing import get_reverse_idx
from verl.utils.torch_functional import masked_mean
from verl.workers.actor.dp_actor import DataParallelPPOActor
import verl.utils.torch_functional as verl_F

from recipe.tree_ppo.parsing import (
    GeneratedTurn,
    ParsedTrajectory,
    TurnKind,
    parse_search_r1_trajectory,
)


# ---------------------------------------------------------------------------
# turn_advantage: Map Search-only critic values onto actor macro-turn token advantages.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnAdvantage:
    """Advantage assigned to one actor-generated turn."""

    start: int
    end: int
    prefix_index: int
    advantage: float
    value: float = 0.0  # raw V(prefix) baseline subtracted from the return
    target_return: float | None = None  # raw, unnormalized critic target


@dataclass(frozen=True)
class TokenAdvantageBatch:
    """Actor token advantages, loss mask, and critic values for one response."""

    advantages: torch.Tensor
    loss_mask: torch.Tensor
    values: torch.Tensor  # per-token V(prefix) estimates, zero outside turn spans
    turn_ids: torch.Tensor | None = (
        None  # positive per-turn ids, zero outside turn spans
    )


def compute_turn_advantages(
    trajectory: ParsedTrajectory,
    prefix_values: Sequence[float],
    reward: float,
) -> Tuple[TurnAdvantage, ...]:
    """Compute `R - V(prefix)` for every generated turn."""
    if len(prefix_values) != len(trajectory.prefixes):
        raise ValueError(
            f"Expected {len(trajectory.prefixes)} prefix values, got {len(prefix_values)}"
        )

    baselines = torch.tensor(prefix_values, dtype=torch.float32).tolist()
    turns = []
    for turn in trajectory.turns:
        baseline = baselines[turn.prefix_index]
        turns.append(
            TurnAdvantage(
                start=turn.start,
                end=turn.end,
                prefix_index=turn.prefix_index,
                advantage=float(reward) - float(baseline),
                value=float(baseline),
                target_return=float(reward),
            )
        )
    return tuple(turns)


def trajectory_format_valid(turns) -> bool:
    """Strict trajectory-level format validity (AT^2PO-style, adapted):
    every turn ``format_valid`` (paired <think> + closed action) AND exactly one
    ANSWER turn. Empty trajectory -> invalid.
    """
    turns = list(turns)
    if not turns:
        return False
    answer_count = sum(1 for t in turns if t.kind == TurnKind.ANSWER)
    return answer_count == 1 and all(getattr(t, "format_valid", True) for t in turns)


def compute_turn_gae_advantages(
    trajectory: ParsedTrajectory,
    prefix_values: Sequence[float],
    reward: float,
    *,
    gamma: float = 1.0,
    lam: float = 1.0,
    format_penalty: float = 0.0,
    binary_pm_reward: bool = False,
) -> Tuple[TurnAdvantage, ...]:
    """Compute turn-level GAE over Search-only prefix states.

    This mirrors verl's `return = raw_advantage + old_value` contract, but the
    time steps are actor macro turns. Search turns transition from prefix `i` to
    prefix `i + 1`; invalid turns are self-transitions under the Search-only
    critic state; terminal turns receive the final scalar reward.

    Format coupling (idealized-critic design):
      * terminal reward is GATED — the final `reward` only lands if the whole
        trajectory is format-valid (`trajectory_format_valid`); else terminal r=0.
      * each format-invalid turn additionally gets an immediate `-format_penalty`,
        localized to the offending turn via GAE discounting (needs gamma,lam<1).
      The critic baseline (`prefix_values`) stays a pure task-value (EM) estimate;
      format only enters through these immediate rewards on the actor advantage.
    """
    if len(prefix_values) != len(trajectory.prefixes):
        raise ValueError(
            f"Expected {len(trajectory.prefixes)} prefix values, got {len(prefix_values)}"
        )

    baselines = torch.tensor(prefix_values, dtype=torch.float32).tolist()
    gamma = float(gamma)
    lam = float(lam)
    deltas = []
    terminal_flags = []

    turns = list(trajectory.turns)
    # Terminal reward is gated by whole-trajectory format validity (format✓ ∧ EM✓).
    traj_ok = trajectory_format_valid(turns)
    if binary_pm_reward:
        # ±1 OUTCOME reward (user spec 2026-06-01): terminal reward is +1 iff the
        # trajectory is BOTH format-valid AND answer-correct, and -1 in every
        # other case (wrong answer, bad format, or both). EM✓ ⟺ reward>0 because
        # the em_binary scheme emits 1.0 for EM-correct and 0.0 otherwise. This
        # REPLACES the {reward, 0} gate — note format✓∧EM✗ also lands on -1 (it
        # would be 0 under the old gate). The per-turn `format_penalty` below is
        # independent and is expected to be 0 in this mode.
        success = traj_ok and (float(reward) > 0.0)
        gated_reward = 1.0 if success else -1.0
    else:
        gated_reward = float(reward) if traj_ok else 0.0
    fmt_pen = float(format_penalty)
    for turn_idx, turn in enumerate(turns):
        prefix_index = int(turn.prefix_index)
        current_value = float(baselines[prefix_index])
        is_last = turn_idx == len(turns) - 1
        is_terminal = is_last or turn.kind == TurnKind.ANSWER
        if is_terminal:
            next_value = 0.0
            immediate_reward = gated_reward
        elif turn.kind == TurnKind.SEARCH:
            next_prefix_index = min(prefix_index + 1, len(baselines) - 1)
            next_value = float(baselines[next_prefix_index])
            immediate_reward = 0.0
        else:
            next_value = current_value
            immediate_reward = 0.0
        # Localized per-turn penalty on format-invalid turns (missing <think> / unclosed action).
        if fmt_pen > 0.0 and not getattr(turn, "format_valid", True):
            immediate_reward -= fmt_pen
        deltas.append(immediate_reward + gamma * next_value - current_value)
        terminal_flags.append(is_terminal)

    advantages = [0.0 for _ in turns]
    next_advantage = 0.0
    for idx in reversed(range(len(turns))):
        continuation = 0.0 if terminal_flags[idx] else next_advantage
        advantages[idx] = deltas[idx] + gamma * lam * continuation
        next_advantage = advantages[idx]

    output = []
    for turn, advantage in zip(turns, advantages):
        value = float(baselines[turn.prefix_index])
        output.append(
            TurnAdvantage(
                start=turn.start,
                end=turn.end,
                prefix_index=turn.prefix_index,
                advantage=float(advantage),
                value=value,
                target_return=float(advantage) + value,
            )
        )
    return tuple(output)


def compute_turn_tree_advantages(
    trajectory: ParsedTrajectory,
    prefix_values: Sequence[float],
    node_returns: Optional[Sequence[Optional[float]]],
    reward: float,
    *,
    format_penalty: float = 0.0,
    binary_pm_reward: bool = False,
) -> Tuple[TurnAdvantage, ...]:
    """Monte-Carlo turn advantage using TREE node means as the return.

    ``A(turn: s_t -> s_{t+1}) = G_t - V(s_t)`` where

      * ``G_t`` = ``node_returns[child]`` = the tree ``value_mean`` of the node the
        turn REACHES (the branch / descendant mean; for a node visited by a single
        rollout this equals its single outcome, so ``G_t`` is "the branch mean when
        the node branched, else the single outcome" — exactly the intended R). A
        SEARCH turn at prefix ``k`` reaches prefix ``k + 1``.
      * terminal / ANSWER (or last) turn: ``G_t`` = the format-gated terminal reward
        (the answer state is rollout-specific, not a tree cluster node, so it keeps
        the single outcome, gated by whole-trajectory format validity).
      * ``V(s_t)`` = ``prefix_values[turn.prefix_index]`` — the critic value of the
        node BEFORE the action.

    Using the CHILD node's mean (``k+1``) against the CURRENT node's value (``k``) is
    what keeps the advantage from collapsing to 0 as the critic converges (a same-node
    ``value_mean(s_t) - V(s_t)`` would vanish, since V is trained toward value_mean).
    ``node_returns`` aligns index-for-index with ``trajectory.prefixes``; ``None`` /
    out-of-range entries fall back to the gated terminal reward, so a row without tree
    targets degrades gracefully to the plain ``reward - V`` MC advantage.
    """
    if len(prefix_values) != len(trajectory.prefixes):
        raise ValueError(
            f"Expected {len(trajectory.prefixes)} prefix values, got {len(prefix_values)}"
        )

    baselines = torch.tensor(prefix_values, dtype=torch.float32).tolist()
    turns = list(trajectory.turns)
    # Terminal reward gated by whole-trajectory format validity (format✓ ∧ EM✓).
    traj_ok = trajectory_format_valid(turns)
    if binary_pm_reward:
        success = traj_ok and (float(reward) > 0.0)
        gated_reward = 1.0 if success else -1.0
    else:
        gated_reward = float(reward) if traj_ok else 0.0
    fmt_pen = float(format_penalty)
    nr = list(node_returns) if node_returns is not None else None

    def _node_return(i: int) -> Optional[float]:
        if nr is not None and 0 <= i < len(nr) and nr[i] is not None:
            return float(nr[i])
        return None

    output = []
    for turn_idx, turn in enumerate(turns):
        k = int(turn.prefix_index)
        current_value = float(baselines[k])
        is_last = turn_idx == len(turns) - 1
        is_terminal = is_last or turn.kind == TurnKind.ANSWER
        if is_terminal:
            # Reaches the terminal outcome (answer node is rollout-specific).
            g = gated_reward
        elif turn.kind == TurnKind.SEARCH:
            # Reaches child prefix k+1: use its tree branch-mean, else terminal reward.
            child = _node_return(k + 1)
            g = child if child is not None else gated_reward
        else:
            # INVALID (non-terminal): no valid transition -> neutral (own-node mean
            # if known, else the critic value itself so the advantage is ~0).
            own = _node_return(k)
            g = own if own is not None else current_value
        # Localized per-turn penalty on format-invalid turns (missing <think> / unclosed action).
        if fmt_pen > 0.0 and not getattr(turn, "format_valid", True):
            g -= fmt_pen
        output.append(
            TurnAdvantage(
                start=turn.start,
                end=turn.end,
                prefix_index=k,
                advantage=float(g) - current_value,
                value=current_value,
                target_return=float(g),
            )
        )
    return tuple(output)


def _overlaps(offset: Tuple[int, int], span: TurnAdvantage) -> bool:
    token_start, token_end = offset
    if token_start == token_end:
        return False
    return token_start < span.end and span.start < token_end


def token_advantages_from_offsets(
    offsets: Iterable[Tuple[int, int]],
    turn_advantages: Sequence[TurnAdvantage],
) -> TokenAdvantageBatch:
    """Broadcast turn advantages and critic values to actor token offsets.

    Offsets should come from the actor tokenizer with `return_offsets_mapping`.
    Tokens outside actor-generated turn spans, including information blocks,
    receive zero mask, zero advantage, and zero value.
    """
    offsets = tuple((int(start), int(end)) for start, end in offsets)
    advantages = torch.zeros(len(offsets), dtype=torch.float32)
    loss_mask = torch.zeros(len(offsets), dtype=torch.float32)
    values = torch.zeros(len(offsets), dtype=torch.float32)
    turn_ids = torch.zeros(len(offsets), dtype=torch.long)

    for token_idx, offset in enumerate(offsets):
        for turn_id, turn in enumerate(turn_advantages, start=1):
            if _overlaps(offset, turn):
                advantages[token_idx] = turn.advantage
                loss_mask[token_idx] = 1.0
                values[token_idx] = turn.value
                turn_ids[token_idx] = int(turn_id)
                break

    return TokenAdvantageBatch(
        advantages=advantages,
        loss_mask=loss_mask,
        values=values,
        turn_ids=turn_ids,
    )


# ---------------------------------------------------------------------------
# turn_policy_loss: Turn-level policy loss helpers for Tree-PPO actor updates.
# ---------------------------------------------------------------------------


def _float_stat(values: List[torch.Tensor], stat: str) -> float:
    if not values:
        return 0.0
    tensor = torch.stack([value.detach().float().cpu() for value in values])
    if stat == "mean":
        return float(tensor.mean().item())
    if stat == "max":
        return float(tensor.max().item())
    if stat == "p95":
        ordered = torch.sort(tensor.flatten()).values
        index = int(0.95 * max(int(ordered.numel()) - 1, 0))
        return float(ordered[index].item())
    raise ValueError(f"Unsupported stat={stat!r}")


def _format_split_metrics(
    valid_ratios: List[torch.Tensor],
    invalid_ratios: List[torch.Tensor],
) -> Dict[str, float]:
    """Mean/max IS ratio over turns, grouped by whether the turn's TRAJECTORY is
    format-valid (logging only). The caller passes a row-constant ``turn_format_mask``
    encoding trajectory-level validity, so each group aggregates the turn IS ratios
    of format-valid vs format-invalid trajectories."""
    return {
        "actor/turn_count_fmt_valid_traj": float(len(valid_ratios)),
        "actor/turn_count_fmt_invalid_traj": float(len(invalid_ratios)),
        "actor/is_ratio_fmt_valid_traj_mean": _float_stat(valid_ratios, "mean"),
        "actor/is_ratio_fmt_valid_traj_max": _float_stat(valid_ratios, "max"),
        "actor/is_ratio_fmt_invalid_traj_mean": _float_stat(invalid_ratios, "mean"),
        "actor/is_ratio_fmt_invalid_traj_max": _float_stat(invalid_ratios, "max"),
    }


def _format_split_emit(
    valid_ratios: List[torch.Tensor],
    invalid_ratios: List[torch.Tensor],
) -> Dict[str, object]:
    """Per-micro-batch scalar split metrics PLUS the raw turn-IS-ratio tensors
    under private keys ``__fmt_{valid,invalid}_ratios``.

    The scalar mean/max here are per-micro-batch; verl's ``reduce_metrics`` MEANS
    them across micro-batches, so the "max" degenerates (mean-of-maxes, and for
    the rare format-invalid group it collapses onto the mean when there is ~1
    invalid turn per micro-batch). The raw tensors let ``update_policy`` accumulate
    across all micro-batches and compute a TRUE global mean/max/p95 once."""
    out: Dict[str, object] = dict(_format_split_metrics(valid_ratios, invalid_ratios))
    out["__fmt_valid_ratios"] = (
        torch.stack(valid_ratios).detach().float().cpu()
        if valid_ratios
        else torch.zeros(0)
    )
    out["__fmt_invalid_ratios"] = (
        torch.stack(invalid_ratios).detach().float().cpu()
        if invalid_ratios
        else torch.zeros(0)
    )
    return out


def global_fmt_split_metrics(
    valid_ratios: torch.Tensor,
    invalid_ratios: torch.Tensor,
) -> Dict[str, float]:
    """True global split stats over ALL turns of an update (caller concatenates
    the per-micro-batch ``__fmt_*_ratios``). Emitted as single values so a final
    mean-reduce leaves them unchanged. ``count`` is the total turn count (not a
    per-micro-batch average)."""

    def _stats(values: torch.Tensor, name: str) -> Dict[str, float]:
        flat = values.flatten().float()
        n = int(flat.numel())
        if n == 0:
            return {
                f"actor/turn_count_fmt_{name}_traj": 0.0,
                f"actor/is_ratio_fmt_{name}_traj_mean": 0.0,
                f"actor/is_ratio_fmt_{name}_traj_max": 0.0,
                f"actor/is_ratio_fmt_{name}_traj_p95": 0.0,
            }
        ordered = torch.sort(flat).values
        idx = int(0.95 * max(n - 1, 0))
        return {
            f"actor/turn_count_fmt_{name}_traj": float(n),
            f"actor/is_ratio_fmt_{name}_traj_mean": float(flat.mean().item()),
            f"actor/is_ratio_fmt_{name}_traj_max": float(flat.max().item()),
            f"actor/is_ratio_fmt_{name}_traj_p95": float(ordered[idx].item()),
        }

    return {**_stats(valid_ratios, "valid"), **_stats(invalid_ratios, "invalid")}


def _turn_slices(
    response_mask: torch.Tensor,
    turn_ids: torch.Tensor,
) -> List[Tuple[int, torch.Tensor]]:
    """Return active turn masks, keeping turn ids local to each row."""
    active = (response_mask > 0) & (turn_ids > 0)
    slices: List[Tuple[int, torch.Tensor]] = []
    for row_idx in range(active.size(0)):
        row_ids = torch.unique(turn_ids[row_idx][active[row_idx]])
        for turn_id in row_ids.detach().cpu().tolist():
            if int(turn_id) <= 0:
                continue
            turn_mask = active[row_idx] & (turn_ids[row_idx] == int(turn_id))
            if bool(turn_mask.any().item()):
                slices.append((row_idx, turn_mask))
    return slices


def compute_turn_level_policy_loss(
    *,
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    turn_ids: torch.Tensor,
    cliprange: float,
    log_ratio_clip: float,
    cliprange_low: Optional[float] = None,
    cliprange_high: Optional[float] = None,
    turn_format_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute Turn-PPO style policy loss using geometric turn ratios.

    Each actor turn contributes one PPO sample. The turn ratio is computed from
    the mean token log-ratio, not the sequence-product ratio, to avoid length
    driven explosions on long reasoning/search turns.
    """
    log_ratio = log_prob - old_log_prob
    low_clip = float(cliprange if cliprange_low is None else cliprange_low)
    high_clip = float(cliprange if cliprange_high is None else cliprange_high)
    if low_clip < 0.0 or high_clip < 0.0:
        raise ValueError("clip ranges must be non-negative")

    turn_losses: List[torch.Tensor] = []
    turn_clipfracs: List[torch.Tensor] = []
    turn_kls: List[torch.Tensor] = []
    turn_lengths: List[torch.Tensor] = []
    turn_log_ratio_means: List[torch.Tensor] = []
    turn_log_ratio_sums: List[torch.Tensor] = []
    turn_ratios: List[torch.Tensor] = []
    fmt_valid_ratios: List[torch.Tensor] = []
    fmt_invalid_ratios: List[torch.Tensor] = []

    for row_idx, turn_mask in _turn_slices(response_mask, turn_ids):
        turn_log_ratios = log_ratio[row_idx][turn_mask]
        mean_log_ratio = turn_log_ratios.mean()
        sum_log_ratio = turn_log_ratios.sum()
        if float(log_ratio_clip) > 0.0:
            ratio_log = torch.clamp(
                mean_log_ratio,
                min=-float(log_ratio_clip),
                max=float(log_ratio_clip),
            )
        else:
            # Overflow guard only. The PPO surrogate clip below is the algorithmic trust region.
            ratio_log = torch.clamp(mean_log_ratio, min=-80.0, max=80.0)
        ratio = torch.exp(ratio_log)
        clipped_ratio = torch.clamp(ratio, 1.0 - low_clip, 1.0 + high_clip)
        advantage = advantages[row_idx][turn_mask].mean()

        pg_loss = -advantage * ratio
        pg_loss_clipped = -advantage * clipped_ratio
        turn_losses.append(torch.maximum(pg_loss, pg_loss_clipped))
        turn_clipfracs.append((pg_loss_clipped > pg_loss).to(dtype=log_prob.dtype))
        turn_kls.append(-mean_log_ratio)
        turn_lengths.append(turn_mask.to(dtype=log_prob.dtype).sum())
        turn_log_ratio_means.append(mean_log_ratio)
        turn_log_ratio_sums.append(sum_log_ratio)
        safe_mean_log_ratio = torch.clamp(
            mean_log_ratio.detach().float(), min=-80.0, max=80.0
        )
        turn_ratio = torch.exp(safe_mean_log_ratio).to(device=log_prob.device)
        turn_ratios.append(turn_ratio)
        if turn_format_mask is not None:
            turn_is_valid = bool(
                (turn_format_mask[row_idx][turn_mask] > 0.5).any().item()
            )
            (fmt_valid_ratios if turn_is_valid else fmt_invalid_ratios).append(
                turn_ratio
            )

    if not turn_losses:
        zero = log_prob.sum() * 0.0
        return (
            zero,
            zero.detach(),
            zero.detach(),
            {
                "actor/turn_count": 0.0,
                "actor/turn_length_mean": 0.0,
                "actor/turn_length_p95": 0.0,
                "actor/turn_length_max": 0.0,
                "actor/turn_log_ratio_mean_mean": 0.0,
                "actor/turn_log_ratio_mean_p95": 0.0,
                "actor/turn_log_ratio_mean_max": 0.0,
                "actor/turn_log_ratio_sum_mean": 0.0,
                "actor/turn_log_ratio_sum_p95": 0.0,
                "actor/turn_log_ratio_sum_max": 0.0,
                "actor/turn_ratio_mean": 0.0,
                "actor/turn_ratio_max": 0.0,
                "actor/turn_pg_clipfrac": 0.0,
                "actor/turn_clip_ratio_low": low_clip,
                "actor/turn_clip_ratio_high": high_clip,
                "actor/turn_log_ratio_clip": float(log_ratio_clip),
                **(_format_split_emit([], []) if turn_format_mask is not None else {}),
            },
        )

    loss = torch.stack(turn_losses).mean()
    clipfrac = torch.stack(turn_clipfracs).mean()
    ppo_kl = torch.stack(turn_kls).mean()
    metrics = {
        "actor/turn_count": float(len(turn_losses)),
        "actor/turn_length_mean": _float_stat(turn_lengths, "mean"),
        "actor/turn_length_p95": _float_stat(turn_lengths, "p95"),
        "actor/turn_length_max": _float_stat(turn_lengths, "max"),
        "actor/turn_log_ratio_mean_mean": _float_stat(turn_log_ratio_means, "mean"),
        "actor/turn_log_ratio_mean_p95": _float_stat(turn_log_ratio_means, "p95"),
        "actor/turn_log_ratio_mean_max": _float_stat(turn_log_ratio_means, "max"),
        "actor/turn_log_ratio_sum_mean": _float_stat(turn_log_ratio_sums, "mean"),
        "actor/turn_log_ratio_sum_p95": _float_stat(turn_log_ratio_sums, "p95"),
        "actor/turn_log_ratio_sum_max": _float_stat(turn_log_ratio_sums, "max"),
        "actor/turn_ratio_mean": _float_stat(turn_ratios, "mean"),
        "actor/turn_ratio_max": _float_stat(turn_ratios, "max"),
        "actor/turn_pg_clipfrac": float(clipfrac.detach().float().cpu().item()),
        "actor/turn_clip_ratio_low": low_clip,
        "actor/turn_clip_ratio_high": high_clip,
        "actor/turn_log_ratio_clip": float(log_ratio_clip),
    }
    if turn_format_mask is not None:
        metrics.update(_format_split_emit(fmt_valid_ratios, fmt_invalid_ratios))
    return loss, clipfrac, ppo_kl, metrics


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp(min=1.0)
    return (values * mask).sum() / denom


def _seq_mean_token_mean(loss_mat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row token-mean over active tokens, then mean over rows (GSPO aggregation)."""
    row_denom = mask.sum(dim=-1).clamp(min=1.0)
    seq_loss = (loss_mat * mask).sum(dim=-1) / row_denom
    return seq_loss.mean()


def compute_atpo_turn_policy_loss(
    *,
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    cliprange: float,
    cliprange_low: Optional[float] = None,
    cliprange_high: Optional[float] = None,
    log_ratio_max: float = 10.0,
    turn_format_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """ATPO-style turn-level importance ratio (GSPO turn variant).

    Faithful port of AT^2PO's ``compute_policy_loss_gspo_turn``:

    * turns are the contiguous active segments of ``response_mask`` (no turn_ids);
    * each turn's mean log-ratio is broadcast to every token of that turn;
    * the per-token ratio is rebuilt with the GSPO stop-gradient trick
      ``logp - logp.detach() + turn_mean.detach()`` so the forward value is the
      turn-level ratio while the gradient still flows token-wise;
    * advantages stay PER-TOKEN (not folded to a turn scalar);
    * the surrogate is aggregated as seq-mean-token-mean (token weighted).

    Unlike :func:`compute_turn_level_policy_loss` (turn_geo), turns are not
    weighted equally and the advantage is not collapsed per turn. The advantage
    source is unchanged (Tree-PPO critic + turn-GAE).
    """
    low_clip = float(cliprange if cliprange_low is None else cliprange_low)
    high_clip = float(cliprange if cliprange_high is None else cliprange_high)
    if low_clip < 0.0 or high_clip < 0.0:
        raise ValueError("clip ranges must be non-negative")

    log_ratio = log_prob - old_log_prob
    active = (response_mask > 0).to(log_prob.dtype)
    turn_log_ratio_per_token = torch.zeros_like(log_prob)

    turn_lengths: List[torch.Tensor] = []
    turn_ratios: List[torch.Tensor] = []
    fmt_valid_ratios: List[torch.Tensor] = []
    fmt_invalid_ratios: List[torch.Tensor] = []
    turn_count = 0
    zero = torch.zeros(1, device=response_mask.device, dtype=active.dtype)
    for row_idx in range(active.size(0)):
        row_active = active[row_idx]
        padded = torch.cat([zero, row_active, zero])
        diff = padded[1:] - padded[:-1]
        starts = torch.where(diff > 0)[0]
        ends = torch.where(diff < 0)[0]
        for start, end in zip(starts.tolist(), ends.tolist()):
            length = end - start
            if length <= 0:
                continue
            mean_log_ratio = log_ratio[row_idx, start:end].mean()
            turn_log_ratio_per_token[row_idx, start:end] = mean_log_ratio
            turn_count += 1
            turn_lengths.append(torch.tensor(float(length)))
            safe = torch.clamp(mean_log_ratio.detach().float(), min=-80.0, max=80.0)
            turn_ratio = torch.exp(safe)
            turn_ratios.append(turn_ratio)
            if turn_format_mask is not None:
                turn_is_valid = bool(
                    (turn_format_mask[row_idx, start:end] > 0.5).any().item()
                )
                (fmt_valid_ratios if turn_is_valid else fmt_invalid_ratios).append(
                    turn_ratio
                )

    # GSPO stop-gradient reconstruction onto the token grid.
    log_turn_ratio = log_prob - log_prob.detach() + turn_log_ratio_per_token.detach()
    log_turn_ratio = torch.clamp(log_turn_ratio, max=float(log_ratio_max))
    ratio = torch.exp(log_turn_ratio)

    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - low_clip, 1.0 + high_clip)
    pg_losses = torch.maximum(pg_losses1, pg_losses2)

    pg_loss = _seq_mean_token_mean(pg_losses, active)
    pg_clipfrac = _masked_mean((pg_losses2 > pg_losses1).to(log_prob.dtype), active)
    ppo_kl = _masked_mean(-log_ratio, active)

    metrics = {
        "actor/turn_count": float(turn_count),
        "actor/turn_length_mean": _float_stat(turn_lengths, "mean"),
        "actor/turn_length_p95": _float_stat(turn_lengths, "p95"),
        "actor/turn_length_max": _float_stat(turn_lengths, "max"),
        "actor/turn_ratio_mean": _float_stat(turn_ratios, "mean"),
        "actor/turn_ratio_max": _float_stat(turn_ratios, "max"),
        "actor/pg_clipfrac": float(pg_clipfrac.detach().float().cpu().item()),
        "actor/ppo_kl": float(ppo_kl.detach().float().cpu().item()),
        "actor/atpo_clip_ratio_low": low_clip,
        "actor/atpo_clip_ratio_high": high_clip,
        "actor/atpo_log_ratio_max": float(log_ratio_max),
    }
    if turn_format_mask is not None:
        metrics.update(_format_split_emit(fmt_valid_ratios, fmt_invalid_ratios))
    return pg_loss, pg_clipfrac, ppo_kl, metrics


def compute_before_update_turn_metrics(
    *,
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    response_mask: torch.Tensor,
    turn_ids: torch.Tensor,
) -> Dict[str, float]:
    """Summarize old/new log-prob alignment before the first actor step."""
    log_ratio = log_prob - old_log_prob
    active = (response_mask > 0) & (turn_ids > 0)
    if not bool(active.any().item()):
        return {
            "actor/before_update/turn_ratio_mean": 0.0,
            "actor/before_update/turn_ratio_max": 0.0,
            "actor/before_update/max_abs_new_old_logprob": 0.0,
            "actor/before_update/approx_kl": 0.0,
        }

    turn_ratios: List[torch.Tensor] = []
    for row_idx, turn_mask in _turn_slices(response_mask, turn_ids):
        mean_log_ratio = log_ratio[row_idx][turn_mask].mean().detach().float()
        safe_mean_log_ratio = torch.clamp(mean_log_ratio, min=-80.0, max=80.0)
        turn_ratios.append(torch.exp(safe_mean_log_ratio).to(device=log_prob.device))

    active_log_ratio = log_ratio[active].detach().float()
    return {
        "actor/before_update/turn_ratio_mean": _float_stat(turn_ratios, "mean"),
        "actor/before_update/turn_ratio_max": _float_stat(turn_ratios, "max"),
        "actor/before_update/max_abs_new_old_logprob": float(
            active_log_ratio.abs().max().cpu().item()
        ),
        "actor/before_update/approx_kl": float((-active_log_ratio).mean().cpu().item()),
    }


# ---------------------------------------------------------------------------
# verl_advantage: verl-style advantage adapters for Tree-PPO turn critics.
# ---------------------------------------------------------------------------


TURN_CRITIC_ADV_ESTIMATORS = {"turn_critic", "turncritic", "turn-critic"}


def is_turn_critic_adv_estimator(name: str) -> bool:
    """Return whether an `algorithm.adv_estimator` value selects Tree-PPO."""
    return str(name).lower() in TURN_CRITIC_ADV_ESTIMATORS


def compute_turn_critic_advantage(
    batch: DataProto,
    *,
    turn_critic,
    turn_targets: torch.Tensor,
    final_scores: torch.Tensor | None = None,
) -> Tuple[DataProto, Dict[str, float]]:
    """Write turn-critic PPO fields using the same batch contract as verl.

    The returned batch contains the standard fields consumed by verl actor
    workers plus Tree-PPO's optional `turn_ids` for turn-level actor losses:
    `advantages`, `returns`, `values`, `loss_mask`, and `turn_ids`.
    """
    try:
        turn_output = turn_critic.build_turn_outputs(
            batch, turn_targets, final_scores=final_scores
        )
    except TypeError:
        turn_output = turn_critic.build_turn_outputs(batch, turn_targets)
    batch.batch["advantages"] = turn_output.advantages
    batch.batch["returns"] = turn_output.returns
    batch.batch["values"] = turn_output.values
    batch.batch["loss_mask"] = turn_output.loss_mask
    if getattr(turn_output, "turn_ids", None) is not None:
        batch.batch["turn_ids"] = turn_output.turn_ids
    if getattr(turn_output, "turn_format_mask", None) is not None:
        batch.batch["turn_format_mask"] = turn_output.turn_format_mask
    batch.meta_info["turn_critic_case_scores"] = getattr(turn_output, "case_scores", [])
    metrics = {
        "turn_critic/target_mean": float(turn_targets.detach().float().mean().cpu()),
        **turn_output.metrics,
    }
    return batch, metrics


# ---------------------------------------------------------------------------
# batch_builder: Batch-builder contract for Search-R1 trainer integration.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnLevelTrainingItem:
    """One rollout converted into turn-level PPO supervision."""

    trajectory: ParsedTrajectory
    token_advantages: TokenAdvantageBatch


def build_turn_level_training_item(
    question: str,
    response: str,
    reward: float,
    prefix_values: Sequence[float],
    actor_offsets: Iterable[Tuple[int, int]],
) -> TurnLevelTrainingItem:
    """Build actor token advantages from one rollout and critic prefix values.

    Search-R1 integration should pass actor-token offsets for the decoded
    response. The returned mask excludes observation regions because the parser
    only emits spans for actor-generated regions outside `<information>`.
    """
    trajectory = parse_search_r1_trajectory(question, response)
    turn_advantages = compute_turn_advantages(
        trajectory, prefix_values=prefix_values, reward=reward
    )
    token_advantages = token_advantages_from_offsets(actor_offsets, turn_advantages)
    return TurnLevelTrainingItem(
        trajectory=trajectory, token_advantages=token_advantages
    )


# ---------------------------------------------------------------------------
# abnormal_trajectory: Abnormal-trajectory statistics (detection only, no control).
#
# Ported in spirit from SearchAgent-Zero's `abnormal_trajectory_dic`, adapted to
# Tree-PPO's parsed-trajectory view. This module ONLY computes per-batch
# percentages for logging — it never filters, masks, or terminates trajectories.
#
# Anomaly types (mapped to Tree-PPO signals derivable from a parsed trajectory):
#   * parser_error          — at least one INVALID actor turn (unparseable action).
#   * no_answer             — no ANSWER turn (ran out of turns / truncated; the
#                             analogue of SearchAgent-Zero's too_many_turn).
#   * duplicate_search_query — a normalized <search> query repeats within the
#                             trajectory (analogue of searched_query_count).
#   * format_invalid        — whole trajectory is not format-valid
#                             (`trajectory_format_valid`).
# ---------------------------------------------------------------------------


ANOMALY_KEYS = (
    "parser_error",
    "no_answer",
    "duplicate_search_query",
    "format_invalid",
)


def _normalize_query(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def compute_abnormal_trajectory_flags(parsed: ParsedTrajectory) -> Dict[str, bool]:
    """Per-trajectory boolean anomaly flags (detection only)."""
    turns = list(parsed.turns)
    has_answer = any(t.kind == TurnKind.ANSWER for t in turns)
    has_invalid = any(t.kind == TurnKind.INVALID for t in turns)

    seen: set[str] = set()
    duplicate_query = False
    for turn in turns:
        if turn.kind != TurnKind.SEARCH:
            continue
        q = _normalize_query(turn.content)
        if q and q in seen:
            duplicate_query = True
            break
        seen.add(q)

    return {
        "parser_error": has_invalid,
        "no_answer": not has_answer,
        "duplicate_search_query": duplicate_query,
        "format_invalid": not trajectory_format_valid(turns),
    }


def aggregate_abnormal_metrics(flags: Sequence[Dict[str, bool]]) -> Dict[str, float]:
    """Batch-level percentages for each anomaly type (logging only)."""
    n = len(flags)
    if n == 0:
        return {f"abnormal_trajectory/{k}_percentage": 0.0 for k in ANOMALY_KEYS}
    return {
        f"abnormal_trajectory/{k}_percentage": float(sum(1 for f in flags if f.get(k)))
        / n
        for k in ANOMALY_KEYS
    }


def abnormal_metrics_for_trajectories(
    parsed_trajectories: Sequence[ParsedTrajectory],
) -> Dict[str, float]:
    """Convenience: flags for each parsed trajectory, then aggregate."""
    return aggregate_abnormal_metrics(
        [compute_abnormal_trajectory_flags(p) for p in parsed_trajectories]
    )


# ---------------------------------------------------------------------------
# actor_worker: Tree-PPO actor worker extensions for turn-level PPO losses.
# ---------------------------------------------------------------------------


TURN_GEO_MODES = {"turn_geo", "turn-geometric", "turn_geometric"}
ATPO_MODES = {"turn_atpo", "atpo", "turn-atpo"}


def _optional_float(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "none", "null"}:
        return None
    return float(value)


class CriticTreeDataParallelPPOActor(DataParallelPPOActor):
    """Data-parallel PPO actor with optional turn-level geometric clipping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False):
        from recipe.tree_ppo.interactive_context import CONTEXT_KEYS, turn_forward

        if CONTEXT_KEYS[0] in micro_batch:
            from functools import partial

            fast = bool(self.config.get("turn_batch_optimization", False))
            chunk = int(self.config.get("turn_forward_chunk_size", 2))
            if fast and not torch.is_grad_enabled():
                chunk = int(self.config.get("turn_inference_chunk_size", 16))
            forward = super()._forward_micro_batch
            if fast:
                forward = partial(forward, response_only_stats=True)
            return turn_forward(
                micro_batch,
                forward,
                temperature,
                calculate_entropy,
                chunk_size=chunk,
                max_tokens=int(self.config.get("turn_forward_max_tokens", 16384))
                if fast
                else 0,
            )
        return super()._forward_micro_batch(micro_batch, temperature, calculate_entropy)

    def _policy_loss_mode(self) -> str:
        return str(self.config.get("policy_loss_mode", "token")).lower()

    def compute_log_prob(self, data: DataProto):
        """Same as verl's DataParallelPPOActor.compute_log_prob, but when
        ``data.meta_info["compute_entropys"]`` is set it also computes and returns
        the per-token policy entropy alongside log-probs, as ``(log_probs,
        entropys)``. Used by the ``random_generated`` observation dump. When the
        flag is absent it defers entirely to the parent (returns log_probs only),
        so every other run path is byte-for-byte unchanged.
        """
        if "actor_turn_prompts" not in data.batch and not bool(
            data.meta_info.get("compute_entropys", False)
        ):
            return super().compute_log_prob(data)

        self.actor_module.eval()
        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        if "actor_turn_prompts" in data.batch:
            select_keys.extend(["actor_turn_prompts", "actor_turn_spans"])
        batch = data.select(batch_keys=select_keys).batch

        if use_dynamic_bsz:
            max_token_len = (
                data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            )
            micro_batches, indices = rearrange_micro_batches(
                batch=batch, max_token_len=max_token_len
            )
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    micro_batch, temperature=temperature, calculate_entropy=True
                )
            log_probs_lst.append(log_probs)
            entropy_lst.append(entropy)
        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = torch.concat(entropy_lst, dim=0)

        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), (
                f"{len(indices)} vs. {log_probs.size()}"
            )
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            entropys = entropys[revert_indices]

        return (
            (log_probs, entropys)
            if data.meta_info.get("compute_entropys", False)
            else log_probs
        )

    def update_policy(self, data: DataProto):
        mode = self._policy_loss_mode()
        if mode not in TURN_GEO_MODES | ATPO_MODES:
            return super().update_policy(data=data)
        use_atpo = mode in ATPO_MODES

        # Two switches would silently swap the algorithm out from under this loss.
        # Fail loud instead of training something other than what the config says.
        if self.config.use_dynamic_bsz:
            raise ValueError(
                f"policy_loss_mode={mode!r} does not support use_dynamic_bsz=True: "
                "rearrange_micro_batches yields a variable number of unequal micro-batches, "
                "so the fixed `gradient_accumulation` denominator below rescales the total "
                "loss (equivalent-LR drift) and the per-micro-batch row mean breaks "
                "per-question equal weighting. Set actor.use_dynamic_bsz=false."
            )
        if use_atpo and not self.config.state_masking:
            raise ValueError(
                f"policy_loss_mode={mode!r} requires state_masking=True: ATPO cuts turns from "
                "the contiguous active spans of response_mask, and without loss_mask the whole "
                "response is one span, degrading turn-level GSPO to sequence-level. "
                "Set actor.state_masking=true."
            )

        self.actor_module.train()

        assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size == 0
        self.gradient_accumulation = (
            self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size
        )
        temperature = data.meta_info["temperature"]

        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
            "turn_ids",
        ]
        if self.config.state_masking:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        has_format_mask = "turn_format_mask" in data.batch.keys()
        if has_format_mask:
            select_keys.append("turn_format_mask")
        has_step_valid_rows = "step_valid_rows" in data.batch.keys()
        if has_step_valid_rows:
            select_keys.append("step_valid_rows")
        if "actor_turn_prompts" in data.batch:
            select_keys.extend(["actor_turn_prompts", "actor_turn_spans"])
        batch = data.select(batch_keys=select_keys).batch
        dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics: Dict[str, list] = {}
        before_update_recorded = False
        # Accumulate raw per-turn IS ratios (format-split) across ALL micro-batches
        # so we can report a TRUE global mean/max/p95 once, instead of the
        # reduce_metrics mean-of-per-micro-batch-maxes (which degenerates onto the
        # mean for the rare format-invalid group). See _format_split_emit.
        fmt_valid_acc: list = []
        fmt_invalid_acc: list = []
        for _batch_idx, data in enumerate(dataloader):
            mini_batch = data
            step_global_rows = None
            step_dp_size = 1
            if has_step_valid_rows:
                step_global_rows = mini_batch["step_valid_rows"].sum().detach().float()
                if (
                    torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    torch.distributed.all_reduce(step_global_rows)
                    step_dp_size = torch.distributed.get_world_size()
                step_global_rows = step_global_rows.clamp_min(1.0)
            # Fixed-size micro-batches only; use_dynamic_bsz is rejected above.
            micro_batches = mini_batch.split(self.config.ppo_micro_batch_size)

            self.actor_optimizer.zero_grad()
            for data in micro_batches:
                data = data.cuda()
                responses = data["responses"]
                response_length = responses.size(1)
                attention_mask = data["attention_mask"]
                response_mask = attention_mask[:, -response_length:]
                if self.config.state_masking:
                    response_mask = data["loss_mask"]
                old_log_prob = data["old_log_probs"]
                advantages = data["advantages"]
                turn_ids = data["turn_ids"].long()
                turn_format_mask = data["turn_format_mask"] if has_format_mask else None

                clip_ratio = self.config.clip_ratio
                entropy_coeff = self.config.entropy_coeff
                log_ratio_clip = float(self.config.get("turn_ratio_log_clip", 0.5))
                clip_ratio_low = _optional_float(
                    self.config.get("clip_ratio_low", None)
                )
                clip_ratio_high = _optional_float(
                    self.config.get("clip_ratio_high", None)
                )

                # New verl's _forward_micro_batch returns entropy=None unless
                # calculate_entropy=True (Tree-GRPO engine). We use entropy below
                # for the entropy bonus, so request it explicitly.
                entropy, log_prob = self._forward_micro_batch(
                    micro_batch=data, temperature=temperature, calculate_entropy=True
                )
                if use_atpo:
                    pg_loss, pg_clipfrac, ppo_kl, turn_metrics = (
                        compute_atpo_turn_policy_loss(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            cliprange=clip_ratio,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                            turn_format_mask=turn_format_mask,
                        )
                    )
                else:
                    pg_loss, pg_clipfrac, ppo_kl, turn_metrics = (
                        compute_turn_level_policy_loss(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            advantages=advantages,
                            response_mask=response_mask,
                            turn_ids=turn_ids,
                            turn_format_mask=turn_format_mask,
                            cliprange=clip_ratio,
                            log_ratio_clip=log_ratio_clip,
                            cliprange_low=clip_ratio_low,
                            cliprange_high=clip_ratio_high,
                        )
                    )
                # Pull raw format-split ratios out of turn_metrics BEFORE it is
                # appended for logging (private keys must not reach reduce_metrics,
                # which can't mean a tensor); accumulate for the global stat below.
                _vr = turn_metrics.pop("__fmt_valid_ratios", None)
                _ir = turn_metrics.pop("__fmt_invalid_ratios", None)
                if _vr is not None:
                    fmt_valid_acc.append(_vr)
                if _ir is not None:
                    fmt_invalid_acc.append(_ir)

                if not before_update_recorded:
                    before_update_recorded = True
                    append_to_dict(
                        metrics,
                        compute_before_update_turn_metrics(
                            old_log_prob=old_log_prob,
                            log_prob=log_prob,
                            response_mask=response_mask,
                            turn_ids=turn_ids,
                        ),
                    )
                entropy_loss = (
                    _seq_mean_token_mean(entropy, response_mask)
                    if has_step_valid_rows
                    else verl_F.masked_mean(entropy, response_mask)
                )
                policy_loss = pg_loss - entropy_loss * entropy_coeff

                if self.config.use_kl_loss:
                    ref_log_prob = data["ref_log_prob"]
                    kld = core_algos.kl_penalty(
                        logprob=log_prob,
                        ref_logprob=ref_log_prob,
                        kl_penalty=self.config.kl_loss_type,
                    )
                    kl_loss = (
                        _seq_mean_token_mean(kld, response_mask)
                        if has_step_valid_rows
                        else masked_mean(kld, response_mask)
                    )
                    policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                    append_to_dict(
                        metrics,
                        {
                            "actor/kl_loss": kl_loss.detach().item(),
                            "actor/kl_coef": self.config.kl_loss_coef,
                        },
                    )

                if has_step_valid_rows:
                    # FSDP averages gradients over DP ranks. Scale each local
                    # microbatch mean back to a sum, then normalize by the
                    # number of real rows in this global mini-batch.
                    micro_real_rows = (
                        data["step_valid_rows"].sum().to(policy_loss.dtype)
                    )
                    loss = (
                        policy_loss * micro_real_rows * step_dp_size / step_global_rows
                    )
                else:
                    loss = policy_loss / self.gradient_accumulation
                loss.backward()

                metric_data = {
                    "actor/entropy_loss": entropy_loss.detach().item(),
                    "actor/pg_loss": pg_loss.detach().item(),
                    "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                    "actor/ppo_kl": ppo_kl.detach().item(),
                    **turn_metrics,
                }
                append_to_dict(metrics, metric_data)

            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        # Overwrite the per-micro-batch format-split scalars with a TRUE global
        # mean/max/p95 over every turn of this update (single value → mean-reduce
        # leaves it unchanged). Adds *_p95; turn_count_* becomes the total count.
        if has_format_mask:
            g = global_fmt_split_metrics(
                torch.cat(fmt_valid_acc) if fmt_valid_acc else torch.zeros(0),
                torch.cat(fmt_invalid_acc) if fmt_invalid_acc else torch.zeros(0),
            )
            for k, v in g.items():
                metrics[k] = [v]

        self.actor_optimizer.zero_grad()
        return metrics


# ---------------------------------------------------------------------------
# rewards: CriticTree-local reward wrappers for PPO experiments.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ASearcherRawFormatReward:
    """Scalar ASearcher reward before it is written onto the final token."""

    raw_score: float
    is_valid_format: bool
    score: float


def _ground_truth_targets(ground_truth: Any) -> Sequence[str]:
    if isinstance(ground_truth, Mapping):
        targets = ground_truth.get("target", [])
    else:
        targets = ground_truth
    if isinstance(targets, str):
        return [targets]
    if targets is None:
        return []
    return list(targets)


def compute_asearcher_raw_format_reward(
    solution_str: str,
    ground_truth: Any,
    *,
    invalid_format_penalty: float = 0.2,
    retrieval_score: float = 0.0,
) -> ASearcherRawFormatReward:
    """Return raw task score with a fixed penalty for invalid output format.

    `raw_score` intentionally excludes format bonuses or penalties. It keeps
    exact-match correctness as 1.0 and preserves the existing retrieval shaping
    signal when explicitly configured.
    """

    targets = _ground_truth_targets(ground_truth)
    is_valid_format, _ = qa_em_format.is_valid_sequence(solution_str)
    answer = qa_em_format.extract_solution(solution_str=solution_str)

    raw_score = 0.0
    if answer is not None and qa_em_format.em_check(answer, targets):
        raw_score = 1.0
    elif (
        retrieval_score
        and is_valid_format
        and qa_em_format.is_retrieval_correct(solution_str, targets)
    ):
        raw_score = float(retrieval_score)

    score = raw_score if is_valid_format else raw_score - float(invalid_format_penalty)
    return ASearcherRawFormatReward(
        raw_score=float(raw_score),
        is_valid_format=bool(is_valid_format),
        score=float(score),
    )


def compute_em_format_binary_score(
    solution_str: str,
    ground_truth: Any,
    *,
    format_bonus: float = 0.2,
) -> float:
    """Correctness-first {0, 1-format_bonus, 1.0} reward.

    - answer EM-correct  + valid format -> 1.0
    - answer EM-correct  + bad format    -> 1.0 - format_bonus  (0.8 by default)
    - answer wrong / absent (any format) -> 0.0

    Unlike `qa_em_format.compute_score_em`, a wrong answer gets exactly 0 no
    matter how clean its format is — there is NO `structure_format_score` floor.
    That floor is what lets the actor collapse to "well-formatted, no-search,
    guess" (valid_search → 0.08); removing it makes EM correctness the only
    path to reward. Format only breaks the 0.8-vs-1.0 tie once the answer is
    already right.
    """
    targets = _ground_truth_targets(ground_truth)
    answer = qa_em_format.extract_solution(solution_str=solution_str)
    if answer is None or not qa_em_format.em_check(answer, targets):
        return 0.0
    is_valid_format, _ = qa_em_format.is_valid_sequence(solution_str)
    return 1.0 if is_valid_format else 1.0 - float(format_bonus)


class EMFormatBinaryRewardManager:
    """RewardManager-compatible {0, 1-format_bonus, 1.0} reward.

    Mirrors `ASearcherRawFormatRewardManager.__call__` (decode → score → write
    on the last response token) but uses `compute_em_format_binary_score`.
    Set `format_bonus=0.0` for a pure-EM {0, 1} variant (used for validation
    when `val_pure_em=true`).
    """

    def __init__(
        self,
        tokenizer,
        num_examine: int,
        *,
        format_bonus: float = 0.2,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = int(num_examine)
        self.format_bonus = float(format_bonus)

    def __call__(self, data: DataProto) -> torch.Tensor:
        if "rm_scores" in data.batch.keys():
            return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][
                :prompt_length
            ].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][
                prompt_length:
            ].sum()
            valid_response_ids = response_ids[:valid_response_length]

            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            score = compute_em_format_binary_score(
                solution_str=sequences_str,
                ground_truth=ground_truth,
                format_bonus=self.format_bonus,
            )
            reward_tensor[i, valid_response_length - 1] = score

            data_source = data_item.non_tensor_batch["data_source"]
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        return reward_tensor


class ASearcherRawFormatRewardManager:
    """RewardManager-compatible local ASearcher reward implementation."""

    def __init__(
        self,
        tokenizer,
        num_examine: int,
        *,
        invalid_format_penalty: float = 0.2,
        retrieval_score: float = 0.0,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = int(num_examine)
        self.invalid_format_penalty = float(invalid_format_penalty)
        self.retrieval_score = float(retrieval_score)

    def __call__(self, data: DataProto) -> torch.Tensor:
        if "rm_scores" in data.batch.keys():
            return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][
                :prompt_length
            ].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][
                prompt_length:
            ].sum()
            valid_response_ids = response_ids[:valid_response_length]

            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            reward = compute_asearcher_raw_format_reward(
                solution_str=sequences_str,
                ground_truth=ground_truth,
                invalid_format_penalty=self.invalid_format_penalty,
                retrieval_score=self.retrieval_score,
            )
            reward_tensor[i, valid_response_length - 1] = reward.score

            data_source = data_item.non_tensor_batch["data_source"]
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        return reward_tensor


class WebShopEnvRewardManager:
    """Reward = the WebShop env's 0..1 match score, recorded during rollout.

    Unlike the QA managers, WebShop reward is NOT computed from the response text:
    the env pays it at ``click[Buy Now]``, so it is produced during the rollout.
    The WebShop rollout driver records the per-sample final reward in
    ``non_tensor_batch[reward_key]`` (default ``"env_reward"``); this manager just
    places it on the last response token, matching the other managers' layout so
    the rest of the PPO pipeline is unchanged.
    """

    def __init__(
        self, tokenizer, num_examine: int, *, reward_key: str = "env_reward"
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = int(num_examine)
        self.reward_key = reward_key

    def __call__(self, data: DataProto) -> torch.Tensor:
        if "rm_scores" in data.batch.keys():
            return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        printed = 0
        for i in range(len(data)):
            data_item = data[i]
            prompt_length = data_item.batch["prompts"].shape[-1]
            valid_response_length = int(
                data_item.batch["attention_mask"][prompt_length:].sum()
            )
            score = float(data_item.non_tensor_batch.get(self.reward_key, 0.0))
            if valid_response_length > 0:
                reward_tensor[i, valid_response_length - 1] = score

            if printed < self.num_examine:
                printed += 1
                resp = data_item.batch["responses"][:valid_response_length]
                print(f"[webshop reward={score:.3f}] {self.tokenizer.decode(resp)}")

        return reward_tensor
