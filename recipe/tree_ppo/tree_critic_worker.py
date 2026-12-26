"""Consolidated from recipe/tree_ppo/critic/{modeling,training,worker,pooling,checkpointing}.py"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F

from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register


# ---------------------------------------------------------------------------
# modeling.py — Search-only turn-level critic model.
# ---------------------------------------------------------------------------


def resolve_ppo_mini_batch_size(
    configured: int, *, micro_batch_size: int, world_size: int
) -> int:
    """Prefixes per critic optimizer step (GLOBAL, summed over ranks).

    `0` means "one step per micro-batch" — the smallest value this schedule can
    express. A positive value below that used to be silently clamped up to it, so the
    config read as if it were honoured while the real knob was
    ``micro_batch_size * world_size``.
    """
    global_micro = max(int(micro_batch_size) * int(world_size), 1)
    configured = int(configured)
    if configured and configured < global_micro:
        raise ValueError(
            f"turn_critic.ppo_mini_batch_size={configured} is smaller than one global "
            f"micro-batch (micro_batch_size {micro_batch_size} x world_size {world_size} "
            f"= {global_micro}), so it cannot take effect. Raise it to a multiple of "
            f"{global_micro}, or set it to 0 to accumulate exactly one micro-batch per "
            "optimizer step."
        )
    return configured or global_micro


def critic_micro_batch_for_mini(
    mini_size: int,
    global_mini: int,
    micro_batch_size: int,
    tail_micro_batch_size: int = 0,
) -> int:
    """Keep the old micro grouping on an incomplete last optimizer batch.

    Local losses are averaged per micro-batch then per rank. Repartitioning an
    uneven tail changes its weights, so the speed profile preserves that tail.
    """
    if (
        micro_batch_size < 1
        or tail_micro_batch_size < 0
        or tail_micro_batch_size > micro_batch_size
    ):
        raise ValueError("Invalid critic micro/tail batch sizes")
    if mini_size < global_mini and tail_micro_batch_size:
        return tail_micro_batch_size
    return micro_batch_size


def mc_value_loss(values: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """Half-MSE loss for Monte-Carlo return value regression."""
    returns = returns.to(dtype=values.dtype, device=values.device)
    return 0.5 * F.mse_loss(values.view_as(returns), returns)


def clipped_mc_value_loss(
    values: torch.Tensor,
    returns: torch.Tensor,
    old_values: Optional[torch.Tensor] = None,
    cliprange_value: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """PPO-style clipped half-MSE for value regression.

    `old_values` should be the pre-update critic prediction used to compute the
    actor advantages. When clipping is disabled or unavailable, this falls back
    to the plain Monte-Carlo value loss and returns a zero clip fraction.
    """
    returns = returns.to(dtype=values.dtype, device=values.device).view_as(values)
    values = values.view_as(returns)
    zero_clipfrac = torch.zeros((), dtype=values.dtype, device=values.device)
    if old_values is None or cliprange_value is None or float(cliprange_value) <= 0.0:
        return 0.5 * F.mse_loss(values, returns), zero_clipfrac

    old_values = old_values.to(dtype=values.dtype, device=values.device).view_as(values)
    clipped_values = torch.clamp(
        values,
        min=old_values - float(cliprange_value),
        max=old_values + float(cliprange_value),
    )
    losses = (values - returns).square()
    clipped_losses = (clipped_values - returns).square()
    loss = 0.5 * torch.mean(torch.maximum(losses, clipped_losses))
    clipfrac = torch.mean((clipped_losses > losses).to(dtype=values.dtype))
    return loss, clipfrac


def returns_from_values(values: torch.Tensor) -> torch.Tensor:
    """Return raw critic values without nonlinear calibration."""
    return values


def bce_value_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BCE-with-logits for [0,1]-target value regression.

    `logits` are raw (pre-sigmoid) scores; `targets` ∈ [0,1] are Bernoulli
    probabilities (e.g. mean EM over a tree node's rollouts). Optional
    per-sample `weights` (e.g. visit_count) are normalized to sum to 1
    before the weighted sum.
    """
    targets = targets.to(dtype=logits.dtype, device=logits.device).view_as(logits)
    loss_each = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if weights is None:
        return loss_each.mean()
    w = weights.to(dtype=logits.dtype, device=logits.device).view_as(logits)
    denom = w.sum().clamp_min(1e-8)
    return (loss_each * w).sum() / denom


@dataclass(frozen=True)
class CriticBatch:
    """Tokenized critic inputs."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class SearchOnlyCritic(nn.Module):
    """Backbone LM encoder plus scalar value head.

    The model consumes Search-only prefix text and predicts one scalar
    Monte-Carlo return value per prefix. It intentionally does not depend on
    actor tokenization.
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        *,
        value_head_type: str = "linear",
        value_head_hidden_size: Optional[int] = None,
        value_head_dropout: float = 0.0,
        pooling_type: str = "last_token",
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_size = int(hidden_size)
        self.value_head_type = str(value_head_type)
        self.value_head_hidden_size = int(value_head_hidden_size or hidden_size)
        self.value_head_dropout = float(value_head_dropout)
        self.pooling_type = str(pooling_type)
        if self.pooling_type not in {"last_token", "last_turn_mean"}:
            raise ValueError(f"Unsupported pooling_type={self.pooling_type!r}")
        self.n_bins = 1
        self.value_head = nn.Linear(self.hidden_size, 1)

    def value_head_config(self) -> dict[str, object]:
        return {
            "value_head_type": self.value_head_type,
            "value_head_hidden_size": int(self.value_head_hidden_size),
            "value_head_dropout": float(self.value_head_dropout),
            "pooling_type": self.pooling_type,
        }

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "SearchOnlyCritic":
        """Load a Hugging Face backbone and attach a scalar head."""
        from transformers import AutoConfig, AutoModel

        value_head_type = str(kwargs.pop("value_head_type", "linear"))
        value_head_hidden_size = kwargs.pop("value_head_hidden_size", None)
        value_head_dropout = float(kwargs.pop("value_head_dropout", 0.0))
        pooling_type = str(kwargs.pop("pooling_type", "last_token"))
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        backbone = AutoModel.from_pretrained(
            model_path, config=config, trust_remote_code=True, **kwargs
        )
        hidden_size = int(getattr(config, "hidden_size"))
        return cls(
            backbone=backbone,
            hidden_size=hidden_size,
            value_head_type=value_head_type,
            value_head_hidden_size=value_head_hidden_size,
            value_head_dropout=value_head_dropout,
            pooling_type=pooling_type,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pool_mask: Optional[torch.Tensor] = None,
        dense: bool = False,
        gather_positions: Optional[torch.Tensor] = None,
        gather_batch_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute scalar value logits.

        Modes:
          - dense=True               → returns per-token scalars [B, L]
          - gather_positions given   → multi-position gather. positions are
            token indices into the (B, L) hidden tensor; gather_batch_index
            is the batch row each position belongs to (both 1-D, len = N_pos).
            Returns [N_pos] scalars — one logit per supervised position.
            Used for "one forward per rollout, K+2 supervised tokens".
          - default (pool)           → standard last_token / last_turn_mean
            pooling, returns [B] scalars (legacy path).
        """
        output = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        )
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            hidden = output.hidden_states[-1]

        head_param = next(self.value_head.parameters())
        if hidden.dtype != head_param.dtype:
            hidden = hidden.to(dtype=head_param.dtype)

        def _emit(x):
            return self.value_head(x).squeeze(-1)

        if dense:
            return _emit(hidden)  # [B, L] (or [B, L, n_bins] with return_logits)

        if gather_positions is not None:
            assert gather_batch_index is not None, (
                "gather_batch_index required when gather_positions is given"
            )
            pos = gather_positions.to(device=hidden.device, dtype=torch.long)
            bi = gather_batch_index.to(device=hidden.device, dtype=torch.long)
            picked = hidden[bi, pos]  # [N_pos, D]
            return _emit(picked)  # [N_pos]

        if self.pooling_type == "last_turn_mean" and pool_mask is not None:
            mask = pool_mask.to(device=hidden.device, dtype=hidden.dtype)
            if attention_mask is not None:
                mask = mask * attention_mask.to(
                    device=hidden.device, dtype=hidden.dtype
                )
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom
        elif attention_mask is None:
            last_indices = torch.full(
                (input_ids.size(0),),
                input_ids.size(1) - 1,
                dtype=torch.long,
                device=input_ids.device,
            )
            batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
            pooled = hidden[batch_indices, last_indices]
        else:
            last_indices = attention_mask.long().sum(dim=1).clamp(min=1) - 1
            batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
            pooled = hidden[batch_indices, last_indices]
        return _emit(pooled)


# ---------------------------------------------------------------------------
# pooling.py — Pooling masks for turn-level critic prefix text.
# ---------------------------------------------------------------------------


SEARCH_OPEN = "<search>"
SEARCH_CLOSE = "</search>"
ACTION_CLOSE = "</action>"
_ACTION_OPEN_RE = re.compile(r"<action(?:\s+[^>]*)?>", flags=re.IGNORECASE)

LEGACY_CRITIC_INPUT_SCHEMA = "search-prefix-v1"
GENERIC_ACTION_INPUT_SCHEMA = "generic-action-v1"


def last_turn_char_span(text: str) -> tuple[int, int]:
    """Return the character span for the latest critic turn in a prefix.

    Root prefixes contain only the question, so the whole text is the current
    state. New TreeValueMemory prefixes use the final typed
    ``<action ...>...</action>`` block; legacy prefixes use the final
    ``<search>...</search>`` block.
    """
    text = str(text)
    action_matches = list(_ACTION_OPEN_RE.finditer(text))
    if action_matches:
        start = action_matches[-1].start()
        close_start = text.find(ACTION_CLOSE, action_matches[-1].end())
        if close_start < 0:
            return start, len(text)
        return start, close_start + len(ACTION_CLOSE)
    start = text.rfind(SEARCH_OPEN)
    if start < 0:
        return 0, len(text)
    close_start = text.find(SEARCH_CLOSE, start + len(SEARCH_OPEN))
    if close_start < 0:
        return start, len(text)
    return start, close_start + len(SEARCH_CLOSE)


def build_last_turn_pool_mask(
    texts: Sequence[str],
    tokenizer: Any,
    *,
    max_length: int,
    padding: bool | str = True,
    truncation: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Tokenize texts and mark tokens overlapping the latest critic turn."""
    try:
        encoded = tokenizer(
            list(texts),
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
    except NotImplementedError:
        encoded = tokenizer(
            list(texts),
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors="pt",
        )
        attention_mask = encoded["attention_mask"]
        pool_mask = torch.zeros_like(attention_mask, dtype=torch.float32)
        for row in range(attention_mask.size(0)):
            valid_indices = attention_mask[row].nonzero(as_tuple=False).view(-1)
            if valid_indices.numel() > 0:
                pool_mask[row, valid_indices[-1]] = 1.0
        return dict(encoded), pool_mask
    offsets = encoded.pop("offset_mapping")
    attention_mask = encoded["attention_mask"]
    pool_mask = torch.zeros_like(attention_mask, dtype=torch.float32)

    for row, text in enumerate(texts):
        span_start, span_end = last_turn_char_span(str(text))
        for col, (token_start, token_end) in enumerate(offsets[row].tolist()):
            if int(attention_mask[row, col].item()) == 0:
                continue
            if token_start == token_end:
                continue
            if token_start < span_end and token_end > span_start:
                pool_mask[row, col] = 1.0
        if float(pool_mask[row].sum().item()) <= 0.0:
            valid_indices = attention_mask[row].nonzero(as_tuple=False).view(-1)
            if valid_indices.numel() > 0:
                pool_mask[row, valid_indices[-1]] = 1.0

    return dict(encoded), pool_mask


# ---------------------------------------------------------------------------
# training.py — Training helpers for Tree-PPO turn critics.
# ---------------------------------------------------------------------------


def build_constant_warmup_scheduler(
    optimizer: Any,
    *,
    total_training_steps: int | float | None = None,
    lr_warmup_steps_ratio: int | float | None = None,
):
    """Return a verl-style constant scheduler with optional linear warmup."""
    total_steps = int(total_training_steps or 0)
    warmup_ratio = float(lr_warmup_steps_ratio or 0.0)
    warmup_steps = int(max(total_steps, 0) * max(warmup_ratio, 0.0))
    if warmup_steps <= 0:
        return None
    from verl.utils.torch_functional import get_constant_schedule_with_warmup

    return get_constant_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
    )


def first_optimizer_lr(optimizer: Any) -> float:
    """Return the first optimizer-group learning rate."""
    if not getattr(optimizer, "param_groups", None):
        return 0.0
    return float(optimizer.param_groups[0].get("lr", 0.0))


# ---------------------------------------------------------------------------
# checkpointing.py — Checkpoint helpers for the Search-only critic wrapper.
# ---------------------------------------------------------------------------


CONFIG_NAME = "turn_critic_config.json"
VALUE_HEAD_NAME = "value_head.pt"
BACKBONE_DIR = "backbone"
OPTIMIZER_STATE_NAME = "optimizer.pt"
TRAINER_STATE_NAME = "trainer_state.json"

# Legacy cold-start format written by `coldstart/scripts/04_train_critic.py`:
# `pytorch_model.bin` holds the FULL SearchOnlyCritic `state_dict()` (keys
# prefixed `backbone.*` / `value_head.*`), and `value_head_config.json` carries
# only the head hyperparameters (`value_head_type / value_head_hidden_size /
# value_head_dropout / pooling_type`). The backbone HF architecture is NOT in
# the checkpoint dir; we recover it from `<run_dir>/config.json`'s `backbone`
# field (the training args dump 04_train_critic writes at the run root) or
# from an explicit caller override. Without this fallback, the loader silently
# treats the dir as a bare HF backbone path, fails to match `backbone.*` keys
# to a `Qwen2Model`, and ends up with a randomly-initialised critic — exactly
# the failure mode that caused the PPO smoke `!!!!!` cascade (NaN values →
# NaN advantages → corrupted actor).
LEGACY_VALUE_HEAD_CONFIG_NAME = "value_head_config.json"
LEGACY_FULL_STATE_NAME = "pytorch_model.bin"
V3_BACKBONE_INDEX_NAME = "pytorch_model.bin.index.json"


def _is_legacy_singlefile_checkpoint(path: Path) -> bool:
    # Old cold-start form: single `pytorch_model.bin` with full
    # SearchOnlyCritic state_dict (backbone.* + value_head.*).
    return (
        (path / LEGACY_FULL_STATE_NAME).exists()
        and (path / LEGACY_VALUE_HEAD_CONFIG_NAME).exists()
        and not (path / VALUE_HEAD_NAME).exists()
    )


def _is_v3_split_checkpoint(path: Path) -> bool:
    # v3 cold-start form (coldstart/scripts/04_train_critic_v3.py): HF backbone
    # written by `backbone.save_pretrained()` (single `pytorch_model.bin` for
    # small models, or sharded `pytorch_model-*-of-*.bin` + index.json for
    # Qwen2.5-3B) PLUS separate `value_head.pt` + `value_head_config.json`.
    has_backbone = (path / LEGACY_FULL_STATE_NAME).exists() or (
        path / V3_BACKBONE_INDEX_NAME
    ).exists()
    return (
        has_backbone
        and (path / LEGACY_VALUE_HEAD_CONFIG_NAME).exists()
        and (path / VALUE_HEAD_NAME).exists()
    )


def _is_legacy_critic_checkpoint(path: Path) -> bool:
    return _is_legacy_singlefile_checkpoint(path) or _is_v3_split_checkpoint(path)


def _is_new_critic_checkpoint(path: Path) -> bool:
    return (path / CONFIG_NAME).exists() and (path / VALUE_HEAD_NAME).exists()


def is_turn_critic_checkpoint(path: Union[str, Path]) -> bool:
    """Return true when a path contains a saved Tree-PPO critic head.

    Accepts both the current Tree-PPO format (`turn_critic_config.json` +
    `value_head.pt`) and the legacy cold-start format (`pytorch_model.bin` +
    `value_head_config.json`). Worker call-sites already gate on this; making
    the predicate inclusive routes legacy checkpoints through the proper
    state-dict loader instead of the HF-backbone fallback.
    """
    checkpoint_path = Path(path)
    return _is_new_critic_checkpoint(checkpoint_path) or _is_legacy_critic_checkpoint(
        checkpoint_path
    )


def _resolve_legacy_backbone_path(checkpoint_path: Path) -> str:
    """Find the HF backbone path used to seed a cold-start critic ckpt.

    `coldstart/scripts/04_train_critic.py:353` writes its training args
    (including `backbone: <hf path>`) to `<run_dir>/config.json`, where
    `<run_dir>` is two levels above the per-epoch checkpoint dir
    (`<run_dir>/checkpoints/<epoch_or_step>/`). We search upwards from the
    checkpoint dir for the first such file.
    """
    candidates = [
        checkpoint_path.parent.parent / "config.json",
        checkpoint_path.parent / "config.json",
    ]
    for cfg in candidates:
        if not cfg.exists():
            continue
        try:
            data = json.loads(cfg.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict) and isinstance(data.get("backbone"), str):
            return str(data["backbone"])
    raise FileNotFoundError(
        f"Cannot locate HF backbone for legacy critic checkpoint at "
        f"{checkpoint_path}. Looked at: "
        + ", ".join(str(c) for c in candidates)
        + ". Either restore <run_dir>/config.json or pass "
        "`legacy_backbone_path=...` to load_turn_critic_checkpoint."
    )


def _load_legacy_critic_checkpoint(
    checkpoint_path: Path,
    *,
    device: str,
    torch_dtype: str,
    legacy_backbone_path: str | None,
) -> Tuple[SearchOnlyCritic, Any, Dict[str, Any]]:
    """Load a cold-start-format critic checkpoint.

    Two-step: (1) instantiate `SearchOnlyCritic` against the original HF
    backbone path so the architecture / hidden_size are correct, (2)
    overwrite every parameter via `load_state_dict(strict=False)` from the
    full saved `pytorch_model.bin`. Step (2) makes the HF weights loaded in
    step (1) irrelevant — only the architecture is reused — so this works
    whether or not the backbone path still resolves to the exact bytes that
    seeded training.
    """
    from transformers import AutoTokenizer

    head_cfg = json.loads((checkpoint_path / LEGACY_VALUE_HEAD_CONFIG_NAME).read_text())

    is_v3_split = _is_v3_split_checkpoint(checkpoint_path)
    # For v3-split, the checkpoint dir IS a valid HF backbone dir (it contains
    # config.json + shards), so load directly from it. For single-file legacy,
    # we need the original backbone HF path to reconstruct the architecture.
    if is_v3_split:
        backbone_path = str(checkpoint_path)
    else:
        backbone_path = legacy_backbone_path or _resolve_legacy_backbone_path(
            checkpoint_path
        )

    target_device = torch.device(device)
    from_pretrained_kwargs: Dict[str, Any] = {
        "value_head_type": str(head_cfg.get("value_head_type", "linear")),
        "value_head_dropout": float(head_cfg.get("value_head_dropout", 0.0)),
        "pooling_type": str(head_cfg.get("pooling_type", "last_token")),
        # Carried in value_head_config.json so a resumed HL-Gauss critic rebuilds the
        # SAME support and bin count — a mismatch would silently reinterpret the head's
        # logits against different bin centres, i.e. change what V means mid-run.
    }
    if (
        "value_head_hidden_size" in head_cfg
        and head_cfg["value_head_hidden_size"] is not None
    ):
        from_pretrained_kwargs["value_head_hidden_size"] = int(
            head_cfg["value_head_hidden_size"]
        )
    if target_device.type == "cuda":
        from_pretrained_kwargs["torch_dtype"] = getattr(torch, torch_dtype)

    model = SearchOnlyCritic.from_pretrained(backbone_path, **from_pretrained_kwargs)

    if is_v3_split:
        # backbone is already loaded by from_pretrained above (HF sharded loader
        # consumed pytorch_model-*.bin via the index). Only the head needs to
        # be overwritten from value_head.pt.
        head_state = torch.load(checkpoint_path / VALUE_HEAD_NAME, map_location="cpu")
        incompatible = model.value_head.load_state_dict(head_state, strict=True)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
    else:
        state = torch.load(
            checkpoint_path / LEGACY_FULL_STATE_NAME,
            map_location="cpu",
        )
        incompatible = model.load_state_dict(state, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"Legacy critic checkpoint key mismatch at {checkpoint_path}. "
            f"missing={missing[:5]}{'...' if len(missing) > 5 else ''} "
            f"unexpected={unexpected[:5]}{'...' if len(unexpected) > 5 else ''}. "
            "Double-check that backbone_path matches the architecture used at "
            "training time (hidden_size, num_layers must agree)."
        )

    model.to(target_device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_path), trust_remote_code=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Return a config in the new-format shape so downstream code (worker /
    # trainer) is format-agnostic.
    config: Dict[str, Any] = {
        "base_model_path": backbone_path,
        # Legacy ckpts always trained the backbone (cold-start has no frozen
        # mode); record this so save-after-update preserves the same.
        "train_backbone": True,
        "max_length": int(head_cfg.get("max_length", 2048)),
        "input_schema": LEGACY_CRITIC_INPUT_SCHEMA,
    }
    config.update(head_cfg)
    return model, tokenizer, config


def save_turn_critic_checkpoint(
    model: SearchOnlyCritic,
    tokenizer,
    output_dir: str,
    base_model_path: str,
    train_backbone: bool,
    max_length: int,
    input_schema: str = LEGACY_CRITIC_INPUT_SCHEMA,
    optimizer_state: Dict[str, Any] | None = None,
    trainer_state: Dict[str, Any] | None = None,
) -> None:
    """Save enough state to reload the critic for reliability evaluation."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(path)

    backbone_path = base_model_path
    if train_backbone:
        model.backbone.save_pretrained(str(path / BACKBONE_DIR))
        backbone_path = BACKBONE_DIR

    torch.save(model.value_head.state_dict(), path / VALUE_HEAD_NAME)
    config: Dict[str, Any] = {
        "base_model_path": backbone_path,
        "train_backbone": bool(train_backbone),
        "max_length": int(max_length),
        "input_schema": str(input_schema),
    }
    config.update(model.value_head_config())
    (path / CONFIG_NAME).write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    if optimizer_state is not None:
        torch.save(optimizer_state, path / OPTIMIZER_STATE_NAME)
    if trainer_state is not None:
        (path / TRAINER_STATE_NAME).write_text(
            json.dumps(trainer_state, indent=2, sort_keys=True) + "\n"
        )


def load_turn_critic_checkpoint(
    checkpoint_or_model_path: str,
    device: str = "cpu",
    torch_dtype: str = "bfloat16",
    legacy_backbone_path: str | None = None,
) -> Tuple[SearchOnlyCritic, Any, Dict[str, Any]]:
    """Load a saved Tree-PPO critic checkpoint or an untrained HF backbone.

    Format dispatch:
      * New Tree-PPO format (`turn_critic_config.json` + `value_head.pt`):
        documented path below; backbone resolved from the config.
      * Legacy cold-start format (`pytorch_model.bin` +
        `value_head_config.json`, written by
        `coldstart/scripts/04_train_critic.py`): routed through
        `_load_legacy_critic_checkpoint` which inflates a `SearchOnlyCritic`
        with the correct architecture, then overwrites every parameter from
        the saved full state_dict. The backbone HF path is recovered from
        `<run_dir>/config.json` or from `legacy_backbone_path` if supplied.
      * Anything else (no marker files): falls through to the existing
        untrained-HF-backbone path (random value head + HF backbone weights).
    """
    from transformers import AutoTokenizer

    path = Path(checkpoint_or_model_path)

    if _is_legacy_critic_checkpoint(path) and not _is_new_critic_checkpoint(path):
        return _load_legacy_critic_checkpoint(
            path,
            device=device,
            torch_dtype=torch_dtype,
            legacy_backbone_path=legacy_backbone_path,
        )

    config_path = path / CONFIG_NAME
    config: Dict[str, Any] = {}
    model_path = str(path)
    tokenizer_path = str(path)

    if config_path.exists():
        config = json.loads(config_path.read_text())
        from recipe.tree_ppo.checkpoint_paths import resolve_critic_backbone

        model_path = resolve_critic_backbone(path, config)
        config["base_model_path"] = model_path
    else:
        config = {
            "base_model_path": model_path,
            "train_backbone": False,
            "max_length": 2048,
        }
    # Checkpoints written before the schema marker all used the historical
    # <question>/<search> representation.
    config.setdefault("input_schema", LEGACY_CRITIC_INPUT_SCHEMA)

    load_kwargs: Dict[str, Any] = {}
    target_device = torch.device(device)
    if target_device.type == "cuda":
        load_kwargs["torch_dtype"] = getattr(torch, torch_dtype)
    load_kwargs["value_head_type"] = str(config.get("value_head_type", "linear"))
    if "value_head_hidden_size" in config:
        load_kwargs["value_head_hidden_size"] = int(config["value_head_hidden_size"])
    if "value_head_dropout" in config:
        load_kwargs["value_head_dropout"] = float(config["value_head_dropout"])
    load_kwargs["pooling_type"] = str(config.get("pooling_type", "last_token"))
    # Same reason as in the v3-split loader: the support/bin count must be rebuilt
    # exactly, or the restored logits get read against different bin centres.

    model = SearchOnlyCritic.from_pretrained(model_path, **load_kwargs)
    value_head_path = path / VALUE_HEAD_NAME
    if value_head_path.exists():
        state = torch.load(value_head_path, map_location="cpu")
        model.value_head.load_state_dict(state)

    model.to(target_device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, config


def load_turn_critic_training_state(
    checkpoint_path: Union[str, Path],
    *,
    map_location: str | torch.device = "cpu",
) -> Tuple[Dict[str, Any] | None, Dict[str, Any] | None]:
    """Load saved optimizer and trainer state when available."""
    path = Path(checkpoint_path)
    optimizer_state = None
    trainer_state = None
    optimizer_path = path / OPTIMIZER_STATE_NAME
    trainer_state_path = path / TRAINER_STATE_NAME
    if optimizer_path.exists():
        optimizer_state = torch.load(optimizer_path, map_location=map_location)
    if trainer_state_path.exists():
        trainer_state = json.loads(trainer_state_path.read_text())
    return optimizer_state, trainer_state


# ---------------------------------------------------------------------------
# worker.py — Colocated Ray worker for the Search-only turn critic.
# ---------------------------------------------------------------------------


class TurnCriticWorker(Worker):
    """Data-parallel colocated Qwen turn critic.

    Each verl worker process keeps one Qwen3-1.7B critic replica on its local
    GPU. Prefix examples are sharded across ranks, and trainable gradients are
    averaged so the replicas stay synchronized.
    """

    def __init__(self, config: DictConfig):
        super().__init__()
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        self.config = config
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.device = torch.device("cuda")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        from transformers import AutoTokenizer

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        self.device = torch.device(f"cuda:{local_rank}")
        self.model_path = str(self.config.model_path)
        self.base_model_path = self.model_path
        self.train_backbone = bool(self.config.get("train_backbone", False))
        self.gradient_checkpointing = bool(
            self.config.get("gradient_checkpointing", False)
        )
        self.input_schema = str(
            self.config.get("input_schema", LEGACY_CRITIC_INPUT_SCHEMA)
        )
        if self.input_schema not in {
            LEGACY_CRITIC_INPUT_SCHEMA,
            GENERIC_ACTION_INPUT_SCHEMA,
        }:
            raise ValueError(
                f"unsupported turn_critic.input_schema={self.input_schema!r}"
            )
        self.max_length = int(self.config.get("max_length", 2048))
        self.micro_batch_size = int(self.config.get("micro_batch_size", 64))
        self.tail_micro_batch_size = int(self.config.get("tail_micro_batch_size", 0))
        critic_micro_batch_for_mini(
            1, 2, self.micro_batch_size, self.tail_micro_batch_size
        )
        self.ppo_mini_batch_size = resolve_ppo_mini_batch_size(
            int(self.config.get("ppo_mini_batch_size", 0)),
            micro_batch_size=self.micro_batch_size,
            world_size=self.world_size,
        )
        self.cliprange_value = float(self.config.get("cliprange_value", 0.0))
        self.torch_dtype_name = str(self.config.get("torch_dtype", "bfloat16"))
        self.dtype = getattr(torch, self.torch_dtype_name)

        if is_turn_critic_checkpoint(self.model_path):
            self.model, self.tokenizer, checkpoint_config = load_turn_critic_checkpoint(
                self.model_path,
                device=str(self.device),
                torch_dtype=self.torch_dtype_name,
            )
            self.base_model_path = str(
                checkpoint_config.get("base_model_path", self.model_path)
            )
            checkpoint_schema = str(
                checkpoint_config.get("input_schema", LEGACY_CRITIC_INPUT_SCHEMA)
            )
            if checkpoint_schema != self.input_schema:
                raise ValueError(
                    "turn critic checkpoint input schema mismatch: "
                    f"checkpoint={checkpoint_schema!r}, configured={self.input_schema!r}. "
                    "A generic-action TreeValueMemory run must start from a matching "
                    "checkpoint or an untrained HF backbone."
                )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True
            )
            self.model = SearchOnlyCritic.from_pretrained(
                self.model_path,
                torch_dtype=self.dtype,
                pooling_type=str(self.config.get("pooling_type", "last_token")),
                # Same head plumbing as the colocated critic in tree_ppo_ray_trainer.py.
                # BOTH construction sites must read it: a smoke run showed the head silently
                # staying scalar because only the other one had been wired.
                value_head_type=str(self.config.get("value_head_type", "linear")),
            )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if not self.train_backbone:
            for param in self.model.backbone.parameters():
                param.requires_grad_(False)

        # Activation (gradient) checkpointing on the backbone trades compute for
        # memory: it drops the per-layer activations during the forward pass and
        # recomputes them in the backward. Only meaningful when the backbone is
        # being trained. use_reentrant=False is the modern path (no requirement
        # that inputs carry grad) and use_cache must be off to avoid conflicts.
        if self.train_backbone and self.gradient_checkpointing:
            backbone = self.model.backbone
            if hasattr(backbone, "config"):
                backbone.config.use_cache = False
            if hasattr(backbone, "gradient_checkpointing_enable"):
                backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                if hasattr(backbone, "enable_input_require_grads"):
                    backbone.enable_input_require_grads()
                print(
                    "[turn_critic_worker] gradient checkpointing enabled on backbone "
                    "(use_reentrant=False, use_cache=False)",
                    flush=True,
                )
            else:
                print(
                    "[turn_critic_worker] WARNING gradient_checkpointing requested but "
                    f"backbone {type(backbone).__name__} has no gradient_checkpointing_enable; skipped",
                    flush=True,
                )

        self.model.to(self.device)
        self.model.train()

        # Make sure trainable parameters start identically on all replicas.
        for param in self.model.parameters():
            if not param.requires_grad:
                continue
            dist.broadcast(param.data, src=0)

        trainable_params = [
            param for param in self.model.parameters() if param.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(self.config.get("lr", 1e-5)),
            weight_decay=float(self.config.get("weight_decay", 0.0)),
        )
        self.lr_scheduler = build_constant_warmup_scheduler(
            self.optimizer,
            total_training_steps=self.config.get("total_training_steps", 0),
            lr_warmup_steps_ratio=self.config.get("lr_warmup_steps_ratio", 0.0),
        )
        torch.cuda.empty_cache()
        return {"rank": self.rank, "world_size": self.world_size}

    def _tokenize(self, texts: Sequence[str]) -> Dict[str, torch.Tensor]:
        batch, pool_mask = build_last_turn_pool_mask(
            list(texts),
            self.tokenizer,
            max_length=self.max_length,
            padding=True,
            truncation=True,
        )
        batch["pool_mask"] = pool_mask
        return {key: value.to(self.device) for key, value in batch.items()}

    def _zero_loss(self) -> torch.Tensor:
        loss = None
        for param in self.model.parameters():
            if param.requires_grad:
                term = param.sum() * 0.0
                loss = term if loss is None else loss + term
        assert loss is not None
        return loss

    def _average_trainable_grads(self) -> None:
        for param in self.model.parameters():
            if param.requires_grad and param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                param.grad.div_(self.world_size)

    def _local_indices(self, total: int) -> List[int]:
        return list(range(self.rank, total, self.world_size))

    def _train_prefix_batches(
        self,
        texts: Sequence[str],
        returns: Sequence[float],
        old_values: Sequence[float] | None = None,
    ) -> Dict[str, float]:
        if not texts:
            return {
                "turn_critic/value_loss": 0.0,
                "turn_critic/prefix_count": 0.0,
                "turn_critic/value_mean": 0.0,
                "turn_critic/vpred_mean": 0.0,
                "turn_critic/return_mean": 0.0,
                "turn_critic/vf_clipfrac": 0.0,
                "turn_critic/vf_explained_var": 0.0,
                "turn_critic/grad_norm": 0.0,
                "turn_critic/lr": first_optimizer_lr(self.optimizer),
                "turn_critic/cliprange_value": float(
                    getattr(self, "cliprange_value", 0.0)
                ),
                "turn_critic/ppo_mini_batch_size": float(self.ppo_mini_batch_size),
                "turn_critic/optimizer_steps": 0.0,
                "turn_critic/mem_loss": 0.0,
                "turn_critic/mem_match_frac": 0.0,
                "turn_critic/mem_weight_mean": 0.0,
            }

        old_values_list = list(old_values) if old_values is not None else None
        if old_values_list is not None and len(old_values_list) != len(texts):
            raise ValueError(
                f"Expected {len(texts)} old critic values, got {len(old_values_list)}"
            )

        total_loss_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        total_count_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        value_sum_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        return_sum_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        return_sq_sum_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        diff_sum_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        diff_sq_sum_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        clipfrac_sum_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        grad_norm_sum_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
        grad_norm_count_tensor = torch.zeros(
            (), dtype=torch.float32, device=self.device
        )

        global_mini = int(
            self.ppo_mini_batch_size
        )  # resolved + validated in init_model
        for mini_start in range(0, len(texts), global_mini):
            mini_end = min(mini_start + global_mini, len(texts))
            self.optimizer.zero_grad()
            effective_micro = (
                critic_micro_batch_for_mini(
                    mini_end - mini_start,
                    global_mini,
                    self.micro_batch_size,
                    getattr(self, "tail_micro_batch_size", 0),
                )
                * self.world_size
            )
            micro_starts = list(range(mini_start, mini_end, effective_micro))
            accumulation = max(len(micro_starts), 1)
            for micro_start in micro_starts:
                micro_end = min(micro_start + effective_micro, mini_end)
                local_indices = [
                    idx
                    for idx in range(
                        micro_start + self.rank, micro_end, self.world_size
                    )
                ]
                if local_indices:
                    mb_texts = [texts[idx] for idx in local_indices]
                    mb_returns = [returns[idx] for idx in local_indices]
                    mb_old_values = (
                        [old_values_list[idx] for idx in local_indices]
                        if old_values_list is not None
                        else None
                    )
                    tokenized = self._tokenize(mb_texts)
                    returns_tensor = torch.tensor(
                        mb_returns, dtype=torch.float32, device=self.device
                    )
                    old_values_tensor = (
                        torch.tensor(
                            mb_old_values, dtype=torch.float32, device=self.device
                        )
                        if mb_old_values is not None
                        else None
                    )
                    values = self.model(**tokenized)
                    loss, vf_clipfrac = clipped_mc_value_loss(
                        values,
                        returns_tensor,
                        old_values=old_values_tensor,
                        cliprange_value=self.cliprange_value,
                    )
                    values_detached = values.detach().float()
                    returns_detached = returns_tensor.detach().float()
                    diff = returns_detached - values_detached
                    count = float(len(local_indices))
                    total_loss_tensor += loss.detach().float() * count
                    total_count_tensor += count
                    value_sum_tensor += values_detached.sum()
                    return_sum_tensor += returns_detached.sum()
                    return_sq_sum_tensor += returns_detached.square().sum()
                    diff_sum_tensor += diff.sum()
                    diff_sq_sum_tensor += diff.square().sum()
                    clipfrac_sum_tensor += vf_clipfrac.detach().float() * count
                else:
                    loss = self._zero_loss()

                (loss / accumulation).backward()

            self._average_trainable_grads()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [param for param in self.model.parameters() if param.requires_grad],
                float(self.config.get("grad_clip", 1.0)),
            )
            self.optimizer.step()
            grad_norm_sum_tensor += grad_norm.detach().float()
            grad_norm_count_tensor += 1.0

        if getattr(self, "lr_scheduler", None) is not None:
            self.lr_scheduler.step()

        reduce_tensors = (
            total_loss_tensor,
            total_count_tensor,
            value_sum_tensor,
            return_sum_tensor,
            return_sq_sum_tensor,
            diff_sum_tensor,
            diff_sq_sum_tensor,
            clipfrac_sum_tensor,
            grad_norm_sum_tensor,
            grad_norm_count_tensor,
        )
        for tensor in reduce_tensors:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

        count = float(total_count_tensor.item())
        safe_count = max(count, 1.0)
        return_mean = float(return_sum_tensor.item() / safe_count)
        diff_mean = float(diff_sum_tensor.item() / safe_count)
        return_var = max(
            float(return_sq_sum_tensor.item() / safe_count) - return_mean * return_mean,
            0.0,
        )
        diff_var = max(
            float(diff_sq_sum_tensor.item() / safe_count) - diff_mean * diff_mean, 0.0
        )
        vf_explained_var = (
            0.0 if return_var <= 1e-8 else 1.0 - diff_var / (return_var + 1e-8)
        )
        return {
            "turn_critic/value_loss": float(total_loss_tensor.item() / safe_count),
            "turn_critic/prefix_count": count,
            "turn_critic/value_mean": float(value_sum_tensor.item() / safe_count),
            "turn_critic/vpred_mean": float(value_sum_tensor.item() / safe_count),
            "turn_critic/return_mean": return_mean,
            "turn_critic/vf_clipfrac": float(clipfrac_sum_tensor.item() / safe_count),
            "turn_critic/vf_explained_var": vf_explained_var,
            "turn_critic/grad_norm": float(
                grad_norm_sum_tensor.item()
                / max(float(grad_norm_count_tensor.item()), 1.0)
            ),
            "turn_critic/lr": first_optimizer_lr(self.optimizer),
            "turn_critic/cliprange_value": float(getattr(self, "cliprange_value", 0.0)),
            "turn_critic/ppo_mini_batch_size": float(self.ppo_mini_batch_size),
            # Optimizer steps this PPO step. Compare against the actor's
            # train_batch/ppo_mini to see the critic:actor update ratio.
            "turn_critic/optimizer_steps": float(
                (len(texts) + global_mini - 1) // global_mini
            ),
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def train_predict_prefixes(
        self,
        texts: Sequence[str],
        returns: Sequence[float],
        old_values: Sequence[float] | None = None,
    ) -> Dict:
        texts = list(texts)
        returns = list(returns)
        if self.model is None:
            raise RuntimeError(
                "TurnCriticWorker.init_model() must be called before train_predict_prefixes()."
            )

        metrics = self._train_prefix_batches(
            texts,
            returns,
            old_values=old_values,
        )
        items = self._predict_local(texts)
        torch.cuda.empty_cache()
        return {
            "rank": self.rank,
            "items": items,
            "metrics": metrics if self.rank == 0 else {},
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def train_prefixes(
        self,
        texts: Sequence[str],
        returns: Sequence[float],
        old_values: Sequence[float] | None = None,
    ) -> Dict:
        """Train the critic on prefix examples without running inference afterwards.

        Use this when predictions have already been collected (pre-update) so
        that advantage computation uses old critic values while still updating
        the critic weights with the final MC returns.

        """
        texts = list(texts)
        returns = list(returns)
        if self.model is None:
            raise RuntimeError(
                "TurnCriticWorker.init_model() must be called before train_prefixes()."
            )

        metrics = self._train_prefix_batches(
            texts,
            returns,
            old_values=old_values,
        )
        torch.cuda.empty_cache()
        return {
            "rank": self.rank,
            "items": [],
            "metrics": metrics if self.rank == 0 else {},
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def predict_prefixes(self, texts: Sequence[str]) -> Dict:
        if self.model is None:
            raise RuntimeError(
                "TurnCriticWorker.init_model() must be called before predict_prefixes()."
            )
        items = self._predict_local(list(texts))
        torch.cuda.empty_cache()
        return {"rank": self.rank, "items": items, "metrics": {}}

    def _predict_local(self, texts: Sequence[str]) -> List[Tuple[int, float]]:
        local_indices = self._local_indices(len(texts))
        items: List[Tuple[int, float]] = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(local_indices), self.micro_batch_size):
                indices = local_indices[start : start + self.micro_batch_size]
                if not indices:
                    continue
                tokenized = self._tokenize([texts[idx] for idx in indices])
                logits = self.model(**tokenized)
                values = logits.float().cpu().tolist()
                items.extend((idx, float(value)) for idx, value in zip(indices, values))
        self.model.train()
        return items

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, output_dir: str) -> Dict:
        if self.rank == 0:
            save_turn_critic_checkpoint(
                model=self.model,
                tokenizer=self.tokenizer,
                output_dir=output_dir,
                base_model_path=self.base_model_path,
                train_backbone=self.train_backbone,
                max_length=self.max_length,
                input_schema=self.input_schema,
            )
        return {"rank": self.rank, "output_dir": output_dir}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_training_state(self, output_dir: str) -> Dict:
        if self.model is None:
            raise RuntimeError(
                "TurnCriticWorker.init_model() must be called before save_training_state()."
            )
        os.makedirs(output_dir, exist_ok=True)
        state_path = os.path.join(output_dir, f"turn_critic_rank{self.rank}.pt")
        state_dict = (
            self.model.state_dict()
            if self.train_backbone
            else self.model.value_head.state_dict()
        )
        torch.save(
            {
                "model": state_dict if self.train_backbone else None,
                "value_head": None if self.train_backbone else state_dict,
                "optimizer": self.optimizer.state_dict(),
                "lr_scheduler": None
                if getattr(self, "lr_scheduler", None) is None
                else self.lr_scheduler.state_dict(),
                "model_path": self.model_path,
                "base_model_path": self.base_model_path,
                "max_length": self.max_length,
                "train_backbone": self.train_backbone,
                "ppo_mini_batch_size": getattr(self, "ppo_mini_batch_size", None),
                "cliprange_value": getattr(self, "cliprange_value", None),
                "input_schema": self.input_schema,
            },
            state_path,
        )
        dist.barrier()
        return {"rank": self.rank, "state_path": state_path}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_training_state(self, input_dir: str) -> Dict:
        if self.model is None:
            raise RuntimeError(
                "TurnCriticWorker.init_model() must be called before load_training_state()."
            )
        state_path = os.path.join(input_dir, f"turn_critic_rank{self.rank}.pt")
        if not os.path.exists(state_path):
            raise FileNotFoundError(f"Missing turn critic training state: {state_path}")
        state = torch.load(state_path, map_location="cpu")
        state_train_backbone = bool(state.get("train_backbone", False))
        if state_train_backbone != self.train_backbone:
            raise ValueError(
                "Loaded turn critic training state uses "
                f"train_backbone={state_train_backbone}, "
                f"but current worker expects train_backbone={self.train_backbone}."
            )
        state_input_schema = str(state.get("input_schema", LEGACY_CRITIC_INPUT_SCHEMA))
        if state_input_schema != self.input_schema:
            raise ValueError(
                "Loaded turn critic training state uses input_schema="
                f"{state_input_schema!r}, but current worker expects "
                f"{self.input_schema!r}."
            )
        if self.train_backbone:
            model_state = state.get("model")
            if model_state is None:
                raise KeyError("Full-backbone turn critic state missing 'model'.")
            self.model.load_state_dict(model_state)
        else:
            self.model.value_head.load_state_dict(state["value_head"])
        self.optimizer.load_state_dict(state["optimizer"])
        if (
            getattr(self, "lr_scheduler", None) is not None
            and state.get("lr_scheduler") is not None
        ):
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self.model.train()
        dist.barrier()
        return {"rank": self.rank, "state_path": state_path}
