"""Consolidated from recipe/tree_ppo/rollout/{generation,webshop_generation,sanity,tensor_helper}.py"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from verl import DataProto

from environment.prompts import search as search_prompts
from environment.search.manager import SearchEnvironmentManager
from recipe.tree_ppo.parsing import (
    ACTION_RE,
    INVALID_ACTION_FEEDBACK_RE,
    parse_search_r1_trajectory,
)


# ──────────────────────────────────────────────────────────────────────────────
# from recipe/tree_ppo/rollout/tensor_helper.py
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class TensorConfig:
    pad_token_id: int
    max_prompt_length: int
    max_obs_length: int
    max_start_length: int


class TensorHelper:
    def __init__(self, config: TensorConfig):
        self.config = config

    def cut_to_effective_len(
        self,
        tensor_dict: Dict[str, torch.Tensor],
        keys: List[str],
        cut_left: bool = True,
    ) -> Dict[str, torch.Tensor]:
        effective_len = tensor_dict["attention_mask"].sum(dim=1).max()
        result = tensor_dict.copy()
        for key in keys:
            if cut_left:
                result[key] = tensor_dict[key][:, -effective_len:]
            else:
                result[key] = tensor_dict[key][:, :effective_len]
        return result

    def convert_pad_structure(
        self,
        tensor: torch.Tensor,
        pad_to_left: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = (
            tensor != self.config.pad_token_id
            if pad_to_left
            else tensor == self.config.pad_token_id
        )
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        return tensor.gather(1, sorted_indices), sorted_indices

    def create_attention_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.where(input_ids != self.config.pad_token_id, 1, 0)

    def create_position_ids(self, attention_mask: torch.Tensor) -> torch.Tensor:
        return (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask

    def concatenate_with_padding(
        self,
        tensors: List[torch.Tensor],
        pad_to_left: bool = True,
    ) -> torch.Tensor:
        concatenated = torch.cat(tensors, dim=1)
        padded_tensor, _ = self.convert_pad_structure(concatenated, pad_to_left)
        return padded_tensor

    def _example_level_pad(
        self,
        responses: torch.Tensor,
        responses_str: List[str],
        active_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[str]]:
        assert active_mask.sum() == responses.shape[0]
        batch_size = active_mask.shape[0]
        seq_len = responses.shape[1]
        padded_responses = torch.full(
            (batch_size, seq_len),
            self.config.pad_token_id,
            dtype=responses.dtype,
            device=responses.device,
        )
        padded_responses[active_mask] = responses

        padded_responses_str = ["" for _ in range(batch_size)]
        source_idx = 0
        for idx, is_active in enumerate(active_mask):
            if is_active:
                padded_responses_str[idx] = responses_str[source_idx]
                source_idx += 1

        return padded_responses, padded_responses_str


# ──────────────────────────────────────────────────────────────────────────────
# from recipe/tree_ppo/rollout/generation.py
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class GenerationConfig:
    max_turns: int
    max_start_length: int
    max_prompt_length: int
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    rollout_keep_awake: bool = False
    no_think_rl: bool = False
    search_url: str | None = None
    topk: int = 3
    max_invalid_actions: int = 0
    invalid_action_continue: bool = False
    # Decoding: True -> sample (training rollouts); False -> greedy argmax (eval).
    # Threaded into each generate call's meta_info (vllm_rollout reads do_sample).
    do_sample: bool = True
    # When True, inject a (gradient-masked) <warning> instructing the model to
    # answer NOW, right before the final search-disabled generation for any
    # trajectory still active after max_turns.
    force_answer_on_max_turns: bool = False
    force_answer_message: str = search_prompts.FORCE_ANSWER_MESSAGE
    webshop_history_length: int = 2
    webshop_max_prompt_chars: int = 13000


def apply_invalid_action_limit(
    active_mask: torch.Tensor,
    valid_action: List[int],
    dones: List[int],
    invalid_action_stats: torch.Tensor,
    max_invalid_actions: int,
    continue_after_limit: bool = False,
) -> Tuple[List[int], torch.Tensor, List[bool]]:
    if max_invalid_actions <= 0:
        return dones, invalid_action_stats, [False] * len(dones)

    active_tensor = active_mask.to(dtype=torch.bool)
    valid_tensor = torch.tensor(valid_action, dtype=torch.bool)
    done_tensor = torch.tensor(dones, dtype=torch.bool)

    invalid_increment = active_tensor & (~valid_tensor)
    updated_invalid_stats = invalid_action_stats + invalid_increment.to(dtype=torch.int)
    reached_limit = (
        active_tensor & (~valid_tensor) & (updated_invalid_stats >= max_invalid_actions)
    )
    if continue_after_limit:
        reached_limit = invalid_increment & (
            updated_invalid_stats == max_invalid_actions
        )
    else:
        done_tensor = done_tensor | reached_limit

    return done_tensor.tolist(), updated_invalid_stats, reached_limit.tolist()


class TurnLoopMaskState:
    """Per-row active/terminated bookkeeping for a (possibly mixed-depth) multi-turn
    generation loop — extracted from ``_run_llm_loop_from_state`` so the activation
    invariants are pure tensor logic and unit-testable WITHOUT a model.

    A row is *active* at turn ``t`` iff it has reached its own ``start_turn`` AND
    has not terminated. ``start_turns`` lets one batch hold continuations branched
    at different depths: a row with ``start_turns[i] = s`` lies dormant for turns
    ``< s`` (not generated, state untouched), activates at ``s``, and gets exactly
    ``max_turns - s`` turns — identical to running it alone. Uniform ``start_turns``
    (the round-1 / single-depth case) reduces to the original shrink-only loop with
    no dormant rows.

    Termination is monotonic (``terminated`` only grows). The post-loop active set
    is ``~terminated`` — every row that never finished — which is exactly the
    population the final "force answer" generation targets (incl. a row whose main
    loop never ran because ``start_turn == max_turns``).
    """

    def __init__(self, start_turns: torch.Tensor):
        self.start_turns = start_turns.to(dtype=torch.long).reshape(-1)
        self.batch_size = int(self.start_turns.numel())
        self.terminated = torch.zeros(self.batch_size, dtype=torch.bool)

    @property
    def loop_start(self) -> int:
        """Smallest start turn — where the shared loop range begins."""
        return int(self.start_turns.min().item()) if self.batch_size else 0

    def active_at(self, turn_idx: int) -> torch.Tensor:
        """Rows to generate this turn: started (``start_turn <= turn_idx``) and not terminated."""
        return (self.start_turns <= turn_idx) & (~self.terminated)

    def has_not_started(self, turn_idx: int) -> torch.Tensor:
        """Rows still dormant at ``turn_idx`` (their start turn is in the future)."""
        return self.start_turns > turn_idx

    def record_terminations(
        self, prev_active: torch.Tensor, dones: List[int]
    ) -> torch.Tensor:
        """Accumulate rows that were active this turn and just finished into
        ``terminated``; return the still-active mask (active this turn AND continuing)."""
        curr_active = torch.tensor([not bool(done) for done in dones], dtype=torch.bool)
        self.terminated = self.terminated | (prev_active & (~curr_active))
        return prev_active & curr_active

    def post_loop_active(self) -> torch.Tensor:
        """Rows still active after the loop = those that never terminated."""
        return ~self.terminated


class LLMGenerationManager:
    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.is_validation = is_validation
        self.tensor_fn = TensorHelper(
            TensorConfig(
                pad_token_id=tokenizer.pad_token_id,
                max_prompt_length=config.max_prompt_length,
                max_obs_length=config.max_obs_length,
                max_start_length=config.max_start_length,
            )
        )
        # Search-QA environment interaction (retriever calls) lives in the
        # environment abstraction; batch_search() below delegates to it.
        self.env = SearchEnvironmentManager(
            search_url=config.search_url, topk=config.topk
        )

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        return self.tokenizer(
            responses,
            add_special_tokens=False,
            return_tensors="pt",
            padding="longest",
        )["input_ids"]

    def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
        responses_str = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
        responses_str = [
            resp.split("</search>")[0] + "</search>"
            if "</search>" in resp
            else resp.split("</answer>")[0] + "</answer>"
            if "</answer>" in resp
            else resp
            for resp in responses_str
        ]
        if self.config.no_think_rl:
            raise ValueError("stop")
        responses = self._batch_tokenize(responses_str)
        return responses, responses_str

    def _process_next_obs(self, next_obs: List[str]) -> torch.Tensor:
        next_obs_ids = self.tokenizer(
            next_obs,
            padding="longest",
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"]

        if next_obs_ids.shape[1] <= self.config.max_obs_length:
            return next_obs_ids

        # PER-ROW truncation. The previous version truncated the whole batch to
        # `keep` and appended `</information>` to EVERY row whenever ANY row was
        # over-length — which injected a spurious close tag into rows whose own
        # observation was empty/short. Under multi-depth merged continuation that
        # corrupts a DORMANT row's (not-yet-started) prefix and breaks row-by-row
        # equivalence. Fix: only rows whose OWN observation exceeds the limit get
        # truncated + a re-appended close tag; every other row (incl. empty obs)
        # keeps its own content untouched. Pad-side agnostic (selects real tokens
        # by mask, then right-pads the result).
        print(
            "[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, "
            f"{next_obs_ids.shape[1]} & {self.config.max_obs_length}"
        )
        close_ids = self.tokenizer(
            "</information>\n\n", add_special_tokens=False, return_tensors="pt"
        )["input_ids"][0].to(next_obs_ids.device)
        reserve = close_ids.shape[0]
        keep = max(self.config.max_obs_length - reserve, 0)
        pad_id = self.tokenizer.pad_token_id
        rows: List[torch.Tensor] = []
        for i in range(next_obs_ids.shape[0]):
            real = next_obs_ids[i][
                next_obs_ids[i] != pad_id
            ]  # actual obs tokens, in order
            if real.shape[0] > self.config.max_obs_length:
                rows.append(torch.cat([real[:keep], close_ids]))
            else:
                rows.append(real)  # untouched (empty obs -> length 0 -> no close tag)
        width = max((r.shape[0] for r in rows), default=0)
        out = next_obs_ids.new_full((len(rows), width), pad_id)
        for i, r in enumerate(rows):
            out[i, : r.shape[0]] = r
        return out

    def _update_rolling_state(
        self,
        rollings: DataProto,
        cur_responses: torch.Tensor,
        next_obs_ids: torch.Tensor,
    ) -> Dict:
        new_input_ids = self.tensor_fn.concatenate_with_padding(
            [rollings.batch["input_ids"], cur_responses, next_obs_ids]
        )
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_rollings = DataProto.from_dict(
            {
                "input_ids": new_input_ids[:, -max_len:],
                "position_ids": new_position_ids[:, -max_len:],
                "attention_mask": new_attention_mask[:, -max_len:],
            }
        )
        new_rollings.meta_info.update(rollings.meta_info)
        return new_rollings

    def _info_masked_concatenate_with_padding(
        self,
        prompt: torch.Tensor,
        prompt_with_mask: torch.Tensor,
        response: torch.Tensor,
        info: torch.Tensor | None = None,
        pad_to_left: bool = True,
    ) -> torch.Tensor:
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            tensors.append(info)
            info_mask = torch.full(
                info.size(), pad_id, dtype=info.dtype, device=info.device
            )
            tensors_with_mask.append(info_mask)

        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)
        return padded_tensor, padded_tensor_with_info

    def _update_right_side(
        self,
        right_side: Dict,
        cur_responses: torch.Tensor,
        next_obs_ids: torch.Tensor | None = None,
    ) -> Dict:
        if next_obs_ids is not None:
            responses, responses_with_info_mask = (
                self._info_masked_concatenate_with_padding(
                    right_side["responses"],
                    right_side["responses_with_info_mask"],
                    cur_responses,
                    next_obs_ids,
                    pad_to_left=False,
                )
            )
        else:
            responses, responses_with_info_mask = (
                self._info_masked_concatenate_with_padding(
                    right_side["responses"],
                    right_side["responses_with_info_mask"],
                    cur_responses,
                    pad_to_left=False,
                )
            )

        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)
        return {
            "responses": responses[:, :max_len],
            "responses_with_info_mask": responses_with_info_mask[:, :max_len],
        }

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        # The trainer computes old_log_probs once after initial + branch
        # rollouts are merged. Verl's worker defaults to recomputing logprob
        # inside every generate_sequences call; on small branch-continuation
        # shards this can hand flash-attn an empty micro-batch and crash with
        # "batch size must be positive". Generation only needs tokens here.
        active_batch.meta_info["recompute_log_prob"] = False
        # Greedy vs sample: vllm_rollout reads meta_info['do_sample'] (default True).
        active_batch.meta_info["do_sample"] = getattr(self.config, "do_sample", True)
        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        batch_size = active_batch.batch["input_ids"].shape[0]
        remainder = batch_size % num_gpus
        for key in active_batch.batch.keys():
            active_batch.batch[key] = active_batch.batch[key].long()
        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        padding_size = num_gpus - remainder
        padded_batch = {}
        for key, value in active_batch.batch.items():
            pad_sequence = value[0:1].repeat(
                padding_size, *[1] * (len(value.shape) - 1)
            )
            padded_batch[key] = torch.cat([value, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch)
        padded_active_batch.meta_info.update(active_batch.meta_info)
        padded_active_batch.meta_info["recompute_log_prob"] = False
        padded_active_batch.meta_info["do_sample"] = getattr(
            self.config, "do_sample", True
        )
        for key in padded_active_batch.batch.keys():
            padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)
        trimmed_batch = {
            key: value[:-padding_size] for key, value in padded_output.batch.items()
        }

        if hasattr(padded_output, "meta_info") and padded_output.meta_info:
            trimmed_meta = {}
            for key, value in padded_output.meta_info.items():
                trimmed_meta[key] = (
                    value[:-padding_size] if isinstance(value, torch.Tensor) else value
                )
            padded_output.meta_info = trimmed_meta

        padded_output.batch = trimmed_batch
        return padded_output

    def _slice_state(
        self, state: Dict[str, torch.Tensor], idx: int
    ) -> Dict[str, torch.Tensor]:
        return {
            key: value[idx : idx + 1].detach().cpu().clone()
            for key, value in state.items()
        }

    def _state_pad_value(self, key: str) -> int:
        if key in {"attention_mask", "position_ids"}:
            return 0
        return int(self.tokenizer.pad_token_id)

    def _stack_state(
        self, states: List[Dict[str, torch.Tensor]], pad_to_left: bool = True
    ) -> Dict[str, torch.Tensor]:
        stacked: Dict[str, torch.Tensor] = {}
        for key in states[0].keys():
            values = []
            for state in states:
                value = state[key]
                if value.dim() == 1:
                    value = value.unsqueeze(0)
                values.append(value)
            target_len = max(int(value.shape[-1]) for value in values)
            padded_values = []
            for value in values:
                pad_len = target_len - int(value.shape[-1])
                if pad_len > 0:
                    pad_shape = (*value.shape[:-1], pad_len)
                    pad = torch.full(
                        pad_shape,
                        self._state_pad_value(key),
                        dtype=value.dtype,
                        device=value.device,
                    )
                    value = (
                        torch.cat([pad, value], dim=-1)
                        if pad_to_left
                        else torch.cat([value, pad], dim=-1)
                    )
                padded_values.append(value)
            stacked[key] = torch.cat(padded_values, dim=0).long()
        return stacked

    def _run_llm_loop_from_state(self, *args, **kwargs):
        if not getattr(self.config, "rollout_keep_awake", False):
            return self._run_llm_loop_from_state_impl(*args, **kwargs)
        try:
            self.actor_rollout_wg.begin_rollout_session()
            return self._run_llm_loop_from_state_impl(*args, **kwargs)
        finally:
            stats = self.actor_rollout_wg.end_rollout_session()
            print(f"[rollout_session] per_rank={stats}", flush=True)

    def _run_llm_loop_from_state_impl(
        self,
        rollings: DataProto,
        original_left_side: Dict[str, torch.Tensor],
        original_right_side: Dict[str, torch.Tensor],
        turns_stats: torch.Tensor,
        valid_action_stats: torch.Tensor,
        valid_search_stats: torch.Tensor,
        invalid_action_stats: torch.Tensor,
        start_turn: int = 0,
        capture_search_prefix_states: bool = False,
        source_indices: List[int] | None = None,
        prefix_search_counts: List[int] | None = None,
        start_turns: torch.Tensor | None = None,
    ) -> Tuple[Dict, Dict]:
        if source_indices is None:
            source_indices = list(range(rollings.batch["input_ids"].shape[0]))
        if prefix_search_counts is None:
            prefix_search_counts = [0 for _ in source_indices]

        batch_size = rollings.batch["input_ids"].shape[0]
        # Per-sample start turn lets one batch hold continuations branched at
        # DIFFERENT depths (next_turn) — they activate at their own depth and get
        # exactly (max_turns - start_turn[i]) turns, identical to running each
        # depth in its own call, but in ONE vLLM pass (no per-depth weight sync).
        # `start_turns=None` ⇒ uniform `start_turn` ⇒ behaviour identical to the
        # original shrink-only loop (no dormant rows).
        if start_turns is None:
            start_turns = torch.full((batch_size,), int(start_turn), dtype=torch.long)
        assert start_turns.numel() == batch_size, (
            f"start_turns length {start_turns.numel()} must equal batch_size {batch_size} "
            "(one start turn per rollings row)"
        )
        # Mask state machine owns active/terminated bookkeeping (see TurnLoopMaskState).
        mask_state = TurnLoopMaskState(start_turns)
        active_mask = mask_state.active_at(mask_state.loop_start)
        active_num_list = [active_mask.sum().item()]
        search_prefix_states: List[Dict[str, Any]] = []
        unexecuted_terminal_searches: List[Dict[str, Any]] = []
        meta_info: Dict[str, Any] = {}

        safe_prefix_rows = [True] * len(active_mask)
        for turn_idx in range(mask_state.loop_start, self.config.max_turns):
            active_mask = mask_state.active_at(turn_idx)
            if not active_mask.any():
                # Nothing active: either all done (stop) or deeper rows still
                # waiting to reach their start_turn (skip to next turn).
                if bool(mask_state.has_not_started(turn_idx).any()):
                    continue
                break
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=["input_ids", "attention_mask", "position_ids"],
            )
            parent_rolling_batch = {
                key: value.detach().cpu().clone()
                for key, value in rollings.batch.items()
            }
            parent_right_side = {
                key: value.detach().cpu().clone()
                for key, value in original_right_side.items()
            }
            parent_turns_stats = turns_stats.detach().cpu().clone()
            parent_valid_action_stats = valid_action_stats.detach().cpu().clone()
            parent_valid_search_stats = valid_search_stats.detach().cpu().clone()
            parent_invalid_action_stats = invalid_action_stats.detach().cpu().clone()
            parent_prefix_search_counts = list(prefix_search_counts)
            rollings_active = DataProto.from_dict(
                {key: value[active_mask] for key, value in rollings.batch.items()}
            )
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info
            responses_ids, responses_str = self._postprocess_responses(
                gen_output.batch["responses"]
            )
            responses_ids, responses_str = self.tensor_fn._example_level_pad(
                responses_ids, responses_str, active_mask
            )

            prev_active_mask = active_mask.clone()
            next_obs, dones, valid_action, is_search = self.execute_predictions(
                responses_str,
                self.tokenizer.pad_token,
                active_mask,
            )
            dones, invalid_action_stats, terminated_for_invalid = (
                apply_invalid_action_limit(
                    active_mask=prev_active_mask,
                    valid_action=valid_action,
                    dones=dones,
                    invalid_action_stats=invalid_action_stats,
                    max_invalid_actions=self.config.max_invalid_actions,
                    continue_after_limit=getattr(
                        self.config, "invalid_action_continue", False
                    ),
                )
            )
            for idx, should_terminate in enumerate(terminated_for_invalid):
                if should_terminate:
                    if getattr(self.config, "invalid_action_continue", False):
                        next_obs[idx] += (
                            "\n<warning>You have produced too many invalid actions. Continue solving the question using a valid <search>query</search> or <answer>answer</answer> action.</warning>\n"
                        )
                    else:
                        next_obs[idx] = ""

            # Record terminations + get the still-active mask (delegated to the
            # mask state machine; active_mask is recomputed at the top of next turn).
            active_mask = mask_state.record_terminations(prev_active_mask, dones)
            active_num_list.append(active_mask.sum().item())
            turns_stats[active_mask] += 1
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)

            next_obs_ids = self._process_next_obs(next_obs)
            rollings = self._update_rolling_state(rollings, responses_ids, next_obs_ids)
            original_right_side = self._update_right_side(
                original_right_side, responses_ids, next_obs_ids
            )
            if capture_search_prefix_states:
                if getattr(self, "require_valid_replay_prefix", False):
                    for idx in range(len(safe_prefix_rows)):
                        if bool(prev_active_mask[idx]) and not valid_action[idx]:
                            safe_prefix_rows[idx] = False
                for idx, was_search in enumerate(is_search):
                    if not safe_prefix_rows[idx]:
                        continue
                    if not was_search or not bool(prev_active_mask[idx]):
                        continue
                    parent_state = {
                        "source_index": int(source_indices[idx]),
                        "turn_index": int(turn_idx),
                        "next_turn": int(turn_idx),
                        "prefix_searches": int(parent_prefix_search_counts[idx]),
                        "rolling": self._slice_state(parent_rolling_batch, idx),
                        "right_side": self._slice_state(parent_right_side, idx),
                        "turns_stats": int(parent_turns_stats[idx].item()),
                        "valid_action_stats": int(
                            parent_valid_action_stats[idx].item()
                        ),
                        "valid_search_stats": int(
                            parent_valid_search_stats[idx].item()
                        ),
                        "invalid_action_stats": int(
                            parent_invalid_action_stats[idx].item()
                        ),
                    }
                    prefix_search_counts[idx] += 1
                    search_prefix_states.append(
                        {
                            "source_index": int(source_indices[idx]),
                            "turn_index": int(turn_idx),
                            "next_turn": int(turn_idx + 1),
                            "prefix_searches": int(prefix_search_counts[idx]),
                            "parent_prefix_searches": int(
                                parent_prefix_search_counts[idx]
                            ),
                            "rolling": self._slice_state(rollings.batch, idx),
                            "right_side": self._slice_state(original_right_side, idx),
                            "turns_stats": int(turns_stats[idx].item()),
                            "valid_action_stats": int(valid_action_stats[idx].item()),
                            "valid_search_stats": int(valid_search_stats[idx].item()),
                            "invalid_action_stats": int(
                                invalid_action_stats[idx].item()
                            ),
                            "parent_state": parent_state,
                        }
                    )

        # Post-loop active set = every row that never terminated (see
        # TurnLoopMaskState.post_loop_active). Matches the legacy grouped path: a
        # row whose main loop never ran (start_turn == max_turns) stayed active and
        # still gets the final search-disabled "force answer" generation below.
        active_mask = mask_state.post_loop_active()

        # Snapshot trajectories that exhausted the max-turn budget WITHOUT an
        # <answer> (still active when the normal turn loop ended). This is exactly
        # the population the force-answer prompt targets; surfaced below as
        # env/at_max_turn_no_answer_ratio so we can see how many needed forcing.
        at_max_turn_no_answer = active_mask.clone()
        if getattr(self, "strict_environment_horizon", False):
            turns_stats.clamp_(max=self.config.max_turns)

        # NOTE: read via getattr — verl's stock _validate() builds its OWN
        # GenerationConfig (no force_answer_* fields), so `self.config` on the
        # validation path lacks these attributes. Accessing them directly crashed
        # the step-30 validation (AttributeError). Default False ⇒ validation runs
        # the bare policy (no forced answer), training keeps the configured value.
        # Capture before the deterministic final-answer warning so replay adds it once.

        if active_mask.sum() and getattr(
            self.config, "force_answer_on_max_turns", False
        ):
            # Force-answer prompt for trajectories still active after max_turns,
            # injected as an OBSERVATION (info-masked → excluded from actor loss /
            # gradient) so the model reads it in the final generation but is not
            # trained on these tokens. Active rows get the <warning>; inactive
            # rows get "" (no real tokens after padding strip).
            force_msg = getattr(
                self.config,
                "force_answer_message",
                GenerationConfig.force_answer_message,
            )
            force_obs = [
                force_msg if bool(active_mask[i]) else ""
                for i in range(active_mask.size(0))
            ]
            force_obs_ids = self._process_next_obs(force_obs)
            empty_resp = rollings.batch["input_ids"][:, :0]
            rollings = self._update_rolling_state(rollings, empty_resp, force_obs_ids)
            original_right_side = self._update_right_side(
                original_right_side,
                original_right_side["responses"][:, :0],
                force_obs_ids,
            )

        if active_mask.sum() and not getattr(self, "strict_environment_horizon", False):
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=["input_ids", "attention_mask", "position_ids"],
            )
            rollings_active = DataProto.from_dict(
                {key: value[active_mask] for key, value in rollings.batch.items()}
            )
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info
            responses_ids, responses_str = self._postprocess_responses(
                gen_output.batch["responses"]
            )
            responses_ids, responses_str = self.tensor_fn._example_level_pad(
                responses_ids, responses_str, active_mask
            )

            prev_active_mask = active_mask.clone()
            _, dones, valid_action, is_search = self.execute_predictions(
                responses_str,
                self.tokenizer.pad_token,
                active_mask,
                do_search=False,
            )
            if capture_search_prefix_states:
                # This final generation does not execute retrieval. Keep its
                # search text auditable, without inventing a continuation state.
                terminal_actions, terminal_contents = self.postprocess_predictions(
                    responses_str
                )
                for idx, action in enumerate(terminal_actions):
                    if bool(prev_active_mask[idx]) and action == "search":
                        unexecuted_terminal_searches.append(
                            {
                                "source_index": int(source_indices[idx]),
                                "prefix_searches": int(prefix_search_counts[idx]),
                                "query": terminal_contents[idx],
                                "reason": "final_generation_do_search_false",
                            }
                        )
            dones, invalid_action_stats, _ = apply_invalid_action_limit(
                active_mask=prev_active_mask,
                valid_action=valid_action,
                dones=dones,
                invalid_action_stats=invalid_action_stats,
                max_invalid_actions=self.config.max_invalid_actions,
                continue_after_limit=getattr(
                    self.config, "invalid_action_continue", False
                ),
            )

            curr_active_mask = torch.tensor(
                [not done for done in dones], dtype=torch.bool
            )
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)
            original_right_side = self._update_right_side(
                original_right_side, responses_ids
            )

        meta_info["turns_stats"] = turns_stats.tolist()
        meta_info["active_mask"] = active_mask.tolist()
        meta_info["at_max_turn_no_answer"] = at_max_turn_no_answer.tolist()
        meta_info["valid_action_stats"] = valid_action_stats.tolist()
        meta_info["valid_search_stats"] = valid_search_stats.tolist()
        meta_info["invalid_action_stats"] = invalid_action_stats.tolist()
        if capture_search_prefix_states:
            meta_info["search_prefix_states"] = search_prefix_states
            meta_info["unexecuted_terminal_searches"] = unexecuted_terminal_searches

        print("ACTIVE_TRAJ_NUM:", active_num_list)
        return self._compose_final_output(
            original_left_side, original_right_side, meta_info
        )

    def run_llm_loop(
        self,
        gen_batch,
        initial_input_ids: torch.Tensor,
        capture_search_prefix_states: bool = False,
    ) -> Tuple[Dict, Dict]:
        original_left_side = {
            "input_ids": initial_input_ids[:, -self.config.max_start_length :]
        }
        original_right_side = {
            "responses": initial_input_ids[:, []],
            "responses_with_info_mask": initial_input_ids[:, []],
        }
        batch_size = gen_batch.batch["input_ids"].shape[0]
        return self._run_llm_loop_from_state(
            rollings=gen_batch,
            original_left_side=original_left_side,
            original_right_side=original_right_side,
            turns_stats=torch.ones(batch_size, dtype=torch.int),
            valid_action_stats=torch.zeros(batch_size, dtype=torch.int),
            valid_search_stats=torch.zeros(batch_size, dtype=torch.int),
            invalid_action_stats=torch.zeros(batch_size, dtype=torch.int),
            start_turn=0,
            capture_search_prefix_states=capture_search_prefix_states,
        )

    def continue_llm_loop_from_prefix_states_with_prompts(
        self,
        prefix_states: List[Dict[str, Any]],
        prompt_input_ids: torch.Tensor,
    ) -> DataProto:
        if not prefix_states:
            raise ValueError("prefix_states must not be empty")
        next_turns = {int(state["next_turn"]) for state in prefix_states}
        if len(next_turns) != 1:
            raise ValueError(
                "prefix_states in one continuation batch must have the same next_turn"
            )
        rollings = DataProto.from_dict(
            self._stack_state(
                [state["rolling"] for state in prefix_states], pad_to_left=True
            )
        )
        original_right_side = self._stack_state(
            [state["right_side"] for state in prefix_states], pad_to_left=False
        )
        original_left_side = {
            "input_ids": prompt_input_ids[:, -self.config.max_start_length :].long()
        }
        return self._run_llm_loop_from_state(
            rollings=rollings,
            original_left_side=original_left_side,
            original_right_side=original_right_side,
            turns_stats=torch.tensor(
                [int(state["turns_stats"]) for state in prefix_states], dtype=torch.int
            ),
            valid_action_stats=torch.tensor(
                [int(state["valid_action_stats"]) for state in prefix_states],
                dtype=torch.int,
            ),
            valid_search_stats=torch.tensor(
                [int(state["valid_search_stats"]) for state in prefix_states],
                dtype=torch.int,
            ),
            invalid_action_stats=torch.tensor(
                [int(state["invalid_action_stats"]) for state in prefix_states],
                dtype=torch.int,
            ),
            start_turn=next_turns.pop(),
            capture_search_prefix_states=False,
        )

    def continue_llm_loop_from_prefix_states_multi_depth(
        self,
        prefix_states: List[Dict[str, Any]],
        prompt_input_ids: torch.Tensor,
    ) -> DataProto:
        """Like `continue_llm_loop_from_prefix_states_with_prompts` but accepts
        prefix states branched at DIFFERENT depths (`next_turn`) and runs them in
        a SINGLE vLLM continuation pass via per-sample `start_turns`.

        The old per-depth grouping cost one FSDP→vLLM weight sync per group; with
        picks spread over many depths this dominated the step (round-2 generation
        was 5 sequential passes / ~180s in profiling). Each row still gets exactly
        `max_turns - next_turn` turns, so trajectories are identical to the grouped
        path — only the per-group sync overhead is removed. `_stack_state` already
        left/right-pads variable-length prefixes, so mixed depths stack fine.
        """
        if not prefix_states:
            raise ValueError("prefix_states must not be empty")
        rollings = DataProto.from_dict(
            self._stack_state(
                [state["rolling"] for state in prefix_states], pad_to_left=True
            )
        )
        original_right_side = self._stack_state(
            [state["right_side"] for state in prefix_states], pad_to_left=False
        )
        original_left_side = {
            "input_ids": prompt_input_ids[:, -self.config.max_start_length :].long()
        }
        start_turns = torch.tensor(
            [int(state["next_turn"]) for state in prefix_states], dtype=torch.long
        )
        return self._run_llm_loop_from_state(
            rollings=rollings,
            original_left_side=original_left_side,
            original_right_side=original_right_side,
            turns_stats=torch.tensor(
                [int(state["turns_stats"]) for state in prefix_states], dtype=torch.int
            ),
            valid_action_stats=torch.tensor(
                [int(state["valid_action_stats"]) for state in prefix_states],
                dtype=torch.int,
            ),
            valid_search_stats=torch.tensor(
                [int(state["valid_search_stats"]) for state in prefix_states],
                dtype=torch.int,
            ),
            invalid_action_stats=torch.tensor(
                [int(state["invalid_action_stats"]) for state in prefix_states],
                dtype=torch.int,
            ),
            start_turns=start_turns,
            capture_search_prefix_states=False,
        )

    def _compose_final_output(
        self, left_side: Dict, right_side: Dict, meta_info: Dict
    ) -> Tuple[Dict, Dict]:
        final_output = right_side.copy()
        final_output["prompts"] = left_side["input_ids"]
        final_output["input_ids"] = torch.cat(
            [left_side["input_ids"], right_side["responses"]], dim=1
        )
        final_output["attention_mask"] = torch.cat(
            [
                self.tensor_fn.create_attention_mask(left_side["input_ids"]),
                self.tensor_fn.create_attention_mask(final_output["responses"]),
            ],
            dim=1,
        )
        final_output["info_mask"] = torch.cat(
            [
                self.tensor_fn.create_attention_mask(left_side["input_ids"]),
                self.tensor_fn.create_attention_mask(
                    final_output["responses_with_info_mask"]
                ),
            ],
            dim=1,
        )
        final_output["position_ids"] = self.tensor_fn.create_position_ids(
            final_output["attention_mask"]
        )
        final_output = DataProto.from_dict(final_output)
        final_output.meta_info.update(meta_info)
        return final_output

    def execute_predictions(
        self,
        predictions: List[str],
        pad_token: str,
        active_mask=None,
        do_search=True,
    ) -> List[str]:
        cur_actions, contents = self.postprocess_predictions(predictions)
        next_obs, dones, valid_action, is_search = [], [], [], []

        search_queries = [
            content
            for action, content in zip(cur_actions, contents)
            if action == "search"
        ]
        if do_search and search_queries:
            search_results = self.batch_search(search_queries)
            assert len(search_results) == sum(
                1 for action in cur_actions if action == "search"
            )
        else:
            search_results = [""] * sum(
                1 for action in cur_actions if action == "search"
            )

        for action, active in zip(cur_actions, active_mask):
            if not active:
                next_obs.append("")
                dones.append(1)
                valid_action.append(0)
                is_search.append(0)
            elif action == "answer":
                next_obs.append("")
                dones.append(1)
                valid_action.append(1)
                is_search.append(0)
            elif action == "search":
                next_obs.append(
                    search_prompts.INFORMATION_TEMPLATE.format(
                        passages=search_results.pop(0).strip()
                    )
                )
                dones.append(0)
                valid_action.append(1)
                is_search.append(1)
            else:
                next_obs.append(search_prompts.INVALID_ACTION_FEEDBACK)
                dones.append(0)
                valid_action.append(0)
                is_search.append(0)

        assert len(search_results) == 0
        return next_obs, dones, valid_action, is_search

    def postprocess_predictions(
        self, predictions: List[Any]
    ) -> Tuple[List[int], List[bool]]:
        actions = []
        contents = []
        for prediction in predictions:
            if not isinstance(prediction, str):
                raise ValueError(f"Invalid prediction type: {type(prediction)}")
            match = re.search(r"<(search|answer)>(.*?)</\1>", prediction, re.DOTALL)
            if match:
                content = match.group(2).strip()
                action = match.group(1)
            else:
                content = ""
                action = None
            actions.append(action)
            contents.append(content)
        return actions, contents

    def batch_search(self, queries: List[str] = None) -> str:
        # Delegates to the search environment manager (retriever HTTP call +
        # passage formatting). Kept as a method so callers/tests are unchanged.
        return self.env.batch_search(queries)


# ──────────────────────────────────────────────────────────────────────────────
# from recipe/tree_ppo/rollout/webshop_generation.py
#
# WebShop generation manager: drive the env pool through the shared turn loop.
#
# Subclasses :class:`LLMGenerationManager` and overrides only the *environment
# seam* — ``postprocess_predictions`` (parse ``search[]``/``click[]``) and
# ``execute_predictions`` (step the :class:`WebShopEnvPool`, wrap the page in
# ``<obs>``). The multi-turn token machinery (`_run_llm_loop_from_state`, padding,
# masking, vLLM calls) is inherited unchanged, so webshop rollouts flow through the
# exact same loop the search path uses and validates.
#
# Contract with the trainer: call :meth:`reset_envs` with the per-row WebShop
# ``session`` indices *before* ``run_llm_loop`` (sessions live in the batch's
# non_tensor data, not in the tensor-only gen_batch), then read
# :attr:`env_rewards` after the loop and write them into
# ``non_tensor_batch['env_reward']`` for :class:`WebShopEnvRewardManager`.
# ──────────────────────────────────────────────────────────────────────────────


_WEBSHOP_ACTION_RE = re.compile(r"\b(search|click)\[(.*?)\]", re.IGNORECASE | re.DOTALL)


class WebShopGenerationManager(LLMGenerationManager):
    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        is_validation: bool = False,
        *,
        env_url: str = "http://127.0.0.1:8008",
        history_length: int | None = None,
        max_prompt_chars: int | None = None,
    ):
        super().__init__(
            tokenizer, actor_rollout_wg, config, is_validation=is_validation
        )
        # the search env (retriever) is unused here. WebShop runs as a separate
        # server (py3.8 env) — this manager (searchrl/py3.10) talks to it over HTTP,
        # exactly like the retriever. See environment/webshop/{server,client}.py.
        self.env = None
        self._env_url = env_url
        self._pool = None  # WebShopEnvClient (set in reset_envs)
        self.env_rewards: List[float] = []
        self.sessions: List[int] = []
        from environment.webshop.agent import WebShopAgentController

        self.agent = WebShopAgentController(
            history_length=int(
                history_length
                if history_length is not None
                else getattr(config, "webshop_history_length", 2)
            ),
            max_prompt_chars=int(
                max_prompt_chars
                if max_prompt_chars is not None
                else getattr(config, "webshop_max_prompt_chars", 13000)
            ),
        )

    def reset_envs(self, sessions: List[Any]) -> None:
        """Reset the (remote) env pool — each row to its WebShop goal session."""
        from environment.webshop.client import WebShopEnvClient

        if self._pool is None:
            self._pool = WebShopEnvClient(self._env_url)
        self.sessions = [int(session) for session in sessions]
        self._pool.reset(self.sessions)
        self.agent.sync(self._pool)
        self.env_rewards = [0.0] * len(sessions)

    def _tokenize_agent_prompts(self, prompts: List[str]) -> torch.Tensor:
        rendered = []
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            if hasattr(self.tokenizer, "apply_chat_template"):
                rendered.append(
                    self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            else:
                rendered.append(prompt)
        encoded = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        limit = int(self.config.max_start_length)
        head = limit // 3
        rows = [
            torch.as_tensor(
                row if len(row) <= limit else row[:head] + row[-(limit - head) :],
                dtype=torch.long,
            )
            for row in encoded
        ]
        width = max(len(row) for row in rows)
        ids = torch.full(
            (len(rows), width), self.tokenizer.pad_token_id, dtype=torch.long
        )
        for i, row in enumerate(rows):
            if len(row):
                ids[i, -len(row) :] = row
        return ids

    def _install_initial_agent_prompts(self, gen_batch) -> torch.Tensor:
        input_ids = self._tokenize_agent_prompts(self.agent.prompts())
        attention_mask = self.tensor_fn.create_attention_mask(input_ids)
        gen_batch.batch["input_ids"] = input_ids
        gen_batch.batch["attention_mask"] = attention_mask
        gen_batch.batch["position_ids"] = self.tensor_fn.create_position_ids(
            attention_mask
        )
        if "prompts" in gen_batch.batch:
            gen_batch.batch["prompts"] = input_ids
        return input_ids

    @staticmethod
    def _sessions_from_batch(batch) -> List[int]:
        from environment.webshop.replay import sessions_from_proto

        return sessions_from_proto(batch)

    def _attach_env_rewards(self, output, source=None):
        output.non_tensor_batch["env_reward"] = np.asarray(
            [float(value) for value in self.env_rewards], dtype=object
        )
        if source is not None and "reward_model" in source.non_tensor_batch:
            output.non_tensor_batch["reward_model"] = source.non_tensor_batch[
                "reward_model"
            ]
        return output

    def run_llm_loop(self, gen_batch, initial_input_ids, *args, **kwargs):
        # Unlike search, WebShop has per-row state.  The session id remains on the
        # generation DataProto after tensor fields are popped by every trainer.
        self.reset_envs(self._sessions_from_batch(gen_batch))
        initial_input_ids = self._install_initial_agent_prompts(gen_batch)
        output = super().run_llm_loop(gen_batch, initial_input_ids, *args, **kwargs)
        return self._attach_env_rewards(output, gen_batch)

    def _restore_prefix_envs(self, prefix_states: List[Dict[str, Any]]) -> None:
        """Reconstruct browser state for Tree-PPO round-2 continuations."""
        from environment.webshop.replay import (
            replay_webshop_trajectories,
            webshop_actions,
        )

        if not self.sessions:
            raise RuntimeError(
                "WebShop prefix restore requires an earlier round-1 reset"
            )
        branch_sessions: List[int] = []
        trajectories: List[List[str]] = []
        for state in prefix_states:
            source_index = int(state.get("source_index", -1))
            if source_index < 0 or source_index >= len(self.sessions):
                raise IndexError(f"invalid WebShop prefix source_index={source_index}")
            branch_sessions.append(self.sessions[source_index])
            response_ids = state["right_side"]["responses"].reshape(-1)
            response = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            trajectories.append(webshop_actions(response))
        self.sessions = branch_sessions
        self.env_rewards = replay_webshop_trajectories(
            self._pool, branch_sessions, trajectories
        )
        self.agent.sync(self._pool)

    def continue_llm_loop_from_prefix_states_with_prompts(
        self, prefix_states, prompt_input_ids
    ):
        self._restore_prefix_envs(prefix_states)
        output = super().continue_llm_loop_from_prefix_states_with_prompts(
            prefix_states, prompt_input_ids
        )
        return self._attach_env_rewards(output)

    def continue_llm_loop_from_prefix_states_multi_depth(
        self, prefix_states, prompt_input_ids
    ):
        self._restore_prefix_envs(prefix_states)
        output = super().continue_llm_loop_from_prefix_states_multi_depth(
            prefix_states, prompt_input_ids
        )
        return self._attach_env_rewards(output)

    # ── environment seam overrides ───────────────────────────────────────────
    def _postprocess_responses(self, responses: torch.Tensor):
        """Keep exactly the first WebShop action emitted in one actor turn."""
        from environment.prompts.webshop import clip_actor_turn

        strings = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
        clipped = [clip_actor_turn(text) for text in strings]
        return self._batch_tokenize(clipped), clipped

    def postprocess_predictions(
        self, predictions: List[Any]
    ) -> Tuple[List[Any], List[Any]]:
        from environment.prompts.webshop import project_action

        actions, contents = [], []
        for prediction in predictions:
            if not isinstance(prediction, str):
                raise ValueError(f"Invalid prediction type: {type(prediction)}")
            command, _ = project_action(prediction)
            m = _WEBSHOP_ACTION_RE.fullmatch(command)
            if m:
                actions.append(m.group(1).lower())
                contents.append(m.group(2).strip())
            else:
                actions.append(None)
                contents.append("")
        return actions, contents

    def execute_predictions(
        self, predictions, pad_token, active_mask=None, do_search=True
    ):
        from environment.prompts.webshop import project_action

        if self._pool is None:
            raise RuntimeError("call reset_envs(sessions) before run_llm_loop")
        mask = [int(bool(x)) for x in active_mask]
        projected = [project_action(value) for value in predictions]
        commands = [item[0] for item in projected]
        format_valid = [item[1] for item in projected]
        step = self._pool.step(commands, active_mask=mask)
        self.agent.sync(self._pool)
        # record the env's final (Buy-Now) reward as it lands, per row
        for i in range(len(predictions)):
            if mask[i] and step.dones[i]:
                self.env_rewards[i] = float(self._pool.final_rewards[i])
        # is_search == "advanced the action prefix" (valid, non-terminal); the loop
        # uses it for prefix-state capture / valid-search stats.
        valid_actions = [
            int(bool(step.valid_actions[i]) and bool(format_valid[i]) and bool(mask[i]))
            for i in range(len(predictions))
        ]
        is_search = [
            1 if (valid_actions[i] and not step.dones[i] and mask[i]) else 0
            for i in range(len(predictions))
        ]
        prompts = self.agent.prompts()
        from environment.webshop.manager import wrap_obs

        next_obs = [
            wrap_obs(prompts[i]) if mask[i] and not step.dones[i] else ""
            for i in range(len(prompts))
        ]
        return next_obs, step.dones, valid_actions, is_search

    def _process_next_obs(self, next_obs: List[str]) -> torch.Tensor:
        """Tokenize full agent templates without Search's closing-tag rewrite."""
        encoded = self.tokenizer(next_obs, add_special_tokens=False)["input_ids"]
        rows = []
        for text, row in zip(next_obs, encoded):
            if text and len(row) > self.config.max_obs_length:
                # The wrapped template starts with the task and ends with the
                # current admissible actions/instructions. Preserve both ends:
                # tail-only truncation can silently drop the shopping goal.
                limit = int(self.config.max_obs_length)
                head = limit // 3
                tail = limit - head
                row = list(row[:head]) + list(row[-tail:] if tail else [])
            rows.append(torch.as_tensor(row, dtype=torch.long))
        width = max((len(row) for row in rows), default=0)
        ids = torch.full(
            (len(rows), width), self.tokenizer.pad_token_id, dtype=torch.long
        )
        for i, row in enumerate(rows):
            if len(row):
                ids[i, : len(row)] = row
        return ids

    def _update_right_side(self, right_side, cur_responses, next_obs_ids=None):
        parts = [right_side["responses"], cur_responses]
        if next_obs_ids is not None:
            parts.append(next_obs_ids)
        lengths = sum(
            self.tensor_fn.create_attention_mask(part).sum(dim=1) for part in parts
        )
        required = int(lengths.max().item())
        if required > int(self.config.max_prompt_length):
            raise RuntimeError(
                "WebShop episode tensor exceeded data.max_prompt_length: "
                f"required={required}, configured={self.config.max_prompt_length}. "
                "Increase MAX_PROMPT_LENGTH/MAX_RESPONSE_LENGTH together or reduce "
                "MAX_TURNS/WEBSHOP_HISTORY_LENGTH; silent truncation would corrupt turns."
            )
        return super()._update_right_side(right_side, cur_responses, next_obs_ids)


# ──────────────────────────────────────────────────────────────────────────────
# from recipe/tree_ppo/rollout/sanity.py
#
# Sanity checks for saved Search-R1 style rollout cases.
# ──────────────────────────────────────────────────────────────────────────────


SPACE_RE = re.compile(r"\s+")


def normalize_search(query: str) -> str:
    return SPACE_RE.sub(" ", str(query).strip().lower())


def _safe_mean(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _overlaps(span: Tuple[int, int], excluded_spans: Sequence[Tuple[int, int]]) -> bool:
    start, end = span
    return any(
        start < excluded_end and end > excluded_start
        for excluded_start, excluded_end in excluded_spans
    )


def summarize_rollout_records(
    records: Iterable[Dict[str, Any]], topk: int = 10
) -> Dict[str, Any]:
    """Summarize parser/mask-sensitive properties of saved rollout records.

    The key invariant is that parsed actor turns must never overlap environment
    invalid-action feedback. That feedback contains example action tags, so any
    overlap can silently corrupt search prefixes and turn advantages.
    """
    rows = list(records)
    search_counter: Counter[str] = Counter()
    feedback_action_counter: Counter[str] = Counter()
    response_lengths: List[float] = []
    rewards: List[float] = []
    valid_action_ratios: List[float] = []
    search_counts: List[float] = []
    valid_search_counts: List[float] = []
    invalid_action_counts: List[float] = []

    metadata_search_mismatch = 0
    valid_search_mismatch = 0
    feedback_rollout_count = 0
    feedback_action_example_count = 0
    feedback_turn_overlap_count = 0
    empty_search_count = 0
    one_word_search_count = 0

    examples: List[Dict[str, Any]] = []
    for record_idx, record in enumerate(rows):
        question = str(record.get("question", ""))
        response = str(record.get("response", ""))
        record_excluded_spans = record.get("environment_spans")
        if isinstance(record_excluded_spans, list):
            excluded_spans = [
                (int(span[0]), int(span[1]))
                for span in record_excluded_spans
                if isinstance(span, (list, tuple)) and len(span) == 2
            ]
        else:
            excluded_spans = [
                (match.start(), match.end())
                for match in INVALID_ACTION_FEEDBACK_RE.finditer(response)
            ]
        parsed = parse_search_r1_trajectory(
            question, response, excluded_spans=excluded_spans
        )

        feedback_spans = [
            (match.start(), match.end())
            for match in INVALID_ACTION_FEEDBACK_RE.finditer(response)
        ]
        if feedback_spans:
            feedback_rollout_count += 1
        for start, end in feedback_spans:
            feedback_region = response[start:end]
            for action_match in ACTION_RE.finditer(feedback_region):
                feedback_action_example_count += 1
                feedback_action_counter[normalize_search(action_match.group(2))] += 1

        overlapped_turns = [
            turn
            for turn in parsed.turns
            if _overlaps((int(turn.start), int(turn.end)), excluded_spans)
        ]
        if overlapped_turns:
            feedback_turn_overlap_count += len(overlapped_turns)
            if len(examples) < 5:
                examples.append(
                    {
                        "record_index": record_idx,
                        "global_step": record.get("global_step"),
                        "batch_index": record.get("batch_index"),
                        "issue": "parsed_turn_overlaps_invalid_feedback",
                        "turns": [
                            {
                                "kind": str(turn.kind.value),
                                "start": int(turn.start),
                                "end": int(turn.end),
                                "content": turn.content,
                            }
                            for turn in overlapped_turns[:3]
                        ],
                    }
                )

        parsed_searches = [str(item) for item in parsed.searches]
        stored_searches = [str(item) for item in record.get("searches", [])]
        if stored_searches and [normalize_search(item) for item in stored_searches] != [
            normalize_search(item) for item in parsed_searches
        ]:
            metadata_search_mismatch += 1
            if len(examples) < 5:
                examples.append(
                    {
                        "record_index": record_idx,
                        "global_step": record.get("global_step"),
                        "batch_index": record.get("batch_index"),
                        "issue": "stored_searches_do_not_match_current_parser",
                        "stored_searches": stored_searches[:5],
                        "parsed_searches": parsed_searches[:5],
                    }
                )

        valid_search_stat = _as_float(record.get("valid_search_stats"))
        if valid_search_stat is not None:
            valid_search_counts.append(valid_search_stat)
            if int(valid_search_stat) != len(parsed_searches):
                valid_search_mismatch += 1
                if len(examples) < 5:
                    examples.append(
                        {
                            "record_index": record_idx,
                            "global_step": record.get("global_step"),
                            "batch_index": record.get("batch_index"),
                            "issue": "parsed_search_count_does_not_match_valid_search_stats",
                            "valid_search_stats": int(valid_search_stat),
                            "parsed_search_count": len(parsed_searches),
                            "parsed_searches": parsed_searches[:5],
                        }
                    )

        for query in parsed_searches:
            normalized = normalize_search(query)
            search_counter[normalized] += 1
            if not normalized:
                empty_search_count += 1
            elif len(normalized.split()) == 1:
                one_word_search_count += 1

        response_length = _as_float(record.get("response_length"))
        if response_length is not None:
            response_lengths.append(response_length)
        reward = _as_float(record.get("reward"))
        if reward is not None:
            rewards.append(reward)
        valid_action_ratio = _as_float(record.get("valid_action_ratio"))
        if valid_action_ratio is not None:
            valid_action_ratios.append(valid_action_ratio)
        invalid_action_stat = _as_float(record.get("invalid_action_stats"))
        if invalid_action_stat is not None:
            invalid_action_counts.append(invalid_action_stat)
        search_counts.append(float(len(parsed_searches)))

    total = len(rows)
    summary: Dict[str, Any] = {
        "total_records": total,
        "reward_mean": _safe_mean(rewards),
        "response_length_mean": _safe_mean(response_lengths),
        "valid_action_ratio_mean": _safe_mean(valid_action_ratios),
        "parsed_search_count_mean": _safe_mean(search_counts),
        "valid_search_stats_mean": _safe_mean(valid_search_counts),
        "invalid_action_stats_mean": _safe_mean(invalid_action_counts),
        "invalid_feedback_rollout_count": feedback_rollout_count,
        "invalid_feedback_rollout_rate": feedback_rollout_count / max(total, 1),
        "feedback_action_example_count": feedback_action_example_count,
        "feedback_turn_overlap_count": feedback_turn_overlap_count,
        "stored_search_mismatch_count": metadata_search_mismatch,
        "stored_search_mismatch_rate": metadata_search_mismatch / max(total, 1),
        "valid_search_mismatch_count": valid_search_mismatch,
        "valid_search_mismatch_rate": valid_search_mismatch / max(total, 1),
        "empty_search_count": empty_search_count,
        "one_word_search_count": one_word_search_count,
        "top_searches": search_counter.most_common(topk),
        "top_feedback_action_examples": feedback_action_counter.most_common(topk),
        "examples": examples,
    }

    warnings: List[str] = []
    if feedback_turn_overlap_count > 0:
        warnings.append("parsed turns overlap invalid-action feedback")
    if valid_search_mismatch > 0:
        warnings.append("parsed search count differs from rollout valid_search_stats")
    if metadata_search_mismatch > 0:
        warnings.append("stored searches differ from current parser output")
    if search_counter.get("and", 0) > max(5, total * 0.02):
        warnings.append("query 'and' appears unusually often")
    summary["warnings"] = warnings
    summary["ok"] = not warnings
    return summary
