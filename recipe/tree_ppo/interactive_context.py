"""Bounded per-turn actor forwards; complete episode records for tree targets."""

import torch

CONTEXT_KEYS = ("actor_turn_prompts", "actor_turn_spans")


class ShortContextRolloutMixin:
    def _run_llm_loop_from_state(self, *args, **kwargs):
        right = kwargs["original_right_side"]
        if CONTEXT_KEYS[0] not in right:
            n = right["responses"].shape[0]
            right[CONTEXT_KEYS[0]] = torch.zeros(
                (n, self.config.max_turns, self.config.max_start_length),
                dtype=torch.long,
            )
            right[CONTEXT_KEYS[1]] = torch.zeros(
                (n, self.config.max_turns, 3), dtype=torch.long
            )
        return super()._run_llm_loop_from_state(*args, **kwargs)

    def _update_rolling_state(self, rollings, cur_responses, next_obs_ids):
        from verl import DataProto

        self._sampled_prompt_ids = rollings.batch["input_ids"].clone()
        self._sampled_prompt_mask = rollings.batch["attention_mask"].clone()
        ids = self._tokenize_agent_prompts(self.agent.prompts())
        mask = self.tensor_fn.create_attention_mask(ids)
        result = DataProto.from_dict(
            {
                "input_ids": ids,
                "attention_mask": mask,
                "position_ids": self.tensor_fn.create_position_ids(mask),
            }
        )
        result.meta_info.update(rollings.meta_info)
        return result

    def _process_next_obs(self, next_obs):
        # Delimit turns without duplicating full prompts in the episode record.
        return self._batch_tokenize(["\n<obs></obs>\n" if x else "" for x in next_obs])

    def _update_right_side(self, right_side, cur_responses, next_obs_ids=None):
        from recipe.tree_ppo.tree_rollout import LLMGenerationManager

        prompts = right_side[CONTEXT_KEYS[0]].clone()
        spans = right_side[CONTEXT_KEYS[1]].clone()
        starts = self.tensor_fn.create_attention_mask(right_side["responses"]).sum(1)
        lengths = self.tensor_fn.create_attention_mask(cur_responses).sum(1)
        for row in range(len(prompts)):
            length = int(lengths[row])
            if not length:
                continue
            turn = int((spans[row, :, 1] > 0).sum())
            if turn >= prompts.shape[1]:
                raise RuntimeError("More actor turns than max_turns")
            p = self._sampled_prompt_ids[row][self._sampled_prompt_mask[row].bool()]
            prompts[row, turn, : len(p)] = p.cpu()
            spans[row, turn] = torch.tensor([int(starts[row]), length, len(p)])
        required = starts + lengths
        if next_obs_ids is not None:
            required += self.tensor_fn.create_attention_mask(next_obs_ids).sum(1)
        if int(required.max()) > self.config.max_prompt_length:
            raise RuntimeError(
                "Episode record capacity exceeded; actor contexts are independent"
            )
        out = LLMGenerationManager._update_right_side(
            self, right_side, cur_responses, next_obs_ids
        )
        out[CONTEXT_KEYS[0]], out[CONTEXT_KEYS[1]] = prompts, spans
        return out


def turn_forward(
    micro_batch,
    forward,
    temperature,
    calculate_entropy=False,
    chunk_size=2,
    max_tokens=0,
):
    """Batch independent turns, then scatter once into the original episode loss.

    Read span metadata from CUDA once, not once per scalar. Every rank executes
    the same number of forwards; empty chunks keep a zero gradient dependency.
    """
    if chunk_size < 1 or max_tokens < 0:
        raise ValueError("Invalid turn chunk/token limit")
    prompts, spans = (micro_batch[k] for k in CONTEXT_KEYS)
    responses = micro_batch["responses"]
    device = responses.device
    metadata = spans.detach().cpu().tolist()
    entries = [
        (r, t, *span)
        for r, turns in enumerate(metadata)
        for t, span in enumerate(turns)
        if span[1] > 0
    ]
    chunks, selected = [], []
    pwidth = rwidth = 0
    for entry in entries:
        _, _, start, length, plen = entry
        if (
            start < 0
            or start + length > responses.shape[1]
            or not 0 < plen <= prompts.shape[2]
        ):
            raise ValueError("Invalid actor turn span")
        npw, nrw = max(pwidth, plen), max(rwidth, length)
        if selected and (
            len(selected) >= chunk_size
            or (max_tokens and (len(selected) + 1) * (npw + nrw) > max_tokens)
        ):
            chunks.append(selected)
            selected, pwidth, rwidth = [], 0, 0
        selected.append(entry)
        pwidth, rwidth = max(pwidth, plen), max(rwidth, length)
    if selected:
        chunks.append(selected)
    count = torch.tensor(max(1, len(chunks)), device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
    destinations, logs, entropies = [], [], []
    log_zero = responses.new_zeros((), dtype=torch.float32)
    entropy_zero = log_zero
    for chunk in range(int(count)):
        selected = chunks[chunk] if chunk < len(chunks) else []
        pwidth = max([e[4] for e in selected] or [1])
        rwidth = max([e[3] for e in selected] or [1])
        if selected:
            meta = torch.tensor(selected, device=device)
            rows, turns, starts, lengths, plens = meta.unbind(1)
            pc = torch.arange(pwidth, device=device)[None, :] - (
                pwidth - plens[:, None]
            )
            rc = torch.arange(rwidth, device=device)[None, :]
            pmask, rmask = pc >= 0, rc < lengths[:, None]
            prompt_ids = prompts[rows[:, None], turns[:, None], pc.clamp_min(0)]
            response_ids = responses[
                rows[:, None], (starts[:, None] + rc).clamp_max(responses.shape[1] - 1)
            ]
            ids = torch.cat(
                [
                    prompt_ids.masked_fill(~pmask, 0),
                    response_ids.masked_fill(~rmask, 0),
                ],
                1,
            )
            mask = torch.cat([pmask, rmask], 1).long()
        else:
            ids = torch.zeros((1, 2), device=device, dtype=torch.long)
            mask = torch.ones_like(ids)
        row = {
            "input_ids": ids,
            "attention_mask": mask,
            "position_ids": (mask.cumsum(-1) - 1).clamp_min(0) * mask,
            "responses": ids[:, pwidth:],
        }
        ent, log = forward(
            row, temperature=temperature, calculate_entropy=calculate_entropy
        )
        log_zero = log_zero + log.sum() * 0
        if ent is not None:
            entropy_zero = entropy_zero + ent.sum() * 0
        if selected:
            destinations.append(
                (rows[:, None] * responses.shape[1] + starts[:, None] + rc)[rmask]
            )
            logs.append(log[rmask])
            if ent is not None:
                entropies.append(ent[rmask])
    all_log = (
        torch.zeros(responses.numel(), device=device, dtype=torch.float32) + log_zero
    )
    all_entropy = torch.zeros_like(all_log) + entropy_zero
    if destinations:
        index = torch.cat(destinations)
        all_log = all_log.index_copy(0, index, torch.cat(logs).float())
        if entropies:
            all_entropy = all_entropy.index_copy(0, index, torch.cat(entropies).float())
    return all_entropy.reshape_as(responses), all_log.reshape_as(responses)
