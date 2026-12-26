"""Shared WebShop adapters for the four training recipes.

The training process and the WebShop runtime intentionally live in different
Python environments.  These adapters talk to ``environment.webshop.server``
over HTTP and translate its episode reward into the contracts expected by the
chain PPO/GRPO and Tree-GRPO trainers.

Tree-GRPO needs one extra operation that retrieval QA does not: a text prefix is
not a complete environment state.  Before expanding a tree node we reset its
WebShop session and replay the actor actions in that node's prefix.  WebShop is
deterministic for a fixed session/action sequence, so this reconstructs the
browser state without copying the heavy environment into the trainer process.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch

from environment.webshop.client import WebShopEnvClient
from environment.webshop.agent import WebShopAgentController
from environment.prompts.webshop import clip_actor_turn, project_action
from environment.webshop.replay import (
    extract_webshop_session,
    replay_webshop_trajectories,
    sessions_from_proto,
    webshop_actions,
)
from recipe.tree_ppo.tree_rollout import WebShopGenerationManager


class ChainWebShopGenerationManager(WebShopGenerationManager):
    """Drop-in replacement for Search-R1's chain generation manager.

    The stock PPO/GRPO trainer only passes the generation batch to the manager;
    session ids are retained in its non-tensor fields.  This adapter resets the
    remote env automatically and attaches ``env_reward`` to the generated
    ``DataProto`` so the reward manager survives the trainer's subsequent union.
    """

    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config,
        is_validation=False,
        *,
        env_url=None,
        history_length=None,
        max_prompt_chars=None,
    ):
        url = (
            env_url
            or getattr(config, "webshop_env_url", None)
            or "http://127.0.0.1:8008"
        )
        super().__init__(
            tokenizer=tokenizer,
            actor_rollout_wg=actor_rollout_wg,
            config=config,
            is_validation=is_validation,
            env_url=str(url),
            history_length=history_length,
            max_prompt_chars=max_prompt_chars,
        )


class WebShopRewardManager:
    """Place the remote environment's terminal score on the last response token."""

    def __init__(self, tokenizer, num_examine=0, *, tuple_result=False):
        self.tokenizer = tokenizer
        self.num_examine = int(num_examine)
        self.tuple_result = bool(tuple_result)

    def __call__(self, data):
        if "rm_scores" in data.batch:
            tensor = data.batch["rm_scores"]
            return (tensor.sum(-1).tolist(), tensor) if self.tuple_result else tensor

        rewards = data.non_tensor_batch.get("env_reward")
        if rewards is None:
            raise KeyError(
                "WebShop reward missing: generation output did not provide env_reward"
            )
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        scores: List[float] = []
        prompt_len = data.batch["prompts"].shape[-1]
        for i, reward in enumerate(rewards):
            valid_len = int(data.batch["attention_mask"][i, prompt_len:].sum().item())
            score = float(reward)
            scores.append(score)
            if valid_len > 0:
                reward_tensor[i, valid_len - 1] = score
        return (scores, reward_tensor) if self.tuple_result else reward_tensor


class ReplayWebShopRewardManager(WebShopRewardManager):
    """Tree-GRPO reward manager that reconstructs and scores selected leaves."""

    def __init__(self, tokenizer, num_examine=0, *, env_url="http://127.0.0.1:8008"):
        super().__init__(tokenizer, num_examine, tuple_result=True)
        self.client = WebShopEnvClient(str(env_url))

    def __call__(self, data):
        if "env_reward" not in data.non_tensor_batch:
            prompt_len = data.batch["prompts"].shape[-1]
            trajectories: List[List[str]] = []
            for i in range(len(data)):
                valid_len = int(
                    data.batch["attention_mask"][i, prompt_len:].sum().item()
                )
                response_ids = data.batch["responses"][i, :valid_len]
                response = self.tokenizer.decode(response_ids, skip_special_tokens=True)
                trajectories.append(webshop_actions(response))
            scores = replay_webshop_trajectories(
                self.client, sessions_from_proto(data), trajectories
            )
            data.non_tensor_batch["env_reward"] = np.asarray(scores, dtype=object)
        return super().__call__(data)
