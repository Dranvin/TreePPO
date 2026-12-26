"""ALFWorld rollout/replay adapters for the turn-level PPO trainer."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch

from environment.alfworld.agent import AlfWorldAgentController
from environment.alfworld.client import AlfWorldEnvClient
from environment.alfworld.replay import (
    alfworld_actions,
    games_from_proto,
    replay_alfworld_trajectories,
)
from environment.prompts.alfworld import clip_actor_turn, project_action
from recipe.tree_ppo.tree_rollout import WebShopGenerationManager
from recipe.webshop_support import WebShopRewardManager


from recipe.tree_ppo.interactive_context import ShortContextRolloutMixin


class AlfWorldGenerationManager(ShortContextRolloutMixin, WebShopGenerationManager):
    """Stateful ALFWorld specialization of the shared interactive loop.

    This supports chain rollout and the legacy Tree-PPO prefix continuation
    path. Canonical exact 2+4 uses a Search-R1 token parser and is intentionally
    rejected by the launcher until its exact forest codec is task-generic.
    """

    strict_environment_horizon = True
    require_valid_replay_prefix = True

    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config,
        is_validation=False,
        *,
        env_url="http://127.0.0.1:8009",
        history_length=None,
        max_prompt_chars=None,
    ):
        if getattr(config, "max_invalid_actions", 0) != 0:
            raise ValueError("Aligned ALFWorld requires invalid_action_stop_count=0")
        super().__init__(
            tokenizer,
            actor_rollout_wg,
            config,
            is_validation=is_validation,
            env_url=env_url,
            history_length=history_length,
            max_prompt_chars=max_prompt_chars,
        )
        self._pool = None
        self.games: List[str] = []
        self.tasks: List[str] = []
        self.agent = AlfWorldAgentController(
            history_length=int(
                history_length
                if history_length is not None
                else getattr(config, "alfworld_history_length", 2)
            ),
            max_prompt_chars=int(
                max_prompt_chars
                if max_prompt_chars is not None
                else getattr(config, "alfworld_max_prompt_chars", 0)
            ),
        )

    def _tokenize_agent_prompts(self, prompts):
        rendered = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        encoded = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        rows = [
            torch.as_tensor(row[-self.config.max_start_length :], dtype=torch.long)
            for row in encoded
        ]
        ids = torch.full(
            (len(rows), max(map(len, rows))),
            self.tokenizer.pad_token_id,
            dtype=torch.long,
        )
        for i, row in enumerate(rows):
            ids[i, -len(row) :] = row
        return ids

    def _generate_with_gpu_padding(self, active_batch):
        if self.is_validation:
            # Explicit metadata survives GPU padding; consumed by the vLLM adapter.
            active_batch.meta_info["alfworld_eval_sampling"] = {
                "temperature": 0.4,
                "top_p": 1.0,
                "top_k": -1,
                "n": 1,
            }
        return super()._generate_with_gpu_padding(active_batch)

    def reset_envs(self, games: List[str], tasks: List[str]) -> None:
        if self._pool is None:
            self._pool = AlfWorldEnvClient(self._env_url)
        self.games = [str(value) for value in games]
        self.tasks = [str(value) for value in tasks]
        self._pool.reset(self.games, self.tasks)
        self.agent.sync(self._pool)
        self.env_rewards = [0.0] * len(games)

    def run_llm_loop(self, gen_batch, initial_input_ids, *args, **kwargs):
        games, tasks = games_from_proto(gen_batch)
        self.reset_envs(games, tasks)
        initial_input_ids = self._install_initial_agent_prompts(gen_batch)
        # Skip WebShopGenerationManager.run_llm_loop, which would reset sessions.
        from recipe.tree_ppo.tree_rollout import LLMGenerationManager

        output = LLMGenerationManager.run_llm_loop(
            self, gen_batch, initial_input_ids, *args, **kwargs
        )
        return self._attach_env_rewards(output, gen_batch)

    def _restore_prefix_envs(self, prefix_states: List[Dict[str, Any]]) -> None:
        if not self.games:
            raise RuntimeError("ALFWorld prefix restore requires a round-1 reset")
        branch_games, branch_tasks, trajectories = [], [], []
        for state in prefix_states:
            source = int(state.get("source_index", -1))
            if source < 0 or source >= len(self.games):
                raise IndexError(f"invalid ALFWorld prefix source_index={source}")
            branch_games.append(self.games[source])
            branch_tasks.append(self.tasks[source])
            ids = state["right_side"]["responses"].reshape(-1)
            response = self.tokenizer.decode(ids, skip_special_tokens=True)
            trajectories.append(alfworld_actions(response))
        self.games, self.tasks = branch_games, branch_tasks
        self.env_rewards = replay_alfworld_trajectories(
            self._pool, branch_games, branch_tasks, trajectories
        )
        self.agent.sync(self._pool)

    def _postprocess_responses(self, responses):
        strings = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
        clipped = [clip_actor_turn(value) for value in strings]
        return self._batch_tokenize(clipped), clipped

    def postprocess_predictions(self, predictions):
        actions, contents = [], []
        for prediction in predictions:
            command, valid = project_action(str(prediction))
            actions.append("action" if valid else None)
            contents.append(command if valid else "")
        return actions, contents

    def execute_predictions(
        self, predictions, pad_token, active_mask=None, do_search=True
    ):
        if self._pool is None:
            raise RuntimeError("call reset_envs before ALFWorld generation")
        mask = [int(bool(value)) for value in active_mask]
        projected = [
            project_action(value, self._pool.available_actions[i])
            for i, value in enumerate(predictions)
        ]
        commands = [item[0] for item in projected]
        format_valid = [item[1] for item in projected]
        result = self._pool.step(commands, active_mask=mask)
        self.agent.sync(self._pool)
        for i in range(len(predictions)):
            if mask[i] and result.dones[i]:
                self.env_rewards[i] = float(self._pool.final_rewards[i])
        valid = [
            int(
                bool(mask[i])
                and bool(format_valid[i])
                and bool(result.valid_actions[i])
            )
            for i in range(len(predictions))
        ]
        advanced = [
            int(bool(valid[i]) and not bool(result.dones[i]))
            for i in range(len(predictions))
        ]
        from environment.alfworld.manager import wrap_obs

        prompts = self.agent.prompts()
        observations = [
            wrap_obs(prompts[i]) if mask[i] and not result.dones[i] else ""
            for i in range(len(prompts))
        ]
        return observations, result.dones, valid, advanced


class ChainAlfWorldGenerationManager(AlfWorldGenerationManager):
    pass


class AlfWorldRewardManager(WebShopRewardManager):
    """Binary terminal environment success on the last response token."""


__all__ = [
    "AlfWorldGenerationManager",
    "AlfWorldRewardManager",
    "ChainAlfWorldGenerationManager",
]
