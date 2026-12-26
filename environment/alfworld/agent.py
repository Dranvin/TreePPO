"""Bounded-history ALFWorld prompt controller."""

from __future__ import annotations

from environment.prompts.alfworld import build_agent_prompt


class AlfWorldAgentController:
    def __init__(self, history_length: int = 2, max_prompt_chars: int = 0):
        self.history_length = int(history_length)
        self.max_prompt_chars = int(max_prompt_chars)
        self.pool = None

    def sync(self, pool) -> None:
        self.pool = pool

    def prompts(self):
        if self.pool is None:
            raise RuntimeError("sync an ALFWorld pool before requesting prompts")
        return [
            build_agent_prompt(
                self.pool.tasks[i],
                self.pool.raw_observations[i],
                self.pool.available_actions[i],
                self.pool.histories[i],
                history_length=self.history_length,
                max_prompt_chars=self.max_prompt_chars,
            )
            for i in range(self.pool.n)
        ]


__all__ = ["AlfWorldAgentController"]
