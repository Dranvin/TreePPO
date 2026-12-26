"""Stateful formatter for the TreePPO_multi WebShop agent interaction."""

from __future__ import annotations

from typing import List

from environment.prompts.webshop import build_agent_prompt


class WebShopAgentController:
    def __init__(self, *, history_length: int = 2, max_prompt_chars: int = 13000):
        self.history_length = int(history_length)
        self.max_prompt_chars = int(max_prompt_chars)
        self.tasks: List[str] = []
        self.observations: List[str] = []
        self.available_actions: List[dict] = []
        self.histories: List[list] = []

    def sync(self, client) -> None:
        self.tasks = list(client.tasks)
        self.observations = list(client.raw_observations)
        self.available_actions = list(client.available_actions)
        self.histories = [list(records) for records in client.histories]

    def prompts(self) -> List[str]:
        return [
            build_agent_prompt(
                self.tasks[i],
                self.observations[i],
                self.available_actions[i],
                self.histories[i],
                history_length=self.history_length,
                max_chars=self.max_prompt_chars,
            )
            for i in range(len(self.tasks))
        ]


__all__ = ["WebShopAgentController"]
