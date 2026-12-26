"""HTTP client for the WebShop env server (used from the searchrl/trainer env).

Mirrors the :class:`WebShopEnvPool` interface (``n``, ``final_rewards``,
``reset(sessions)``, ``step(actions, active_mask)``) so the generation manager can
use a local pool or this remote client interchangeably. Talks to
``environment/webshop/server.py`` running in the webshop env.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional

import requests

from ..base import EnvStep


class WebShopEnvClient:
    def __init__(self, url: str = "http://127.0.0.1:8008", *, timeout: float = 120.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.n = 0
        self.final_rewards: List[float] = []
        self.tasks: List[str] = []
        self.raw_observations: List[str] = []
        self.available_actions: List[dict] = []
        self.histories: List[List[dict]] = []
        self._done: List[bool] = []

    def _post(
        self, path: str, payload: dict, *, max_retries: int = 5, backoff: float = 1.5
    ) -> dict:
        last = None
        for attempt in range(max_retries):
            try:
                r = requests.post(
                    f"{self.url}{path}", json=payload, timeout=self.timeout
                )
                r.raise_for_status()
                return r.json()
            except (requests.exceptions.RequestException, ValueError) as e:
                last = e
                time.sleep(backoff * (2**attempt))
        raise RuntimeError(
            f"webshop server {self.url}{path} failed after {max_retries} tries: {last}"
        )

    def reset(self, sessions: List[Any]) -> List[str]:
        if not sessions:
            raise ValueError("WebShop reset requires at least one session")
        self.n = len(sessions)
        self.final_rewards = [0.0] * self.n
        out = self._post("/reset", {"sessions": list(sessions)})
        self.tasks = [str(value) for value in out.get("tasks", [""] * self.n)]
        self.raw_observations = [
            str(value) for value in out.get("raw_observations", out["observations"])
        ]
        self.available_actions = [
            dict(value)
            for value in out.get("available_actions", [{} for _ in range(self.n)])
        ]
        self.histories = [[] for _ in range(self.n)]
        self._done = [False] * self.n
        return out["observations"]

    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        if len(actions) != self.n:
            raise ValueError(f"expected {self.n} WebShop actions, got {len(actions)}")
        mask = list(active_mask) if active_mask is not None else [1] * self.n
        if len(mask) != self.n:
            raise ValueError(f"expected active_mask length {self.n}, got {len(mask)}")
        previous_observations = list(self.raw_observations)
        # /step mutates browser state and is not idempotent. Retrying after a
        # response timeout could execute one actor action twice and corrupt the
        # trajectory/tree state, so fail fast; /reset remains safely retryable.
        out = self._post(
            "/step", {"actions": list(actions), "active_mask": mask}, max_retries=1
        )
        self.final_rewards = [float(x) for x in out["final_rewards"]]
        commands = out.get("actions", list(actions))
        for i in range(self.n):
            if mask[i] and not self._done[i]:
                self.histories[i].append(
                    {
                        "observation": previous_observations[i],
                        "action": str(commands[i]),
                    }
                )
        self.raw_observations = [
            str(value) for value in out.get("raw_observations", out["observations"])
        ]
        self.available_actions = [
            dict(value)
            for value in out.get("available_actions", [{} for _ in range(self.n)])
        ]
        self._done = [bool(old or new) for old, new in zip(self._done, out["dones"])]
        return EnvStep(
            observations=out["observations"],
            dones=out["dones"],
            valid_actions=out["valid_actions"],
            rewards=out["rewards"],
            infos=[
                {
                    "action": str(commands[i]),
                    "raw_observation": self.raw_observations[i],
                    "available_actions": self.available_actions[i],
                }
                for i in range(self.n)
            ],
        )


__all__ = ["WebShopEnvClient"]
