"""HTTP client exposing the same interface as ``AlfWorldEnvPool``."""

from __future__ import annotations

import time
from typing import List, Optional

import requests

from ..base import EnvStep


class AlfWorldEnvClient:
    def __init__(self, url: str = "http://127.0.0.1:8009", *, timeout: float = 120.0):
        self.url = url.rstrip("/")
        self.timeout = float(timeout)
        self.n = 0
        self.final_rewards: List[float] = []
        self.tasks: List[str] = []
        self.raw_observations: List[str] = []
        self.available_actions: List[List[str]] = []
        self.histories: List[List[dict]] = []
        self._done: List[bool] = []

    def _post(self, path: str, payload: dict, *, retries: int = 3) -> dict:
        last = None
        for attempt in range(retries):
            try:
                response = requests.post(
                    f"{self.url}{path}", json=payload, timeout=self.timeout
                )
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as exc:
                last = exc
                if attempt + 1 < retries:
                    time.sleep(1.5 * (2**attempt))
        raise RuntimeError(f"alfworld server {self.url}{path} failed: {last}")

    def reset(self, games: List[str], tasks: Optional[List[str]] = None) -> List[str]:
        if not games:
            raise ValueError("ALFWorld reset requires at least one game")
        out = self._post("/reset", {"games": list(games), "tasks": list(tasks or [])})
        self.n = len(games)
        self.final_rewards = [0.0] * self.n
        self.tasks = [str(x) for x in out.get("tasks", [""] * self.n)]
        self.raw_observations = [
            str(x) for x in out.get("raw_observations", out["observations"])
        ]
        self.available_actions = [
            [str(v) for v in values]
            for values in out.get("available_actions", [[]] * self.n)
        ]
        self.histories = [[] for _ in range(self.n)]
        self._done = [False] * self.n
        return list(out["observations"])

    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        mask = list(active_mask or [1] * self.n)
        previous = list(self.raw_observations)
        # Stateful steps are deliberately not retried: executing twice corrupts replay.
        out = self._post(
            "/step", {"actions": list(actions), "active_mask": mask}, retries=1
        )
        self.final_rewards = [float(x) for x in out["final_rewards"]]
        commands = [str(x) for x in out.get("actions", actions)]
        for i in range(self.n):
            if mask[i] and not self._done[i]:
                self.histories[i].append(
                    {"observation": previous[i], "action": commands[i]}
                )
        self.raw_observations = [
            str(x) for x in out.get("raw_observations", out["observations"])
        ]
        self.available_actions = [
            [str(v) for v in values]
            for values in out.get("available_actions", [[]] * self.n)
        ]
        self._done = [bool(a or b) for a, b in zip(self._done, out["dones"])]
        return EnvStep(
            list(out["observations"]),
            list(out["dones"]),
            list(out["valid_actions"]),
            [float(x) for x in out["rewards"]],
            [{"action": commands[i]} for i in range(self.n)],
        )


__all__ = ["AlfWorldEnvClient"]
