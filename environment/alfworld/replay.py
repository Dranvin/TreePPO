"""ALFWorld parquet metadata, action extraction, and deterministic replay."""

from __future__ import annotations

import re
from typing import Any, List, Sequence


ACTION_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
OBS_RE = re.compile(r"<obs>.*?</obs>", re.IGNORECASE | re.DOTALL)


def _native_dict(value: Any) -> dict:
    if hasattr(value, "item") and not isinstance(value, dict):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if not isinstance(value, dict):
        raise TypeError(f"ALFWorld reward_model must be a dict, got {type(value)!r}")
    return value


def extract_alfworld_game(reward_model: Any) -> tuple[str, str]:
    reward_model = _native_dict(reward_model)
    truth = _native_dict(reward_model.get("ground_truth", reward_model))
    if not truth.get("game"):
        raise KeyError("ALFWorld reward_model.ground_truth.game is required")
    return str(truth["game"]), str(truth.get("task", ""))


def games_from_proto(data) -> tuple[List[str], List[str]]:
    values = data.non_tensor_batch.get("reward_model")
    if values is None:
        raise KeyError("ALFWorld generation batch is missing reward_model")
    pairs = [extract_alfworld_game(value) for value in values]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def alfworld_actions(response: str) -> List[str]:
    # One executed command per actor turn, even if its response has extra tags.
    commands = []
    for turn in OBS_RE.split(str(response)):
        block = ACTION_RE.search(turn)
        if block is not None:
            commands.append(block.group(1).strip().lower())
    return commands


def replay_alfworld_trajectories(
    client,
    games: Sequence[str],
    tasks: Sequence[str],
    trajectories: Sequence[Sequence[str]],
):
    if not (len(games) == len(tasks) == len(trajectories)):
        raise ValueError("ALFWorld replay inputs must be batch aligned")
    client.reset(list(games), list(tasks))
    max_depth = max((len(path) for path in trajectories), default=0)
    done = [False] * len(games)
    for depth in range(max_depth):
        mask = [
            int(not done[i] and depth < len(trajectories[i])) for i in range(len(games))
        ]
        actions = [trajectories[i][depth] if mask[i] else "" for i in range(len(games))]
        result = client.step(actions, active_mask=mask)
        done = [bool(a or b) for a, b in zip(done, result.dones)]
    return list(client.final_rewards)


__all__ = [
    "alfworld_actions",
    "extract_alfworld_game",
    "games_from_proto",
    "replay_alfworld_trajectories",
]
