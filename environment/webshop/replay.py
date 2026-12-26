"""Pure helpers for WebShop session extraction and deterministic state replay."""

from __future__ import annotations

import re
from typing import Any, List, Sequence


_ACTION_RE = re.compile(r"\b(?:search|click)\[(.*?)\]", re.IGNORECASE | re.DOTALL)
_ACTION_BLOCK_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_OBS_RE = re.compile(r"<obs>.*?</obs>", re.IGNORECASE | re.DOTALL)


def extract_webshop_session(reward_model: Any) -> int:
    if hasattr(reward_model, "item") and not isinstance(reward_model, dict):
        try:
            reward_model = reward_model.item()
        except (TypeError, ValueError):
            pass
    if not isinstance(reward_model, dict):
        raise TypeError(
            f"WebShop reward_model must be a dict, got {type(reward_model)!r}"
        )
    ground_truth = reward_model.get("ground_truth", reward_model)
    if hasattr(ground_truth, "item") and not isinstance(ground_truth, dict):
        try:
            ground_truth = ground_truth.item()
        except (TypeError, ValueError):
            pass
    if not isinstance(ground_truth, dict) or "session" not in ground_truth:
        raise KeyError("WebShop reward_model.ground_truth.session is required")
    return int(ground_truth["session"])


def sessions_from_proto(data) -> List[int]:
    reward_models = data.non_tensor_batch.get("reward_model")
    if reward_models is None:
        raise KeyError("WebShop rollout requires non_tensor_batch['reward_model']")
    return [extract_webshop_session(item) for item in reward_models]


def webshop_actions(text: str) -> List[str]:
    """Extract actor actions while excluding action-looking text inside pages."""
    actor_text = _OBS_RE.sub("", str(text or ""))
    blocks = _ACTION_BLOCK_RE.findall(actor_text)
    if blocks:
        actions = []
        for block in blocks:
            match = _ACTION_RE.search(block)
            if match:
                # TreePPO_multi's projection lowercases the command before the
                # live step; replay must rebuild identical memory text as well
                # as an equivalent browser state.
                actions.append(match.group(0).strip().lower())
        return actions
    # Backward compatibility for historical raw-action checkpoints/rollouts.
    return [match.group(0).strip() for match in _ACTION_RE.finditer(actor_text)]


def replay_webshop_trajectories(
    client, sessions: Sequence[int], trajectories: Sequence[Sequence[str]]
) -> List[float]:
    if len(sessions) != len(trajectories):
        raise ValueError(
            f"sessions/trajectories mismatch: {len(sessions)} != {len(trajectories)}"
        )
    client.reset(list(sessions))
    max_depth = max((len(actions) for actions in trajectories), default=0)
    for depth in range(max_depth):
        active = [int(depth < len(actions)) for actions in trajectories]
        step_actions = [
            actions[depth] if active[i] else ""
            for i, actions in enumerate(trajectories)
        ]
        client.step(step_actions, active_mask=active)
    return [float(value) for value in client.final_rewards]


__all__ = [
    "extract_webshop_session",
    "replay_webshop_trajectories",
    "sessions_from_proto",
    "webshop_actions",
]
