"""Scalar APVT targets shared by training and CPU tests."""

from typing import Optional

import numpy as np


def blended_critic_target(
    *,
    rollout_return: float,
    node_value_sum: float,
    node_visit_count: int,
    owned_by_rollout: bool,
    current_weight: float,
    min_history_visits: int,
) -> Optional[float]:
    """Mix the rollout return with the mean of other visits to this node.

    Subtract the current return only if this rollout wrote to the node.
    Return None when the caller should fall back to the rollout return.
    """
    alpha = float(current_weight)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("current_weight must be finite and in [0, 1]")
    min_visits = int(min_history_visits)
    if min_visits < 1:
        raise ValueError("min_history_visits must be >= 1")
    count = int(node_visit_count)
    value_sum = float(node_value_sum)
    current = float(rollout_return)
    if owned_by_rollout:
        history_count = count - 1
        history_sum = value_sum - current
    else:
        history_count = count
        history_sum = value_sum
    if history_count < min_visits:
        return None
    history_mean = history_sum / float(history_count)
    if not np.isfinite(history_mean):
        return None
    return alpha * current + (1.0 - alpha) * history_mean
