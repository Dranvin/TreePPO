"""Environment-manager abstraction for Tree-PPO tasks.

Inspired by verl-agent's ``agent_system/environments`` layer: one self-contained
manager per task, behind a small common interface. A manager's job is to turn an
*agent action* (a string the actor emitted) into the next *observation* the actor
sees, plus done/reward bookkeeping.

Tree-PPO's actor speaks in tagged actions. For the search task an action is
``<search>query</search>`` or ``<answer>…</answer>``; the environment "step" is
"run the retriever and return ``<information>…</information>``". For WebShop an
action is ``search[query]`` / ``click[value]`` and the step is
``WebAgentTextEnv.step``. Both collapse onto the same ``step`` seam below — the
seam that already lives in ``LLMGenerationManager.execute_predictions``.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EnvStep:
    """Result of stepping a batch of agent actions through the environment.

    All lists are batch-aligned (one entry per trajectory in the batch).

    - ``observations``: the text appended to each trajectory before the next
      actor turn (e.g. ``<information>…</information>`` for search, the rendered
      page for WebShop). Empty string when the trajectory is done / produced no
      observation.
    - ``dones``: 1/True when the trajectory has terminated this step.
    - ``valid_actions``: 1/True when the parsed action was a well-formed action
      for this environment (used for invalid-action feedback / masking).
    - ``rewards``: per-trajectory scalar reward, or ``None`` when reward is paid
      out elsewhere (search rewards are computed by the RewardManager on the
      final ``<answer>`` rather than here).
    - ``infos``: free-form per-trajectory metadata (e.g. ``is_search`` flags).
    """

    observations: List[str]
    dones: List[int]
    valid_actions: List[int]
    rewards: Optional[List[float]] = None
    infos: List[Dict[str, Any]] = field(default_factory=list)


class EnvironmentManagerBase(abc.ABC):
    """Common interface every task environment implements.

    Keep this intentionally small — it is the shared seam, not a full gym. The
    Search and WebShop both use this result contract, although the legacy search
    manager still exposes ``batch_search`` as its active compatibility seam.
    PPO-side concerns (advantage broadcast, critic-prefix format) are
    deliberately *not* part of this interface.
    """

    #: short registry name, e.g. ``"search"`` / ``"webshop"``.
    name: str = "base"

    @property
    def system_prompt(self) -> str:
        """System / instruction prompt describing the action space to the actor."""
        return ""

    @property
    def action_spec(self) -> Dict[str, Any]:
        """Machine-readable description of valid actions (tags / regexes)."""
        return {}

    @abc.abstractmethod
    def reset(self, batch_meta: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """Initialise the environment for a batch and return initial observations."""
        raise NotImplementedError

    @abc.abstractmethod
    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        """Advance every active trajectory by one action and return an ``EnvStep``."""
        raise NotImplementedError
