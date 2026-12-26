"""WebShop environment manager and shared vectorized pool.

Wraps upstream WebShop's ``WebAgentTextEnv`` (under
``environment/webshop/WebShop``) behind :class:`EnvironmentManagerBase`. It
imports cleanly without pulling WebShop's heavy, JVM/pyserini-backed
dependencies until :meth:`reset` is called.

The adapter and HTTP-backed training integration are shared by PPO, GRPO,
Tree-GRPO and Tree-PPO. See ``recipe/WEBSHOP.md`` for launch commands and the
current GPU-validation boundary.

Runtime requirements (see ``environment/webshop/setup/README.md``):
  * the ``webshop`` conda env (Python 3.8.13),
  * ``JAVA_HOME`` exported (pyserini/Lucene needs a JVM),
  * product data + pyserini index downloaded (``setup/02_download_data.sh``).
"""

from __future__ import annotations

import os
import re
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..base import EnvironmentManagerBase, EnvStep
from ..prompts import webshop as webshop_prompts
from ..registry import register_env

# Upstream checkout lives next to this file.
WEBSHOP_ROOT = Path(__file__).resolve().parent / "WebShop"

_ACTION_RE = re.compile(r"\b(search|click)\[(.*?)\]", re.IGNORECASE | re.DOTALL)


@register_env("webshop")
class WebShopEnvironmentManager(EnvironmentManagerBase):
    """Single-session adapter over ``WebAgentTextEnv``."""

    def __init__(
        self,
        observation_mode: str = "text",
        num_products: Optional[int] = None,
        **env_kwargs,
    ):
        self.observation_mode = observation_mode
        self.num_products = num_products
        self.env_kwargs = env_kwargs
        self._env = None  # constructed lazily in reset()

    @property
    def system_prompt(self) -> str:
        return webshop_prompts.SYSTEM_PROMPT

    @property
    def action_spec(self) -> Dict[str, Any]:
        return {
            "actions": ["search[query]", "click[value]"],
            "regex": _ACTION_RE.pattern,
        }

    def _make_env(self):
        """Lazily import + construct the JVM/pyserini-backed WebShop env."""
        if not WEBSHOP_ROOT.exists():
            raise FileNotFoundError(
                f"WebShop checkout not found at {WEBSHOP_ROOT}. "
                f"Run environment/webshop/setup/01_install_env.sh + 02_download_data.sh."
            )
        if "JAVA_HOME" not in os.environ:
            raise RuntimeError(
                "JAVA_HOME is not set; WebShop's pyserini/Lucene search needs a JVM. "
                "See environment/webshop/setup/README.md."
            )
        import sys

        if str(WEBSHOP_ROOT) not in sys.path:
            sys.path.insert(0, str(WEBSHOP_ROOT))
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433 (lazy by design)

        # Seed after dependency imports, exactly as in webshop_export_goals.py.
        random.seed(int(os.environ.get("WEBSHOP_SEED", "233")))
        kwargs = dict(self.env_kwargs)
        if self.num_products is not None:
            kwargs["num_products"] = self.num_products
        return WebAgentTextEnv(observation_mode=self.observation_mode, **kwargs)

    def reset(self, batch_meta: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """Reset to the goal named by ``batch_meta``.

        Each batch_meta entry carries the ``session`` index written by the data
        adapter (``reward_model.ground_truth.session`` -> extra_info.session);
        ``WebAgentTextEnv.reset(session=i)`` puts the agent on goals[i]. With no
        session, the env picks a goal itself (session=None). This single-env
        adapter resets to the first entry's session; ``WebShopEnvPool`` below
        fans out one browser state per session.
        """
        if self._env is None:
            self._env = self._make_env()
        session = None
        if batch_meta:
            session = batch_meta[0].get("session")
        obs = self._env.reset(session=session)
        if isinstance(obs, tuple):  # some gym versions return (obs, info)
            obs = obs[0]
        return [obs]

    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        if self._env is None:
            raise RuntimeError("call reset() before step()")
        observations, dones, valid_actions, rewards, infos = [], [], [], [], []
        for action in actions:
            parsed = _ACTION_RE.search(action or "")
            valid = parsed is not None
            command = parsed.group(0) if valid else (action or "")
            state, reward, done, info = self._env.step(command)
            observations.append(state)
            dones.append(int(bool(done)))
            valid_actions.append(int(valid))
            rewards.append(float(reward))
            infos.append({"raw_info": info, "action": command})
        return EnvStep(
            observations=observations,
            dones=dones,
            valid_actions=valid_actions,
            rewards=rewards,
            infos=infos,
        )


# Observation wrapper — MUST match WEBSHOP_OBS_RE in
# recipe.tree_ppo.parsing so the parser can exclude env pages.
def wrap_obs(page: str) -> str:
    return f"\n<obs>{str(page).strip()}</obs>\n"


class WebShopEnvPool:
    """A batch of WebShop envs sharing one product server (vectorized rollout).

    Building a ``WebAgentTextEnv`` loads the whole catalog, so one-per-sample is
    prohibitive. ``WebAgentTextEnv(server=shared)`` reuses an already-loaded
    server with an independent browser/session, so N envs cost one catalog load
    (validated: 1 load ~0.5s, +N envs ~instant). This pool drives a PPO batch:
    ``reset(sessions)`` puts each row on its goal, ``step(actions, active_mask)``
    advances active rows, and the env's Buy-Now reward is recorded per row as the
    trajectory's ``env_reward`` (read later by WebShopEnvRewardManager).
    """

    def __init__(
        self,
        n: int,
        *,
        observation_mode: str = "text",
        num_products: Optional[int] = None,
        **env_kwargs,
    ):
        self.n = int(n)
        self.observation_mode = observation_mode
        self.num_products = num_products
        self.env_kwargs = env_kwargs
        self._envs: Optional[list] = None
        self.final_rewards = [0.0] * self.n
        self._done = [False] * self.n
        self.tasks: List[str] = []
        self.raw_observations: List[str] = []
        self.available_actions: List[Dict[str, Any]] = []

    def _build(self):
        mgr = WebShopEnvironmentManager(
            observation_mode=self.observation_mode,
            num_products=self.num_products,
            **self.env_kwargs,
        )
        base = mgr._make_env()  # loads the catalog once
        import sys

        sys.path.insert(0, str(WEBSHOP_ROOT))
        from web_agent_site.envs import WebAgentTextEnv

        envs = [base] + [
            WebAgentTextEnv(observation_mode=self.observation_mode, server=base.server)
            for _ in range(self.n - 1)
        ]
        return envs

    def resize(self, n: int) -> None:
        """Resize active browser slots while retaining the loaded product server."""
        n = int(n)
        if n <= 0:
            raise ValueError(f"WebShop pool size must be positive, got {n}")
        if self._envs is None:
            self.n = n
            return
        if len(self._envs) < n:
            import sys

            if str(WEBSHOP_ROOT) not in sys.path:
                sys.path.insert(0, str(WEBSHOP_ROOT))
            from web_agent_site.envs import WebAgentTextEnv

            shared_server = self._envs[0].server
            self._envs.extend(
                WebAgentTextEnv(
                    observation_mode=self.observation_mode, server=shared_server
                )
                for _ in range(n - len(self._envs))
            )
        self.n = n

    def reset(self, sessions: List[Any]) -> List[str]:
        self.resize(len(sessions))
        if self._envs is None:
            self._envs = self._build()
        self.final_rewards = [0.0] * self.n
        self._done = [False] * self.n
        obs = []
        for env, sess in zip(self._envs[: self.n], sessions):
            o = env.reset(session=sess)
            obs.append(o[0] if isinstance(o, tuple) else o)
        self.tasks = [
            str(getattr(env, "instruction_text", "")) for env in self._envs[: self.n]
        ]
        self.raw_observations = [str(value) for value in obs]
        self.available_actions = [
            dict(env.get_available_actions()) for env in self._envs[: self.n]
        ]
        return obs

    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        if self._envs is None:
            raise RuntimeError("call reset() before step()")
        if len(actions) != self.n:
            raise ValueError(f"expected {self.n} WebShop actions, got {len(actions)}")
        active_mask = active_mask if active_mask is not None else [1] * self.n
        if len(active_mask) != self.n:
            raise ValueError(
                f"expected active_mask length {self.n}, got {len(active_mask)}"
            )
        observations, dones, valid_actions, rewards, infos = [], [], [], [], []
        for i in range(self.n):
            if not active_mask[i] or self._done[i]:
                observations.append("")
                dones.append(1)
                valid_actions.append(0)
                rewards.append(self.final_rewards[i])
                infos.append({"skipped": True})
                continue
            parsed = _ACTION_RE.search(actions[i] or "")
            valid = parsed is not None
            command = parsed.group(0) if valid else (actions[i] or "")
            try:
                state, reward, done, info = self._envs[i].step(command)
            except Exception as e:
                # the untrained actor can emit degenerate sequences that crash the
                # WebShop env (e.g. click[Buy Now] with no product selected ->
                # KeyError on session asin). Treat as a terminal, zero-reward step
                # instead of killing the whole batch.
                state, reward, done, info = (
                    f"[env error: {type(e).__name__}]",
                    0.0,
                    True,
                    {"error": str(e)},
                )
                valid = False
            if done:
                self._done[i] = True
                self.final_rewards[i] = float(reward)
            observations.append(wrap_obs(state))
            self.raw_observations[i] = str(state)
            self.available_actions[i] = (
                dict(self._envs[i].get_available_actions()) if not done else {}
            )
            dones.append(int(bool(done)))
            valid_actions.append(int(valid))
            rewards.append(float(reward))
            infos.append(
                {
                    "raw_info": info,
                    "action": command,
                    "raw_observation": self.raw_observations[i],
                    "available_actions": self.available_actions[i],
                }
            )
        return EnvStep(
            observations=observations,
            dones=dones,
            valid_actions=valid_actions,
            rewards=rewards,
            infos=infos,
        )


__all__ = [
    "WebShopEnvironmentManager",
    "WebShopEnvPool",
    "wrap_obs",
    "webshop_prompts",
    "WEBSHOP_ROOT",
]
