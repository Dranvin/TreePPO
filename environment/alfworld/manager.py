"""ALFWorld TextWorld adapter and vectorized pool.

Heavy TextWorld dependencies are imported only when an episode is reset. The
trainer normally accesses this pool through ``server.py``/``client.py`` so tree
branch replay remains isolated from Ray and vLLM.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..base import EnvironmentManagerBase, EnvStep
from ..prompts import alfworld as alfworld_prompts
from ..registry import register_env


def extract_task(observation: str, fallback: str = "") -> str:
    marker = "Your task is to:"
    text = str(observation)
    if marker in text:
        return text.split(marker, 1)[1].strip()
    return str(fallback).strip()


def wrap_obs(text: str) -> str:
    return f"\n<obs>{str(text).strip()}</obs>\n"


class _TextWorldGame:
    def __init__(self, games_root: Path, max_episode_steps: int):
        self.games_root = games_root
        self.max_episode_steps = int(max_episode_steps)
        self.env = None
        self.game_path: Optional[Path] = None

    def _resolve(self, game: str) -> Path:
        candidate = Path(str(game)).expanduser()
        path = candidate if candidate.is_absolute() else self.games_root / candidate
        path = path.resolve()
        root = self.games_root.resolve()
        if root not in path.parents and path != root:
            raise ValueError(f"ALFWorld game escapes data root: {game!r}")
        if not path.is_file():
            raise FileNotFoundError(f"ALFWorld game file not found: {path}")
        return path

    @staticmethod
    def _one(value):
        return (
            value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value
        )

    @classmethod
    def _info(cls, state, base=None) -> dict:
        info = {key: cls._one(value) for key, value in dict(base or {}).items()}
        state = cls._one(state)
        if isinstance(state, dict):
            for key in ("won", "admissible_commands", "extra.gamefile"):
                if key in state:
                    info[key] = cls._one(state[key])
        won = cls._one(info.get("won", 0))
        try:
            won = won.item()
        except AttributeError:
            pass
        info["success"] = bool(float(won or 0))
        return info

    @classmethod
    def _observation(cls, state) -> str:
        state = cls._one(state)
        if isinstance(state, dict):
            return str(state.get("feedback", state.get("observation", state)))
        return str(state)

    def _build(self, path: Path):
        import textworld
        import textworld.gym

        wrappers: list[Any] = []
        try:
            from alfworld.agents.utils.misc import Demangler

            class AlfredDemangler(textworld.core.Wrapper):
                def load(self, *args, **kwargs):
                    super().load(*args, **kwargs)
                    demangler = Demangler(game_infos=self._entity_infos, shuffle=False)
                    for value in self._entity_infos.values():
                        value.name = demangler.demangle_alfred_name(value.id)

            wrappers.append(AlfredDemangler())
        except Exception:
            pass
        request_infos = textworld.EnvInfos(won=True, admissible_commands=True)
        env_id = textworld.gym.register_games(
            [str(path)],
            request_infos,
            batch_size=1,
            asynchronous=False,
            max_episode_steps=self.max_episode_steps,
            wrappers=wrappers,
        )
        return textworld.gym.make(env_id)

    def reset(self, game: str) -> tuple[str, dict]:
        path = self._resolve(game)
        if self.env is None or path != self.game_path:
            if self.env is not None and hasattr(self.env, "close"):
                self.env.close()
            self.env = self._build(path)
            self.game_path = path
        output = self.env.reset()
        state, base = (
            output if isinstance(output, tuple) and len(output) == 2 else (output, {})
        )
        return self._observation(state), self._info(state, base)

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        output = self.env.step([action])
        if len(output) == 5:
            state, reward, terminated, truncated, base = output
            done = bool(self._one(terminated) or self._one(truncated))
        elif len(output) == 4:
            state, reward, done, base = output
            done = bool(self._one(done))
        else:
            state, reward, done = output
            base = {}
            done = bool(self._one(done))
        return (
            self._observation(state),
            float(self._one(reward)),
            done,
            self._info(state, base),
        )


@register_env("alfworld")
class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, data_root: str | None = None, max_episode_steps: int = 50, **_):
        default_root = os.environ.get("ALFWORLD_DATA", "data/alfworld")
        self.data_root = Path(data_root or default_root).expanduser().resolve()
        self.max_episode_steps = int(max_episode_steps)
        self._game = _TextWorldGame(self.data_root, self.max_episode_steps)
        self._available: List[str] = []

    @property
    def system_prompt(self) -> str:
        return alfworld_prompts.SYSTEM_PROMPT

    @property
    def action_spec(self) -> Dict[str, Any]:
        return {
            "actions": "dynamic admissible_commands",
            "wrapper": "<action>...</action>",
        }

    def reset(self, batch_meta: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        if not batch_meta or not batch_meta[0].get("game"):
            raise ValueError("ALFWorld reset requires batch_meta[0].game")
        obs, info = self._game.reset(str(batch_meta[0]["game"]))
        self._available = [str(x) for x in info.get("admissible_commands", [])]
        return [obs]

    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        if len(actions) != 1:
            raise ValueError(
                "AlfWorldEnvironmentManager is single-session; use AlfWorldEnvPool"
            )
        action = str(actions[0]).strip()
        obs, _, done, info = self._game.step(action)
        self._available = [str(x) for x in info.get("admissible_commands", [])]
        reward = 1.0 if info.get("success") else 0.0
        return EnvStep([obs], [int(done)], [1], [reward], [info])


class AlfWorldEnvPool:
    def __init__(
        self, n: int, *, data_root: str | None = None, max_episode_steps: int = 50
    ):
        default_root = os.environ.get("ALFWORLD_DATA", "data/alfworld")
        self.data_root = Path(data_root or default_root).expanduser().resolve()
        self.max_episode_steps = int(max_episode_steps)
        self.n = int(n)
        self._games: List[_TextWorldGame] = []
        self.final_rewards: List[float] = []
        self.tasks: List[str] = []
        self.raw_observations: List[str] = []
        self.available_actions: List[List[str]] = []
        self._done: List[bool] = []

    def resize(self, n: int) -> None:
        self.n = int(n)
        while len(self._games) < self.n:
            self._games.append(_TextWorldGame(self.data_root, self.max_episode_steps))

    def reset(self, games: List[str], tasks: Optional[List[str]] = None) -> List[str]:
        self.resize(len(games))
        observations, infos = [], []
        for env, game in zip(self._games[: self.n], games):
            obs, info = env.reset(str(game))
            observations.append(obs)
            infos.append(info)
        supplied = list(tasks or [""] * self.n)
        self.tasks = [
            extract_task(obs, supplied[i]) for i, obs in enumerate(observations)
        ]
        self.raw_observations = list(observations)
        self.available_actions = [
            [str(x) for x in info.get("admissible_commands", [])] for info in infos
        ]
        self.final_rewards = [0.0] * self.n
        self._done = [False] * self.n
        return observations

    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        mask = list(active_mask or [1] * self.n)
        if len(actions) != self.n or len(mask) != self.n:
            raise ValueError(f"expected {self.n} ALFWorld actions/masks")
        observations, dones, valids, rewards, infos = [], [], [], [], []
        for i, (action, active) in enumerate(zip(actions, mask)):
            if not active or self._done[i]:
                observations.append("")
                dones.append(1)
                valids.append(0)
                rewards.append(self.final_rewards[i])
                infos.append({"skipped": True})
                continue
            # Match TreePPO_multi: send every projected command to TextWorld.
            # Non-admissible commands consume a turn and return native feedback.
            command = str(action).strip().lower()
            obs, _, done, info = self._games[i].step(command)
            success = bool(info.get("success"))
            if done:
                self._done[i] = True
                self.final_rewards[i] = 1.0 if success else 0.0
            self.raw_observations[i] = obs
            self.available_actions[i] = [
                str(x) for x in info.get("admissible_commands", [])
            ]
            observations.append(wrap_obs(obs))
            dones.append(int(done))
            valids.append(1)
            rewards.append(self.final_rewards[i] if done else 0.0)
            infos.append({"action": command, "success": success})
        return EnvStep(observations, dones, valids, rewards, infos)


__all__ = ["AlfWorldEnvironmentManager", "AlfWorldEnvPool", "extract_task", "wrap_obs"]
