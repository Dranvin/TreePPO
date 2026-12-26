"""Tree-PPO task environments (search-QA, WebShop).

One self-contained manager per task behind a common interface
(:class:`environment.base.EnvironmentManagerBase`), selected by name via
:func:`environment.registry.make_env`.
"""

from .base import EnvironmentManagerBase, EnvStep
from .registry import available_envs, make_env, register_env

__all__ = [
    "EnvironmentManagerBase",
    "EnvStep",
    "make_env",
    "register_env",
    "available_envs",
]
