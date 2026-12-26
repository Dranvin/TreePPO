"""Name -> environment-manager registry (verl-agent ``env_manager.py`` analog).

Usage::

    from environment.registry import make_env
    env = make_env("search", search_url="http://127.0.0.1:8003/retrieve", topk=3)

Managers self-register via the ``@register_env("name")`` decorator. Imports are
lazy in ``make_env`` so importing this module does not pull heavy task deps
(e.g. WebShop's JVM-backed env) until a task is actually requested.
"""

from __future__ import annotations

from typing import Callable, Dict, Type

from .base import EnvironmentManagerBase

_REGISTRY: Dict[str, Type[EnvironmentManagerBase]] = {}


def register_env(
    name: str,
) -> Callable[[Type[EnvironmentManagerBase]], Type[EnvironmentManagerBase]]:
    def _decorator(cls: Type[EnvironmentManagerBase]) -> Type[EnvironmentManagerBase]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(
                f"environment {name!r} is already registered to {_REGISTRY[name]!r}"
            )
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return _decorator


def _ensure_imported(name: str) -> None:
    """Import the module that registers ``name`` (lazy, so deps stay optional)."""
    if name in _REGISTRY:
        return
    if name == "search":
        from .search import manager as _  # noqa: F401
    elif name == "webshop":
        from .webshop import manager as _  # noqa: F401
    elif name == "alfworld":
        from .alfworld import manager as _  # noqa: F401


def make_env(name: str, **cfg) -> EnvironmentManagerBase:
    _ensure_imported(name)
    if name not in _REGISTRY:
        raise KeyError(f"unknown environment {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**cfg)


def available_envs() -> list[str]:
    for n in ("search", "webshop", "alfworld"):
        _ensure_imported(n)
    return sorted(_REGISTRY)
