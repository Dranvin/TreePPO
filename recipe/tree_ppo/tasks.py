"""Consolidated from recipe/tree_ppo/tasks/{base,search,webshop}.py

Task specifications: the per-task conventions the Tree-PPO method depends on.

A :class:`TaskSpec` bundles everything that differs between tasks — the action
grammar, how an observation is wrapped, how a critic-prefix state is rendered,
and how reward managers are built — behind one named, registered object. The
method code (`recipe/tree_ppo/`) stays task-agnostic and selects a task by name
(``config.task``, default ``"search"``).

This mirrors the env-side :mod:`environment` registry: ``environment/`` owns the
*runtime* interaction (driving the retriever / WebShop env), while
``recipe.tree_ppo.tasks`` owns the *method-side* conventions (parsing / prefixes /
reward). Both registered tasks are used by turn and branching paths.

The task modules used to self-register on package import; here the
``register_task(...)`` calls at the bottom of the search/webshop sections run at
module-import time, preserving that behavior.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from recipe.tree_ppo.parsing import (
    ACTION_RE,
    parse_search_r1_trajectory,
    render_search_history,
)
from recipe.tree_ppo.parsing import (
    ALFWORLD_ACTION_RE,
    WEBSHOP_ACTION_RE,
    parse_alfworld_trajectory,
    parse_webshop_trajectory,
    render_alfworld_history,
    render_webshop_history,
    wrap_observation,
)


# ===========================================================================
# base.py — TaskSpec dataclass + name->task registry
# ===========================================================================


@dataclass(frozen=True)
class TaskSpec:
    """The per-task conventions the Tree-PPO method dispatches on.

    Fields are intentionally a mix of *data* (the action grammar) and *callables*
    (parsing / rendering / reward construction) so a task is fully described by
    one object. Search wires these to the existing `recipe/tree_ppo` functions;
    WebShop supplies its own.
    """

    #: registry key, e.g. ``"search"`` / ``"webshop"``.
    name: str

    #: parseable action verbs, e.g. ``("search", "answer")`` / ``("search", "click")``.
    action_types: Tuple[str, ...]

    #: action verbs that terminate an episode (``"answer"`` / the Buy-Now click).
    terminal_action_types: Tuple[str, ...]

    #: regex extracting ``(action_type, content)`` from one turn of model text.
    action_regex: re.Pattern

    #: ``parse_trajectory(question, response, *, **kw) -> ParsedTrajectory``.
    parse_trajectory: Callable[..., Any]

    #: ``render_prefix(question, actions) -> str`` — the critic-prefix state text
    #: (question/goal + the action sequence so far). Load-bearing; must match what
    #: the critic was trained on.
    render_prefix: Callable[..., str]

    #: ``build_reward_managers(config, tokenizer) -> (train_rm, val_rm)``.
    build_reward_managers: Callable[..., Tuple[Any, Any]]

    #: optional: wrap a raw observation string before it is appended to the rollout
    #: (search wraps in ``<information>…</information>``; webshop returns it as-is).
    wrap_observation: Optional[Callable[[str], str]] = None

    #: free-form extra metadata (kept open for task-specific knobs).
    meta: Dict[str, Any] = field(default_factory=dict)


_REGISTRY: Dict[str, TaskSpec] = {}


def register_task(spec: TaskSpec) -> TaskSpec:
    if spec.name in _REGISTRY and _REGISTRY[spec.name] is not spec:
        raise ValueError(f"task {spec.name!r} is already registered")
    _REGISTRY[spec.name] = spec
    return spec


def get_task(name: str) -> TaskSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown task {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available_tasks() -> Sequence[str]:
    return sorted(_REGISTRY)


# ===========================================================================
# search.py — Search-QA (Search-R1) task spec
#
# Wraps the existing, load-bearing `recipe/tree_ppo` search functions — it does
# not change them. The reward-manager construction is the exact 3-way selection
# that used to live inline in ``main_turncritic_ppo.py`` (em_binary / shaped
# RewardManager / ASearcher), moved here verbatim so search behavior is
# unchanged.
# ===========================================================================


def _wrap_observation(passages: str) -> str:
    # Search appends retrieved passages as an <information> block. Import lazily to
    # avoid a hard dependency on the environment package at task-import time.
    from environment.prompts import search as search_prompts

    return search_prompts.INFORMATION_TEMPLATE.format(passages=passages.strip())


def _search_build_reward_managers(config, tokenizer) -> Tuple[Any, Any]:
    """Construct (train, val) reward managers for the search task.

    Verbatim move of the selection logic from main_turncritic_ppo.main_task.
    Lazy imports keep verl off the task-import path.
    """
    from verl.trainer.main_ppo_format import RewardManager
    from recipe.tree_ppo.core_tree_ppo import (
        ASearcherRawFormatRewardManager,
        EMFormatBinaryRewardManager,
    )

    rm_cfg = config.get("reward_model", {})
    invalid_format_penalty = rm_cfg.get("format_invalid_penalty", None)
    # Validation reward uses pure EM (no format bonuses/penalty) so logged
    # val/test_score is directly the EM rate; train uses the shaped reward.
    val_pure_em = bool(rm_cfg.get("val_pure_em", True))
    reward_scheme = str(rm_cfg.get("scheme", "")).lower()

    if reward_scheme == "em_binary":
        # {0, 1-format_bonus, 1.0}: correctness-first, no structure_format_score floor.
        format_bonus = float(
            rm_cfg.get("format_bonus", rm_cfg.get("structure_format_score", 0.2))
        )
        reward_fn = EMFormatBinaryRewardManager(
            tokenizer=tokenizer,
            num_examine=0,
            format_bonus=format_bonus,
        )
        val_reward_fn = EMFormatBinaryRewardManager(
            tokenizer=tokenizer,
            num_examine=1,
            format_bonus=0.0 if val_pure_em else format_bonus,
        )
    elif invalid_format_penalty is None:
        reward_fn = RewardManager(
            tokenizer=tokenizer,
            num_examine=0,
            structure_format_score=float(rm_cfg.get("structure_format_score", 0.2)),
            final_format_score=float(rm_cfg.get("final_format_score", 0.1)),
            retrieval_score=float(rm_cfg.get("retrieval_score", 0.0)),
        )
        val_reward_fn = RewardManager(
            tokenizer=tokenizer,
            num_examine=1,
            structure_format_score=0.0
            if val_pure_em
            else float(rm_cfg.get("structure_format_score", 0.2)),
            final_format_score=0.0
            if val_pure_em
            else float(rm_cfg.get("final_format_score", 0.1)),
            retrieval_score=0.0
            if val_pure_em
            else float(rm_cfg.get("retrieval_score", 0.0)),
        )
    else:
        reward_fn = ASearcherRawFormatRewardManager(
            tokenizer=tokenizer,
            num_examine=0,
            invalid_format_penalty=float(invalid_format_penalty),
            retrieval_score=float(rm_cfg.get("retrieval_score", 0.0)),
        )
        val_reward_fn = ASearcherRawFormatRewardManager(
            tokenizer=tokenizer,
            num_examine=1,
            invalid_format_penalty=0.0
            if val_pure_em
            else float(invalid_format_penalty),
            retrieval_score=0.0
            if val_pure_em
            else float(rm_cfg.get("retrieval_score", 0.0)),
        )
    return reward_fn, val_reward_fn


def _search_render_prefix(question: str, actions, **kwargs) -> str:
    """Critic-prefix state text: question + the search queries issued so far."""
    return render_search_history(question, list(actions), **kwargs)


SEARCH_TASK = register_task(
    TaskSpec(
        name="search",
        action_types=("search", "answer"),
        terminal_action_types=("answer",),
        action_regex=ACTION_RE,
        parse_trajectory=parse_search_r1_trajectory,
        render_prefix=_search_render_prefix,
        build_reward_managers=_search_build_reward_managers,
        wrap_observation=_wrap_observation,
        meta={"observation_tag": "information"},
    )
)


# ===========================================================================
# webshop.py — WebShop task spec (turn-PPO)
#
# The action grammar matches ``environment/webshop/manager.py`` (``search[query]``
# / ``click[value]``, episode ends at ``click[Buy Now]``). Parsing, critic-prefix
# rendering, and the observation wrapper are wired to
# ``recipe.tree_ppo.parsing``; the env-reward manager reads the Buy-Now score
# written to ``non_tensor_batch['env_reward']`` by the rollout driver.
# ===========================================================================


def _webshop_build_reward_managers(config, tokenizer) -> Tuple[Any, Any]:
    """WebShop reward = the env's match score recorded during rollout."""
    from recipe.tree_ppo.core_tree_ppo import WebShopEnvRewardManager

    return (
        WebShopEnvRewardManager(tokenizer=tokenizer, num_examine=0),
        WebShopEnvRewardManager(tokenizer=tokenizer, num_examine=1),
    )


def _webshop_render_prefix(goal: str, actions, **kwargs) -> str:
    return render_webshop_history(goal, list(actions), **kwargs)


WEBSHOP_TASK = register_task(
    TaskSpec(
        name="webshop",
        action_types=("search", "click"),
        terminal_action_types=("click_buy_now",),  # click[Buy Now] ends the episode
        action_regex=WEBSHOP_ACTION_RE,
        parse_trajectory=parse_webshop_trajectory,
        render_prefix=_webshop_render_prefix,
        build_reward_managers=_webshop_build_reward_managers,
        wrap_observation=wrap_observation,
        meta={"status": "b3c-reward-wired", "terminal_click": "Buy Now"},
    )
)


def _alfworld_build_reward_managers(config, tokenizer) -> Tuple[Any, Any]:
    """ALFWorld uses the terminal success recorded by the environment."""
    from recipe.alfworld_support import AlfWorldRewardManager

    return (
        AlfWorldRewardManager(tokenizer=tokenizer, num_examine=0),
        AlfWorldRewardManager(tokenizer=tokenizer, num_examine=1),
    )


ALFWORLD_TASK = register_task(
    TaskSpec(
        name="alfworld",
        action_types=("action",),
        terminal_action_types=("last_action",),
        action_regex=ALFWORLD_ACTION_RE,
        parse_trajectory=parse_alfworld_trajectory,
        render_prefix=render_alfworld_history,
        build_reward_managers=_alfworld_build_reward_managers,
        meta={"reward": "binary_env_success", "terminal": "final_valid_action"},
    )
)


__all__ = ["TaskSpec", "register_task", "get_task", "available_tasks"]
