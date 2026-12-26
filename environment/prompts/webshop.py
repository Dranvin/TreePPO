"""TreePPO_multi-compatible WebShop agent prompts and action projection.

The interaction template follows ``TreePPO_multi/agent_system/environments``:
every turn exposes the task, recent observation/action memory, current page and
the current admissible actions.  The actor must emit exactly one
``<think>...</think><action>...</action>`` turn.
"""

# Prompt/projection protocol adapted from TreePPO_multi (verl-agent / GiGPO),
# Copyright 2025 NTU Singapore and contributors, Apache-2.0.

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple


WEBSHOP_TEMPLATE_NO_HIS = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""


WEBSHOP_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""


SYSTEM_PROMPT = (
    "Follow the WebShop observation and action protocol. Respond with exactly "
    "one <think>...</think><action>...</action> turn. The action must be "
    "search[query] or one of the displayed click[value] actions."
)

INVALID_ACTION_FEEDBACK = "\nInvalid action. Use <think>...</think><action>search[query] or click[value]</action>.\n"

_ACTION_BLOCK_RE = re.compile(
    r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL
)
_COMMAND_RE = re.compile(r"^(search|click)\[(.*?)\]$", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def project_action(text: str) -> Tuple[str, int]:
    """Project an actor turn to a WebShop command, matching TreePPO_multi."""
    original = str(text or "")
    block = _ACTION_BLOCK_RE.search(original)
    if block is None:
        return original[-20:].lower(), 0
    command = block.group(1).strip().lower()
    valid = int(
        _COMMAND_RE.fullmatch(command) is not None
        and _THINK_RE.search(original) is not None
        and _CHINESE_RE.search(original) is None
    )
    return command, valid


def clip_actor_turn(text: str) -> str:
    """Keep one complete tagged action turn from a possibly over-generating actor."""
    value = str(text or "")
    match = re.search(r"</action>", value, re.IGNORECASE)
    return value[: match.end()] if match else value


def format_available_actions(available: Dict[str, Any] | None) -> List[str]:
    available = available or {}
    unknown = set(available) - {"has_search_bar", "clickables"}
    if unknown:
        raise ValueError(f"Unknown WebShop available-action keys: {sorted(unknown)}")
    actions: List[str] = []
    if available.get("has_search_bar"):
        actions.append("search[<your query>]")
    actions.extend(f"click[{value}]" for value in available.get("clickables", []))
    return actions


def format_observation(observation: str, task: str) -> str:
    """Remove the instruction prefix exactly as TreePPO_multi's manager does."""
    text = str(observation or "")
    parts = text.split(" [SEP] ")
    try:
        index = parts.index(str(task))
    except ValueError:
        return text
    return " [SEP] ".join(f"'{part}'" for part in parts[index + 1 :])


def format_history(
    records: Sequence[Dict[str, str]], history_length: int
) -> Tuple[str, int]:
    limit = max(int(history_length), 0)
    recent = list(records)[-limit:] if limit else []
    start = len(records) - len(recent)
    lines = [
        f"[Observation {start + i + 1}: '{record['observation']}', "
        f"Action {start + i + 1}: '{record['action']}']"
        for i, record in enumerate(recent)
    ]
    return "\n".join(lines), len(recent)


def build_agent_prompt(
    task: str,
    observation: str,
    available_actions: Dict[str, Any] | None,
    history: Sequence[Dict[str, str]] = (),
    *,
    history_length: int = 2,
    max_chars: int = 13000,
) -> str:
    current = format_observation(observation, task)
    actions = "\n".join(
        f"'{item}'," for item in format_available_actions(available_actions)
    )
    normalized_history = [
        {
            "observation": format_observation(record["observation"], task),
            "action": record["action"],
        }
        for record in history
    ]
    memory, valid_length = format_history(normalized_history, history_length)
    if not history or history_length <= 0:
        return WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=task,
            current_observation=current,
            available_actions=actions,
        ).strip()
    prompt = WEBSHOP_TEMPLATE.format(
        task_description=task,
        step_count=len(history),
        history_length=valid_length,
        action_history=memory,
        current_step=len(history) + 1,
        current_observation=current,
        available_actions=actions,
    ).strip()
    if len(prompt) > int(max_chars):
        return WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=task,
            current_observation=current,
            available_actions=actions,
        ).strip()
    return prompt


__all__ = [
    "INVALID_ACTION_FEEDBACK",
    "SYSTEM_PROMPT",
    "WEBSHOP_TEMPLATE",
    "WEBSHOP_TEMPLATE_NO_HIS",
    "build_agent_prompt",
    "clip_actor_turn",
    "format_available_actions",
    "format_history",
    "format_observation",
    "project_action",
]
