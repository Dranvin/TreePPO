# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# --------------------- ALFWorld --------------------- #
ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

import re
from typing import List, Sequence


def alfworld_projection(actions: List[str], action_pools: List[List[str]]):
    """
    An function to process the actions
    actions: the list of actions to be processeed, it is a list of strings.
    action_pools: the list of action pools, each pool is a list of strings.
    """

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string
        actions[i] = actions[i].lower()

        # Attempt to extract the substring within <action>...</action>
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = actions[i].find(start_tag)
        end_idx = actions[i].find(end_tag)
        try:
            if start_idx == -1 or end_idx == -1:
                # If we can't find a valid <action>...</action> block, mark as invalid
                actions[i] = actions[i][-30:]  # 0 is invalid action for Sokoban
                continue

            # Extract just the content between the tags
            extracted_action = (
                actions[i][start_idx + len(start_tag) : end_idx].strip().lower()
            )

            actions[i] = extracted_action
            valids[i] = 1

        except:
            actions[i] = actions[i][-30:]

        # check <think>...</think>
        think_start_idx = original_str.find("<think>")
        think_end_idx = original_str.find("</think>")
        if think_start_idx == -1 or think_end_idx == -1:
            valids[i] = 0

        # check if contains any Chinese characters
        if re.search(r"[\u4e00-\u9fff]", original_str):
            valids[i] = 0

    return actions, valids


# Compatibility exports for the existing environment interface.
SYSTEM_PROMPT = "You are an expert agent operating in the ALFRED Embodied Environment."
INVALID_ACTION_FEEDBACK = "Nothing happens."
ACTION_BLOCK_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def project_action(
    text: str, admissible: Sequence[str] | None = None
) -> tuple[str, int]:
    """GiGPO projection: format flag only; TextWorld executes even invalid commands."""
    actions, valids = alfworld_projection([str(text or "")], [list(admissible or [])])
    return actions[0], valids[0]


def clip_actor_turn(text: str) -> str:
    """Upstream keeps the complete generated response for policy learning."""
    return str(text or "")


def build_agent_prompt(
    task: str,
    observation: str,
    admissible: Sequence[str],
    history: Sequence[dict] = (),
    *,
    history_length: int = 2,
    max_prompt_chars: int = 0,
) -> str:
    """Render TreePPO_multi/GiGPO templates, including failed actions and step count.

    Character clipping is intentionally unused; the actor left-truncates tokens
    at 2048 after applying the chat template, as in TreePPO_multi.
    """
    commands = "\n ".join(f"'{s}'" for s in admissible if s != "help")
    if not history or history_length <= 0:
        return ALFWORLD_TEMPLATE_NO_HIS.format(
            current_observation=observation, admissible_actions=commands
        )
    recent = list(history)[-history_length:]
    start = len(history) - len(recent)
    lines = [
        f"[Observation {start + j + 1}: '{rec['observation']}', "
        f"Action {start + j + 1}: '{rec['action']}']"
        for j, rec in enumerate(recent)
    ]
    return ALFWORLD_TEMPLATE.format(
        task_description=task,
        step_count=len(history),
        history_length=len(recent),
        action_history="\n".join(lines),
        current_step=len(history) + 1,
        current_observation=observation,
        admissible_actions=commands,
    )
