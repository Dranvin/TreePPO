"""Search-QA (Search-R1) prompt / feedback strings.

These are the load-bearing strings the actor sees mid-rollout. They were
previously inlined in ``recipe/tree_ppo/rollout/generation.py``; they live here so
the search environment owns its prompt surface. Keep the wording byte-identical
unless you intend to change rollout behavior.
"""

from __future__ import annotations

# Injected (gradient-masked) right before the final search-disabled generation
# for any trajectory still active after ``max_turns`` when
# ``force_answer_on_max_turns`` is set.
FORCE_ANSWER_MESSAGE = (
    "\n<warning>You have reached the maximum number of search turns. "
    "You must now give your final answer between <answer> and </answer>.</warning>\n\n"
)

# Returned as the next observation when the actor emitted neither a valid
# <search> nor a valid <answer> action.
INVALID_ACTION_FEEDBACK = (
    "\n<warning>My previous action is invalid. "
    "If I want to search, I should put the query between <search> and </search>. "
    "If I want to give the final answer, I should put the answer between <answer> and </answer>. "
    "Let me try again.</warning>\n"
)

# Wraps retrieved passages into the observation appended after a <search> action.
INFORMATION_TEMPLATE = "\n\n<information>{passages}</information>\n\n"
