"""Consolidated from recipe/tree_ppo/parsing/{trajectory,webshop_trajectory}.py

Rollout parsing helpers: Search-R1 trajectory parsing into search prefixes and
generated turns, plus the WebShop variant that produces the same data model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# trajectory.py — Parse Search-R1 style rollouts into search prefixes and
# generated turns.
# ---------------------------------------------------------------------------

ACTION_RE = re.compile(r"<(search|answer)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
INFO_RE = re.compile(r"<information>.*?</information>", re.DOTALL | re.IGNORECASE)
INFORMATION_TAG_RE = re.compile(r"</?information>", re.IGNORECASE)
XML_TAG_RE = re.compile(r"<\s*/?\s*[^>\s]+(?:\s[^>]*)?>")
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
INVALID_ACTION_FEEDBACK_RE = re.compile(
    r"\n?(?:<warning>\s*)?My previous action is invalid\.\s*"
    r"If I want to search, I should put the query between <search> and </search>\.\s*"
    r"If I want to give the final answer, I should put the answer between <answer> and </answer>\.\s*"
    r"Let me try again\.\s*(?:</warning>)?\n?",
    re.DOTALL | re.IGNORECASE,
)


class TurnKind(str, Enum):
    """Kinds of actor-generated macro turns."""

    SEARCH = "search"
    ANSWER = "answer"
    INVALID = "invalid"


@dataclass(frozen=True)
class GeneratedTurn:
    """One actor-generated region outside observation blocks."""

    kind: TurnKind
    start: int
    end: int
    prefix_index: int
    content: str = ""
    # Strict format validity for this turn: a paired <think>…</think> AND a closed
    # <search>…</search> / <answer>…</answer> action. INVALID turns are always False.
    format_valid: bool = True


@dataclass(frozen=True)
class PrefixExample:
    """One critic training/evaluation prefix."""

    prefix_index: int
    text: str
    reward: float


@dataclass(frozen=True)
class ParsedTrajectory:
    """Search-only view of a rollout."""

    question: str
    response: str
    searches: Tuple[str, ...]
    prefixes: Tuple[str, ...]
    turns: Tuple[GeneratedTurn, ...]
    answer: str = ""  # text of the last <answer> action, empty if none


def normalize_question(question: str) -> str:
    """Normalize the question wrapper used for critic text.

    v3 (current): wraps question in `<question>{q}</question>` (no `Question:`
    literal, no trailing newline — concatenation with action tags is direct).
    """
    question = question.strip()
    # Strip a legacy "Question:" prefix if upstream caller still produces it.
    if question.lower().startswith("question:"):
        question = question[len("question:") :].strip()
    return f"<question>{question}</question>"


def normalize_question_legacy(question: str) -> str:
    """Legacy (v1/v2) wrapper: `Question: {q}`. Kept for old critic ckpts."""
    question = question.strip()
    if question.lower().startswith("question:"):
        return question
    return f"Question: {question}"


def sanitize_search_content(search: str) -> str:
    """Remove observation blocks that leaked into generated search actions."""
    text = INFO_RE.sub("", str(search))
    text = INFORMATION_TAG_RE.sub("", text)
    text = XML_TAG_RE.sub("", text)
    return text.strip()


def render_search_history(
    question: str,
    searches: Sequence[str],
    *,
    answer: Optional[str] = None,
    format_version: str = "v3",
) -> str:
    """Render the Search-only critic input for a prefix.

    format_version:
      "v3" (default): `<question>{q}</question><search>{q1}</search>...<answer>{ans}</answer>`
                       No newlines, `<question>` closing tag, optional answer-action terminal.
      "legacy"      : `Question: {q}\n<search>{q1}</search>\n...` (no <question> tag,
                       newline-separated). Kept for old critic ckpts pre-v3.
    """
    if format_version == "legacy":
        parts = [normalize_question_legacy(question)]
        for search in searches:
            parts.append(f"<search>{sanitize_search_content(search)}</search>")
        if answer is not None:
            parts.append(f"<answer>{answer.strip()}</answer>")
        return "\n".join(parts).strip()
    # v3 (default)
    parts = [normalize_question(question)]
    for search in searches:
        parts.append(f"<search>{sanitize_search_content(search)}</search>")
    if answer is not None:
        parts.append(f"<answer>{str(answer).strip()}</answer>")
    return "".join(parts)


def build_search_prefixes(
    question: str,
    searches: Sequence[str],
    *,
    format_version: str = "v3",
) -> Tuple[str, ...]:
    """Build V0...VN critic inputs for the provided search history.

    See `render_search_history` for `format_version` semantics. v3 (default)
    matches critic v3 training prefix format (no \\n, <question></question>).
    """
    return tuple(
        render_search_history(question, searches[:idx], format_version=format_version)
        for idx in range(len(searches) + 1)
    )


def build_search_info_prefixes(
    question: str,
    searches: Sequence[str],
    info_blocks: Sequence[str],
    max_info_chars: int = 500,
) -> Tuple[str, ...]:
    """Build V0...VN critic inputs including retrieved information blocks.

    Prefix at depth k contains the first k (search, information) pairs.
    Depth 0 is the question alone. If a search has no info block (empty string),
    only the search tag is emitted.
    """
    normalized_q = normalize_question(question)
    prefixes = [normalized_q]
    parts = [normalized_q]
    n = min(len(searches), len(info_blocks))
    for i in range(n):
        search = sanitize_search_content(searches[i])
        info = str(info_blocks[i]).strip()
        if max_info_chars > 0:
            info = info[:max_info_chars]
        parts.append(f"<search>{search}</search>")
        if info:
            parts.append(f"<information>{info}</information>")
        prefixes.append("\n".join(parts))
    for i in range(n, len(searches)):
        search = sanitize_search_content(searches[i])
        parts.append(f"<search>{search}</search>")
        prefixes.append("\n".join(parts))
    return tuple(prefixes)


def sanitize_think_content(text: str) -> str:
    """Keep actor reasoning text while removing nested control/observation tags."""
    text = INFO_RE.sub("", str(text))
    text = INVALID_ACTION_FEEDBACK_RE.sub("", text)
    think_chunks = [match.group(1).strip() for match in THINK_RE.finditer(text)]
    if think_chunks:
        text = "\n".join(chunk for chunk in think_chunks if chunk)
    text = XML_TAG_RE.sub("", text)
    return text.strip()


def render_think_search_turn(turn_text: str, fallback_search: str = "") -> str:
    """Normalize one actor search turn as ``<think>...</think><search>...</search>``."""
    text = INFO_RE.sub("", str(turn_text))
    text = INVALID_ACTION_FEEDBACK_RE.sub("", text)
    action_match = ACTION_RE.search(text)
    if action_match is not None and action_match.group(1).lower() == "search":
        thought = sanitize_think_content(text[: action_match.start()])
        search = sanitize_search_content(action_match.group(2))
    else:
        thought = sanitize_think_content(text)
        search = sanitize_search_content(fallback_search)
    if not search:
        search = sanitize_search_content(fallback_search)
    return f"<think>{thought}</think>\n<search>{search}</search>"


def render_think_search_history(question: str, turn_texts: Sequence[str]) -> str:
    """Render critic input with generated think+search turns preserved."""
    parts = [normalize_question(question)]
    parts.extend(str(turn).strip() for turn in turn_texts if str(turn).strip())
    return "\n".join(parts).strip()


def build_think_search_prefixes(
    question: str, turn_texts: Sequence[str]
) -> Tuple[str, ...]:
    """Build V0...VN critic inputs from normalized think+search turns."""
    return tuple(
        render_think_search_history(question, turn_texts[:idx])
        for idx in range(len(turn_texts) + 1)
    )


def _merge_spans(spans: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    ordered = sorted(
        (int(start), int(end)) for start, end in spans if int(end) > int(start)
    )
    if not ordered:
        return []

    merged: List[Tuple[int, int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))
    return merged


def _excluded_spans(
    response: str, excluded_spans: Sequence[Tuple[int, int]] | None = None
) -> List[Tuple[int, int]]:
    """Return environment-generated spans that should not be parsed as actions."""
    if excluded_spans is not None:
        return _merge_spans(excluded_spans)

    spans = [(match.start(), match.end()) for match in INFO_RE.finditer(response)]
    spans.extend(
        (match.start(), match.end())
        for match in INVALID_ACTION_FEEDBACK_RE.finditer(response)
    )
    return _merge_spans(spans)


def _generated_regions(
    response: str,
    excluded_spans: Sequence[Tuple[int, int]] | None = None,
) -> Iterable[Tuple[int, int, str]]:
    """Yield response regions that are not inside environment-generated blocks."""
    cursor = 0
    for start, end in _excluded_spans(response, excluded_spans=excluded_spans):
        if cursor < start:
            text = response[cursor:start]
            if text.strip():
                yield cursor, start, text
        cursor = end
    if cursor < len(response):
        text = response[cursor:]
        if text.strip():
            yield cursor, len(response), text


def parse_search_r1_trajectory(
    question: str,
    response: str,
    excluded_spans: Sequence[Tuple[int, int]] | None = None,
    *,
    require_think: bool = True,
) -> ParsedTrajectory:
    """Parse a Search-R1 response into search prefixes and actor turn spans.

    The parser treats regions outside environment observations and invalid-action
    feedback as actor-generated text. Search and answer turns are detected by the
    first valid action tag in the region, matching Search-R1 environment action
    parsing. A region without a valid action is kept as an invalid actor turn
    and receives the current search-prefix baseline.

    `require_think`: when True (default), a turn is format-valid only if it ALSO
    carries a paired ``<think>…</think>``. When False, a closed ``<search>`` /
    ``<answer>`` alone is format-valid (the <think> requirement is dropped).
    """
    searches: List[str] = []
    turns: List[GeneratedTurn] = []

    for start, end, text in _generated_regions(response, excluded_spans=excluded_spans):
        action_match = ACTION_RE.search(text)
        prefix_index = len(searches)
        if action_match is None:
            # No closed <search>/<answer> action in this region -> invalid turn.
            turns.append(
                GeneratedTurn(
                    TurnKind.INVALID, start, end, prefix_index, "", format_valid=False
                )
            )
            continue

        action = action_match.group(1).lower()
        content = action_match.group(2).strip()
        action_end = start + action_match.end()
        # Format validity: a closed <search>/<answer> is already present (matched
        # above). If require_think, the region must ALSO carry a paired
        # <think>…</think>; otherwise the closed action alone is format-valid.
        fmt_ok = True if not require_think else bool(THINK_RE.search(text))

        if action == "search":
            content = sanitize_search_content(content)
            turns.append(
                GeneratedTurn(
                    TurnKind.SEARCH,
                    start,
                    action_end,
                    prefix_index,
                    content,
                    format_valid=fmt_ok,
                )
            )
            searches.append(content)
        else:
            turns.append(
                GeneratedTurn(
                    TurnKind.ANSWER,
                    start,
                    action_end,
                    prefix_index,
                    content,
                    format_valid=fmt_ok,
                )
            )

    last_answer = next(
        (t.content for t in reversed(turns) if t.kind == TurnKind.ANSWER),
        "",
    )
    prefixes = build_search_prefixes(question, searches)
    return ParsedTrajectory(
        question=question,
        response=response,
        searches=tuple(searches),
        prefixes=prefixes,
        turns=tuple(turns),
        answer=last_answer,
    )


def prefix_examples_from_rollout(
    question: str, response: str, reward: float
) -> Tuple[PrefixExample, ...]:
    """Create critic examples from one rollout, labeling every prefix with R."""
    parsed = parse_search_r1_trajectory(question, response)
    return tuple(
        PrefixExample(prefix_index=idx, text=prefix, reward=float(reward))
        for idx, prefix in enumerate(parsed.prefixes)
    )


# ---------------------------------------------------------------------------
# webshop_trajectory.py — WebShop trajectory parsing — the turn/prefix data
# model for the webshop task.
#
# Produces the SAME structures as the search parser
# (:func:`recipe.tree_ppo.parsing.parse_search_r1_trajectory`) —
# ``GeneratedTurn`` (with character spans), ``ParsedTrajectory``, prefixes — so the
# turn-level critic, advantage, and policy-loss machinery work unchanged. Only the
# action grammar and observation tag differ:
#
# - actions: ``search[query]`` / ``click[value]`` (vs ``<search>`` / ``<answer>``).
# - a ``click[Buy Now]`` is the *terminal* action (the analog of ``<answer>``);
#   every other search/click *advances* the action prefix (the analog of a search).
# - env observations (the rendered page) are wrapped by the rollout driver in
#   ``<obs>…</obs>`` so they are excluded from the actor-generated regions, exactly
#   as ``<information>…</information>`` is for search.
#
# The reused region splitter (`_generated_regions`) keeps the char-offset spans the
# token-advantage broadcast depends on.
# ---------------------------------------------------------------------------

# search[query] / click[value]
WEBSHOP_ACTION_RE = re.compile(r"\b(search|click)\[(.*?)\]", re.IGNORECASE | re.DOTALL)
WEBSHOP_ACTION_BLOCK_RE = re.compile(
    r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL
)
# the page observation the driver appends after each step
WEBSHOP_OBS_RE = re.compile(r"<obs>.*?</obs>", re.DOTALL | re.IGNORECASE)
# terminal action: click[Buy Now] (case/spacing tolerant)
_BUY_NOW_RE = re.compile(r"^\s*buy\s*now\s*$", re.IGNORECASE)


def normalize_goal(goal: str) -> str:
    return f"<goal>{str(goal).strip()}</goal>"


def render_webshop_history(
    goal: str,
    actions: Sequence[str],
    *,
    terminal: str | None = None,
) -> str:
    """Critic-prefix text: goal + the action sequence taken so far.

    Mirrors render_search_history's v3 shape (no newlines, closed tags):
    ``<goal>{g}</goal><act>search[q]</act><act>click[x]</act>...`` with an
    optional ``<buy>{value}</buy>`` terminal.
    """
    parts = [normalize_goal(goal)]
    for a in actions:
        parts.append(f"<act>{str(a).strip()}</act>")
    if terminal is not None:
        parts.append(f"<buy>{str(terminal).strip()}</buy>")
    return "".join(parts)


def build_webshop_prefixes(goal: str, actions: Sequence[str]) -> Tuple[str, ...]:
    """V0..VN critic inputs: V0 = goal only, Vk = goal + first k actions."""
    return tuple(
        render_webshop_history(goal, actions[:idx]) for idx in range(len(actions) + 1)
    )


def _is_buy_now(action_type: str, content: str) -> bool:
    return action_type.lower() == "click" and bool(_BUY_NOW_RE.match(content))


def wrap_observation(page: str) -> str:
    """Wrap an env page so the parser can exclude it (driver/parser contract)."""
    return f"\n<obs>{str(page).strip()}</obs>\n"


def parse_webshop_trajectory(
    goal: str,
    response: str,
    excluded_spans=None,
    *,
    require_think: bool = False,
) -> ParsedTrajectory:
    """Parse a WebShop rollout into action prefixes + actor turn spans.

    ``excluded_spans``: env-observation char spans to exclude (the trainer passes
    these from the token-level info mask, the authoritative source). When None,
    they are derived from ``<obs>…</obs>`` via regex (used in offline tests).
    ``require_think`` gates format validity on the TreePPO_multi protocol:
    paired ``<think>`` tags plus an ``<action>...</action>`` wrapper.
    """
    if excluded_spans is None:
        obs_spans = [(m.start(), m.end()) for m in WEBSHOP_OBS_RE.finditer(response)]
    else:
        obs_spans = list(excluded_spans)
    actions: List[str] = []
    turns: List[GeneratedTurn] = []

    for start, end, text in _generated_regions(response, excluded_spans=obs_spans):
        block = WEBSHOP_ACTION_BLOCK_RE.search(text)
        m = (
            WEBSHOP_ACTION_RE.search(block.group(1))
            if block is not None
            else WEBSHOP_ACTION_RE.search(text)
        )
        prefix_index = len(actions)
        if m is None:
            turns.append(
                GeneratedTurn(
                    TurnKind.INVALID, start, end, prefix_index, "", format_valid=False
                )
            )
            continue

        atype = m.group(1).lower()
        content = m.group(2).strip()
        action_str = f"{atype}[{content}]"
        has_action_wrapper = block is not None
        action_end_in_region = block.end() if block is not None else m.end()
        action_end = start + action_end_in_region
        fmt_ok = (
            True
            if not require_think
            else bool(THINK_RE.search(text) and has_action_wrapper)
        )

        if _is_buy_now(atype, content):
            # terminal (analog of <answer>): gets the full action-prefix baseline,
            # does NOT advance the action sequence.
            turns.append(
                GeneratedTurn(
                    TurnKind.ANSWER,
                    start,
                    action_end,
                    prefix_index,
                    content,
                    format_valid=fmt_ok,
                )
            )
        else:
            turns.append(
                GeneratedTurn(
                    TurnKind.SEARCH,
                    start,
                    action_end,
                    prefix_index,
                    action_str,
                    format_valid=fmt_ok,
                )
            )
            actions.append(action_str)

    last_terminal = next(
        (t.content for t in reversed(turns) if t.kind == TurnKind.ANSWER), ""
    )
    prefixes = build_webshop_prefixes(goal, actions)
    return ParsedTrajectory(
        question=goal,
        response=response,
        searches=tuple(actions),
        prefixes=prefixes,
        turns=tuple(turns),
        answer=last_terminal,
    )


def prefix_examples_from_webshop_rollout(
    goal: str, response: str, reward: float
) -> Tuple[PrefixExample, ...]:
    parsed = parse_webshop_trajectory(goal, response)
    return tuple(
        PrefixExample(prefix_index=idx, text=prefix, reward=float(reward))
        for idx, prefix in enumerate(parsed.prefixes)
    )


# ---------------------------------------------------------------------------
# ALFWorld: every tagged command advances the text-game state. The final
# command in a completed/max-horizon rollout is the terminal macro turn.
# ---------------------------------------------------------------------------

ALFWORLD_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
ALFWORLD_OBS_RE = re.compile(r"<obs>.*?</obs>", re.IGNORECASE | re.DOTALL)


def render_alfworld_history(goal: str, actions: Sequence[str], **_) -> str:
    parts = [normalize_goal(goal)]
    parts.extend(f"<act>{str(action).strip()}</act>" for action in actions)
    return "".join(parts)


def parse_alfworld_trajectory(
    goal: str,
    response: str,
    excluded_spans=None,
    *,
    require_think: bool = False,
) -> ParsedTrajectory:
    if excluded_spans is None:
        obs_spans = [
            (match.start(), match.end()) for match in ALFWORLD_OBS_RE.finditer(response)
        ]
    else:
        obs_spans = list(excluded_spans)

    commands: List[str] = []
    turns: List[GeneratedTurn] = []
    valid_turn_indices: List[int] = []
    for start, end, text in _generated_regions(response, excluded_spans=obs_spans):
        block = ALFWORLD_ACTION_RE.search(text)
        prefix_index = len(commands)
        if block is None or not block.group(1).strip():
            turns.append(
                GeneratedTurn(
                    TurnKind.INVALID, start, end, prefix_index, "", format_valid=False
                )
            )
            continue
        command = block.group(1).strip().lower()
        fmt_ok = True if not require_think else bool(THINK_RE.search(text))
        turns.append(
            GeneratedTurn(
                TurnKind.SEARCH,
                start,
                end,
                prefix_index,
                command,
                format_valid=fmt_ok,
            )
        )
        valid_turn_indices.append(len(turns) - 1)
        commands.append(command)

    terminal = ""
    if valid_turn_indices and valid_turn_indices[-1] == len(turns) - 1:
        # ALFWorld has no distinguished textual "answer" action. The rollout
        # driver stops on env done or at the configured horizon, so its final
        # valid command is the terminal transition for turn-level GAE.
        terminal_index = valid_turn_indices[-1]
        old = turns[terminal_index]
        terminal = old.content
        commands.pop()
        turns[terminal_index] = GeneratedTurn(
            TurnKind.ANSWER,
            old.start,
            old.end,
            len(commands),
            old.content,
            format_valid=old.format_valid,
        )

    prefixes = tuple(
        render_alfworld_history(goal, commands[:idx])
        for idx in range(len(commands) + 1)
    )
    return ParsedTrajectory(
        question=goal,
        response=response,
        searches=tuple(commands),
        prefixes=prefixes,
        turns=tuple(turns),
        answer=terminal,
    )
