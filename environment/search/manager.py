"""Search-QA environment manager (Search-R1).

Owns the retriever interaction: given ``<search>`` queries, POST to the
retrieval service and format the returned passages into the
``<information>…</information>`` observation the actor sees next.

This code was moved verbatim from ``LLMGenerationManager`` (the
``batch_search`` / ``_batch_search`` / ``_passages2string`` trio) so the search
rollout now flows through the environment abstraction without any change to the
emitted text or the network call. ``parse_search_r1_trajectory`` in
``recipe.tree_ppo.parsing`` remains this environment's trajectory parser.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests

from ..base import EnvironmentManagerBase, EnvStep
from ..prompts import search as search_prompts
from ..registry import register_env


@register_env("search")
class SearchEnvironmentManager(EnvironmentManagerBase):
    """Wraps the wiki18-e5 (or any compatible) retrieval HTTP service."""

    def __init__(self, search_url: Optional[str] = None, topk: int = 3):
        self.search_url = search_url
        self.topk = topk

    @property
    def action_spec(self) -> Dict[str, Any]:
        return {"tags": ["search", "answer"], "regex": r"<(search|answer)>(.*?)</\1>"}

    def reset(self, batch_meta: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        # Search-QA observations start from the dataset prompt; nothing to seed here.
        n = len(batch_meta) if batch_meta is not None else 0
        return [""] * n

    def step(
        self, actions: List[str], active_mask: Optional[List[int]] = None
    ) -> EnvStep:
        # Kept minimal: the per-turn <search>/<answer> branching currently lives
        # in LLMGenerationManager.execute_predictions, which calls batch_search()
        # below. This step() is provided for completeness / future use.
        raise NotImplementedError(
            "SearchEnvironmentManager.step is not the active path; "
            "LLMGenerationManager.execute_predictions drives turns and calls batch_search()."
        )

    # ── retriever interaction (moved from LLMGenerationManager) ──────────────
    def batch_search(self, queries: Optional[List[str]] = None) -> List[str]:
        results = self._batch_search(queries)["result"]
        return [self._passages2string(result) for result in results]

    def _batch_search(
        self,
        queries,
        *,
        max_retries: int = 6,
        backoff: float = 2.0,
        timeout: float = 90.0,
    ):
        # Retry with exponential backoff. The retriever is a shared HTTP service —
        # under concurrent load it can transiently return an empty body / 5xx /
        # drop the connection. A bare ``requests.post(...).json()`` turns any such
        # hiccup into a JSONDecodeError that kills the whole multi-hour run. Retry
        # the transient cases; only raise after max_retries so a genuinely-dead
        # retriever still surfaces.
        payload = {"queries": queries, "topk": self.topk, "return_scores": True}
        last_err = None
        for attempt in range(max_retries):
            try:
                resp = requests.post(self.search_url, json=payload, timeout=timeout)
                resp.raise_for_status()
                return resp.json()
            except (requests.exceptions.RequestException, ValueError) as e:
                last_err = e
                wait = backoff * (2**attempt)
                print(
                    f"[batch_search] retriever call failed "
                    f"(attempt {attempt + 1}/{max_retries}): {type(e).__name__}: {e}; "
                    f"retrying in {wait:.1f}s",
                    flush=True,
                )
                time.sleep(wait)
        raise RuntimeError(
            f"retriever at {self.search_url} failed after {max_retries} attempts: {last_err}"
        )

    @staticmethod
    def _passages2string(retrieval_result) -> str:
        format_reference = ""
        for idx, doc_item in enumerate(retrieval_result):
            content = doc_item["document"]["contents"]
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx + 1}(Title: {title}) {text}\n"
        return format_reference


__all__ = ["SearchEnvironmentManager", "search_prompts"]
