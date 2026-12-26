#!/usr/bin/env python
"""Export WebShop goals to JSONL (stage 1/2 of WebShop data prep).

Runs in the *webshop* conda env (py3.8 + JVM), because the goal list is the
env's source of truth (``WebAgentTextEnv``'s SimServer). Writes one goal per
line to data/webshop/goals.jsonl using only the stdlib (the webshop env has no
pyarrow), keyed by session index — ``reset(session=i)`` maps to goals[i], which
is what the rollout uses to put the agent on goal i.

      python data/data_process/webshop_export_goals.py [--num-products 1000]

Stage 2 (parquet build, in the searchrl env): prepare_webshop_data.py.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WEBSHOP_ROOT = REPO / "environment" / "webshop" / "WebShop"
OUT = REPO / "data" / "webshop" / "goals.jsonl"

# keep only the goal fields the parquet stage needs (compact, json-safe)
_FIELDS = (
    "asin",
    "category",
    "query",
    "name",
    "product_category",
    "instruction_text",
    "attributes",
    "price_upper",
    "goal_options",
)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--num-products", type=int, default=1000, help="1000 (small) or all"
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=233,
        help="Must match the environment server's goal-generation seed",
    )
    args = ap.parse_args()

    sys.path.insert(0, str(WEBSHOP_ROOT))
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

    random.seed(args.seed)
    env = WebAgentTextEnv(observation_mode="text", num_products=args.num_products)
    goals = env.server.goals
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT, "w") as f:
        for session, g in enumerate(goals):
            row = {"session": session}
            for k in _FIELDS:
                row[k] = g.get(k) if isinstance(g, dict) else None
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"[webshop] wrote {n} goals -> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
