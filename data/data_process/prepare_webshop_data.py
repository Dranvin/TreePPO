#!/usr/bin/env python
"""Build WebShop train/val parquets from goals.jsonl (stage 2/2 of WebShop data prep).

Runs in the *searchrl* env (py3.10 + pyarrow). Reads data/webshop/goals.jsonl
(produced by webshop_export_goals.py in the webshop env) and emits Tree-PPO-format
parquets matching the search schema, so the same dataloader consumes both.

    python data/data_process/prepare_webshop_data.py [--val-size 256] [--seed 42]

WebShop reward is paid by the env at click[Buy Now], not by a text-match reward
manager. So each row's reward_model.ground_truth carries the `session` index
(the rollout calls env.reset(session=...) to put the agent on that goal) plus the
goal JSON for logging; `style="webshop_env"` tells the trainer to read reward
from the env rather than score text.
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]  # data/data_process/ -> repo root
GOALS = REPO / "data" / "webshop" / "goals.jsonl"
OUT_DIR = REPO / "data" / "webshop"

# single source of truth for the action-space system prompt the agent is trained with.
import sys

sys.path.insert(0, str(REPO))
from environment.prompts.webshop import SYSTEM_PROMPT as WEBSHOP_SYSTEM_PROMPT


def build_row(goal: dict, idx: int, split: str) -> dict:
    """One goal dict (from goals.jsonl) -> a Tree-PPO parquet row."""
    session = int(goal["session"])
    instruction = str(goal.get("instruction_text") or "").strip()
    # keep the goal (minus session) as a json string -> robust, schema-stable column
    goal_payload = {k: v for k, v in goal.items() if k != "session"}
    return {
        "id": f"webshop_{session}",
        "question": instruction,
        "golden_answers": [],  # n/a for webshop (reward comes from the env)
        "data_source": "webshop",
        "prompt": [
            {"role": "system", "content": WEBSHOP_SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        "ability": "web-navigation",
        "reward_model": {
            "ground_truth": {
                "session": session,
                "goal": json.dumps(goal_payload, ensure_ascii=False),
            },
            "style": "webshop_env",
        },
        "extra_info": {"index": idx, "split": split, "session": session},
        "metadata": {"source": "webshop"},
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--val-size",
        type=int,
        default=256,
        help="held-out goals for val (rest -> train)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not GOALS.exists():
        raise FileNotFoundError(
            f"{GOALS.relative_to(REPO)} missing — run stage 1 first:\n"
            f"  JAVA_HOME=... python data/data_process/webshop_export_goals.py"
        )
    goals = [json.loads(l) for l in GOALS.read_text().splitlines() if l.strip()]
    order = list(range(len(goals)))
    random.Random(args.seed).shuffle(order)
    val_idx = set(order[: args.val_size])

    train_rows, val_rows = [], []
    for i, gi in enumerate(order):
        split = "val" if gi in val_idx else "train"
        (val_rows if split == "val" else train_rows).append(
            build_row(goals[gi], i, split)
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        out = OUT_DIR / f"{name}.parquet"
        pd.DataFrame(rows).to_parquet(out, index=False)
        print(f"[webshop] {name}: {len(rows)} rows -> {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
