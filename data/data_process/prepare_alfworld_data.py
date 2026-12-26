#!/usr/bin/env python
"""Build TreePPO parquet rows from an existing ALFWorld json_2.1.1 tree."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd

from environment.prompts.alfworld import SYSTEM_PROMPT


TASK_FAMILIES = {
    "pick_and_place_simple": "pick_and_place",
    "look_at_obj_in_light": "look_at_obj_in_light",
    "pick_clean_then_place_in_recep": "pick_clean_then_place",
    "pick_heat_then_place_in_recep": "pick_heat_then_place",
    "pick_cool_then_place_in_recep": "pick_cool_then_place",
    "pick_two_obj_and_place": "pick_two_obj_and_place",
}


def _read(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _goal(game: dict, trajectory: dict) -> str:
    grammar = game.get("grammar")
    if isinstance(grammar, str):
        try:
            entries = json.loads(grammar).get("task") or []
            if entries and entries[0].get("rhs"):
                return str(entries[0]["rhs"]).strip()
        except (json.JSONDecodeError, AttributeError):
            pass
    annotations = (trajectory.get("turk_annotations") or {}).get("anns") or []
    if annotations and annotations[0].get("task_desc"):
        return str(annotations[0]["task_desc"]).strip()
    return str(trajectory.get("task_type", "")).strip()


def build_split(root: Path, split: str) -> tuple[list[dict], Counter]:
    rows: list[dict] = []
    counts: Counter = Counter()
    split_root = root / split
    for trajectory_path in sorted(split_root.glob("*/trial_*/traj_data.json")):
        trial = trajectory_path.parent
        game_path = trial / "game.tw-pddl"
        if not game_path.is_file():
            continue
        trajectory, game = _read(trajectory_path), _read(game_path)
        raw_type = str(trajectory.get("task_type", "")).strip()
        if raw_type not in TASK_FAMILIES or not bool(game.get("solvable")):
            continue
        goal = _goal(game, trajectory)
        relative_game = str(game_path.relative_to(root))
        task_id = str(trajectory.get("task_id") or f"{split}:{relative_game}")
        index = len(rows)
        rows.append(
            {
                "id": f"alfworld_{split}_{index}",
                "question": goal,
                "golden_answers": [],
                "data_source": f"alfworld_{split}",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": goal},
                ],
                "ability": "embodied-planning",
                "reward_model": {
                    "ground_truth": {
                        "game": relative_game,
                        "task": goal,
                        "task_id": task_id,
                        "task_family": TASK_FAMILIES[raw_type],
                        "split": split,
                    },
                    "style": "alfworld_env",
                },
                "extra_info": {"index": index, "split": split, "task_id": task_id},
                "metadata": {
                    "source": "alfworld",
                    "task_family": TASK_FAMILIES[raw_type],
                },
            }
        )
        counts[TASK_FAMILIES[raw_type]] += 1
    return rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default=os.environ.get(
            "ALFWORLD_GAMES_ROOT",
            "data/alfworld/games",
        ),
    )
    parser.add_argument("--output-dir", default="data/alfworld")
    args = parser.parse_args()
    root = Path(args.input_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"ALFWorld json_2.1.1 root not found: {root}")
    output.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in ("train", "valid_seen", "valid_unseen"):
        rows, counts = build_split(root, split)
        path = output / f"{split}.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        stats[split] = {"rows": len(rows), "task_families": dict(counts)}
        print(f"[alfworld] {split}: {len(rows)} rows -> {path}")
    with (output / "stats.json").open("w", encoding="utf-8") as handle:
        json.dump({"games_root": str(root), "splits": stats}, handle, indent=2)


if __name__ == "__main__":
    main()
