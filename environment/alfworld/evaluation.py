"""TreePPO_multi validation task schedule (128 independent TextWorld iterators)."""

from pathlib import Path
import json
import numpy as np


def reference_game_order():
    path = Path(__file__).with_name("valid_seen.json")
    return json.loads(path.read_text())["games"]


def validation_games(round_index, games=None, *, count=128, seed=1000):
    """Equivalent to env.seed(seed+i) followed by round_index+1 resets.

    TextWorld shuffles once at seed(), then once after each complete cycle.
    Workers are independent, so different workers can select the same game.
    """
    games = list(reference_game_order() if games is None else games)
    if not games or round_index < 0 or count <= 0:
        raise ValueError("nonempty games, nonnegative round, positive count required")
    selected = []
    for worker in range(count):
        rng = np.random.RandomState(seed + worker)
        order = list(games)
        for _ in range(round_index // len(order) + 1):
            rng.shuffle(order)
        selected.append(order[round_index % len(order)])
    return selected


def validation_indices(dataset, round_index):
    """Map the pinned reference order onto actual parquet game identities."""
    from environment.alfworld.replay import extract_alfworld_game

    mapping = {}
    for i, value in enumerate(dataset.dataframe["reward_model"]):
        game, _ = extract_alfworld_game(value)
        # Exports can contain a relative path or an absolute data-root path.
        key = "valid_seen/" + game.split("valid_seen/", 1)[-1]
        if key in mapping:
            raise ValueError(f"duplicate validation game: {key}")
        mapping[key] = i
    games = validation_games(round_index)
    return [mapping[g] for g in games], games
