#!/usr/bin/env python
"""ALFWorld TextWorld HTTP service used by the GPU trainer."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException

from environment.alfworld.manager import AlfWorldEnvPool


app = FastAPI()
STATE = {"pool": None, "data_root": None, "max_episode_steps": 50, "workers": 1}


def _pool(n: int) -> AlfWorldEnvPool:
    pool = STATE["pool"]
    if pool is None:
        if STATE["workers"] > 1:
            from environment.alfworld.parallel_pool import ParallelAlfWorldEnvPool

            pool = ParallelAlfWorldEnvPool(
                n,
                data_root=str(STATE["data_root"]),
                max_episode_steps=int(STATE["max_episode_steps"]),
                workers=STATE["workers"],
            )
        else:
            pool = AlfWorldEnvPool(
                n,
                data_root=str(STATE["data_root"]),
                max_episode_steps=int(STATE["max_episode_steps"]),
            )
        STATE["pool"] = pool
    else:
        pool.resize(n)
    return pool


@app.get("/health")
def health():
    pool = STATE["pool"]
    return {
        "ok": True,
        "n": pool.n if pool else 0,
        "data_root": str(STATE["data_root"]),
        "workers": STATE["workers"],
    }


@app.post("/reset")
def reset(body: dict):
    games = body.get("games") or []
    if not games:
        raise HTTPException(400, "games must be non-empty")
    pool = _pool(len(games))
    observations = pool.reset(list(games), tasks=list(body.get("tasks") or []))
    return {
        "observations": observations,
        "tasks": pool.tasks,
        "raw_observations": pool.raw_observations,
        "available_actions": pool.available_actions,
    }


@app.post("/step")
def step(body: dict):
    pool = STATE["pool"]
    if pool is None:
        raise HTTPException(400, "call /reset first")
    result = pool.step(list(body.get("actions") or []), body.get("active_mask"))
    return {
        "observations": result.observations,
        "dones": result.dones,
        "valid_actions": result.valid_actions,
        "rewards": result.rewards,
        "final_rewards": pool.final_rewards,
        "raw_observations": pool.raw_observations,
        "available_actions": pool.available_actions,
        "actions": [str(info.get("action", "")) for info in result.infos],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8009)
    parser.add_argument(
        "--data-root", default=str(Path("data/alfworld/games").resolve())
    )
    parser.add_argument("--max-episode-steps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"ALFWorld data root does not exist: {root}")
    STATE.update(
        data_root=root,
        max_episode_steps=args.max_episode_steps,
        workers=max(1, args.workers),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
