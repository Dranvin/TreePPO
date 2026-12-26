import argparse
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


from environment.webshop.manager import WebShopEnvPool

app = Flask(__name__)
_STATE = {"pool": None, "num_products": 1000, "seed": 233}


def _pool_for(n: int) -> WebShopEnvPool:
    pool = _STATE["pool"]
    if pool is None:
        os.environ["WEBSHOP_SEED"] = str(_STATE["seed"])
        pool = WebShopEnvPool(n, num_products=_STATE["num_products"])
        _STATE["pool"] = pool
    else:
        # Tree rollouts use different row counts for initial, expansion and
        # selected-leaf batches. Reuse the already-loaded catalog/server and
        # only grow/shrink lightweight browser states.
        pool.resize(n)
    return pool


@app.post("/reset")
def reset():
    sessions = request.get_json(force=True)["sessions"]
    pool = _pool_for(len(sessions))
    obs = pool.reset(sessions)
    return jsonify(
        {
            "observations": obs,
            "tasks": list(pool.tasks),
            "raw_observations": list(pool.raw_observations),
            "available_actions": list(pool.available_actions),
        }
    )


@app.post("/step")
def step():
    body = request.get_json(force=True)
    pool = _STATE["pool"]
    if pool is None:
        return jsonify({"error": "call /reset first"}), 400
    es = pool.step(body["actions"], active_mask=body.get("active_mask"))
    return jsonify(
        {
            "observations": es.observations,
            "dones": es.dones,
            "valid_actions": es.valid_actions,
            "rewards": es.rewards,
            "final_rewards": list(pool.final_rewards),
            "raw_observations": list(pool.raw_observations),
            "available_actions": list(pool.available_actions),
            "actions": [str(info.get("action", "")) for info in es.infos],
        }
    )


@app.get("/health")
def health():
    pool = _STATE["pool"]
    return jsonify(
        {
            "ok": True,
            "n": (pool.n if pool else 0),
            "num_products": _STATE["num_products"],
            "seed": _STATE["seed"],
            "goal_mode": "synthetic",
        }
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--num-products", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=233)
    args = ap.parse_args()
    _STATE["num_products"] = args.num_products
    _STATE["seed"] = args.seed
    print(
        f"[webshop-server] starting on {args.host}:{args.port} (num_products={args.num_products})",
        flush=True,
    )
    app.run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()
