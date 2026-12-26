"""Persistent process shards for CPU-bound ALFWorld reset and step operations."""

from __future__ import annotations
import multiprocessing as mp
import traceback
from environment.alfworld.manager import AlfWorldEnvPool
from environment.base import EnvStep


def _worker(conn, data_root, max_episode_steps):
    pool = AlfWorldEnvPool(0, data_root=data_root, max_episode_steps=max_episode_steps)
    try:
        while True:
            command, payload = conn.recv()
            if command == "close":
                break
            try:
                if command == "reset":
                    result = pool.reset(**payload)
                elif command == "step":
                    result = pool.step(**payload)
                else:
                    raise ValueError(command)
                conn.send(
                    (
                        True,
                        result,
                        {
                            k: getattr(pool, k)
                            for k in (
                                "final_rewards",
                                "tasks",
                                "raw_observations",
                                "available_actions",
                            )
                        },
                    )
                )
            except BaseException:
                conn.send((False, traceback.format_exc(), {}))
    except EOFError:
        pass
    finally:
        for game in pool._games:
            if game.env is not None:
                game.env.close()
        conn.close()


class ParallelAlfWorldEnvPool:
    def __init__(self, n, *, data_root, max_episode_steps=30, workers=16):
        self.n = n
        self.workers = workers
        self.context = mp.get_context("spawn")
        self.shards = []
        self.data_root = data_root
        self.max_episode_steps = max_episode_steps
        self.ranges = []
        self.final_rewards = []
        self.tasks = []
        self.raw_observations = []
        self.available_actions = []

    def resize(self, n):
        self.n = n

    def _collect(self):
        outputs = []
        states = {
            k: []
            for k in ("final_rewards", "tasks", "raw_observations", "available_actions")
        }
        for (conn, proc), _ in zip(self.shards, self.ranges):
            if not conn.poll(600):
                raise TimeoutError(f"ALFWorld shard {proc.pid} timed out")
            ok, result, state = conn.recv()
            if not ok:
                raise RuntimeError(result)
            outputs.append(result)
            for key in states:
                states[key].extend(state[key])
        for key, value in states.items():
            setattr(self, key, value)
        return outputs

    def reset(self, games, tasks=None):
        self.n = len(games)
        count = min(self.workers, self.n)
        while len(self.shards) < count:
            parent, child = self.context.Pipe()
            proc = self.context.Process(
                target=_worker,
                args=(child, self.data_root, self.max_episode_steps),
                daemon=True,
            )
            proc.start()
            child.close()
            self.shards.append((parent, proc))
        self.ranges = [
            (i * self.n // count, (i + 1) * self.n // count) for i in range(count)
        ]
        tasks = tasks or [""] * self.n
        for (conn, _), (a, b) in zip(self.shards, self.ranges):
            conn.send(("reset", {"games": games[a:b], "tasks": tasks[a:b]}))
        return [obs for group in self._collect() for obs in group]

    def step(self, actions, active_mask=None):
        if len(actions) != self.n:
            raise ValueError("Action batch size mismatch")
        mask = active_mask if active_mask is not None else [1] * self.n
        if len(mask) != self.n:
            raise ValueError("Mask size mismatch")
        for (conn, _), (a, b) in zip(self.shards, self.ranges):
            conn.send(("step", {"actions": actions[a:b], "active_mask": mask[a:b]}))
        results = self._collect()
        return EnvStep(
            *[
                [x for r in results for x in getattr(r, k)]
                for k in ("observations", "dones", "valid_actions", "rewards", "infos")
            ]
        )

    def close(self):
        for conn, proc in self.shards:
            if proc.is_alive():
                conn.send(("close", {}))
        for conn, proc in self.shards:
            proc.join(5)
            if proc.is_alive():
                proc.terminate()
                proc.join(2)
            conn.close()
