"""CPU tests using small, deterministic examples. No models or simulators required."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from recipe.tree_ppo.tree_tools.mcts_branching import (
    GeneratedContinuation,
    MctsBranchingConfig,
    MctsBranchingPlugin,
    RolloutRecord,
)
from recipe.tree_ppo.tree_tools.mcts_branching.question_budget import (
    select_question_budget_nodes,
)
from recipe.tree_ppo.tree_tools.mcts_branching.targets import blended_critic_target


ROOT = Path(__file__).resolve().parents[1]


class FixedEncoder:
    """A and alias share a vector. All other distinct actions are orthogonal."""

    embed_dim = 4

    def encode(self, queries, **kwargs):
        indices = ["ABCD".index("A" if q == "alias" else q.upper()) for q in queries]
        return np.eye(self.embed_dim, dtype=np.float32)[indices]


class PrefixTreeTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def plugin(self, mode):
        cfg = MctsBranchingConfig(
            enabled=True,
            disk_root=str(Path(self.directory.name) / mode),
            match_mode=mode,
            sim_threshold=0.95,
        )
        plugin = MctsBranchingPlugin(cfg, encoder=FixedEncoder())
        plugin.begin_step()
        return plugin

    @staticmethod
    def trunk(actions, reward):
        return RolloutRecord(
            qid="q", question_text="example", search_queries=actions,
            final_return=reward, final_score=reward,
        )

    def test_shared_prefix_and_parent_scope(self):
        plugin = self.plugin("semantic")
        first, second, other = plugin.ingest_round1([
            self.trunk(["A", "B"], 1),
            self.trunk(["a", "C"], 0),
            self.trunk(["D", "B"], 1),
        ])
        self.assertEqual(first[1], second[1])
        self.assertNotEqual(first[2], other[2])
        node = plugin.tree_store.get_or_load("q").get(first[1])
        self.assertEqual((node.visit_count, node.value_mean), (2, 0.5))

    def test_semantic_matching_is_optional(self):
        for mode in ("semantic", "normalized"):
            with self.subTest(mode=mode):
                plugin = self.plugin(mode)
                a, b = plugin.ingest_round1([
                    self.trunk(["A"], 1), self.trunk(["alias"], 0)
                ])
                self.assertEqual(a[1] == b[1], mode == "semantic")

    def test_continuation_write_range_and_persistence(self):
        for mode in ("semantic", "normalized"):
            with self.subTest(mode=mode):
                plugin = self.plugin(mode)
                walk, = plugin.ingest_round1([self.trunk(["A", "B", "C"], 0)])
                branch = GeneratedContinuation(
                    qid="q", question_text="example", parent_node_id=walk[2],
                    parent_depth=2, full_search_queries=["A", "B", "D"],
                    final_return=1, final_score=1,
                )
                records, result = plugin.ingest_round2([branch])
                self.assertEqual(records[0].search_queries, ["D"])
                self.assertEqual(result.kept_walks[0][0], walk[2])
                plugin.end_step()
                tree = self.plugin(mode).tree_store.get_or_load("q")
                nodes = list(walk) + [result.kept_walks[0][-1]]
                self.assertEqual(
                    [(tree.get(n).visit_count, tree.get(n).value_sum) for n in nodes],
                    [(2, 1), (2, 1), (2, 1), (1, 0), (1, 1)],
                )
                for nid in walk[:3]:
                    node = tree.get(nid)
                    for outcome, expected in ((0, 0.2), (1, 0.8)):
                        target = blended_critic_target(
                            rollout_return=outcome, node_value_sum=node.value_sum,
                            node_visit_count=node.visit_count, owned_by_rollout=True,
                            current_weight=0.8, min_history_visits=1,
                        )
                        self.assertAlmostEqual(target, expected)


class TargetTest(unittest.TestCase):
    def target(self, count=3, total=2, owned=True, weight=0.8):
        return blended_critic_target(
            rollout_return=1, node_value_sum=total, node_visit_count=count,
            owned_by_rollout=owned, current_weight=weight, min_history_visits=1,
        )

    def test_exclude_own_return_once(self):
        self.assertAlmostEqual(self.target(), 0.9)
        self.assertAlmostEqual(self.target(owned=False), 0.8 + 0.2 * 2 / 3)

    def test_fallback_signal(self):
        self.assertIsNone(self.target(count=1, total=1))

    def test_invalid_weight(self):
        for weight in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                self.target(weight=weight)


class BudgetTest(unittest.TestCase):
    def allocate(self, n, fixed=0):
        return select_question_budget_nodes(
            [(str(i), "uid", "node", 1, 0, float(i)) for i in range(n)],
            mode="question_medium_two_rounds_root",
            root_sources={str(i): ("root", i) for i in range(n)},
            fixed_budget=fixed, rng=np.random.default_rng(42),
        )

    def test_joint_budget_and_remainder(self):
        for n in (1, 2, 3, 32, 256):
            with self.subTest(n=n):
                picks, info = self.allocate(n)
                by_task = Counter()
                for pick in picks:
                    by_task[int(pick.qid)] += pick.components["n_branches"]
                self.assertEqual(sum(by_task.values()), 4 * n)
                self.assertEqual(info["n_root_rollouts"], 2 * n)
                if n < 3:
                    self.assertEqual(set(by_task.values()), {4})
                else:
                    start = (n - n // 3) // 2
                    self.assertEqual({i for i, b in by_task.items() if b == 6},
                                     set(range(start, start + n // 3)))
                    self.assertEqual(list(by_task.values()).count(4), n % 3)

    def test_warmup_budget(self):
        picks, info = self.allocate(32, fixed=4)
        self.assertEqual(info["n_branches_total"], 128)
        self.assertTrue(all(p.components["question_budget"] == 4 for p in picks))


class LauncherTest(unittest.TestCase):
    def test_presets(self):
        for task, steps, warmup in (("search", 150, 25), ("alfworld", 150, 30),
                                    ("webshop", 120, 30)):
            for size in ("3B", "7B"):
                with self.subTest(task=task, size=size):
                    cmd = [sys.executable, str(ROOT / "train.py"), task, "--size", size,
                           "--dry-run"]
                    if size == "7B":
                        cmd += ["--critic", str(ROOT / "example-3B")]
                    cfg = json.loads(subprocess.check_output(cmd))
                    trainer = cfg["trainer"]
                    model = cfg["actor_rollout_ref"]
                    trunks = 2 if task == "search" else 4
                    self.assertEqual(model["rollout"]["warmup_n_agent"], trunks)
                    self.assertEqual(model["rollout"]["n_agent"], trunks)
                    self.assertEqual(trainer["warmup_extra_rollouts"], 4)
                    self.assertEqual(model["actor"]["entropy_coeff"],
                                     0.001 if task == "search" else 0.0)
                    self.assertEqual(cfg["task"], task)
                    self.assertEqual(trainer["total_training_steps"], steps + 1)
                    self.assertEqual(trainer["critic_warmup"], warmup + 1)
                    self.assertIn(size, cfg["actor_rollout_ref"]["model"]["path"])
                    self.assertIn("3B", cfg["turn_critic"]["model_path"])


if __name__ == "__main__":
    unittest.main()
