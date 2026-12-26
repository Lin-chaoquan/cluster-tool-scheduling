"""从仓库根目录运行 python -m unittest visualization.test_policy。"""

from pathlib import Path
import unittest

from environment import ClusterToolEnv
from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from visualization.policy import choose


class DemonstrationPolicyTests(unittest.TestCase):
    def run_batch(self, env):
        result = run_episode(RLAdapter(env, auto_wait=False), choose, max_steps=1500)
        self.assertEqual(result["status"], "finished")
        metrics = result["metrics"]
        self.assertTrue(metrics["all_successful"])
        self.assertEqual(metrics["residence_violation_count"], 0)
        return metrics

    def test_default_batch_uses_all_chambers(self):
        metrics = self.run_batch(ClusterToolEnv(check_invariants=True))
        self.assertEqual(metrics["completed"], 25)
        self.assertTrue(all(metrics["pm_utilization"].values()))

    def test_fault_returns_and_reentry_for_both_stages(self):
        env = ClusterToolEnv(check_invariants=True, faults=[
            ("PM3", 300, 445), ("PM5", 440, 550),
        ])
        metrics = self.run_batch(env)
        self.assertEqual(metrics["processing_interruptions"], 2)
        self.assertEqual(metrics["fault_returns"], 2)
        self.assertEqual(metrics["pending_reentry_count"], 0)

    def test_mixed_recipes(self):
        fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/task1_mixed.json"
        self.assertEqual(self.run_batch(make_env(fixture))["completed"], 2)
