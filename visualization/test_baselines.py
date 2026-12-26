"""可视化基线使用与 benchmark 相同的策略接口。"""
from pathlib import Path
import unittest

from environment import ClusterToolEnv
from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from visualization.baselines import fifo, spt


def starts(env):
    return [(e["wafer_id"], e["device_id"]) for e in env.get_logs()
            if e["event"] == "processing_started"]


class BaselineTests(unittest.TestCase):
    def run_batch(self, env, policy):
        result = run_episode(RLAdapter(env, auto_wait=False), policy, max_steps=1500)
        self.assertEqual(result["status"], "finished")
        self.assertTrue(result["metrics"]["all_successful"])
        self.assertEqual(result["metrics"]["residence_violation_count"], 0)
        return result["metrics"]

    def test_default_serial_and_parallel(self):
        serial, parallel = make_env(), make_env()
        a = self.run_batch(serial, fifo)
        b = self.run_batch(parallel, spt)
        self.assertEqual((a["completed"], b["completed"]), (25, 25))
        # 工时相同，按候选顺序打破平局。第二片在并行模式下提前进入另一腔。
        self.assertEqual(starts(serial)[:2], [("W01", "PM1"), ("W01", "PM5")])
        self.assertEqual(starts(parallel)[:2], [("W01", "PM1"), ("W02", "PM2")])
        self.assertLess(b["makespan_s"], a["makespan_s"])

    def test_shortest_recipe_and_compatible_chambers(self):
        case = dict(version=1, recipes={
            "A": [200, 200, 200, 200, 300, 300, 300, 300, 300],
            "B": [240, 150, 0, 190, 350, 0, 220, 270, 290],
        }, batch={"W1": ["A", 0], "W2": ["B", 0]})
        serial, parallel = make_env(case), make_env(case)
        self.run_batch(serial, fifo)
        self.run_batch(parallel, spt)
        self.assertEqual(starts(serial)[0], ("W1", "PM1"))
        self.assertEqual(starts(parallel)[0], ("W2", "PM2"))
        self.assertIn(("W2", "PM7"), starts(parallel))

    def test_mixed_release_and_fault_reentry(self):
        fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/task1_mixed.json"
        for policy in (fifo, spt):
            with self.subTest(policy=policy.__name__):
                self.assertEqual(self.run_batch(make_env(fixture), policy)["completed"], 2)
                env = ClusterToolEnv(batch={"W1": ("single", 0), "W2": ("single", 0)},
                                     faults=[("PM1", 100, 160), ("PM5", 530, 580)],
                                     check_invariants=True)
                metrics = self.run_batch(env, policy)
                self.assertEqual(metrics["processing_interruptions"], 2)
                self.assertEqual(metrics["fault_returns"], 2)
                self.assertEqual(metrics["pending_reentry_count"], 0)

    def test_masks_and_wait(self):
        adapter = RLAdapter(make_env())
        obs, info = adapter.reset()
        rows = info["candidates"]["EFEM"]
        for policy in (fifo, spt):
            for allowed in ("WAIT", "LOAD"):
                mask = [r["command"][0] == allowed for r in rows]
                choice = policy(obs, "EFEM", rows, mask, {})
                self.assertTrue(mask[choice])
