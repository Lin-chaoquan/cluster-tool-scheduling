"""同一发令轨迹分别用原始指令、适配器候选编号重放，逐步比对物理现场。"""
import unittest

from environment import ClusterToolEnv
from rl_adapter import RLAdapter
from tests.paired_path import paired_steps
from tests.test_batch_validation import CASES, fixed_steps
from tests.test_paired_path import EXPECTED


def fault_steps(times):
    """PM1 在 125 秒故障、150 秒恢复。两次都应打断等待，160 秒从 FOUP 重投。"""
    yield 25, {"EFEM": ("LOAD", "A")}
    yield 30, {"TMA": ("PICK", "LL-A")}
    yield 40, {"TMA": ("ROTATE", "PM1")}
    yield 245, {"TMA": ("PLACE", "PM1")}
    yield 130, {"TMA": ("PICK", "PM1")}
    yield 140, {"TMA": ("ROTATE", "LL-B")}
    yield 155, {"TMA": ("PLACE", "LL-B")}
    yield 155, {}
    yield 160, {"EFEM": ("EXIT", None)}

    route = ("PM2", "TBS-A.IN", "PM6", "TBS-B.OUT")
    now = 160
    for delay, actions in fixed_steps("A", times, first=True, last=True, route=route):
        if now == 160:
            actions = {"EFEM": ("RELOAD", "W01"), "TMA": ("ROTATE", "LL-A")}
        now += delay
        yield now, actions


class RLParityTests(unittest.TestCase):
    def replay(self, steps, **scenario):
        baseline = ClusterToolEnv(**scenario, check_invariants=True)
        adapter = RLAdapter(ClusterToolEnv(**scenario, check_invariants=True), auto_wait=False)
        _, info = adapter.reset()
        completions = stages = 0
        for until, commands in steps:
            candidates = info["candidates"]
            self.assertEqual(candidates, adapter.get_candidates())
            ids = {}
            for actor, available in baseline.get_actions().items():
                rows = candidates[actor]
                self.assertCountEqual([row["command"] for row in rows], available)
                if actor in commands:
                    ids[actor] = next(row["candidate_id"] for row in rows
                                      if row["command"] == commands[actor])
            raw, _, done, blocked, expected = baseline.step(commands, next_decision_at=until)
            _, _, finished, truncated, info = adapter.step(ids, next_decision_at=until)
            completions += info["interval"]["completed"]
            stages += len(info["interval"]["completed_stages"])
            self.assertEqual((finished, truncated), (done, blocked))
            for key in ("time", "dt", "reason"):
                self.assertEqual(info[key], expected[key], key)
            self.assertEqual(adapter.env.observe(), raw)
            if done:
                break
        else:
            self.fail("验收轨迹没有完成批次")

        self.assertEqual(adapter.env.get_logs(), baseline.get_logs())
        self.assertEqual(adapter.env.get_wafer_history(), baseline.get_wafer_history())
        self.assertEqual(adapter.env.get_metrics(), baseline.get_metrics())
        self.assertEqual((completions, stages), (len(scenario["batch"]), 2 * len(scenario["batch"])))
        return baseline.get_metrics()

    def test_full_batch_of_each_official_case(self):
        for case, (recipes, _) in CASES.items():
            with self.subTest(case=case):
                order = tuple(recipes)
                batch = {f"W{i + 1:02}": (order[i % len(order)], 0) for i in range(25)}
                metrics = self.replay(paired_steps(case), recipes=recipes, batch=batch)
                pair_s, last_s = EXPECTED[case][2:]
                self.assertEqual((metrics["completed"], metrics["makespan_s"]), (25, 12 * pair_s + last_s))

    def test_fault_return_reload_to_different_pm(self):
        recipes, _ = CASES["single"]
        metrics = self.replay(fault_steps(recipes["A"]), recipes=recipes,
                              batch={"W01": ("A", 0)}, faults=[("PM1", 125, 150)])
        self.assertEqual((metrics["fault_returns"], metrics["completed"], metrics["makespan_s"]),
                         (1, 1, 852))

    def test_unseen_fault_and_recovery_do_not_change_inputs(self):
        def snapshots(faults):
            adapter = RLAdapter(ClusterToolEnv(faults=faults), auto_wait=False)
            return adapter.reset(), adapter.step({}, next_decision_at=20)

        self.assertEqual(snapshots([]), snapshots([("PM1", 21, 40)]))
        self.assertEqual(snapshots([("PM1", 10, 30)]), snapshots([("PM1", 10, 60)]))
