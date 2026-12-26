"""以现有设备回归轨迹核对可视化时段。"""
import unittest

from evaluation.scenario import make_env
from tests.paired_path import paired_steps
from tests.test_batch_validation import CASES
from tests.test_rl_parity import fault_steps
from tests.test_simulator import load_first_wafer_into_pm1
from visualization.timeline import build_timeline


def intervals(bars, device):
    return [(b["kind"], b["start"], b["end"]) for b in bars if b["device"] == device]


class TimelineTests(unittest.TestCase):
    def test_dual_slot_batch_and_action_pairs(self):
        env = make_env(dict(version=1, recipes=CASES["single"][0],
                            batch={f"W{i}": ["A", 0] for i in range(25)}))
        for until, actions in paired_steps("single"):
            env.step(actions, next_decision_at=until)
        logs = env.get_logs()
        metrics = env.get_metrics()
        now = metrics["makespan_s"]
        bars = build_timeline(logs, now)
        self.assertEqual(intervals(bars, "LL-A")[:4], [
            ("wait", 15, 30), ("pressure", 30, 40), ("wait", 40, 45), ("wait", 45, 85)])
        pressure = next(b for b in bars if b["device"] == "LL-A" and b["kind"] == "pressure")
        self.assertEqual(pressure["wafers"], ["W0", "W1"])
        self.assertEqual(intervals(bars, "TBS-A.IN")[:2], [("buffer", 280, 330), ("wait", 330, 335)])
        self.assertEqual(intervals(bars, "TBS-A.OUT")[:2], [("buffer", 670, 672), ("wait", 672, 677)])
        self.assertEqual(intervals(bars, "EFEM")[:2], [("transfer", 0, 12), ("transfer", 12, 15)])
        self.assertEqual([b["action_id"] for b in bars if b["device"] == "EFEM"][:2], [1, 1])
        last_end = {}
        for b in bars:
            self.assertLessEqual(last_end.get(b["device"], 0), b["start"])
            self.assertLessEqual(b["start"], b["end"])
            self.assertLessEqual(b["end"], now)
            last_end[b["device"]] = b["end"]
        for pm, utilization in metrics["pm_utilization"].items():
            busy = sum(end - start for kind, start, end in intervals(bars, pm)
                       if kind in ("process", "clean"))
            self.assertAlmostEqual(busy / now, utilization)

    def test_interruption_deferred_cleaning_and_history_cutoff(self):
        recipes = CASES["single"][0]
        env = make_env(dict(version=1, recipes=recipes, batch={"W01": ["A", 0]},
                            faults=[["PM1", 125, 150]]))
        for until, commands in fault_steps(recipes["A"]):
            env.step(commands, next_decision_at=until)
        logs = env.get_logs()
        partial = build_timeline(logs, 100.5)
        self.assertEqual(intervals(partial, "PM1"), [("process", 45, 100.5)])
        self.assertTrue(next(b for b in partial if b["device"] == "PM1")["open"])
        bars = build_timeline(logs, 852)
        self.assertEqual(intervals(bars, "PM1"), [
            ("process", 45, 125), ("fault", 125, 130), ("fault", 130, 150), ("clean", 150, 200)])
        self.assertEqual(intervals(bars, "PM2")[0], ("process", 205, 405))
        self.assertEqual(logs, env.get_logs())

    def test_recovery_preserves_remaining_cleaning_and_wafer(self):
        env = make_env()
        load_first_wafer_into_pm1(env.simulator)
        env.step({}, next_decision_at=245)
        env.step({"TMA": ("PICK", "PM1")}, next_decision_at=270)
        env.set_fault("PM1")
        env.step({}, next_decision_at=284)
        env.set_fault("PM1", False)
        env.step({}, next_decision_at=315)
        bars = build_timeline(env.get_logs(), 315)
        self.assertEqual(intervals(bars, "PM1"), [
            ("process", 45, 245), ("wait", 245, 250), ("clean", 250, 270),
            ("fault", 270, 284), ("clean", 284, 314)])
        self.assertTrue(all(b["wafers"] == ["W01"] for b in bars if b["device"] == "PM1"))

    def test_fault_at_completion_keeps_wafer_available(self):
        env = make_env()
        load_first_wafer_into_pm1(env.simulator)
        env.step({}, next_decision_at=245)
        env.set_fault("PM1")
        env.step({}, next_decision_at=253)
        env.set_fault("PM1", False)
        env.step({"TMA": ("PICK", "PM1")}, next_decision_at=255)
        bars = build_timeline(env.get_logs(), 255)
        self.assertEqual(intervals(bars, "PM1"), [
            ("process", 45, 245), ("fault", 245, 253), ("wait", 253, 255)])
        self.assertEqual(intervals(bars, "TMA")[-1], ("transfer", 253, 255))
        self.assertTrue(all(b["open"] for b in bars if b["end"] == 255))
