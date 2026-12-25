"""验证统计和事件日志在不同决策时刻的快照。"""
import unittest

from environment import ClusterToolEnv
from environment.metrics import get_metrics
from tests.single_path import verify_path


class MetricsTests(unittest.TestCase):
    def test_overlapping_commands_and_results_have_matching_ids(self):
        env = ClusterToolEnv(batch={"W": ("single", 0)})
        env.step({"EFEM": ("LOAD", "single"), "TMA": ("ROTATE", "PM1")}, next_decision_at=25)
        logged = [entry for entry in env.get_logs() if "action_id" in entry]
        self.assertEqual([(entry["event"], entry["action_id"]) for entry in logged], [
            ("LOAD", 1), ("ROTATE", 2), ("rotation_completed", 2), ("placement", 1), ("transfer", 1),
        ])
        self.assertEqual((logged[0]["source_id"], logged[0]["destination_id"]), ("FOUP", "LL-A"))
        self.assertEqual([entry["wafer_id"] for entry in logged], ["W", None, None, "W", "W"])
        self.assertEqual(env.get_progress()["status"], "rotation_required")
        history = env.get_wafer_history()
        history["W"]["entered_at_s"] = -1
        self.assertEqual(env.get_wafer_history()["W"]["entered_at_s"], 0)

    def test_batch_clock_stops_for_metrics_before_lock_reset(self):
        env = ClusterToolEnv(batch={"W": ("single", 0)}, check_invariants=True)
        actual = verify_path(env, "single", "PM2", "PM6")
        self.assertTrue(actual["all_successful"])
        self.assertEqual(env.get_progress()["status"], "finished")
        self.assertFalse(any(env.get_actions().values()))
        env.simulator.advance_to(800)
        self.assertEqual(env.get_metrics(), actual)
        self.assertEqual([row["time"] for row in env.get_logs() if row["event"] == "batch_completed"], [692])

    def test_zero_time_and_unfinished_processing(self):
        env = ClusterToolEnv(batch={"W": ("single", 0)})
        initial = env.get_metrics()
        self.assertEqual(initial["wph"], 0)
        self.assertEqual(initial["pm_utilization"], {f"PM{index}": 0 for index in range(1, 10)})
        env.step({"EFEM": ("LOAD", "single")}, next_decision_at=25)
        env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=30)
        env.step({"TMA": ("ROTATE", "PM2")}, next_decision_at=40)
        env.step({"TMA": ("PLACE", "PM2")}, next_decision_at=47.5)
        metrics = env.get_metrics()
        self.assertEqual(metrics, get_metrics(env.simulator))
        self.assertAlmostEqual(metrics["pm_utilization"]["PM2"], 2.5 / 47.5)
        self.assertIsNone(metrics["makespan_s"])
        self.assertEqual(initial["pm_utilization"]["PM2"], 0)

    def test_log_snapshot_is_detached(self):
        env = ClusterToolEnv()
        env.step({"EFEM": ("LOAD", "single")})
        logs = env.get_logs()
        logs[0]["event"] = "changed"
        self.assertNotEqual(env.get_logs()[0]["event"], "changed")
        logs.clear()
        self.assertTrue(env.get_logs())
