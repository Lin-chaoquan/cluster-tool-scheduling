"""用外部指定的轨迹验证阻塞诊断。诊断不能代替发令、改变取放条件或偷看故障表。"""
import unittest

from environment import ClusterToolEnv
from simulator import ClusterToolSimulator


class ProgressTests(unittest.TestCase):
    def test_boot_and_first_ordinary_event(self):
        env = ClusterToolEnv(check_invariants=True)
        obs, info = env.reset()
        self.assertEqual(info["rules"]["LL"]["initial"], {"LL-A": "ATM", "LL-B": "ATM"})
        self.assertEqual(obs["devices"]["LL-A"]["state"], "ATMOSPHERIC")
        self.assertEqual(obs["devices"]["LL-B"]["state"], "PUMPING_DOWN")
        self.assertEqual(info["progress"]["status"], "pending_event")
        with self.assertRaisesRegex(ValueError, "自动切压"):
            env.simulator.switch_load_lock("LL-A")
        obs, *_, info = env.step({})
        self.assertEqual((info["time"], info["reason"]), (10, "event"))
        self.assertEqual(obs["devices"]["LL-B"]["state"], "VACUUM")
        self.assertEqual(info["progress"]["status"], "action_available")
        manual = ClusterToolSimulator(auto_cycle=False)
        self.assertTrue(all(lock.is_atmospheric for lock in manual.load_locks.values()))

    def test_direct_and_indirect_transfer_are_distinct(self):
        env = ClusterToolEnv(batch={"one": ("single", 0)}, check_invariants=True)
        _, _, _, _, info = env.step(
            {"EFEM": ("LOAD", "single"), "TMA": ("ROTATE", "PM1")}, next_decision_at=25,
        )
        self.assertEqual(info["progress"]["status"], "rotation_required")
        self.assertEqual(env.get_progress(), info["progress"])
        before = env.get_logs()
        with self.assertRaises(ValueError):
            env.step({})
        self.assertEqual(env.get_logs(), before)
        *_, info = env.step({"TMA": ("ROTATE", "LL-A")})
        self.assertEqual(info["progress"]["status"], "action_available")
        self.assertIn(("PICK", "LL-A"), info["candidates"]["TMA"])

    @staticmethod
    def two_wafers(*, alternate=False, faults=()):
        """TMA 持第二片，第一片占用 PM1。没有备用腔时双方互等。"""
        times = [100, 100 if alternate else 0, 0, 0, 10, 0, 0, 0, 0]
        env = ClusterToolEnv(recipes={"A": times}, batch={"w1": ("A", 0), "w2": ("A", 0)},
                             faults=faults, check_invariants=True)
        for end, actions in [
            (25, {"EFEM": ("LOAD_LAST", "A")}),
            (30, {"TMA": ("PICK", "LL-A")}),
            (40, {"TMA": ("ROTATE", "PM1")}),
            (45, {"TMA": ("PLACE", "PM1")}),
            (70, {"EFEM": ("LOAD", "A"), "TMA": ("ROTATE", "LL-A")}),
            (85, {"TMA": ("PICK", "LL-A")}),
        ]:
            env.step(actions, next_decision_at=end)
        return env

    def test_complete_and_expire_before_reporting_a_closed_wait(self):
        env = self.two_wafers()
        self.assertEqual(env.get_progress()["status"], "pending_event")
        *_, info = env.step({})
        self.assertEqual(info["time"], 145)
        self.assertEqual(info["progress"]["status"], "pending_event")  # 尚有驻留事件
        *_, info = env.step({})
        self.assertEqual(info["reason"], "damage")
        self.assertEqual(info["progress"]["closed_groups"], [["PM1", "TMA"]])
        before = env.observe()
        _, _, done, truncated, info = env.step({})
        self.assertEqual((done, truncated, info["dt"], info["reason"]), (False, True, 0, "blocked"))
        self.assertEqual(env.get_logs()[-1]["reason"], "blocked")
        self.assertEqual(info["progress"]["unfinished_wafer_ids"], ["w1", "w2"])
        self.assertEqual(info["progress"]["waiting_for"], {"TMA": ["PM1"], "PM1": ["TMA"]})
        self.assertEqual(env.observe(), before)
        self.assertIsNone(env.get_metrics()["makespan_s"])
        self.assertIn(("ROTATE", "PM1"), env.get_actions()["TMA"])

    def test_alternate_destination_or_recovery_prevents_false_deadlock(self):
        env = self.two_wafers(alternate=True)
        env.step({}, next_decision_at=180)
        self.assertEqual(env.get_progress()["status"], "rotation_required")
        env.set_fault("PM2")
        report = env.get_progress()
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["waiting_for"]["TMA"], ["PM1", "PM2"])
        self.assertEqual(report["closed_groups"], [])  # PM2 恢复即可解开
        env.set_fault("PM2", False)
        self.assertEqual(env.get_progress()["status"], "rotation_required")

    def test_hidden_fault_does_not_change_quiescent_diagnosis(self):
        normal = self.two_wafers()
        future = self.two_wafers(faults=[("PM4", 200, 220)])
        for env in (normal, future):
            env.step({}, next_decision_at=180)
        self.assertEqual(future.get_progress(), normal.get_progress())
        self.assertEqual(normal.step({}), future.step({}))
        # 外部仍可明确给出等待时刻，故障到达才产生通知。
        *_, info = future.step({}, next_decision_at=215.5)
        self.assertEqual((info["time"], info["reason"]), (200, "fault"))
        self.assertEqual(info["progress"]["status"], "pending_event")
        *_, info = future.step({})
        self.assertEqual((info["time"], info["reason"]), (220, "recovery"))
