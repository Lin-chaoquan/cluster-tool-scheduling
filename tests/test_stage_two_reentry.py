"""二阶段加工中断后，经两次完整交接回路，换腔重投并正常回盒。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from simulator.config import load_config


class StageTwoReentryTests(unittest.TestCase):
    def advance(self, env, until, **actions):
        obs, _, done, blocked, info = env.step(actions, next_decision_at=until)
        self.assertFalse(blocked)
        self.assertEqual(info["time"], until)
        self.assertEqual(done, info["reason"] == "finished")
        return obs["devices"]

    def prepare_reentry(self, policy):
        """PM6 完整加工 300 秒，在加工 50 秒后故障。重投目标 PM7 只需 100 秒。"""
        config, _, _ = load_config()
        config["PM"]["processing_fault"] = policy
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "devices.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        env = ClusterToolEnv(config=path, recipes={"R": [200, 0, 0, 0, 0, 300, 100, 0, 0]},
                             batch={"W": ("R", 0)}, faults=[("PM6", 385, 395)], check_invariants=True)
        self.advance(env, 25, EFEM=("LOAD", "R"))
        self.advance(env, 30, TMA=("PICK", "LL-A"))
        self.advance(env, 40, TMA=("ROTATE", "PM1"))
        self.advance(env, 245, TMA=("PLACE", "PM1"))
        self.advance(env, 250, TMA=("PICK", "PM1"))
        self.advance(env, 260, TMA=("ROTATE", "TBS-A.IN"))
        self.advance(env, 265, TMA=("PLACE", "TBS-A.IN"))
        self.advance(env, 315, TMA=("ROTATE", "TBS-B.OUT"))
        self.advance(env, 320, TMB=("PICK", "TBS-A.IN"))
        self.advance(env, 330, TMB=("ROTATE", "PM6"))
        obs, _, _, _, info = env.step({"TMB": ("PLACE", "PM6")}, next_decision_at=635)
        self.assertEqual((info["time"], info["reason"]), (385, "fault"))
        self.assertEqual(obs["devices"]["PM6"]["state"], "AWAITING_RETURN")
        wafer = env.get_wafer_history()["W"]
        self.assertEqual((wafer["completed_stages"], wafer["interrupted_stage"]), (1, 2))
        self.assertEqual((wafer["interrupted_pm_id"], wafer["remaining_processing_s"]), ("PM6", 250))
        self.assertTrue(wafer["return_required"])
        self.assertIsNone(wafer["residence_deadline_s"])

        # 先回盒。故障中取片产生一项完整 WLC，恢复后才开始清洁。
        devices = self.advance(env, 390, TMB=("PICK", "PM6"))
        self.assertEqual(devices["PM6"]["state"], "CLEANING_PAUSED")
        self.assertNotIn(("ROTATE", "PM7"), env.get_actions()["TMB"])
        devices = self.advance(env, 395, TMB=("ROTATE", "TBS-B.OUT"))
        self.assertEqual(devices["PM6"]["scheduled_end_at_s"], 445)
        self.advance(env, 400)
        self.advance(env, 407, TMB=("PLACE", "TBS-B.OUT"))
        self.advance(env, 412, TMA=("PICK", "TBS-B.OUT"), TMB=("ROTATE", "TBS-A.IN"))
        self.advance(env, 422, TMA=("ROTATE", "LL-B"))
        self.advance(env, 437, TMA=("PLACE", "LL-B"))
        devices = self.advance(env, 442, EFEM=("EXIT", None))
        self.assertEqual(devices["FOUP"]["reentry_wafer_ids"], ["W"])
        self.assertEqual(env.get_metrics()["completed"], 0)
        self.assertIsNone(env.get_metrics()["makespan_s"])
        self.assertNotIn(("LOAD", "R"), env.get_actions()["EFEM"])

        # 重投仍需进片锁腔切压和完整进片缓冲，不能重复第一道加工。
        self.advance(env, 467, EFEM=("RELOAD", "W"), TMA=("ROTATE", "LL-A"))
        self.advance(env, 472, TMA=("PICK", "LL-A"))
        self.assertNotIn(("ROTATE", "PM1"), env.get_actions()["TMA"])
        self.advance(env, 482, TMA=("ROTATE", "TBS-A.IN"))
        self.advance(env, 487, TMA=("PLACE", "TBS-A.IN"))
        self.advance(env, 536, TMA=("ROTATE", "TBS-B.OUT"))
        self.assertNotIn(("PICK", "TBS-A.IN"), env.get_actions()["TMB"])
        self.advance(env, 537)
        self.advance(env, 542, TMB=("PICK", "TBS-A.IN"))
        self.assertNotIn(("ROTATE", "PM6"), env.get_actions()["TMB"])
        self.advance(env, 552, TMB=("ROTATE", "PM7"))
        return env

    def test_reentry_at_another_pm_then_return_as_finished(self):
        for policy, duration in (("restart", 100), ("resume", 250)):
            with self.subTest(policy=policy):
                env = self.prepare_reentry(policy)
                devices = self.advance(env, 557, TMB=("PLACE", "PM7"))
                self.assertEqual(devices["PM7"]["processing_duration_s"], duration)
                self.assertIsNone(env.get_wafer_history()["W"]["interrupted_stage"])
                finished = 557 + duration
                self.advance(env, finished)
                self.advance(env, finished + 5, TMB=("PICK", "PM7"))
                self.advance(env, finished + 15, TMB=("ROTATE", "TBS-B.OUT"))
                self.advance(env, finished + 22, TMB=("PLACE", "TBS-B.OUT"))
                self.advance(env, finished + 27, TMA=("PICK", "TBS-B.OUT"))
                self.advance(env, finished + 37, TMA=("ROTATE", "LL-B"))
                self.advance(env, finished + 52, TMA=("PLACE", "LL-B"))
                devices = self.advance(env, finished + 57, EFEM=("EXIT", None))
                self.assertEqual(devices["FOUP"]["reentry_wafer_ids"], [])
                self.assertEqual(devices["FOUP"]["resident_wafer_ids"], ["W"])
                wafer = env.get_wafer_history()["W"]
                self.assertEqual((wafer["entered_at_s"], wafer["processing_started_at_s"]), (0, 45))
                self.assertEqual((wafer["interruption_count"], wafer["reentry_count"]), (1, 1))
                self.assertEqual(wafer["last_return_to_foup_at_s"], 442)
                self.assertEqual(wafer["processing_completed_at_s"], finished)
                self.assertEqual(wafer["returned_at_s"], finished + 57)
                self.assertIsNone(wafer["damage_reason"])
                metrics = env.get_metrics()
                self.assertTrue(metrics["all_successful"])
                self.assertEqual((metrics["total"], metrics["completed"]), (1, 1))
                self.assertEqual(metrics["makespan_s"], finished + 57)
                self.assertEqual(metrics["residence_violation_count"], 0)
                self.assertAlmostEqual(metrics["pm_utilization"]["PM6"], 100 / (finished + 57))

    def test_new_pm_fails_during_reentry_placement(self):
        env = self.prepare_reentry("resume")
        self.advance(env, 554, TMB=("PLACE", "PM7"))
        env.set_fault("PM7")
        devices = self.advance(env, 557)
        self.assertEqual(devices["TMB"]["held_wafer_id"], "W")
        self.assertIsNone(devices["PM7"]["current_wafer_id"])
        wafer = env.get_wafer_history()["W"]
        self.assertEqual((wafer["interrupted_stage"], wafer["remaining_processing_s"]), (2, 250))
        self.assertEqual(wafer["interruption_count"], 1)
