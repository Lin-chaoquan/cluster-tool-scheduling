"""第一道工序中断后的退片、重投资格与相同配方的分流。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import ClusterToolEnv
from environment.event_text import format_event
from simulator.config import load_config
from tests.test_simulator import load_first_wafer_into_pm1, transfer_wafer


class FaultReturnTests(unittest.TestCase):
    def returned(self, *, count=1, mode="restart", faults=(("PM1", 125, 150),)):
        config, *_ = load_config()
        config["PM"]["processing_fault"] = mode
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "devices.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        batch = {f"W{i}": ("single", 0) for i in range(1, count + 1)}
        env = ClusterToolEnv(batch=batch, config=path, faults=faults, check_invariants=True)
        sim = env.simulator
        load_first_wafer_into_pm1(sim)
        sim.advance_to(125)
        self.assertTrue(env.observe()["reentry"]["W1"]["return_required"])
        sim.execute_action("TMA", "PICK", "PM1")
        sim.advance_to(130)
        self.assertEqual(set(env.get_actions()["TMA"]), {("WAIT", None), ("ROTATE", "LL-B")})
        with self.assertRaises(ValueError):
            env.step({"TMA": ("ROTATE", "PM2")})
        sim.execute_action("TMA", "ROTATE", "LL-B")
        sim.advance_to(140)
        sim.execute_action("TMA", "PLACE", "LL-B")
        sim.advance_to(155)
        before, *_ = env.step({"EFEM": ("EXIT", None)}, next_decision_at=159.99)
        self.assertTrue(before["reentry"]["W1"]["return_required"])
        self.assertEqual(before["devices"]["FOUP"]["reentry_wafer_ids"], [])
        after, _, done, _, _ = env.step({}, next_decision_at=160)
        self.assertFalse(done)
        self.assertFalse(after["reentry"]["W1"]["return_required"])
        self.assertEqual(after["reentry"]["W1"]["remaining_processing_s"], 120)
        self.assertEqual(after["F"]["single"], [count, count, 0])
        self.assertEqual(after["devices"]["FOUP"]["reentry_wafer_ids"], ["W1"])
        self.assertEqual(env.get_metrics()["wph"], 0)
        self.assertEqual(env.get_metrics()["pending_reentry_count"], 1)
        self.assertEqual(env.get_metrics()["damaged_count"], 0)
        return env

    def test_equal_speed_restart_and_resume(self):
        for mode, duration in (("restart", 200), ("resume", 120)):
            with self.subTest(mode=mode):
                env = self.returned(mode=mode)
                sim = env.simulator
                env.step({"EFEM": ("RELOAD", "W1"), "TMA": ("ROTATE", "LL-A")}, next_decision_at=185)
                env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=190)
                self.assertNotIn(("ROTATE", "PM1"), env.get_actions()["TMA"])
                env.step({"TMA": ("ROTATE", "PM2")}, next_decision_at=200)
                env.step({"TMA": ("PLACE", "PM2")}, next_decision_at=205)
                self.assertEqual(env.observe()["reentry"], {})
                self.assertEqual(sim.ports["PM2"].processing_duration_s, duration)
                sim.advance_to(205 + duration)
                transfer_wafer(sim, "TMA", "PM2", "TBS-A.IN")
                sim.execute_action("TMA", "ROTATE", "TBS-B.OUT")
                sim.advance_to(275 + duration)
                transfer_wafer(sim, "TMB", "TBS-A.IN", "PM6")
                sim.advance_to(595 + duration)
                transfer_wafer(sim, "TMB", "PM6", "TBS-B.OUT")
                sim.advance_to(617 + duration)
                transfer_wafer(sim, "TMA", "TBS-B.OUT", "LL-B")
                sim.advance_to(647 + duration)
                env.step({"EFEM": ("EXIT", None)}, next_decision_at=652 + duration)
                metrics = env.get_metrics()
                self.assertEqual(metrics["makespan_s"], 652 + duration)
                self.assertTrue(metrics["all_successful"])
                self.assertEqual((metrics["processing_interruptions"], metrics["fault_returns"]), (1, 1))
                self.assertEqual((metrics["completed"], metrics["residence_violation_count"]), (1, 0))
                entries = [e for e in env.get_logs() if e["event"] in ("return_required", "fault_returned")]
                self.assertEqual([e["time"] for e in entries], [125, 160])
                self.assertTrue(all("120 s" in format_event(e) for e in entries))

    def test_all_compatible_pms_down_wait_for_recovery_without_revealing_time(self):
        def scene(recover):
            return self.returned(faults=[(f"PM{i}", 125, recover if i == 3 else 300) for i in range(1, 5)])

        env = scene(200)
        other = scene(250)
        self.assertEqual(env.observe(), other.observe())
        self.assertEqual(env.get_logs(), other.get_logs())
        self.assertEqual(env.get_actions()["EFEM"], [("WAIT", None)])
        with self.assertRaises(ValueError):
            env.step({"EFEM": ("RELOAD", "W1")})
        env.step({}, next_decision_at=175)
        self.assertIsNone(env.simulator.get_next_event_time_s())
        *_, info = env.step({})
        self.assertEqual((info["time"], info["reason"]), (200, "recovery"))
        self.assertIn(("RELOAD", "W1"), info["candidates"]["EFEM"])
        self.assertNotIn(("RELOAD", "W1"), other.get_actions()["EFEM"])

    def test_only_original_pm_recovers_still_requires_full_cleaning(self):
        env = self.returned(faults=[(f"PM{i}", 125, 175 if i == 1 else 300) for i in range(1, 5)])
        self.assertNotIn(("RELOAD", "W1"), env.get_actions()["EFEM"])
        obs, *_, info = env.step({}, next_decision_at=175)
        self.assertEqual(info["reason"], "recovery")
        self.assertEqual(obs["devices"]["PM1"]["scheduled_end_at_s"], 225)
        env.step({"EFEM": ("RELOAD", "W1"), "TMA": ("ROTATE", "LL-A")}, next_decision_at=200)
        env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=205)
        env.step({"TMA": ("ROTATE", "PM1")}, next_decision_at=215)
        self.assertNotIn(("PLACE", "PM1"), env.get_actions()["TMA"])
        env.step({}, next_decision_at=225)
        self.assertIn(("PLACE", "PM1"), env.get_actions()["TMA"])
        obs, *_ = env.step({"TMA": ("PLACE", "PM1")}, next_decision_at=230)
        self.assertEqual(obs["devices"]["PM1"]["state"], "PROCESSING")
        self.assertEqual(obs["reentry"], {})

    def test_fresh_load_and_reentry_same_recipe_are_distinct(self):
        env = self.returned(count=3)
        self.assertIn(("RELOAD_LAST", "W1"), env.get_actions()["EFEM"])
        self.assertNotIn(("RELOAD", "W2"), env.get_actions()["EFEM"])
        obs, *_ = env.step({"EFEM": ("LOAD", "single")}, next_decision_at=175)
        self.assertEqual(obs["devices"]["LL-A"]["current_wafer_id"], "W2")
        obs, *_ = env.step({"EFEM": ("RELOAD_REFILL", "W1")}, next_decision_at=180)
        self.assertEqual(obs["lock_actions"], {"LL-A": "RELOAD_REFILL"})
        self.assertEqual(obs["reserved_slots"], {"LL-A": "LL-A.2"})
        self.assertFalse(obs["refill_after_pick"])
        obs, *_ = env.step({"TMA": ("ROTATE", "LL-A")}, next_decision_at=200)
        self.assertTrue(obs["refill_after_pick"])
        obs, *_ = env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=205)
        self.assertEqual(obs["devices"]["LL-A"]["current_wafer_id"], "W1")
        self.assertEqual(obs["devices"]["LL-A"]["state"], "VENTING")
        self.assertFalse(obs["refill_after_pick"])
        fresh, _ = env.reset()
        self.assertEqual(fresh["reentry"], {})
        self.assertEqual(fresh["reserved_slots"], {})
        self.assertEqual(env.get_metrics()["fault_returns"], 0)
