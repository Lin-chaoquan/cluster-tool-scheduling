"""从统一环境验证实时观测、同刻交接、清退和收尾。"""
import unittest

import simpy

from environment import ClusterToolEnv
from tests.single_path import verify_path
from simulator.devices import EFEMState, PMState


class SimulatorIntegrationTests(unittest.TestCase):
    def test_manual_and_scheduled_faults_must_both_clear(self):
        env = ClusterToolEnv(faults=[("PM1", 12, 20)], check_invariants=True)
        env.step({}, next_decision_at=10)
        env.set_fault("PM1")
        obs, *_, info = env.step({}, next_decision_at=15)
        self.assertEqual((info["time"], info["reason"]), (15, "decision"))
        self.assertEqual(obs["devices"]["PM1"]["fault_started_at_s"], 10)
        self.assertFalse(env.simulator.has_pending_work())
        obs, *_, info = env.step({}, next_decision_at=25)
        self.assertTrue(obs["devices"]["PM1"]["is_faulted"])
        env.set_fault("PM1", False)
        self.assertFalse(env.observe()["devices"]["PM1"]["is_faulted"])
        self.assertEqual([(item["time"], item["event"]) for item in env.get_logs()
                          if item.get("device_id") == "PM1"], [(10, "fault"), (25, "recovery")])
        env.reset()
        *_, info = env.step({}, next_decision_at=15)
        self.assertEqual((info["time"], info["reason"]), (12, "fault"))
        env.set_fault("PM1", True)
        env.set_fault("PM1", False)
        self.assertTrue(env.observe()["devices"]["PM1"]["is_faulted"])
        *_, info = env.step({})
        self.assertEqual((info["time"], info["reason"]), (20, "recovery"))

    def test_fractional_release_phase_matches_simpy_event(self):
        env = ClusterToolEnv(batch={"W": ("single", 1.1)})
        env.step({})
        *_, info = env.step({"EFEM": ("LOAD", "single")})
        self.assertEqual(info["time"], 10)
        obs, *_, info = env.step({})
        self.assertEqual(info["time"], 13.1)
        self.assertIs(env.simulator.efem.state, EFEMState.PLACING)
        self.assertEqual(obs["resources"]["EFEM"][0], 2)
        self.assertAlmostEqual(obs["resources"]["EFEM"][2], 3)

    def to_pm2(self, faults=(), count=1):
        env = ClusterToolEnv(batch={str(index): ("single", 0) for index in range(count)}, faults=faults)
        for actuator_id, action, target, decision_at_s in [
            ("EFEM", "LOAD_LAST" if count > 1 else "LOAD", "single", 25),
            ("TMA", "PICK", "LL-A", 30),
            ("TMA", "ROTATE", "PM2", 40),
            ("TMA", "PLACE", "PM2", 45),
        ]:
            *_, info = env.step({actuator_id: (action, target)}, next_decision_at=decision_at_s)
            self.assertEqual(info["time"], decision_at_s)
        return env

    def test_shared_clock_reset_and_snapshots(self):
        env = self.to_pm2(count=2)
        clock = env.simulator.env
        self.assertIsInstance(clock, simpy.Environment)
        self.assertIs(env.simulator.foup.env, clock)
        self.assertIs(env.simulator.efem.env, clock)
        devices = [*env.simulator.ports.values(), *env.simulator.transfer_modules.values()]
        self.assertTrue(all(device.env is clock for device in devices))
        obs, _, _, _, info = env.step({}, next_decision_at=47.5)
        self.assertEqual((clock.now, info["dt"]), (47.5, 2.5))
        self.assertEqual(obs["devices"]["PM2"]["remaining_time_s"], 197.5)
        self.assertEqual(env.simulator.process_modules["PM2"].remaining_time_s, 197.5)
        self.assertEqual(env.simulator.efem.get_snapshot()["state_elapsed_s"], 32.5)
        old_wafer = env.simulator.wafers["0"]
        self.assertEqual(obs["devices"]["FOUP"]["wafer_ids"], ["0", "1"])
        self.assertEqual(obs["devices"]["FOUP"]["resident_wafer_ids"], ["1"])
        self.assertIn(("LOAD", "single"), info["candidates"]["EFEM"])
        info["rules"]["TM"]["empty_rotation"]["duration_s"] = -1
        self.assertEqual(env.get_rules()["TM"]["empty_rotation"]["duration_s"], 10)
        env.step({"EFEM": ("LOAD", "single")}, next_decision_at=48)
        self.assertEqual(obs["devices"]["PM2"]["remaining_time_s"], 197.5)
        self.assertEqual(obs["devices"]["FOUP"]["resident_wafer_ids"], ["1"])
        self.assertTrue(env.simulator.foup.is_empty)
        env.reset()
        self.assertIsNot(env.simulator.env, clock)
        self.assertEqual(env.simulator.now, 0)
        self.assertIsNot(env.simulator.wafers["0"], old_wafer)
        self.assertIs(env.simulator.foup.resident_wafers["0"], env.simulator.wafers["0"])

    def test_pick_at_residence_limit_keeps_wafer_in_chamber_until_handoff(self):
        """245 秒完工，270 秒开始取片，恰好在驻留截止时刻 275 秒完成交接。"""
        env = self.to_pm2()
        env.step({}, next_decision_at=270)
        during_pick, *_, info = env.step({"TMA": ("PICK", "PM2")}, next_decision_at=272.5)
        self.assertEqual(info["dt"], 2.5)
        chamber = during_pick["devices"]["PM2"]
        robot = during_pick["devices"]["TMA"]
        self.assertEqual((chamber["state"], chamber["current_wafer_id"]), ("AWAITING_PICKUP", "0"))
        self.assertEqual((robot["state"], robot["target_wafer_id"]), ("PICKING", "0"))
        self.assertIsNone(robot["held_wafer_id"])
        self.assertFalse(robot["is_holding_wafer"])
        self.assertEqual(during_pick["wafers"][0]["location_id"], "PM2")
        self.assertEqual(env.simulator.wafers["0"].residence_deadline_s, 275)

        after_pick, *_, info = env.step({}, next_decision_at=275)
        self.assertEqual(info["time"], 275)
        chamber = after_pick["devices"]["PM2"]
        robot = after_pick["devices"]["TMA"]
        self.assertIsNone(chamber["current_wafer_id"])
        self.assertEqual((chamber["state"], chamber["state_started_at_s"]), ("CLEANING", 275))
        self.assertIsNone(robot["target_wafer_id"])
        self.assertEqual(robot["held_wafer_id"], "0")
        self.assertTrue(robot["is_holding_wafer"])
        self.assertEqual(after_pick["wafers"][0]["location_id"], "TMA")
        self.assertIsNone(env.simulator.wafers["0"].residence_deadline_s)
        self.assertEqual(env.get_metrics()["residence_violation_count"], 0)
        self.assertEqual(during_pick["wafers"][0]["location_id"], "PM2")

    def test_failed_place_keeps_wafer_on_robot_until_retry(self):
        """放片过程中目标腔发生故障，交接失败后机械手应继续持片。"""
        env = ClusterToolEnv(batch={"W": ("single", 0)}, faults=[("PM2", 42, 50)])
        env.step({"EFEM": ("LOAD", "single")}, next_decision_at=25)
        env.step({"TMA": ("PICK", "LL-A")}, next_decision_at=30)
        env.step({"TMA": ("ROTATE", "PM2")}, next_decision_at=40)
        *_, info = env.step({"TMA": ("PLACE", "PM2")}, next_decision_at=45)
        self.assertEqual((info["reason"], info["time"]), ("fault", 42))
        failed, *_, info = env.step({}, next_decision_at=45)
        self.assertEqual(failed["devices"]["TMA"]["held_wafer_id"], "W")
        self.assertIsNone(failed["devices"]["PM2"]["current_wafer_id"])
        self.assertEqual(failed["wafers"][0]["location_id"], "TMA")
        self.assertNotIn(("PLACE", "PM2"), info["candidates"]["TMA"])

        *_, info = env.step({}, next_decision_at=50)
        self.assertIn(("PLACE", "PM2"), info["candidates"]["TMA"])
        placed, *_ = env.step({"TMA": ("PLACE", "PM2")}, next_decision_at=55)
        self.assertIsNone(placed["devices"]["TMA"]["held_wafer_id"])
        self.assertEqual(placed["devices"]["PM2"]["current_wafer_id"], "W")
        self.assertEqual(placed["wafers"][0]["location_id"], "PM2")
        self.assertEqual(env.get_metrics()["damaged_count"], 0)

    def test_hidden_fault_interrupts_without_changing_previous_view(self):
        env = self.to_pm2([("PM2", 46.25, 60)])
        normal = self.to_pm2()
        self.assertEqual(env.observe(), normal.observe())
        self.assertEqual(env.get_actions(), normal.get_actions())
        self.assertEqual(env.get_logs(), normal.get_logs())
        self.assertEqual(env.get_progress(), normal.get_progress())
        self.assertEqual(env.get_wafer_history(), normal.get_wafer_history())
        obs, _, done, _, info = env.step({}, next_decision_at=47.5)
        self.assertFalse(done)
        self.assertEqual((info["time"], info["dt"], info["reason"]), (46.25, 1.25, "fault"))
        self.assertEqual(obs["devices"]["PM2"]["fault_started_at_s"], 46.25)
        self.assertEqual(obs["wafers"][0]["quality"], "normal")
        self.assertTrue(obs["wafers"][0]["return_required"])
        self.assertEqual(obs["devices"]["PM2"]["current_wafer_id"], "0")
        self.assertIn(("PICK", "PM2"), env.get_actions()["TMA"])
        *_, info = env.step({}, next_decision_at=65)
        self.assertEqual((info["time"], info["reason"]), (60, "recovery"))
        self.clear_first_stage(env, 60)
        self.assertEqual(env.get_metrics()["scrapped_count"], 0)

    def clear_first_stage(self, env, start_at_s):
        wafer = env.simulator.wafers["0"]
        env.step({"TMA": ("PICK", "PM2")}, next_decision_at=start_at_s + 5)
        self.assertEqual(set(env.get_actions()["TMA"]), {("WAIT", None), ("ROTATE", "LL-B")})
        env.step({"TMA": ("ROTATE", "LL-B")}, next_decision_at=start_at_s + 15)
        env.step({"TMA": ("PLACE", "LL-B")}, next_decision_at=start_at_s + 30)
        self.assertIs(env.simulator.load_locks["LL-B"].current_wafer, wafer)
        env.step({"EFEM": ("EXIT", None)}, next_decision_at=start_at_s + 32.5)
        self.assertIs(env.simulator.efem.current_wafer, wafer)
        self.assertIsNone(env.simulator.load_locks["LL-B"].current_wafer)
        self.assertEqual(env.get_metrics()["disposed_count"], 0)
        self.assertEqual(wafer.return_required, wafer.damage_reason is None)
        _, _, done, _, _ = env.step({}, next_decision_at=start_at_s + 35)
        self.assertFalse(done)
        self.assertIs(env.simulator.wafers["0"], wafer)
        self.assertFalse(wafer.is_returned)
        if wafer.damage_reason is None:
            self.assertEqual(wafer.location_id, "FOUP")
            self.assertFalse(wafer.return_required)
            self.assertIn(("RELOAD", "0"), env.get_actions()["EFEM"])
            self.assertEqual(env.get_metrics()["fault_returns"], 1)
            return
        self.assertEqual(wafer.location_id, "ISOLATED")
        self.assertNotIn("0", env.simulator.foup.resident_wafers)
        _, _, done, _, _ = env.step({}, next_decision_at=start_at_s + 60)
        self.assertTrue(done)
        metrics = env.get_metrics()
        self.assertEqual(metrics["makespan_s"], start_at_s + 55)
        self.assertEqual((metrics["disposed_count"], metrics["completed"], metrics["wph"]), (1, 0, 0))

    def test_damage_once_and_exit(self):
        env = self.to_pm2()
        env.step({}, next_decision_at=275)
        self.assertEqual(env.get_metrics()["damaged_count"], 0)
        obs, _, _, _, info = env.step({}, next_decision_at=280)
        self.assertEqual(info["reason"], "damage")
        self.assertGreater(info["time"], 275)
        self.assertEqual(obs["wafers"][0]["quality"], "damaged")
        self.assertEqual(env.get_metrics()["residence_violation_count"], 1)
        env.step({}, next_decision_at=280)
        self.clear_first_stage(env, 280)
        metrics = env.get_metrics()
        self.assertEqual((metrics["residence_violation_count"], metrics["residence_overtime_s"]), (1, 10))

    def test_completion_before_simultaneous_fault(self):
        env = self.to_pm2([("PM2", 245, 260)])
        obs, _, _, _, info = env.step({}, next_decision_at=250)
        self.assertEqual(info["time"], 245)
        self.assertEqual(obs["devices"]["PM2"]["state"], "AWAITING_PICKUP")
        self.assertTrue(obs["devices"]["PM2"]["is_faulted"])
        self.assertIn(("PICK", "PM2"), info["candidates"]["TMA"])
        env.step({"TMA": ("PICK", "PM2")}, next_decision_at=250)
        self.assertIs(env.simulator.process_modules["PM2"].state, PMState.CLEANING_PAUSED)
        env.step({}, next_decision_at=265)
        self.assertEqual(env.simulator.process_modules["PM2"].scheduled_end_at_s, 310)

    def test_second_stage_fault_return_needs_both_robots(self):
        env = self.to_pm2([("PM6", 350, 360)])
        env.step({}, next_decision_at=245)
        for decision_at_s, commands in [
            (250, {"TMA": ("PICK", "PM2")}),
            (260, {"TMA": ("ROTATE", "TBS-A.IN")}),
            (265, {"TMA": ("PLACE", "TBS-A.IN")}),
            (315, {"TMA": ("ROTATE", "TBS-B.OUT")}),
            (320, {"TMB": ("PICK", "TBS-A.IN")}),
            (330, {"TMB": ("ROTATE", "PM6")}),
            (350, {"TMB": ("PLACE", "PM6")}),
            (360, {}),
            (365, {"TMB": ("PICK", "PM6")}),
            (375, {"TMB": ("ROTATE", "TBS-B.OUT")}),
            (382, {"TMB": ("PLACE", "TBS-B.OUT")}),
            (387, {"TMA": ("PICK", "TBS-B.OUT")}),
            (397, {"TMA": ("ROTATE", "LL-B")}),
            (412, {"TMA": ("PLACE", "LL-B")}),
            (417, {"EFEM": ("EXIT", None)}),
        ]:
            _, _, done, _, info = env.step(commands, next_decision_at=decision_at_s)
            self.assertEqual(info["time"], decision_at_s)
        self.assertFalse(done)
        self.assertEqual(env.get_metrics()["disposed_count"], 0)
        self.assertEqual(env.get_metrics()["fault_returns"], 1)
        self.assertEqual(env.observe()["reentry"]["0"]["interrupted_stage"], 2)
        self.assertEqual(env.simulator.wafers["0"].completed_stages, 1)

    def test_utilization_excludes_downtime(self):
        env = ClusterToolEnv(batch={"W": ("single", 0)}, faults=[("PM6", 660, 680)])
        metrics = verify_path(env, "single", "PM2", "PM6")
        self.assertAlmostEqual(metrics["pm_utilization"]["PM6"], (300 + 50) / 710)

    def test_mixed_batch_with_overlapping_moves_and_reversed_exit_order(self):
        """两片走不同腔和缓冲站。第二片先回盒，仍需等待第一片及两腔清洁。"""
        env = ClusterToolEnv(
            recipes={"a": [0, 200, 0, 0, 0, 300, 0, 0, 0],
                     "b": [0, 0, 0, 240, 0, 0, 0, 150, 0]},
            batch={"first": ("a", 0), "second": ("b", 0)},
            check_invariants=True,
        )
        # 每个键是发令时刻，允许多执行器同时启动。中间完成事件由仿真器处理。
        commands = {
            0: {"EFEM": ("LOAD_LAST", "a")},
            25: {"TMA": ("PICK", "LL-A")},
            30: {"TMA": ("ROTATE", "PM2")},
            40: {"TMA": ("PLACE", "PM2")},
            45: {"EFEM": ("LOAD", "b"), "TMA": ("ROTATE", "LL-A")},
            70: {"TMA": ("PICK", "LL-A")},
            75: {"TMA": ("ROTATE", "PM4")},
            85: {"TMA": ("PLACE", "PM4")},
            90: {"TMA": ("ROTATE", "PM2")},
            245: {"TMA": ("PICK", "PM2")},
            250: {"TMA": ("ROTATE", "TBS-A.IN")},
            260: {"TMA": ("PLACE", "TBS-A.IN")},
            265: {"TMA": ("ROTATE", "PM4")},
            315: {"TMB": ("PICK", "TBS-A.IN")},
            320: {"TMB": ("ROTATE", "PM6")},
            330: {"TMB": ("PLACE", "PM6"), "TMA": ("PICK", "PM4")},
            335: {"TMB": ("ROTATE", "TBS-B.IN"), "TMA": ("ROTATE", "TBS-B.IN")},
            345: {"TMA": ("PLACE", "TBS-B.IN")},
            350: {"TMA": ("ROTATE", "TBS-B.OUT")},
            400: {"TMB": ("PICK", "TBS-B.IN")},
            405: {"TMB": ("ROTATE", "PM8")},
            415: {"TMB": ("PLACE", "PM8")},
            570: {"TMB": ("PICK", "PM8")},
            575: {"TMB": ("ROTATE", "TBS-B.OUT")},
            585: {"TMB": ("PLACE", "TBS-B.OUT")},
            590: {"TMB": ("ROTATE", "PM6")},
            592: {"TMA": ("PICK", "TBS-B.OUT")},
            597: {"TMA": ("ROTATE", "LL-B")},
            607: {"TMA": ("PLACE_LAST", "LL-B")},
            612: {"TMA": ("ROTATE", "TBS-A.OUT")},
            622: {"EFEM": ("EXIT", None)},
            635: {"TMB": ("PICK", "PM6")},
            640: {"TMB": ("ROTATE", "TBS-A.OUT")},
            650: {"TMB": ("PLACE", "TBS-A.OUT")},
            657: {"TMA": ("PICK", "TBS-A.OUT")},
            662: {"TMA": ("ROTATE", "LL-B")},
            672: {"TMA": ("PLACE", "LL-B")},
            687: {"EFEM": ("EXIT", None)},
        }
        for (at, actions), end in zip(commands.items(), [*list(commands)[1:], 692], strict=True):
            self.assertEqual(env.simulator.now, at)
            if at == 622:
                # 第二片先退，第一片仍在 PM6，不能按批次顺序取错晶圆。
                self.assertIs(env.simulator.load_locks["LL-B"].current_wafer, env.simulator.wafers["second"])
                self.assertIs(env.simulator.process_modules["PM6"].current_wafer, env.simulator.wafers["first"])
            obs, _, done, _, info = env.step(actions, next_decision_at=end)
            if at == 622:
                self.assertEqual(obs["devices"]["FOUP"]["resident_wafer_ids"], ["second"])
                self.assertIs(env.simulator.foup.resident_wafers["second"], env.simulator.wafers["second"])
            self.assertEqual(info["time"], end)
            self.assertEqual(len(obs["W"]) + sum(row[0] + row[2] for row in obs["F"].values()), 2)
        self.assertTrue(done)
        returned_ids = [entry["wafer_id"] for entry in env.get_logs() if entry.get("location_id") == "FOUP"]
        self.assertEqual(returned_ids, ["second", "first"])
        self.assertEqual(env.get_metrics()["residence_violation_count"], 0)

    def test_invalid_clock_cannot_start_an_action(self):
        env = self.to_pm2(count=2)
        before = env.observe()
        for decision_at_s in [45, 44, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                env.step({"EFEM": ("LOAD", "single")}, next_decision_at=decision_at_s)
            self.assertEqual(env.observe(), before)

    def test_unspecified_wait_does_not_probe_unannounced_faults(self):
        for faults in [(), (("PM2", 100, 125),)]:
            env = ClusterToolEnv(faults=faults)
            self.assertEqual(env.step({})[-1]["time"], 10)
            with self.assertRaises(ValueError):
                env.step({})
            self.assertEqual(env.simulator.now, 10)
            self.assertEqual(env.step({}, next_decision_at=12.5)[-1]["time"], 12.5)

    def test_manual_fault_does_not_restore_invalidated_completion(self):
        env = self.to_pm2()
        env.set_fault("PM2")
        before = env.observe()
        self.assertEqual(env.get_progress()["status"], "action_available")
        self.assertIn(("PICK", "PM2"), env.get_actions()["TMA"])
        with self.assertRaisesRegex(ValueError, "没有后续事件"):
            env.step({})
        self.assertEqual(env.simulator.now, 45)
        self.assertEqual(env.observe(), before)
        env.set_fault("PM2", False)
        self.assertIn(("PICK", "PM2"), env.get_actions()["TMA"])
