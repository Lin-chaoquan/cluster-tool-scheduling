"""从组合仿真器核对晶圆交接、驻留与工艺阶段的观测。"""
import unittest

from environment.observation import observe
from simulator import ClusterToolSimulator
from simulator.devices import EFEMState, PMState
from simulator.wafer import Wafer
from tests.test_simulator import load_first_wafer_into_pm1


class TransferTests(unittest.TestCase):
    def test_exit_rejects_another_wafer_with_the_same_id(self):
        """模拟外部误放的同编号晶圆，拒绝发令且不改变任一设备。"""
        simulator = ClusterToolSimulator(batch={"W01": ("single", 0)}, auto_cycle=False)
        simulator.switch_load_lock("LL-B")
        load_first_wafer_into_pm1(simulator)
        other = Wafer("W01", "single", completed_stages=2, location_id="LL-B")
        unload_lock = simulator.load_locks["LL-B"]
        unload_lock.accept_wafer(other)
        simulator.switch_load_lock("LL-B")
        simulator.advance_to(55)
        self.assertTrue(simulator.efem.can_unload())  # LL-B 已回气、有片，本机条件满足
        self.assertNotIn(("EXIT", None), simulator.get_available_actions("EFEM"))
        before = simulator.get_snapshot()
        with self.assertRaises(ValueError):
            simulator.execute_action("EFEM", "EXIT")
        self.assertEqual(simulator.get_snapshot(), before)
        self.assertIs(unload_lock.current_wafer, other)
        self.assertIs(simulator.process_modules["PM1"].current_wafer, simulator.wafers["W01"])

    def test_fractional_release_and_handoff(self) -> None:
        """输入 1.4 秒释放的晶圆，预期 13.4 秒开始放片，16.4 秒原片进入 LL-A。"""
        simulator = ClusterToolSimulator(batch={"W01": ("single", 1.4)})
        wafer = simulator.wafers["W01"]
        self.assertIs(simulator.foup.resident_wafers["W01"], wafer)
        simulator.advance_to_next_event()
        self.assertIs(simulator.execute_action("EFEM", "LOAD", "single"), wafer)
        self.assertIs(simulator.efem.current_wafer, wafer)
        self.assertEqual(wafer.location_id, "EFEM")
        self.assertNotIn("W01", simulator.foup.resident_wafers)
        self.assertIsNone(simulator.load_locks["LL-A"].current_wafer)
        simulator.advance_to_next_event()
        self.assertEqual(simulator.now, 10)
        simulator.advance_to_next_event()
        self.assertAlmostEqual(simulator.now, 13.4)
        self.assertIs(simulator.efem.state, EFEMState.PLACING)
        self.assertAlmostEqual(simulator.efem.remaining_time_s, 3)
        self.assertIs(simulator.efem.current_wafer, wafer)
        simulator.advance_to_next_event()
        self.assertAlmostEqual(simulator.now, 16.4)
        self.assertIsNone(simulator.efem.current_wafer)
        self.assertIs(simulator.load_locks["LL-A"].current_wafer, wafer)
        self.assertEqual(wafer.location_id, "LL-A")
        self.assertIs(simulator.wafers["W01"], wafer)

    def test_residence_timer_continues_during_fault_and_pick(self) -> None:
        """输入完工待取期间的故障和 5 秒取片，预期 276 秒才持片并记录超时 1 秒。"""
        simulator = ClusterToolSimulator(batch={"W01": ("single", 0)})
        load_first_wafer_into_pm1(simulator)
        simulator.advance_to(245)
        wafer = simulator.process_modules["PM1"].current_wafer
        self.assertEqual(wafer.residence_deadline_s, 275)
        simulator.set_device_fault("PM1", True)
        simulator.advance_to(271)
        simulator.set_device_fault("PM1", False)
        self.assertEqual(wafer.residence_deadline_s, 275)
        simulator.execute_action("TMA", "PICK", "PM1")
        simulator.advance_to(275.5)
        self.assertFalse(simulator.transfer_modules["TMA"].is_holding_wafer)
        self.assertIs(simulator.process_modules["PM1"].current_wafer, wafer)
        self.assertEqual(observe(simulator)["W"][0][22:25], [0, -0.5, 1])
        simulator.advance_to_next_event()
        self.assertEqual(simulator.now, 276)
        self.assertTrue(simulator.transfer_modules["TMA"].is_holding_wafer)
        self.assertIsNone(wafer.residence_deadline_s)
        self.assertEqual(simulator.recorder.residence_log, [("W01", "PM1", 1)])

    def test_fault_during_pick_defers_full_cleaning(self) -> None:
        """输入取片期间的 PM 故障，预期按时离腔，恢复后执行完整的清洁周期。"""
        simulator = ClusterToolSimulator(batch={"W01": ("single", 0)})
        load_first_wafer_into_pm1(simulator)
        chamber = simulator.process_modules["PM1"]
        self.assertEqual(chamber.recipe_time_index, 0)
        self.assertEqual(simulator.process_modules["PM9"].recipe_time_index, 8)
        self.assertEqual(simulator.ports["TBS-A.IN"].buffer_duration_s, 50)
        self.assertEqual(simulator.transfer_modules["TMA"].action_durations_s["PICK"], 5)
        simulator.advance_to(245)
        simulator.execute_action("TMA", "PICK", "PM1")
        simulator.advance_to(247)
        simulator.set_device_fault("PM1", True)
        simulator.advance_to(250)
        self.assertIs(chamber.state, PMState.CLEANING_PAUSED)
        self.assertEqual(chamber.paused_remaining_s, 50)
        self.assertEqual(simulator.recorder.residence_log, [("W01", "PM1", 0)])
        simulator.advance_to(270)
        simulator.set_device_fault("PM1", False)
        self.assertIs(chamber.state, PMState.CLEANING)
        self.assertEqual(chamber.scheduled_end_at_s, 320)
        simulator.advance_to(320)
        self.assertIs(chamber.state, PMState.IDLE)

    def test_wafer_observation_layout(self) -> None:
        """输入两阶段兼容腔不同的配方，预期 W 按阶段、位置、计时和工时统计排列。"""
        recipes = {"single": [30, 0, 5, 0, 0, 24, 20, 0, 30]}
        simulator = ClusterToolSimulator(recipes=recipes, batch={"W01": ("single", 0)})
        load_first_wafer_into_pm1(simulator)
        simulator.advance_to(75)  # 45 秒进入 PM1，加工 30 秒后完成第一阶段。
        wafer_features = observe(simulator)["W"][0]
        self.assertEqual(len(wafer_features), 29)
        self.assertEqual(wafer_features[:3], [0, 1, 0])
        self.assertEqual(wafer_features[3:22], [0] * 10 + [1] + [0] * 8)  # PM1
        self.assertEqual(wafer_features[22:25], [0, 30, 1])
        self.assertEqual(wafer_features[25:], [5, 2, 20, 3])
