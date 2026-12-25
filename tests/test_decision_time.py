"""连续时间决策边界、可观测事件与过期计时器。"""
from math import inf, nextafter
import unittest
from unittest.mock import patch

from environment import ClusterToolEnv
from simulator import ClusterToolSimulator
from simulator.devices import EFEMState
from tests.test_simulator import load_first_wafer_into_pm1


class DecisionTimeTests(unittest.TestCase):
    def test_fractional_decision_stops_before_adjacent_release_and_fault(self):
        release_at_s = nextafter(0.9, inf)
        for first_decision_s in (0.2, 0.3):
            with self.subTest(first_decision_s=first_decision_s):
                env = ClusterToolEnv(batch={"W": ("single", release_at_s)},
                                     faults=[("PM1", release_at_s, 1.1)])
                env.step({}, next_decision_at=first_decision_s)
                before, *_, info = env.step({}, next_decision_at=0.9)
                self.assertEqual(info["time"], 0.9)
                self.assertEqual(before["F"]["single"], [1, 0, 0])
                self.assertFalse(before["devices"]["PM1"]["is_faulted"])
                after, *_, info = env.step({}, next_decision_at=release_at_s)
                self.assertEqual((info["time"], info["reason"]), (release_at_s, "fault"))
                self.assertEqual(after["F"]["single"], [1, 1, 0])
                self.assertTrue(after["devices"]["PM1"]["is_faulted"])

    def test_next_predictable_event_excludes_future_fault_and_recovery(self):
        simulator = ClusterToolSimulator(faults=[("PM1", 2.5, 3.75)], auto_cycle=False)
        self.assertIsNone(simulator.get_next_event_time_s())
        self.assertFalse(simulator.has_pending_work())
        simulator.execute_action("EFEM", "LOAD", "single")
        self.assertEqual(simulator.get_next_event_time_s(), 12)
        self.assertEqual(simulator.advance_to_next_event(interruptible=True), "fault")
        self.assertEqual(simulator.now, 2.5)
        self.assertEqual(simulator.get_next_event_time_s(), 12)
        self.assertEqual(simulator.advance_to_next_event(interruptible=True), "recovery")
        self.assertEqual(simulator.now, 3.75)

    def test_event_progress_is_independent_of_recording(self):
        simulator = ClusterToolSimulator(auto_cycle=False)
        initial_entries = simulator.recorder.snapshot()
        with patch.object(simulator.recorder, "record", return_value=None):
            simulator.execute_action("EFEM", "LOAD", "single")
            simulator.advance_to_next_event()
            self.assertEqual(simulator.now, 12)
            self.assertIs(simulator.efem.state, EFEMState.PLACING)
            simulator.advance_to_next_event()
            self.assertEqual(simulator.now, 15)
            self.assertIs(simulator.efem.state, EFEMState.IDLE)
            self.assertEqual(simulator.recorder.entries, initial_entries)

    def test_invalidated_process_completion_does_not_wake_policy(self):
        simulator = ClusterToolSimulator(batch={"A": ("single", 0), "B": ("single", 300)})
        load_first_wafer_into_pm1(simulator)
        simulator.advance_to(100)
        simulator.set_device_fault("PM1")
        self.assertEqual(simulator.get_next_event_time_s(), 300)
        simulator.advance_to_next_event()
        self.assertEqual(simulator.now, 300)  # 跳过已中断 A 片原本在 245 秒的加工到期事件
        self.assertEqual(simulator.process_modules["PM1"].current_wafer.completed_stages, 0)
