"""验证工艺腔计时、驻留上限、判损、清洁与故障恢复。"""
import unittest
from math import inf, nextafter

import simpy

from simulator.devices import PM, PMState
from simulator.wafer import Wafer, WaferQuality


class ProcessModuleTests(unittest.TestCase):
    def setUp(self):
        self.env = simpy.Environment()
        self.wafer = Wafer("W01", "single", location_id="PM1")
        self.completions = []
        self.timeouts = []

    def make_pm(self, name="PM1", **rules):
        return PM(
            self.env, name, {"clean_s": 50, "residence_limit_s": 30, **rules},
            on_completed=lambda device, state: self.completions.append((state, device.env.now)),
            on_residence_timeout=lambda device, wafer: self.timeouts.append((device.env.now, wafer)),
        )

    def advance_to(self, time_s):
        """SimPy 的数值 until 在同刻事件之前停止，单测在事件处理后核对结果。"""
        self.env.run(until=time_s)
        while self.env.peek() == time_s:
            self.env.step()

    def test_interruption_invalidates_old_timer_and_preserves_next_wafer(self):
        chamber = self.make_pm()
        chamber.start_processing(self.wafer, 100)
        self.advance_to(10)
        chamber.trigger_fault()
        self.advance_to(20)
        chamber.recover()
        self.advance_to(25)
        self.assertIs(chamber.release_wafer(), self.wafer)
        self.advance_to(80)
        self.assertIs(chamber.state, PMState.IDLE)
        next_wafer = Wafer("W02", "single", location_id="PM1")
        chamber.start_processing(next_wafer, 60)
        self.advance_to(101)  # 作废的首片加工计时原应在 100 秒到期。
        self.assertIs(chamber.state, PMState.PROCESSING)
        self.assertEqual(next_wafer.completed_stages, 0)
        self.advance_to(140)
        self.assertIs(chamber.state, PMState.AWAITING_PICKUP)
        self.assertEqual((next_wafer.completed_stages, next_wafer.residence_deadline_s), (1, 170))
        self.assertEqual(self.completions, [(PMState.CLEANING, 75), (PMState.PROCESSING, 140)])

    def test_recovery_does_not_restart_processing_inside_chamber(self):
        chamber = self.make_pm()
        self.assertEqual(chamber.processing_fault_policy, "restart")
        chamber.start_processing(self.wafer, 100)
        self.assertIs(self.wafer.quality, WaferQuality.NORMAL)
        self.advance_to(10)
        chamber.trigger_fault()
        self.advance_to(15)
        chamber.trigger_fault()
        self.assertEqual(chamber.fault_started_at_s, 10)
        self.assertIs(chamber.state, PMState.AWAITING_RETURN)
        self.assertTrue(chamber.can_release_wafer())
        self.assertIs(self.wafer.quality, WaferQuality.NORMAL)
        self.assertTrue(self.wafer.return_required)
        self.assertEqual(self.wafer.interruption_count, 1)
        self.assertEqual(self.wafer.interrupted_stage, 1)
        self.assertEqual(self.wafer.interrupted_pm_id, "PM1")
        self.assertEqual(self.wafer.remaining_processing_s, 90)
        self.assertEqual(chamber.remaining_time_s, 0)
        self.assertIsNone(chamber.scheduled_end_at_s)
        self.assertEqual(self.wafer.completed_stages, 0)
        self.assertEqual(self.wafer.ready_for_pickup_at_s, 10)
        self.assertIsNone(self.wafer.residence_deadline_s)
        self.advance_to(20)
        chamber.recover()
        self.assertIsNone(chamber.fault_started_at_s)
        self.assertTrue(chamber.can_release_wafer())
        self.assertIs(chamber.current_wafer, self.wafer)
        self.advance_to(100)
        self.assertIs(chamber.state, PMState.AWAITING_RETURN)
        self.assertFalse(self.timeouts)
        self.assertFalse(self.completions)
        with self.assertRaises(ValueError):
            chamber.start_cleaning()
        self.advance_to(105)
        chamber.release_wafer()
        self.assertIs(chamber.state, PMState.CLEANING)
        self.assertEqual(chamber.scheduled_end_at_s, 155)

    def test_reentry_requires_physical_return_before_restart_or_resume(self):
        for policy, end in (("restart", 120), ("resume", 150)):
            with self.subTest(policy=policy):
                self.env = simpy.Environment()
                wafer = Wafer("W", "single")
                source = self.make_pm(processing_fault=policy)
                target = self.make_pm("PM2", processing_fault=policy)
                source.start_processing(wafer, 100)
                self.advance_to(10)
                source.trigger_fault()
                self.advance_to(15)
                self.assertIs(source.release_wafer(), wafer)
                self.assertIs(source.state, PMState.CLEANING_PAUSED)
                self.assertEqual(source.remaining_time_s, 50)
                with self.assertRaisesRegex(ValueError, "FOUP"):
                    target.start_processing(wafer, 60)
                self.advance_to(20)
                source.recover()
                self.assertEqual(source.scheduled_end_at_s, 70)
                self.advance_to(40)
                wafer.finish_fault_return(self.env.now)
                with self.assertRaises(ValueError):
                    wafer.finish_fault_return(self.env.now)
                self.assertEqual(wafer.reentry_count, 1)
                self.assertEqual(wafer.interrupted_stage, 1)
                self.assertEqual(wafer.last_return_to_foup_at_s, 40)
                self.assertFalse(wafer.return_required)
                with self.assertRaises(ValueError):
                    self.make_pm("PM6", processing_fault=policy).start_processing(wafer, 50)
                with self.assertRaises(ValueError):
                    target.start_processing(wafer, 0)
                self.assertEqual(wafer.remaining_processing_s, 90)
                self.advance_to(60)
                target.start_processing(wafer, 60)
                self.assertEqual(target.scheduled_end_at_s, end)
                self.assertEqual(target.processing_duration_s, end - 60)
                self.assertIsNone(wafer.interrupted_stage)
                self.assertIsNone(wafer.interrupted_pm_id)
                self.assertIsNone(wafer.remaining_processing_s)
                self.advance_to(end)
                self.assertEqual(wafer.completed_stages, 1)
                self.assertEqual(wafer.residence_deadline_s, end + 30)
                self.assertEqual(source.get_total_time_in_state_s(PMState.CLEANING), 50)

    def test_completed_wafer_does_not_require_reentry_on_fault_at_deadline(self):
        chamber = self.make_pm()
        chamber.start_processing(self.wafer, 10)
        self.advance_to(10)
        chamber.trigger_fault()
        self.assertIs(chamber.state, PMState.AWAITING_PICKUP)
        self.assertFalse(self.wafer.return_required)
        self.assertEqual(self.wafer.interruption_count, 0)
        self.assertEqual(self.wafer.residence_deadline_s, 40)

    def test_cleaning_interruption_is_distinct_from_deferred_start(self):
        for rule, expected in [("resume", PMState.CLEANING), ("finish_on_recovery", PMState.IDLE)]:
            with self.subTest(rule=rule):
                self.env = simpy.Environment()
                chamber = self.make_pm(cleaning_fault=rule)
                wafer = Wafer("W01", "single", location_id="PM1")
                chamber.start_processing(wafer, 100)
                self.advance_to(100)
                chamber.trigger_fault()
                self.assertIs(chamber.state, PMState.AWAITING_PICKUP)
                self.assertTrue(chamber.can_release_wafer())
                self.assertEqual(wafer.residence_deadline_s, 130)
                self.advance_to(105)
                chamber.release_wafer()
                self.assertIs(chamber.state, PMState.CLEANING_PAUSED)
                self.advance_to(110)
                chamber.recover()
                self.assertIs(chamber.state, PMState.CLEANING)
                self.assertEqual(chamber.scheduled_end_at_s, 160)
                self.advance_to(130)
                chamber.trigger_fault()
                self.advance_to(140)
                self.assertEqual(chamber.remaining_time_s, 30)
                self.advance_to(145)
                chamber.recover()
                self.assertIs(chamber.state, expected)
                if expected is PMState.CLEANING:
                    self.assertEqual(chamber.scheduled_end_at_s, 175)
                self.advance_to(175)
                self.assertTrue(chamber.can_accept_wafer())
                self.assertEqual(chamber.remaining_time_s, 0)
                self.assertFalse(self.timeouts)

    def test_departure_exactly_at_limit_is_valid(self):
        chamber = self.make_pm()
        chamber.start_processing(self.wafer, 100)
        self.advance_to(99)
        self.assertEqual(self.completions, [])
        with self.assertRaises(ValueError):
            chamber.release_wafer()
        self.advance_to(100)
        self.assertEqual(self.wafer.ready_for_pickup_at_s, 100)
        self.advance_to(130)
        self.assertIs(chamber.release_wafer(), self.wafer)
        self.assertIsNone(self.wafer.residence_deadline_s)
        self.advance_to(180)
        self.assertEqual(self.completions, [(PMState.PROCESSING, 100), (PMState.CLEANING, 180)])
        self.assertEqual(self.timeouts, [])
        self.assertIs(self.wafer.quality, WaferQuality.NORMAL)

    def test_timeout_during_fault_notifies_once(self):
        chamber = self.make_pm()
        chamber.start_processing(self.wafer, 1.25)
        self.advance_to(1.25)
        chamber.trigger_fault()
        self.advance_to(31.25)
        self.assertEqual(self.timeouts, [])
        self.advance_to(32)
        self.assertIs(self.wafer.quality, WaferQuality.DAMAGED)
        self.assertEqual(self.wafer.damage_reason, "residence_timeout")
        self.assertIs(chamber.release_wafer(), self.wafer)
        self.assertEqual(self.timeouts, [(nextafter(31.25, inf), self.wafer)])

    def test_fractional_completion_marks_first_instant_after_deadline(self):
        chamber = self.make_pm()
        chamber.start_processing(self.wafer, 0.359)
        deadline_s = 0.359 + 30
        self.advance_to(deadline_s)
        self.assertEqual(self.timeouts, [])
        overdue_at_s = nextafter(deadline_s, inf)
        self.advance_to(overdue_at_s)
        self.assertEqual(self.timeouts, [(overdue_at_s, self.wafer)])

    def test_reject_invalid_configuration_or_duration(self):
        for rules in ({"processing_fault": "unknown"}, {"processing_fault": "scrap"}, {"cleaning_fault": None},
                      {"residence_limit_s": -1}, {"clean_s": float("nan")}):
            with self.subTest(**rules), self.assertRaises(ValueError):
                self.make_pm(**rules)
        with self.assertRaises(ValueError):
            PM(self.env, "PM1", {"clean_s": 50, "wlc_s": 30})
        chamber = self.make_pm()
        for duration_s in (0, -1, inf, float("nan"), True):
            with self.subTest(duration_s=duration_s), self.assertRaises(ValueError):
                chamber.start_processing(self.wafer, duration_s)
            self.assertIsNone(chamber.current_wafer)
            self.assertTrue(chamber.can_accept_wafer())
