"""单台机械手的状态转换、累计计时和持片归属。"""
import unittest

import simpy

from simulator.actions import Action
from simulator.config import load_config
from simulator.devices import PMState, TM, TMState
from simulator.wafer import Wafer


class TransferModuleTests(unittest.TestCase):
    def setUp(self):
        self.clock = simpy.Environment()
        config = load_config()[0]["TM"]
        self.robot = TM(self.clock, "TMA", config["reach"]["TMA"], config)
        self.wafer = Wafer("W01", "single", location_id="LL-A")

    def test_holding_begins_at_pick_completion_and_ends_at_place_completion(self):
        robot = self.robot
        robot.start_pick("LL-A", self.wafer)
        self.clock.run(until=2.5)
        self.assertIs(robot.state, TMState.PICKING)
        self.assertEqual(robot.state_elapsed_s, 2.5)
        self.assertEqual(robot.remaining_time_s, 2.5)
        self.assertIs(robot.target_wafer, self.wafer)
        self.assertIsNone(robot.held_wafer)
        with self.assertRaises(ValueError):
            robot.start_rotation("PM1")
        self.clock.run()
        self.assertIs(robot.held_wafer, self.wafer)
        self.assertIsNone(robot.target_wafer)
        self.assertFalse(robot.can_pick("LL-A"))
        robot.start_rotation("PM1")
        self.clock.run(until=14.5)
        self.assertEqual(robot.facing_port_id, "LL-A")
        self.assertEqual(robot.target_port_id, "PM1")
        self.assertFalse(robot.is_empty_rotation)
        self.clock.run()
        self.assertEqual(robot.facing_port_id, "PM1")
        robot.start_place("PM1")
        self.assertTrue(robot.is_holding_wafer)
        self.clock.run()
        self.assertIsNone(robot.held_wafer)
        self.assertIsNone(robot.scheduled_end_at_s)
        self.assertEqual(robot.get_total_time_in_state_s(TMState.ROTATING), 10)
        self.assertEqual(robot.get_total_time_in_state_s(TMState.PLACING), 5)

    def test_wrong_orientation_and_unreachable_target_do_not_change_state(self):
        before = self.robot.get_snapshot()
        for operation in (lambda: self.robot.start_pick("PM1", self.wafer),
                          lambda: self.robot.start_rotation("PM9"),
                          lambda: self.robot.start_place("LL-A")):
            with self.assertRaises(ValueError):
                operation()
            self.assertEqual(self.robot.get_snapshot(), before)
        # 两种枚举都有 IDLE，累计时间仍须检查枚举类型。
        with self.assertRaises(ValueError):
            self.robot.get_total_time_in_state_s(PMState.IDLE)

    def test_rotation_reservation_depends_on_actual_occupancy(self):
        config = load_config()[0]["TM"]
        config["empty_rotation"]["reserve_target"] = True
        robot = TM(self.clock, "TMA", config["reach"]["TMA"], config)
        self.assertTrue(robot.needs_reservation("ROTATE"))
        robot.start_pick("LL-A", self.wafer)
        self.clock.run()
        self.assertFalse(robot.needs_reservation(Action.ROTATE))
        self.assertTrue(robot.needs_reservation(Action.PLACE))
