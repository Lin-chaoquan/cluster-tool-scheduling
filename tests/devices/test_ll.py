"""双槽锁腔共用切压计时，出片按入腔顺序执行。"""
import unittest

import simpy

from simulator.devices import LL, LLSlot, LLState
from simulator.wafer import Wafer


class LoadLockTests(unittest.TestCase):
    def test_pump_down_and_vent_complete_once(self):
        env = simpy.Environment(initial_time=1.25)
        completions = []
        lock = LL(env, "LL-A", "ATM", 10,
                  on_completed=lambda device, old: completions.append((env.now, old, device.state)))
        wafer = Wafer("W01", "single")
        lock.accept_wafer(wafer)
        self.assertTrue(lock.can_accept_wafer())
        self.assertFalse(lock.can_release_wafer())
        self.assertTrue(lock.can_pump_down())
        self.assertFalse(lock.can_vent())
        lock.start_pump_down()
        env.run(until=11)
        self.assertIs(lock.state, LLState.PUMPING_DOWN)
        self.assertIsNone(wafer.ready_for_pickup_at_s)
        self.assertEqual(lock.remaining_time_s, 0.25)
        self.assertFalse(lock.can_release_wafer())
        self.assertFalse(lock.can_accept_wafer())
        for operation in (lock.start_pump_down, lock.start_vent, lock.release_wafer,
                          lambda: lock.accept_wafer(Wafer("W02", "single"))):
            with self.assertRaises(ValueError):
                operation()
        self.assertEqual(completions, [])
        env.run()
        self.assertTrue(lock.is_vacuum)
        self.assertFalse(lock.can_accept_wafer())
        self.assertEqual(wafer.ready_for_pickup_at_s, 11.25)
        self.assertEqual(lock.get_snapshot()["current_wafer_id"], "W01")
        self.assertIs(lock.release_wafer(), wafer)
        self.assertIsNone(wafer.ready_for_pickup_at_s)
        lock.start_vent()
        self.assertFalse(lock.is_atmospheric)
        self.assertFalse(lock.can_accept_wafer())
        env.run()
        self.assertTrue(lock.is_atmospheric)
        self.assertTrue(lock.can_accept_wafer())
        self.assertEqual(completions, [
            (11.25, LLState.PUMPING_DOWN, LLState.VACUUM),
            (21.25, LLState.VENTING, LLState.ATMOSPHERIC),
        ])

    def test_unload_lock_starts_in_vacuum(self):
        env = simpy.Environment()
        lock = LL(env, "LL-B", "VAC", 10, direction="OUT")
        wafer = Wafer("W01", "single")
        with self.assertRaises(ValueError):
            lock.release_wafer()
        lock.accept_wafer(wafer)
        lock.start_vent()
        env.run()
        self.assertEqual(wafer.ready_for_pickup_at_s, 10)
        self.assertIs(lock.release_wafer(), wafer)
        self.assertFalse(lock.can_release_wafer())

    def test_reject_invalid_direction_and_duplicate_wafer_before_mutation(self):
        env = simpy.Environment()
        with self.assertRaisesRegex(ValueError, "方向"):
            LL(env, "LL-A", "ATM", 10, direction="MIXED")
        lock = LL(env, "LL-A", "ATM", 10)
        wafer = Wafer("W01", "single")
        lock.accept_wafer(wafer)
        before = lock.get_snapshot()
        for duplicate in (wafer, Wafer("W01", "single")):
            with self.assertRaisesRegex(ValueError, "同编号"):
                lock.accept_wafer(duplicate)
            self.assertEqual(lock.get_snapshot(), before)
        with self.assertRaises(AttributeError):
            lock.current_wafer = None

    def test_refill_first_slot_keeps_second_wafer_in_place_and_first_in_queue(self):
        for direction, initial in (("IN", "ATM"), ("OUT", "VAC")):
            with self.subTest(direction=direction):
                env = simpy.Environment()
                lock = LL(env, "LL-A", initial, 10, direction=direction)
                first, second, third = (Wafer(name, "single") for name in ("W1", "W2", "W3"))
                to_pickup, to_input = ((lock.start_pump_down, lock.start_vent) if direction == "IN"
                                       else (lock.start_vent, lock.start_pump_down))
                self.assertEqual(tuple(lock.slots), ("LL-A.1", "LL-A.2"))
                self.assertEqual((lock.capacity, lock.wafer_count), (2, 0))
                self.assertIsNone(lock.current_slot_id)
                for slot in lock.slots.values():
                    self.assertIsInstance(slot, LLSlot)
                    self.assertEqual(slot.direction, direction)
                lock.accept_wafer(first)
                lock.accept_wafer(second)
                self.assertIsNone(lock.free_slot_id)
                self.assertFalse(lock.can_accept_wafer())
                with self.assertRaises(ValueError):
                    lock.accept_wafer(third)
                with self.assertRaises(ValueError):
                    lock.release_wafer()
                to_pickup()
                env.run()
                self.assertEqual((first.ready_for_pickup_at_s, second.ready_for_pickup_at_s), (10, 10))
                self.assertIs(lock.release_wafer(), first)
                self.assertEqual(second.ready_for_pickup_at_s, 10)
                self.assertEqual((lock.current_slot_id, lock.free_slot_id), ("LL-A.2", "LL-A.1"))
                self.assertFalse(lock.can_accept_wafer())
                to_input()
                self.assertIsNone(second.ready_for_pickup_at_s)
                env.run()
                self.assertIsNone(second.ready_for_pickup_at_s)
                lock.accept_wafer(third)
                self.assertIs(lock.slots["LL-A.2"].current_wafer, second)
                self.assertIs(lock.current_wafer, second)
                self.assertEqual(lock.occupied_slot_ids, ("LL-A.2", "LL-A.1"))
                to_pickup()
                env.run()
                self.assertEqual((second.ready_for_pickup_at_s, third.ready_for_pickup_at_s), (30, 30))
                snapshot = lock.get_snapshot()
                self.assertIs(lock.release_wafer(), second)
                self.assertIs(lock.release_wafer(), third)
                self.assertEqual(lock.wafer_count, 0)
                self.assertIsNone(lock.current_wafer)
                self.assertEqual(snapshot["current_slot_id"], "LL-A.2")
                self.assertEqual(snapshot["current_wafer_id"], "W2")
                self.assertEqual((snapshot["direction"], snapshot["wafer_count"], snapshot["capacity"]),
                                 (direction, 2, 2))
                self.assertEqual(snapshot["slots"]["LL-A.1"]["current_wafer_id"], "W3")
                self.assertEqual(snapshot["slots"]["LL-A.2"]["current_wafer_id"], "W2")
