"""缓冲站双向独立运行，未取出前不能重复占用。"""
import unittest

import simpy

from simulator.devices import BufferSlotState, TBS
from simulator.wafer import Wafer


class BufferStationTests(unittest.TestCase):
    def test_independent_slots_and_single_completion(self):
        env = simpy.Environment()
        completions = []
        station = TBS(env, "TBS-A", {"IN": 50, "OUT": 2}, on_completed=lambda slot, old:
                      completions.append((slot.device_id, old, slot.state, env.now)))
        incoming, outgoing = station.slots["IN"], station.slots["OUT"]
        first, second = Wafer("W01", "single"), Wafer("W02", "single")
        incoming.start_buffering(first)
        outgoing.start_buffering(second)
        env.run(until=3)
        self.assertEqual(incoming.remaining_time_s, 47)
        self.assertIsNone(first.ready_for_pickup_at_s)
        self.assertFalse(incoming.can_release_wafer())
        self.assertTrue(outgoing.can_release_wafer())
        self.assertFalse(outgoing.can_accept_wafer())
        self.assertEqual(second.ready_for_pickup_at_s, 2)
        with self.assertRaises(ValueError):
            incoming.release_wafer()
        with self.assertRaises(ValueError):
            outgoing.start_buffering(Wafer("W03", "single"))
        self.assertIs(outgoing.release_wafer(), second)
        self.assertIsNone(second.ready_for_pickup_at_s)
        self.assertIs(outgoing.state, BufferSlotState.EMPTY)
        self.assertTrue(outgoing.can_accept_wafer())
        env.run()
        self.assertEqual(first.ready_for_pickup_at_s, 50)
        self.assertEqual(incoming.get_snapshot()["current_wafer_id"], "W01")
        self.assertIs(incoming.release_wafer(), first)
        self.assertEqual(completions, [
            ("TBS-A.OUT", BufferSlotState.BUFFERING, BufferSlotState.READY_FOR_PICKUP, 2),
            ("TBS-A.IN", BufferSlotState.BUFFERING, BufferSlotState.READY_FOR_PICKUP, 50),
        ])
