"""EFEM 的自动计时、气压互锁、故障续作和清退交接。"""
import json
import unittest

import simpy

from simulator.config import DEFAULT_CONFIG
from simulator.devices import EFEM, EFEMState, FOUP, FOUPState, LL
from simulator.wafer import Wafer


class EFEMTests(unittest.TestCase):
    def setUp(self):
        self.env = simpy.Environment()
        self.wafer = Wafer("W01", "single")
        self.foup = FOUP(self.env, "FOUP-01", 1, {"W01": self.wafer})
        self.load_lock = LL(self.env, "LL-A", "ATM", 10)
        self.unload_lock = LL(self.env, "LL-B", "ATM", 10, direction="OUT")
        self.placements = []
        self.transfers = []
        self.efem = EFEM(
            self.env, "EFEM-01", self.foup, self.load_lock, self.unload_lock,
            on_placement=lambda: self.placements.append(self.env.now),
            on_transfer=lambda wafer: self.transfers.append((self.env.now, wafer)),
        )

    def test_pause_and_resume_during_transport(self):
        """两次停机通知只暂停一次，旧计时事件不能启动放片或完成交接。"""
        efem = self.efem
        efem.start_load("W01")
        self.assertIs(efem.state, EFEMState.TRANSPORTING)
        self.assertEqual(efem.remaining_time_s, 15)
        self.env.run(until=10)
        efem.set_fault(True)
        self.env.run(until=14)
        efem.set_fault(True)
        self.assertEqual(efem.state_started_at_s, 10)
        self.assertEqual(efem.fault_started_at_s, 10)
        self.assertIsNone(efem.scheduled_end_at_s)
        self.env.run(until=20)
        self.assertEqual(efem.remaining_time_s, 5)
        self.assertFalse(self.placements)
        efem.set_fault(False)
        self.env.run(until=24)
        self.assertEqual(self.placements, [22])
        self.assertIs(efem.state, EFEMState.PLACING)
        self.assertEqual(efem.remaining_time_s, 1)
        self.assertFalse(self.transfers)
        self.env.run()
        self.assertEqual(self.transfers, [(25, self.wafer)])
        self.assertIs(self.transfers[0][1], self.wafer)
        self.assertIsNone(efem.current_wafer)
        self.assertIs(efem.state, EFEMState.IDLE)

    def test_pause_during_placement_does_not_repeat_placement(self):
        self.efem.start_load("W01")
        self.env.run(until=13.5)
        self.efem.set_fault(True)
        self.env.run(until=30)
        self.assertEqual(self.efem.get_snapshot()["remaining_time_s"], 1.5)
        self.assertFalse(self.transfers)
        self.efem.set_fault(False)
        self.env.run()
        self.assertEqual(self.placements, [12])
        self.assertEqual(self.transfers, [(31.5, self.wafer)])

    def test_fractional_start_preserves_total_duration(self):
        """分段计时后仍应在起始时刻加 15 秒的精确浮点值上交接。"""
        self.env.run(until=1.001)
        self.efem.start_load("W01")
        self.env.run()
        self.assertEqual(self.placements, [1.001 + 12])
        self.assertEqual(self.transfers, [(1.001 + 15, self.wafer)])

    def test_no_early_transport_during_venting(self):
        self.load_lock.start_pump_down()
        self.env.run()
        self.load_lock.start_vent()
        self.env.run(until=19.99)
        self.assertFalse(self.efem.can_load())
        with self.assertRaises(ValueError):
            self.efem.start_load("W01")
        self.assertIsNone(self.efem.current_wafer)
        self.env.run()
        self.assertTrue(self.efem.can_load())

    def test_load_requires_a_free_slot(self):
        self.load_lock.accept_wafer(Wafer("other1", "single"))
        self.assertTrue(self.efem.can_load())
        self.load_lock.accept_wafer(Wafer("other2", "single"))
        self.assertFalse(self.efem.can_load())
        with self.assertRaises(ValueError):
            self.efem.start_load("W01")
        self.assertIsNone(self.efem.current_wafer)

    def test_load_requires_a_waiting_wafer_in_the_box(self):
        self.foup.start_pick("W01")
        self.foup.finish_pick("W01")
        with self.assertRaises(ValueError):
            self.efem.start_load("W01")
        self.assertIsNone(self.efem.current_wafer)

    def test_empty_unload_lock_rejects_unload_even_with_a_wafer_in_foup(self):
        before = self.efem.get_snapshot()
        self.assertTrue(self.unload_lock.is_atmospheric)
        self.assertFalse(self.efem.can_unload())
        with self.assertRaises(ValueError):
            self.efem.start_unload()
        self.assertEqual(self.efem.get_snapshot(), before)
        self.assertIs(self.foup.resident_wafers["W01"], self.wafer)
        self.assertIsNone(self.efem.scheduled_end_at_s)

    def test_unload_uses_the_actual_lock_wafer_only_after_venting(self):
        self.foup.start_pick("W01")
        self.foup.finish_pick("W01")
        self.unload_lock.start_pump_down()
        self.env.run()
        self.unload_lock.accept_wafer(self.wafer)
        self.assertFalse(self.efem.can_unload())
        self.unload_lock.start_vent()
        with self.assertRaises(ValueError):
            self.efem.start_unload()
        self.env.run()
        self.assertTrue(self.efem.can_unload())
        self.efem.start_unload()
        self.assertIs(self.efem.current_wafer, self.unload_lock.current_wafer)
        # 单体测试中显式模拟交接模块释放源槽。
        self.assertIs(self.unload_lock.release_wafer(), self.efem.current_wafer)
        self.env.run()
        self.assertIs(self.transfers[0][1], self.wafer)
        self.assertEqual(self.transfers[0][0], 25)

    def test_unload_takes_only_the_oldest_wafer_on_each_trip(self):
        self.foup.start_pick("W01")
        self.foup.finish_pick("W01")
        second = Wafer("W02", "single")
        lock = self.unload_lock
        lock.start_pump_down()
        self.env.run()
        lock.accept_wafer(self.wafer)
        lock.accept_wafer(second)
        lock.start_vent()
        self.env.run()
        self.efem.start_unload()
        self.assertIs(lock.release_wafer(), self.wafer)
        self.assertIs(self.efem.current_wafer, self.wafer)
        self.assertIs(lock.current_wafer, second)
        self.assertFalse(self.efem.can_unload())
        self.env.run()
        self.assertTrue(self.efem.can_unload())
        self.efem.start_unload()
        self.assertIs(lock.release_wafer(), second)
        self.env.run()
        self.assertEqual(self.transfers, [(25, self.wafer), (30, second)])
        self.assertEqual(lock.wafer_count, 0)

    def test_disposal_exclusive_and_separate_from_good_returns(self):
        foup = self.foup
        foup.start_pick("W01")
        foup.finish_pick("W01")
        with self.assertRaises(ValueError):
            foup.start_disposal(self.wafer)
        self.wafer.damage_reason = "residence_timeout"
        foup.mark_damaged("W01")
        self.assertEqual(self.wafer.quality, "damaged")
        self.assertFalse(foup.batch_ended(equipment_clear=True))
        with self.assertRaises(ValueError):
            foup.start_return(self.wafer)
        self.unload_lock.start_pump_down()
        self.env.run()
        self.unload_lock.accept_wafer(self.wafer)
        self.unload_lock.start_vent()
        self.env.run()
        foup.start_disposal(self.wafer)
        self.efem.start_unload()
        self.unload_lock.release_wafer()
        self.assertIs(foup.state, FOUPState.DISPOSING)
        self.assertIs(self.efem.state, EFEMState.UNLOADING)
        with self.assertRaises(ValueError):
            foup.start_disposal(self.wafer)
        with self.assertRaises(ValueError):
            foup.finish_return(self.wafer)
        self.env.run()
        self.assertEqual(self.transfers, [(25, self.wafer)])
        foup.finish_disposal(self.wafer)
        self.assertEqual((foup.finished_count, foup.resident_count), (0, 0))
        self.assertEqual((foup.disposed_count, foup.damaged_count), (1, 1))
        self.assertTrue(foup.batch_ended(equipment_clear=True))
        self.assertFalse(foup.all_successful)
        with self.assertRaises(ValueError):
            foup.start_disposal(self.wafer)

    def test_config_rejects_wrong_connections_and_times(self):
        path = DEFAULT_CONFIG.with_name("device_models.json")
        devices = (self.foup, self.load_lock, self.unload_lock)
        efem = EFEM.from_json(self.env, path, *devices)
        self.assertEqual(efem.device_id, "EFEM-01")
        config = json.loads(path.read_text(encoding="utf-8"))["EFEM"]
        with self.assertRaises(ValueError):
            EFEM.from_config(self.env, config, self.foup, self.unload_lock, self.load_lock)
        config["timing_s"]["load_time"] = 14
        with self.assertRaises(ValueError):
            EFEM.from_config(self.env, config, *devices)

    def test_shared_clock_is_required(self):
        other_lock = LL(simpy.Environment(), "LL-B", "ATM", 10, direction="OUT")
        with self.assertRaises(ValueError):
            EFEM(self.env, "EFEM-01", self.foup, self.load_lock, other_lock)

    def test_unload_lock_must_point_towards_atmosphere(self):
        with self.assertRaisesRegex(ValueError, "方向"):
            EFEM(self.env, "EFEM-01", self.foup, self.load_lock, LL(self.env, "LL-B", "ATM", 10))
