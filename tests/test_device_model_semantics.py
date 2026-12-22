"""验证设备计时、晶圆交接和观测字段的业务含义。"""

import json
import unittest
from copy import copy

from simulator import Equipment
from simulator.device_models import BufferSlot, EFEM, FOUP, LL, PM, Wafer
from tests.test_device_models import PATH, first


class DeviceSemanticsTests(unittest.TestCase):
    """检查正常事件和被拒绝的事件对设备与晶圆的影响。"""

    def test_fractional_release_and_handoff(self) -> None:
        """输入 1.4 秒释放的晶圆，预期 13.4 秒开始放片，16.4 秒原片进入 LL-A。"""
        machine = Equipment(PATH, batch={"W01": ("single", 1.4)})
        wafer = machine.foup.wafers["W01"]
        machine.advance()
        machine.load("single")
        machine.advance()
        self.assertAlmostEqual(machine.now, 13.4)
        self.assertEqual(machine.efem.phase(machine.now), "PLACE")
        self.assertAlmostEqual(machine.efem.remaining_time(machine.now), 3)
        self.assertIs(machine.efem.active_wafer, wafer)
        machine.advance()
        self.assertAlmostEqual(machine.now, 16.4)
        self.assertIsNone(machine.efem.active_wafer)
        self.assertIs(machine.ll["LL-A"].active_wafer, wafer)

    def test_efem_pause_and_resume(self) -> None:
        """输入进片途中两次停机通知和一次恢复，预期只暂停一次并按剩余工时交片。"""
        wafer = Wafer("W01", "single")
        foup = FOUP("FOUP-01", 1, {"W01": wafer})
        efem = EFEM("EFEM-01", foup, LL("LL-A", "ATM", 10), LL("LL-B", "VAC", 10))
        efem.start_load("W01", 0)
        efem.set_fault(True, 10)
        efem.set_fault(True, 14)
        self.assertEqual(efem.state_start_time, 10)
        self.assertEqual(efem.remaining_time(20), 5)
        efem.set_fault(False, 20)
        self.assertEqual(efem.remaining_time(22), 3)
        with self.assertRaises(ValueError):
            efem.finish(24)
        self.assertIs(efem.finish(25), wafer)
        self.assertEqual(efem.phase(25), "IDLE")

    def test_wlc_continues_during_fault_and_pick(self) -> None:
        """输入完工待取期间的故障和 5 秒取片，预期 276 秒才持片并记录超时 1 秒。"""
        machine = Equipment(PATH, batch={"W01": ("single", 0)})
        first(machine)
        machine.advance(245)
        wafer = machine.pm["PM1"].active_wafer
        self.assertEqual(wafer.deadline, 275)
        machine.fault("PM1")
        machine.advance(271)
        machine.fault("PM1", False)
        self.assertEqual(wafer.deadline, 275)
        machine.act("TMA", "PICK", "PM1")
        machine.advance(275.5)
        self.assertFalse(machine.tm["TMA"].is_holding)
        self.assertIs(machine.pm["PM1"].active_wafer, wafer)
        self.assertEqual(machine.observe()["W"][0][22:25], [0, -0.5, 1])
        machine.advance()
        self.assertEqual(machine.now, 276)
        self.assertTrue(machine.tm["TMA"].is_holding)
        self.assertIsNone(wafer.deadline)
        self.assertEqual(machine.residence_log, [("W01", "PM1", 1)])

    def test_fault_during_pick_defers_full_cleaning(self) -> None:
        """输入取片期间的 PM 故障，预期按时离腔，恢复后执行完整的清洁周期。"""
        machine = Equipment(PATH, batch={"W01": ("single", 0)})
        first(machine)
        chamber = machine.pm["PM1"]
        self.assertEqual(chamber.recipe_time_index, 0)
        self.assertEqual(machine.pm["PM9"].recipe_time_index, 8)
        self.assertEqual(machine.ports["TBS-A.IN"].buffer_duration_s, 50)
        self.assertEqual(machine.tm["TMA"].action_durations_s["PICK"], 5)
        machine.advance(245)
        machine.act("TMA", "PICK", "PM1")
        machine.advance(247)
        machine.fault("PM1")
        machine.advance(250)
        self.assertEqual(chamber.mode, "PAUSED_CLEAN")
        self.assertEqual(chamber.paused_remaining_s, 50)
        self.assertEqual(machine.residence_log, [("W01", "PM1", 0)])
        machine.advance(270)
        machine.fault("PM1", False)
        self.assertEqual(chamber.mode, "CLEAN")
        self.assertEqual(chamber.due, 320)
        machine.advance(320)
        self.assertEqual(chamber.mode, "IDLE")

    def test_wafer_observation_layout(self) -> None:
        """输入两阶段兼容腔不同的配方，预期 W 按阶段、位置、计时和工时统计排列。"""
        recipes = {"single": [30, 0, 5, 0, 0, 24, 20, 0, 30]}
        machine = Equipment(PATH, recipes=recipes, batch={"W01": ("single", 0)})
        first(machine)
        machine.advance(75)  # 45 秒进入 PM1，加工 30 秒后完成第一阶段。
        wafer_features = machine.observe()["W"][0]
        self.assertEqual(len(wafer_features), 29)
        self.assertEqual(wafer_features[:3], [0, 1, 0])
        self.assertEqual(wafer_features[3:22], [0] * 10 + [1] + [0] * 8)  # PM1
        self.assertEqual(wafer_features[22:25], [0, 30, 1])
        self.assertEqual(wafer_features[25:], [5, 2, 20, 3])

    def test_completion_only_once_at_due_time(self) -> None:
        """输入提前和重复的完成事件，预期三类设备都抛出 ValueError 且保留原状态。"""
        load_lock = LL("LL-A", "ATM", 10)
        process_module = PM("PM1", {"clean_s": 50, "wlc_s": 30})
        buffer_slot = BufferSlot("TBS-A.IN", 50)
        load_lock.switch(0)
        process_module.enter("PROCESS", 0, 30)
        buffer_slot.enter("BUFFER", 0, 50)
        for device in (load_lock, process_module, buffer_slot):
            with self.subTest(device=device.device_id):
                device.active_wafer = Wafer("W01", "single", location=device.device_id)
                due_time = device.due
                self.assert_completion_rejected(device, due_time - 1)
                device.complete(due_time)
                self.assertEqual(device.active_wafer.ready, due_time)
                self.assert_completion_rejected(device, due_time)

    def assert_completion_rejected(self, device, event_time) -> None:
        """输入设备和无效完成时刻，断言拒绝事件后状态、计时和晶圆不变，无返回值。"""
        original_wafer = copy(device.active_wafer)
        original_state = (device.mode, device.state_start_time, device.due)
        with self.assertRaises(ValueError):
            device.complete(event_time)
        self.assertEqual((device.mode, device.state_start_time, device.due), original_state)
        self.assertEqual(device.active_wafer, original_wafer)

    def test_foup_batch_and_damage_accounting(self) -> None:
        """输入超容量、重复绑定及一片成品一片损坏的批次，预期拒绝无效批次且分类独立。"""
        good_wafer = Wafer("W01", "single")
        batch = {"W01": good_wafer, "W02": Wafer("W02", "single")}
        with self.assertRaises(ValueError):
            FOUP("FOUP-01", 1, batch)
        with self.assertRaises(ValueError):
            FOUP("FOUP-01", 2, {"W01": good_wafer, "W02": good_wafer})
        foup = FOUP("FOUP-01", 2, batch)
        foup.start_pick("W01", 0)
        foup.finish_pick("W01", 0)
        good_wafer.stage = 2  # 模拟引擎在回盒前已确认两段加工完成。
        foup.start_return("W01", 687)
        foup.finish_return("W01", 692)
        foup.mark_damaged("W02", 693)
        self.assertEqual((foup.finished_count, foup.damaged_count, foup.resident_count), (1, 1, 2))
        self.assertTrue(foup.all_classified)
        self.assertFalse(foup.all_successful)
        self.assertFalse(foup.batch_ended(equipment_clear=True))
        foup.confirm_removal("W02", 694)
        self.assertEqual((foup.finished_count, foup.damaged_count, foup.resident_count), (1, 1, 1))
        self.assertTrue(foup.batch_ended(equipment_clear=True))

    def test_foup_config_preserves_order_and_identity(self) -> None:
        """输入与配置顺序相反的晶圆映射，预期按清单绑定原片，缺片时拒绝初始化。"""
        configured_ids = json.loads(PATH.read_text(encoding="utf-8"))["FOUP"]["initial"]["wafer_ids"]
        wafers = {wafer_id: Wafer(wafer_id, "single") for wafer_id in reversed(configured_ids)}
        foup = FOUP.from_json(PATH, wafers)
        self.assertEqual(foup.snapshot(0)["wafers"], configured_ids)
        first_id = configured_ids[0]
        foup.start_pick(wid=first_id, now=1)
        self.assertIs(foup.active_wafer, wafers[first_id])
        del wafers[first_id]
        with self.assertRaises(ValueError):
            FOUP.from_json(PATH, wafers)
