"""系统一致性校验。正常轨迹使用真实交接，异常用例只破坏一个现场条件。"""
import unittest
from copy import copy

from simulator import ClusterToolSimulator
from simulator.invariants import InvariantError, validate_invariants


class InvariantTests(unittest.TestCase):
    def setUp(self):
        self.sim = ClusterToolSimulator(batch={"W": ("single", 0)}, auto_cycle=True,
                                       check_invariants=True)
        self.wafer = self.sim.wafers["W"]

    def load_pm(self):
        """先启动动作再检查，取片期间的目标引用不能计为第二片。"""
        for actuator, action, target, until in [
            ("EFEM", "LOAD", "single", 25), ("TMA", "PICK", "LL-A", 30),
            ("TMA", "ROTATE", "PM1", 40), ("TMA", "PLACE", "PM1", 45),
        ]:
            self.sim.execute_action(actuator, action, target)
            validate_invariants(self.sim)
            self.sim.advance_to(until)

    def test_parallel_preposition_during_load_is_read_only(self):
        sim = self.sim
        sim.execute_action("TMA", "ROTATE", "PM1")
        sim.advance_to(10)
        sim.execute_action("EFEM", "LOAD", "single")
        sim.execute_action("TMA", "ROTATE", "LL-A")
        sim.advance_to(12.5)
        before = sim.get_snapshot(), sim.recorder.snapshot(), sim.env.peek()
        validate_invariants(sim)
        self.assertEqual((sim.get_snapshot(), sim.recorder.snapshot(), sim.env.peek()), before)
        self.assertEqual(sim.transfers.reserved_by, {"LL-A": "EFEM"})

    def test_timeout_during_pick_then_deferred_clean_and_disposal(self):
        self.load_pm()
        sim = self.sim
        sim.advance_to(271)
        sim.execute_action("TMA", "PICK", "PM1")
        sim.set_device_fault("PM1")
        sim.advance_to(275)
        self.assertIsNone(self.wafer.damage_reason)
        sim.advance_to(275.5)
        self.assertEqual(self.wafer.damage_reason, "residence_timeout")
        validate_invariants(sim)
        sim.advance_to(276)
        self.assertEqual(sim.process_modules["PM1"].paused_remaining_s, 50)
        sim.set_device_fault("PM1", False)
        sim.execute_action("TMA", "ROTATE", "LL-B")
        sim.advance_to(286)
        sim.execute_action("TMA", "PLACE", "LL-B")
        sim.advance_to(301)
        sim.execute_action("EFEM", "EXIT")
        validate_invariants(sim)
        sim.advance_to(306)
        self.assertEqual(self.wafer.location_id, "ISOLATED")
        self.assertFalse(sim.is_finished())
        sim.advance_to(326)
        self.assertTrue(sim.is_finished())
        validate_invariants(sim)

    def test_duplicate_or_substituted_wafer(self):
        lock = self.sim.load_locks["LL-A"]
        lock.accept_wafer(self.wafer)
        with self.assertRaisesRegex(InvariantError, "W 同时位于 FOUP 和 LL-A"):
            validate_invariants(self.sim)
        lock.slots[lock.current_slot_id].current_wafer = copy(self.wafer)
        with self.assertRaisesRegex(InvariantError, "LL-A 的 W 与批次实例不一致"):
            validate_invariants(self.sim)

    def test_second_lock_slot_counts_and_has_its_own_reservation(self):
        sim = ClusterToolSimulator(batch={"a": ("single", 0), "b": ("single", 0)},
                                   check_invariants=True)
        lock = sim.efem.load_lock
        sim.execute_action("EFEM", "LOAD", "single")
        sim.advance_to(15)
        second = lock.free_slot_id
        sim.execute_action("EFEM", "LOAD", "single")
        self.assertEqual(sim.transfers.reserved_slots, {lock.device_id: second})
        validate_invariants(sim)
        sim.advance_to(40)
        self.assertIs(lock.slots[second].current_wafer, sim.wafers["b"])
        sim.execute_action("TMA", "PICK", "LL-A")
        self.assertEqual(sim.transfers.reserved_slots, {lock.device_id: lock.current_slot_id})
        validate_invariants(sim)
        lock.slots[second].current_wafer = lock.current_wafer
        with self.assertRaisesRegex(InvariantError, "a 同时位于"):
            validate_invariants(sim)

    def test_lock_slot_and_fifo_must_match(self):
        self.sim.execute_action("EFEM", "LOAD", "single")
        self.sim.advance_to(15)
        lock = self.sim.efem.load_lock
        source, target = lock.current_slot_id, lock.free_slot_id
        lock.slots[target].current_wafer = self.wafer
        lock.slots[source].current_wafer = None
        with self.assertRaisesRegex(InvariantError, "LL-A 出片队列"):
            validate_invariants(self.sim)

    def test_missing_wafer_or_incorrect_location(self):
        self.sim.execute_action("EFEM", "LOAD", "single")
        self.wafer.location_id = "LL-A"
        with self.assertRaisesRegex(InvariantError, "W 登记位置 LL-A 与实际位置 EFEM"):
            validate_invariants(self.sim)
        self.sim.efem.current_wafer = None
        with self.assertRaisesRegex(InvariantError, "W 缺少物理位置"):
            validate_invariants(self.sim)

    def test_stale_timer_detected_automatically_after_settlement(self):
        self.sim.execute_action("EFEM", "LOAD", "single")
        self.sim.efem.scheduled_end_at_s = None
        with self.assertRaisesRegex(InvariantError, "EFEM.*计时器"):
            self.sim.advance_to(1)

    def test_wrong_reservation_owner(self):
        self.sim.execute_action("EFEM", "LOAD", "single")
        self.sim.transfers._reserved_by["LL-A"] = "TMA"
        with self.assertRaisesRegex(InvariantError, "端口预约.*LL-A.*EFEM.*TMA"):
            validate_invariants(self.sim)

    def test_processing_progress_and_deadline(self):
        self.load_pm()
        self.wafer.completed_stages = 1
        with self.assertRaisesRegex(InvariantError, "PM1.*W.*工艺阶段"):
            validate_invariants(self.sim)
        self.wafer.completed_stages = 0
        self.sim.advance_to(245)
        self.wafer.residence_deadline_s += 1
        with self.assertRaisesRegex(InvariantError, "PM1.*驻留截止"):
            validate_invariants(self.sim)

    def test_incorrect_damage_count(self):
        self.load_pm()
        self.sim.foup.mark_damaged("W")  # 故意只改 FOUP 账目
        with self.assertRaisesRegex(InvariantError, "FOUP.*判损"):
            validate_invariants(self.sim)

    def test_interruption_preserves_stage_and_requires_return(self):
        self.load_pm()
        self.sim.advance_to(100)
        self.sim.set_device_fault("PM1")
        validate_invariants(self.sim)
        self.assertEqual(self.wafer.remaining_processing_s, 145)
        self.wafer.interrupted_stage = 2
        with self.assertRaisesRegex(InvariantError, "W.*中断工序"):
            validate_invariants(self.sim)
        self.wafer.interrupted_stage = 1
        self.wafer.return_required = False
        with self.assertRaisesRegex(InvariantError, "W.*故障回盒次数"):
            validate_invariants(self.sim)

    def test_wafer_milestones_must_have_happened(self):
        self.load_pm()
        self.wafer.processing_completed_at_s = 635
        with self.assertRaisesRegex(InvariantError, "W.*末道完工"):
            self.sim.validate_state()
