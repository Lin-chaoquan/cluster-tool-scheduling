"""FOUP 装卸互锁、批次分类和实物库存。"""
import json
import unittest
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import simpy

from simulator.config import DEFAULT_CONFIG
from simulator.devices import FOUP, FOUPState
from simulator.wafer import Wafer


class FOUPTests(unittest.TestCase):
    def setUp(self):
        self.env = simpy.Environment()
        self.wafers = {wafer_id: Wafer(wafer_id, "single") for wafer_id in ("W01", "W02")}
        self.foup = FOUP(self.env, "FOUP-01", 2, self.wafers)

    def test_capacity_and_identity(self):
        with self.assertRaises(ValueError):
            FOUP(self.env, "FOUP-01", 1, self.wafers)
        with self.assertRaises(ValueError):
            FOUP(self.env, "FOUP-01", 2, {"W01": self.wafers["W01"], "W02": self.wafers["W01"]})

    def test_batch_and_damage_accounting(self):
        """一片成品、一片损坏，判损后仍需等待实际清退及外部清场。"""
        foup = self.foup
        foup.start_pick("W01")
        foup.finish_pick("W01")
        self.assertEqual((foup.resident_count, foup.wip_count), (1, 1))
        self.wafers["W01"].completed_stages = 2
        self.env.run(until=687)
        foup.start_return(self.wafers["W01"])
        self.assertIs(foup.state, FOUPState.RETURNING)
        self.assertIs(foup.current_wafer, self.wafers["W01"])
        self.assertNotIn("W01", foup.resident_wafers)
        self.env.run(until=692)
        foup.finish_return(self.wafers["W01"])
        self.assertIs(foup.resident_wafers["W01"], self.wafers["W01"])
        foup.mark_damaged("W02")
        self.assertEqual((foup.finished_count, foup.damaged_count, foup.resident_count), (1, 1, 2))
        self.assertTrue(foup.all_classified)
        self.assertFalse(foup.all_successful)
        self.assertFalse(foup.batch_ended(equipment_clear=True))
        foup.confirm_removal("W02")
        self.assertEqual((foup.finished_count, foup.damaged_count, foup.resident_count), (1, 1, 1))
        self.assertFalse(foup.batch_ended(equipment_clear=False))
        self.assertTrue(foup.batch_ended(equipment_clear=True))

    def test_return_rejects_a_different_instance_with_the_same_id(self):
        wafer = self.wafers["W01"]
        self.foup.start_pick(wafer.wafer_id)
        self.foup.finish_pick(wafer.wafer_id)
        self.foup.start_return(wafer)
        before = self.foup.get_snapshot()
        with self.assertRaises(ValueError):
            self.foup.finish_return(Wafer("W01", "single"))
        self.assertEqual(self.foup.get_snapshot(), before)
        self.foup.finish_return(wafer)
        self.assertIs(self.foup.resident_wafers["W01"], wafer)

    def test_repeated_fault_returns_restore_only_waiting_inventory(self):
        foup, wafer = self.foup, self.wafers["W01"]
        wafer.completed_stages = 1
        for count in (1, 2):
            foup.start_pick("W01")
            foup.finish_pick("W01")
            self.assertEqual(foup.reentry_wafer_ids, ())
            wafer.interrupted_stage = 2
            wafer.interrupted_pm_id = "PM6"
            wafer.remaining_processing_s = 150 / count
            wafer.return_required = True
            wafer.interruption_count += 1
            foup.start_fault_return(wafer)
            self.assertIs(foup.state, FOUPState.RETURNING_FOR_REENTRY)
            self.assertFalse(foup.is_waiting("W01"))
            self.assertEqual((foup.resident_count, foup.wip_count), (1, 1))
            self.env.run(until=count * 100)
            foup.finish_fault_return(wafer)
            self.assertIs(foup.resident_wafers["W01"], wafer)
            self.assertTrue(foup.is_waiting("W01"))
            self.assertEqual(foup.get_snapshot()["reentry_wafer_ids"], ["W01"])
            self.assertEqual((foup.resident_count, foup.waiting_count, foup.wip_count), (2, 2, 0))
            self.assertEqual((foup.total_count, foup.finished_count, foup.damaged_count), (2, 0, 0))
            self.assertFalse(foup.batch_ended(equipment_clear=True))
            self.assertEqual((wafer.reentry_count, wafer.last_return_to_foup_at_s), (count, count * 100))
            self.assertFalse(wafer.return_required)
            self.assertIsNone(wafer.returned_at_s)
            self.assertEqual((wafer.completed_stages, wafer.interrupted_stage), (1, 2))
            self.assertEqual(wafer.remaining_processing_s, 150 / count)

    def test_fault_return_must_match_operation_and_instance(self):
        foup, wafer = self.foup, self.wafers["W01"]
        foup.start_pick("W01")
        foup.finish_pick("W01")
        with self.assertRaises(ValueError):
            foup.start_fault_return(wafer)
        wafer.return_required = True
        wafer.interrupted_stage = 1
        wafer.interrupted_pm_id = "PM1"
        wafer.remaining_processing_s = 25
        wafer.interruption_count = 1
        with self.assertRaises(ValueError):
            foup.start_return(wafer)
        foup.start_fault_return(wafer)
        before = foup.get_snapshot()
        with self.assertRaises(ValueError):
            foup.finish_return(wafer)
        with self.assertRaises(ValueError):
            foup.finish_fault_return(copy(wafer))
        self.assertEqual(foup.get_snapshot(), before)
        self.assertEqual(wafer.reentry_count, 0)
        foup.finish_fault_return(wafer)
        with self.assertRaises(ValueError):
            foup.finish_fault_return(wafer)
        self.assertEqual(wafer.reentry_count, 1)

    def test_config_preserves_order_and_identity(self):
        path = DEFAULT_CONFIG.with_name("device_models.json")
        configured_ids = json.loads(path.read_text(encoding="utf-8"))["FOUP"]["initial"]["wafer_ids"]
        wafers = {wafer_id: Wafer(wafer_id, "single") for wafer_id in reversed(configured_ids)}
        foup = FOUP.from_json(self.env, path, wafers)
        self.assertEqual(foup.get_snapshot()["wafer_ids"], configured_ids)
        first_id = configured_ids[0]
        foup.start_pick(wafer_id=first_id)
        self.assertIs(foup.current_wafer, wafers.pop(first_id))
        with self.assertRaises(ValueError):
            FOUP.from_json(self.env, path, wafers)

    def test_from_json_checks_ids_before_matching_instances(self):
        models = json.loads(DEFAULT_CONFIG.with_name("device_models.json").read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "foup.json"
            for invalid in ("W01", [], ["W01", "W01"], ["W01", ["W02"]], ["W01", " "]):
                with self.subTest(invalid=invalid):
                    models["FOUP"]["initial"]["wafer_ids"] = invalid
                    path.write_text(json.dumps({"FOUP": models["FOUP"]}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, r"FOUP\.initial\.wafer_ids"):
                        FOUP.from_json(self.env, path, self.wafers)

    def test_paused_operation_keeps_wafer_and_inventory(self):
        foup = self.foup
        foup.start_pick("W01")
        foup.set_fault(True)
        before = foup.get_snapshot()
        with self.assertRaises(ValueError):
            foup.finish_pick("W01")
        self.assertEqual(before, foup.get_snapshot())
        self.assertIs(foup.state, FOUPState.PICKING)
        self.assertEqual(before["current_wafer_id"], "W01")
        self.assertTrue(before["is_faulted"])
        self.assertEqual(before["fault_started_at_s"], 0)
        foup.set_fault(False)
        foup.finish_pick("W01")
        self.assertIs(foup.state, FOUPState.IDLE)
        self.assertEqual(foup.resident_count, 1)

    def test_damage_cancels_only_the_affected_operation(self):
        foup = self.foup
        foup.start_pick("W01")
        foup.mark_damaged("W02")
        self.assertIs(foup.current_wafer, self.wafers["W01"])
        foup.mark_damaged("W01")
        self.assertIsNone(foup.current_wafer)
        self.assertIs(foup.state, FOUPState.IDLE)
        self.assertEqual((foup.resident_count, foup.waiting_count), (2, 0))
        with self.assertRaises(ValueError):
            foup.finish_pick("W01")
        with self.assertRaises(ValueError):
            foup.mark_damaged("W01")
        for wafer_id in self.wafers:
            foup.confirm_removal(wafer_id)
        self.assertTrue(foup.is_empty)
        self.assertTrue(foup.batch_ended(equipment_clear=True))
