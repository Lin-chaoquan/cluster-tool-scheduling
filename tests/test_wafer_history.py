"""按实际交接时刻核对晶圆全程记录。"""
import unittest

import simpy

from environment import ClusterToolEnv
from environment.observation import EFEM_CODES, TM_CODES
from simulator import ClusterToolSimulator
from simulator.devices import BufferSlotState, EFEMState, FOUPState, LLState, PM, PMState, TMState
from simulator.wafer import Wafer
from tests.test_simulator import load_first_wafer_into_pm1, transfer_wafer


class WaferHistoryTests(unittest.TestCase):
    def test_normal_return_and_final_clean_are_separate(self):
        env = ClusterToolEnv(batch={"W": ("single", 0)}, faults=[("PM6", 660, 680)])
        sim = env.simulator
        load_first_wafer_into_pm1(sim)
        sim.advance_to(245)
        transfer_wafer(sim, "TMA", "PM1", "TBS-A.IN")
        sim.execute_action("TMA", "ROTATE", "TBS-B.OUT")
        sim.advance_to(315)
        transfer_wafer(sim, "TMB", "TBS-A.IN", "PM6")
        sim.advance_to(635)
        transfer_wafer(sim, "TMB", "PM6", "TBS-B.OUT")
        sim.advance_to(657)
        transfer_wafer(sim, "TMA", "TBS-B.OUT", "LL-B")
        sim.advance_to(687)
        sim.execute_action("EFEM", "EXIT")
        sim.advance_to(692)
        self.assertFalse(sim.is_finished())
        sim.advance_to(710)
        wafer = env.get_wafer_history()["W"]
        self.assertEqual(wafer["entered_at_s"], 0)
        self.assertEqual(wafer["processing_started_at_s"], 45)
        self.assertEqual(wafer["processing_completed_at_s"], 635)
        self.assertEqual(wafer["returned_at_s"], 692)
        self.assertIsNone(wafer["isolated_at_s"])
        self.assertEqual(env.get_metrics()["makespan_s"], 710)
        self.assertEqual(env.simulator.ports["PM6"].get_total_time_in_state_s(PMState.CLEANING), 50)
        env.reset()
        fresh = env.simulator.wafers["W"].get_snapshot()
        for field in ("entered_at_s", "processing_started_at_s", "processing_completed_at_s",
                      "returned_at_s", "isolated_at_s", "interrupted_stage", "interrupted_pm_id",
                      "remaining_processing_s", "last_return_to_foup_at_s"):
            self.assertIsNone(fresh[field])
        self.assertFalse(fresh["return_required"])
        self.assertEqual((fresh["interruption_count"], fresh["reentry_count"]), (0, 0))

    def test_second_stage_interrupted_twice_uses_last_remaining_work(self):
        clock = simpy.Environment()
        config = {"processing_fault": "resume", "clean_s": 50, "residence_limit_s": 30}
        first = PM(clock, "PM1", config)
        wafer = Wafer("W", "single")
        first.start_processing(wafer, 20)
        clock.run(until=21)
        first.release_wafer()
        for name, start, fault, left in (("PM6", 100, 102.5, 7.5), ("PM7", 200, 204, 3.5)):
            chamber = PM(clock, name, config)
            clock.run(until=start)
            chamber.start_processing(wafer, 10)
            clock.run(until=fault)
            chamber.trigger_fault()
            self.assertEqual(wafer.completed_stages, 1)
            self.assertEqual(wafer.interrupted_stage, 2)
            self.assertEqual(wafer.interrupted_pm_id, name)
            self.assertEqual(wafer.remaining_processing_s, left)
            chamber.release_wafer()
            chamber.recover()
            clock.run(until=start + 80)
            wafer.finish_fault_return(clock.now)
        self.assertEqual((wafer.interruption_count, wafer.reentry_count), (2, 2))
        self.assertEqual(wafer.last_return_to_foup_at_s, 280)
        clock.run(until=300)
        target = PM(clock, "PM8", config)
        target.start_processing(wafer, 20)
        self.assertEqual(target.processing_duration_s, 3.5)
        self.assertEqual(wafer.processing_started_at_s, 0)
        self.assertIsNone(wafer.processing_completed_at_s)
        clock.run(until=334)
        self.assertEqual(wafer.damage_reason, "residence_timeout")
        self.assertEqual(wafer.processing_completed_at_s, 303.5)
        self.assertIsNone(wafer.isolated_at_s)

    def test_return_and_reload_keep_original_entry_and_processing_start(self):
        sim = ClusterToolSimulator(batch={"W": ("single", 1)}, check_invariants=True,
                                   faults=[("PM1", 100, 125)])
        sim.advance_to(2.5)
        sim.execute_action("EFEM", "LOAD", "single")
        initial = sim.get_snapshot()["wafers"][0]
        self.assertEqual(initial["entered_at_s"], 2.5)
        sim.advance_to(27.5)
        transfer_wafer(sim, "TMA", "LL-A", "PM1")
        sim.advance_to(100)
        wafer = sim.wafers["W"]
        self.assertIsNone(initial["processing_started_at_s"])
        self.assertEqual(wafer.processing_started_at_s, 47.5)
        interrupted = sim.get_wafer_history()["W"]
        self.assertTrue(interrupted["return_required"])
        self.assertEqual(interrupted["interrupted_pm_id"], "PM1")
        self.assertEqual(interrupted["remaining_processing_s"], 147.5)
        self.assertIsNone(interrupted["damage_reason"])
        transfer_wafer(sim, "TMA", "PM1", "LL-B")
        self.assertIs(sim.ports["PM1"].state, PMState.CLEANING_PAUSED)
        sim.advance_to(130)
        sim.execute_action("EFEM", "EXIT")
        self.assertTrue(wafer.return_required)
        sim.advance_to(135)
        returned = sim.get_wafer_history()["W"]
        self.assertFalse(returned["return_required"])
        self.assertEqual(returned["last_return_to_foup_at_s"], 135)
        self.assertEqual(returned["interrupted_stage"], 1)
        self.assertEqual(returned["reentry_count"], 1)
        self.assertEqual(returned["interruption_count"], 1)
        self.assertFalse(wafer.is_returned)
        self.assertIsNone(wafer.isolated_at_s)
        self.assertIsNone(wafer.returned_at_s)
        self.assertFalse(sim.is_finished())
        sim.execute_action("EFEM", "RELOAD", "W")
        sim.execute_action("TMA", "ROTATE", "LL-A")
        sim.advance_to(160)
        self.assertEqual(wafer.interrupted_stage, 1)
        transfer_wafer(sim, "TMA", "LL-A", "PM2")
        self.assertIsNone(wafer.interrupted_stage)
        self.assertEqual(wafer.entered_at_s, 2.5)
        self.assertEqual(wafer.processing_started_at_s, 47.5)
        self.assertEqual(sim.ports["PM2"].scheduled_end_at_s, 380)
        self.assertEqual(sim.ports["PM1"].get_total_time_in_state_s(PMState.CLEANING), 50)
        self.assertTrue(interrupted["return_required"])
        self.assertEqual(returned["interrupted_stage"], 1)

    def test_reservations_are_read_only_and_follow_the_handoff(self):
        sim = ClusterToolSimulator()
        owners = sim.transfers.reserved_by
        sim.execute_action("EFEM", "LOAD", "single")
        self.assertEqual(owners, {"LL-A": "EFEM"})
        with self.assertRaises(TypeError):
            owners["LL-A"] = "TMA"
        sim.advance_to(15)
        self.assertEqual(owners, {})

    def test_non_pm_fault_states_reserved_without_enabling_injection(self):
        for state in (FOUPState, EFEMState, LLState, TMState, BufferSlotState):
            self.assertEqual(state.FAULT.value, "FAULT")
        self.assertEqual(EFEM_CODES[EFEMState.FAULT], 4)
        self.assertEqual(TM_CODES[TMState.FAULT], 4)
        sim = ClusterToolSimulator()
        for device in ("FOUP", "EFEM", "LL-A", "TMA", "TBS-A.IN"):
            with self.subTest(device=device), self.assertRaises(ValueError):
                sim.set_device_fault(device)
