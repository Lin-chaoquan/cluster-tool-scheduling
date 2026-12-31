"""V2 续作离线上界、配对回放和损片诊断。"""

import unittest
from copy import deepcopy

from evaluation.audit_resume import audit_resume, paired_rows, summarize
from evaluation.diagnose_resume import damage_details
from evaluation.replay_v2_modes import replay
from evaluation.resume_limits import _work_end, resume_limits
from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from simulator.config import load_config
from visualization.policy import choose


class ResumeLimitTests(unittest.TestCase):
    def setUp(self):
        self.device = load_config()[0]
        self.device["PM"].update(processing_fault="resume", cleaning_fault="resume")
        self.case = dict(
            version=1,
            recipes={"A": [300, 315, 0, 0, 100, 0, 0, 0, 0]},
            batch={"W01": ["A", 0]},
            faults=[["PM1", 145, 400], ["PM2", 325, 580]],
        )

    def test_two_interruptions_and_different_target_time(self):
        limit = resume_limits(self.case, self.device)
        env = make_env(self.case, config=self.device)
        m = run_episode(RLAdapter(env), choose)["metrics"]
        self.assertTrue(m["all_successful"])
        self.assertEqual(m["processing_interruptions"], 2)
        self.assertEqual(
            [
                (e["device_id"], e["duration_s"])
                for e in env.get_logs()
                if e["event"] == "processing_started"
            ][:3],
            [("PM1", 300), ("PM2", 200), ("PM1", 100)],
        )
        self.assertLessEqual(limit["hit_lower_s"], m["elapsed_s"])
        self.assertLess(limit["fault_lower_s"], limit["no_hit_lower_s"])
        self.assertGreaterEqual(limit["fault_upper_wph"], m["wph"])

    def test_completion_at_outage_and_unused_chamber(self):
        for pm in ("PM1", "PM4"):
            self.case["faults"] = [[pm, 345, 700]]
            limits = resume_limits(self.case, self.device)
            self.assertEqual(limits["fault_lower_s"], 592)
            m = run_episode(RLAdapter(make_env(self.case, config=self.device)), choose)["metrics"]
            self.assertTrue(m["all_successful"])
            self.assertEqual(m["processing_interruptions"], 0)
            self.assertLessEqual(limits["fault_lower_s"], m["elapsed_s"])

    def test_mixed_recipe_and_no_outages(self):
        self.case["recipes"]["B"] = [200, 0, 230, 180, 150, 140, 130, 0, 0]
        self.case["batch"]["W02"] = ["B", 0]
        for faults in ([], [["PM1", 60, 155], ["PM5", 562, 700]]):
            self.case["faults"] = faults
            before = deepcopy(self.case)
            limits = resume_limits(self.case, self.device)
            self.assertEqual(self.case, before)
            if not faults:
                self.assertEqual(limits["fault_lower_s"], limits["normal_lower_s"])
                self.assertIsNone(limits["hit_lower_s"])
            m = run_episode(RLAdapter(make_env(self.case, config=self.device)), choose)["metrics"]
            self.assertTrue(m["all_successful"])
            self.assertLessEqual(limits["fault_lower_s"], m["elapsed_s"])

    def test_fractional_availability(self):
        self.assertEqual(_work_end(45, 101, 2, []), 95.5)
        self.assertEqual(_work_end(45, 100, 2, [(40, 90), (50, 100)]), 142.5)
        self.assertEqual(_work_end(45, 10, 1, [(55, 130)]), 55)
        self.assertEqual(_work_end(45, 20, 1, [(55, 130)]), 140)

    def test_reject_incompatible_inputs_and_holdouts(self):
        for faults in ([["PM1", 120, 180], ["PM1", 210, 260]], [["PM0", 120, 180]], [["PM1", 120, 121]]):
            with self.assertRaises(ValueError):
                resume_limits(dict(self.case, faults=faults), self.device)
        for field in ("processing_fault", "cleaning_fault"):
            device = deepcopy(self.device)
            device["PM"][field] = "restart"
            with self.assertRaises(ValueError):
                resume_limits(self.case, device)
        for split in ("test", "stress"):
            with self.assertRaises(ValueError):
                audit_resume(None, split)
            with self.assertRaises(ValueError):
                replay((None, None, split + "_0000_control_pm"))

    def test_diagnostics_same_arm_only_and_strict_threshold(self):
        for gap, expected in ((0, 1), (4, 1), (5, 0), (20, 0)):
            logs = [
                dict(event="processing_completed", device_id=pm, wafer_id=w, time=t)
                for pm, w, t in (("PM5", "W01", 100), ("PM1", "W02", 100), ("PM7", "W03", 100 + gap))
            ]
            logs.append(dict(event="damaged", device_id="PM5", wafer_id="W01", residence_deadline_s=130))
            (item,) = damage_details(logs)
            self.assertEqual(item["peer"], "W03")
            self.assertEqual(item["conflict"], expected)
            self.assertIsNone(item["picked_s"])

    def test_pairs_refuse_missing_duplicate_and_wrong_bound(self):
        key = "validation_0000_control"
        table = {
            key: dict(
                total_wafers=1,
                fault_count=1,
                no_hit_lower_s=1167,
                hit_lower_s=947,
                fault_upper_wph=3600 / 947,
            )
        }
        a = dict(
            case=key,
            mode="fault",
            rule="REF",
            status="finished",
            total=1,
            completed=1,
            success="1",
            all_successful="True",
            processing_fault="restart",
            processing_interruptions=1,
            fault_returns=1,
            damaged_count=0,
            residence_violation_count=0,
            wph=3600 / 1250,
            elapsed_s=1250,
            makespan_s=1250,
        )
        b = dict(a, processing_fault="resume", elapsed_s=980, makespan_s=980, wph=3600 / 980)
        self.assertEqual(summarize(paired_rows([b, a], table))["faster"], 1)
        for rows in (
            [a],
            [a, a, b],
            [a, dict(b, success="0")],
            [a, dict(b, fault_returns=0)],
            [a, dict(b, wph=4, elapsed_s=900, makespan_s=900)],
        ):
            with self.assertRaises(ValueError):
                paired_rows(rows, table)
