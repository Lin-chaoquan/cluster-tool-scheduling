"""用同一场景的真实重投结果检查离线 WPH 上限的适用范围。"""

import unittest

from evaluation.audit_v2_wph import check_cases, restart_capacity
from evaluation.resume_limits import resume_limits
from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from simulator.config import load_config
from visualization.policy import choose


class WphAuditTests(unittest.TestCase):
    def test_restart_bound_is_not_a_resume_bound(self):
        for recipe, window, expected in (
            ([300, 0, 0, 0, 100, 0, 0, 0, 0], ["PM1", 315, 615], (1250, 980)),
            ([100, 0, 0, 0, 300, 0, 0, 0, 0], ["PM5", 505, 805], (1285, 1015)),
        ):
            case = dict(version=1, recipes={"A": recipe}, batch={"W01": ["A", 0]}, faults=[window])
            device = load_config()[0]
            device["PM"].update(processing_fault="restart", cleaning_fault="resume")
            lower = restart_capacity(case, device)
            self.assertEqual(lower, 1167)
            for mode, seconds in zip(("restart", "resume"), expected):
                with self.subTest(pm=window[0], mode=mode):
                    device["PM"]["processing_fault"] = mode
                    env = make_env(case, config=device)
                    m = run_episode(RLAdapter(env), choose)["metrics"]
                    self.assertTrue(m["all_successful"])
                    self.assertEqual(m["residence_violation_count"], 0)
                    self.assertEqual(m["processing_interruptions"], 1)
                    self.assertEqual(m["elapsed_s"], seconds)
                    self.assertAlmostEqual(m["wph"], 3600 / seconds)
                    if mode == "restart":
                        self.assertGreaterEqual(seconds, lower)
                    else:
                        self.assertLess(seconds, lower)
                        limits = resume_limits(case, device)
                        self.assertEqual(limits["no_hit_lower_s"], lower)
                        self.assertEqual(limits["fault_lower_s"], 947)
                        self.assertLessEqual(limits["fault_lower_s"], seconds)
                        with self.assertRaisesRegex(ValueError, "不能用于加工续作"):
                            restart_capacity(case, device)

    def test_rate_and_success_filter(self):
        table = {"sample": {"total_wafers": 2, "normal_upper_wph": 30}}
        ok = dict(
            case="sample",
            mode="normal",
            rule="A",
            total=2,
            completed=2,
            elapsed_s=300,
            makespan_s=300,
            wph=24,
            success="1",
            all_successful="True",
            damaged_count=0,
            residence_violation_count=0,
        )
        failed = dict(ok, rule="B", success="0", all_successful="False", completed=1, wph=12, damaged_count=1)
        self.assertEqual(check_cases([ok, failed], table), (2, {"normal": 1}))
        for bad in (
            dict(ok, wph=25),
            dict(ok, damaged_count=1),
            dict(ok, elapsed_s=200, makespan_s=200, wph=36),
        ):
            with self.assertRaises(ValueError):
                check_cases([bad], table)
