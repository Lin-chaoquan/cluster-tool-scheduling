"""核对工作台无故障上限的适用条件、工期和产能口径。"""
from copy import deepcopy
import unittest

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from run_simulation import run_episode
from simulator.config import load_config
from visualization.baselines import spt
from visualization.limits import estimate_limits


SINGLE = [200] * 4 + [300] * 5
R02 = [180] * 4 + [330] * 3 + [0, 0]


def batch(n, name="single"):
    return {f"W{i + 1:02}": [name, 0] for i in range(n)}


class LimitsTests(unittest.TestCase):
    def setUp(self):
        self.devices = load_config()[0]

    def test_verified_batch_times_and_rates(self):
        for row, n, lower, feasible, steady in (
            (SINGLE, 25, 2537, 2880, 40),
            (SINGLE, 50, 4787, 5130, 40),
            (R02, 25, 3822, 3822, 3 * 3600 / 390),
            (R02, 50, 7012, 7012, 3 * 3600 / 390),
        ):
            with self.subTest(n=n, lower=lower):
                self.devices["FOUP"]["initial"]["capacity"] = n
                # 以物理参数和实际需求识别，不依赖配方名或未投片的配方。
                recipes = {"single": row, "unused": [10] * 9}
                result = estimate_limits(recipes, batch(n), self.devices)
                self.assertTrue(result["available"])
                self.assertEqual(result["lower_s"], lower)
                self.assertEqual(result["feasible_s"], feasible)
                self.assertEqual(result["optimal"], lower == feasible)
                self.assertEqual(result["arm_s" if row == SINGLE else "pm_s"], lower)
                self.assertAlmostEqual(result["steady_wph"], steady)
                self.assertAlmostEqual(result["batch_wph"], 3600 * n / lower)

    def test_single_wafer_and_small_batches(self):
        for n, pm in ((1, 692), (2, 722), (5, 952), (6, 1052)):
            with self.subTest(n=n):
                result = estimate_limits({"single": SINGLE}, batch(n), self.devices)
                self.assertEqual(result["pm_s"], pm)
                self.assertIsNone(result["feasible_s"])
                self.assertFalse(result["optimal"])
                case = dict(version=1, recipes={"single": SINGLE}, batch=batch(n))
                metrics = run_episode(RLAdapter(make_env(case)), spt)["metrics"]
                self.assertTrue(metrics["all_successful"])
                self.assertLessEqual(result["lower_s"], metrics["makespan_s"])

    def test_worked_examples_use_independent_constraints(self):
        self.devices["FOUP"]["initial"]["capacity"] = 50
        for n, first, last, arm, rate in ((25, 2252, 2202, 2537, 35.47),
                                          (50, 3882, 4002, 4787, 37.60)):
            result = estimate_limits({"single": SINGLE}, batch(n), self.devices)
            self.assertEqual(result["pm_stages_s"], [first, last])
            self.assertEqual(result["pm_s"], max(first, last))
            self.assertEqual(result["arm_s"], arm)
            self.assertEqual(round(result["batch_wph"], 2), rate)
        # V2 的 25 片单配方算例，只有两个末道腔兼容。
        row = [82, 0, 82, 82, 0, 0, 0, 168, 168]
        result = estimate_limits({"single": row}, batch(25), self.devices)
        self.assertEqual(result["pm_stages_s"][1], 3178)
        self.assertEqual(result["lower_s"], 3178)
        self.assertEqual(round(result["batch_wph"], 2), 28.32)

    def test_recipe_specific_demand_and_mixed_chambers(self):
        recipes = {"A": [180, 0, 0, 0] + [100] * 5, "B": [100] * 9}
        wafers = batch(8, "A") | {"X": ("B", 0), "Y": ("B", 0)}
        before = deepcopy((recipes, wafers, self.devices))
        result = estimate_limits(recipes, wafers, self.devices)
        self.assertEqual(result["lower_s"], 192 + 180 + 100 + 7 * 240)
        self.assertEqual(result["steady_wph"], 3600 / 240 * 10 / 8)
        self.assertEqual(result["bottleneck"], "首道 PM")
        self.assertIsNone(result["feasible_s"])
        self.assertEqual(before, (recipes, wafers, self.devices))

    def test_other_tbs_and_fractional_pm_times_never_reuse_reference(self):
        for inbound, outbound in ((40, 3), (55, 4), (65, 5)):
            self.devices["TBS"]["slots_s"] = {"IN": inbound, "OUT": outbound}
            result = estimate_limits({"single": R02}, batch(25), self.devices)
            self.assertEqual(result["lower_s"], 3822 - 52 + inbound + outbound)
            self.assertIsNone(result["feasible_s"])
            self.assertFalse(result["optimal"])
        changed = [123.5] + SINGLE[1:]
        result = estimate_limits({"single": changed}, batch(25), load_config()[0])
        self.assertTrue(result["available"])
        self.assertIsNone(result["feasible_s"])
        self.assertFalse(result["optimal"])

    def test_unsupported_equipment_and_inputs(self):
        for device, key, value in (
            ("LL", "switch_s", {"pump_down": 8, "vent": 12}),
            ("TBS", "stations", ["TBS-A"]),
            ("TM", "pick_s", 4),
            ("PM", "residence_limit_s", 25),
            ("PM", "clean_s", 35),
        ):
            with self.subTest(key=key):
                devices = deepcopy(self.devices)
                devices[device][key] = value
                self.assertFalse(estimate_limits({"single": SINGLE}, batch(25), devices)["available"])
        for row, wafers in (
            (SINGLE, {"W": ["single", 1]}), (SINGLE, {}), (SINGLE, batch(26)),
            ([0] * 4 + [300] * 5, batch(1)), ([5] * 9, batch(1)), ([float("nan")] * 9, batch(1)),
        ):
            result = estimate_limits({"single": row}, wafers, self.devices)
            self.assertFalse(result["available"])
            self.assertTrue(result["reason"])
