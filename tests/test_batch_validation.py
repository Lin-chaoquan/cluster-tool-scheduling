"""四组题面配方各走 25 片固定轨迹。逐片回盒后再进下一片，仅用于核对设备时序。"""
import unittest

from environment import ClusterToolEnv


# 混合组按 A、B 交替投片，共 13 片 A、12 片 B。末列是手算的整批秒数。
CASES = {
    "single": ({"A": [200] * 4 + [300] * 5}, 17300),
    "mix1": ({"A": [200] * 4 + [300] * 3 + [0] * 2,
              "B": [200] * 4 + [0] * 3 + [150] * 2}, 15500),
    "mix2": ({"A": [180] * 2 + [0] * 2 + [300] * 3 + [0] * 2,
              "B": [0] * 2 + [170] * 2 + [0] * 3 + [150] * 2}, 14880),
    "mix3": ({"A": [50] * 2 + [0] * 2 + [100] * 5,
              "B": [0] * 2 + [150] * 2 + [130] * 5}, 10110),
}


def fixed_steps(recipe, times, first, last, *, route=None):
    """每步给出发令后的等待秒数和联合动作。所有动作、朝向和工时均预先指定。"""
    if route is None:
        pm_a, pm_b = ("PM1", "PM5") if recipe == "A" else ("PM4", "PM8")
        route = pm_a, "TBS-A.IN", pm_b, "TBS-B.OUT"
    pm_a, inbound, pm_b, outbound = route
    load = {"EFEM": ("LOAD" if last else "LOAD_LAST", recipe)}
    if not first:
        load["TMA"] = ("ROTATE", "LL-A")
    if not first or inbound != "TBS-A.IN":
        load["TMB"] = ("ROTATE", inbound)
    yield 25, load
    for robot, source, target, wait_s in (
        ("TMA", "LL-A", pm_a, times[int(pm_a[2:]) - 1]),
        ("TMA", pm_a, inbound, 50),
        ("TMB", inbound, pm_b, times[int(pm_b[2:]) - 1]),
        ("TMB", pm_b, outbound, 2),
        ("TMA", outbound, "LL-B", 10),
    ):
        pick = {robot: ("PICK", source)}
        if source == inbound:
            pick["TMA"] = ("ROTATE", outbound)
        yield 5, pick
        yield 10, {robot: ("ROTATE", target)}
        yield 5 + wait_s, {robot: ("PLACE", target)}
    yield 5, {"EFEM": ("EXIT", None)}


class BatchValidationTests(unittest.TestCase):
    def test_all_recipes_with_full_batches(self):
        for case, (recipes, expected_s) in CASES.items():
            with self.subTest(case=case):
                order = tuple(recipes)
                batch = {f"W{i + 1:02}": (order[i % len(order)], 0) for i in range(25)}
                env = ClusterToolEnv(recipes=recipes, batch=batch, check_invariants=True)
                now = 0
                for index, (wafer_id, (recipe, _)) in enumerate(batch.items()):
                    start = now
                    for delay_s, actions in fixed_steps(recipe, recipes[recipe], first=start == 0,
                                                        last=index == len(batch) - 1):
                        now += delay_s
                        _, _, done, blocked, info = env.step(actions, next_decision_at=now)
                        self.assertFalse(blocked)
                        self.assertEqual(info["time"], now)
                    wafer = env.get_wafer_history()[wafer_id]
                    self.assertEqual((wafer["entered_at_s"], wafer["processing_started_at_s"],
                                      wafer["processing_completed_at_s"], wafer["returned_at_s"]),
                                     (start, start + 45, now - 57, now))
                self.assertTrue(done)
                metrics = env.get_metrics()
                self.assertEqual((metrics["completed"], metrics["makespan_s"]), (25, expected_s))
                self.assertEqual((metrics["damaged_count"], metrics["residence_violation_count"]), (0, 0))
