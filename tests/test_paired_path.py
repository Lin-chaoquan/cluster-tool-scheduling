"""用手算的相对时刻校验双片轨迹、换腔覆盖和清洁时序。"""
import unittest
from collections import defaultdict

from environment import ClusterToolEnv
from tests.paired_path import paired_steps
from tests.test_batch_validation import CASES


# 每组的基准时刻均从首片开始进片算起。两片各记录两段加工的起止秒数。
# 最后两列为两片均已回盒的时刻，以及第 25 片单独运行的时长。
EXPECTED = {
    "single": ((60, 260, 350, 650), (100, 300, 390, 690), 752, 692),
    "mix1": ((60, 260, 350, 650), (100, 300, 390, 540), 712, 692),
    "mix2": ((60, 240, 330, 630), (100, 270, 360, 510), 692, 672),
    "mix3": ((60, 110, 260, 360), (100, 250, 340, 470), 532, 342),
}


class PairedPathTests(unittest.TestCase):
    def test_official_examples_two_wafers_at_a_time(self):
        for case, (recipes, _) in CASES.items():
            with self.subTest(case=case):
                order = tuple(recipes)
                batch = {f"W{i + 1:02}": (order[i % len(order)], 0) for i in range(25)}
                env = ClusterToolEnv(recipes=recipes, batch=batch, check_invariants=True)
                for until, commands in paired_steps(case):
                    _, _, done, blocked, info = env.step(commands, next_decision_at=until)
                    self.assertFalse(blocked)
                    self.assertEqual(info["time"], until)
                self.assertTrue(done)
                a_times, b_times, pair_s, tail_s = EXPECTED[case]
                metrics = env.get_metrics()
                self.assertEqual(metrics["makespan_s"], 12 * pair_s + tail_s)
                self.assertTrue(metrics["all_successful"])
                self.assertEqual((metrics["completed"], metrics["residence_violation_count"]), (25, 0))

                events = env.get_logs()
                times = defaultdict(list)
                used = defaultdict(set)
                switches = []
                for event in events:
                    kind = event["event"]
                    if kind in ("processing_started", "processing_completed"):
                        wafer = event["wafer_id"]
                        times[wafer].append(event["time"])
                        used[batch[wafer][0]].add(event["device_id"])
                    if kind == "switch" and len(event["occupied_slots"]) == 2:
                        switches.append((event["time"], event["device_id"], list(event["occupied_slots"].values())))

                expected_switches = []
                for index in range(12):
                    base = index * pair_s
                    pair = [f"W{2 * index + 1:02}", f"W{2 * index + 2:02}"]
                    self.assertEqual(times[pair[0]], [base + t for t in a_times])
                    self.assertEqual(times[pair[1]], [base + t for t in b_times])
                    outbound = pair[::-1] if b_times[-1] < a_times[-1] else pair
                    expected_switches.append((base + 30, "LL-A", pair))
                    expected_switches.append((base + pair_s - 20, "LL-B", outbound))
                self.assertEqual(switches, expected_switches)
                for recipe, row in recipes.items():
                    self.assertEqual(used[recipe], {f"PM{i + 1}" for i, seconds in enumerate(row) if seconds})

                # 出腔取片 5 秒后开始清洁，每次完整执行 50 秒。
                ends = [(e["device_id"], e["time"]) for e in events if e["event"] == "processing_completed"]
                self.assertEqual(len(ends), 50)
                for kind, delay in (("cleaning_started", 5), ("cleaning_completed", 55)):
                    actual = [(e["device_id"], e["time"]) for e in events if e["event"] == kind]
                    self.assertCountEqual(actual, [(pm, t + delay) for pm, t in ends])
