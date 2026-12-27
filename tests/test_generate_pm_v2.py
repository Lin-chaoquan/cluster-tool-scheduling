"""四划分分层、真实加工命中与未来故障隔离。无需完整数据包。"""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from rl_adapter.training import TrainingEnv
from scenarios import generate_pm_v2 as pm
from simulator.config import DEFAULT_CONFIG
from visualization.policy import choose


SMALL = Path(__file__).parent / "fixtures/task1_two_pm_faults.json"


class PMV2Tests(unittest.TestCase):
    def setUp(self):
        self.sample = json.loads(SMALL.read_text(encoding="utf-8"))
        self.clean = dict(self.sample, faults=[])

    def test_source_sharing_counts_endpoints_and_stability(self):
        rows = [dict(split=s, source_id=f"{s}_{i:04}", tag=t)
                for s in pm.MAX_DURATION for i in range(128)
                for t in (["control" if i % 2 else "vary"] if s == "train"
                          else ["control", "timing", "length", "bottleneck"])]
        plans = pm.plans(rows)
        self.assertEqual(plans, pm.plans(reversed(rows)))
        self.assertEqual(len(plans), 512)
        for split, limit in pm.MAX_DURATION.items():
            selected = [plans[f"{split}_{i:04}"] for i in range(128)]
            grouped = Counter((len(specs), stage) for stage, _, _, specs in selected)
            self.assertEqual(grouped[2, 1], 48 if split == "stress" else 32)
            self.assertEqual(grouped[2, 1], grouped[2, 2])
            self.assertEqual(grouped[1, 1], grouped[1, 2])
            durations = {value for *_, specs in selected for _, value in specs}
            self.assertEqual((min(durations), max(durations)), (15, limit))
            self.assertTrue({15, 60, 61, 180, 181, 300, 301}.issubset(durations))

    def test_actual_hits_with_overlapping_or_sequential_stops(self):
        for specs, second, overlap in [(((50, 300), (50, 15)), 1, True),
                                       (((25, 15), (75, 600)), 2, False)]:
            with self.subTest(specs=specs):
                case, records = pm.place(self.clean, DEFAULT_CONFIG, (1, 1, second, specs))
                events = pm.verify(case, DEFAULT_CONFIG, records)
                a, b = case["faults"]
                self.assertNotEqual(a[0], b[0])
                self.assertLess(a[1], b[1])
                self.assertEqual(a[2] > b[1], overlap)
                if overlap:
                    self.assertEqual(case, self.sample)
                self.assertEqual(self.clean["faults"], [])
                self.assertEqual([e["event_index"] for e in events], [1, 2])
                for e in events:
                    self.assertLessEqual(e["earliest_s"], e["processing_start_s"])
                    self.assertLess(e["processing_start_s"], e["start_s"])
                    self.assertGreater(e["remaining_s"], 0)
                records[1]["remaining_s"] += 1
                with self.assertRaises(ValueError):
                    pm.verify(case, DEFAULT_CONFIG, records)

    def test_single_stop_stage_two_and_invalid_sources(self):
        plan = (2, 1, 1, ((25, 60),))
        case, records = pm.place(self.clean, DEFAULT_CONFIG, plan)
        self.assertEqual(len(case["faults"]), 1)
        event, = pm.verify(case, DEFAULT_CONFIG, records)
        self.assertEqual(event["stage"], 2)
        self.assertGreater(event["start_s"], 235)
        with self.assertRaises(ValueError):
            pm.place(case, DEFAULT_CONFIG, plan)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                pm.build(root, root, 1)
            (root / "manifest.csv").write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                pm.build(root, root / "new", 1)
            self.assertFalse((root / "new").exists())

    def test_no_leak_of_second_stop_or_recovery(self):
        single = dict(self.sample, faults=self.sample["faults"][:1])
        delayed = dict(self.sample, faults=[["PM1", 95, 395], ["PM2", 135, 235]])
        def frame(case, second):
            t = TrainingEnv()
            return t.reset(mode="expert", scenario=case, start_time=second, policy=choose)
        for t in (0, 95, 134.5):
            self.assertEqual(frame(single, t), frame(self.sample, t))
        self.assertNotEqual(frame(single, 135), frame(self.sample, 135))
        self.assertEqual(frame(delayed, 149), frame(self.sample, 149))
        self.assertNotEqual(frame(delayed, 150), frame(self.sample, 150))
