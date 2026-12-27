"""单 PM 中断样本测试，仅依赖库内设备配置和小批次。"""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from scenarios import generate_pm_faults as faults
from scenarios.catalog import DatasetCatalog, earliest_pm_start
from simulator.config import DEFAULT_CONFIG


def sample():
    recipes = {"A": [67, 67, 67, 67, 195, 195, 195, 195, 0],
               "B": [0, 50, 0, 50, 0, 0, 0, 150, 150]}
    batch = {f"W{i:02}": ["A" if i <= 4 else "B", 0] for i in range(1, 7)}
    return dict(version=1, recipes=recipes, faults=[], batch=batch)


class GeneratePMFaultsTests(unittest.TestCase):
    def test_plans_are_stratified_and_paired(self):
        rows = [dict(split=split, source_id=f"{split}_{i:04}", tag=tag)
                for split in ("train", "validation", "stress") for i in range(64)
                for tag in ((["control", "vary"][i % 2],) if split == "train" else
                            ("control", "length", "timing", "bottleneck"))]
        plan = faults.plans(rows)
        self.assertEqual(plan, faults.plans(reversed(rows)))
        self.assertEqual(len(plan), 192)
        stages = Counter((r["split"], r["tag"], plan[r["source_id"]][0]) for r in rows)
        for split, tag, _ in stages:
            self.assertEqual(stages[split, tag, 1], stages[split, tag, 2])

    def test_earliest_only_uses_compatible_recipes(self):
        case = sample()
        self.assertEqual(earliest_pm_start(case, "PM2"), 45)
        self.assertEqual(earliest_pm_start(case, "PM5"), 135 + 67)
        self.assertEqual(earliest_pm_start(case, "PM8"), 135 + 50)

    def test_hits_both_stages_and_no_observation_leak(self):
        case = sample()
        for plan in ((1, 25, 200, 1), (2, 75, 100, 2)):
            with self.subTest(plan=plan):
                paired, audit = faults.fault_case(case, DEFAULT_CONFIG, plan)
                self.assertEqual(case, sample())
                self.assertEqual(dict(paired, faults=[]), case)
                self.assertEqual(len(paired["faults"]), 1)
                pm, start, end = paired["faults"][0]
                self.assertEqual(end - start, plan[2])
                self.assertLess(audit["earliest_s"], start)
                self.assertLess(audit["processing_start_s"], start)
                self.assertLess(start, audit["processing_start_s"] + audit["processing_time_s"])
                self.assertEqual(pm, audit["pm"])
                self.assertEqual(audit["stage"], plan[0])
                self.assertEqual(faults.verify(paired, DEFAULT_CONFIG, audit), 0)
                a, b = (RLAdapter(make_env(d, config=DEFAULT_CONFIG)) for d in (case, paired))
                self.assertEqual(a.reset(), b.reset())
                self.assertEqual(a.step({}, next_decision_at=start - 1),
                                 b.step({}, next_decision_at=start - 1))
                # 另一策略始终空等，同样时刻注入仍然可能只命中空腔。
                *_, info = b.step({}, next_decision_at=end + 1)
                self.assertEqual((info["time"], info["reason"]), (start, "fault"))
                self.assertEqual(b.env.get_metrics()["processing_interruptions"], 0)

    def test_pm_catalog_rejects_early_non_pm_or_multiple_faults_even_with_matching_hash(self):
        case, audit = faults.fault_case(sample(), DEFAULT_CONFIG, (1, 25, 200, 1))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "train/train_0000_control.json"
            path.parent.mkdir()
            row = dict(audit, split="train", source_id="train_0000", case_id=path.stem,
                       tag="control", total_wafers=6, A=4, B=2, verified=1, damaged_at_hit=0,
                       path="train/train_0000_control.json", original_path="train/train_0000_control.json",
                       original_sha256=sha256(json.dumps(sample()).encode()).hexdigest(),
                       config="data/dataset/v53_local/config/device_25_10_10_50_2_restart.json")

            def install(plan):
                raw = json.dumps(dict(case, faults=plan)).encode()
                path.write_bytes(raw)
                row["sha256"] = sha256(raw).hexdigest()
                with (root / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
                return DatasetCatalog(root, pm_faults=True)

            catalog = install(case["faults"])
            self.assertEqual(catalog.train_ids(), (path.stem,))
            self.assertEqual(catalog.detail(path.stem)["scenario"], case)
            self.assertNotIn("start_s", catalog.summary()["rows"][0])
            for plan in ([], [["PM1", 45, 300]], [["PM5", 201, 400]], [["LL-A", 120, 320]],
                         [["PM3", 130, 100]], case["faults"] * 2):
                with self.subTest(plan=plan), self.assertRaises(ValueError):
                    install(plan).detail(path.stem)

    def test_one_file_round_trip_and_bad_input(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "paired"
            target.mkdir()
            original = root / "small.json"
            original.write_text(json.dumps(sample()), encoding="utf-8")
            row = dict(path=original.name, config=str(DEFAULT_CONFIG),
                       sha256=sha256(original.read_bytes()).hexdigest())
            audit = faults.generate((root, target, row, (1, 25, 200, 1)))
            content = (target / row["path"]).read_bytes()
            self.assertEqual(audit["verified"], 1)
            self.assertEqual(audit["sha256"], sha256(content).hexdigest())
            self.assertEqual(audit["original_sha256"], row["sha256"])
            self.assertEqual(json.loads(content)["faults"], [["PM1", 62, 262]])
            with self.assertRaises(ValueError):
                faults.verify(json.loads(content), DEFAULT_CONFIG, dict(audit, remaining_s=0))
            with self.assertRaises(ValueError):
                faults.generate((root, target, dict(row, sha256="0" * 64), (1, 25, 200, 1)))
            with self.assertRaises(FileExistsError):
                faults.build(root, target, 1)
            with self.assertRaises(ValueError):
                faults.build(root, root / "new", 1)
            self.assertFalse((root / "new").exists())
            self.assertEqual((target / row["path"]).read_bytes(), content)
