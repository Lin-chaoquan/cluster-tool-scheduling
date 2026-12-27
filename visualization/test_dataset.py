"""数据集浏览器只依赖本测试生成的微型清单。"""
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from visualization import __main__ as workbench
from visualization.dataset import DatasetCatalog


class DatasetTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "extra"
        self.root.mkdir()
        self.case_id = "train_0000_control"
        self.case = dict(version=1, recipes={"A": [100] * 9, "B": [150] * 9},
                         batch={"W01": ["A", 0], "W02": ["B", 0]}, faults=[])
        self.path = self.root / "train" / (self.case_id + ".json")
        self.path.parent.mkdir()
        self.row = dict(split="train", source_id="train_0000", tag="control",
                        total_wafers=2, A=1, B=1, path="train/train_0000_control.json",
                        config="data/dataset/v53_local/config/device_25_10_10_50_2_restart.json")
        self.catalog = DatasetCatalog(self.root)

    def manifest(self, *rows):
        with (self.root / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def install(self, case, **fields):
        data = json.dumps(case).encode()
        self.path.write_bytes(data)
        row = dict(self.row, sha256=sha256(data).hexdigest(), **fields)
        self.manifest(row)
        return row

    def test_optional_package_and_concurrent_first_read(self):
        missing = self.catalog.summary()
        self.assertFalse(missing["available"])
        self.assertEqual(missing["rows"], [])
        self.assertNotIn(str(self.root), missing["reason"])
        self.install(self.case)
        with ThreadPoolExecutor(max_workers=4) as pool:
            items = list(pool.map(self.catalog.detail, [self.case_id] * 8))
        summary = self.catalog.summary()
        self.assertTrue(summary["available"])
        row, = summary["rows"]
        self.assertEqual(row["id"], self.case_id)
        self.assertNotIn("path", row)
        self.assertEqual(items, [dict(row, scenario=self.case)] * 8)
        row["A"] = 9
        items[0]["scenario"]["recipes"].clear()
        self.assertEqual(self.catalog.summary()["rows"][0]["A"], 1)
        self.assertEqual(self.catalog.detail(self.case_id)["scenario"], self.case)

    def test_capacity_and_split(self):
        self.path = self.root / "stress/stress_0001_length.json"
        self.path.parent.mkdir()
        config = self.row["config"].replace("_25_", "_50_")
        case = dict(self.case, batch={f"W{i:02}": ["A" if i < 39 else "B", 0] for i in range(1, 40)})
        self.install(case, split="stress", source_id="stress_0001", tag="length",
                     total_wafers=39, A=38, path="stress/stress_0001_length.json", config=config)
        self.assertEqual(self.catalog.detail("stress_0001_length")["config"], config)

    def test_holdout_variants_are_browsable_but_excluded_from_training(self):
        train = self.install(self.case)
        (self.root / "test").mkdir()
        tests = []
        for tag in ("control", "length", "timing", "bottleneck"):
            path = f"test/test_0001_{tag}.json"
            (self.root / path).write_bytes(self.path.read_bytes())
            tests.append(dict(train, split="test", source_id="test_0001", tag=tag, path=path))
        self.manifest(train, *tests)
        self.assertEqual(self.catalog.train_ids(), (self.case_id,))
        for row in tests:
            self.assertEqual(self.catalog.detail(Path(row["path"]).stem)["scenario"], self.case)
        for change in (dict(tag="vary", path="test/test_0001_vary.json"),
                       dict(split="train", path="train/test_0001_control.json")):
            self.manifest(dict(tests[0], **change))
            self.assertFalse(DatasetCatalog(self.root).summary()["available"])

    def install_pm_v2(self, events, split="train"):
        case_id = f"{split}_0000_control"
        self.path = self.root / split / (case_id + ".json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        original = sha256(json.dumps(self.case).encode()).hexdigest()
        return self.install(dict(self.case, faults=events), split=split, source_id=f"{split}_0000",
                            path=f"{split}/{case_id}.json", case_id=case_id, original_sha256=original,
                            fault_count=len(events), verified=1, profile="single" if len(events) == 1 else "dual")

    def test_v2_shortcut_and_explicit_paths_open_same_clean_preview(self):
        extra = self.root
        self.install(self.case)
        self.root = extra.parent / "pm"
        self.install_pm_v2([["PM1", 46, 76], ["PM2", 60, 80]])
        explicit = ["--dataset", str(extra), "--pm-dataset", str(self.root)]
        for args in (["--pm-v2"], explicit):
            with (self.subTest(args=args), patch("sys.argv", ["visualization", *args]),
                  patch.multiple(workbench, EXTRA_V2_ROOT=extra, PM_V2_ROOT=self.root),
                  patch.object(workbench, "ThreadingHTTPServer") as server, patch("builtins.print")):
                workbench.main()
                dashboard = server.return_value.__enter__.return_value.dashboard
                self.assertEqual(dashboard.request(dict(op="dataset")),
                                 dict(self.catalog.summary(), pm_available=True))
                preview = dashboard.request(dict(op="sample", id=self.case_id, pm=True))
                self.assertEqual(preview, self.catalog.detail(self.case_id))

    def test_v2_single_and_overlapping_dual_hide_audit_and_keep_train_separate(self):
        single = self.install_pm_v2([["PM1", 46, 61]])
        events = [["PM1", 46, 646], ["PM5", 236, 251]]
        dual = self.install_pm_v2(events, "test")
        self.manifest(single, dual)
        self.assertFalse(self.catalog.summary()["available"])
        catalog = DatasetCatalog(self.root, pm_faults=True)
        self.assertEqual(catalog.train_ids(), (self.case_id,))
        self.assertEqual(catalog.detail(self.case_id)["scenario"]["faults"], [["PM1", 46, 61]])
        detail = catalog.detail(dual["case_id"])
        self.assertEqual(detail["scenario"]["faults"], events)
        self.assertEqual(detail["original_sha256"], dual["original_sha256"])
        for row in catalog.summary()["rows"]:
            self.assertTrue(row.keys().isdisjoint({"original_sha256", "fault_count", "profile", "verified", "faults"}))

    def test_v2_strict_manifest_and_event_count(self):
        row = self.install_pm_v2([["PM1", 46, 61]])
        for change in (dict(case_id="other"), dict(original_sha256="bad"), dict(profile="dual"),
                       dict(verified=0), dict(fault_count=0), dict(fault_count=3), dict(start_s=46)):
            with self.subTest(change=change):
                self.manifest(dict(row, **change))
                self.assertFalse(DatasetCatalog(self.root, pm_faults=True).summary()["available"])
        self.manifest(dict(row, fault_count=2, profile="dual"))
        with self.assertRaisesRegex(ValueError, "数量"):
            DatasetCatalog(self.root, pm_faults=True).detail(self.case_id)

    def test_v2_checks_each_pm_target_timing_and_duration(self):
        first = ["PM1", 46, 90]
        for second in (["PM1", 100, 200], ["PM2", 46, 100], ["PM5", 235, 300],
                       ["PM2", 47, 61], ["PM2", 47.5, 80], ["LL-A", 57, 90]):
            with self.subTest(second=second):
                self.install_pm_v2([first, second])
                with self.assertRaises(ValueError):
                    DatasetCatalog(self.root, pm_faults=True).detail(self.case_id)
        for split, ceiling in (("train", 480), ("validation", 540), ("test", 600), ("stress", 600)):
            with self.subTest(split=split):
                row = self.install_pm_v2([["PM1", 46, 46 + ceiling]], split)
                DatasetCatalog(self.root, pm_faults=True).detail(row["case_id"])
                self.install_pm_v2([["PM1", 46, 47 + ceiling]], split)
                with self.assertRaisesRegex(ValueError, "时长"):
                    DatasetCatalog(self.root, pm_faults=True).detail(row["case_id"])

    def test_missing_modified_and_unknown_cases(self):
        self.install(self.case)
        self.catalog.detail(self.case_id)
        self.path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.catalog.detail(self.case_id)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "缺失"):
            self.catalog.detail(self.case_id)
        for unknown in (None, [], "train_0099_control", "../manifest.csv", str(self.path)):
            with self.subTest(case_id=unknown), self.assertRaisesRegex(ValueError, "编号"):
                self.catalog.detail(unknown)

    def test_manifest_must_match_fixed_layout(self):
        row = self.install(self.case)
        for change in (dict(path="../other.json"), dict(config="../secret.json"),
                       dict(config=self.row["config"].replace("_25_", "_50_")),
                       dict(tag="length"), dict(source_id="../train_0000"),
                       dict(A=-1), dict(B=""), dict(sha256="invalid")):
            with self.subTest(change=change):
                self.manifest(dict(row, **change))
                self.assertFalse(self.catalog.summary()["available"])
        self.manifest(row, row)
        self.assertFalse(self.catalog.summary()["available"])

    def test_matching_digest_does_not_authorize_faults_or_other_payloads(self):
        for change in (dict(faults=[["PM1", 110, 230]]), dict(future={"PM1": 110}),
                       dict(version=True), dict(version=2), dict(batch={"W01": ["A", 0]}),
                       dict(batch={"W01": ["A", 0], "W02": ["A", 0]}),
                       dict(recipes={"A": [0] * 9, "B": [150] * 9})):
            with self.subTest(change=change):
                self.install(dict(self.case, **change))
                with self.assertRaises(ValueError) as caught:
                    DatasetCatalog(self.root).detail(self.case_id)
                self.assertNotIn("PM1", str(caught.exception))

    def test_resolved_path_cannot_redirect_to_outside_file(self):
        self.install(self.case)
        target = self.root.parent / "outside.json"
        target.write_bytes(self.path.read_bytes())
        source = self.path.resolve()
        resolve = Path.resolve

        # Windows 创建链接需要额外权限。模拟系统解析链接后的目标地址。
        def redirect(path, strict=False):
            return target if path == source else resolve(path, strict=strict)

        with patch.object(Path, "resolve", redirect):
            with self.assertRaisesRegex(ValueError, "路径"):
                self.catalog.detail(self.case_id)
