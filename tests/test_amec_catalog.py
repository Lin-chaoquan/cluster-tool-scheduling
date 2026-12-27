"""工作台只浏览普通场景，独立包的配对选择不暴露计划。"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.task1_profiles import CONFIG_SHA, profile
from scenarios.amec import AMECDataset, SPLITS
from scenarios.amec_catalog import AMECCatalog
from simulator.config import load_config
from visualization import __main__ as workbench


class AMECCatalogTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        folder, device = profile(5)
        config = f"configs/{device}"
        (root / config).parent.mkdir()
        data = json.dumps(load_config()[0]).encode()
        (root / config).write_bytes(data)
        self.enterContext(patch.dict(CONFIG_SHA, {device: sha256(data).hexdigest()}))
        (root / "scenarios" / folder).mkdir(parents=True)
        case = json.loads(Path("tests/fixtures/task1_two_pm_faults.json").read_bytes())
        case["recipes"]["B"] = [110] * 9
        case["batch"]["W05"] = ["B", 0]
        for split in SPLITS:
            rows = []
            source = f"{split}_0000"
            for suffix in ("", "_pm"):
                key = source + "_control" + suffix
                path = f"scenarios/{folder}/{key}.json"
                data = json.dumps(case if suffix else dict(case, faults=[])).encode()
                (root / path).write_bytes(data)
                rows.append(dict(trajectory_id=key, source_id=source, split=split, scenario=path,
                                 n=5, k=2, counts=[4, 1], config=config, sha256=sha256(data).hexdigest()))
            (root / f"{split}_manifest.json").write_text(json.dumps(rows), encoding="utf8")
        self.ds = AMECDataset(root)
        self.clean = AMECCatalog(self.ds)
        self.pm = AMECCatalog(root, pm_faults=True)
        self.key = "train_0000_control"

    def test_one_preview_per_pair_and_no_future_events(self):
        summary = self.clean.summary()
        self.assertTrue(summary["available"])
        self.assertEqual(summary, self.pm.summary())
        self.assertEqual([row["split"] for row in summary["rows"]], list(SPLITS))
        self.assertNotIn("_pm", json.dumps(summary))
        self.assertNotIn("fault", json.dumps(summary))
        row = summary["rows"][0]
        self.assertEqual((row["total_wafers"], row["A"], row["B"], row["tag"]), (5, 4, 1, "control"))
        self.assertEqual(self.ds.root / row["path"], self.ds.path(self.key))
        clean = self.clean.detail(self.key)
        self.assertEqual(clean, dict(row, scenario=self.ds.detail(self.key)["scenario"]))
        self.assertEqual(clean["scenario"]["faults"], [])
        paired = self.pm.detail(self.key)
        self.assertEqual(paired["id"], self.key)
        self.assertEqual(paired["config"], clean["config"])
        self.assertEqual(len(paired["scenario"]["faults"]), 2)
        for bad in (self.key + "_pm", None, "../" + self.key):
            with self.assertRaises(ValueError):
                self.clean.detail(bad)

    def test_device_copy_and_integrity(self):
        config = self.clean.device(self.key)
        config.clear()
        self.assertIn("FOUP", self.pm.device(self.key))
        self.ds.path(self.key + "_pm").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.pm.detail(self.key)
        self.ds.config(self.key).unlink()
        for method in (self.clean.detail, self.pm.device):
            with self.assertRaises(ValueError):
                method(self.key)

    def test_incomplete_package(self):
        (self.ds.root / "stress_manifest.json").unlink()
        self.assertFalse(self.clean.summary()["available"])
        self.assertEqual(self.clean.summary()["rows"], [])

    def test_workbench_loads_a_separate_json_package(self):
        args = ["visualization", "--dataset", str(self.ds.root), "--wafer-count", "50"]
        with (patch("sys.argv", args), patch.object(workbench, "ThreadingHTTPServer") as server,
              patch("builtins.print")):
            workbench.main()
            board = server.return_value.__enter__.return_value.dashboard
        self.assertEqual(board.request(dict(op="dataset")),
                         dict(self.clean.summary(), pm_available=True, default_wafer_count=50))
        default = board.request(dict(op="open"))
        self.assertEqual((default["time"], default["wafer_count"]), (0, 50))
        # 浏览器预填的 50 片不限制其他窗口通过精确编号打开 5 片原件。
        clean = board.request(dict(op="open", sample=self.key))
        pm = board.request(dict(op="open", sample=self.key, pm=True))
        self.assertNotEqual(clean.pop("session"), pm.pop("session"))
        self.assertEqual(clean, pm)
        self.assertEqual(clean["wafer_count"], 5)
        self.assertEqual(board.request(dict(op="sample", id=self.key))["scenario"]["faults"], [])
