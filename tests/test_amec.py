"""两个独立 V2 输入，验证 JSON 包可搬迁及 AMEC 的纯路径调用约定。"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.scenario import make_env
from evaluation.task1_profiles import CONFIG_SHA, profile
from rl_adapter.training import TrainingEnv
from scenarios.amec import AMECDataset, export
from simulator.config import load_config
from tests.test_audit_pm_v2 import _csv
from visualization.policy import choose


class AMECTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = base = Path(tmp.name)
        normal, pm = base/"normal", base/"pm"
        self.kw = dict(normal=normal, pm=pm, repo=base)
        clean, faults, pinned = [], [], {}
        for split, n in (("train", 5), ("train", 50), ("test", 5), ("validation", 5), ("stress", 5)):
            source = f"{split}_{n:04}"
            key = source + "_control"
            path = f"{split}/{key}.json"
            config = f"data/dataset/v53_local/config/{profile(n)[1]}"
            device = load_config()[0]
            device["FOUP"]["initial"]["capacity"] = 25 if n <= 25 else 50
            (base / config).parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(device).encode()
            (base / config).write_bytes(data)
            pinned[profile(n)[1]] = sha256(data).hexdigest()
            for root in (normal, pm):
                (root / split).mkdir(parents=True, exist_ok=True)
                case = dict(version=1, recipes={"A": [100]*9},
                            batch={f"W{i:02}": ["A", 0] for i in range(1, n+1)},
                            faults=[] if root == normal else [["PM1", 95, 395], ["PM2", 135, 150]])
                data = json.dumps(case).encode()
                (root / path).write_bytes(data)
                row = dict(split=split, source_id=source, tag="control", total_wafers=n, A=n, B=0,
                           path=path, config=config, sha256=sha256(data).hexdigest())
                if root == normal:
                    clean.append(row)
                else:
                    faults.append(dict(row, case_id=key, fault_count=2, verified=1, profile="dual",
                                       original_sha256=clean[-1]["sha256"]))
        _csv(normal/"manifest.csv", clean)
        _csv(pm/"manifest.csv", faults)
        mocked = patch.dict(CONFIG_SHA, pinned)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.out = base / "exp" / "datasets" / "task1_v2"
        totals = export(base/"export", **self.kw)
        self.assertEqual(totals, dict(train=4, validation=2, test=2, stress=2))
        self.out.parent.mkdir(parents=True)
        (base/"export").rename(self.out)
        self.ds = AMECDataset(self.out)

    def test_json_paths_and_long_batch(self):
        rows = json.loads((self.out/"train_manifest.json").read_text(encoding="utf8"))
        self.assertEqual(self.ds.train_ids(), tuple(r["trajectory_id"] for r in rows))
        self.assertEqual(len(self.ds.ids("train", pm_faults=True)), 2)
        for row in rows:
            path = self.out / row["scenario"]
            self.assertEqual(self.ds.path(row["trajectory_id"]), path)
            self.assertNotIn("faults", row)
            self.assertNotIn("trajectory", row)
            self.assertEqual(make_env(path).get_metrics()["total"], row["n"])
        self.assertEqual(self.ds.make_env("train_0050_control_pm").get_metrics()["total"], 50)
        with self.assertRaises(FileExistsError):
            export(self.out, **self.kw)

    def test_training_isolated_from_evaluation_and_future_events(self):
        t = TrainingEnv(dataset=self.ds)
        key = "train_0005_control"
        clean = t.reset(mode="empty", scenario=key)
        previous = t.adapter.env
        self.assertEqual(t.reset(mode="empty", scenario=key+"_pm"), clean)
        self.assertIsNot(previous, t.adapter.env)
        t.reset(mode="expert", scenario=key+"_pm", start_time=135, policy=choose)
        self.assertEqual(t.initial_metrics["processing_interruptions"], 2)
        for split in ("validation", "test", "stress"):
            with self.assertRaises(ValueError):
                t.reset(mode="empty", scenario=self.ds.ids(split)[0])
        with self.assertRaises(ValueError):
            self.ds.path("../../outside")
        self.assertEqual(t.reset(mode="random", seed=7), t.reset(mode="random", seed=7))

    def test_reject_manifest_confusion_or_missing_pair(self):
        manifest = self.out/"train_manifest.json"
        rows = json.loads(manifest.read_bytes())
        for wrong in (rows[:-1], rows + rows[:1],
                      [dict(rows[0], n=4, counts=[4]), *rows[1:]],
                      [dict(rows[0], scenario="../../elsewhere"), *rows[1:]],
                      [dict(rows[0], config="other.json"), *rows[1:]],
                      [dict(rows[0], split="test"), *rows[1:]]):
            manifest.write_text(json.dumps(wrong), encoding="utf8")
            with self.assertRaises(ValueError):
                AMECDataset(self.out).train_ids()

    def test_tampering_with_scenario_or_equipment(self):
        key = "train_0005_control"
        path = self.ds.path(key)
        before = path.read_bytes()
        path.write_bytes(before + b" ")
        with self.assertRaises(ValueError):
            self.ds.make_env(key)
        path.write_bytes(before)
        self.ds.config(key).write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.ds.make_env(key)
        with self.assertRaises(ValueError):
            make_env(path)
