"""两个独立 V2 输入，验证 JSON 包可搬迁及 AMEC 的纯路径调用约定。"""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.scenario import make_env
from evaluation.task1_profiles import CONFIG_SHA, profile
from rl_adapter.training import TrainingEnv
from scenarios.amec import AMECDataset, export, export_training_subset, main
from scenarios.amec_resume import generate
from scenarios.check_amec import _probe_ids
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

    def test_resume_conversion_preserves_scenarios_and_rejects_overwrite(self):
        target = self.base / "resume"
        for n in (5, 50):
            device = self.ds.device(f"train_{n:04}_control")
            device["PM"]["processing_fault"] = "resume"
            raw = (json.dumps(device, indent=2) + "\n").encode()
            CONFIG_SHA[profile(n, "resume")[1]] = sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "完整 V2"):
            generate(self.out, target)
        self.assertFalse(target.exists())
        generate(self.out, target, full=False)
        new = AMECDataset(target)
        for key in self.ds.train_ids():
            self.assertEqual(self.ds.path(key).read_bytes(), new.path(key).read_bytes())
            self.assertEqual(new.device(key)["PM"]["processing_fault"], "resume")
            self.assertNotEqual(self.ds.path(key).parent.name, new.path(key).parent.name)
        with self.assertRaises(FileExistsError):
            generate(self.out, target)
        with self.assertRaises(ValueError):
            generate(target, self.base / "again", full=False)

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

    def test_ppo_subset_movable_with_complete_held_out_splits(self):
        target = self.base / "selected"
        original = (self.out / "train_manifest.json").read_bytes()
        with redirect_stdout(StringIO()):
            main(["--dataset", str(self.out), "--wafer-count", "50", "--out", str(target)])
        self.assertEqual((self.out / "train_manifest.json").read_bytes(), original)
        moved = target.rename(self.base / "moved")
        subset = AMECDataset(moved)
        self.assertEqual(subset.train_ids(), ("train_0050_control", "train_0050_control_pm"))
        self.assertEqual(_probe_ids(subset), list(subset.train_ids()))
        self.assertEqual(_probe_ids(self.ds), ["train_0005_control", "train_0005_control_pm",
                                              "train_0050_control_pm"])
        self.assertFalse(list(moved.rglob("train_0005*.json")))
        for split in ("validation", "test", "stress"):
            name = f"{split}_manifest.json"
            self.assertEqual((moved / name).read_bytes(), (self.out / name).read_bytes())
            for key in subset.ids(split):
                self.assertEqual(subset.path(key).read_bytes(), self.ds.path(key).read_bytes())
                self.assertEqual(subset.make_env(key).get_metrics()["total"], 5)
        for key in subset.train_ids():
            self.assertEqual(make_env(subset.path(key)).get_metrics()["total"], 50)
        with self.assertRaises(FileExistsError):
            export_training_subset(moved, dataset=self.out, wafer_count=5)

    def test_subset_empty_or_damaged_never_published(self):
        target = self.base / "selected"
        for count in (True, 0, 26, 51, None):
            with self.assertRaises(ValueError):
                export_training_subset(target, dataset=self.out, wafer_count=count)
            self.assertFalse(target.exists())
        # 即使仅训练 50 片，5 片评测文件损坏也应拒绝发布。
        self.ds.path("stress_0005_control_pm").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "摘要"):
            export_training_subset(target, dataset=self.out, wafer_count=50)
        self.assertFalse(target.exists())

    def test_subset_cli_rejects_mixed_sources_and_supports_csv(self):
        target = self.base / "selected"
        dataset = ["--dataset", str(self.out)]
        count = ["--wafer-count", "5"]
        for args in (dataset, count, dataset + count + ["--pm", "."], dataset + count + ["--normal", "."]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(["--out", str(target), *args])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(target.exists())
        with redirect_stdout(StringIO()), patch("scenarios.amec.export") as legacy:
            main(["--out", str(target), "--normal", "a", "--pm", "b"])
            legacy.assert_called_once_with(target, normal=Path("a"), pm=Path("b"))

    def test_subset_rejects_valid_but_unpaired_input_order(self):
        manifest = self.out / "train_manifest.json"
        rows = json.loads(manifest.read_bytes())
        row = next(r for r in rows if r["trajectory_id"] == "train_0050_control_pm")
        path = self.out / row["scenario"]
        case = json.loads(path.read_bytes())
        case["batch"] = dict(reversed(case["batch"].items()))
        path.write_bytes(json.dumps(case).encode())
        row["sha256"] = sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(rows), encoding="utf8")
        target = self.base / "selected"
        with self.assertRaisesRegex(ValueError, "配对输入"):
            export_training_subset(target, dataset=self.out, wafer_count=50)
        self.assertFalse(target.exists())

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
