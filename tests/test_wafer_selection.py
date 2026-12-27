"""按原批次总片数筛选 CSV、AMEC JSON 和中途接管记录。"""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.task1_profiles import CONFIG_SHA
from rl_adapter.training import TrainingEnv
from run_simulation import main
from scenarios.selection import select_sample
from scenarios import generate_recovery as recovery
from scenarios.amec import AMECDataset, export
from scenarios.catalog import DatasetCatalog
from scenarios.start_index import start_index
from tests.test_generate_recovery import install
from visualization.policy import choose


class WaferSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = Path(cls.enterClassContext(TemporaryDirectory()))
        base, pm = repo / "base", repo / "pm"
        case = json.loads(Path("tests/fixtures/task1_pm_fault.json").read_bytes())
        normal, faults = [], []
        for i, n in enumerate((1, 2)):
            case["batch"] = {f"W{j:02}": ["A", 0] for j in range(1, n + 1)}
            row = install(repo, case, f"train_{i:04}")
            row.update(total_wafers=n, A=n, B=0)
            normal.append(row)
            faults.append(dict(row, case_id=row["source_id"] + "_control", verified=1,
                               sha256=sha256((pm / row["path"]).read_bytes()).hexdigest(),
                               original_sha256=row["sha256"], profile="single", fault_count=1))
        recovery._table(base / "manifest.csv", normal)
        recovery._table(pm / "manifest.csv", faults)
        device = repo / normal[0]["config"]
        cls.enterClassContext(patch.dict(CONFIG_SHA, {device.name: sha256(device.read_bytes()).hexdigest()}))
        export(repo / "json", normal=base, pm=pm, repo=repo)
        cls.ds = AMECDataset(repo / "json")
        cls.clean, cls.pm = DatasetCatalog(base), DatasetCatalog(pm, pm_faults=True)
        cls.starts = repo / "starts"
        with redirect_stdout(StringIO()):
            recovery.build(cls.starts, base=base, pm=pm, repo=repo, count=2, workers=1)

    def test_csv_and_json_filters_do_not_modify_the_catalog(self):
        key = "train_0001_control"
        for ds in (self.ds, self.clean, self.pm):
            all_ids = ds.train_ids()
            expected = (key, key + "_pm") if ds is self.ds else (key,)
            self.assertEqual(ds.ids("train", wafer_count=2), expected)
            self.assertEqual(ds.train_ids(wafer_count=2), expected)
            self.assertEqual(ds.train_ids(wafer_count=3), ())
            self.assertEqual(ds.train_ids(), all_ids)
            for n in (True, 0, 51, 1.0, "1"):
                with self.subTest(n=n), self.assertRaises(ValueError):
                    ds.ids("train", wafer_count=n)
        for pm in (True, False):
            self.assertEqual(self.ds.ids("train", pm_faults=pm, wafer_count=2),
                             (key + ("_pm" if pm else ""),))
        self.assertEqual(self.clean.ids("test"), ())
        with self.assertRaises(ValueError):
            self.clean.ids("other")

    def test_live_and_explicit_training(self):
        t = TrainingEnv(dataset=self.ds, wafer_count=2)
        obs, info = t.reset(seed=1)
        self.assertEqual(TrainingEnv(dataset=self.ds.root, wafer_count=2).reset(seed=1), (obs, info))
        self.assertEqual(t.initial_metrics["total"], 2)
        self.assertEqual(t.reset(scenario="train_0001_control_pm", seed=1), (obs, info))
        t.reset(mode="expert", scenario="train_0001_control_pm", policy=choose, start_time=62)
        self.assertEqual(t.initial_metrics["processing_interruptions"], 1)
        current = t.adapter
        for key in ("train_0000_control", "train_0000_control_pm", "test_0001_control"):
            with self.assertRaises(ValueError):
                t.reset(scenario=key)
            self.assertIs(t.adapter, current)
        self.assertEqual(t.reset(mode="random", seed=5), t.reset(mode="random", seed=5))
        self.assertEqual(t.initial_metrics["total"], 2)
        with self.assertRaisesRegex(ValueError, "3 片"):
            TrainingEnv(dataset=self.ds, wafer_count=3).reset(mode="random")

    def test_cli_matches_raw_and_exported_inputs(self):
        root = self.ds.root.parent
        frames = []
        with patch("scenarios.selection.REPO", root):
            for folder, pm in (("base", False), ("pm", True), ("json", False), ("json", True)):
                args = ["--dataset", str(root/folder), "--wafer-count", "2", "--seed", "17"]
                if pm:
                    args.append("--pm-faults")
                with redirect_stdout(StringIO()) as out:
                    self.assertEqual(main(args), 0)
                frames.append(json.loads(out.getvalue()))
                key, case, _ = select_sample(root/folder, wafer_count=2, pm_faults=pm, seed=17)
                self.assertEqual(bool(case["faults"]), pm)
                self.assertEqual(frames[-1]["sample"], dict(id=key, split="train", wafer_count=2, seed=17))
        self.assertEqual(frames, frames[:1]*4)
        self.assertEqual(frames[0]["obs"]["F"], [[2, 2, 0]])
        with self.assertRaisesRegex(ValueError, "3 片"):
            select_sample(self.ds.root, wafer_count=3)

    def test_recovery_uses_original_batch_size(self):
        t = TrainingEnv(starts=self.starts, wafer_count=2)
        frame = t.reset(mode="random", seed=3)
        self.assertEqual(t.initial_metrics["total"], 2)
        self.assertTrue(t.start_id.startswith("train_0001_"))
        self.assertEqual(t.reset(mode="random", start_id=t.start_id), frame)
        original = t.adapter
        with self.assertRaisesRegex(ValueError, "2 片"):
            t.reset(mode="random", start_id="train_0000_r01")
        self.assertIs(t.adapter, original)
        with self.assertRaisesRegex(ValueError, "3 片"):
            TrainingEnv(starts=self.starts, wafer_count=3).reset(mode="random")
        rows = [dict(row) for row in start_index(self.starts).values()]
        (self.starts / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
        portable = TrainingEnv(starts=self.starts, wafer_count=2)
        self.assertEqual(portable.reset(mode="random", seed=3), frame)

    def test_custom_and_fixed_batches(self):
        t = TrainingEnv(wafer_count=50)
        t.reset()
        self.assertEqual(t.initial_metrics["total"], 50)
        with self.assertRaises(ValueError):
            t.reset(scenario="tests/fixtures/task1_pm_fault.json")
        with self.assertRaises(ValueError):
            TrainingEnv(wafer_count=True)
