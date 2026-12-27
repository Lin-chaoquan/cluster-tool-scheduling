"""训练起点 JSON 目录与旧 CSV 的等价性、索引刷新和离线摘要检查。"""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_adapter.training import TrainingEnv
from scenarios import generate_recovery as recovery
from scenarios import generate_starts as starts
from scenarios.start_index import export, start_index
from tests.test_generate_recovery import install
from tests.test_generate_starts import demo


class StartIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        repo = Path(tmp.name)
        cls.normal, cls.recovery, cls.out = repo / "normal", repo / "recovery", repo / "json"
        demos = repo / "demos.jsonl.gz"
        demos.write_bytes(gzip.compress(json.dumps(demo(repo)).encode()))
        case = json.loads(Path("tests/fixtures/task1_pm_fault.json").read_bytes())
        recovery._table(repo / "base/manifest.csv", [install(repo, case)])
        with redirect_stdout(StringIO()):
            starts.build(cls.normal, demos=demos, repo=repo, workers=1)
            recovery.build(cls.recovery, base=repo / "base", pm=repo / "pm",
                           repo=repo, count=1, workers=1)
        cls.counts = export(cls.out, normal=cls.normal, recovery=cls.recovery)

    def test_portable_index_and_replay(self):
        self.assertEqual(self.counts, {"normal": 10, "recovery": 4})
        with self.assertRaises(FileExistsError):
            export(self.out, normal=self.normal, recovery=self.recovery)
        for name, source in (("normal", self.normal), ("recovery", self.recovery)):
            with self.subTest(name=name):
                root = self.out / name
                self.assertEqual({p.name for p in root.iterdir()}, {"manifest.json", "records"})
                expected, actual = start_index(source), start_index(root)
                self.assertEqual(expected, actual)
                self.assertEqual(tuple(expected), tuple(actual))
                self.assertIs(start_index(root), actual)
                sid = next(iter(actual))
                with self.assertRaises(TypeError):
                    actual[sid]["time_s"] = "0"
                old, new = TrainingEnv(starts=source), TrainingEnv(starts=root)
                self.assertEqual(old.reset(mode="random", start_id=sid),
                                 new.reset(mode="random", start_id=sid))
                self.assertEqual(old.initial_metrics, new.initial_metrics)
                self.assertIsNot(old.adapter.env, new.adapter.env)
                self.assertEqual(old.reset(mode="random", seed=42), new.reset(mode="random", seed=42))
                self.assertEqual(old.start_id, new.start_id)

    def test_refresh_and_detect_record_tampering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(next(iter(start_index(self.normal).values())))
            path = root / "manifest.json"
            path.write_text(json.dumps([row]))
            self.assertEqual(len(start_index(root)), 1)
            path.write_text(json.dumps([row, row]))
            with self.assertRaisesRegex(ValueError, "重复"):
                start_index(root)
            path.write_text(json.dumps([row]))
            (root / "records").mkdir()
            rel = "records/train_0000.json.gz"
            (root / rel).write_bytes((self.normal / rel).read_bytes())
            starts.restore_start(root, row["start_id"])
            (root / rel).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "摘要"):
                starts.restore_start(root, row["start_id"])
            with self.assertRaisesRegex(ValueError, "摘要"):
                export(root / "changed", normal=root, recovery=self.recovery)
            self.assertFalse((root / "changed").exists())

    def test_invalid_json_and_export(self):
        row = dict(next(iter(start_index(self.normal).values())))
        for items in (row, [], [dict(row, seed=0)], [dict(row, phase="interrupt")],
                      [dict(row, source_id="test_0000")], [dict(row, case_id="validation_0000_vary")],
                      [dict(row, start_id="../train_0000_01")]):
            with self.subTest(items=items), TemporaryDirectory() as tmp:
                (Path(tmp) / "manifest.json").write_text(json.dumps(items))
                with self.assertRaises(ValueError):
                    start_index(tmp)
        with self.assertRaisesRegex(ValueError, "类型"):
            export(self.out / "swapped", normal=self.recovery, recovery=self.normal)
