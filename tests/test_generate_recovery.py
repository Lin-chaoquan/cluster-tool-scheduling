"""使用独立临时包核验一次和两次中断，测试不依赖本地训练数据。"""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_adapter.training import TrainingEnv
from run_simulation import select_actions
from scenarios import generate_recovery as recovery
from visualization.policy import choose


def install(repo, fault, source="train_0000"):
    relative = f"train/{source}_control.json"
    cfg = "data/dataset/v53_local/config/device_25_10_10_50_2_restart.json"
    normal = json.dumps(dict(fault, faults=[])).encode()
    for name, raw in [(cfg, Path("configs/device_models.json").read_bytes()),
                      ("base/" + relative, normal), ("pm/" + relative, json.dumps(fault).encode())]:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return dict(source_id=source, tag="control", path=relative, split="train", config=cfg,
                sha256=sha256(normal).hexdigest())


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.repo = Path(folder.name)
        cls.case = json.loads(Path("tests/fixtures/task1_pm_fault.json").read_bytes())
        cls.out = cls.repo / "recovery"
        dual = dict(cls.case, faults=cls.case["faults"] + [["PM2", 170, 320]])
        miss = dict(cls.case, faults=[["PM3", 62, 262]])
        rows = [install(cls.repo, case, f"train_{i:04}") for i, case in enumerate((cls.case, dual, miss))]
        recovery._table(cls.repo / "base/manifest.csv", rows)
        with redirect_stdout(StringIO()):
            recovery.build(cls.out, base=cls.repo / "base", pm=cls.repo / "pm", repo=cls.repo,
                           count=3, workers=1)
        with (cls.out / "manifest.csv").open(encoding="utf-8-sig") as f:
            cls.rows = list(csv.DictReader(f))

    def test_completed_returns_and_misses(self):
        summary = json.loads((self.out / "summary.json").read_bytes())
        self.assertEqual((summary["sources"], summary["selected"], summary["skipped"]), (3, 2, 1))
        self.assertEqual(summary["interruptions"], 3)
        record, _ = recovery._read_record(self.out, "train_0001_r01")
        self.assertEqual([c["pm"] for c in record["chains"]], ["PM1", "PM2"])
        self.assertEqual([c["wafer"] for c in record["chains"]], ["W01", "W01"])
        for c in record["chains"]:
            self.assertLess(c["interrupt_s"], c["returned_s"])
            self.assertLessEqual(c["returned_s"], c["reload_s"])
            self.assertLess(c["reload_s"], c["restart_s"])
        with (self.out / "details.csv").open(encoding="utf-8-sig") as f:
            misses = [r for r in csv.DictReader(f) if r["source_id"] == "train_0002"]
        self.assertEqual(len(misses), 2)
        self.assertTrue(all(r["successful"] == "True" and r["selected"] == "False" for r in misses))
        self.assertFalse((self.out / "records/train_0002.json.gz").exists())

    def test_restore_before_command_and_replay_labels(self):
        first = [r for r in self.rows if r["source_id"] == "train_0000"]
        self.assertEqual([r["phase"] for r in first], ["interrupt", "reload+returned", "restart", "recovery"])
        a, o, info = recovery.restore_recovery(self.out, first[1]["start_id"])
        self.assertEqual(set(info), {"seed", "time", "candidates", "progress", "rules", "action_mask"})
        self.assertEqual(info["time"], 97)
        self.assertEqual(o["reentry_ids"], ("W01",))
        joint = select_actions(a, o, info, choose)
        self.assertEqual(info["candidates"]["EFEM"][joint["EFEM"]]["action_type"], "RELOAD")
        self.assertFalse(a.step(joint)[0]["reentry"])
        frames = list(recovery.iter_demonstration(self.out, "train_0000"))
        obs, rows, heads = frames[int(first[1]["step"])]
        self.assertEqual((obs, rows), (o, info["candidates"]))
        self.assertEqual(heads["EFEM"]["candidate_id"], joint["EFEM"])
        for _, candidates, labels in frames:
            for actor, head in labels.items():
                self.assertTrue(head["mask"][head["candidate_id"]])
                self.assertEqual(head["commands"], [list(r["command"]) for r in candidates[actor]])

    def test_later_fault_and_future_actions_do_not_affect_first_start(self):
        record, snap = recovery._read_record(self.out, "train_0001_r01")
        changed = deepcopy(record)
        changed["scenario_json"] = json.dumps(self.case)
        changed["steps"][snap["step"]] = {"invalid": "must not be read"}
        _, o, info = recovery._replay(changed, stop=snap["step"])
        a, actual, initial = recovery.restore_recovery(self.out, "train_0001_r01")
        self.assertEqual((actual, initial), (o, info))
        self.assertEqual(initial["time"], 62)
        self.assertEqual(a.env.get_metrics()["processing_interruptions"], 1)
        self.assertTrue(actual["W_extra"][0]["return_required"])
        self.assertNotIn("faults", str(initial))
        changed["steps"][0]["heads"]["EFEM"]["prefix"] = {"EFEM": 0}
        with self.assertRaisesRegex(ValueError, "掩码"):
            recovery._replay(changed, stop=snap["step"])

    def test_training_env_uses_same_live_start(self):
        sid = "train_0000_r01"
        a, obs, info = recovery.restore_recovery(self.out, sid)
        training = TrainingEnv(starts=self.out, seed=7)
        self.assertEqual(training.reset(mode="random", start_id=sid), (obs, info))
        self.assertIsNot(training.adapter.env, a.env)
        self.assertEqual(training.initial_metrics, a.env.get_metrics())
        self.assertEqual((training.start_id, training.start_time_s), (sid, info["time"]))
        joint = select_actions(a, obs, info, choose)
        self.assertEqual(training.step(joint), a.step(joint))

    def test_reject_non_train_and_modified_inputs(self):
        with self.assertRaises(FileExistsError):
            recovery.build(self.out)
        for invalid in ("train_0002_r01", "test_0000_r01", "../train_0000_r01", None):
            with self.assertRaises(ValueError):
                recovery.restore_recovery(self.out, invalid)
        record, _ = recovery._read_record(self.out, "train_0000_r01")
        with self.assertRaisesRegex(ValueError, "训练集"):
            recovery._reset(dict(record, source_id="validation_0000"))
        cfg = json.loads(record["config_json"])
        cfg["PM"]["residence_limit_s"] = 60
        with self.assertRaisesRegex(ValueError, "驻留"):
            recovery._reset(dict(record, config_json=json.dumps(cfg)))
        root = self.repo / "changed"
        (root / "records").mkdir(parents=True)
        (root / "manifest.csv").write_bytes((self.out / "manifest.csv").read_bytes())
        (root / "records/train_0000.json.gz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "摘要"):
            recovery.restore_recovery(root, "train_0000_r01")
