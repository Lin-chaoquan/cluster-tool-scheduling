"""用小批次现场生成示范，不依赖本地大包或训练权重。"""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.scenario import make_env
from rl_adapter import RLAdapter
from rl_adapter.training import TrainingEnv
from run_simulation import select_actions
from scenarios import generate_starts as starts
from visualization.baselines import fifo


def demo(repo):
    case = dict(version=1, recipes={"A": [100] * 9}, faults=[],
                batch={f"W{i:02}": ["A", 0] for i in range(1, 6)})
    ep = dict(source_id="train_0000", seed=7, policy="identifier_only:unavailable", steps=[],
              scenario="outputs/v53_study/extra/train/train_0000_control.json",
              config="data/dataset/v53_local/config/device_25_10_10_50_2_restart.json")
    for name, raw in [("scenario", json.dumps(case).encode()),
                      ("config", Path("configs/device_models.json").read_bytes())]:
        path = repo / ep[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        ep[name + "_sha256"] = sha256(raw).hexdigest()
    adapter = RLAdapter(make_env(case, config=repo / ep["config"]))
    obs, info = adapter.reset(seed=ep["seed"])

    def capture(o, actor, rows, mask, prefix):
        index = fifo(o, actor, rows, mask, prefix)
        heads[actor] = dict(commands=[list(r["command"]) for r in rows], mask=mask,
                            prefix=prefix, candidate_id=index, probability=1)
        return index

    for _ in range(200):
        heads, time = {}, info["time"]
        selected = select_actions(adapter, obs, info, capture)
        obs, _, done, blocked, info = adapter.step(selected)
        ep["steps"].append(dict(time=time, dt=info["dt"], heads=heads))
        if done or blocked:
            break
    ep["metrics"] = adapter.env.get_metrics()
    return ep


class GenerateStartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.repo = Path(tmp.name)
        cls.ep = demo(cls.repo)
        cls.root = cls.repo / "starts"
        cls.demos = cls.repo / "demos.jsonl.gz"
        cls.demos.write_bytes(gzip.compress(json.dumps(cls.ep).encode()))
        with redirect_stdout(StringIO()):
            starts.build(cls.root, demos=cls.demos, repo=cls.repo, workers=1)
        with (cls.root / "manifest.csv").open(encoding="utf-8-sig") as f:
            cls.rows = list(csv.DictReader(f))

    def test_ten_decisions_and_independent_live_restore(self):
        self.assertEqual(len(self.rows), 10)
        self.assertEqual([int(r["step"]) * 10 // len(self.ep["steps"]) for r in self.rows],
                         list(range(10)))
        self.assertTrue(all(int(r["wip"]) > 0 for r in self.rows))
        row = self.rows[2]
        adapter, obs, info = starts.restore_start(self.root, row["start_id"])
        other, before, initial = starts.restore_start(self.root, row["start_id"])
        self.assertNotEqual(adapter.env, other.env)
        self.assertTrue(adapter.auto_wait)
        self.assertEqual((obs, info), (before, initial))
        self.assertEqual(set(info), {"time", "seed", "rules", "progress", "candidates", "action_mask"})
        self.assertEqual(info["time"], int(row["time_s"]))
        self.assertEqual(info["candidates"], adapter.get_candidates())
        self.assertEqual(info["action_mask"], adapter.get_action_mask())
        self.assertTrue(starts.eligible_start(obs, info))
        selected = select_actions(adapter, obs, info, fifo)
        _, _, done, blocked, after = adapter.step(selected)
        expected = self.ep["steps"][int(row["step"])]
        self.assertFalse(done or blocked)
        self.assertEqual(after["time"], expected["time"] + expected["dt"])
        self.assertEqual(other.observe(), before)

    def test_training_random_seed_and_exact_id_replay_without_expert_module(self):
        trainer = TrainingEnv(starts=self.root)
        target = trainer.reset(mode="random", seed=42)
        start_id, original = trainer.start_id, trainer.adapter
        self.assertIn(start_id, [r["start_id"] for r in self.rows])
        self.assertEqual(target, trainer.reset(mode="random", seed=42))
        self.assertEqual(trainer.start_id, start_id)
        self.assertIsNot(original.env, trainer.adapter.env)
        self.assertEqual(target, trainer.reset(mode="random", start_id=start_id))
        self.assertEqual(trainer.start_time_s, target[1]["time"])
        self.assertEqual(trainer.initial_metrics, original.env.get_metrics())

    def test_reject_changed_frame_or_non_training_input(self):
        ep = deepcopy(self.ep)
        ep["steps"][0]["heads"]["EFEM"]["mask"][0] = False
        with self.assertRaisesRegex(ValueError, "掩码"):
            starts._replay(ep, starts._source(ep, self.repo))
        for values in [dict(source_id="validation_0000"), dict(scenario="../case.json"),
                       dict(config="configs/simulation.json"), dict(config_sha256="invalid")]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                starts._source(dict(self.ep, **values), self.repo)
        record = starts._source(self.ep, self.repo)
        case = json.loads(record["scenario_json"])
        case["faults"] = [["PM2", 250, 300]]
        with self.assertRaisesRegex(ValueError, "无故障"):
            starts._reset(dict(record, scenario_json=json.dumps(case)))
        config = json.loads(record["config_json"])
        config["PM"]["residence_limit_s"] = 60
        with self.assertRaisesRegex(ValueError, "驻留"):
            starts._reset(dict(record, config_json=json.dumps(config)))

    def test_missing_inputs_invalid_ids_and_tampering(self):
        with self.assertRaises(FileExistsError):
            starts.build(self.root, demos=self.demos)
        with self.assertRaises(ValueError):
            starts.build(self.repo / "missing", demos=self.repo / "absent.gz")
        for invalid in (None, "../train_0000_01", "stress_0000_01", "train_0000_11", "train_0033_03"):
            with self.assertRaises(ValueError):
                starts.restore_start(self.root, invalid)
        root = self.repo / "changed"
        (root / "records").mkdir(parents=True)
        (root / "manifest.csv").write_bytes((self.root / "manifest.csv").read_bytes())
        (root / "records/train_0000.json.gz").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "摘要"):
            starts.restore_start(root, self.rows[0]["start_id"])
