"""用真实 DES 轨迹核验 AMEC 监督样本，无需安装算法库和 PyTorch。"""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.scenario import make_env
from evaluation.task1_profiles import CONFIG_SHA
from scenarios import amec_demos, generate_recovery as recovery
from simulator.actions import ACTUATOR_IDS
from tests.test_generate_recovery import install
from tests.test_generate_starts import demo


class AMECDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.repo = Path(tmp.name)
        cls.ep = demo(cls.repo)
        cls.normal = cls.repo / "demos.jsonl.gz"
        cls.normal.write_bytes(gzip.compress(json.dumps(cls.ep).encode()))
        cls.pm = cls.repo / "recovery"
        case = json.loads(Path("tests/fixtures/task1_two_pm_faults.json").read_bytes())
        assert dict(case, faults=[]) == json.loads((cls.repo / cls.ep["scenario"]).read_bytes())
        recovery._table(cls.repo / "base/manifest.csv", [install(cls.repo, case)])
        with redirect_stdout(StringIO()):
            recovery.build(cls.pm, base=cls.repo / "base", pm=cls.repo / "pm",
                           repo=cls.repo, count=1, workers=1)

    def test_conditional_masks_offsets_and_pending_before_action(self):
        pending, busy = set(), 0
        rows = amec_demos._rows(self.normal, repo=self.repo, source_id="train_0000")
        for i, (row, step) in enumerate(zip(rows, self.ep["steps"], strict=True)):
            self.assertEqual(set(row), {"state", "decision_id", "candidates", "pending",
                                        "processing_fault", "action_masks", "expert_actions"})
            self.assertEqual((row["decision_id"], row["pending"]), (i, sorted(pending)))
            offset = 0
            for actor in ACTUATOR_IDS:
                if actor not in step["heads"]:
                    busy += 1
                    self.assertEqual(row["action_masks"][actor], [])
                    self.assertNotIn(actor, row["expert_actions"])
                    continue
                expected = step["heads"][actor]
                j = expected["candidate_id"]
                label = row["expert_actions"][actor]
                command = expected["commands"][j]
                self.assertEqual(row["action_masks"][actor], expected["mask"])
                self.assertEqual(label["candidate_id"], j)
                self.assertEqual(label["row"], offset + j)
                self.assertEqual(list(label["command"]), command)
                offset += len(expected["commands"])
                if command[0] == "ROTATE":
                    pending.add(actor)
                elif command[0] != "WAIT":
                    pending.discard(actor)
        self.assertGreater(busy, 0)

    def test_recovery_once_per_source_and_amec_scaling(self):
        def example(row):
            return row["decision_id"], row["expert_actions"], row["action_masks"]

        modules = {"AMEC.environment.trajectory": SimpleNamespace(example=example),
                   "AMEC.data.features": SimpleNamespace(scale_slots=lambda i: i + 1)}
        with patch.dict(sys.modules, modules):
            data = list(amec_demos.iter_amec_examples(self.pm))
        summary = json.loads((self.pm / "summary.json").read_bytes())
        self.assertGreater(summary["starts"], 1)
        self.assertEqual([x for x, _, _ in data], list(range(1, summary["steps"] + 1)))
        self.assertTrue(any(h["command"][0].startswith("RELOAD")
                            for _, labels, _ in data for h in labels.values()))
        for _, labels, masks in data:
            self.assertTrue(all(masks[a][h["candidate_id"]] for a, h in labels.items()))

    def test_moved_json_package_and_original_digests(self):
        def path(case):
            self.assertEqual(case, "train_0000_control")
            return self.repo / self.ep["scenario"]

        catalog = SimpleNamespace(path=path, config=lambda case: self.repo / self.ep["config"])
        modules = {"scenarios.amec": SimpleNamespace(AMECDataset=lambda root: catalog)}
        with patch.dict(sys.modules, modules):
            self.assertEqual(list(amec_demos._rows(self.normal, dataset=self.repo)),
                             list(amec_demos._rows(self.normal, repo=self.repo)))
            catalog.config = path
            with self.assertRaisesRegex(ValueError, "摘要"):
                next(amec_demos._rows(self.normal, dataset=self.repo))

    def test_reject_held_out_or_tampered_demonstrations(self):
        for source in ("validation_0000", "test_0000", "stress_0000", "train_9999"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                next(amec_demos._rows(self.normal, source_id=source, repo=self.repo))
        bad = self.repo / "bad.jsonl.gz"
        ep = deepcopy(self.ep)
        ep["steps"][0]["heads"]["EFEM"]["mask"][0] = False
        bad.write_bytes(gzip.compress(json.dumps(ep).encode()))
        with self.assertRaises(ValueError):
            next(amec_demos._rows(bad, repo=self.repo))
        bad.write_bytes(gzip.compress(json.dumps(dict(self.ep, source_id="test_0000")).encode()))
        with self.assertRaises(ValueError):
            next(amec_demos._rows(bad, repo=self.repo))

    def test_bc_training_directory_and_parallel_replay(self):
        paths = {"train_0000_control": self.repo / self.ep["scenario"],
                 "train_0000_control_pm": self.repo / "pm/train/train_0000_control.json"}
        data = self.repo / "portable"
        (data / "scenarios/task1-v2-25").mkdir(parents=True)
        (data / "configs").mkdir()
        cfg = self.repo / self.ep["config"]
        (data / "configs" / cfg.name).write_bytes(cfg.read_bytes())
        manifest = []
        for key, path in paths.items():
            relative = f"scenarios/task1-v2-25/{key}.json"
            raw = path.read_bytes()
            (data / relative).write_bytes(raw)
            n = len(json.loads(raw)["batch"])
            manifest.append(dict(trajectory_id=key, scenario=relative, n=n, k=1, counts=[n],
                                 source_id="train_0000", split="train", config=f"configs/{cfg.name}",
                                 sha256=sha256(raw).hexdigest()))
        (data / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf8")
        with patch.dict(CONFIG_SHA, {cfg.name: sha256(cfg.read_bytes()).hexdigest()}):
            opts = dict(normal=self.normal, recovery_dir=self.pm, limit=1)
            out = self.repo / "il"
            items = amec_demos.build_amec_il(data, out, **opts)
            parallel = amec_demos.build_amec_il(data, self.repo / "parallel", workers=2, **opts)
            self.assertEqual(items, parallel)
            with self.assertRaises(FileExistsError):
                amec_demos.build_amec_il(data, out, **opts)
            self.assertEqual(list(paths), [item["trajectory_id"] for item in items])
            self.assertEqual(items, json.loads((out / "train_manifest.json").read_bytes()))
            self.assertEqual([out / "train_manifest.json"], list(out.glob("*_manifest.json")))
            for item in items:
                key = item["trajectory_id"]
                self.assertEqual(item["split"], "train")
                self.assertEqual(item["scenario"], f"scenarios/task1-v2-25/{key}.json")
                self.assertEqual((out / item["scenario"]).read_bytes(), paths[key].read_bytes())
                self.assertEqual(make_env(out / item["scenario"]).get_metrics()["total"], item["n"])
                for field, digest in (("scenario", "sha256"), ("trajectory", "trajectory_sha256"),
                                      ("config", "config_sha256")):
                    self.assertEqual(sha256((out / item[field]).read_bytes()).hexdigest(), item[digest])
                with gzip.open(out / item["trajectory"], "rt", encoding="utf8") as stream:
                    frames = [json.loads(line) for line in stream]
                self.assertEqual(len(frames), item["steps"])
                for i, row in enumerate(frames):
                    self.assertEqual(row["trajectory_id"], key)
                    self.assertEqual(row["decision_id"], i)
                    self.assertIsNone(row["next_decision_at"])
                    self.assertNotIn("faults", row)
                    self.assertNotIn("metrics", row)
            raw = paths["train_0000_control"].read_bytes()
            (data / manifest[1]["scenario"]).write_bytes(raw)
            manifest[1]["sha256"] = sha256(raw).hexdigest()
            (data / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf8")
            broken = self.repo / "broken"
            with self.assertRaisesRegex(ValueError, "配对"):
                amec_demos.build_amec_il(data, broken, **opts)
            self.assertFalse((broken / "train_manifest.json").exists())
