"""Offline compatibility tests for the paired AMEC resume mode."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from evaluation.scenario import make_env
from evaluation.task1_profiles import profile, CONFIG_SHA
from rl_adapter import RLAdapter
from rl_adapter.training import TrainingEnv
from run_simulation import run_episode
from scenarios.amec import AMECDataset, SPLITS, export_training_subset
from simulator.config import load_config
from visualization.policy import choose


class ResumePair(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory, self.cfg = profile(6, "resume")
        self.device = self.root / "configs" / self.cfg
        self.device.parent.mkdir()
        device = load_config()[0]
        device["PM"]["processing_fault"] = "resume"
        raw = json.dumps(device).encode()
        self.device.write_bytes(raw)
        self.enterContext(patch.dict(CONFIG_SHA, {self.cfg: sha256(raw).hexdigest()}))
        (self.root / "scenarios" / directory).mkdir(parents=True)
        for split in SPLITS:
            rows = []
            for fault in (False, True):
                key = split + "_0000_control" + ("_pm" if fault else "")
                path = f"scenarios/{directory}/{key}.json"
                raw = json.dumps(
                    dict(
                        version=1,
                        recipes={"A": [200] * 4 + [300] * 5},
                        batch={f"W{i:02}": ["A", 0] for i in range(1, 7)},
                        faults=[["PM1", 100, 290]] if fault else [],
                    )
                ).encode()
                (self.root / path).write_bytes(raw)
                rows.append(
                    dict(
                        trajectory_id=key,
                        scenario=path,
                        config="configs/" + self.cfg,
                        source_id=split + "_0000",
                        n=6,
                        k=1,
                        counts=[6],
                        split=split,
                        processing_fault="resume",
                        sha256=sha256(raw).hexdigest(),
                    )
                )
            (self.root / (split + "_manifest.json")).write_text(json.dumps(rows))
        self.ds = AMECDataset(self.root)
        self.key = "train_0000_control_pm"

    def test_path_and_catalog_reentry(self):
        for env in (make_env(self.ds.path(self.key)), self.ds.make_env(self.key)):
            self.assertEqual(env.get_rules()["PM"]["processing_fault"], "resume")
            run_episode(RLAdapter(env), choose, seed=0)
            logs = env.get_logs()
            hit = next(e for e in logs if e["event"] == "return_required")
            start = next(
                e
                for e in logs
                if e["event"] == "processing_started"
                and e["time"] > hit["time"]
                and e["wafer_id"] == hit["wafer_id"]
            )
            self.assertEqual(start["duration_s"], hit["remaining_s"])
            self.assertLess(start["duration_s"], 200)

    def test_pre_fault_and_holdout(self):
        t = TrainingEnv(dataset=self.ds)
        self.assertEqual(t.reset(scenario=self.key, seed=0), t.reset(scenario=self.key[:-3], seed=0))
        with self.assertRaises(ValueError):
            t.reset(scenario="test_0000_control_pm")

    def test_invalid_hash(self):
        self.device.write_bytes(self.device.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            make_env(self.ds.path(self.key))

    def test_mixed_pair(self):
        p = self.root / "train_manifest.json"
        items = json.loads(p.read_bytes())
        items[1].pop("processing_fault")
        p.write_text(json.dumps(items))
        with self.assertRaises(ValueError):
            self.ds.train_ids()

    def test_subset(self):
        target = self.root / "subset"
        export_training_subset(target, dataset=self.root, wafer_count=6)
        self.assertEqual(AMECDataset(target).device(self.key)["PM"]["processing_fault"], "resume")
