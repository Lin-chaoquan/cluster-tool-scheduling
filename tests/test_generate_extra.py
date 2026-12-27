"""无故障增量场景的独立小样本测试，无需本地 v5 或 V5.3 数据包。"""
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scenarios import generate_extra as extra


class GenerateExtraTests(unittest.TestCase):
    def test_signature_preserves_shared_pm_and_counts(self):
        r = {"A": [90, 0, 0, 0, 111, 0, 0, 0, 0],
             "B": [80, 0, 0, 0, 0, 120, 0, 0, 0]}
        swapped = {"X": [0, 80, 0, 0, 120, 0, 0, 0, 0],
                   "Y": [0, 90, 0, 0, 0, 111, 0, 0, 0]}
        key = extra.signature(r, {"A": 4, "B": 7})
        self.assertEqual(key, extra.signature(swapped, {"Y": 4, "X": 7}))
        self.assertNotEqual(key, extra.signature(swapped, {"Y": 7, "X": 4}))
        swapped["X"][:2] = [80, 0]
        self.assertNotEqual(key, extra.signature(swapped, {"Y": 4, "X": 7}))

    def test_control_and_three_independent_variants(self):
        rng = random.Random(extra.SEED)
        for split, lo in [("validation", 27), ("stress", 39)]:
            for i in range(12):
                cases = {tag: (r, c) for tag, r, c in extra.group(rng, split, i)}
                base, counts = cases["control"]
                longer, more = cases["length"]
                self.assertEqual(longer, base)
                self.assertEqual(sum(more.values()), lo + 2 * (i % 6))
                self.assertEqual(more["A"], round(counts["A"] * sum(more.values()) / sum(counts.values())))
                changed = []
                for tag in ("timing", "bottleneck"):
                    other, same = cases[tag]
                    self.assertEqual(same, counts)
                    diff = [(k, s) for k in base for s in extra.STAGES
                            if any(base[k][j] != other[k][j] for j in s)]
                    self.assertEqual(len(diff), 1)
                    changed.append(diff[0])
                self.assertEqual(changed[0], changed[1])
                k, span = changed[0]
                times = cases["timing"][0][k]
                self.assertEqual(list(map(bool, times)), list(map(bool, base[k])))
                self.assertNotEqual(sum(times), sum(base[k]))
                self.assertEqual(sum(bool(cases["bottleneck"][0][k][j]) for j in span), 1)

    def test_export_and_reproduction_with_small_fixture(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(extra, "V53", root / "local"):
                for capacity in (25, 50):
                    cfg = json.loads(Path("configs/device_models.json").read_text(encoding="utf-8"))
                    cfg["FOUP"]["initial"].update(capacity=capacity,
                        wafer_ids=[f"W{i+1:02}" for i in range(capacity)])
                    path = extra.device_file(capacity)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(cfg), encoding="utf-8")
                with (patch.object(extra, "legacy", return_value=[]),
                      patch.object(extra, "SIZES", {"train": 10, "validation": 2, "stress": 2}),
                      redirect_stdout(StringIO())):
                    extra.main(["--out", str(root / "one")])
                    extra.build(root / "two")
                manifest = (root / "one/manifest.csv").read_bytes()
                self.assertEqual(manifest, (root / "two/manifest.csv").read_bytes())
                rows = list(csv.DictReader(manifest.decode("utf-8-sig").splitlines()))
                self.assertEqual(len(rows), 26)
                self.assertEqual(rows[0]["sha256"], "4e1a69509c11250c6f5e5f54019b6496b1c46dcce4f1f39a91109923fbabb42c")
                for row in rows:
                    raw = (root / "one" / row["path"]).read_bytes()
                    self.assertEqual(row["sha256"], sha256(raw).hexdigest())
                    d = json.loads(raw)
                    self.assertEqual(d["faults"], [])
                    self.assertEqual(len(d["batch"]), int(row["total_wafers"]))
                    self.assertTrue(all(t == 0 for k, t in d["batch"].values()))
                    if row["split"] == "train":
                        for times in d["recipes"].values():
                            for span in extra.STAGES:
                                vals = [times[j] for j in span if times[j]]
                                self.assertGreaterEqual(len(vals), 2)
                                self.assertEqual(len(set(vals)) > 1, row["tag"] == "vary")

    def test_existing_output_and_missing_input(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(FileExistsError):
                extra.build(root)
            with patch.object(extra, "V5", root / "missing"), self.assertRaisesRegex(FileNotFoundError, "v5"):
                extra.build(root / "new")
            self.assertFalse((root / "new").exists())
