"""冻结三划分原件和独立测试来源的契约，使用合成小样本。"""
from collections import Counter
from contextlib import redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scenarios import generate_extra as base
from scenarios import generate_extra_v2 as v2


class ExtraV2Tests(unittest.TestCase):
    def test_independent_sources_cover_all_odd_lengths(self):
        groups = list(v2.new_groups([]))
        self.assertEqual(len(groups), 128)
        self.assertEqual(groups, list(v2.new_groups([])))
        seen = set()
        lengths = []
        for i, (name, cases) in enumerate(groups):
            self.assertEqual(name, f"test_{i:04}")
            self.assertEqual([tag for tag, _, _ in cases], ["control", "length", "timing", "bottleneck"])
            (_, r, n), (_, same, more), (_, varying, a), (_, limited, b) = cases
            self.assertEqual((same, a, b), (r, n, n))
            self.assertEqual(round(n["A"] * sum(more.values()) / sum(n.values())), more["A"])
            lengths.append(sum(more.values()))
            forms = {base.signature(x, dict.fromkeys(x, 1)) for x in (r, varying, limited)}
            self.assertEqual(len(forms), 3)
            self.assertTrue(seen.isdisjoint(forms))
            seen.update(forms)
        self.assertEqual(set(lengths), set(range(27, 50, 2)))
        self.assertTrue(all(27 <= n <= 37 for n in lengths[::2]))
        self.assertTrue(all(39 <= n <= 49 for n in lengths[1::2]))

    def test_collision_even_with_different_quantities_resamples_source(self):
        _, cases = next(v2.new_groups([]))
        _, recipe, _ = cases[0]
        _, fresh = next(v2.new_groups([(recipe, {"A": 1})]))
        self.assertNotEqual(recipe, fresh[0][1])

    def test_preserves_original_bytes_and_inserts_test_before_stress(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            src, dst = root / "originals", root / "new"
            rows = []
            with patch.object(base, "V53", root / "local"):
                for capacity in (25, 50):
                    cfg = json.loads(Path("configs/device_models.json").read_bytes())
                    cfg["FOUP"]["initial"].update(capacity=capacity,
                        wafer_ids=[f"W{i:02}" for i in range(1, capacity + 1)])
                    path = base.device_file(capacity)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(cfg), encoding="utf-8")
                for split in ("train", "validation", "stress"):
                    (src / split).mkdir(parents=True)
                    rows.append(base.export(src, split, split + "_0000", "control",
                                            {"A": [80] * 4 + [100] * 5}, {"A": 15}))
                manifest = src / "manifest.csv"
                with manifest.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                digest = sha256(manifest.read_bytes()).hexdigest()
                with (patch.object(v2, "SOURCE_SHA", digest), patch.object(v2, "SOURCES", 2),
                      patch.object(base, "legacy", return_value=[]), redirect_stdout(StringIO())):
                    v2.main(["--source", str(src), "--out", str(dst)])
                    with self.assertRaises(FileExistsError):
                        v2.build(src, dst)
                    with (dst / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
                        new = list(csv.DictReader(f))
                    self.assertEqual(list(new[0]), list(rows[0]))
                    self.assertEqual([row["split"] for row in new], ["train", "validation"] + ["test"] * 8 + ["stress"])
                    self.assertEqual(Counter(row["tag"] for row in new if row["split"] == "test"),
                                     {"control": 2, "length": 2, "timing": 2, "bottleneck": 2})
                    for row in new:
                        raw = (dst / row["path"]).read_bytes()
                        self.assertEqual(sha256(raw).hexdigest(), row["sha256"])
                        if row["split"] != "test":
                            self.assertEqual(raw, (src / row["path"]).read_bytes())
                    self.assertEqual(digest, sha256(manifest.read_bytes()).hexdigest())
                    (src / rows[0]["path"]).write_bytes(b"{}")
                    with self.assertRaisesRegex(ValueError, "摘要"):
                        v2.build(src, root / "broken")
                    self.assertFalse((root / "broken").exists())
