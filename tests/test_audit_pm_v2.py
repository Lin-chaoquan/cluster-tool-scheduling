"""审计小样本使用临时目录与仓库内设备配置，无需完整增量包。"""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scenarios import audit_pm_v2 as audit
from scenarios import generate_pm_v2 as generator
from simulator.config import DEFAULT_CONFIG


def _csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sample(source, faults):
    """同一训练分层保留两个来源，独立测试保留一个来源。"""
    originals, paired, events = [], [], []
    for i, split in enumerate(("train", "train", "test")):
        for root in (source, faults):
            (root / split).mkdir(parents=True, exist_ok=True)
        sid = f"{split}_{i:04}"
        path = f"{split}/{sid}_control.json"
        case = dict(version=1, recipes={"A": [70 + i] * 4 + [160] * 5}, faults=[],
                    batch={f"W{j:02}": ["A", 0] for j in range(1, 6)})
        content = json.dumps(case).encode()
        (source / path).write_bytes(content)
        originals.append(dict(split=split, source_id=sid, tag="control", total_wafers=5, A=5, B=0,
                              path=path, config="data/dataset/v53_local/config/device_25_10_10_50_2_restart.json",
                              sha256=sha256(content).hexdigest()))
    plans = generator.plans(originals)
    for row in originals:
        job = source, faults, dict(row, config=str(DEFAULT_CONFIG)), plans[row["source_id"]]
        result, logs = generator.generate(job)
        paired.append(dict(result, config=row["config"]))
        events.extend(logs)
    _csv(source / "manifest.csv", originals)
    _csv(faults / "manifest.csv", paired)
    _csv(faults / "events.csv", events)
    return sha256((source / "manifest.csv").read_bytes()).hexdigest()


class AuditTests(unittest.TestCase):
    def test_end_to_end_and_tampering(self):
        with TemporaryDirectory() as folder:
            source, faults = Path(folder) / "normal", Path(folder) / "pm"
            digest = _sample(source, faults)
            with patch.object(generator, "INPUT_SHA", digest), patch.object(audit, "_check_configs"):
                stats = audit.audit(source, faults)
                self.assertEqual(stats["training_ids"], 2)
                self.assertEqual(stats["total"]["events"], 4)
                self.assertEqual(stats["splits"]["test"]["single"], 1)
                self.assertEqual(stats["splits"]["train"]["dual"], 1)
                self.assertEqual(stats["total"]["duration_s"]["bands"]["15-60"], 4)
                for filename, field, wrong in [
                    ("events.csv", "remaining_s", "0"),
                    ("events.csv", "processing_start_s", "0"),
                    ("events.csv", "event_index", "2"),
                    ("events.csv", "split", "test"),
                    ("events.csv", "duration_s", "700"),
                    ("manifest.csv", "original_sha256", "a" * 64),
                    ("manifest.csv", "profile", "other"),
                    ("manifest.csv", "sha256", "0" * 64),
                ]:
                    with self.subTest(field=field):
                        path = faults / filename
                        saved = path.read_bytes()
                        rows = audit._read_csv(path)
                        rows[0][field] = wrong
                        _csv(path, rows)
                        with self.assertRaises(ValueError):
                            audit.audit(source, faults)
                        path.write_bytes(saved)
                # 篡改片号顺序并同步伪造文件摘要，原件的顺序检查仍应发现问题。
                rows = audit._read_csv(faults / "manifest.csv")
                target = faults / rows[0]["path"]
                data = json.loads(target.read_bytes())
                data["batch"] = dict(reversed(list(data["batch"].items())))
                target.write_bytes(json.dumps(data).encode())
                rows[0]["sha256"] = sha256(target.read_bytes()).hexdigest()
                _csv(faults / "manifest.csv", rows)
                with self.assertRaisesRegex(ValueError, "顺序"):
                    audit.audit(source, faults)

    def test_overlapping_different_pms_and_cumulative_damage(self):
        shared = dict(earliest_s="45", stage="1", attempt="0", duration_s="100", damaged_at_hit="1")
        first = dict(shared, pm="PM1", start_s="70", end_s="170")
        second = dict(shared, pm="PM2", start_s="120", end_s="220")
        summary = audit._summary([[first, second]])
        self.assertEqual(summary["dual_overlapping"], 1)
        self.assertEqual(summary["overlap_seconds"], 50)
        self.assertEqual(summary["damaged_wafers_at_last_hit"], 1)
        # 左闭右开，两次停机刚好首尾相接时无重叠。
        second.update(start_s="170", end_s="270")
        self.assertEqual(audit._summary([[first, second]])["dual_overlapping"], 0)

    def test_profile_and_duration_bands(self):
        groups = {("train", "control"): [[{"duration_s": "15"}]] * 4
                  + [[{"duration_s": "15"}] * 2] * 4}
        with self.assertRaisesRegex(ValueError, "分层"):
            audit._check_strata(groups)
        with self.assertRaisesRegex(ValueError, "占比"):
            audit._check_strata({("stress", "length"): groups["train", "control"]})
