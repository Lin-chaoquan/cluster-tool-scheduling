"""读取训练起点索引，或将两种已核验起点打包成独立的 JSON 目录。"""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from types import MappingProxyType

from evaluation.scenario import unique_object


_COLUMNS = {"start_id", "source_id", "policy", "time_s", "step", "total_wafers",
            "completed", "wip", "case_id", "seed", "scenario_sha256", "config_sha256",
            "snapshot_sha256", "record_sha256"}
_ID = re.compile(r"(train_[0-9]{4})_(0[1-9]|10|r[0-9]{2})")


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".json":
            rows = json.load(f, object_pairs_hook=unique_object)
            if not isinstance(rows, list):
                raise ValueError("起点 JSON 清单须为对象数组")
            return rows
        reader = csv.DictReader(f, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("训练起点清单表头为空或重复")
        return list(reader)


@lru_cache(maxsize=4)
def _index(path, version):
    # version 仅用于缓存键。索引和每行都只读，调用方无法修改其他采样器的数据。
    result = {}
    columns = None
    for row in _rows(path):
        if not isinstance(row, dict) or not all(isinstance(v, str) for v in row.values()):
            raise ValueError("训练起点清单须使用字符串字段")
        if columns is None:
            columns = _COLUMNS | ({"phase"} if "phase" in row else set())
        if row.keys() != columns:
            raise ValueError("训练起点清单字段不符")
        sid, source = row["start_id"], row["source_id"]
        match = _ID.fullmatch(sid)
        if (not match or source != match[1] or sid in result
                or match[2].startswith("r") != ("phase" in row) or match[2] == "r00"
                or row["case_id"] not in (source + "_control", source + "_vary")):
            raise ValueError(f"训练起点编号重复或来源不符 {sid}")
        result[sid] = MappingProxyType(row)
    if not result:
        raise ValueError("训练起点清单为空")
    return MappingProxyType(result)


def start_index(root):
    """按清单顺序返回 start_id 到字符串字段行的只读映射，兼容旧 CSV 包。"""
    root = Path(root).resolve(strict=True)
    path = root / "manifest.json"
    if not path.exists():
        path = root / "manifest.csv"
    if path.resolve(strict=True) != path:
        raise ValueError("起点清单不可通过链接跳转")
    stat = path.stat()
    return _index(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def _verified(root, rows, entry):
    """每次读取重新核对压缩记录。导出时同一来源只解压一次。"""
    source = rows[0]["source_id"]
    path = root / "records" / (source + ".json.gz")
    if path.resolve(strict=True) != path:
        raise ValueError("起点记录不可通过链接跳转")
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != rows[0]["record_sha256"]:
        raise ValueError(f"{source} 训练起点记录摘要不符")
    record = json.loads(gzip.decompress(data), object_pairs_hook=unique_object)
    for row in rows:
        sid = row["start_id"]
        snapshot = record["snapshots"].get(sid)
        if not snapshot:
            raise ValueError(f"{sid} 缺少训练快照")
        expected = entry(record, sid, snapshot, digest)
        if {k: str(v) for k, v in expected.items()} != row:
            raise ValueError(f"{sid} 训练起点、输入或快照与清单不符")
    return data, record


def read_start(root, start_id, entry):
    root = Path(root).resolve(strict=True)
    row = start_index(root).get(start_id)
    if row is None:
        raise ValueError("未找到对应的训练起点")
    _, record = _verified(root, [row], entry)
    return record, record["snapshots"][start_id]


def export(out, *, normal=Path("outputs/task1_starts"), recovery=Path("outputs/task1_recovery")):
    """全部记录与清单相符后才创建输出目录，保留编号、抽样顺序及原压缩字节。"""
    from scenarios.generate_starts import _row
    from scenarios.generate_recovery import _entry

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"起点目标目录已存在 {out}")
    manifests, files = {}, {}
    for name, root, entry in (("normal", normal, _row), ("recovery", recovery, _entry)):
        root = Path(root).resolve(strict=True)
        grouped = defaultdict(list)
        manifests[name] = [dict(r) for r in start_index(root).values()]
        for row in manifests[name]:
            if ("phase" in row) != (name == "recovery"):
                raise ValueError(f"{name} 训练起点类型不符")
            grouped[row["source_id"]].append(row)
        for source, rows in grouped.items():
            data, _ = _verified(root, rows, entry)
            files[out / name / "records" / (source + ".json.gz")] = data
    out.mkdir(parents=True)
    for name in manifests:
        (out / name / "records").mkdir(parents=True)
    for path, data in files.items():
        path.write_bytes(data)
    for name, rows in manifests.items():
        with (out / name / "manifest.json").open("x", encoding="utf-8", newline="\n") as f:
            json.dump(rows, f, separators=(",", ":"))
            f.write("\n")
    return {name: len(rows) for name, rows in manifests.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--normal", type=Path, default=Path("outputs/task1_starts"))
    p.add_argument("--recovery", type=Path, default=Path("outputs/task1_recovery"))
    args = p.parse_args()
    print(export(args.out, normal=args.normal, recovery=args.recovery))


if __name__ == "__main__":
    main()
