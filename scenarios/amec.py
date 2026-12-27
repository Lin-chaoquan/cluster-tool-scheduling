"""把 V2 配对包导出为 AMEC 独立 JSON 场景目录，或直接按划分读取。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from evaluation.scenario import make_env, unique_object
from evaluation.task1_profiles import checked_device, profile
from scenarios.catalog import DatasetCatalog, EXTRA_V2_ROOT, PM_V2_ROOT, MAX_DURATION, _validate


SPLITS = tuple(MAX_DURATION)
REPO = Path(__file__).resolve().parents[1]
_ID = re.compile(r"(train|validation|test|stress)_([0-9]{4})_(control|vary|length|timing|bottleneck)(_pm)?")


def _paths(key, n):
    directory, device = profile(n)
    return f"scenarios/{directory}/{key}.json", f"configs/{device}"


def _parse_id(key):
    match = _ID.fullmatch(key) if isinstance(key, str) else None
    if not match:
        raise ValueError("无效的 V2 场景编号")
    split, _, tag, suffix = match.groups()
    if tag != "control" and (split == "train") != (tag == "vary"):
        raise ValueError("场景变体与划分不匹配")
    return split, bool(suffix)


class AMECDataset:
    """按划分懒加载索引。每次读取独立的输入副本，不共享环境或仿真状态。"""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self._indexes = {}

    def _file(self, relative):
        path = self.root / relative
        if path.resolve(strict=True) != path:
            raise ValueError("数据文件不能通过链接跳转")
        return path

    def _index(self, split):
        if split not in SPLITS:
            raise ValueError("划分须为 train、validation、test 或 stress")
        if split not in self._indexes:
            path = self._file(f"{split}_manifest.json")
            rows = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
            if not isinstance(rows, list) or not rows:
                raise ValueError("JSON 场景清单须为非空数组")
            index = {}
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("场景清单行须为对象")
                key = row.get("trajectory_id")
                actual, _ = _parse_id(key)
                scenario, config = _paths(key, row.get("n"))
                if (actual != split or row.get("split") != split or key in index
                        or row.get("scenario") != scenario or row.get("config") != config
                        or row.get("source_id") != "_".join(key.split("_")[:2])
                        or not isinstance(row.get("sha256"), str)
                        or not re.fullmatch("[0-9a-f]{64}", row["sha256"])):
                    raise ValueError(f"{key} 清单中的编号、划分、路径或摘要不符")
                index[key] = row
            for key, row in index.items():
                other = key[:-3] if key.endswith("_pm") else key + "_pm"
                if other not in index or any(row.get(k) != index[other].get(k)
                                             for k in ("n", "k", "counts", "config")):
                    raise ValueError("缺少配对的普通或 PM 场景，或两版库存不一致")
            self._indexes[split] = index
        return self._indexes[split]

    def ids(self, split, *, pm_faults=None):
        """默认返回普通和故障两版，传 False 或 True 选择其中一版。"""
        if pm_faults is not None and type(pm_faults) is not bool:
            raise ValueError("pm_faults 须为布尔值或 None")
        return tuple(k for k in self._index(split)
                     if pm_faults is None or k.endswith("_pm") == pm_faults)

    def train_ids(self):
        return self.ids("train")

    def _row(self, key):
        split, _ = _parse_id(key)
        row = self._index(split).get(key)
        if row is None:
            raise ValueError(f"未找到 {key}")
        return row

    def _input(self, key):
        row = self._row(key)
        path = self._file(row["scenario"])
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"{key} 场景摘要不符")
        return path, data

    def path(self, key):
        return self._input(key)[0]

    def config(self, key):
        path = self._file(self._row(key)["config"])
        checked_device(path)
        return path

    def detail(self, key):
        """仅供加载环境。场景原文与清单字段都不进入策略观测。"""
        row = self._row(key)
        case = json.loads(self._input(key)[1], object_pairs_hook=unique_object)
        pm = key.endswith("_pm")
        faults = case.get("faults") if isinstance(case, dict) else None
        if pm and (not isinstance(faults, list) or len(faults) not in (1, 2)):
            raise ValueError("故障版须有 1 或 2 次停机")
        counts = row.get("counts")
        if (not isinstance(counts, list) or len(counts) not in (1, 2) or row.get("k") != len(counts)
                or any(type(v) is not int or v < 1 for v in counts) or sum(counts) != row["n"]):
            raise ValueError("配方数量与批次不符")
        _validate(case, dict(total_wafers=row["n"], split=row["split"],
                             A=counts[0], B=counts[1] if len(counts) == 2 else 0),
                  pm, fault_count=len(faults) if pm else None)
        config = json.loads(checked_device(self._file(row["config"])), object_pairs_hook=unique_object)
        return dict(split=row["split"], scenario=case, config=config)

    def make_env(self, key):
        row = self.detail(key)
        return make_env(row["scenario"], config=row["config"], check_invariants=True)


def _export_pair(row, normal, pm, out, repo):
    key, n = row["id"], row["total_wafers"]
    clean, fault = normal.detail(key), pm.detail(key)
    if (fault.get("original_sha256") != clean["sha256"]
            or any(fault[k] != v for k, v in row.items() if k != "sha256")
            or json.dumps(clean["scenario"]) != json.dumps(dict(fault["scenario"], faults=[]))):
        raise ValueError(f"{key} 配对输入、顺序或原件校验不一致")
    counts = [row["A"]] + ([row["B"]] if row["B"] else [])
    for src, item, suffix in ((normal, clean, ""), (pm, fault, "_pm")):
        uid = key + suffix
        relative, config = _paths(uid, n)
        if not (out / config).exists():
            (out / config).write_bytes(checked_device(repo / row["config"]))
        data = src.verified_bytes(key)
        if sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"{key} 生成过程中原件发生变化")
        (out / relative).write_bytes(data)
        yield dict(trajectory_id=uid, split=row["split"], scenario=relative,
                   config=config, sha256=item["sha256"], seed=42, source="task1_v2",
                   source_id=row["source_id"], n=n, k=len(counts), counts=counts)


def export(out, *, normal=EXTRA_V2_ROOT, pm=PM_V2_ROOT, repo=REPO):
    """仅写到新目录。输出的路径全部相对目标数据集，场景字节保持原样。"""
    out, repo = Path(out), Path(repo)
    if out.exists():
        raise FileExistsError(f"请选择新目录，已有目录不覆盖 {out}")
    clean, faults = DatasetCatalog(normal), DatasetCatalog(pm, pm_faults=True)
    rows, paired = clean.summary(), faults.summary()
    for summary in (rows, paired):
        if not summary["available"]:
            raise ValueError(summary["reason"])
    if {r["id"] for r in rows["rows"]} != {r["id"] for r in paired["rows"]}:
        raise ValueError("普通与故障目录的场景编号不一致")
    out.mkdir(parents=True)
    (out / "configs").mkdir()
    for size in (25, 50):
        (out / "scenarios" / profile(size)[0]).mkdir(parents=True)
    groups = {s: [] for s in SPLITS}
    for row in rows["rows"]:
        groups[row["split"]].extend(_export_pair(row, clean, faults, out, repo))
    for split, items in groups.items():
        if items:
            (out / f"{split}_manifest.json").write_text(
                json.dumps(items, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return {s: len(group) for s, group in groups.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="新的独立数据集目录")
    p.add_argument("--normal", type=Path, default=EXTRA_V2_ROOT)
    p.add_argument("--pm", type=Path, default=PM_V2_ROOT)
    args = p.parse_args()
    print(export(args.out, normal=args.normal, pm=args.pm))


if __name__ == "__main__":
    main()
