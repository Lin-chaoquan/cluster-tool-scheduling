"""把 V2 配对包导出为 AMEC 独立 JSON 场景目录，或直接按划分读取。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from evaluation.scenario import make_env, unique_object, validate_wafer_count
from evaluation.task1_profiles import checked_device, profile
from scenarios.catalog import DatasetCatalog, EXTRA_V2_ROOT, PM_V2_ROOT, MAX_DURATION, _validate


SPLITS = tuple(MAX_DURATION)
REPO = Path(__file__).resolve().parents[1]
_ID = re.compile(r"(train|validation|test|stress)_([0-9]{4})_(control|vary|length|timing|bottleneck)(_pm)?")


def _paths(key, n, mode="restart"):
    directory, device = profile(n, mode)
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
        self._fault_mode = None

    @staticmethod
    def has_manifest(root):
        """识别 JSON 清单目录，具体路径、内容和配对关系由读取器核验。"""
        return (Path(root) / "train_manifest.json").is_file()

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
            mode = self._fault_mode
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("场景清单行须为对象")
                key = row.get("trajectory_id")
                actual, _ = _parse_id(key)
                selected = row.get("processing_fault", "restart")
                if mode is not None and mode != selected:
                    raise ValueError("同一数据包不能混用故障机制")
                mode = selected
                scenario, config = _paths(key, row.get("n"), mode)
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
            self._fault_mode = mode
            self._indexes[split] = index
        return self._indexes[split]

    def ids(self, split, *, pm_faults=None, wafer_count=None):
        """按整批片数筛选。默认保留配对两版，传 False 或 True 单选普通或故障。"""
        if pm_faults is not None and type(pm_faults) is not bool:
            raise ValueError("pm_faults 须为布尔值或 None")
        if wafer_count is not None:
            validate_wafer_count(wafer_count)
        return tuple(k for k, row in self._index(split).items()
                     if (pm_faults is None or k.endswith("_pm") == pm_faults)
                     and (wafer_count is None or row["n"] == wafer_count))

    def train_ids(self, *, wafer_count=None):
        return self.ids("train", wafer_count=wafer_count)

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

    def device(self, key):
        """直接解析经过摘要核验的设备副本。"""
        data = checked_device(self._file(self._row(key)["config"]))
        return json.loads(data, object_pairs_hook=unique_object)

    def metadata(self, key):
        """仅从清单读取批次信息，浏览目录时无需逐一打开场景文件。"""
        row = self._row(key)
        counts = row.get("counts")
        if (not isinstance(counts, list) or len(counts) not in (1, 2) or row.get("k") != len(counts)
                or any(type(v) is not int or v < 1 for v in counts) or sum(counts) != row["n"]):
            raise ValueError("配方数量与批次不符")
        return dict(id=key, split=row["split"], source_id=row["source_id"],
                    tag=key.removesuffix("_pm").rsplit("_", 1)[1], total_wafers=row["n"],
                    A=counts[0], B=counts[1] if len(counts) == 2 else 0,
                    path=row["scenario"], config=row["config"], sha256=row["sha256"])

    def detail(self, key):
        """仅供加载环境。场景原文与清单字段都不进入策略观测。"""
        row = self.metadata(key)
        case = json.loads(self._input(key)[1], object_pairs_hook=unique_object)
        pm = key.endswith("_pm")
        faults = case.get("faults") if isinstance(case, dict) else None
        if pm and (not isinstance(faults, list) or len(faults) not in (1, 2)):
            raise ValueError("故障版须有 1 或 2 次停机")
        _validate(case, row, pm, fault_count=len(faults) if pm else None)
        return dict(split=row["split"], scenario=case, config=self.device(key))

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


def _prepare(out, mode="restart"):
    out.mkdir(parents=True)
    (out / "configs").mkdir()
    for size in (25, 50):
        (out / "scenarios" / profile(size, mode)[0]).mkdir(parents=True)


def _manifest(out, split, rows):
    (out / f"{split}_manifest.json").write_text(
        json.dumps(rows, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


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
    _prepare(out)
    groups = {s: [] for s in SPLITS}
    for row in rows["rows"]:
        groups[row["split"]].extend(_export_pair(row, clean, faults, out, repo))
    for split, items in groups.items():
        if items:
            _manifest(out, split, items)
    return {s: len(group) for s, group in groups.items()}


def export_training_subset(out, *, dataset, wafer_count):
    """仅按片数筛选训练对，原样保留全部评测清单。校验通过后再发布新目录。"""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"请选择新目录，已有目录不覆盖 {out}")
    source = AMECDataset(dataset)
    train = source.train_ids(wafer_count=validate_wafer_count(wafer_count))
    if not train:
        raise ValueError(f"train 划分没有 {wafer_count} 片的匹配场景")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        _prepare(stage, source._fault_mode)
        _manifest(stage, "train", [source._row(key) for key in train])
        subset = AMECDataset(stage)
        totals = {}
        for split in SPLITS:
            if split != "train":
                name = f"{split}_manifest.json"
                (stage / name).write_bytes(source._file(name).read_bytes())
            # 先由加载器核对固定相对路径和配对，再复制清单引用的文件。
            rows = subset._index(split)
            totals[split] = len(rows)
            for row in rows.values():
                if row.get("processing_fault", "restart") != source._fault_mode:
                    raise ValueError("训练与留出集的故障机制不一致")
                config = row["config"]
                if not (stage / config).exists():
                    (stage / config).write_bytes(checked_device(source._file(config)))
                path = row["scenario"]
                (stage / path).write_bytes(source._file(path).read_bytes())
            for key in subset.ids(split, pm_faults=False):
                clean = subset.detail(key)["scenario"]
                paired = subset.detail(key + "_pm")["scenario"]
                if any(list(clean[k].items()) != list(paired[k].items()) for k in ("batch", "recipes")):
                    raise ValueError(f"{key} 配对输入或顺序不一致")
        stage.rename(out)
    return totals


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="新的独立数据集目录")
    p.add_argument("--normal", type=Path, help="普通 CSV 包目录")
    p.add_argument("--pm", type=Path, help="配对 PM 故障 CSV 包目录")
    p.add_argument("--dataset", type=Path, help="已有 AMEC V2 JSON 包目录，与 --wafer-count 合用")
    p.add_argument("--wafer-count", type=int, help="仅筛选 train 的整批片数，保留全部评测场景")
    args = p.parse_args(argv)
    if (args.dataset is None) != (args.wafer_count is None):
        p.error("--dataset 与 --wafer-count 须同时指定")
    if args.dataset and (args.normal or args.pm):
        p.error("--dataset 不可与 --normal 或 --pm 混用")
    try:
        if args.dataset:
            print(export_training_subset(args.out, dataset=args.dataset, wafer_count=args.wafer_count))
        else:
            print(export(args.out, normal=args.normal or EXTRA_V2_ROOT, pm=args.pm or PM_V2_ROOT))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
