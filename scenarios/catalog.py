"""加载任务一增量场景。只允许清单中的编号，故障计划只交给仿真环境。"""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Lock

from evaluation.scenario import unique_object, validate_wafer_count


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "outputs/v53_study/extra"
PM_ROOT = DEFAULT_ROOT.parents[1] / "task1_pm_faults"
EXTRA_V2_ROOT = DEFAULT_ROOT.parents[1] / "task1_extra_v2"
PM_V2_ROOT = DEFAULT_ROOT.parents[1] / "task1_pm_v2"
MAX_DURATION = {"train": 480, "validation": 540, "test": 600, "stress": 600}
_COLUMNS = {"split", "source_id", "tag", "total_wafers", "A", "B", "path", "config", "sha256"}
_PM_COLUMNS = _COLUMNS | {
    "case_id", "original_path", "original_sha256", "policy", "stage", "pm", "wafer_id",
    "earliest_s", "processing_start_s", "processing_time_s", "progress_pct", "start_s",
    "duration_s", "end_s", "remaining_s", "processing_order", "verified", "damaged_at_hit",
}
_PM_V2_COLUMNS = _COLUMNS | {"case_id", "original_sha256", "fault_count", "verified", "profile"}
_PAIRED = {"control", "length", "timing", "bottleneck"}
_TAGS = {"train": {"control", "vary"}, "validation": _PAIRED, "stress": _PAIRED, "test": _PAIRED}


def _entry(row):
    """仅允许固定目录和命名规则，清单路径只参与校验。"""
    split, source, tag = row["split"], row["source_id"], row["tag"]
    case_id = f"{source}_{tag}"
    total, a, b = (int(row[k]) for k in ("total_wafers", "A", "B"))
    capacity = 25 if total <= 25 else 50
    config = f"data/dataset/v53_local/config/device_{capacity}_10_10_50_2_restart.json"
    if (row.keys() != _COLUMNS or split not in _TAGS or tag not in _TAGS[split]
            or not re.fullmatch(f"{split}_[0-9]{{4}}", source)
            or row["path"] != f"{split}/{case_id}.json" or row["config"] != config
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or not 1 <= a <= total <= 50 or a + b != total):
        raise ValueError("增量场景清单行无效")
    return dict(id=case_id, split=split, source_id=source, tag=tag, total_wafers=total,
                A=a, B=b, config=config, sha256=row["sha256"])


def _validate(case, row, pm_faults, *, fault_count=None):
    """核对原生增量场景的零秒释放、配方、库存和故障约定。"""
    if (not isinstance(case, dict) or case.keys() - {"version", "recipes", "batch", "faults"}
            or type(case.get("version")) is not int or case["version"] != 1
            or not pm_faults and case.get("faults", []) != []):
        raise ValueError("场景版本或故障模式不符")
    batch, recipes = case.get("batch"), case.get("recipes")
    counts = {name: row[name] for name in ("A", "B") if row[name]}
    if (not isinstance(batch, dict) or len(batch) != row["total_wafers"]
            or not isinstance(recipes, dict) or recipes.keys() != counts.keys()):
        raise ValueError("场景库存或配方与清单不符")
    for times in recipes.values():
        if (not isinstance(times, list) or len(times) != 9
                or any(type(t) is not int or t < 0 for t in times)
                or not any(times[:4]) or not any(times[4:])):
            raise ValueError("配方工时或兼容腔无效")
    for wafer, spec in batch.items():
        if (not re.fullmatch("W[0-9]{1,2}", wafer) or not isinstance(spec, list)
                or len(spec) != 2 or spec[0] not in ("A", "B")
                or type(spec[1]) is not int or spec[1] != 0):
            raise ValueError("晶圆编号、配方或释放时间无效")
    if Counter(spec[0] for spec in batch.values()) != counts:
        raise ValueError("配方片数与清单不符")
    if pm_faults:
        _validate_pm(case, row["split"], fault_count)


def earliest_pm_start(case, pm):
    """0 秒释放的标准增量包。首道 15+10+20，末道再加首道工时、两次搬运及 50 秒缓冲。"""
    j = int(pm[2:]) - 1
    first = [min(filter(None, times[:4])) for times in case["recipes"].values() if times[j]]
    if not first:
        raise ValueError("目标加工腔与整批配方均不兼容")
    return 45 if j < 4 else 135 + min(first)


def _validate_pm(case, split, fault_count):
    """首版固定单故障。V2 按清单核对数量、时长和各目标独立的最早开工时刻。"""
    faults = case.get("faults")
    if not isinstance(faults, list) or len(faults) != (1 if fault_count is None else fault_count):
        raise ValueError("PM 故障数量与清单不符")
    targets = set()
    last_start = 0
    for event in faults:
        if not isinstance(event, list) or len(event) != 3:
            raise ValueError("PM 故障格式错误")
        pm, start, end = event
        if (not isinstance(pm, str) or not re.fullmatch("PM[1-9]", pm) or pm in targets
                or type(start) is not int or type(end) is not int or start >= end):
            raise ValueError("PM 故障格式错误或目标重复")
        if fault_count is not None and not 15 <= end - start <= MAX_DURATION[split]:
            raise ValueError("PM 故障时长无效")
        if start <= earliest_pm_start(case, pm) or start <= last_start:
            raise ValueError("故障时刻须递增且晚于各加工腔最早可能开工的时刻")
        targets.add(pm)
        last_start = start  # 两次停机可以重叠。


class DatasetCatalog:
    """按需载入清单快照。逐次读取和验证详情，不接受外部文件路径。"""

    def __init__(self, root=DEFAULT_ROOT, *, pm_faults=False):
        self._root = Path(root).absolute()
        self.pm_faults = pm_faults
        self._lock = Lock()
        self._rows = None
        self._pm_v2 = {}

    def _file(self, *parts):
        # 样本目录和文件均不得经符号链接或目录联接跳转。
        path = self._root.resolve(strict=True).joinpath(*parts)
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("数据文件路径无效")
        return path

    def _index(self):
        with self._lock:
            if self._rows is None:
                rows = {}
                pm_v2 = {}
                try:
                    path = self._file("manifest.csv")
                    with path.open(encoding="utf-8-sig", newline="") as f:
                        reader = csv.DictReader(f, strict=True)
                        columns = _PM_COLUMNS if self.pm_faults else _COLUMNS
                        if self.pm_faults and "fault_count" in (reader.fieldnames or []):
                            columns = _PM_V2_COLUMNS
                        if not reader.fieldnames or sorted(reader.fieldnames) != sorted(columns):
                            raise ValueError("清单表头无效")
                        for raw in reader:
                            if raw.keys() != columns or None in raw.values():
                                raise ValueError("清单列数异常")
                            row = _entry({k: raw[k] for k in _COLUMNS})
                            if self.pm_faults and (raw["case_id"] != row["id"] or raw["verified"] != "1"):
                                raise ValueError("故障场景未通过离线核验")
                            if columns == _PM_V2_COLUMNS:
                                if ({"1": "single", "2": "dual"}.get(raw["fault_count"]) != raw["profile"]
                                        or not re.fullmatch("[0-9a-f]{64}", raw["original_sha256"])):
                                    raise ValueError("故障场景类型或原件摘要无效")
                                # 和可展示的目录行分开，仅供后端装配与核验。
                                pm_v2[row["id"]] = (int(raw["fault_count"]), raw["original_sha256"])
                            if row["id"] in rows:
                                raise ValueError("场景编号重复")
                            rows[row["id"]] = row
                except (OSError, RuntimeError):
                    raise ValueError("未找到或无法读取本地增量数据集清单 manifest.csv") from None
                except (csv.Error, ValueError, TypeError):
                    raise ValueError("增量数据集清单格式错误，请核对字段、编号和路径") from None
                if not rows:
                    raise ValueError("增量数据集清单为空")
                self._pm_v2 = pm_v2
                self._rows = rows
            return self._rows

    def summary(self):
        """返回可序列化清单副本，缺少本地包时不影响工作台启动。"""
        try:
            rows = self._index()
        except ValueError as exc:
            return dict(available=False, reason=str(exc), rows=[])
        return dict(available=True, rows=[row.copy() for row in rows.values()])

    def ids(self, split, *, wafer_count=None):
        """按清单顺序返回指定划分、整批片数的编号，无匹配时返回空元组。"""
        if not isinstance(split, str) or split not in _TAGS:
            raise ValueError("划分须为 train、validation、test 或 stress")
        if wafer_count is not None:
            validate_wafer_count(wafer_count)
        return tuple(k for k, row in self._index().items()
                     if row["split"] == split and
                     (wafer_count is None or row["total_wafers"] == wafer_count))

    def train_ids(self, *, wafer_count=None):
        """仅返回训练编号，抽样不使用故障时刻、目标或调度结果。"""
        return self.ids("train", wafer_count=wafer_count)

    def verified_bytes(self, case_id):
        """按清单校验原始文件，供 JSON 加载和独立包导出共用。"""
        row = self._index().get(case_id) if isinstance(case_id, str) else None
        if row is None:
            raise ValueError("场景编号不在增量数据集清单中")
        try:
            path = self._file(row["split"], row["id"] + ".json")
            data = path.read_bytes()
        except (OSError, RuntimeError):
            raise ValueError("本地场景文件缺失或无法读取") from None
        if sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("场景文件的 SHA-256 摘要与清单不符")
        return data

    def detail(self, case_id):
        """按清单编号取样本，返回清单行及其核验后的原生场景。"""
        data = self.verified_bytes(case_id)
        row = self._index()[case_id]
        try:
            case = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            raise ValueError("场景 JSON 格式错误或字段重复") from None
        fault_count, original = self._pm_v2.get(case_id, (None, None))
        _validate(case, row, self.pm_faults, fault_count=fault_count)
        if original is not None:
            return dict(row, scenario=case, original_sha256=original)
        return dict(row, scenario=case)
