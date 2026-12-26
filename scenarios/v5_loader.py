"""任务一 v5 数据加载。每个样本在独立的 DES 中运行，故障计划只传给环境。"""
import json
from math import isfinite
from pathlib import Path
from random import Random

from evaluation.scenario import make_env, unique_object
from simulator.config import load_config
from simulator.topology import PM_GROUPS, PM_INDEX

ROOT = Path(__file__).resolve().parents[1] / "data" / "dataset" / "v5"
SPLITS = ("train", "validation", "test")
MODES = ("normal", "restart", "resume")
LL_LAYOUTS = {"pressure": ("pump_down", "vent"), "chamber": ("LL-A", "LL-B")}
VARIANTS = ("base", "route", "process", "ll", "tbs", "joint")


def _rows(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path} 须为非空数组")
    for index, row in enumerate(data):
        if not isinstance(row, dict) or not isinstance(row.get("case_id"), str) or not row["case_id"].strip():
            raise ValueError(f"{path}[{index}] 缺少有效 case_id")
        yield row["case_id"], row


def _positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _times(recipe):
    times = [0] * len(PM_INDEX)
    if not isinstance(recipe, dict) or recipe.keys() != {"stage1_pm", "stage1_time", "stage2_pm", "stage2_time"}:
        raise ValueError("配方须提供两道工序的 PM 列表和工时")
    for stage, group in enumerate(PM_GROUPS, 1):
        ports = recipe[f"stage{stage}_pm"]
        duration = recipe[f"stage{stage}_time"]
        if (not isinstance(ports, list) or not ports or not _positive(duration)
                or not all(type(pm) is int and f"PM{pm}" in group for pm in ports)
                or len(set(ports)) != len(ports)):
            raise ValueError(f"第 {stage} 道工序的 PM 分组、重复项或工时错误")
        for pm in ports:
            times[PM_INDEX[f"PM{pm}"]] = duration
    return times


def _validate_pool(row, split):
    if (row.get("split") != split or row.get("variant") not in VARIANTS
            or row.get("scenario") not in ("single_run", "mixed_run_1", "mixed_run_2", "mixed_run_3")):
        raise ValueError("split、variant 或 scenario 无效")
    counts, recipes = row.get("recipe_counts"), row.get("recipes")
    n = 1 if row["scenario"] == "single_run" else 2
    if (type(row.get("recipe_count")) is not int or row["recipe_count"] != n
            or not isinstance(counts, dict) or not isinstance(recipes, dict)
            or len(counts) != n or counts.keys() != recipes.keys()
            or not all(name.strip() and type(c) is int and c > 0 for name, c in counts.items())
            or type(row.get("total_wafers")) is not int
            or not 1 <= sum(counts.values()) == row["total_wafers"] <= 25):
        raise ValueError("配方、片数或 FOUP 容量不符")
    if row.get("cleaning_time") != 50 or row.get("wlc_limit") != 30:
        raise ValueError("WLC 清洁须为 50 秒，PM 驻留上限须为 30 秒")
    if row.get("faults") != []:
        raise ValueError("pool.faults 须为空，故障统一来自 events")
    for key in ("ll_s", "tbs_s"):
        pair = row.get(key)
        if not isinstance(pair, list) or len(pair) != 2 or not all(map(_positive, pair)):
            raise ValueError(f"{key} 须为两个正的有限秒数")
    return {name: _times(r) for name, r in recipes.items()}


def _faults(row):
    intervals = row.get("faults")
    if not isinstance(intervals, list) or not intervals:
        raise ValueError("events.faults 须为非空数组")
    result = []
    for f in intervals:
        if not isinstance(f, dict) or f.keys() != {"pm", "start_s", "end_s"}:
            raise ValueError("故障须提供 pm、start_s 和 end_s")
        pm, start, end = f["pm"], f["start_s"], f["end_s"]
        if (type(pm) is not int or f"PM{pm}" not in PM_INDEX
                or type(start) not in (int, float) or not _positive(end) or not 0 <= start < end):
            raise ValueError("故障 PM 或区间无效")
        result.append([f"PM{pm}", start, end])
    result.sort()
    for a, b in zip(result, result[1:]):
        if a[0] == b[0] and a[2] > b[1]:
            raise ValueError("同腔故障不能重叠")
    return result


class V5Dataset:
    """按 split 读一次并校验全表，按 case_id 和 mode 延迟创建环境。"""

    def __init__(self, split="train", *, root=ROOT, ll_layout="pressure"):
        if split not in SPLITS or ll_layout not in LL_LAYOUTS:
            raise ValueError("未知 split 或 ll_layout")
        self.split, self.ll_layout = split, ll_layout
        self._pool, self._recipes, self._events = {}, {}, {}
        for cid, row in _rows(Path(root) / "pool" / f"{split}.json"):
            if cid in self._pool:
                raise ValueError(f"{cid} 重复的生产场景")
            try:
                self._recipes[cid] = _validate_pool(row, split)
            except ValueError as error:
                raise ValueError(f"{cid} {error}") from error
            self._pool[cid] = row
        for cid, row in _rows(Path(root) / "events" / f"{split}.json"):
            mode = row.get("mode")
            if cid not in self._pool or mode not in MODES[1:] or (cid, mode) in self._events:
                raise ValueError(f"{cid} 故障记录无对应场景、模式无效或重复")
            try:
                self._events[cid, mode] = _faults(row)
            except ValueError as error:
                raise ValueError(f"{cid} {mode} {error}") from error
        self.case_ids = tuple(self._pool)
        for cid in self.case_ids:
            if not self._events.get((cid, "restart")) or (
                    self._events[cid, "restart"] != self._events.get((cid, "resume"))):
                raise ValueError(f"{cid} restart 与 resume 缺失或故障计划不一致")

    def __len__(self):
        return len(self.case_ids)

    def sample_env(self, mode="normal", *, seed=None):
        """等概率抽一条生产记录，seed 只控制抽样。"""
        return self.make_env(Random(seed).choice(self.case_ids), mode)

    def make_env(self, case_id, mode="normal"):
        """创建独立环境。全批 0 秒释放，编号按 recipe_counts 原顺序分配。"""
        if mode not in MODES:
            raise ValueError(f"未知模式 {mode}")
        row = self._pool[case_id]
        batch = {}
        for recipe, count in row["recipe_counts"].items():
            for _ in range(count):
                batch[f"W{len(batch) + 1:02d}"] = [recipe, 0]
        scenario = dict(version=1, recipes=self._recipes[case_id], batch=batch,
                        faults=[] if mode == "normal" else self._events[case_id, mode])
        devices, _, _ = load_config()
        pm, tm = devices["PM"], devices["TM"]
        if (pm["clean_s"] != row["cleaning_time"] or pm["residence_limit_s"] != row["wlc_limit"]
                or [tm["pick_s"], tm["rotate_s"], tm["place_s"], tm["empty_rotation"]["duration_s"]]
                != [5, 10, 5, 10]):
            raise ValueError("默认设备配置与任务一 WLC、驻留或机械工时不符")
        devices["LL"]["switch_s"] = dict(zip(LL_LAYOUTS[self.ll_layout], row["ll_s"], strict=True))
        devices["TBS"]["slots_s"] = dict(zip(("IN", "OUT"), row["tbs_s"], strict=True))
        if mode != "normal":
            pm["processing_fault"] = mode
        return make_env(scenario, config=devices, check_invariants=True)

    def iter_envs(self, mode="normal", *, shuffle_seed=None):
        """遍历一轮，按需复现洗牌顺序。编号仅供实验记录，不能输入策略。"""
        ids = list(self.case_ids)
        if shuffle_seed is not None:
            Random(shuffle_seed).shuffle(ids)
        for cid in ids:
            yield cid, self.make_env(cid, mode)
