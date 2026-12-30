"""读取有序的任务一场景，物理约束由统一环境校验。"""
import json
from pathlib import Path

from environment import ClusterToolEnv
from simulator.config import DEFAULT_CONFIG, load_config
from .task1_profiles import capacity_for, checked_device, default_device, profile, validate_wafer_count


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"场景中存在重复键 {key!r}")
        result[key] = value
    return result


def _custom_batch(n, config):
    """只调整默认设备的内存副本。显式设备容量和默认配方由配置所有者决定。"""
    devices, settings, _ = load_config(DEFAULT_CONFIG if config is None else config)
    foup = devices["FOUP"]["initial"]
    if config is None:
        foup["capacity"] = capacity_for(n)
    elif n > foup["capacity"]:
        raise ValueError(f"自定义批次 {n} 片超过指定 FOUP 容量 {foup['capacity']}")
    foup["wafer_ids"] = [f"W{i:02}" for i in range(1, n + 1)]
    defaults = settings["default_batch"]
    batch = {key: [defaults["recipe"], defaults["release_s"]] for key in foup["wafer_ids"]}
    return dict(version=1, recipes=devices["example"]["recipes"], batch=batch), devices


def resolve_scenario(scenario=None, *, config=None, wafer_count=None):
    """解析场景和设备。片数只在没有场景时生成批次，已有场景只核对片数。"""
    case = None
    if wafer_count is not None:
        validate_wafer_count(wafer_count)
        if scenario is None:
            return _custom_batch(wafer_count, config)
    if scenario is not None:
        case = scenario if isinstance(scenario, dict) else json.loads(
            Path(scenario).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        if not isinstance(case, dict) or type(case.get("version")) is not int or case["version"] != 1:
            raise ValueError("场景 version 须为整数 1")
        unknown = case.keys() - {"version", "recipes", "batch", "faults"}
        if unknown:
            raise ValueError(f"未知场景字段 {sorted(unknown)}")
        recipes, batch = case.get("recipes"), case.get("batch")
        if not isinstance(recipes, dict) or not recipes or not all(
                isinstance(name, str) and name.strip() and isinstance(times, list)
                for name, times in recipes.items()):
            raise ValueError("recipes 须为配方名到工时列表的非空映射")
        if not isinstance(batch, dict) or not batch or not all(
                isinstance(row, list) and len(row) == 2 and isinstance(row[0], str)
                for row in batch.values()):
            raise ValueError("batch 须为片号到 [配方名, 释放秒] 的非空映射")
        if wafer_count is not None and len(batch) != wafer_count:
            raise ValueError(f"场景实际片数为 {len(batch)}，与指定的 {wafer_count} 片不符")
        faults = case.get("faults", [])
        if not isinstance(faults, list) or not all(
                isinstance(row, list) and len(row) == 3 and isinstance(row[0], str)
                and all(type(t) in (int, float) for t in row[1:]) for row in faults):
            raise ValueError("faults 须为 [PM名, 故障秒, 恢复秒] 的列表")
    if config is None:
        config = default_device(scenario)
        if config != DEFAULT_CONFIG:
            if config.name not in {profile(len(case["batch"]), mode)[1] for mode in ("restart", "resume")}:
                raise ValueError("任务一 V2 设备目录与批次片数不匹配")
            config = json.loads(checked_device(config), object_pairs_hook=unique_object)
    return case, config


def make_env(scenario=None, *, config=None, check_invariants=True, wafer_count=None):
    """版本 1 文件或字典。未传 config 时，独立 V2 包按目录匹配固定设备。"""
    case, config = resolve_scenario(scenario, config=config, wafer_count=wafer_count)
    options = {}
    if case is not None:
        options = dict(recipes=case["recipes"], batch=case["batch"],
                       faults=[tuple(row) for row in case.get("faults", [])])
    return ClusterToolEnv(config=config, check_invariants=check_invariants, **options)
