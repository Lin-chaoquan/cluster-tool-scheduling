"""读取有序的任务一场景，物理约束由统一环境校验。"""
import json
from pathlib import Path

from environment import ClusterToolEnv
from simulator.config import DEFAULT_CONFIG


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"场景中存在重复键 {key!r}")
        result[key] = value
    return result


def make_env(scenario=None, *, config=DEFAULT_CONFIG, check_invariants=True):
    """接收版本 1 文件或同结构字典。设备配置和 WLC 始终由独立的 config 提供。"""
    options = {}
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
        faults = case.get("faults", [])
        if not isinstance(faults, list) or not all(
                isinstance(row, list) and len(row) == 3 and isinstance(row[0], str)
                and all(type(t) in (int, float) for t in row[1:]) for row in faults):
            raise ValueError("faults 须为 [PM名, 故障秒, 恢复秒] 的列表")
        options = dict(recipes=recipes, batch=batch, faults=[tuple(row) for row in faults])
    return ClusterToolEnv(config=config, check_invariants=check_invariants, **options)
