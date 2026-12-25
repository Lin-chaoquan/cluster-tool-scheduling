"""任务一静态连接、工序分组与稳定的位置编码顺序。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import ClassVar, Self

# 每个分组对应一道工序。配方列顺序与机械手枚举端口的顺序相互独立。
PM_GROUPS = (("PM1", "PM2", "PM3", "PM4"), ("PM5", "PM6", "PM7", "PM8", "PM9"))
PM_INDEX = MappingProxyType({pm: i for i, pm in enumerate(chain.from_iterable(PM_GROUPS))})
STAGE_INDICES = tuple(tuple(PM_INDEX[pm] for pm in group) for group in PM_GROUPS)
_LOCK_IDS = ("LL-A", "LL-B")
_ROBOT_IDS = ("TMA", "TMB")


def _lock_directions(config: Mapping) -> tuple[str, str]:
    """EFEM 的接线配置决定锁腔角色，锁腔名称与初压均不表示进退方向。"""
    locks = config["LL"].get("initial")
    if not isinstance(locks, Mapping) or set(locks) != set(_LOCK_IDS):
        raise ValueError("LL.initial 须包含 LL-A 和 LL-B")
    initial = config["EFEM"].get("initial")
    if not isinstance(initial, Mapping):
        raise ValueError("须配置 EFEM.initial 的进退片锁腔")
    load, unload = initial.get("load_device"), initial.get("unload_device")
    if load not in _LOCK_IDS or unload not in _LOCK_IDS or load == unload:
        raise ValueError("EFEM.initial 的 load_device 和 unload_device 须为不同的锁腔 LL-A、LL-B")
    return load, unload


@dataclass(frozen=True)
class ToolTopology:
    """同一台 TM 可转向的端口有序，取片口和放片口按方向分别索引。"""

    reach: Mapping[str, tuple[str, ...]]
    pick_ports: Mapping[str, frozenset[str]]
    place_ports: Mapping[str, frozenset[str]]
    load_port_id: str
    unload_port_id: str
    inbound_slots: tuple[str, ...]
    outbound_slots: tuple[str, ...]
    positions: tuple[str, ...]
    pm_stage: ClassVar[Mapping[str, int]] = MappingProxyType({
        pm: stage for stage, group in enumerate(PM_GROUPS, start=1) for pm in group
    })
    process_module_ids: ClassVar[tuple[str, ...]] = tuple(PM_INDEX)

    @classmethod
    def from_config(cls, config: Mapping) -> Self:
        """校验两侧独立的锁腔和 PM 连接，再将每个 TBS 的两个槽接入两台 TM。"""
        load, unload = _lock_directions(config)
        stations = config["TBS"].get("stations")
        if (not isinstance(stations, list) or not stations
                or not all(isinstance(name, str) and name.strip() for name in stations)
                or len(stations) != len(set(stations))):
            raise ValueError("TBS.stations 须为非空且无重复的站点列表")
        directions = config["TBS"].get("slots_s")
        if not isinstance(directions, Mapping) or set(directions) != {"IN", "OUT"}:
            raise ValueError("TBS.slots_s 须分别配置 IN 和 OUT 两个方向")
        # 候选动作沿用配置顺序。观测按站名排序，每个站内固定 IN 在 OUT 之前。
        slots = tuple(f"{name}.{side}" for name in stations for side in directions)
        ordered_stations = sorted(stations)
        inbound = tuple(f"{name}.IN" for name in ordered_stations)
        outbound = tuple(f"{name}.OUT" for name in ordered_stations)
        ordered_slots = chain.from_iterable(zip(inbound, outbound))
        positions = ("FOUP", "EFEM", *_ROBOT_IDS, *_LOCK_IDS, *ordered_slots, *cls.process_module_ids)

        configured = config["TM"].get("reach")
        if not isinstance(configured, Mapping) or set(configured) != set(_ROBOT_IDS):
            raise ValueError("TM.reach 须配置 TMA 和 TMB")
        reach, pick_ports, place_ports = {}, {}, {}
        for robot_id, chambers in zip(_ROBOT_IDS, PM_GROUPS, strict=True):
            expected = set(chambers)
            if robot_id == "TMA":
                expected.update(_LOCK_IDS)
            ports = configured[robot_id]
            if (not isinstance(ports, list) or len(ports) != len(expected)
                    or not all(isinstance(port, str) for port in ports) or set(ports) != expected):
                raise ValueError(f"TM.reach.{robot_id} 连接缺失、重复或跨区，应为 {sorted(expected)}")
            reach[robot_id] = (*ports, *slots)
            if robot_id == "TMA":
                pick_ports[robot_id] = frozenset((*chambers, *outbound, load))
                place_ports[robot_id] = frozenset((*chambers, *inbound, unload))
            else:
                pick_ports[robot_id] = frozenset((*chambers, *inbound))
                place_ports[robot_id] = frozenset((*chambers, *outbound))
        return cls(
            reach=MappingProxyType(reach), pick_ports=MappingProxyType(pick_ports),
            place_ports=MappingProxyType(place_ports), load_port_id=load, unload_port_id=unload,
            inbound_slots=inbound, outbound_slots=outbound, positions=positions,
        )
