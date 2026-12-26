"""双槽锁腔。两个槽共用腔压和切压计时，按入腔顺序出片。"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

import simpy

from ..wafer import Wafer
from .base import BaseDevice, _require


class LLState(StrEnum):
    """锁腔压力及其变化过程。"""

    ATMOSPHERIC = "ATMOSPHERIC"
    VACUUM = "VACUUM"
    PUMPING_DOWN = "PUMPING_DOWN"
    VENTING = "VENTING"
    FAULT = "FAULT"


@dataclass(slots=True)
class LLSlot:
    """固定物理槽位。当前两个槽均沿用所在锁腔的进退方向。"""

    slot_id: str
    direction: str
    current_wafer: Wafer | None = None

    def get_snapshot(self) -> dict:
        """只返回编号，便于观察交接前后的物理占用。"""
        return dict(slot_id=self.slot_id, direction=self.direction,
                    current_wafer_id=self.current_wafer.wafer_id if self.current_wafer else None)


class LL(BaseDevice[LLState]):
    """进片锁腔从大气侧接片，退片锁腔从真空侧接片。切压期间两侧均禁止交接。"""

    capacity = 2

    def __init__(self, env: simpy.Environment, device_id: str, initial_pressure: str,
                 switch_duration_s: float | dict[str, float], *, direction: str = "IN",
                 on_completed: Callable[[LL, LLState], None] | None = None) -> None:
        """配置中的 ATM、VAC 分别表示初始为大气压和真空。"""
        initial_states = {"ATM": LLState.ATMOSPHERIC, "VAC": LLState.VACUUM}
        _require(initial_pressure in initial_states, "锁腔初始气压须为 ATM 或 VAC")
        _require(direction in ("IN", "OUT"), "锁腔方向须为 IN 或 OUT")
        if isinstance(switch_duration_s, dict):
            _require(switch_duration_s.keys() == {"pump_down", "vent"},
                     "LL.switch_s 须给出 pump_down、vent 或 LL-A、LL-B")
            pump, vent = switch_duration_s["pump_down"], switch_duration_s["vent"]
        else:
            pump = vent = switch_duration_s
        _require(all(type(t) in (int, float) and isfinite(t) and t > 0 for t in (pump, vent)),
                 "切压时间须为正的有限秒数")
        super().__init__(env, device_id, initial_states[initial_pressure])
        self.switch_duration_s = switch_duration_s
        self.pump_down_s, self.vent_s = pump, vent
        self.direction = direction
        self.slots: dict[str, LLSlot] = {}
        for index in range(1, self.capacity + 1):
            slot_id = f"{device_id}.{index}"
            self.slots[slot_id] = LLSlot(slot_id, direction)
        self._occupied_slot_ids: deque[str] = deque()
        self._on_completed = on_completed

    @property
    def wafer_count(self) -> int:
        """取片交接完成前，队首晶圆仍计入腔内实物。"""
        return len(self._occupied_slot_ids)

    @property
    def occupied_slot_ids(self) -> tuple[str, ...]:
        """按入腔顺序列出已占槽位。重新填充第一槽时第二槽的原片仍在队首。"""
        return tuple(self._occupied_slot_ids)

    @property
    def current_slot_id(self) -> str | None:
        """下一片将从哪个槽位取出，压力是否就绪另行检查。"""
        return self._occupied_slot_ids[0] if self._occupied_slot_ids else None

    @property
    def current_wafer(self) -> Wafer | None:
        """保留对队首晶圆的只读访问，物理占用由各个槽位记录。"""
        slot_id = self.current_slot_id
        return self.slots[slot_id].current_wafer if slot_id is not None else None

    @property
    def free_slot_id(self) -> str | None:
        """优先使用编号较小的空槽，已有晶圆保持原槽位。"""
        return next((key for key, slot in self.slots.items() if slot.current_wafer is None), None)

    @property
    def is_atmospheric(self) -> bool:
        """恢复大气完成后才为真。"""
        return self.state is LLState.ATMOSPHERIC

    @property
    def is_vacuum(self) -> bool:
        """抽真空完成后才为真。"""
        return self.state is LLState.VACUUM

    def can_accept_wafer(self) -> bool:
        """接片侧气压稳定且至少还有一个空槽。"""
        at_source = self.is_atmospheric if self.direction == "IN" else self.is_vacuum
        return at_source and self.free_slot_id is not None

    def can_release_wafer(self) -> bool:
        """取片侧气压稳定且队首有片。"""
        at_destination = self.is_vacuum if self.direction == "IN" else self.is_atmospheric
        return at_destination and self.current_wafer is not None

    def accept_wafer(self, wafer: Wafer) -> None:
        """入腔时只占用一个物理槽，切压到取片侧后才开始计算就绪等待。"""
        _require(isinstance(wafer, Wafer), "锁腔接片需要有效晶圆")
        _require(self.can_accept_wafer(), "锁腔已满或接片侧气压未就绪")
        _require(all(slot.current_wafer is None or slot.current_wafer.wafer_id != wafer.wafer_id
                     for slot in self.slots.values()), "锁腔内已有同编号晶圆")
        slot_id = self.free_slot_id
        self.slots[slot_id].current_wafer = wafer
        self._occupied_slot_ids.append(slot_id)
        wafer.ready_for_pickup_at_s = None

    def release_wafer(self) -> Wafer:
        """按入腔顺序取出一片，保留另一个槽位的原片和就绪时刻。"""
        _require(self.can_release_wafer(), "锁腔为空或取片侧气压未就绪")
        slot = self.slots[self._occupied_slot_ids.popleft()]
        wafer = slot.current_wafer
        wafer.ready_for_pickup_at_s = None
        slot.current_wafer = None
        return wafer

    def can_pump_down(self) -> bool:
        """仅稳定大气态允许启动抽真空。"""
        return self.is_atmospheric

    def can_vent(self) -> bool:
        """仅稳定真空态允许启动恢复大气。"""
        return self.is_vacuum

    def start_pump_down(self) -> None:
        """从大气压开始抽真空。"""
        _require(self.can_pump_down(), "锁腔须处于稳定大气态才可抽真空")
        self._start_pressure_change(LLState.PUMPING_DOWN)

    def start_vent(self) -> None:
        """从真空开始恢复大气压。"""
        _require(self.can_vent(), "锁腔须处于稳定真空态才可恢复大气")
        self._start_pressure_change(LLState.VENTING)

    def _start_pressure_change(self, state: LLState) -> None:
        """允许留片切压。离开稳定压力时清空留片的就绪时刻。"""
        duration_s = self.pump_down_s if state is LLState.PUMPING_DOWN else self.vent_s
        self._transition_to(state, duration_s, on_complete=self._complete_pressure_change)
        for slot in self.slots.values():
            if slot.current_wafer is not None:
                slot.current_wafer.ready_for_pickup_at_s = None

    def _complete_pressure_change(self) -> None:
        """切压到期后更新压力，并记录腔内晶圆就绪时刻。"""
        previous_state = self.state
        target = LLState.VACUUM if previous_state is LLState.PUMPING_DOWN else LLState.ATMOSPHERIC
        self._transition_to(target)
        if self.can_release_wafer():
            for slot in self.slots.values():
                if slot.current_wafer is not None:
                    slot.current_wafer.ready_for_pickup_at_s = self.env.now
        if self._on_completed is not None:
            self._on_completed(self, previous_state)

    def get_snapshot(self) -> dict:
        """同时保留物理槽位顺序与实际出片顺序。"""
        return dict(super().get_snapshot(),
                    direction=self.direction, capacity=self.capacity, wafer_count=self.wafer_count,
                    slots={key: slot.get_snapshot() for key, slot in self.slots.items()},
                    occupied_slot_ids=list(self._occupied_slot_ids),
                    current_slot_id=self.current_slot_id, free_slot_id=self.free_slot_id,
                    current_wafer_id=self.current_wafer.wafer_id if self.current_wafer else None)
