"""双向传输缓冲站，进片槽和退片槽独立占用、独立计时。"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from enum import StrEnum
from math import isfinite

import simpy

from ..wafer import Wafer
from .base import BaseDevice, _require


class BufferSlotState(StrEnum):
    """缓冲完成后仍需等待取片，槽位在取片结束时才释放。"""

    EMPTY = "EMPTY"
    BUFFERING = "BUFFERING"
    READY_FOR_PICKUP = "READY_FOR_PICKUP"
    FAULT = "FAULT"


class BufferSlot(BaseDevice[BufferSlotState]):
    """一个方向上的单片缓冲槽。"""

    def __init__(self, env: simpy.Environment, device_id: str, buffer_duration_s: float, *,
                 on_completed: Callable[[BufferSlot, BufferSlotState], None] | None = None) -> None:
        """从空槽开始，缓冲时间按方向配置。"""
        _require(type(buffer_duration_s) in (int, float) and isfinite(buffer_duration_s)
                 and buffer_duration_s > 0, "缓冲时间须为正的有限秒数")
        super().__init__(env, device_id, BufferSlotState.EMPTY)
        self.buffer_duration_s = buffer_duration_s
        self.current_wafer: Wafer | None = None
        self._on_completed = on_completed

    def can_accept_wafer(self) -> bool:
        """只有空槽可以接片。"""
        return self.state is BufferSlotState.EMPTY

    def can_release_wafer(self) -> bool:
        """缓冲完成后允许取片。"""
        return self.state is BufferSlotState.READY_FOR_PICKUP

    def start_buffering(self, wafer: Wafer) -> None:
        """放片完成时占槽并启动缓冲计时。"""
        _require(isinstance(wafer, Wafer), "缓冲槽接片需要有效晶圆")
        _require(self.can_accept_wafer(), "缓冲槽已占用")
        self._transition_to(BufferSlotState.BUFFERING, self.buffer_duration_s,
                            on_complete=self._complete_buffering)
        self.current_wafer = wafer

    def _complete_buffering(self) -> None:
        """到期后标记晶圆可取，仍保留槽位占用。"""
        self.current_wafer.ready_for_pickup_at_s = self.env.now
        self._transition_to(BufferSlotState.READY_FOR_PICKUP)
        if self._on_completed is not None:
            self._on_completed(self, BufferSlotState.BUFFERING)

    def release_wafer(self) -> Wafer:
        """取片完成后腾空缓冲槽，返回原晶圆。"""
        _require(self.can_release_wafer(), "缓冲槽为空或缓冲未完成")
        wafer = self.current_wafer
        wafer.ready_for_pickup_at_s = None
        self.current_wafer = None
        self._transition_to(BufferSlotState.EMPTY)
        return wafer

    def get_snapshot(self) -> dict:
        """返回缓冲状态、计时和槽内晶圆编号。"""
        return dict(super().get_snapshot(),
                    current_wafer_id=self.current_wafer.wafer_id if self.current_wafer else None)


class TBS:
    """按方向组合缓冲槽，站点本身没有额外的排他约束。"""

    def __init__(self, env: simpy.Environment, device_id: str, slot_durations_s: Mapping[str, float],
                 *, on_completed: Callable[[BufferSlot, BufferSlotState], None] | None = None) -> None:
        """用站点编号和 IN、OUT 方向标识两个可独立寻址的端口。"""
        self.device_id = device_id
        self.slots = {
            direction: BufferSlot(env, f"{device_id}.{direction}", duration_s,
                                  on_completed=on_completed)
            for direction, duration_s in slot_durations_s.items()
        }
