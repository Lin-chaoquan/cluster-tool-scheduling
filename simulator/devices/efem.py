"""大气侧传输模块。SimPy 驱动运输、放片和退片，交接由组合仿真器处理。"""
from __future__ import annotations

import json
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Self

import simpy

from ..timing import add_seconds
from ..wafer import Wafer
from .base import BaseDevice, _require
from .foup import FOUP
from .ll import LL


class EFEMState(StrEnum):
    """进片分运输和放片两段，退片只有一个连续阶段。"""

    IDLE = "IDLE"
    TRANSPORTING = "TRANSPORTING"
    PLACING = "PLACING"
    UNLOADING = "UNLOADING"
    FAULT = "FAULT"


class EFEM(BaseDevice[EFEMState]):
    """一次传送一片。检查气压和槽位，预约与物理交接由组合仿真器完成。"""

    VERSION = "1.0"
    transport_duration_s = 12
    placement_duration_s = 3
    load_duration_s = transport_duration_s + placement_duration_s
    unload_duration_s = 5

    def __init__(self, env: simpy.Environment, device_id: str, foup: FOUP,
                 load_lock: LL, unload_lock: LL, *,
                 on_placement: Callable[[], None] | None = None,
                 on_transfer: Callable[[Wafer], None] | None = None) -> None:
        """绑定共享时钟、进退片锁腔和交接回调，不在设备内推进时间。"""
        _require(load_lock.device_id != unload_lock.device_id, "进片与退片须使用不同锁腔")
        _require(load_lock.direction == "IN" and unload_lock.direction == "OUT", "进退片锁腔方向与 EFEM 不符")
        _require(all(device.env is env for device in (foup, load_lock, unload_lock)),
                 "EFEM、FOUP 和锁腔须共用同一仿真时钟")
        super().__init__(env, device_id, EFEMState.IDLE)
        self.foup = foup
        self.load_lock = load_lock
        self.unload_lock = unload_lock
        self.current_wafer: Wafer | None = None
        # 使用晶圆位置的公开端点名。初始没有到达记录，端点变化不引入额外动作。
        self.last_reached_port_id: str | None = None
        self.target_port_id: str | None = None
        self.fault_started_at_s: float | None = None
        self._on_placement = on_placement
        self._on_transfer = on_transfer
        self._transfer_ends_at_s: float | None = None  # 整次交接时刻，含放片
        self._paused_remaining_s = 0.0

    @classmethod
    def from_json(cls, env: simpy.Environment, path: str | Path, foup: FOUP,
                  load_lock: LL, unload_lock: LL, **callbacks) -> Self:
        """读取设备配置文件，返回已校验连接和工时的 EFEM。"""
        config = json.loads(Path(path).read_text(encoding="utf-8-sig"))["EFEM"]
        return cls.from_config(env, config, foup, load_lock, unload_lock, **callbacks)

    @classmethod
    def from_config(cls, env: simpy.Environment, config: dict, foup: FOUP,
                    load_lock: LL, unload_lock: LL, *,
                    on_placement: Callable[[], None] | None = None,
                    on_transfer: Callable[[Wafer], None] | None = None) -> Self:
        """复用已读取的配置，核对任务规定的动作时长和锁腔方向。"""
        initial = config["initial"]
        expected_durations_s = {
            "load_time": cls.load_duration_s,
            "transport_time": cls.transport_duration_s,
            "placement_time": cls.placement_duration_s,
            "unload_time": cls.unload_duration_s,
        }
        _require(config["version"] == cls.VERSION and config["timing_s"] == expected_durations_s,
                 "EFEM 版本或工时不匹配")
        _require(initial["start_time"] == env.now, "EFEM 初始时刻与仿真时钟不一致")
        connections = {"foup": foup, "load_device": load_lock, "unload_device": unload_lock}
        for name, device in connections.items():
            _require(initial[name] == device.device_id, f"{name} 设备编号不匹配")
        return cls(env, initial["device_id"], foup, load_lock, unload_lock,
                   on_placement=on_placement, on_transfer=on_transfer)

    @property
    def is_faulted(self) -> bool:
        """故障时保留被暂停的工作阶段。"""
        return self.fault_started_at_s is not None

    def can_load(self) -> bool:
        """进片须等进片锁腔完成回气且有空槽，运输也不能提前启动。"""
        return self.state is EFEMState.IDLE and not self.is_faulted and self.load_lock.can_accept_wafer()

    def can_unload(self) -> bool:
        """退片须等退片锁腔完成回气，且槽中有可取的晶圆。"""
        return self.state is EFEMState.IDLE and not self.is_faulted and self.unload_lock.can_release_wafer()

    @property
    def remaining_time_s(self) -> float:
        """到整次传输完成的剩余秒数，故障期间冻结。"""
        if self._transfer_ends_at_s is None:
            return self._paused_remaining_s
        return max(0.0, add_seconds(self._transfer_ends_at_s, -self.env.now))

    def start_load(self, wafer_id: str) -> None:
        """从 FOUP 实际库存接管待进片，运输结束后自动进入放片阶段。"""
        _require(self.can_load(), f"EFEM 无法进片或 {self.load_lock.device_id} 尚未准备好")
        wafer = self.foup.resident_wafers.get(wafer_id)
        _require(wafer is not None and self.foup.is_waiting(wafer_id)
                 and wafer.release_at_s <= self.env.now, "晶圆不在盒内或尚不可进片")
        self.current_wafer = wafer
        self.last_reached_port_id = "FOUP"
        self.target_port_id = self.load_lock.device_id
        self._schedule_transfer(EFEMState.TRANSPORTING, self.load_duration_s)

    def start_unload(self) -> None:
        """直接接管退片锁腔队首晶圆，同刻由交接模块释放该槽位。"""
        _require(self.can_unload(), f"EFEM 无法退片或 {self.unload_lock.device_id} 未恢复大气压、槽内无片")
        self.current_wafer = self.unload_lock.current_wafer
        self.last_reached_port_id = self.unload_lock.device_id
        self.target_port_id = "ISOLATED" if self.current_wafer.damage_reason else "FOUP"
        self._schedule_transfer(EFEMState.UNLOADING, self.unload_duration_s)

    def _schedule_transfer(self, state: EFEMState, remaining_s: float) -> None:
        """按整次传输的剩余工时安排当前阶段，恢复时从中断阶段继续。"""
        self._transfer_ends_at_s = add_seconds(self.env.now, remaining_s)
        if state is EFEMState.TRANSPORTING:
            transport_remaining_s = max(0.0, add_seconds(remaining_s, -self.placement_duration_s))
            self._transition_to(state, transport_remaining_s, on_complete=self._start_placement)
        else:
            self._transition_to(state, remaining_s, on_complete=self._complete_transfer)

    def _start_placement(self) -> None:
        """依照总交接时刻计算放片耗时，避免小数时刻分段相加导致提前或延迟。"""
        self.last_reached_port_id = self.target_port_id
        self._transition_to(EFEMState.PLACING, self.remaining_time_s, on_complete=self._complete_transfer)
        if self._on_placement is not None:
            self._on_placement()

    def _complete_transfer(self) -> None:
        """动作完成后归还原晶圆引用，组合仿真器据此更新实际位置和库存。"""
        wafer = self.current_wafer
        _require(wafer is not None, "EFEM 交接时缺少晶圆")
        self.last_reached_port_id = self.target_port_id
        self.target_port_id = None
        self.current_wafer = None
        self._transfer_ends_at_s = None
        self._transition_to(EFEMState.IDLE)
        if self._on_transfer is not None:
            self._on_transfer(wafer)

    def set_fault(self, fault: bool) -> None:
        """暂停或恢复当前阶段。重复通知保留原计时起点，过期事件由基类丢弃。"""
        _require(type(fault) is bool, "故障标志须为布尔值")
        if fault == self.is_faulted:
            return
        self.fault_started_at_s = self.env.now if fault else None
        if self.state is EFEMState.IDLE:
            return
        if fault:
            self._paused_remaining_s = self.remaining_time_s
            self._transfer_ends_at_s = None
            self._transition_to(self.state)
        else:
            self._schedule_transfer(self.state, self._paused_remaining_s)
            self._paused_remaining_s = 0.0

    def get_snapshot(self) -> dict:
        """返回连接、传输阶段、当前晶圆编号、故障和计时信息。"""
        return dict(super().get_snapshot(), foup_id=self.foup.device_id,
                    load_lock_id=self.load_lock.device_id, unload_lock_id=self.unload_lock.device_id,
                    last_reached_port_id=self.last_reached_port_id, target_port_id=self.target_port_id,
                    current_wafer_id=self.current_wafer.wafer_id if self.current_wafer else None,
                    load_duration_s=self.load_duration_s, unload_duration_s=self.unload_duration_s,
                    is_faulted=self.is_faulted, fault_started_at_s=self.fault_started_at_s,
                    can_load=self.can_load(), can_unload=self.can_unload())
