"""晶圆盒的装卸、库存和批次分类。"""
from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Self

import simpy

from ..config import get_foup_wafer_ids, validate_wafer_id
from ..wafer import Wafer
from .base import BaseDevice, _require


class FOUPState(StrEnum):
    """当前装卸动作。是否空盒、是否故障分别由库存和故障标志给出。"""

    IDLE = "IDLE"
    PICKING = "PICKING"
    RETURNING = "RETURNING"
    RETURNING_FOR_REENTRY = "RETURNING_FOR_REENTRY"
    DISPOSING = "DISPOSING"
    FAULT = "FAULT"


class FOUP(BaseDevice[FOUPState]):
    """一次装卸一片，交接完成时更新库存。耗时由 EFEM 计量。

    判损立即改变批次分类，物理库存仅在晶圆实际出入盒时改变。
    """

    VERSION = "1.2"

    def __init__(self, env: simpy.Environment, device_id: str, capacity: int,
                 wafers: Mapping[str, Wafer]) -> None:
        """记录批次编号。只为实际库存和当前装卸操作保存晶圆引用。"""
        _require(type(capacity) is int and capacity > 0 and len(wafers) <= capacity,
                 "容量须为正整数且能容纳全部初始晶圆")
        for index, (wafer_id, wafer) in enumerate(wafers.items()):
            validate_wafer_id(wafer_id, f"batch[{index}]")
            _require(isinstance(wafer, Wafer) and wafer.wafer_id == wafer_id,
                     f"batch[{index}] 批次中的晶圆编号与实例不一致")
        super().__init__(env, device_id, FOUPState.IDLE)
        self.capacity = capacity
        self._batch_wafer_ids = tuple(wafers)
        self._resident_wafers = dict(wafers)
        self.fault_started_at_s: float | None = None
        self._current_wafer: Wafer | None = None
        self._waiting_wafer_ids = set(wafers)  # 含尚未释放的晶圆
        self._finished_wafer_ids: set[str] = set()
        self._damaged_wafer_ids: set[str] = set()
        self._disposed_wafer_ids: set[str] = set()  # 已送往隔离区的损坏片

    @classmethod
    def from_json(cls, env: simpy.Environment, path: str | Path, wafers: Mapping[str, Wafer]) -> Self:
        """按设备配置中的清单顺序绑定晶圆，启动时刻须与共享时钟一致。"""
        devices = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        wafer_ids = get_foup_wafer_ids(devices)
        config = devices["FOUP"]
        initial = config["initial"]
        _require(config["version"] == cls.VERSION, "FOUP 版本不匹配")
        _require(initial["start_time"] == env.now, "FOUP 初始时刻与仿真时钟不一致")
        _require(len(wafer_ids) == len(wafers) and set(wafer_ids) == wafers.keys(),
                 "FOUP.initial.wafer_ids 晶圆清单与实例不一致")
        return cls(env, initial["device_id"], initial["capacity"],
                   {wafer_id: wafers[wafer_id] for wafer_id in wafer_ids})

    @property
    def is_faulted(self) -> bool:
        """故障状态独立于装卸动作和库存。"""
        return self.fault_started_at_s is not None

    @property
    def current_wafer(self) -> Wafer | None:
        """正在装卸的晶圆。故障暂停时保留原操作和晶圆。"""
        return self._current_wafer

    @property
    def resident_wafers(self) -> Mapping[str, Wafer]:
        """盒内实物的只读映射，随取片、回盒和清退实时变化。"""
        return MappingProxyType(self._resident_wafers)

    @property
    def total_count(self) -> int:
        """批次的初始晶圆总数。"""
        return len(self._batch_wafer_ids)

    @property
    def waiting_count(self) -> int:
        """待进片总数，含未释放的初投片和已实际返盒的重投片。"""
        return len(self._waiting_wafer_ids)

    @property
    def reentry_wafer_ids(self) -> tuple[str, ...]:
        """按实际入盒顺序列出仍在等待重投的晶圆，每片最多出现一次。"""
        return tuple(key for key, wafer in self._resident_wafers.items()
                     if self.is_waiting(key) and wafer.reentry_count > 0)

    def is_waiting(self, wafer_id: str) -> bool:
        """判断晶圆是否仍待进片，释放时刻另行检查。"""
        return wafer_id in self._waiting_wafer_ids

    @property
    def finished_count(self) -> int:
        """正常回盒的成品数。"""
        return len(self._finished_wafer_ids)

    @property
    def damaged_count(self) -> int:
        """累计判损片数，包括已清退的晶圆。"""
        return len(self._damaged_wafer_ids)

    @property
    def disposed_count(self) -> int:
        """已移出正常库存或经退片路径送至隔离区的损坏片数。"""
        return len(self._disposed_wafer_ids)

    @property
    def wip_count(self) -> int:
        """已取出、尚未回盒且未判损的晶圆数，包括退片途中的晶圆。"""
        return self.total_count - self.waiting_count - self.finished_count - self.damaged_count

    @property
    def resident_count(self) -> int:
        """盒内实际片数，包括成品和未移出的损坏片。"""
        return len(self._resident_wafers)

    @property
    def is_empty(self) -> bool:
        """盒内是否已无晶圆。"""
        return not self._resident_wafers

    @property
    def all_successful(self) -> bool:
        """非空批次的全部晶圆是否已正常回盒。"""
        return self.total_count > 0 and self.finished_count == self.total_count

    @property
    def all_classified(self) -> bool:
        """非空批次的每片晶圆是否都已正常回盒或判损。"""
        return self.total_count > 0 and self.finished_count + self.damaged_count == self.total_count

    def batch_ended(self, *, equipment_clear: bool) -> bool:
        """批次结束还要求所有损坏片均已清退、装卸结束、外部设备清场。"""
        return (self.all_classified and self.disposed_count == self.damaged_count
                and self.state is FOUPState.IDLE and equipment_clear
                and self._resident_wafers.keys() == self._finished_wafer_ids)

    def _start_operation(self, wafer: Wafer, operation: FOUPState) -> None:
        """登记装卸动作，暂不改变物理库存。"""
        _require(not self.is_faulted and self.state is FOUPState.IDLE, "晶圆盒故障或正在装卸")
        _require(isinstance(wafer, Wafer) and wafer.wafer_id in self._batch_wafer_ids, "晶圆不在本批次中")
        wafer_id = wafer.wafer_id
        if operation is FOUPState.PICKING:
            _require(self.is_waiting(wafer_id), "仅可取出待取的正常晶圆")
        else:
            _require(wafer_id not in self._resident_wafers and wafer_id not in self._disposed_wafer_ids,
                     "晶圆已在盒内或已清退")
            _require((operation is FOUPState.DISPOSING) == (wafer_id in self._damaged_wafer_ids),
                     "正常回盒与损坏片清退不能混用")
            _require((operation is FOUPState.RETURNING_FOR_REENTRY) == wafer.return_required,
                     "加工中断片须办理故障回盒")
            if operation is FOUPState.RETURNING_FOR_REENTRY:
                _require(wafer.damage_reason is None and not wafer.is_returned,
                         "已判损或已完成的晶圆不能重投")
            elif operation is FOUPState.RETURNING:
                _require(wafer.interrupted_stage is None, "重投片尚未完成中断工序")
        self._current_wafer = wafer
        self._transition_to(operation)

    def start_pick(self, wafer_id: str) -> None:
        """登记取片，晶圆仍在盒内。"""
        _require(wafer_id in self._resident_wafers, "晶圆不在盒内")
        self._start_operation(self._resident_wafers[wafer_id], FOUPState.PICKING)

    def start_return(self, wafer: Wafer) -> None:
        """登记正常回盒，工艺完成由组合仿真器核实。"""
        self._start_operation(wafer, FOUPState.RETURNING)

    def start_fault_return(self, wafer: Wafer) -> None:
        """登记加工中断片回盒。退片运输途中仍计入在制片。"""
        self._start_operation(wafer, FOUPState.RETURNING_FOR_REENTRY)

    def start_disposal(self, wafer: Wafer) -> None:
        """为盒外已判损晶圆预约退片通道。"""
        self._start_operation(wafer, FOUPState.DISPOSING)

    def _finish_operation(self, wafer: Wafer, operation: FOUPState) -> None:
        """核实装卸动作和晶圆后一次性更新库存、分类和状态。"""
        _require(not self.is_faulted and self.state is operation and self.current_wafer is wafer,
                 "装卸动作不匹配或暂停中")
        wafer_id = wafer.wafer_id
        if operation is FOUPState.PICKING:
            del self._resident_wafers[wafer_id]
            self._waiting_wafer_ids.remove(wafer_id)
        elif operation is FOUPState.DISPOSING:
            self._disposed_wafer_ids.add(wafer_id)
        elif operation is FOUPState.RETURNING_FOR_REENTRY:
            wafer.finish_fault_return(self.env.now)
            self._resident_wafers[wafer_id] = wafer
            self._waiting_wafer_ids.add(wafer_id)
        else:
            self._resident_wafers[wafer_id] = wafer
            self._finished_wafer_ids.add(wafer_id)
        self._current_wafer = None
        self._transition_to(FOUPState.IDLE)

    def finish_pick(self, wafer_id: str) -> None:
        """晶圆已离盒，从库存和待取集合中移除。"""
        _require(wafer_id in self._resident_wafers, "晶圆不在盒内")
        self._finish_operation(self._resident_wafers[wafer_id], FOUPState.PICKING)

    def finish_return(self, wafer: Wafer) -> None:
        """正常回盒完成，将该片计入库存和成品。"""
        self._finish_operation(wafer, FOUPState.RETURNING)

    def finish_fault_return(self, wafer: Wafer) -> None:
        """实际到盒才恢复进片资格，保留中断工序和剩余工时供下次加工使用。"""
        self._finish_operation(wafer, FOUPState.RETURNING_FOR_REENTRY)

    def finish_disposal(self, wafer: Wafer) -> None:
        """确认损坏片已送至隔离区，保持正常库存与良品数不变。"""
        self._finish_operation(wafer, FOUPState.DISPOSING)

    def mark_damaged(self, wafer_id: str) -> None:
        """记录判损并取消该片正在进行的装卸，保留实际库存。"""
        _require(wafer_id in self._batch_wafer_ids and wafer_id not in self._finished_wafer_ids
                 and wafer_id not in self._damaged_wafer_ids, "未知晶圆或已有最终分类")
        self._waiting_wafer_ids.discard(wafer_id)
        self._damaged_wafer_ids.add(wafer_id)
        if self.current_wafer is not None and self.current_wafer.wafer_id == wafer_id:
            self._current_wafer = None
            self._transition_to(FOUPState.IDLE)

    def confirm_removal(self, wafer_id: str) -> None:
        """确认盒内损坏片已移出，扣减库存并保留判损记录。"""
        _require(wafer_id in self._damaged_wafer_ids and wafer_id in self._resident_wafers,
                 "仅能移出盒内损坏晶圆")
        del self._resident_wafers[wafer_id]
        self._disposed_wafer_ids.add(wafer_id)

    def set_fault(self, fault: bool) -> None:
        """暂停或恢复当前装卸操作，重复通知不影响库存。"""
        _require(type(fault) is bool, "故障标志须为布尔值")
        if fault != self.is_faulted:
            self.fault_started_at_s = self.env.now if fault else None

    def get_snapshot(self) -> dict:
        """返回库存、分类和计时快照，晶圆仅用编号表示。"""
        return dict(super().get_snapshot(), capacity=self.capacity, wafer_ids=list(self._batch_wafer_ids),
                    resident_wafer_ids=list(self._resident_wafers),
                    reentry_wafer_ids=list(self.reentry_wafer_ids),
                    current_wafer_id=self.current_wafer.wafer_id if self.current_wafer else None,
                    is_empty=self.is_empty,
                    is_faulted=self.is_faulted, fault_started_at_s=self.fault_started_at_s,
                    total_count=self.total_count,
                    waiting_count=self.waiting_count, wip_count=self.wip_count,
                    finished_count=self.finished_count, damaged_count=self.damaged_count,
                    disposed_count=self.disposed_count, resident_count=self.resident_count)
