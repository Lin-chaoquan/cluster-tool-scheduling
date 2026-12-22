"""任务一设备模型。由离散事件引擎传入当前仿真时刻 now，时刻和时长均以秒计。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from math import inf, isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Generic, Mapping, Protocol, Self, Sequence, TypeVar

WaferType = TypeVar("WaferType")  # 晶圆盒和大气侧传输设备共用的晶圆实例类型


def _require(condition, message: str = "当前状态不允许此动作") -> None:
    """输入为动作条件 condition 和错误提示 message。条件满足时返回 None，否则抛出 ValueError。"""
    if not condition:
        raise ValueError(message)


def _validate_time(now: float, last_event_time: float = 0) -> float:
    """输入为待检查时刻 now 和上次事件时刻 last_event_time，返回校验后的浮点秒数。

    允许同刻交接，拒绝非有限时刻和时间倒退。初始化时以零秒为下限。
    """
    if not isfinite(now) or now < last_event_time:
        raise ValueError("仿真时间须非负、有限且不能早于上次事件")
    return float(now)


class FOUPState(Enum):
    """晶圆盒的五位独热编码，每个状态只有对应位置为 1。"""

    NORMAL = (1, 0, 0, 0, 0)  # 空闲且盒内有片
    EMPTY = (0, 1, 0, 0, 0)  # 空闲且盒内无片
    PICKING = (0, 0, 1, 0, 0)  # 正在取片出盒
    RETURNING = (0, 0, 0, 1, 0)  # 正在退片回盒
    FAULT = (0, 0, 0, 0, 1)  # 故障，当前操作暂停


class FOUP(Generic[WaferType]):
    """单批次晶圆盒，每次只能装卸一片，交接完成时更新库存。

    组合仿真在进片开始时立即确认离盒，在退片结束时确认回盒。
    单独使用本模型时，故障后的事件重排和损坏片的移除由调用方负责。
    """

    VERSION = "1.2"  # 晶圆盒配置的兼容版本

    def __init__(self, device_id: str, capacity: int, wafers: Mapping[str, WaferType],
                 *, start_time: float = 0) -> None:
        """输入为设备编号 device_id、容量 capacity、编号到晶圆的映射 wafers 和起始时刻 start_time。

        初始化后所有晶圆都在盒内待取，返回 None。
        """
        if not isinstance(device_id, str) or not device_id.strip():
            raise ValueError("设备编号不能为空")
        if type(capacity) is not int or capacity <= 0 or len(wafers) > capacity:
            raise ValueError("容量须为正整数且能容纳全部初始晶圆")
        if any(not isinstance(wafer_id, str) or not wafer_id.strip() or wafer is None
               for wafer_id, wafer in wafers.items()):
            raise ValueError("需要有效晶圆编号和实例")
        if len({id(wafer) for wafer in wafers.values()}) != len(wafers):
            raise ValueError("同一晶圆实例不能重复关联")

        self.device_id = device_id  # 晶圆盒编号
        self.capacity = capacity  # 可同时容纳的最大晶圆数
        # 固定批次清单，离盒后仍能按编号找到同一晶圆实例。
        self.wafers = MappingProxyType(dict(wafers))
        self._waiting_wafer_ids = set(wafers)  # 待取片，含尚未释放的晶圆
        self._finished_wafer_ids: set[str] = set()  # 正常完成且已回盒
        self._damaged_wafer_ids: set[str] = set()  # 判损后即记录，移出后保留
        self._wafer_ids_in_foup = set(wafers)  # 物理库存，含回盒成品和未移出的损坏片

        self._current_operation: FOUPState | None = None  # 取片、回片或无操作
        self._active_wafer_id: str | None = None  # 本次装卸涉及的晶圆编号
        self._has_fault = False  # 故障期间保留暂停的操作和晶圆编号
        self._state_start_time = _validate_time(start_time)  # 当前状态的计时起点
        self._last_event_time = self._state_start_time  # 最近一次事件的时刻

    @classmethod
    def from_json(cls, path: str | Path, wafers: Mapping[str, WaferType]) -> Self:
        """输入为配置路径 path 和晶圆映射 wafers，返回按配置清单顺序绑定晶圆的 FOUP 实例。"""
        foup_config = json.loads(Path(path).read_text(encoding="utf-8"))["FOUP"]
        # 配置文件将枚举的独热元组存为列表。
        expected_states = {state.name: list(state.value) for state in FOUPState}
        if foup_config["version"] != cls.VERSION or foup_config["states"] != expected_states:
            raise ValueError("FOUP 版本或状态编码不匹配")

        initial_config = foup_config["initial"]  # 取出清单后，其余字段直接传给构造函数
        wafer_ids = initial_config.pop("wafer_ids")  # 配置中的晶圆顺序
        if len(wafer_ids) != len(wafers) or set(wafer_ids) != wafers.keys():
            raise ValueError("晶圆清单与实例不一致")
        ordered_wafers = {wafer_id: wafers[wafer_id] for wafer_id in wafer_ids}
        return cls(wafers=ordered_wafers, **initial_config)

    @property
    def state(self) -> tuple[int, ...]:
        """无需输入，返回五位独热编码。故障优先，其次为装卸动作，空闲时按库存区分有片和空盒。"""
        if self._has_fault:
            return FOUPState.FAULT.value
        if self._current_operation:
            return self._current_operation.value
        return (FOUPState.NORMAL if self._wafer_ids_in_foup else FOUPState.EMPTY).value

    @property
    def active_wafer(self) -> WaferType | None:
        """无需输入，返回正在装卸或暂停装卸的晶圆实例，无操作时返回 None。"""
        return None if self._active_wafer_id is None else self.wafers[self._active_wafer_id]

    @property
    def state_start_time(self) -> float:
        """无需输入，返回本次进入当前晶圆盒状态的时刻。"""
        return self._state_start_time

    def state_duration(self, now: float) -> float:
        """输入为查询时刻 now，返回当前晶圆盒状态已持续的秒数。"""
        return _validate_time(now, self._last_event_time) - self._state_start_time

    @property
    def total_count(self) -> int:
        """无需输入，返回本批次的初始晶圆总数，包括已离盒的晶圆。"""
        return len(self.wafers)

    @property
    def waiting_count(self) -> int:
        """无需输入，返回尚未取出且未判损的片数，包括未到释放时刻的晶圆。"""
        return len(self._waiting_wafer_ids)

    @property
    def finished_count(self) -> int:
        """无需输入，返回已完成加工并正常回盒的片数。"""
        return len(self._finished_wafer_ids)

    @property
    def damaged_count(self) -> int:
        """无需输入，返回累计判损片数，包括已移出的损坏片。"""
        return len(self._damaged_wafer_ids)

    @property
    def wip_count(self) -> int:
        """无需输入，返回已取出、尚未回盒且未判损的片数，包括退片途中的晶圆。"""
        return self.total_count - self.waiting_count - self.finished_count - self.damaged_count

    @property
    def resident_count(self) -> int:
        """无需输入，返回盒内实际片数，包括成品和未移出的损坏片。"""
        return len(self._wafer_ids_in_foup)

    @property
    def all_successful(self) -> bool:
        """无需输入，返回批次是否非空且所有晶圆均已正常回盒。"""
        return self.total_count > 0 and self.finished_count == self.total_count

    @property
    def all_classified(self) -> bool:
        """无需输入，返回批次是否非空且每片都已正常回盒或判损。"""
        return self.total_count > 0 and self.finished_count + self.damaged_count == self.total_count

    def batch_ended(self, *, equipment_clear: bool) -> bool:
        """输入为外部设备已清场标志 equipment_clear，返回批次是否结束。

        结束还要求全部晶圆已分类、没有装卸操作、盒内仅剩全部正常成品。
        """
        return (self.all_classified and self._current_operation is None
                and self._wafer_ids_in_foup == self._finished_wafer_ids and equipment_clear)

    def _record_event_time(self, previous_state: tuple[int, ...], now: float) -> None:
        """输入为事件前状态 previous_state 和事件时刻 now，仅在状态变化时重置计时，返回 None。"""
        self._last_event_time = now
        if previous_state != self.state:
            self._state_start_time = now

    def _start_operation(self, wafer_id: str, now: float, operation: FOUPState) -> None:
        """输入为晶圆编号 wafer_id、开始时刻 now 和装卸动作 operation，登记动作并返回 None。

        此时库存不变，实际交接由对应的 finish 方法确认。
        """
        now = _validate_time(now, self._last_event_time)
        if self._has_fault or self._current_operation:
            raise ValueError("晶圆盒故障或正在装卸")
        if wafer_id not in self.wafers:
            raise ValueError("晶圆不在本批次中")
        if operation is FOUPState.PICKING:
            if wafer_id not in self._waiting_wafer_ids:
                raise ValueError("仅可取出待取的正常晶圆")
        # 批次大小不超过容量，属于本批且在盒外的晶圆必有空位可回。
        elif wafer_id in self._wafer_ids_in_foup or wafer_id in self._damaged_wafer_ids:
            raise ValueError("晶圆已在盒内或已判损")

        previous_state = self.state  # 修改装卸动作前的状态编码
        self._current_operation = operation
        self._active_wafer_id = wafer_id
        self._record_event_time(previous_state, now)

    def start_pick(self, wid: str, now: float) -> None:
        """输入为晶圆编号 wid 和开始时刻 now，登记取片并返回 None，晶圆仍在盒内。"""
        self._start_operation(wid, now, FOUPState.PICKING)

    def start_return(self, wid: str, now: float) -> None:
        """输入为已完工晶圆编号 wid 和开始时刻 now，登记回盒并返回 None。工艺完成由引擎核实。"""
        self._start_operation(wid, now, FOUPState.RETURNING)

    def _finish_operation(self, wafer_id: str, now: float, operation: FOUPState) -> None:
        """输入为晶圆编号 wafer_id、交接时刻 now 和装卸动作 operation，更新库存及分类并返回 None。"""
        now = _validate_time(now, self._last_event_time)
        if (self._has_fault or self._current_operation is not operation
                or self._active_wafer_id != wafer_id):
            raise ValueError("装卸动作不匹配或暂停中")

        previous_state = self.state  # 交接前的装卸状态
        if operation is FOUPState.PICKING:
            self._wafer_ids_in_foup.remove(wafer_id)
            self._waiting_wafer_ids.remove(wafer_id)
        else:
            self._wafer_ids_in_foup.add(wafer_id)
            self._finished_wafer_ids.add(wafer_id)
        self._active_wafer_id = None
        self._current_operation = None
        self._record_event_time(previous_state, now)

    def finish_pick(self, wid: str, now: float) -> None:
        """输入为晶圆编号 wid 和离盒时刻 now，从库存和待取集合中移除该片，返回 None。"""
        self._finish_operation(wid, now, FOUPState.PICKING)

    def finish_return(self, wid: str, now: float) -> None:
        """输入为晶圆编号 wid 和回盒时刻 now，将该片计入库存和成品，返回 None。"""
        self._finish_operation(wid, now, FOUPState.RETURNING)

    def mark_damaged(self, wid: str, now: float) -> None:
        """输入为晶圆编号 wid 和判损时刻 now，记录判损并取消该片的装卸，返回 None。

        判损保留物理库存，实际移出后由调用方另行确认。
        """
        now = _validate_time(now, self._last_event_time)
        if (wid not in self.wafers or wid in self._finished_wafer_ids
                or wid in self._damaged_wafer_ids):
            raise ValueError("未知晶圆或已有最终分类")
        previous_state = self.state  # 取消装卸可能使晶圆盒回到空闲态
        self._waiting_wafer_ids.discard(wid)
        self._damaged_wafer_ids.add(wid)
        if self._active_wafer_id == wid:
            self._active_wafer_id = None
            self._current_operation = None
        self._record_event_time(previous_state, now)

    def confirm_removal(self, wid: str, now: float) -> None:
        """输入为损坏片编号 wid 和移出时刻 now，扣减物理库存并保留判损记录，返回 None。"""
        now = _validate_time(now, self._last_event_time)
        if wid not in self._damaged_wafer_ids or wid not in self._wafer_ids_in_foup:
            raise ValueError("仅能移出盒内损坏晶圆")
        previous_state = self.state  # 移走最后一片可能使晶圆盒变空
        self._wafer_ids_in_foup.remove(wid)
        self._record_event_time(previous_state, now)

    def set_fault(self, fault: bool, now: float) -> None:
        """输入为故障标志 fault 和通知时刻 now，暂停或恢复原装卸操作，返回 None。"""
        now = _validate_time(now, self._last_event_time)
        if type(fault) is not bool:
            raise ValueError("异常标志须为布尔值")
        previous_state = self.state  # 相同故障通知保留原计时起点
        self._has_fault = fault
        self._record_event_time(previous_state, now)

    def snapshot(self, now: float) -> dict:
        """输入为查询时刻 now，返回库存、分类和计时快照字典，晶圆仅用编号表示。"""
        return dict(device_id=self.device_id, capacity=self.capacity,
                    wafers=list(self.wafers), active_wafer=self._active_wafer_id,
                    total_count=self.total_count, waiting_count=self.waiting_count,
                    wip_count=self.wip_count, finished_count=self.finished_count,
                    damaged_count=self.damaged_count, resident_count=self.resident_count,
                    state=list(self.state), state_start_time=self.state_start_time,
                    state_duration=self.state_duration(now))


class LockPort(Protocol):
    """EFEM 通过设备编号区分锁腔，通过气压属性判断能否传片。

    引擎传入下方的 LL 实例。Protocol 按属性匹配类型，LL 无需显式继承此接口。
    """

    device_id: str  # 进片或退片锁腔的设备编号

    @property
    def is_atmospheric(self) -> bool:
        """无需输入，返回锁腔是否已稳定在大气压。"""
        ...


class EFEMState(Enum):
    """大气侧传输设备的四位独热状态编码。"""

    IDLE = (1, 0, 0, 0)  # 空闲
    LOADING = (0, 1, 0, 0)  # 进片，含运输和放片
    UNLOADING = (0, 0, 1, 0)  # 退片回盒
    FAULT = (0, 0, 0, 1)  # 故障，传输暂停


class EFEM(Generic[WaferType]):
    """大气侧传输设备，一次传送一片。资源预约和晶圆位置更新由引擎负责。"""

    VERSION = "1.0"  # EFEM 配置的兼容版本
    transport_time = 12  # 进片取片及运输耗时（秒）
    placement_time = 3  # 将晶圆放入进片锁腔的耗时（秒）
    load_time = transport_time + placement_time  # 进片总耗时（秒）
    unload_time = 5  # 从退片锁腔送回晶圆盒的总耗时（秒）

    def __init__(self, device_id: str, foup: FOUP[WaferType], load_device: LockPort,
                 unload_device: LockPort, *, start_time: float = 0) -> None:
        """输入为设备编号 device_id、晶圆盒 foup、进片锁腔 load_device、退片锁腔 unload_device
        和起始时刻 start_time。绑定设备并初始化为空闲，返回 None。
        """
        if not device_id.strip() or load_device.device_id == unload_device.device_id:
            raise ValueError("请提供有效设备编号及两个不同的锁腔")
        self.device_id = device_id  # 大气侧传输设备编号
        self.foup = foup  # 保存本批次晶圆引用的晶圆盒
        self.load_device = load_device  # 接收进片的锁腔 LL-A
        self.unload_device = unload_device  # 提供退片的锁腔 LL-B
        self._current_operation = EFEMState.IDLE  # 故障时仍保留原动作
        self._has_fault = False  # 故障期间暂停动作计时
        self._active_wafer_id: str | None = None  # 当前传输的晶圆编号
        self._remaining_at_state_start_s = 0.0  # 动作启动、暂停或恢复时尚需的秒数
        self._state_start_time = _validate_time(start_time)  # 运输转放片时沿用进片起点
        self._last_event_time = self._state_start_time  # 最近一次事件的时刻

    @classmethod
    def from_json(cls, path: str | Path, foup: FOUP[WaferType],
                  load_device: LockPort, unload_device: LockPort) -> Self:
        """输入为配置路径 path、晶圆盒 foup、进片锁腔 load_device 和退片锁腔 unload_device。

        返回已核对版本、工时、状态编码及设备连接的 EFEM 实例。
        """
        efem_config = json.loads(Path(path).read_text(encoding="utf-8"))["EFEM"]
        initial_config = efem_config["initial"]  # 初始时刻和设备连接信息
        expected_durations_s = {
            "load_time": cls.load_time,
            "transport_time": cls.transport_time,
            "placement_time": cls.placement_time,
            "unload_time": cls.unload_time,
        }
        expected_states = {state.name: list(state.value) for state in EFEMState}
        if (efem_config["version"] != cls.VERSION or efem_config["timing_s"] != expected_durations_s
                or efem_config["states"] != expected_states):
            raise ValueError("EFEM 版本、时间或编码不匹配")

        # 对照配置中的连接字段，确认实际传入的设备编号及方向。
        connections = {"foup": foup, "load_device": load_device, "unload_device": unload_device}
        for connection_name, device in connections.items():
            if initial_config[connection_name] != device.device_id:
                raise ValueError(f"{connection_name} 设备编号不匹配")
        return cls(initial_config["device_id"], foup, load_device, unload_device,
                   start_time=initial_config["start_time"])

    @property
    def state(self) -> tuple[int, ...]:
        """无需输入，返回四位独热编码，故障时显示 FAULT 并保留原动作。"""
        return (EFEMState.FAULT if self._has_fault else self._current_operation).value

    @property
    def active_wafer(self) -> WaferType | None:
        """无需输入，返回本次传输关联的原始晶圆，空闲时返回 None。"""
        return None if self._active_wafer_id is None else self.foup.wafers[self._active_wafer_id]

    @property
    def load_allowed(self) -> bool:
        """无需输入，返回 EFEM 是否空闲且进片锁腔处于大气压。引擎另查空槽和预约。"""
        return self.state == EFEMState.IDLE.value and self.load_device.is_atmospheric

    @property
    def unload_allowed(self) -> bool:
        """无需输入，返回 EFEM 是否空闲且退片锁腔处于大气压。引擎另查待退晶圆和预约。"""
        return self.state == EFEMState.IDLE.value and self.unload_device.is_atmospheric

    @property
    def state_start_time(self) -> float:
        """无需输入，返回本次进入当前状态的时刻，故障和恢复都会更新起点。"""
        return self._state_start_time

    def state_duration(self, now: float) -> float:
        """输入为查询时刻 now，返回当前状态已持续的秒数，故障期间表示本次停机时长。"""
        return _validate_time(now, self._last_event_time) - self._state_start_time

    def remaining_time(self, now: float) -> float:
        """输入为查询时刻 now，返回传输剩余秒数。故障期间保持不变，空闲或到期时为零。"""
        now = _validate_time(now, self._last_event_time)
        if self._has_fault:
            return self._remaining_at_state_start_s
        # 与引擎按同一顺序计算到期时刻，避免小数时刻相减后在交接点残留微小正值。
        completion_time = self._state_start_time + self._remaining_at_state_start_s
        return max(0.0, completion_time - now)

    def phase(self, now: float) -> str:
        """输入为查询时刻 now，返回动作阶段 IDLE、TRANSPORT、PLACE、UNLOAD 或 READY。

        故障期间保持原阶段。READY 表示计时已结束，等待调用 finish 确认交接。
        """
        remaining_s = self.remaining_time(now)  # 进片的最后 placement_time 秒用于放片
        if self._current_operation is EFEMState.IDLE:
            return "IDLE"
        if remaining_s == 0:
            return "READY"
        if self._current_operation is EFEMState.UNLOADING:
            return "UNLOAD"
        return "TRANSPORT" if remaining_s > self.placement_time else "PLACE"

    def _start_operation(self, wafer_id: str, now: float, operation: EFEMState) -> None:
        """输入为晶圆编号 wafer_id、开始时刻 now 和传输方向 operation，启动对应计时并返回 None。"""
        now = _validate_time(now, self._last_event_time)
        is_loading = operation is EFEMState.LOADING  # 进片用 LL-A，退片用 LL-B
        transfer_allowed = self.load_allowed if is_loading else self.unload_allowed
        if not transfer_allowed:
            raise ValueError("EFEM 非空闲或对应锁腔不处于大气态")
        if wafer_id not in self.foup.wafers:
            raise ValueError("晶圆不在关联批次中")
        self._current_operation = operation
        self._active_wafer_id = wafer_id
        self._remaining_at_state_start_s = float(self.load_time if is_loading else self.unload_time)
        self._state_start_time = self._last_event_time = now

    def start_load(self, wid: str, now: float) -> None:
        """输入为晶圆编号 wid 和开始时刻 now，启动从晶圆盒到进片锁腔的传输，返回 None。"""
        self._start_operation(wid, now, EFEMState.LOADING)

    def start_unload(self, wid: str, now: float) -> None:
        """输入为晶圆编号 wid 和开始时刻 now，启动从退片锁腔到晶圆盒的传输，返回 None。"""
        self._start_operation(wid, now, EFEMState.UNLOADING)

    def finish(self, now: float) -> WaferType:
        """输入为交接时刻 now，结束已到期的传输并返回原晶圆实例，位置由引擎更新。"""
        remaining_s = self.remaining_time(now)  # 同时检查交接时刻是否有效
        if self._has_fault or self._active_wafer_id is None or remaining_s > 0:
            raise ValueError("无可结束的动作")
        transferred_wafer = self.foup.wafers[self._active_wafer_id]
        self._current_operation = EFEMState.IDLE
        self._active_wafer_id = None
        self._remaining_at_state_start_s = 0.0
        self._state_start_time = self._last_event_time = float(now)
        return transferred_wafer

    def set_fault(self, fault: bool, now: float) -> None:
        """输入为故障标志 fault 和通知时刻 now，暂停或恢复传输，返回 None。

        重复通知仅更新事件时刻，已暂停的动作不扣除停机时间。
        """
        if type(fault) is not bool:
            raise ValueError("异常标志须为布尔值")
        remaining_s = self.remaining_time(now)  # 在切换故障标志前结算原动作
        if fault != self._has_fault:
            self._remaining_at_state_start_s = remaining_s
            self._has_fault = fault
            self._state_start_time = float(now)
        self._last_event_time = float(now)

    def snapshot(self, now: float) -> dict:
        """输入为查询时刻 now，返回关联设备、传输状态、进退片条件和计时快照字典。"""
        return dict(device_id=self.device_id, foup=self.foup.device_id,
                    load_device=self.load_device.device_id,
                    unload_device=self.unload_device.device_id,
                    active_wafer=self._active_wafer_id, load_time=self.load_time,
                    unload_time=self.unload_time, state=list(self.state),
                    load_allowed=self.load_allowed, unload_allowed=self.unload_allowed,
                    state_start_time=self.state_start_time,
                    state_duration=self.state_duration(now),
                    remaining_time=self.remaining_time(now))


@dataclass
class Wafer:
    """单片晶圆的工艺进度、位置和时间约束。由引擎在交接和加工完成时更新。"""

    wid: str  # 批次内唯一的晶圆编号
    recipe: str  # 配方名称，用于查找各工艺腔的加工时间
    release: float = 0  # 允许启动进片的最早时刻
    stage: int = 0  # 已完成的加工阶段数，取值为 0、1、2
    location: str = "FOUP"  # 当前设备或槽位编号
    ready: float | None = None  # 当前设备就绪时刻，开始取片时清空
    deadline: float | None = None  # WLC 允许的最晚离腔时刻，取片完成时清空
    returned: bool = False  # 正常退片回盒后置为 True
    damage_reason: str | None = None  # 预留的损坏原因，未记录时为 None

    def features(self, now: float, positions: Sequence[str], times: Sequence[float]) -> list[float]:
        """输入为观测时刻 now、位置顺序 positions 和配方中 PM1 至 PM9 的工时 times。

        返回一维列表。默认 29 项依次为阶段 3 项、位置 19 项、计时 3 项和两阶段工时统计 4 项。
        """
        # 阶段和位置分别独热编码。例如已完成第一阶段时，前三项为 [0, 1, 0]。
        wafer_features: list[float] = [
            int(self.stage == completed_stages) for completed_stages in range(3)
        ]
        wafer_features.extend(int(self.location == position) for position in positions)

        # 取片开始后等待清零，驻留限制仍生效，直到取片完成。负余量表示已超时。
        waiting_s = 0 if self.ready is None else now - self.ready
        wlc_active = self.deadline is not None
        wlc_remaining_s = 0 if self.deadline is None else self.deadline - now
        wafer_features.extend([waiting_s, wlc_remaining_s, int(wlc_active)])

        # 第一阶段使用 PM1～PM4，第二阶段使用 PM5～PM9，工时为零表示不兼容。
        for stage_times_s in (times[:4], times[4:]):
            compatible_times_s = [duration_s for duration_s in stage_times_s if duration_s > 0]
            wafer_features.extend([min(compatible_times_s), len(compatible_times_s)])
        return wafer_features


class Device:
    """锁腔、缓冲槽、工艺腔和机械手共用的状态与计时逻辑。"""

    modes = ("IDLE",)  # 子类按观测编码的顺序声明可用状态

    def __init__(self, name: str) -> None:
        """输入为设备或槽位编号 name，初始化为零时刻的首个状态，返回 None。"""
        self.device_id = name  # 设备或槽位的唯一编号
        self.active_wafer: Wafer | None = None  # 当前关联的晶圆，机械手取片期间也会关联
        self.mode = self.modes[0]  # 当前状态名
        self.state_start_time: float = 0  # 进入当前状态的绝对时刻
        self.due = inf  # 当前状态的到期时刻，inf 表示等待外部事件

    def enter(self, mode: str, now: float, duration: float = inf) -> None:
        """输入为目标状态 mode、开始时刻 now 和持续秒数 duration，更新状态和到期时刻，返回 None。

        省略 duration 时没有定时结束事件，例如 PM 完工后等待机械手取片。
        """
        _require(mode in self.modes, f"{self.device_id} 不支持状态 {mode}")
        _require(self.state_start_time <= now < inf and duration >= 0, "状态开始时刻或持续时间无效")
        self.mode = mode
        self.state_start_time = now
        self.due = now + duration

    def _check_completion(self, now: float, *expected_modes: str) -> None:
        """输入为事件时刻 now 和待完成状态 expected_modes，到期时返回 None，否则抛出 ValueError。"""
        # 引擎用设备的 due 直接推进时钟，先核对事件，再改写设备与晶圆。
        if self.mode not in expected_modes or not isfinite(self.due) or now != self.due:
            raise ValueError(f"{self.device_id} 在 {now} 秒没有可结算的完成事件")

    @property
    def state(self) -> tuple[int, ...]:
        """无需输入，返回按 modes 排列的独热编码，当前状态对应位为 1。"""
        return tuple(int(self.mode == candidate_mode) for candidate_mode in self.modes)

    def state_duration(self, now: float) -> float:
        """输入为查询时刻 now，返回当前状态已持续的秒数。"""
        return now - self.state_start_time

    def remaining_time(self, now: float) -> float:
        """输入为查询时刻 now，返回距到期的剩余秒数，已到期或没有定时事件时返回零。"""
        return 0 if self.due == inf else max(0, self.due - now)


class LL(Device):
    """单槽锁腔（Load Lock）。LL-A 和 LL-B 各自维护气压和晶圆占用。

    抽真空路径为 ATM → PUMP → VAC，恢复大气压路径为 VAC → VENT → ATM。
    """

    modes = ("ATM", "VAC", "PUMP", "VENT")  # 大气、真空、抽真空、回气

    def __init__(self, name: str, initial: str, seconds: float) -> None:
        """输入为锁腔编号 name、初始气压 initial 和切换耗时 seconds，设置初态并返回 None。"""
        super().__init__(name)
        self.switch_s = seconds  # 单次抽真空或回气所需秒数
        self.enter(initial, 0)

    @property
    def is_atmospheric(self) -> bool:
        """无需输入，返回是否处于稳定大气压，回气过程中为 False。"""
        return self.mode == "ATM"

    @property
    def is_vacuum(self) -> bool:
        """无需输入，返回是否已建立真空，抽真空过程中为 False。"""
        return self.mode == "VAC"

    def switch(self, now: float) -> None:
        """输入为切换开始时刻 now，从大气压启动抽真空或从真空启动回气，返回 None。"""
        _require(self.mode in ("ATM", "VAC"), "锁腔正在切换气压")
        transition_mode = "PUMP" if self.is_atmospheric else "VENT"
        self.enter(transition_mode, now, self.switch_s)

    def complete(self, now: float) -> None:
        """输入为切换到期时刻 now，进入目标气压并记录腔内晶圆的就绪时刻，返回 None。"""
        self._check_completion(now, "PUMP", "VENT")
        target_pressure = "VAC" if self.mode == "PUMP" else "ATM"
        self.enter(target_pressure, now)
        if self.active_wafer is not None:
            self.active_wafer.ready = now

    def features(self, now: float) -> list[float]:
        """输入为观测时刻 now，返回列表 [目标为大气压, 目标为真空, 切换剩余秒数, 占用标志]。"""
        # 切换期间编码目标气压，是否已达到该气压由剩余时间区分。
        targets_atmosphere = self.mode in ("ATM", "VENT")
        return [int(targets_atmosphere), int(not targets_atmosphere), self.remaining_time(now),
                int(self.active_wafer is not None)]


class BufferSlot(Device):
    """单向缓冲槽，放片完成后开始计时，就绪后仍占槽直到取片完成。"""

    modes = ("EMPTY", "BUFFER", "READY")  # 空槽、缓冲中、可取片

    def __init__(self, name: str, seconds: float) -> None:
        """输入为槽位编号 name 和缓冲时长 seconds，初始化为空槽，返回 None。"""
        super().__init__(name)
        self.buffer_duration_s = seconds  # 从放片完成到可取片的等待秒数

    def complete(self, now: float) -> None:
        """输入为缓冲到期时刻 now，将槽位和晶圆标记为就绪，返回 None。"""
        self._check_completion(now, "BUFFER")
        if self.active_wafer is None:
            raise ValueError("空槽无法完成晶圆缓冲")
        self.enter("READY", now)
        self.active_wafer.ready = now

    def features(self, now: float) -> list[float]:
        """输入为观测时刻 now，返回列表 [缓冲剩余秒数, 占用标志]。"""
        return [self.remaining_time(now), int(self.active_wafer is not None)]


class TBS:
    """传输缓冲站，进片槽和退片槽独立计时、独立占用。"""

    def __init__(self, name: str, times: Mapping[str, float]) -> None:
        """输入为站点编号 name 和各方向缓冲秒数 times，按方向创建槽位并返回 None。"""
        self.device_id = name  # 缓冲站编号，作为槽位编号的前缀
        self.slots = {  # 按 IN 或 OUT 查找对应的独立槽位
            direction: BufferSlot(f"{name}.{direction}", buffer_duration_s)
            for direction, buffer_duration_s in times.items()
        }


class PM(Device):
    """工艺腔。加工和清洁可暂停，完工待取的驻留计时持续到实际取出。"""

    # 观测序号依次对应空闲、加工、待取、清洁、加工暂停和清洁暂停。
    modes = ("IDLE", "PROCESS", "DONE", "CLEAN", "PAUSED_PROCESS", "PAUSED_CLEAN")

    def __init__(self, name: str, config: Mapping) -> None:
        """输入为腔室编号 name 和 PM 配置 config，设置工时索引、清洁时长和驻留上限，返回 None。"""
        super().__init__(name)
        self.recipe_time_index = int(name.removeprefix("PM")) - 1  # PM1～PM9 对应工时下标 0～8
        self.clean_s = config["clean_s"]  # 取片完成后清洁所需秒数
        self.wlc_s = config["wlc_s"]  # 从加工完成到取片完成允许的最长秒数
        self.healthy = True  # 设备是否正常
        self.paused_remaining_s: float = 0  # 因故障暂停时保存的加工或清洁剩余秒数

    def remaining_time(self, now: float) -> float:
        """输入为查询时刻 now，返回加工或清洁剩余秒数，停机时返回暂停时保存的值。"""
        return super().remaining_time(now) if self.healthy else self.paused_remaining_s

    def set_fault(self, fault: bool, now: float) -> None:
        """输入为故障标志 fault 和通知时刻 now，暂停或恢复加工、清洁，返回 None。

        同刻先结算到期动作。完工待取期间，故障仅改变健康标志，晶圆的驻留截止时刻不变。
        """
        _require(type(fault) is bool, "异常标志须为布尔值")
        _require(self.state_start_time <= now < self.due, "故障时刻不能早于状态开始，且须在到期前")
        if fault and self.mode in ("PROCESS", "CLEAN"):
            self.paused_remaining_s = self.remaining_time(now)
            self.enter("PAUSED_" + self.mode, now)
        elif not fault and self.mode.startswith("PAUSED_"):
            resumed_mode = self.mode.removeprefix("PAUSED_")  # 恢复到故障前的加工或清洁状态
            self.enter(resumed_mode, now, self.paused_remaining_s)
            self.paused_remaining_s = 0
        self.healthy = not fault

    def complete(self, now: float) -> None:
        """输入为加工或清洁的到期时刻 now，更新腔室和晶圆状态，返回 None。

        清洁完成后转为空闲。加工完成后增加已完成阶段数，开始计算驻留时间。
        """
        self._check_completion(now, "PROCESS", "CLEAN")
        if self.mode == "CLEAN":
            self.enter("IDLE", now)
            return

        processed_wafer = self.active_wafer  # 本阶段已完工、仍在腔内等待取出的晶圆
        if processed_wafer is None:
            raise ValueError("空腔无法完成晶圆加工")
        processed_wafer.stage += 1
        processed_wafer.ready = now
        processed_wafer.deadline = now + self.wlc_s  # 机械手取片耗时也计入驻留
        self.enter("DONE", now)

    def features(self, now: float) -> list[float]:
        """输入为观测时刻 now，返回列表 [状态序号, 健康标志, 加工或清洁剩余秒数]。"""
        return [self.modes.index(self.mode), int(self.healthy), self.remaining_time(now)]


class TM(Device):
    """真空侧机械手，记录可达端口、动作时间、朝向和持片情况。"""

    modes = ("IDLE", "PICK", "ROTATE", "PLACE")  # 空闲、取片、旋转、放片

    def __init__(self, name: str, reach: Sequence[str], config: Mapping) -> None:
        """输入为机械手编号 name、可达端口 reach 和 TM 配置 config，初始化空闲机械手，返回 None。"""
        super().__init__(name)
        self.reach = tuple(reach)  # 机械手可访问的端口编号序列
        self.action_durations_s = {  # 按动作名查找耗时（秒），空闲态无需计时
            action: config[action.lower() + "_s"] for action in self.modes[1:]
        }
        self.facing: str | None = None  # 上次动作完成后所朝向的端口
        self.endpoint: str | None = None  # 当前动作的目标端口，空闲时为 None

    @property
    def is_holding(self) -> bool:
        """无需输入，返回机械手是否持片。PICK 开始时已关联晶圆，取片完成后才持片。"""
        return self.active_wafer is not None and self.mode != "PICK"

    def features(self, now: float) -> list[float]:
        """输入为观测时刻 now，返回列表 [状态序号, 持片标志, 动作剩余秒数]。"""
        return [self.modes.index(self.mode), int(self.is_holding), self.remaining_time(now)]
