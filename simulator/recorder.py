"""单个仿真实例的已发生事件和离腔统计。"""
from collections.abc import Callable
from copy import deepcopy

from .actions import Action
from .events import EventKind


_ACTION_ENDS = frozenset((
    EventKind.TRANSFER, EventKind.PICK_COMPLETED, EventKind.ROTATION_COMPLETED,
    EventKind.PLACE_COMPLETED, EventKind.PLACE_REJECTED,
))


class Recorder:
    """只记录现场事实，不保存预设故障或策略未来决策。"""

    def __init__(self, *, on_event: Callable[[dict], None] | None = None):
        self._on_event = on_event
        self.entries: list[dict] = []
        self.residence_log: list[tuple[str, str, float]] = []
        self._next_action_id = 1
        self._active_actions: dict[str, int] = {}
        self._cleaning_wafer_ids: dict[str, str] = {}

    def record(self, now: float, event: str, **details) -> None:
        """只在记录层关联发令、阶段切换和动作结果，编号不参与设备计时。"""
        # WLC 开始前晶圆已离腔。关联触发清洁的片号，跨停机保留，不改变实际占用。
        if event in (EventKind.CLEANING_STARTED, EventKind.CLEANING_DEFERRED):
            self._cleaning_wafer_ids[details["device_id"]] = details["wafer_id"]
        elif event == EventKind.CLEANING_COMPLETED:
            details["wafer_id"] = self._cleaning_wafer_ids.pop(details["device_id"], None)
        if isinstance(event, Action):
            details["action_id"] = self._next_action_id
            self._active_actions[details["actuator_id"]] = self._next_action_id
            self._next_action_id += 1
        elif event in _ACTION_ENDS or event == EventKind.PLACEMENT:
            device_id = details["device_id"]
            details["action_id"] = self._active_actions.get(device_id)
            if event in _ACTION_ENDS:
                self._active_actions.pop(device_id, None)
        entry = dict(time=now, event=str(event), **details)
        self.entries.append(entry)
        if self._on_event is not None:
            self._on_event(deepcopy(entry))

    def record_departure(self, wafer_id: str, device_id: str, overtime_s: float) -> None:
        """实际出腔时记一次驻留结果，包含未超时的晶圆。"""
        self.residence_log.append((wafer_id, device_id, overtime_s))

    def snapshot(self, start: int = 0) -> list[dict]:
        """从指定下标起复制已发生事件，按条数读取可覆盖同刻的多次变化。"""
        if type(start) is not int or start < 0:
            raise ValueError("日志起始下标须为非负整数")
        return deepcopy(self.entries[start:])
