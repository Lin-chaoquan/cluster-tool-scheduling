"""真空机械手的动作、朝向和持片状态。"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from math import isfinite

import simpy

from ..actions import Action
from ..wafer import Wafer
from .base import BaseDevice, _require


class TMState(StrEnum):
    IDLE = "IDLE"
    PICKING = "PICKING"
    ROTATING = "ROTATING"
    PLACING = "PLACING"
    FAULT = "FAULT"


class TM(BaseDevice[TMState]):
    """只处理本机动作。交接回调在动作到期时执行，放片被拒绝时继续持片。"""

    def __init__(self, env: simpy.Environment, device_id: str, reachable_port_ids: Sequence[str],
                 config: Mapping, *, on_handoff: Callable[[TM], bool] | None = None) -> None:
        super().__init__(env, device_id, TMState.IDLE)
        self.reachable_port_ids = tuple(reachable_port_ids)
        self.action_durations_s = {
            action: config[action.lower() + "_s"]
            for action in (Action.PICK, Action.ROTATE, Action.PLACE)
        }
        for duration_s in self.action_durations_s.values():
            _require(type(duration_s) in (int, float) and isfinite(duration_s) and duration_s > 0,
                     "机械手动作耗时须为有限正秒数")
        self.empty_rotation_rules = self._read_empty_rotation_rules(config)
        self.facing_port_id: str = self.empty_rotation_rules["initial_facing"]
        self.target_port_id: str | None = None
        self.held_wafer: Wafer | None = None
        self.target_wafer: Wafer | None = None  # 仅在取片途中引用，尚未持片
        self._on_handoff = on_handoff

    def _read_empty_rotation_rules(self, config: Mapping) -> dict:
        """按配置读取已确认的提前空转、预约、用时和初始朝向规则。"""
        rules = config.get("empty_rotation")
        _require(isinstance(rules, Mapping), "须配置 TM.empty_rotation 空手旋转规则")
        _require(rules.get("status") in ("pending_confirmation", "confirmed"),
                 "TM.empty_rotation.status 须为 pending_confirmation 或 confirmed")
        for key in ("allow_preposition", "reserve_target"):
            _require(type(rules.get(key)) is bool, f"TM.empty_rotation.{key} 须为布尔值")
        duration_s = rules.get("duration_s")
        _require(type(duration_s) in (int, float) and isfinite(duration_s) and duration_s > 0,
                 "TM.empty_rotation.duration_s 须为有限正秒数")
        facing = rules.get("initial_facing")
        _require(isinstance(facing, Mapping) and facing.get(self.device_id) in self.reachable_port_ids,
                 f"TM.empty_rotation.initial_facing.{self.device_id} 须为可达端口")
        return {**rules, "initial_facing": facing[self.device_id]}

    @property
    def is_empty_rotation(self) -> bool:
        return self.state is TMState.ROTATING and not self.is_holding_wafer

    @property
    def is_holding_wafer(self) -> bool:
        return self.held_wafer is not None

    def needs_reservation(self, action: Action | str) -> bool:
        """取放片独占端口。持片旋转不预约，空手旋转由配置决定。"""
        if action == Action.ROTATE:
            return not self.is_holding_wafer and self.empty_rotation_rules["reserve_target"]
        return action in (Action.PICK, Action.PLACE)

    def can_pick(self, port_id: str) -> bool:
        """仅检查本机条件。端口就绪、工艺与互锁由组合仿真器检查。"""
        return self.state is TMState.IDLE and not self.is_holding_wafer and self.facing_port_id == port_id

    def can_rotate(self, port_id: str) -> bool:
        return (self.state is TMState.IDLE and port_id in self.reachable_port_ids
                and self.facing_port_id != port_id)

    def can_place(self, port_id: str) -> bool:
        return self.state is TMState.IDLE and self.is_holding_wafer and self.facing_port_id == port_id

    def start_pick(self, port_id: str, wafer: Wafer) -> None:
        """开始取片。此时停止累计就绪等待，原端口仍占用，驻留继续计时。"""
        _require(self.can_pick(port_id) and wafer is not None, "取片条件不满足")
        self.target_port_id = port_id
        self.target_wafer = wafer
        wafer.ready_for_pickup_at_s = None
        self._transition_to(TMState.PICKING, self.action_durations_s[Action.PICK],
                            on_complete=self._complete_pick)

    def start_rotation(self, port_id: str) -> None:
        """空手与持片旋转分别取配置的时长，到期才改变朝向。"""
        _require(self.can_rotate(port_id), "旋转条件不满足")
        self.target_port_id = port_id
        duration_s = (self.action_durations_s[Action.ROTATE] if self.is_holding_wafer
                      else self.empty_rotation_rules["duration_s"])
        self._transition_to(TMState.ROTATING, duration_s, on_complete=self._complete_rotation)

    def start_place(self, port_id: str) -> None:
        """放片期间持续持片，直到目标接受交接。"""
        _require(self.can_place(port_id), "放片条件不满足")
        self.target_port_id = port_id
        self._transition_to(TMState.PLACING, self.action_durations_s[Action.PLACE],
                            on_complete=self._complete_place)

    def _complete_pick(self) -> None:
        if self._on_handoff is not None:
            self._on_handoff(self)
        self.held_wafer = self.target_wafer
        self.target_wafer = None
        self._finish_action()

    def _complete_rotation(self) -> None:
        if self._on_handoff is not None:
            self._on_handoff(self)
        self.facing_port_id = self.target_port_id
        self._finish_action()

    def _complete_place(self) -> None:
        if self._on_handoff is None or self._on_handoff(self):
            self.held_wafer = None
        self._finish_action()

    def _finish_action(self) -> None:
        self.target_port_id = None
        self._transition_to(TMState.IDLE)

    def get_snapshot(self) -> dict:
        """目标片、实际持片及两个端口分别编码，避免取片期间重复计数。"""
        return dict(super().get_snapshot(),
                    facing_port_id=self.facing_port_id, target_port_id=self.target_port_id,
                    held_wafer_id=self.held_wafer.wafer_id if self.held_wafer else None,
                    target_wafer_id=self.target_wafer.wafer_id if self.target_wafer else None,
                    is_empty_rotation=self.is_empty_rotation, is_holding_wafer=self.is_holding_wafer)
