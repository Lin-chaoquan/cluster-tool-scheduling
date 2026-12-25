"""所有单体设备共享 SimPy 时钟、状态计时和完成事件校验。"""
from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from math import isfinite
from typing import Generic, TypeVar

import simpy

from ..timing import add_seconds, wait_until


State = TypeVar("State", bound=StrEnum)


def _require(condition: object, message: str = "当前状态不允许此动作") -> None:
    """在修改设备前拒绝非法输入或操作。"""
    if not condition:
        raise ValueError(message)


class BaseDevice(Generic[State]):
    """设备只从 env.now 取时。状态由子类的业务动作和完成事件切换。"""

    def __init__(self, env: simpy.Environment, device_id: str, initial_state: State) -> None:
        _require(isinstance(env, simpy.Environment), "设备需要 SimPy 环境")
        _require(isinstance(device_id, str) and device_id.strip(), "设备编号不能为空")
        self.env = env
        self.device_id = device_id
        self._state = initial_state
        self.state_started_at_s = env.now
        self.scheduled_end_at_s: float | None = None
        self._timer_version = 0
        self._accumulated_time_s: dict[State, float] = {}

    @property
    def state(self) -> State:
        """返回本设备的物理状态枚举，特征编码由观测层负责。"""
        return self._state

    @property
    def state_elapsed_s(self) -> float:
        """本次进入当前状态以来经过的秒数。"""
        return self.env.now - self.state_started_at_s

    @property
    def remaining_time_s(self) -> float:
        """当前计时任务的剩余秒数，没有定时结束事件时返回零。"""
        if self.scheduled_end_at_s is None:
            return 0.0
        return max(0.0, add_seconds(self.scheduled_end_at_s, -self.env.now))

    def get_total_time_in_state_s(self, state: State) -> float:
        """累计指定状态的全部区间，含仍在进行的区间。"""
        _require(isinstance(state, type(self.state)), "状态与设备类型不匹配")
        elapsed_s = self.state_elapsed_s if self.state is state else 0.0
        return self._accumulated_time_s.get(state, 0.0) + elapsed_s

    def _transition_to(
        self,
        state: State,
        duration_s: float | None = None,
        *,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        """切换状态。定时动作同时指定时长及完成回调，等待外部交接时两者均省略。"""
        _require(isinstance(state, type(self.state)), "状态与设备类型不匹配")
        if duration_s is None:
            _require(on_complete is None, "未指定时长的状态不能安排完成事件")
        else:
            _require(type(duration_s) in (int, float) and isfinite(duration_s)
                     and duration_s >= 0 and isfinite(self.env.now + duration_s), "动作时长无效")
            _require(callable(on_complete), "定时动作须指定完成回调")

        self._accumulated_time_s[self.state] = self.get_total_time_in_state_s(self.state)
        self._timer_version += 1
        self._state = state
        self.state_started_at_s = self.env.now
        self.scheduled_end_at_s = None
        if duration_s is not None:
            self.scheduled_end_at_s = add_seconds(self.env.now, duration_s)
            self.env.process(self._wait_for_completion(self._timer_version, self.scheduled_end_at_s, on_complete))

    def _wait_for_completion(self, version: int, end_at_s: float, on_complete: Callable[[], None]):
        """旧计时即使与新动作同名同刻到期，也不能再次交接。"""
        yield from wait_until(self.env, end_at_s)
        if version != self._timer_version:
            return
        self._validate_completion()
        on_complete()

    def _validate_completion(self) -> None:
        """校验计时事件，读取状态时无需调用。"""
        _require(self.scheduled_end_at_s == self.env.now,
                 f"{self.device_id} 在 {self.env.now} 秒没有到期动作")

    def get_snapshot(self) -> dict:
        """返回独立的可序列化现场数据，不包含时钟、回调或未来故障。"""
        return dict(
            device_id=self.device_id, state=self.state.value,
            state_started_at_s=self.state_started_at_s, state_elapsed_s=self.state_elapsed_s,
            scheduled_end_at_s=self.scheduled_end_at_s, remaining_time_s=self.remaining_time_s,
        )
