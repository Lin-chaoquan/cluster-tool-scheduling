"""单片工艺腔的加工、驻留、清洁和故障恢复。"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from enum import StrEnum
from math import inf, isfinite, nextafter

import simpy

from ..timing import add_seconds, wait_until
from ..topology import PM_INDEX, ToolTopology
from ..wafer import Wafer
from .base import BaseDevice, _require


class PMState(StrEnum):
    """工艺阶段与设备健康状态相互独立。"""

    IDLE = "IDLE"
    PROCESSING = "PROCESSING"
    AWAITING_PICKUP = "AWAITING_PICKUP"
    CLEANING = "CLEANING"
    PROCESSING_PAUSED = "PROCESSING_PAUSED"  # 保留旧观测码
    CLEANING_PAUSED = "CLEANING_PAUSED"
    AWAITING_DISPOSAL = "AWAITING_DISPOSAL"  # 保留旧观测码
    AWAITING_RETURN = "AWAITING_RETURN"


class PM(BaseDevice[PMState]):
    """加工完成即开始计驻留，晶圆实际离腔后才开始 WLC 清洁。"""

    def __init__(
        self, env: simpy.Environment, device_id: str, config: Mapping, *,
        on_completed: Callable[[PM, PMState], None] | None = None,
        on_residence_timeout: Callable[[PM, Wafer], None] | None = None,
    ) -> None:
        """按腔室编号定位配方工时，分别配置清洁时长、驻留上限和故障处理规则。"""
        super().__init__(env, device_id, PMState.IDLE)
        _require(device_id in PM_INDEX, f"未知的工艺腔 {device_id}")
        self.recipe_time_index = PM_INDEX[device_id]
        self.cleaning_duration_s = config.get("clean_s")
        self.residence_limit_s = config.get("residence_limit_s")
        for seconds in (self.cleaning_duration_s, self.residence_limit_s):
            _require(type(seconds) in (int, float) and isfinite(seconds) and seconds > 0,
                     "清洁时间和驻留上限须为正的有限秒数")
        self.processing_fault_policy = config.get("processing_fault", "restart")
        self.cleaning_fault_policy = config.get("cleaning_fault", "resume")
        _require(self.processing_fault_policy in ("restart", "resume"),
                 "processing_fault 须为 restart 或 resume")
        _require(self.cleaning_fault_policy in ("resume", "finish_on_recovery"), "未知的清洁故障规则")

        self.current_wafer: Wafer | None = None
        self.processing_duration_s: float | None = None
        self.fault_started_at_s: float | None = None
        self.paused_remaining_s: float = 0
        self._cleaning_interrupted = False  # 区分清洁中断和停机期间待启动的完整清洁
        self._on_completed = on_completed
        self._on_residence_timeout = on_residence_timeout

    @property
    def is_faulted(self) -> bool:
        """完工待取时发生故障，仍然允许出片。"""
        return self.fault_started_at_s is not None

    @property
    def remaining_time_s(self) -> float:
        """只有清洁工时在停机时冻结。中断加工的剩余工时随晶圆回盒。"""
        return self.paused_remaining_s if self.is_faulted else super().remaining_time_s

    def can_accept_wafer(self) -> bool:
        """清洁结束且设备健康才可接收下一片。"""
        return self.state is PMState.IDLE and not self.is_faulted

    def can_release_wafer(self) -> bool:
        """停机时可立即取走完工片或加工中断的待回盒晶圆。"""
        return self.state in (PMState.AWAITING_PICKUP, PMState.AWAITING_RETURN)

    def start_processing(self, wafer: Wafer, duration_s: float) -> None:
        """放片完成时传入目标腔完整工时。重投续作按上次中断的实际剩余秒数计时。"""
        _require(isinstance(wafer, Wafer), "工艺腔接片需要有效晶圆")
        _require(self.can_accept_wafer() and wafer.damage_reason is None, "设备或晶圆不允许加工")
        _require(not wafer.return_required, "中断晶圆必须先退回 FOUP 才能再次加工")
        _require(type(duration_s) in (int, float) and isfinite(duration_s) and duration_s > 0,
                 "目标腔加工时间须为有限正数")
        if wafer.interrupted_stage is not None:
            _require(wafer.interrupted_stage == wafer.completed_stages + 1 == ToolTopology.pm_stage[self.device_id],
                     "重投晶圆与目标腔的工序不匹配")
            if self.processing_fault_policy == "resume":
                duration_s = wafer.remaining_processing_s
                _require(type(duration_s) in (int, float) and isfinite(duration_s) and duration_s > 0,
                         "续作缺少有效的剩余工时")
        self._transition_to(PMState.PROCESSING, duration_s, on_complete=self._complete_processing)
        self.current_wafer = wafer
        self.processing_duration_s = duration_s
        wafer.interrupted_stage = None
        wafer.remaining_processing_s = None
        wafer.interrupted_pm_id = None
        if wafer.completed_stages == 0 and wafer.processing_started_at_s is None:
            wafer.processing_started_at_s = self.env.now

    def _complete_processing(self) -> None:
        """记录本阶段完成时刻并安排驻留超时事件。"""
        wafer = self.current_wafer
        wafer.completed_stages += 1
        if wafer.completed_stages == 2:
            wafer.processing_completed_at_s = self.env.now
        wafer.ready_for_pickup_at_s = self.env.now
        wafer.residence_deadline_s = add_seconds(self.env.now, self.residence_limit_s)
        self._transition_to(PMState.AWAITING_PICKUP)
        self.env.process(self._watch_residence(wafer, wafer.residence_deadline_s))
        if self._on_completed is not None:
            self._on_completed(self, PMState.PROCESSING)

    def _watch_residence(self, wafer: Wafer, deadline_s: float):
        """先到允许离腔的最后时刻，再走到严格超时的首个可表示时刻。

        若从加工结束直接跳到 nextafter，先减后加的浮点舍入可能使事件提前或推迟。
        """
        yield from wait_until(self.env, deadline_s)
        if self.current_wafer is not wafer or wafer.residence_deadline_s != deadline_s:
            return
        yield self.env.timeout(nextafter(deadline_s, inf) - deadline_s)
        if self.current_wafer is wafer and wafer.residence_deadline_s == deadline_s:
            self._handle_residence_timeout(wafer)

    def _handle_residence_timeout(self, wafer: Wafer) -> None:
        """超时与取片到期可落在同一时刻，判损和通知只执行一次。"""
        if wafer.damage_reason is None:
            wafer.damage_reason = "residence_timeout"
            if self._on_residence_timeout is not None:
                self._on_residence_timeout(self, wafer)

    def release_wafer(self) -> Wafer:
        """实际离腔时解除驻留限制并触发清洁，返回原晶圆。

        开始取片时已检查 can_release_wafer，取片期间即使再发生故障也要完成交接。
        """
        _require(self.can_release_wafer(), "晶圆还不能离腔")
        wafer = self.current_wafer
        if wafer.residence_deadline_s is not None and self.env.now > wafer.residence_deadline_s:
            self._handle_residence_timeout(wafer)
        wafer.ready_for_pickup_at_s = None
        wafer.residence_deadline_s = None
        self.current_wafer = None
        self.processing_duration_s = None
        self.start_cleaning()
        return wafer

    def start_cleaning(self) -> None:
        """晶圆离腔后启动 WLC。停机期间产生的新清洁任务需要在恢复后完整执行。"""
        _require(self.state in (PMState.AWAITING_PICKUP, PMState.AWAITING_RETURN)
                 and self.current_wafer is None, "仅在完工或中断片实际离腔后启动清洁")
        if self.is_faulted:
            self.paused_remaining_s = self.cleaning_duration_s
            self._cleaning_interrupted = False
            self._transition_to(PMState.CLEANING_PAUSED)
        else:
            self._transition_to(PMState.CLEANING, self.cleaning_duration_s,
                                on_complete=self._complete_cleaning)

    def _complete_cleaning(self) -> None:
        """清洁计时结束，工艺腔重新空闲。"""
        self._transition_to(PMState.IDLE)
        if self._on_completed is not None:
            self._on_completed(self, PMState.CLEANING)

    def trigger_fault(self) -> None:
        """仅加工中的晶圆须退回 FOUP。已完工晶圆继续计驻留，清洁任务冻结。"""
        if self.is_faulted:
            return
        _require(self.scheduled_end_at_s is None or self.env.now < self.scheduled_end_at_s,
                 "须先结算同刻到期动作")
        if self.state is PMState.PROCESSING:
            wafer = self.current_wafer
            wafer.return_required = True
            wafer.interrupted_stage = wafer.completed_stages + 1
            wafer.remaining_processing_s = self.remaining_time_s
            wafer.interrupted_pm_id = self.device_id
            wafer.interruption_count += 1
            wafer.ready_for_pickup_at_s = self.env.now
            self._transition_to(PMState.AWAITING_RETURN)
        elif self.state is PMState.CLEANING:
            self.paused_remaining_s = self.remaining_time_s
            self._cleaning_interrupted = True
            self._transition_to(PMState.CLEANING_PAUSED)
        self.fault_started_at_s = self.env.now

    def recover(self) -> None:
        """恢复清洁计时。尚未取走的中断晶圆仍须按退片路径回盒。"""
        if not self.is_faulted:
            return
        if self.state is PMState.CLEANING_PAUSED:
            if self._cleaning_interrupted and self.cleaning_fault_policy == "finish_on_recovery":
                self._transition_to(PMState.IDLE)
            else:
                self._transition_to(PMState.CLEANING, self.paused_remaining_s,
                                    on_complete=self._complete_cleaning)
        self._cleaning_interrupted = False
        self.paused_remaining_s = 0
        self.fault_started_at_s = None

    def get_snapshot(self) -> dict:
        """同时记录工艺阶段和当前故障，保留已完工但仍处于停机的情形。"""
        return dict(super().get_snapshot(),
                    current_wafer_id=self.current_wafer.wafer_id if self.current_wafer else None,
                    processing_duration_s=self.processing_duration_s,
                    is_faulted=self.is_faulted, fault_started_at_s=self.fault_started_at_s)
