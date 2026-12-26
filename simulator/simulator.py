"""任务一集束设备仿真。只有 SimPy 推进时钟，同刻事件全部结算后交还控制权。"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from math import inf, isfinite, nextafter
from types import MappingProxyType

import simpy

from . import constraints
from .actions import Action
from .config import DEFAULT_CONFIG, load_config, validate_wafer_id
from .devices import BufferSlotState, EFEM, FOUP, LL, LLState, PM, PMState, TBS, TM
from .devices.base import _require
from .events import EventKind
from .faults import FaultSchedule
from .invariants import validate_invariants
from .recorder import Recorder
from .topology import STAGE_INDICES, ToolTopology
from .transfer import TransferCoordinator
from .wafer import Wafer


def _build_wafers(batch: dict, recipes: dict) -> dict[str, Wafer]:
    """输入顺序决定同配方、已释放晶圆之间的进片顺序。"""
    _require(isinstance(batch, Mapping) and batch, "batch 晶圆批次不能为空且须为映射")
    wafers = {}
    for index, (wafer_id, spec) in enumerate(batch.items()):
        validate_wafer_id(wafer_id, f"batch[{index}]")
        _require(isinstance(spec, (tuple, list)) and len(spec) == 2, f"{wafer_id} 须指定配方和释放时刻")
        recipe_id, release_at_s = spec
        _require(recipe_id in recipes, f"{wafer_id} 的配方不存在")
        _require(type(release_at_s) in (int, float) and isfinite(release_at_s) and release_at_s >= 0,
                 f"{wafer_id} 的释放时刻无效")
        wafers[wafer_id] = Wafer(wafer_id, recipe_id, release_at_s)
    return wafers


class ClusterToolSimulator:
    """设备组合与时间推进。锁腔默认自动切压，单独联调时可关闭。"""

    def __init__(self, path=DEFAULT_CONFIG, recipes=None, batch=None, *, faults=(),
                 auto_cycle=True, check_invariants=False, on_event: Callable[[dict], None] | None = None):
        device_config, settings, _ = load_config(path)
        _require(type(auto_cycle) is bool and type(check_invariants) is bool, "仿真开关须为布尔值")
        _require(device_config["PM"]["cleaning_fault"] == "resume",
                 "任务一组合仿真要求 PM.cleaning_fault 为 resume，须完成全部 WLC")
        self.topology = ToolTopology.from_config(device_config)
        self.env = simpy.Environment()
        self.auto_cycle = auto_cycle
        self.check_invariants = check_invariants
        self.recorder = Recorder(on_event=on_event)
        self.transfers = TransferCoordinator(self)
        self._switch_after_handoff: set[str] = set()
        self._refill_after_pick = False
        self._interrupt_reason: str | None = None
        self._event_occurred = False
        self.finished_at_s: float | None = None

        if recipes is None:
            recipes = device_config["example"]["recipes"]
        self.recipes = {recipe_id: tuple(times) for recipe_id, times in recipes.items()}
        for times in self.recipes.values():
            _require(len(times) == len(self.topology.process_module_ids)
                     and all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in times)
                     and all(any(times[i] for i in stage) for stage in STAGE_INDICES),
                     "工时须与 PM 顺序对应且每个阶段均可加工")

        foup_config = device_config["FOUP"]["initial"]
        _require(device_config["FOUP"]["version"] == FOUP.VERSION, "FOUP 版本不匹配")
        _require(foup_config["start_time"] == self.now, "FOUP 初始时刻与仿真时钟不一致")
        if batch is None:
            defaults = settings["default_batch"]
            wafer_ids = foup_config["wafer_ids"]
            batch = {wafer_id: (defaults["recipe"], defaults["release_s"])
                     for wafer_id in wafer_ids}
        # 批次清单固定。各设备接收同一个 Wafer 实例，出盒或隔离均不移除全局记录。
        self.wafers = MappingProxyType(_build_wafers(batch, self.recipes))
        self.foup = FOUP(self.env, foup_config["device_id"], foup_config["capacity"], self.wafers)
        self._create_devices(device_config)
        batch_recipes = {wafer.recipe_id for wafer in self.wafers.values()}
        self._rules = {
            # 两种行号都保留配方表顺序，不能因出盒、重投或隔离而变化。
            "recipe_ids": tuple(self.recipes),
            "batch_recipe_ids": tuple(key for key in self.recipes if key in batch_recipes),
            "LL": {"initial": device_config["LL"]["initial"], "auto_cycle": auto_cycle,
                   "load_port_id": self.topology.load_port_id, "unload_port_id": self.topology.unload_port_id,
                   "capacity": LL.capacity, "mode": device_config["LL"]["mode"], "pickup_order": "FIFO",
                   "slot_directions": {key: {s.slot_id: s.direction for s in lock.slots.values()}
                                       for key, lock in self.load_locks.items()},
                   "switch_s": device_config["LL"]["switch_s"]},
            "TBS": {"inbound_slots": self.topology.inbound_slots,
                    "outbound_slots": self.topology.outbound_slots,
                    "slots_s": device_config["TBS"]["slots_s"]},
            "TM": {key: device_config["TM"][key] for key in
                   ("empty_rotation", "pick_s", "rotate_s", "place_s")},
            "PM": {key: device_config["PM"][key] for key in
                   ("processing_fault", "cleaning_fault", "clean_s", "residence_limit_s")},
        }

        self._faults = FaultSchedule(self.env, faults, self.process_modules)
        self.recorder.record(self.now, EventKind.INITIALIZED, total=len(self.wafers),
                             load_port_id=self.topology.load_port_id, unload_port_id=self.topology.unload_port_id)
        for wafer in self.wafers.values():
            if wafer.release_at_s > self.now:
                self.env.process(self._release_wafer(wafer))
            else:
                self.recorder.record(self.now, EventKind.RELEASE, wafer_id=wafer.wafer_id)
        self._process_current_time_events()

    def _create_devices(self, config: dict) -> None:
        """各设备共用一个时钟。端口只包括可以交接晶圆的锁腔、缓冲槽、工艺腔。"""
        switch = config["LL"]["switch_s"]
        by_lock = isinstance(switch, dict) and switch.keys() == config["LL"]["initial"].keys()
        self.load_locks = {
            device_id: LL(self.env, device_id, pressure, switch[device_id] if by_lock else switch,
                          direction="IN" if device_id == self.topology.load_port_id else "OUT",
                          on_completed=self._on_port_completed)
            for device_id, pressure in config["LL"]["initial"].items()
        }
        self.efem = EFEM.from_config(
            self.env, config["EFEM"], self.foup,
            self.load_locks[self.topology.load_port_id], self.load_locks[self.topology.unload_port_id],
            on_placement=lambda: self.record_event(
                EventKind.PLACEMENT, device_id="EFEM", wafer_id=self.efem.current_wafer.wafer_id,
                port_id=self.topology.load_port_id,
                slot_id=self.transfers.reserved_slots.get(self.topology.load_port_id),
            ),
            on_transfer=self.transfers.complete_efem_transfer,
        )
        self.buffer_stations = {
            device_id: TBS(self.env, device_id, config["TBS"]["slots_s"],
                           on_completed=self._on_port_completed)
            for device_id in config["TBS"]["stations"]
        }
        slots = {slot.device_id: slot for station in self.buffer_stations.values()
                 for slot in station.slots.values()}
        self.process_modules = {
            device_id: PM(self.env, device_id, config["PM"], on_completed=self._on_port_completed,
                          on_residence_timeout=self._on_residence_timeout)
            for device_id in self.topology.process_module_ids
        }
        self.ports = {**self.load_locks, **slots, **self.process_modules}
        self.transfer_modules = {
            device_id: TM(self.env, device_id, reachable_ids, config["TM"],
                          on_handoff=self.transfers.complete_robot_action)
            for device_id, reachable_ids in self.topology.reach.items()
        }
        self.positions = self.topology.positions

    @property
    def now(self) -> float:
        """所有设备、故障与决策使用的唯一仿真时刻，单位秒。"""
        return self.env.now

    @property
    def reserved_port_ids(self) -> frozenset[str]:
        """在途动作独占的端口编号快照。交接结束或放片失败后解除预约。"""
        return self.transfers.reserved_port_ids

    def get_rules(self) -> dict:
        """公开建模选项的副本，不包含故障时间表。"""
        return deepcopy(self._rules)

    def get_available_actions(self, actuator_id: str) -> list[tuple[Action, str | None]]:
        if self.finished_at_s is not None:
            return []
        return constraints.get_available_actions(self, actuator_id)

    def execute_action(self, actuator_id: str, action: Action | str, target: str | None = None) -> Wafer | None:
        """在当前时刻发令。仅进片时返回选中的晶圆，动作完成由 SimPy 触发。"""
        action = Action(action)
        _require((action, target) in self.get_available_actions(actuator_id), "无效动作或设备忙碌")
        if action is Action.WAIT:
            return None
        return self.transfers.start_action(actuator_id, action, target)

    def switch_load_lock(self, device_id: str) -> None:
        """限手动联调模式。在线环境的锁腔只按实际占用和气压自动切换。"""
        _require(not self.auto_cycle, "自动切压模式不接受手动切压指令")
        self._start_pressure_change(device_id)

    def _start_pressure_change(self, device_id: str) -> None:
        """预约中的锁腔须先完成交接。"""
        load_lock = self.load_locks[device_id]
        _require(device_id not in self.reserved_port_ids, "已预约锁腔不能切压")
        if load_lock.is_atmospheric:
            load_lock.start_pump_down()
        else:
            load_lock.start_vent()
        wafer = load_lock.current_wafer
        self.record_event(EventKind.SWITCH, device_id=device_id, state=load_lock.state.value,
                          occupied_slots=self._occupied_slots(load_lock),
                          wafer_id=wafer.wafer_id if wafer else None)

    @staticmethod
    def _occupied_slots(lock: LL) -> dict[str, str]:
        return {key: lock.slots[key].current_wafer.wafer_id for key in lock.occupied_slot_ids}

    def has_other_work_in_tool(self, *, exclude: Wafer | None = None) -> bool:
        """退片口以外正在流转的晶圆。未进片库存和已隔离片不占本轮退片名额。"""
        outside = ("FOUP", "ISOLATED", self.topology.unload_port_id)
        return any(wafer is not exclude and wafer.location_id not in outside for wafer in self.wafers.values())

    def on_lock_handoff(self, port_id: str, action: Action) -> None:
        """只在交接完成时登记一次切压请求，实际启动在同刻交接和故障结算后。"""
        if not self.auto_cycle:
            return
        switch = action in (Action.LOAD_LAST, Action.RELOAD_LAST, Action.PLACE_LAST, Action.EXIT_LAST)
        if action.operation is Action.LOAD:
            self._refill_after_pick = action in (Action.LOAD_REFILL, Action.RELOAD_REFILL)
            switch |= self.foup.waiting_count == 0
        elif action is Action.PICK:
            switch = self._refill_after_pick
            self._refill_after_pick = False
        elif action.operation is Action.PLACE:
            switch |= not self.has_other_work_in_tool()
        if switch:
            self._switch_after_handoff.add(port_id)

    def _update_load_lock_cycles(self) -> None:
        """满腔送往取片侧，空腔回到接片侧。半腔只响应本次交接的切压请求。"""
        for device_id, load_lock in self.load_locks.items():
            if device_id in self.reserved_port_ids:
                continue
            if not (load_lock.is_atmospheric or load_lock.is_vacuum):
                continue
            at_source = load_lock.is_atmospheric if load_lock.direction == "IN" else load_lock.is_vacuum
            end_of_side = load_lock.wafer_count == (load_lock.capacity if at_source else 0)
            if end_of_side or device_id in self._switch_after_handoff:
                self._switch_after_handoff.discard(device_id)
                self._start_pressure_change(device_id)

    def record_event(self, event: EventKind, **details) -> None:
        """通知时间推进器有业务事件发生。判断进展无需读取日志条数。"""
        self._event_occurred = True
        self.recorder.record(self.now, event, **details)

    def _release_wafer(self, wafer: Wafer):
        yield self.env.timeout(wafer.release_at_s - self.now)
        self.record_event(EventKind.RELEASE, wafer_id=wafer.wafer_id)

    def _on_port_completed(self, port, previous_state) -> None:
        """设备已更新状态。日志记录刚刚结束的工作阶段。"""
        event = {
            PMState.PROCESSING: EventKind.PROCESSING_COMPLETED,
            PMState.CLEANING: EventKind.CLEANING_COMPLETED,
            LLState.PUMPING_DOWN: EventKind.PRESSURE_CHANGED,
            LLState.VENTING: EventKind.PRESSURE_CHANGED,
            BufferSlotState.BUFFERING: EventKind.BUFFER_READY,
        }[previous_state]
        wafer = port.current_wafer
        extra = {}
        if isinstance(port, LL):
            extra["occupied_slots"] = self._occupied_slots(port)
        if event is EventKind.PROCESSING_COMPLETED:
            extra["residence_deadline_s"] = wafer.residence_deadline_s
        self.record_event(event, device_id=port.device_id, state=previous_state.value,
                          wafer_id=wafer.wafer_id if wafer else None, **extra)

    def set_device_fault(self, device_id: str, failed: bool = True) -> None:
        """手动故障只切换手动来源，不能提前解除已生效的预设故障。"""
        _require(type(failed) is bool and device_id in self.process_modules, "无效 PM 或故障标志")
        self._apply_pm_fault(device_id, self._faults.set_manual(device_id, failed))
        if self.check_invariants:
            self.validate_state()

    def _apply_pm_fault(self, device_id: str, failed: bool) -> None:
        """只处理实际健康变化。中断片必须实际回盒，不因原腔恢复而自动续作。"""
        chamber = self.process_modules[device_id]
        if chamber.is_faulted == failed:
            return
        previous_state = chamber.state
        if failed:
            chamber.trigger_fault()
        else:
            chamber.recover()
        event = EventKind.FAULT if failed else EventKind.RECOVERY
        self._interrupt_reason = event.value
        self.record_event(event, device_id=device_id, previous_state=previous_state.value,
                          current_state=chamber.state.value, remaining_s=chamber.remaining_time_s,
                          wafer_id=chamber.current_wafer.wafer_id if chamber.current_wafer else None)
        if previous_state is PMState.PROCESSING and chamber.state is PMState.AWAITING_RETURN:
            wafer = chamber.current_wafer
            self.record_event(EventKind.RETURN_REQUIRED, device_id=device_id, wafer_id=wafer.wafer_id,
                              stage=wafer.interrupted_stage, remaining_s=wafer.remaining_processing_s)

    def _on_residence_timeout(self, chamber: PM, wafer: Wafer) -> None:
        """PM 已判损，立即同步库存分类并唤醒在线策略。"""
        self.foup.mark_damaged(wafer.wafer_id)
        self._interrupt_reason = "damage"
        self.record_event(EventKind.DAMAGED, device_id=chamber.device_id, wafer_id=wafer.wafer_id,
                          residence_deadline_s=wafer.residence_deadline_s)

    def _process_current_time_events(self) -> None:
        """同刻先结算设备交接，再应用故障，最后启动自动切压并处理派生事件。"""
        while True:
            while self.env.peek() == self.now:
                self.env.step()
            self._faults.apply_due(self._apply_pm_fault)
            if self.auto_cycle:
                self._update_load_lock_cycles()
            if self.env.peek() != self.now:
                break
        if self.check_invariants:
            self.validate_state()
        if self.finished_at_s is None and self.is_finished():
            self.finished_at_s = self.now
            self.record_event(EventKind.BATCH_COMPLETED, completed=self.foup.finished_count,
                              disposed=self.foup.disposed_count)

    def validate_state(self) -> None:
        """只读核对当前现场的设备、晶圆、预约和计时是否一致。"""
        validate_invariants(self)

    def get_next_event_time_s(self) -> float | None:
        """按当前现场可预测的最早事件时刻。不读取私有故障表或已失效的计时器。"""
        times = [device.scheduled_end_at_s
                 for device in (self.efem, *self.ports.values(), *self.transfer_modules.values())
                 if device.scheduled_end_at_s is not None]
        for wafer in self.wafers.values():
            if wafer.release_at_s > self.now:
                times.append(wafer.release_at_s)
            if wafer.residence_deadline_s is not None and wafer.damage_reason is None:
                times.append(nextafter(wafer.residence_deadline_s, inf))
        return min(times, default=None)

    def has_pending_work(self) -> bool:
        """无期限等待只由现场进展或已发生的停机恢复支持。"""
        return self.get_next_event_time_s() is not None or self._faults.awaiting_recovery()

    def is_finished(self) -> bool:
        """完成全部退片与必要清洁即可结束，不等待空锁腔复位。"""
        return self.foup.batch_ended(equipment_clear=all(
            chamber.state is PMState.IDLE for chamber in self.process_modules.values()
        ))

    def advance_to(self, target_time_s: float, *, interruptible: bool = False) -> str:
        """推进到绝对时刻并包含该时刻的所有事件。在线控制允许异常或完工提前返回。"""
        _require(type(target_time_s) in (int, float) and isfinite(target_time_s)
                 and target_time_s >= self.now, "目标时刻须有限且不得早于当前时刻")
        return self._advance(target_time_s, interruptible)

    def advance_to_next_event(self, *, interruptible: bool = False) -> str:
        """跳过失效计时器和 SimPy 内部事件，直到下一个有效业务事件。"""
        _require(self.has_pending_work(), "没有可等待的后续事件")
        return self._advance(None, interruptible)

    def _advance(self, target_time_s: float | None, interruptible: bool) -> str:
        self._interrupt_reason = None
        self._process_current_time_events()
        while target_time_s is None or self.now < target_time_s:
            next_time_s = self.env.peek()
            if target_time_s is not None and next_time_s > target_time_s:
                # SimPy 以 now + (target - now) 安排停止事件。若浮点往返不精确，
                # 在无业务事件的空档内分两段，使末段减法精确，不越过相邻故障或释放。
                delay_s = target_time_s - self.now
                if self.now + delay_s != target_time_s:
                    self.env.run(until=self.now + delay_s / 2)
                self.env.run(until=target_time_s)
                break
            _require(isfinite(next_time_s), "没有后续事件")
            self._event_occurred = False
            self.env.step()
            self._process_current_time_events()
            if interruptible and self.is_finished():
                return "finished"
            if interruptible and self._interrupt_reason:
                return self._interrupt_reason
            if target_time_s is None and self._event_occurred:
                return "event"
        return "decision"

    def get_entry_counts(self) -> dict[str, list[int]]:
        """每种配方对应待进、已释放待进、正常回盒三个计数。"""
        result = {recipe_id: [0, 0, 0] for recipe_id in self.recipes}
        for wafer in self.wafers.values():
            counts = result[wafer.recipe_id]
            if wafer.is_returned:
                counts[2] += 1
            elif self.foup.is_waiting(wafer.wafer_id):
                counts[0] += 1
                counts[1] += int(wafer.release_at_s <= self.now)
        return result

    def get_snapshot(self) -> dict:
        """读取当前设备及在途晶圆的物理快照，无特征编码、无可变设备引用。"""
        devices = {"EFEM": self.efem, "FOUP": self.foup, **self.transfer_modules, **self.ports}
        return dict(
            time=self.now,
            devices={device_id: device.get_snapshot() for device_id, device in devices.items()},
            wafers=[wafer.get_snapshot() for wafer in self.wafers.values()
                    if not wafer.is_returned and not self.foup.is_waiting(wafer.wafer_id)
                    and wafer.location_id != "ISOLATED"],
            reserved=sorted(self.reserved_port_ids),
            reserved_slots=dict(self.transfers.reserved_slots),
            lock_actions={key: action.value for key, action in self.transfers.lock_actions.items()},
            refill_after_pick=self._refill_after_pick,
            reentry={key: wafer.get_snapshot() for key, wafer in self.wafers.items()
                     if wafer.interrupted_stage is not None},
        )

    def get_wafer_history(self) -> dict[str, dict]:
        """全批次当前记录，保留已回盒和已隔离晶圆的实际时间戳。"""
        return {key: wafer.get_snapshot() for key, wafer in self.wafers.items()}
