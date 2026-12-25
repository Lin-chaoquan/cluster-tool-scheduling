"""晶圆交接与端口预约。设备独立计时，跨设备的物理位置只在交接点改变。"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from .actions import Action
from .devices import BufferSlot, PM, TM, TMState
from .devices.base import _require
from .events import EventKind
from .wafer import Wafer

if TYPE_CHECKING:
    from .simulator import ClusterToolSimulator


class TransferCoordinator:
    """统一管理大气侧和真空侧预约。记录预约者，避免空转结束误释放其他动作的端口。"""

    def __init__(self, simulator: ClusterToolSimulator) -> None:
        self.simulator = simulator
        self._reserved_by: dict[str, str] = {}
        self._reserved_slots: dict[str, str] = {}
        self._lock_actions: dict[str, Action] = {}

    @property
    def reserved_slots(self) -> Mapping[str, str]:
        """实际交接预约的物理槽位。空转至多预约腔口，不占槽。"""
        return MappingProxyType(self._reserved_slots)

    @property
    def lock_actions(self) -> Mapping[str, Action]:
        """在途交接的批次标志可观察，直到动作完成才触发自动切压。"""
        return MappingProxyType(self._lock_actions)

    @property
    def reserved_port_ids(self) -> frozenset[str]:
        return frozenset(self._reserved_by)

    @property
    def reserved_by(self) -> Mapping[str, str]:
        """当前端口与预约执行器的只读映射，便于核对交接状态。"""
        return MappingProxyType(self._reserved_by)

    def required_port(self, actuator_id: str, action: Action | str, target: str | None) -> str | None:
        """联合预检和实际执行共用的预约规则。"""
        action = Action(action).operation
        if actuator_id == "EFEM":
            topology = self.simulator.topology
            return {Action.LOAD: topology.load_port_id, Action.EXIT: topology.unload_port_id}.get(action)
        robot = self.simulator.transfer_modules[actuator_id]
        return target if robot.needs_reservation(action) else None

    def start_action(self, actuator_id: str, action: Action, target: str | None) -> Wafer | None:
        """在动作合法性校验后启动。一次调用内无时间推进，启动成功才登记预约。"""
        port_id = self.required_port(actuator_id, action, target)
        _require(port_id not in self._reserved_by, f"{port_id} 已被预约")
        operation = action.operation
        lock = self.simulator.load_locks.get(port_id)
        slot_id = None
        if lock is not None and operation is not Action.ROTATE:
            # EXIT 在启程时即取走晶圆，须在启动前记下其物理来源。
            slot_id = lock.free_slot_id if operation in (Action.LOAD, Action.PLACE) else lock.current_slot_id
            _require(slot_id is not None, "锁腔缺少可供交接的槽位")
        loaded_wafer = None
        if operation is Action.LOAD:
            reentry = action in (Action.RELOAD, Action.RELOAD_LAST, Action.RELOAD_REFILL)
            loaded_wafer = self._start_wafer_loading(target, reentry=reentry)
        elif operation is Action.EXIT:
            self._start_wafer_unloading()
        else:
            robot = self.simulator.transfer_modules[actuator_id]
            if action is Action.PICK:
                robot.start_pick(target, self.simulator.ports[target].current_wafer)
            elif action is Action.ROTATE:
                robot.start_rotation(target)
            elif operation is Action.PLACE:
                robot.start_place(target)
        if port_id is not None:
            self._reserved_by[port_id] = actuator_id
        if slot_id is not None:
            self._reserved_slots[port_id] = slot_id
            self._lock_actions[port_id] = action
        self._record_start(actuator_id, action, target, slot_id)
        return loaded_wafer

    def _finish_reservation(self, port_id: str) -> str | None:
        """释放整腔互锁，只在真实交接完成时提交批次标志。"""
        del self._reserved_by[port_id]
        slot_id = self._reserved_slots.pop(port_id, None)
        if slot_id is not None:
            self.simulator.on_lock_handoff(port_id, self._lock_actions.pop(port_id))
        return slot_id

    def _record_start(self, actuator_id: str, action: Action, target: str | None, slot_id: str | None) -> None:
        """在出发时登记实际晶圆与两端。空转的端点表示朝向，没有晶圆交接。"""
        if actuator_id == "EFEM":
            wafer = self.simulator.efem.current_wafer
            topology = self.simulator.topology
            source, destination = ("FOUP", topology.load_port_id) if action.operation is Action.LOAD else (
                topology.unload_port_id, "ISOLATED" if wafer.damage_reason else "FOUP",
            )
        else:
            robot = self.simulator.transfer_modules[actuator_id]
            wafer = robot.target_wafer or robot.held_wafer
            if action is Action.PICK:
                source, destination = target, actuator_id
            elif action.operation is Action.PLACE:
                source, destination = actuator_id, target
            else:
                source, destination = robot.facing_port_id, target
        self.simulator.recorder.record(
            self.simulator.now, action, actuator_id=actuator_id, target=target,
            slot_id=slot_id,
            source_id=source, destination_id=destination, wafer_id=wafer.wafer_id if wafer else None,
        )

    def _start_wafer_loading(self, target: str, *, reentry: bool) -> Wafer:
        """按初投配方或重投编号从 FOUP 取片，启程时由 EFEM 接管。"""
        simulator = self.simulator
        foup = simulator.foup
        if reentry:
            wafer = foup.resident_wafers.get(target)
        else:
            wafer = next((item for item in foup.resident_wafers.values()
                          if item.recipe_id == target and item.interrupted_stage is None
                          and item.release_at_s <= simulator.now and foup.is_waiting(item.wafer_id)), None)
        _require(wafer is not None, "无已释放的对应晶圆")
        _require(simulator.efem.can_load(), "EFEM 或进片锁腔未就绪")
        foup.start_pick(wafer.wafer_id)
        simulator.efem.start_load(wafer.wafer_id)
        foup.finish_pick(wafer.wafer_id)
        wafer.location_id = "EFEM"
        if wafer.entered_at_s is None:
            wafer.entered_at_s = simulator.now
        return wafer

    def _start_wafer_unloading(self) -> None:
        """退片锁腔中的良品正常回盒，损坏片由相同的退片路径送去隔离。"""
        simulator = self.simulator
        load_lock = simulator.efem.unload_lock
        wafer = load_lock.current_wafer
        _require(simulator.efem.can_unload(), "EFEM 或退片锁腔未就绪")
        if wafer.damage_reason:
            simulator.foup.start_disposal(wafer)
        elif wafer.return_required:
            simulator.foup.start_fault_return(wafer)
        else:
            simulator.foup.start_return(wafer)
        simulator.efem.start_unload()
        load_lock.release_wafer()
        wafer.location_id = "EFEM"

    def complete_efem_transfer(self, wafer: Wafer) -> None:
        """EFEM 已到达，按其持有的预约确定交接方向。"""
        simulator = self.simulator
        fault_return = wafer.return_required
        if self._reserved_by.get(simulator.topology.load_port_id) == "EFEM":
            port_id = simulator.topology.load_port_id
            simulator.load_locks[port_id].accept_wafer(wafer)
            wafer.location_id = port_id
        else:
            port_id = simulator.topology.unload_port_id
            _require(self._reserved_by.get(port_id) == "EFEM", "EFEM 退片缺少预约")
            if wafer.damage_reason:
                simulator.foup.finish_disposal(wafer)
                wafer.location_id = "ISOLATED"
                wafer.isolated_at_s = simulator.now
            elif fault_return:
                simulator.foup.finish_fault_return(wafer)
                wafer.location_id = "FOUP"
            else:
                simulator.foup.finish_return(wafer)
                wafer.location_id = "FOUP"
                wafer.is_returned = True
                wafer.returned_at_s = simulator.now
        slot_id = self._finish_reservation(port_id)
        simulator.record_event(EventKind.TRANSFER, device_id="EFEM", wafer_id=wafer.wafer_id,
                               port_id=port_id, slot_id=slot_id, location_id=wafer.location_id)
        if fault_return:
            simulator.record_event(EventKind.FAULT_RETURNED, device_id="FOUP", wafer_id=wafer.wafer_id,
                                   stage=wafer.interrupted_stage, remaining_s=wafer.remaining_processing_s)

    def complete_robot_action(self, robot: TM) -> bool:
        """TM 动作到期。返回目标是否接受交接，失败的放片仍释放本次预约。"""
        simulator = self.simulator
        port_id = robot.target_port_id
        port = simulator.ports[port_id]
        wafer = robot.target_wafer if robot.state is TMState.PICKING else robot.held_wafer
        accepted = True
        if robot.state is TMState.PICKING:
            _require(port.current_wafer is wafer, "取片过程中源端口晶圆发生变化")
            deadline_s = wafer.residence_deadline_s
            port.release_wafer()
            if deadline_s is not None:
                simulator.recorder.record_departure(wafer.wafer_id, port_id, max(0, simulator.now - deadline_s))
            wafer.location_id = robot.device_id
            event = EventKind.PICK_COMPLETED
        elif robot.state is TMState.PLACING:
            accepted = self._place_wafer(port, wafer)
            event = EventKind.PLACE_COMPLETED if accepted else EventKind.PLACE_REJECTED
        else:
            event = EventKind.ROTATION_COMPLETED

        slot_id = None
        if self._reserved_by.get(port_id) == robot.device_id:
            slot_id = self._finish_reservation(port_id)
        simulator.record_event(event, device_id=robot.device_id, state=robot.state.value,
                               port_id=port_id, slot_id=slot_id, port_state=port.state.value,
                               wafer_id=wafer.wafer_id if wafer else None)
        # 自动工序和交接发生在同一时刻。先记录交接结果，再说明接下来启动的设备阶段。
        if event is EventKind.PICK_COMPLETED and isinstance(port, PM):
            cleaning = EventKind.CLEANING_DEFERRED if port.is_faulted else EventKind.CLEANING_STARTED
            simulator.record_event(cleaning, device_id=port_id, wafer_id=wafer.wafer_id,
                                   duration_s=port.cleaning_duration_s)
        elif event is EventKind.PLACE_COMPLETED and isinstance(port, PM):
            simulator.record_event(EventKind.PROCESSING_STARTED, device_id=port_id, wafer_id=wafer.wafer_id,
                                   duration_s=port.processing_duration_s)
        elif event is EventKind.PLACE_COMPLETED and isinstance(port, BufferSlot):
            simulator.record_event(EventKind.BUFFER_STARTED, device_id=port_id, wafer_id=wafer.wafer_id,
                                   duration_s=port.buffer_duration_s)
        return accepted

    def _place_wafer(self, port, wafer: Wafer) -> bool:
        """目标 PM 在放片中途停机时拒绝接片，恢复后可重新发令。"""
        if isinstance(port, PM):
            if port.is_faulted:
                return False
            duration_s = self.simulator.recipes[wafer.recipe_id][port.recipe_time_index]
            port.start_processing(wafer, duration_s)
        elif isinstance(port, BufferSlot):
            port.start_buffering(wafer)
        else:
            port.accept_wafer(wafer)
        wafer.location_id = port.device_id
        return True
