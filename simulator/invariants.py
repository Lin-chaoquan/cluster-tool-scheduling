"""同刻事件全部结算后，只读核对物理现场、在途交接和批次账目。"""
from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from .actions import Action
from .constraints import is_destination
from .devices import (
    BaseDevice, BufferSlot, BufferSlotState, EFEMState, FOUPState, LL, LLState, PM, PMState, TMState,
)
from .timing import add_seconds
from .wafer import Wafer

if TYPE_CHECKING:
    from .simulator import ClusterToolSimulator


class InvariantError(RuntimeError):
    """仿真内部状态不一致，与策略提交非法动作区分。"""


def _check(condition: bool, detail: str) -> None:
    if not condition:
        raise InvariantError(detail)


def _check_timer(simulator: ClusterToolSimulator, device: BaseDevice, running: bool) -> None:
    """只看设备当前有效计时，已被故障作废的 SimPy 超时事件无需删除。"""
    name = device.device_id
    _check(device.env is simulator.env, f"{name} 使用了不同的仿真时钟")
    _check(0 <= device.state_started_at_s <= simulator.now, f"{name} 的状态起点无效")
    end = device.scheduled_end_at_s
    _check((end is not None) == running, f"{name} 的状态 {device.state} 与计时器不匹配")
    if end is not None:
        _check(isfinite(end) and end > simulator.now, f"{name} 的计时器未结算或到期时刻无效")


def _can_enter(wafer: Wafer) -> bool:
    """初投片和第一阶段重投片尚无完工工序。第二阶段重投片保留首道完工进度。"""
    return (not wafer.return_required and wafer.damage_reason is None
            and (wafer.completed_stages == 0 or
                 (wafer.completed_stages == 1 and wafer.interrupted_stage == 2)))


def _can_exit(wafer: Wafer) -> bool:
    return wafer.completed_stages == 2 or wafer.damage_reason is not None or wafer.return_required


def _check_interruption(simulator: ClusterToolSimulator, wafer: Wafer) -> None:
    """中断至重新开工之间保存同一份工序记录，强制回盒标志只持续到实际返盒。"""
    key = wafer.wafer_id
    _check(type(wafer.return_required) is bool and type(wafer.reentry_count) is int
           and type(wafer.interruption_count) is int and wafer.reentry_count >= 0
           and wafer.interruption_count == wafer.reentry_count + int(wafer.return_required),
           f"{key} 的加工中断与故障回盒次数不符")
    stage = wafer.interrupted_stage
    if stage is None:
        _check(not wafer.return_required and wafer.remaining_processing_s is None
               and wafer.interrupted_pm_id is None, f"{key} 的中断信息不完整")
        _check(not (wafer.reentry_count and simulator.foup.is_waiting(key)),
               f"{key} 在盒内等待重投时丢失中断工序")
        return
    source = simulator.process_modules.get(wafer.interrupted_pm_id)
    _check(source is not None and simulator.topology.pm_stage[source.device_id] == stage
           and stage == wafer.completed_stages + 1
           and simulator.recipes[wafer.recipe_id][source.recipe_time_index] > 0,
           f"{key} 的中断工序与原加工腔不匹配")
    seconds = wafer.remaining_processing_s
    _check(type(seconds) in (int, float) and isfinite(seconds) and seconds > 0,
           f"{key} 的中断剩余工时无效")
    _check(not wafer.is_returned and wafer.damage_reason is None, f"{key} 中断片被误计为成品或损坏片")
    if wafer.return_required:
        _check(wafer.location_id != "FOUP", f"{key} 已在盒内却仍要求故障回盒")
    else:
        _check(wafer.reentry_count > 0, f"{key} 未经故障回盒就重投")


def _check_inventory(simulator: ClusterToolSimulator) -> None:
    """只计实际持片。取片目标和 FOUP 退片登记均为引用，不构成第二个物理位置。"""
    foup = simulator.foup
    owners = {}

    def register(location, wafer, slot_id=None):
        if wafer is None:
            return
        key = wafer.wafer_id
        _check(simulator.wafers.get(key) is wafer, f"{location} 的 {key} 与批次实例不一致")
        if key in owners:
            raise InvariantError(f"{key} 同时位于 {owners[key][1]} 和 {slot_id or location}")
        owners[key] = (location, slot_id or location)

    for key, wafer in foup.resident_wafers.items():
        _check(key == wafer.wafer_id, f"FOUP 库存编号 {key} 与实物不一致")
        register("FOUP", wafer)
    register("EFEM", simulator.efem.current_wafer)
    for name, robot in simulator.transfer_modules.items():
        register(name, robot.held_wafer)
    for name, port in simulator.ports.items():
        if isinstance(port, LL):
            for slot in port.slots.values():
                register(name, slot.current_wafer, slot.slot_id)
        else:
            register(name, port.current_wafer)

    waiting = returned = damaged = isolated = 0
    for key, wafer in simulator.wafers.items():
        loc = wafer.location_id
        if loc == "ISOLATED":
            _check(wafer.damage_reason is not None, f"{key} 未判损就进入隔离区")
            register(loc, wafer)
            isolated += 1
        _check(key in owners, f"{key} 缺少物理位置")
        owner, position = owners[key]
        _check(owner == loc, f"{key} 登记位置 {loc} 与实际位置 {position} 不一致")
        _check(wafer.recipe_id in simulator.recipes and wafer.completed_stages in (0, 1, 2),
               f"{key} 配方或工艺阶段无效")
        _check_interruption(simulator, wafer)
        _check(loc == "FOUP" or wafer.release_at_s <= simulator.now, f"{key} 提前离盒")
        if loc == "TMB":
            _check(wafer.completed_stages >= 1, f"TMB 持有未完成第一阶段的 {key}")
        if wafer.is_returned:
            _check(loc == "FOUP" and wafer.completed_stages == 2 and wafer.damage_reason is None,
                   f"{key} 成品回盒条件不成立")
        expected_waiting = loc == "FOUP" and not wafer.is_returned and wafer.damage_reason is None
        _check(foup.is_waiting(key) == expected_waiting, f"{key} 待进片分类与库存不一致")
        _check(not expected_waiting or _can_enter(wafer), f"{key} 待进片的工艺阶段错误")
        chamber = simulator.process_modules.get(loc)
        awaiting = chamber is not None and chamber.state is PMState.AWAITING_PICKUP
        _check((wafer.residence_deadline_s is not None) == awaiting, f"{key} 驻留计时与工艺状态不匹配")
        waiting += expected_waiting
        returned += wafer.is_returned
        damaged += wafer.damage_reason is not None

    _check(len(simulator.wafers) == foup.total_count <= foup.capacity, "FOUP 批量或容量不一致")
    _check((waiting, returned, damaged, isolated) ==
           (foup.waiting_count, foup.finished_count, foup.damaged_count, foup.disposed_count),
           "FOUP 待进、回盒、判损或隔离计数与实物不一致")


def _check_chamber(simulator: ClusterToolSimulator, chamber: PM) -> None:
    state, name, wafer = chamber.state, chamber.device_id, chamber.current_wafer
    running = state in (PMState.PROCESSING, PMState.CLEANING)
    paused = state is PMState.CLEANING_PAUSED
    occupied = state in (PMState.PROCESSING, PMState.AWAITING_PICKUP, PMState.AWAITING_RETURN)
    _check_timer(simulator, chamber, running)
    _check(not (running and chamber.is_faulted), f"{name} 故障期间仍在计时")
    _check((chamber.is_faulted and chamber.paused_remaining_s > 0) if paused
           else chamber.paused_remaining_s == 0, f"{name} 暂停状态与剩余工时不一致")
    _check((wafer is not None) == occupied, f"{name} 的状态 {state} 与槽位占用不一致")
    if wafer is None:
        return
    duration = simulator.recipes[wafer.recipe_id][chamber.recipe_time_index]
    actual = chamber.processing_duration_s
    # 换腔续作沿用原腔的剩余秒数，可能比新腔的完整工时更长或更短。
    resumed = chamber.processing_fault_policy == "resume" and wafer.reentry_count > 0
    _check(duration > 0 and actual is not None and isfinite(actual) and actual > 0
           and (resumed or actual == duration),
           f"{name} 与 {wafer.wafer_id} 的工时不匹配")
    if state is PMState.PROCESSING:
        _check(chamber.scheduled_end_at_s == add_seconds(chamber.state_started_at_s, actual),
               f"{name} 的到期时刻与本次加工工时不符")
    stage = simulator.topology.pm_stage[name]
    expected = stage if state is PMState.AWAITING_PICKUP else stage - 1
    _check(wafer.completed_stages == expected, f"{name} 的 {wafer.wafer_id} 工艺阶段不匹配")
    reason = None
    if state is PMState.AWAITING_RETURN:
        _check(wafer.return_required and wafer.interrupted_pm_id == name,
               f"{name} 的 {wafer.wafer_id} 缺少故障回盒记录")
    else:
        _check(wafer.interrupted_stage is None, f"{name} 的 {wafer.wafer_id} 残留中断工序")
    if state is PMState.AWAITING_PICKUP:
        deadline = add_seconds(chamber.state_started_at_s, chamber.residence_limit_s)
        _check(wafer.residence_deadline_s == deadline, f"{name} 驻留截止时刻错误")
        if simulator.now > deadline:
            reason = "residence_timeout"
    _check(wafer.damage_reason == reason, f"{name} 的 {wafer.wafer_id} 判损状态不匹配")


def _check_lock(simulator: ClusterToolSimulator, lock: LL) -> None:
    """物理槽位与出片先后顺序独立，同一槽位只能出现在队列中一次。"""
    _check_timer(simulator, lock, lock.state in (LLState.PUMPING_DOWN, LLState.VENTING))
    name = lock.device_id
    direction = "IN" if lock is simulator.efem.load_lock else "OUT"
    _check(lock.direction == direction and len(lock.slots) == lock.capacity == 2,
           f"{name} 的锁腔方向或容量异常")
    occupied = set()
    for slot_id, slot in lock.slots.items():
        _check(slot.slot_id == slot_id and slot.direction == direction, f"{slot_id} 槽位编号或方向错误")
        wafer = slot.current_wafer
        if wafer is None:
            continue
        occupied.add(slot_id)
        if direction == "IN":
            _check(_can_enter(wafer), f"{slot_id} 中的晶圆不符合进片要求")
        else:
            _check(_can_exit(wafer), f"{slot_id} 中的晶圆不符合退片要求")
    queue = lock.occupied_slot_ids
    _check(len(queue) == len(occupied) and set(queue) == occupied, f"{name} 出片队列与槽位占用不符")


def _check_ports(simulator: ClusterToolSimulator) -> None:
    for name, port in simulator.ports.items():
        if isinstance(port, PM):
            _check_chamber(simulator, port)
        elif isinstance(port, LL):
            _check_lock(simulator, port)
        elif isinstance(port, BufferSlot):
            wafer = port.current_wafer
            _check_timer(simulator, port, port.state is BufferSlotState.BUFFERING)
            _check((wafer is None) == (port.state is BufferSlotState.EMPTY), f"{name} 占用与状态不一致")
            if wafer is not None:
                if name in simulator.topology.inbound_slots:
                    _check(wafer.completed_stages == 1 and wafer.damage_reason is None
                           and not wafer.return_required,
                           f"{name} 进片缓冲工艺阶段错误")
                else:
                    _check(wafer.completed_stages >= 1 and _can_exit(wafer),
                           f"{name} 退片缓冲工艺阶段错误")


def _check_wafer_times(simulator: ClusterToolSimulator) -> None:
    """故障回盒保留首次进片和开工时刻，独立于良品回盒与损坏片隔离。"""
    for key, wafer in simulator.wafers.items():
        entered = not simulator.foup.is_waiting(key) or wafer.reentry_count > 0
        started = (wafer.completed_stages > 0 or wafer.location_id in simulator.process_modules
                   or wafer.interruption_count > 0)
        previous = wafer.release_at_s
        for value, expected, label in (
            (wafer.entered_at_s, entered, "进片"),
            (wafer.processing_started_at_s, started, "首次加工"),
            (wafer.last_return_to_foup_at_s, wafer.reentry_count > 0, "最近故障回盒"),
            (wafer.processing_completed_at_s, wafer.completed_stages == 2, "末道完工"),
            (wafer.returned_at_s, wafer.is_returned, "正常回盒"),
            (wafer.isolated_at_s, wafer.location_id == "ISOLATED", "隔离"),
        ):
            _check((value is not None) == expected, f"{key} 的{label}时刻与现场不符")
            if value is not None:
                _check(previous <= value <= simulator.now, f"{key} 的{label}时刻越界")
                previous = value


def _check_transfers(simulator: ClusterToolSimulator) -> None:
    """由在途动作反推预约所有者，提前旋转不要求端口已就绪。"""
    expected = {}
    expected_slots = {}
    reserved_slots = simulator.transfers.reserved_slots
    efem, foup = simulator.efem, simulator.foup
    wafer = efem.current_wafer
    loading = efem.state in (EFEMState.TRANSPORTING, EFEMState.PLACING)
    unloading = efem.state is EFEMState.UNLOADING
    _check_timer(simulator, foup, False)
    _check_timer(simulator, efem, (loading or unloading) and not efem.is_faulted)
    _check((wafer is not None) == (loading or unloading), "EFEM 持片与当前动作不一致")
    if wafer is not None:
        lock = efem.load_lock if loading else efem.unload_lock
        _check(lock.is_atmospheric, f"EFEM 交接时 {lock.device_id} 未处于大气压")
        expected[lock.device_id] = "EFEM"
        if loading:
            _check(_can_enter(wafer), "EFEM 进片工艺阶段错误")
            _check(lock.free_slot_id is not None, f"{lock.device_id} 进片时缺少空槽")
            expected_slots[lock.device_id] = lock.free_slot_id
        else:
            # 退片出发时即腾空原槽。另一槽可能仍有片，也可能早已空出。
            source = reserved_slots.get(lock.device_id)
            _check(source in lock.slots and lock.slots[source].current_wafer is None,
                   f"{lock.device_id} 退片预约槽位无效")
            expected_slots[lock.device_id] = source
    if unloading:
        _check(_can_exit(wafer), "EFEM 退片工艺阶段错误")
        state = FOUPState.DISPOSING if wafer.damage_reason else FOUPState.RETURNING
        if wafer.return_required:
            state = FOUPState.RETURNING_FOR_REENTRY
        _check(foup.state is state and foup.current_wafer is wafer, "FOUP 退片登记与 EFEM 不一致")
    else:
        _check(foup.state is FOUPState.IDLE and foup.current_wafer is None, "FOUP 残留装卸操作")

    for name, robot in simulator.transfer_modules.items():
        target = robot.target_port_id
        picking = robot.state is TMState.PICKING
        rotating = robot.state is TMState.ROTATING
        moving = picking or rotating or robot.state is TMState.PLACING
        _check_timer(simulator, robot, moving)
        _check(robot.facing_port_id in robot.reachable_port_ids, f"{name} 朝向不可达")
        _check((target is not None) == moving, f"{name} 目标与动作不一致")
        _check((robot.target_wafer is not None) == picking, f"{name} 取片引用与动作不一致")
        if not moving:
            continue
        ports = simulator.topology.place_ports if robot.is_holding_wafer else simulator.topology.pick_ports
        _check(target in ports[name], f"{name} 无法按当前方向交接 {target}")
        port = simulator.ports[target]
        if robot.is_holding_wafer:
            _check(is_destination(simulator, name, target), f"{name} 持片目标 {target} 与工艺不符")
        _check((target != robot.facing_port_id) == rotating, f"{name} 朝向与动作不一致")
        if picking:
            _check(not robot.is_holding_wafer and robot.target_wafer is port.current_wafer,
                   f"{name} 取片引用与 {target} 不一致")
        elif not rotating:
            # 放片途中 PM 可故障。动作到期后才决定是否接受交接。
            has_room = port.free_slot_id is not None if isinstance(port, LL) else port.current_wafer is None
            _check(robot.is_holding_wafer and has_room, f"{name} 放片时 {target} 占用异常")
        if not rotating and isinstance(port, LL):
            _check(port.is_vacuum, f"{name} 交接时 {target} 未处于真空")
            expected_slots[target] = port.current_slot_id if picking else port.free_slot_id
        if not rotating or robot.needs_reservation(Action.ROTATE):
            _check(target not in expected, f"{target} 存在多个预约者")
            expected[target] = name
    actual = simulator.transfers.reserved_by
    _check(expected == actual, f"端口预约与在途动作不一致，预期 {expected}，实际 {dict(actual)}")
    _check(expected_slots == reserved_slots,
           f"锁腔槽位预约与在途动作不一致，预期 {expected_slots}，实际 {dict(reserved_slots)}")
    _check(expected_slots.keys() == simulator.transfers.lock_actions.keys(), "锁腔交接指令与槽位预约不一致")


def validate_invariants(simulator: ClusterToolSimulator) -> None:
    """只读校验当前已结算时刻。发现首个异常时报告时刻和相关设备或晶圆。"""
    try:
        _check_inventory(simulator)
        _check_ports(simulator)
        _check_transfers(simulator)
        _check_wafer_times(simulator)
    except InvariantError as error:
        raise InvariantError(f"t={simulator.now}s，{error}") from error
