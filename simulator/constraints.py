"""只读动作约束。先确定可达方向和晶圆工艺，再检查当前动作的执行条件。"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .actions import Action
from .devices import LL, PM, TM, EFEMState, FOUPState, TMState

if TYPE_CHECKING:
    from .simulator import ClusterToolSimulator
    from .wafer import Wafer


def reentry_ports(simulator: ClusterToolSimulator, wafer: Wafer) -> set[str]:
    """只依据当前健康状态。首选其他同类腔，不把正在加工或清洁等同于故障。"""
    healthy = {
        port_id for port_id, pm in simulator.process_modules.items()
        if simulator.topology.pm_stage[port_id] == wafer.interrupted_stage
        and simulator.recipes[wafer.recipe_id][pm.recipe_time_index] > 0 and not pm.is_faulted
    }
    # 若同类腔全停后仅原腔修复，允许使用已修复的原腔，仍须等完整清洁结束。
    return healthy - {wafer.interrupted_pm_id} or healthy


def _entry_actions(simulator: ClusterToolSimulator):
    """初投按配方选片，重投按编号选片，两个库存不能互相顶替。"""
    foup = simulator.foup
    partial = simulator.efem.load_lock.wafer_count == 1
    options = simulator.auto_cycle and foup.waiting_count > 1
    fresh = set()
    retries = []
    for wafer in foup.resident_wafers.values():
        if not foup.is_waiting(wafer.wafer_id) or wafer.release_at_s > simulator.now:
            continue
        if wafer.interrupted_stage is not None:
            if reentry_ports(simulator, wafer):
                retries.append(wafer.wafer_id)
        else:
            fresh.add(wafer.recipe_id)
    # 初投沿用配方表的顺序。重投沿用实际回盒顺序，附加动作排在基础动作之后。
    recipes = [key for key in simulator.recipes if key in fresh]
    for key in recipes:
        yield Action.LOAD, key
    for key in retries:
        yield Action.RELOAD, key
    if options:
        for key in recipes:
            yield (Action.LOAD_REFILL if partial else Action.LOAD_LAST), key
        for key in retries:
            yield (Action.RELOAD_REFILL if partial else Action.RELOAD_LAST), key


def _efem_actions(simulator: ClusterToolSimulator) -> list[tuple[Action, str | None]]:
    """大气侧进退片都要求对应锁腔已回到大气且端口未被预约。"""
    efem, foup = simulator.efem, simulator.foup
    if efem.state is not EFEMState.IDLE or efem.is_faulted:
        return []
    actions = [(Action.WAIT, None)]
    if foup.is_faulted or foup.state is not FOUPState.IDLE:
        return actions

    # reserved 是已被在途动作独占的端口编号集合，和端口里是否有晶圆是两件事。
    # 例如 EFEM 进片途中锁腔尚空，但已预约给 EFEM，其他动作不能再次预约或切压。
    reserved = simulator.reserved_port_ids
    if efem.can_load() and efem.load_lock.device_id not in reserved:
        actions.extend(_entry_actions(simulator))
    if efem.can_unload() and efem.unload_lock.device_id not in reserved:
        wafer = efem.unload_lock.current_wafer
        # 批次表只校验对象身份，不能据编号另选一片交给 EFEM。
        if (wafer is not None and simulator.wafers.get(wafer.wafer_id) is wafer
                and (wafer.completed_stages == 2 or wafer.damage_reason is not None or wafer.return_required)):
            actions.append((Action.EXIT, None))
            if simulator.auto_cycle and efem.unload_lock.wafer_count == 2 and simulator.has_other_work_in_tool():
                actions.append((Action.EXIT_LAST, None))
    return actions


def is_destination(simulator: ClusterToolSimulator, robot_id: str, port_id: str) -> bool:
    """持片的工艺可行性。腔室是否空闲或停机不改变这片晶圆的配方。"""
    wafer = simulator.transfer_modules[robot_id].held_wafer
    if wafer is None or port_id not in simulator.ports:
        return False
    port = simulator.ports[port_id]
    if wafer.damage_reason is not None or wafer.return_required:
        # 强制回盒片和损坏片走相同退片通道，回盒之前禁止转入任何 PM。
        return (robot_id == "TMB" and port_id in simulator.topology.outbound_slots
                or robot_id == "TMA" and port_id == simulator.topology.unload_port_id)
    if isinstance(port, PM):
        return (wafer.completed_stages + 1 == simulator.topology.pm_stage[port_id]
                and simulator.recipes[wafer.recipe_id][port.recipe_time_index] > 0)
    if isinstance(port, LL):
        return port_id == simulator.topology.unload_port_id and wafer.completed_stages == 2
    return (port_id in simulator.topology.inbound_slots and wafer.completed_stages == 1
            or port_id in simulator.topology.outbound_slots and wafer.completed_stages == 2)


def _can_target(simulator: ClusterToolSimulator, robot: TM, port_id: str) -> bool:
    """先筛物理方向。空手可提前对准来源，持片只能对准工艺允许的目的地。"""
    if not robot.is_holding_wafer:
        return port_id in simulator.topology.pick_ports[robot.device_id]
    if (port_id not in simulator.topology.place_ports[robot.device_id]
            or not is_destination(simulator, robot.device_id, port_id)):
        return False
    # 当前故障与恢复影响重投选择。已发出的旋转或放片仍按发令时的目标执行。
    wafer = robot.held_wafer
    if wafer.interrupted_stage is not None and port_id in simulator.process_modules:
        return port_id in reentry_ports(simulator, wafer)
    return True


def _port_ready(simulator: ClusterToolSimulator, robot: TM, port_id: str) -> bool:
    """实时交接条件。包含占用、预约、压力和故障，驻留风险不阻止物理取片。"""
    port = simulator.ports[port_id]
    if port_id in simulator.reserved_port_ids or (isinstance(port, LL) and not port.is_vacuum):
        return False
    if robot.is_holding_wafer:
        return port.can_accept_wafer()
    wafer = port.current_wafer
    return (port.can_release_wafer() and wafer is not None
            and simulator.wafers.get(wafer.wafer_id) is wafer)


def can_transfer_after_rotation(simulator: ClusterToolSimulator, actuator_id: str, port_id: str) -> bool:
    """判断转向能否直接促成交接。只检查当前现场，不推测旋转期间的事件。"""
    robot = simulator.transfer_modules[actuator_id]
    return (robot.can_rotate(port_id) and _can_target(simulator, robot, port_id)
            and _port_ready(simulator, robot, port_id))


def _can_rotate(simulator: ClusterToolSimulator, robot: TM, port_id: str) -> bool:
    """已通过方向和工艺检查的目标，允许提前转向。取放仍须到位后另行发令。"""
    if not robot.can_rotate(port_id):
        return False
    if robot.is_holding_wafer:
        return True
    if robot.needs_reservation(Action.ROTATE) and port_id in simulator.reserved_port_ids:
        return False
    return robot.empty_rotation_rules["allow_preposition"] or _port_ready(simulator, robot, port_id)


def get_available_actions(simulator: ClusterToolSimulator, actuator_id: str) -> list[tuple[Action, str | None]]:
    """按配置顺序枚举一个执行器的合法指令，忙碌时没有候选。"""
    if actuator_id == "EFEM":
        return _efem_actions(simulator)
    if actuator_id not in simulator.transfer_modules:
        raise ValueError(f"未知执行器 {actuator_id}")
    robot = simulator.transfer_modules[actuator_id]
    if robot.state is not TMState.IDLE:
        return []

    actions = [(Action.WAIT, None)]
    for port_id in simulator.topology.reach[actuator_id]:
        if not _can_target(simulator, robot, port_id):
            continue
        if _can_rotate(simulator, robot, port_id):
            actions.append((Action.ROTATE, port_id))
        elif _port_ready(simulator, robot, port_id):
            if robot.can_pick(port_id):
                actions.append((Action.PICK, port_id))
            elif robot.can_place(port_id):
                actions.append((Action.PLACE, port_id))
                if (simulator.auto_cycle and port_id == simulator.topology.unload_port_id
                        and not simulator.efem.unload_lock.wafer_count
                        and simulator.has_other_work_in_tool(exclude=robot.held_wafer)):
                    actions.append((Action.PLACE_LAST, port_id))
    return actions
