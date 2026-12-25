"""三个执行器使用同一时刻的候选集合，未指定的执行器默认等待。"""
from collections.abc import Mapping

from simulator.actions import ACTUATOR_IDS, Action


def action_duration_s(simulator, actuator_id: str, action: Action) -> float:
    """读取单条候选的机械动作工时。等待由推进接口决定，不含随后的切压或加工。"""
    operation = action.operation
    if operation is Action.WAIT:
        return 0
    if operation is Action.LOAD:
        return simulator.efem.load_duration_s
    if operation is Action.EXIT:
        return simulator.efem.unload_duration_s
    robot = simulator.transfer_modules[actuator_id]
    if operation is Action.ROTATE and not robot.is_holding_wafer:
        return robot.empty_rotation_rules["duration_s"]
    return robot.action_durations_s[operation]


def validate_actions(actions, candidates, required_port):
    """先检查所有指令和预约冲突，全部通过后按固定顺序发令。"""
    if not isinstance(actions, Mapping):
        raise ValueError("联合动作须为按执行器编号索引的映射")
    claimed_ports = set()
    for actuator_id, command in actions.items():
        if actuator_id not in candidates or command not in candidates[actuator_id]:
            raise ValueError(f"非法动作 {actuator_id} {command}")
        port_id = required_port(actuator_id, *command)
        if port_id in claimed_ports:
            raise ValueError(f"多个动作同时预约 {port_id}")
        if port_id is not None:
            claimed_ports.add(port_id)
    return [(actuator_id, *actions[actuator_id]) for actuator_id in ACTUATOR_IDS
            if actuator_id in actions and actions[actuator_id][0] != Action.WAIT]
