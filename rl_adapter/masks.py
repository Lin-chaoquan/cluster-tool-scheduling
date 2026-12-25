"""从统一环境已过滤的候选生成布尔掩码，不预约资源，不进行试运行。"""
from math import isfinite

from simulator.actions import ACTUATOR_IDS

from .action import decode_actions


def can_wait(status, now, next_decision_at):
    """明确等待到将来时刻总有时间边界。blocked 的空提交交给原环境返回诊断。"""
    if next_decision_at is None:
        return status in ("pending_event", "blocked")
    if (type(next_decision_at) not in (float, int) or not isfinite(next_decision_at)
            or next_decision_at <= now):
        raise ValueError("下一决策时刻必须有限且晚于当前时间")
    return True


def validate_wait(commands, allow_wait):
    """没有后续事件时，至少一个执行器必须发起动作。"""
    if not allow_wait and all(name == "WAIT" for name, _ in commands.values()):
        raise ValueError("当前可以执行动作，但没有后续事件可供等待")


def _can_finish(actions, actor, selected, allow_wait):
    # 每个非忙碌头都可 WAIT，忙碌头可省略。只要已有一项动作，后面总能以等待补齐。
    # 若前缀全是 WAIT，则没有预约冲突，任一未选头有非 WAIT 即可补齐。
    return (allow_wait or any(name != "WAIT" for name, _ in selected.values())
            or any(name != "WAIT" for other, rows in actions.items()
                   if other != actor and other not in selected for name, _ in rows))


def action_masks(actions, allow_wait):
    """各头独立可选性，尚未指定前序选择。"""
    result = {}
    for actor, rows in actions.items():
        wait_ok = _can_finish(actions, actor, {}, allow_wait)
        result[actor] = [name != "WAIT" or wait_ok for name, _ in rows]
    return result


def conditional_mask(env, actions, actor, prefix, allow_wait):
    """依次按 EFEM、TMA、TMB 选择，复用原环境的联合校验判断端口冲突。"""
    if actor not in ACTUATOR_IDS:
        raise ValueError(f"无效执行器 {actor}")
    selected = decode_actions(prefix, actions)
    earlier = ACTUATOR_IDS[:ACTUATOR_IDS.index(actor)]
    if set(selected) != {key for key in earlier if actions[key]}:
        raise ValueError("前序选择须包含全部非忙碌的前序执行器，按 EFEM、TMA、TMB 依次选择")
    wait_ok = _can_finish(actions, actor, selected, allow_wait)
    # 第一个头或全 WAIT 前缀不可能抢占端口，无须为每条候选重新枚举设备动作。
    if all(name == "WAIT" for name, _ in selected.values()):
        return [name != "WAIT" or wait_ok for name, _ in actions[actor]]
    env.validate_joint_action(selected)
    mask = []
    for command in actions[actor]:
        if command[0] == "WAIT":
            mask.append(wait_ok)
            continue
        try:
            env.validate_joint_action({**selected, actor: command})
        except ValueError:
            mask.append(False)
        else:
            mask.append(True)
    return mask
