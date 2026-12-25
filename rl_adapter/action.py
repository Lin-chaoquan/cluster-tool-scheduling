"""候选行只引用当前快照中的资源、配方和在制片。发令时按原始候选顺序还原。"""
from collections.abc import Mapping

from simulator.actions import ACTUATOR_IDS


ACTION_TYPES = ("LOAD", "RELOAD", "EXIT", "PICK", "ROTATE", "PLACE", "WAIT")
TRANSFER_MODES = ("NORMAL", "LAST", "REFILL")


def decode_actions(selected, actions) -> dict:
    """将各执行器自己的行号还原为原始二元组，拒绝负下标和布尔值。"""
    if not isinstance(selected, Mapping):
        raise ValueError("联合动作须为执行器到候选编号的映射")
    commands = {}
    for actor, index in selected.items():
        if actor not in actions or type(index) is not int or not 0 <= index < len(actions[actor]):
            raise ValueError(f"无效候选编号 {actor} {index}")
        commands[actor] = actions[actor][index]
    return commands


def _endpoints(actor, kind, target, raw, rules):
    """返回源、目的、关联端口及实际关联晶圆。空手提前转向不绑定尚未取得的晶圆。"""
    devices = raw["devices"]
    if kind == "WAIT":
        return None, None, None, None
    if kind in ("LOAD", "RELOAD"):
        port = rules["LL"]["load_port_id"]
        return "FOUP", port, port, None
    if kind == "EXIT":
        port = rules["LL"]["unload_port_id"]
        wafer_id = devices[port]["current_wafer_id"]
        wafer = next(w for w in raw["wafers"] if w["wafer_id"] == wafer_id)
        return port, "ISOLATED" if wafer["damage_reason"] else "FOUP", port, wafer_id
    if kind == "PICK":
        return target, actor, target, devices[target]["current_wafer_id"]
    robot = devices[actor]
    source = robot["facing_port_id"] if kind == "ROTATE" else actor
    return source, target, target, robot["held_wafer_id"]


def build_candidates(raw, obs, actions, requirements, rules) -> dict:
    """一条实际可发的指令对应一行，包括普通、提前发运和留片补位的不同选择。"""
    resources = {key: i for i, key in enumerate(obs["resource_ids"])}
    wafers = {key: i for i, key in enumerate(obs["wafer_ids"])}
    result = {actor: [] for actor in ACTUATOR_IDS}
    for actor, rows in result.items():
        for command, requirement in zip(actions[actor], requirements[actor], strict=True):
            name, target = command
            kind, _, mode = name.partition("_")
            if kind not in ACTION_TYPES or (mode and mode not in TRANSFER_MODES):
                raise ValueError(f"未定义的动作编码 {name}")
            source, destination, port, wafer_id = _endpoints(actor, kind, target, raw, rules)
            wafer_row = wafers[wafer_id] if wafer_id is not None else None
            reentry_row = None
            recipe_row = None
            if kind == "LOAD":
                recipe_row = obs["recipe_ids"].index(target)
            elif kind == "RELOAD":
                reentry_row = obs["reentry_ids"].index(target)
                recipe_row = obs["reentry"][reentry_row]["recipe_row"]
            elif wafer_row is not None:
                recipe_row = obs["recipe_row"][wafer_row]
            rows.append(dict(
                candidate_id=len(rows), command=command, actuator=actor,
                action_type=kind, transfer_mode=mode or "NORMAL",
                source=source, destination=destination, resource_row=resources.get(port),
                wafer_row=wafer_row, recipe_row=recipe_row, reentry_row=reentry_row,
                **requirement,
            ))
    return result
